//! The Muon plan: its allowlist, and the plan of each container (a network,
//! a bidirectional stack and a bidirectional H-Net). Also its module
//! optimizer, its report, and the update of an untied projection.

use super::*;
use crate::modules::hnet::{DownsampleGrad, HNetShape, HNetStageShape, RouterKind, RoutingMode};
use crate::modules::{LatentNetwork, LatentShape, NetworkShape, VocabShape};
use crate::optim::report::{FloatParam, float_params, selected};
use crate::optim::{MuonPlan, ProjScope, ProjSpec, SubProjection, muon_config};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};

/// Each spec of `plan` selects at least one parameter. Each parameter that it
/// selects has rank 2. Its columns are the width of the spec, or a whole
/// number of copies of that width when the spec is tiled.
fn assert_plan_fits(plan: &MuonPlan, params: &[FloatParam]) {
    for spec in &plan.specs {
        let hits = selected(spec, params);
        assert!(!hits.is_empty(), "the spec `{}` selects no parameter", spec.path);
        for param in hits {
            assert_eq!(param.dims.len(), 2, "the spec `{}` selects `{}`, which is not rank 2", spec.path, param.path);
            let fits = match spec.tiled {
                true => param.dims[1] % spec.width() == 0,
                false => param.dims[1] == spec.width(),
            };
            assert!(fits, "the spec `{}` and `{}` differ in width", spec.path, param.path);
        }
    }
}

/// No spec of `plan` selects a weight outside the layers of a network, for
/// example an I/O weight.
fn assert_plan_selects_no_io_weight(plan: &MuonPlan, params: &[FloatParam]) {
    for spec in &plan.specs {
        for param in selected(spec, params) {
            assert!(
                param.path.starts_with("layers.real_layers."),
                "the spec `{}` selects the weight `{}`, which is outside the layers",
                spec.path,
                param.path,
            );
        }
    }
}

/// A feed-forward of each layer, with a hidden width of `2 · D_MODEL`.
fn mlp() -> GatedMlpConfig {
    GatedMlpConfig::new(D_MODEL, 2 * D_MODEL).with_multiple_of(D_MODEL)
}

/// A plan with a fused spec. Muon owns 6 columns of `in_proj`. The fallback
/// optimizer owns its last 2 columns, as it owns the scalar channels of the
/// block of a family. So the plan builds a `Segmented` group. `RefBlock` has
/// no fused projection, so no container gives this plan.
fn fused_plan() -> MuonPlan {
    MuonPlan::new(vec![
        ProjSpec::block(
            "in_proj.weight",
            vec![SubProjection::muon("value", D_MODEL - 2), SubProjection::adamw("scale", 2)],
        ),
        ProjSpec::block_whole("out_proj.weight", D_MODEL),
    ])
}

/// The plan is an **allowlist**. Only the rank-2 weights that a `BlockConfig`
/// names move off AdamW, and every listed path must exist on the real module.
#[cfg(feature = "optim")]
#[test]
fn muon_plan_matches_only_existing_rank_2_weights() {
    use crate::optim::MuonPlan;

    let device = test_device();
    let layers = layers(2, &device);
    let plan = MuonPlan::new(BlockConfig::muon_projections(&block_config()));

    let report = plan.describe(&layers);
    let mut on_muon = 0;
    for line in report.lines().filter(|l| l.contains("muon[")) {
        on_muon += 1;
        assert!(
            line.trim_start().starts_with("2D"),
            "Muon only ever owns rank-2 weights: {line}",
        );
    }
    assert_eq!(on_muon, 6, "3 listed weights x 2 real layers");
    for line in report.lines().filter(|l| l.contains("decay_raw")) {
        assert!(
            line.ends_with("fallback"),
            "the rank-1 decay stays on the fallback optimizer: {line}",
        );
    }
}

/// A `CatLinear` merge is a plain hidden matrix, so the plan of a bidirectional
/// stack gives Muon the merge of each real layer. A `Mean` merge has no
/// parameters, so it adds no spec.
#[cfg(feature = "optim")]
#[test]
fn bidi_plan_holds_the_cat_linear_spec_only_for_cat_linear_merges() {
    use crate::optim::ProjSpec;
    use OutputMergeConfig::{CatLinear, Mean};

    let device = test_device();
    let spec = ProjSpec::path_whole("CatLinear.weight", D_MODEL);
    for (merge, n_weights) in [(CatLinear, 2), (Mean, 0)] {
        let shape = NetworkShape::new(2);
        let plan = shape.muon_plan(&bidi_config(merge.clone()));
        assert_eq!(plan.specs.contains(&spec), n_weights > 0);
        let report = plan.describe(&shape.init(bidi_config(merge), &device));
        let selected = report
            .lines()
            .filter(|l| l.contains("CatLinear.weight") && l.contains("muon[all:8]"))
            .count();
        assert_eq!(selected, n_weights, "{report}");
    }
}

/// An untied projection is one matrix per application. Muon orthogonalises
/// each copy on its own. The plan gives the untied weight to that per-copy
/// update. The report of the plan shows a tiled spec. In a training step, the
/// module optimizer of the plan moves each copy as Muon moves that copy alone.
#[cfg(feature = "optim")]
#[test]
fn muon_updates_an_untied_projection_one_copy_at_a_time() {
    use crate::optim::{MuonPlan, ProjSpec, Segmented, muon_config};
    use burn::optim::{AdamWConfig, Optimizer};

    let device = test_device();
    let n = 3;
    let spec = ProjSpec::block_whole("gate_proj.weight", D_MODEL).tiled();
    let muon = muon_config(0.0).build();
    let segmented = Segmented::new(&spec, muon.clone(), AdamWConfig::new().build(), 1);
    // Panic unless each copy of `updated` is the Muon update of that copy of
    // `w` alone, with the gradient `g` and the learning rate `lr`.
    let assert_each_copy_moves_as_muon = |label: &str, lr: f64, updated: Tensor<2>, w: Tensor<2>, g: Tensor<2>| {
        for (i, ((got, w), g)) in updated.chunk(n, 1).into_iter().zip(w.chunk(n, 1)).zip(g.chunk(n, 1)).enumerate() {
            let (want, _) = muon.step(lr, w, g, None);
            let diff = max_rel_diff(got, want);
            assert!(diff < dtype_tol(TOL), "{label}: copy {i} differs by {diff} from the Muon update of that copy alone");
        }
    };

    let w = Tensor::<2>::random([D_MODEL, n * D_MODEL], Distribution::Normal(0.0, 1.0), &device);
    let g = Tensor::<2>::random([D_MODEL, n * D_MODEL], Distribution::Normal(0.0, 1.0), &device);
    let (updated, _) = segmented.step(1e-2, w.clone(), g.clone(), None);
    assert_each_copy_moves_as_muon("Segmented", 1e-2, updated, w, g);

    let device = device.autodiff();
    let config = block_config().with_untied(vec![RefUntied::GateProj]);
    let layers = LayersBuilder {
        n_virtual_layers: Some((n, Schedule::Cyclic)),
        blocks: vec![config.clone()],
        ..layers_builder(1)
    }
    .init(&device);
    let plan = MuonPlan::new(BlockConfig::muon_projections(&config));
    let report = plan.describe(&layers);
    assert!(
        report
            .lines()
            .any(|l| l.contains("gate_proj.weight") && l.contains("muon[all:8]×3")),
        "{report}",
    );

    // One training step through the module optimizer of the plan. Muon of
    // the whole tensor gives an update that differs from Muon of each copy.
    // The difference grows with the learning rate. At a learning rate of 1,
    // it is above the fp16 tolerance.
    let lr = 1.0;
    let gate_proj = |layers: &Layers<RefBlock>| layers.real_layers[0].block.gate_proj.weight.val();
    let (y, _) = layers.forward(randn3(1, 4, &device), None, (), None, None);
    let grads = y.sum().backward();
    let w = gate_proj(&layers).inner();
    let g = gate_proj(&layers).grad(&grads).expect("the untied weight gets a gradient");
    let grads = GradientsParams::from_grads(grads, &layers);
    let mut optim = plan.build(&AdamWConfig::new().into(), &muon_config(0.0));
    let stepped = gate_proj(&optim.step(lr, layers, grads)).inner();
    assert_each_copy_moves_as_muon("the training step", lr, stepped.clone(), w, g);

    // The copies start tied. Each application gives its copy its own
    // gradient, so the copies part.
    let copies = stepped.chunk(n, 1);
    let diff = max_abs_diff(copies[0].clone(), copies[1].clone());
    assert!(diff > dtype_tol(TOL), "copies 0 and 1 differ by {diff} after the training step: they stay tied");
}

/// Panic unless `spec` selects both inner passes of a 1-layer bidirectional
/// stack under `scope`.
fn assert_bidi_passes_selected(spec: &ProjSpec, params: &[FloatParam], scope: &str) {
    let hits = selected(spec, params);
    assert_eq!(hits.len(), 2, "the spec `{}` selects one inner block for each pass", spec.path);
    for pass in ["real_layers.0.block.straight.", "real_layers.0.block.reversed."] {
        let prefix = format!("{scope}{pass}");
        assert!(
            hits.iter().any(|param| param.path.starts_with(&prefix)),
            "the spec `{}` does not select the inner block under `{prefix}`",
            spec.path,
        );
    }
}

/// A bidirectional block holds one inner block for each pass, under the
/// `block.` of its layer. Each block spec of the plan selects each of the two
/// inner blocks once. A bidirectional stack holds no I/O weight.
#[test]
fn bidi_plan_fits_the_model() {
    let device = test_device();
    let shape = NetworkShape::new(1);
    let plan = shape.muon_plan(&bidi_config(OutputMergeConfig::CatLinear));
    let params = float_params(&shape.init(bidi_config(OutputMergeConfig::CatLinear), &device));

    for spec in plan.specs.iter().filter(|spec| spec.scope == ProjScope::Block) {
        assert_bidi_passes_selected(spec, &params, "");
    }
    assert_plan_fits(&plan, &params);
}

/// The plan of a vocab network holds the feed-forward of each of its layers.
/// It leaves the embedding and the LM head on the fallback optimizer.
#[test]
fn vocab_plan_holds_the_mlp() {
    let device = test_device();
    let shape = VocabShape::new(20, NetworkShape::new(2).with_mlp(Some(mlp()))).with_missing_lm_head(false);
    let plan = shape.stack.muon_plan(&block_config());
    let params = float_params(&shape.init(block_config(), &device));

    let n_block_specs = BlockConfig::muon_projections(&block_config()).len();
    assert_eq!(plan.specs.len(), n_block_specs + 2, "the feed-forward adds 2 specs");
    for path in ["mlp.fc1.weight", "mlp.fc2.weight"] {
        let spec = plan.specs.iter().find(|spec| spec.path == path).unwrap_or_else(|| panic!("the plan has no {path} spec"));
        assert_eq!(selected(spec, &params).len(), 2, "{path}");
    }
    assert_plan_fits(&plan, &params);
    assert_plan_selects_no_io_weight(&plan, &params);
}

/// The module optimizer of a plan has one group for each spec that Muon owns,
/// over the fallback optimizer. A spec that selects a weight of rank 1 or 3
/// gives that weight to Muon, and Muon panics in the training step.
#[test]
fn build_assembles_groups_without_panicking() {
    let device = test_device().autodiff();
    let model = LatentShape::new(2, 2, NetworkShape::new(1)).init(block_config(), &device);
    let mut optim = fused_plan().build(&AdamWConfig::new().into(), &muon_config(1e-4));

    // One training step over the whole model: each parameter goes through the
    // optimizer of its group.
    let x = Tensor::random([1, 8, 2], Distribution::Default, &device);
    let (y, _) = model.forward(x, None, (), None, None);
    let grads = GradientsParams::from_grads(y.sum().backward(), &model);
    let _model = optim.step(1e-3, model, grads);
}

/// The module optimizer makes a round trip through its bytes. On the reload,
/// each parameter returns to its group, and each sub-projection receives the
/// state of its own optimizer again. So the training continues as it does
/// without the round trip.
#[test]
fn module_optimizer_state_round_trips_through_a_record() {
    let device = test_device().autodiff();
    let lr = 1e-3;
    let (plan, fallback, muon) = (fused_plan(), AdamWConfig::new().into(), muon_config(1e-4));
    let model = LatentShape::new(2, 2, NetworkShape::new(1)).init(block_config(), &device);
    // Two inputs, so that the second training step has a gradient of its own.
    let [first_x, second_x] = [0, 1].map(|_| Tensor::<3>::random([1, 8, 2], Distribution::Default, &device));

    let train_step = |model: LatentNetwork<RefBlock>, optim: &mut ModuleOptimizer, x: &Tensor<3>| {
        let (y, _) = model.forward(x.clone(), None, (), None, None);
        let grads = GradientsParams::from_grads(y.sum().backward(), &model);
        optim.step(lr, model, grads)
    };
    let in_proj = |model: &LatentNetwork<RefBlock>| model.layers.real_layers[0].block.in_proj.weight.val();

    // Two optimizers take the same first training step.
    let (mut live, mut twin) = (plan.build(&fallback, &muon), plan.build(&fallback, &muon));
    let stepped = train_step(model.clone(), &mut live, &first_x);
    let _ = train_step(model, &mut twin, &first_x);

    let bytes = live.into_bytes().expect("serialize");
    let mut reloaded = plan.build(&fallback, &muon).from_bytes(bytes).expect("deserialize");
    let mut fresh = plan.build(&fallback, &muon);

    // The optimizer update of the second training step, in units of the
    // learning rate.
    let before = in_proj(&stepped);
    let update = |optim: &mut ModuleOptimizer| (in_proj(&train_step(stepped.clone(), optim, &second_x)) - before.clone()) / lr;
    let (from_record, from_twin, from_scratch) = (update(&mut reloaded), update(&mut twin), update(&mut fresh));

    let diff = max_rel_diff(from_record.clone(), from_twin);
    assert!(diff < dtype_tol(1e-5), "the reloaded optimizer and the live one differ: {diff}");
    let diff = max_rel_diff(from_record, from_scratch);
    assert!(diff > dtype_tol(1e-3), "the record holds no state: its update equals a first update ({diff})");
}

/// The report has one line for each parameter, and a last line with the
/// share of Muon. The line of a fused projection lists its sub-projections,
/// with `*` on each one that the fallback optimizer owns.
#[test]
fn describe_reports_every_parameter() {
    let device = test_device();
    let model = LatentShape::new(1, 10, NetworkShape::new(2)).init(block_config(), &device);

    let report = fused_plan().describe(&model);

    assert_eq!(report.lines().count(), float_params(&model).len() + 1, "{report}");
    assert_eq!(report.matches("muon[value:6 scale:2*]").count(), 2, "{report}");
    assert!(report.contains("on muon:"), "{report}");
}

/// The scope of each spec of `plan` with the path `path`, in the order of the
/// plan.
fn scopes_of<'a>(plan: &'a MuonPlan, path: &str) -> Vec<&'a [String]> {
    plan.specs.iter().filter(|spec| spec.path == path).map(|spec| spec.within.as_slice()).collect()
}

/// The per-layer plan of the mixed stack of `per_layer.rs`, with an untied
/// `gate_proj` in the `Left` config only. Real layers 0 and 1 hold 3 and 2
/// copies of `gate_proj`, and real layers 2 and 3 hold 1 each. One path then
/// has two column layouts. The scope of each real layer gives each weight the
/// spec of its own layer. The module optimizer of the plan takes one training
/// step.
#[test]
fn a_per_layer_plan_scopes_each_real_layer() {
    use super::per_layer::{left_config, mixed_blocks, mixed_shape};

    let device = test_device().autodiff();
    let blocks = mixed_blocks(left_config().with_untied(vec![RefUntied::GateProj]));
    let shape = LatentShape::new(D_MODEL, D_MODEL, mixed_shape());
    let plan = shape.stack.muon_plan_of(&blocks);
    let model = shape.init_of(blocks, &device);
    let params = float_params(&model);

    let gate_projs: Vec<&FloatParam> = params.iter().filter(|param| param.path.ends_with("gate_proj.weight")).collect();
    assert_eq!(gate_projs.len(), 4, "one gate_proj for each real layer");
    for param in gate_projs {
        let n_specs = plan
            .specs
            .iter()
            .filter(|spec| selected(spec, &params).iter().any(|hit| hit.id == param.id))
            .count();
        assert_eq!(n_specs, 1, "{} has {n_specs} specs", param.path);
    }
    let tiled: Vec<(&[String], bool)> = plan
        .specs
        .iter()
        .filter(|spec| spec.path == "gate_proj.weight")
        .map(|spec| (spec.within.as_slice(), spec.tiled))
        .collect();
    let want: [(&[String], bool); 4] = [
        (&["real_layers.0.".to_string()], true),
        (&["real_layers.1.".to_string()], true),
        (&["real_layers.2.".to_string()], false),
        (&["real_layers.3.".to_string()], false),
    ];
    assert_eq!(tiled, want);

    let report = plan.describe(&model);
    for (path, owner) in [
        ("real_layers.0.block.Left.gate_proj.weight", "muon[all:8]×3"),
        ("real_layers.1.block.Left.gate_proj.weight", "muon[all:8]×2"),
        ("real_layers.2.block.Right.gate_proj.weight", "muon[all:8]"),
        ("real_layers.3.block.Right.gate_proj.weight", "muon[all:8]"),
    ] {
        assert!(
            report.lines().any(|line| line.contains(path) && line.ends_with(owner)),
            "the report gives `{path}` no `{owner}`: {report}",
        );
    }
    assert_plan_fits(&plan, &params);
    assert_plan_selects_no_io_weight(&plan, &params);

    let mut optim = plan.build(&AdamWConfig::new().into(), &muon_config(0.0));
    let x = Tensor::random([1, 4, D_MODEL], Distribution::Default, &device);
    let (y, _) = model.forward(x, None, ((), ()), None, None);
    let grads = GradientsParams::from_grads(y.sum().backward(), &model);
    let _model = optim.step(1e-3, model, grads);
}

/// Under a feed-forward mask, the per-layer plan has feed-forward specs for
/// the real layers with a feed-forward only. Each one selects the one weight
/// of its own real layer.
#[test]
fn a_per_layer_plan_scopes_each_feed_forward() {
    use super::per_layer::{MASK, left_config, mixed_blocks, mixed_shape};

    let device = test_device();
    let blocks = mixed_blocks(left_config());
    let shape = VocabShape::new(20, mixed_shape().with_mlp_layers(Some(MASK.to_vec())));
    let plan = shape.stack.muon_plan_of(&blocks);
    let params = float_params(&shape.init_of(blocks, &device));

    for path in ["mlp.fc1.weight", "mlp.fc2.weight"] {
        let want: [&[String]; 2] = [&["real_layers.2.".to_string()], &["real_layers.3.".to_string()]];
        assert_eq!(scopes_of(&plan, path), want, "{path}");
    }
    for spec in plan.specs.iter().filter(|spec| spec.path == "mlp.fc1.weight") {
        assert_eq!(selected(spec, &params).len(), 1, "the spec of {:?} selects one weight", spec.within);
    }
    assert_plan_fits(&plan, &params);
    assert_plan_selects_no_io_weight(&plan, &params);
}

/// Assert every bidirectional stack in `stacks` has two-pass block specs and
/// the expected `CatLinear.weight` spec count in `plan`.
fn assert_bidi_hnet_stack_specs(plan: &MuonPlan, params: &[FloatParam], stacks: &[(&str, bool)]) {
    for &(scope, has_cat_linear) in stacks {
        let block_specs: Vec<_> = plan
            .specs
            .iter()
            .filter(|s| s.scope == ProjScope::Block && s.within.iter().any(|w| w == scope))
            .collect();
        assert!(!block_specs.is_empty(), "scope `{scope}` has no block specs");
        for spec in block_specs {
            assert_bidi_passes_selected(spec, params, scope);
        }
        let cat_specs: Vec<_> = plan
            .specs
            .iter()
            .filter(|s| s.path == "CatLinear.weight" && s.within.iter().any(|w| w == scope))
            .collect();
        assert_eq!(cat_specs.len(), usize::from(has_cat_linear), "CatLinear spec count under `{scope}`");
    }
}

/// An H-Net built with bidirectional blocks scopes every block spec to both
/// passes of each stack. It includes `CatLinear.weight` only on `CatLinear`
/// merges. Routers, residuals, width pads and `init_smooth` stay on the
/// fallback optimizer. `ModuleOptimizer` runs a training step over the plan.
#[test]
fn bidi_hnet_plan_fits_the_model() {
    let device = test_device().autodiff();
    let stage0 = HNetStageShape::with_stacks(NetworkShape::new(1), NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::Cosine)
        .with_learnable_init_smooth(true)
        .with_force_last(true);
    let stage1 = HNetStageShape::with_stacks(NetworkShape::new(1), NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::Predictor)
        .with_force_last(true);
    let shape = HNetShape::new(vec![stage0, stage1], NetworkShape::new(1));
    let stage_blocks = [
        BidiBlockConfig::new(RefBlockConfig::new(D_MODEL), OutputMergeConfig::CatLinear),
        BidiBlockConfig::new(RefBlockConfig::new(D_MODEL + 2), OutputMergeConfig::Mean),
    ];
    let main_block = BidiBlockConfig::new(RefBlockConfig::new(D_MODEL + 4), OutputMergeConfig::CatLinear);

    let plan = shape.muon_plan(&stage_blocks, &main_block);
    let model = shape.init(&stage_blocks, &main_block, &device);
    let params = float_params(&model);
    assert_plan_fits(&plan, &params);

    assert_bidi_hnet_stack_specs(
        &plan,
        &params,
        &[
            ("stages.0.encoder.", true),
            ("stages.0.decoder.", true),
            ("stages.1.encoder.", false),
            ("stages.1.decoder.", false),
            ("main.layers.", true),
        ],
    );

    let report = plan.describe(&model);
    let line = |path: &str| {
        report
            .lines()
            .find(|l| l.contains(path))
            .unwrap_or_else(|| panic!("no line for `{path}` in\n{report}"))
            .to_string()
    };
    assert!(line("stages.0.encoder.real_layers.0.block.merge.CatLinear.weight").ends_with("muon[all:8]"));
    assert!(line("stages.0.encoder.real_layers.0.block.merge.CatLinear.bias").ends_with("fallback"));
    assert!(line("main.layers.real_layers.0.block.merge.CatLinear.weight").ends_with("muon[all:12]"));
    for fallback_path in [
        "stages.0.router.Cosine.q_proj.weight",
        "stages.0.router.Cosine.k_proj.weight",
        "stages.0.init_smooth",
        "stages.0.residual_proj.weight",
        "stages.1.pad_dimension",
        "stages.1.router.Predictor.proj.weight",
        "stages.1.router.Predictor.proj.bias",
        "stages.1.residual_proj.weight",
        "main.pad_dimension",
    ] {
        assert!(line(fallback_path).ends_with("fallback"), "`{fallback_path}` must stay on fallback");
    }

    let mut optim = plan.build(&AdamWConfig::new().into(), &muon_config(1e-4));
    let (y, _, _) = model.forward(randn3(1, 6, &device), None, ((), ()), None);
    let grads = GradientsParams::from_grads(y.sum().backward(), &model);
    let _model = optim.step(1e-3, model, grads);
}

/// A decoder-less bidirectional H-Net omits every absent decoder from its
/// Muon plan and scopes encoder and main weights cleanly. It keeps routers
/// and `init_smooth` on the fallback optimizer and runs a training step
/// through `forward_main`.
#[test]
fn decoderless_bidi_hnet_plan_fits_the_model() {
    let device = test_device().autodiff();
    let stage0 = HNetStageShape::new(NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::Cosine)
        .with_learnable_init_smooth(true)
        .with_force_last(true)
        .with_downsample_grad(DownsampleGrad::SmoothDownsampled);
    let stage1 = HNetStageShape::new(NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::Predictor)
        .with_force_last(true)
        .with_downsample_grad(DownsampleGrad::ScaleKeptSte);
    let shape = HNetShape::new(vec![stage0, stage1], NetworkShape::new(1));
    let stage_blocks = [
        BidiBlockConfig::new(RefBlockConfig::new(D_MODEL), OutputMergeConfig::CatLinear),
        BidiBlockConfig::new(RefBlockConfig::new(D_MODEL + 2), OutputMergeConfig::Mean),
    ];
    let main_block = BidiBlockConfig::new(RefBlockConfig::new(D_MODEL + 4), OutputMergeConfig::CatLinear);

    let plan = shape.muon_plan(&stage_blocks, &main_block);
    let model = shape.init(&stage_blocks, &main_block, &device);
    let params = float_params(&model);
    assert_plan_fits(&plan, &params);

    for spec in &plan.specs {
        assert!(
            !spec.within.iter().any(|w| w.contains(".decoder.")),
            "decoder-less plan must omit decoder scope: {:?}",
            spec.within,
        );
    }

    assert_bidi_hnet_stack_specs(
        &plan,
        &params,
        &[
            ("stages.0.encoder.", true),
            ("stages.1.encoder.", false),
            ("main.layers.", true),
        ],
    );

    let report = plan.describe(&model);
    assert!(!report.contains(".decoder."), "unexpected decoder path in:\n{report}");
    assert!(!report.contains("residual_proj"), "unexpected residual_proj path in:\n{report}");
    let line = |path: &str| {
        report
            .lines()
            .find(|l| l.contains(path))
            .unwrap_or_else(|| panic!("no line for `{path}` in\n{report}"))
            .to_string()
    };
    for fallback_path in [
        "stages.0.router.Cosine.q_proj.weight",
        "stages.0.router.Cosine.k_proj.weight",
        "stages.0.init_smooth",
        "stages.1.pad_dimension",
        "stages.1.router.Predictor.proj.weight",
        "stages.1.router.Predictor.proj.bias",
        "main.pad_dimension",
    ] {
        assert!(line(fallback_path).ends_with("fallback"), "`{fallback_path}` must stay on fallback");
    }

    let mut optim = plan.build(&AdamWConfig::new().into(), &muon_config(1e-4));
    let (y_main, _, _, _) = model.forward_main(randn3(1, 6, &device), None, ((), ()), None);
    let grads = GradientsParams::from_grads(y_main.sum().backward(), &model);
    let _model = optim.step(1e-3, model, grads);
}
