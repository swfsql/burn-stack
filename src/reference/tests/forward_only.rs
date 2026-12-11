//! A block with no step: [`ForwardOnlyBlock`] implements [`Block`] and not
//! [`CausalBlock`](crate::modules::CausalBlock). The forward path of the
//! containers and the contracts on `Block` take it. So they need only
//! `Block`.

use super::*;
use crate::block_contract::{
    cache_diff, cache_traversal_moves_every_field, cut_keeps_the_outputs_and_the_caches,
    json_round_trip_keeps_the_config, padded_rows_equal_each_row_alone,
    record_round_trip_keeps_the_block, untied_stack_equals_the_stack_of_its_application_views,
};
use crate::modules::bidi::BidiBlock;
use crate::modules::hnet::{
    HNet, HNetCaches, HNetMain, HNetShape, HNetStage, HNetStageCache, HNetStageShape,
    HNetVocabNetwork, HNetVocabShape, Router, RouterKind, Routing, RoutingMode, cache::gather_rows,
};
use crate::modules::{Block, BlockConfig, LatentNetwork, Layer, NetworkShape};
use crate::utils::UntiedParam;
use burn::config::Config;

/// The tolerance of the comparisons with [`RefBlock`]. Both run the same
/// recurrence, so only the rounding can differ. It is also the tolerance of
/// the contract tests on `RefBlock`.
const ROUNDING_TOL: f32 = 1e-6;

/// A [`RefBlock`] with only its forward: it implements [`Block`], and not
/// `CausalBlock`.
#[derive(Module, Debug)]
struct ForwardOnlyBlock {
    inner: RefBlock,
}

impl Block for ForwardOnlyBlock {
    type Cache = RefCache;
    type Options = ();

    fn block_forward(
        &self,
        x_bsd: Tensor<3>,
        cache: RefCache,
        options: (),
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, RefCache) {
        self.inner.block_forward(x_bsd, cache, options, pad)
    }

    fn zero_cache(&self, batch: usize, device: &Device) -> RefCache {
        self.inner.zero_cache(batch, device)
    }

    fn untied_params(&self) -> Vec<UntiedParam> {
        self.inner.untied_params()
    }
}

/// Config for [`ForwardOnlyBlock`].
#[derive(Config, Debug)]
struct ForwardOnlyBlockConfig {
    inner: RefBlockConfig,
}

impl BlockConfig for ForwardOnlyBlockConfig {
    type Block = ForwardOnlyBlock;

    fn d_model(&self) -> usize {
        self.inner.d_model
    }

    fn init_block(&self, device: &Device) -> ForwardOnlyBlock {
        ForwardOnlyBlock { inner: self.inner.init_block(device) }
    }

    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<crate::optim::ProjSpec> {
        self.inner.muon_projections()
    }
}

/// `layer` with the same weights, around its block with only the forward.
fn forward_only_layer(layer: Layer<RefBlock>) -> Layer<ForwardOnlyBlock> {
    let Layer { norm, block, norm2, mlp, untied, n_applications } = layer;
    Layer { norm, block: ForwardOnlyBlock { inner: block }, norm2, mlp, untied, n_applications }
}

/// `layers` with the same weights, over its blocks with only the forward.
fn forward_only_stack(layers: Layers<RefBlock>) -> Layers<ForwardOnlyBlock> {
    let Layers {
        n_real_layers,
        n_virtual_layers,
        real_layers,
        ignore_first_residual,
        ignore_last_residual,
        residuals,
        class_latents,
        class_latents_emb,
        grad_horizon,
    } = layers;
    Layers {
        n_real_layers,
        n_virtual_layers,
        real_layers: real_layers.into_iter().map(forward_only_layer).collect(),
        ignore_first_residual,
        ignore_last_residual,
        residuals,
        class_latents,
        class_latents_emb,
        grad_horizon,
    }
}

/// `net` with the same weights, over its blocks with only the forward.
fn forward_only_network(net: LatentNetwork<RefBlock>) -> LatentNetwork<ForwardOnlyBlock> {
    let LatentNetwork { in_proj, layers, norm_f, out_proj, class_tokens, class_tokens_emb } = net;
    LatentNetwork { in_proj, layers: forward_only_stack(layers), norm_f, out_proj, class_tokens, class_tokens_emb }
}

/// `stage` with the same weights, over its blocks with only the forward.
fn forward_only_stage(stage: HNetStage<RefBlock>) -> HNetStage<ForwardOnlyBlock> {
    let HNetStage {
        pad_dimension,
        encoder,
        encoder_norm,
        router,
        routing_mode,
        force_last,
        init_smooth,
        residual_proj,
        decoder,
        decoder_norm,
    } = stage;
    HNetStage {
        pad_dimension,
        encoder: forward_only_stack(encoder),
        encoder_norm,
        router,
        routing_mode,
        force_last,
        init_smooth,
        residual_proj,
        decoder: forward_only_stack(decoder),
        decoder_norm,
    }
}

/// `main` with the same weights, over its blocks with only the forward.
fn forward_only_main(main: HNetMain<RefBlock>) -> HNetMain<ForwardOnlyBlock> {
    let HNetMain { pad_dimension, layers, norm } = main;
    HNetMain { pad_dimension, layers: forward_only_stack(layers), norm }
}

/// `net` with the same weights, over its blocks with only the forward.
fn forward_only_hnet(net: HNet<RefBlock, RefBlock>) -> HNet<ForwardOnlyBlock, ForwardOnlyBlock> {
    let HNet { stages, main, chunk_multiple, smooth_scan_block } = net;
    HNet {
        stages: stages.into_iter().map(forward_only_stage).collect(),
        main: forward_only_main(main),
        chunk_multiple,
        smooth_scan_block,
    }
}

/// `net` with the same weights, over its blocks with only the forward.
fn forward_only_hnet_vocab(
    net: HNetVocabNetwork<RefBlock, RefBlock>,
) -> HNetVocabNetwork<ForwardOnlyBlock, ForwardOnlyBlock> {
    let HNetVocabNetwork {
        embedding,
        flag_embedding,
        hnet,
        lm_head,
        flag_head,
        start_emb,
        force_end_on_start,
    } = net;
    HNetVocabNetwork {
        embedding,
        flag_embedding,
        hnet: forward_only_hnet(hnet),
        lm_head,
        flag_head,
        start_emb,
        force_end_on_start,
    }
}

/// Re-type `HNetCaches<ForwardOnlyBlock, ForwardOnlyBlock>` as
/// `HNetCaches<RefBlock, RefBlock>` (both hold `RefCache`) for `cache_diff`.
fn as_ref_hnet_caches(
    caches: HNetCaches<ForwardOnlyBlock, ForwardOnlyBlock>,
) -> HNetCaches<RefBlock, RefBlock> {
    HNetCaches {
        stages: caches
            .stages
            .into_iter()
            .map(|s| HNetStageCache {
                encoder: s.encoder,
                router: s.router,
                smooth_bd: s.smooth_bd,
                decoder: s.decoder,
            })
            .collect(),
        main: caches.main,
    }
}

/// Extract the bools of a mask tensor in row-major order.
fn bools<const D: usize>(mask: Tensor<D, Bool>) -> Vec<bool> {
    mask.int().into_data().try_into_vec_as::<i64>().unwrap().into_iter().map(|v| v != 0).collect()
}

/// Panic unless the routing of each stage in `got` matches `want`.
fn assert_same_routing(want: &[Routing], got: &[Routing], label: &str) {
    let tol = dtype_tol(ROUNDING_TOL);
    assert_eq!(got.len(), want.len(), "{label}: the stage counts differ");
    for (s, (want, got)) in want.iter().zip(got).enumerate() {
        let diff = max_rel_diff(got.prob_bs.clone(), want.prob_bs.clone());
        assert!(diff <= tol, "{label}: stage {s} probabilities differ by {diff}. The tolerance is {tol}.");
        assert_eq!(bools(got.kept_bs.clone()), bools(want.kept_bs.clone()), "{label}: stage {s} kept masks differ");
        match (&want.pad_bs, &got.pad_bs) {
            (None, None) => {}
            (Some(w), Some(g)) => assert_eq!(bools(g.clone()), bools(w.clone()), "{label}: stage {s} pad masks differ"),
            _ => panic!("{label}: stage {s} pad presence differs"),
        }
    }
}

/// Panic unless the outputs and the final caches of a run of the blocks with
/// only the forward match those of [`RefBlock`].
fn assert_same_run(want: (Tensor<3>, Vec<RefCache>), got: (Tensor<3>, Vec<RefCache>), label: &str) {
    let tol = dtype_tol(ROUNDING_TOL);
    let diff = max_rel_diff(got.0, want.0);
    assert!(diff <= tol, "{label}: the outputs differ by {diff}. The tolerance is {tol}.");
    let diff = cache_diff(got.1, want.1);
    assert!(diff <= tol, "{label}: the final caches differ by {diff}. The tolerance is {tol}.");
}

/// A stack with a cut before its last layer runs blocks with only the
/// forward. Layer 0 runs on the inner backend, through the backend hop of
/// the gradient horizon.
#[test]
fn a_stack_with_a_cut_runs_a_block_without_a_step() {
    let device = test_device().autodiff();
    let reference = LayersBuilder { grad_horizon: Some(GradHorizon::last(1, 2)), ..layers_builder(2) }.init(&device);
    let forward_only = forward_only_stack(reference.clone());
    let x = randn3(2, 7, &device);

    let want = reference.forward(x.clone(), None, (), None, None);
    let got = forward_only.forward(x, None, (), None, None);
    assert_same_run(want, got, "a stack with a cut");
}

/// A latent network runs blocks with only the forward. Its class token, the
/// class latent of its stack and the right padding of row 1 go through the
/// forward path.
#[test]
fn a_latent_network_runs_a_block_without_a_step() {
    let device = test_device();
    let reference = latent_network(vec![ClassToken::Start], vec![ClassLatent::Start], &device);
    let forward_only = forward_only_network(reference.clone());
    let x = latent_input(2, 7, &device);
    let pad_bs = Tensor::<2, Int>::from_ints([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1]], &device).bool();

    let want = reference.forward(x.clone(), None, (), None, Some(pad_bs.clone()));
    let got = forward_only.forward(x, None, (), None, Some(pad_bs));
    assert_same_run(want, got, "a latent network");
}

/// A block with only the forward keeps each contract on `Block`, tied and
/// untied.
#[test]
fn a_block_without_a_step_keeps_the_contracts_on_block() {
    let untied = RefBlockConfig::new(D_MODEL).with_untied(vec![RefUntied::Decay, RefUntied::GateProj]);
    for inner in [RefBlockConfig::new(D_MODEL), untied] {
        let config = ForwardOnlyBlockConfig::new(inner);
        padded_rows_equal_each_row_alone(&config, (), ROUNDING_TOL);
        record_round_trip_keeps_the_block(&config, (), ROUNDING_TOL);
        json_round_trip_keeps_the_config(&config, (), ROUNDING_TOL);
        cache_traversal_moves_every_field(&config, (), ROUNDING_TOL);
        untied_stack_equals_the_stack_of_its_application_views(&config, (), ROUNDING_TOL);
        cut_keeps_the_outputs_and_the_caches(&config, (), ROUNDING_TOL);
        #[cfg(feature = "optim")]
        crate::block_contract::muon_projections_name_existing_rank_2_weights(&config, (), ROUNDING_TOL);
        #[cfg(feature = "optim")]
        crate::block_contract::muon_projections_select_only_weights_of_the_block(&config, (), ROUNDING_TOL);
    }
}

/// An H-Net runs blocks with only the forward in both `Start` and `End` modes.
/// Outputs, caches from `zero_caches` and `forward`, and routing masks match
/// the `RefBlock` H-Net. `HNetVocabNetwork::forward` and `forward_opened`
/// match as well.
#[test]
fn an_hnet_runs_a_block_without_a_step() {
    let device = test_device();
    let pad_bs = Tensor::<2, Int>::from_ints([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1]], &device).bool();
    let x = randn3(2, 7, &device);
    let tol = dtype_tol(ROUNDING_TOL);

    for mode in [RoutingMode::Start, RoutingMode::End] {
        let stage = HNetStageShape::new(NetworkShape::new(2), NetworkShape::new(2))
            .with_routing_mode(mode)
            .with_learnable_init_smooth(true);
        let hnet_shape = HNetShape::new(vec![stage], NetworkShape::new(2))
            .with_chunk_multiple(2)
            .with_smooth_scan_block(4);
        let blocks = [RefBlockConfig::new(D_MODEL)];
        let main = RefBlockConfig::new(D_MODEL + 2);
        let reference = hnet_shape.init(&blocks, &main, &device);
        let forward_only = forward_only_hnet(reference.clone());

        let zero_want = reference.zero_caches(2, &device);
        let zero_got = forward_only.zero_caches(2, &device);
        let diff = cache_diff(as_ref_hnet_caches(zero_got.clone()), zero_want.clone());
        assert!(diff <= tol, "{mode:?}: zero caches differ by {diff}. The tolerance is {tol}.");

        let (y_want, c_want, r_want) = reference.forward(x.clone(), Some(zero_want), ((), ()), Some(pad_bs.clone()));
        let (y_got, c_got, r_got) = forward_only.forward(x.clone(), Some(zero_got), ((), ()), Some(pad_bs.clone()));
        let diff = max_rel_diff(y_got, y_want);
        assert!(diff <= tol, "{mode:?}: outputs differ by {diff}. The tolerance is {tol}.");
        let diff = cache_diff(as_ref_hnet_caches(c_got), c_want);
        assert!(diff <= tol, "{mode:?}: final caches differ by {diff}. The tolerance is {tol}.");
        assert_same_routing(&r_want, &r_got, &format!("forward-only HNet {mode:?}"));

        let vocab_shape = HNetVocabShape::new(hnet_shape, 11)
            .with_n_start_embeddings(2)
            .with_force_end_on_start(mode == RoutingMode::End);
        let v_ref = vocab_shape.init(&blocks, &main, &device);
        let v_fwd = forward_only_hnet_vocab(v_ref.clone());
        let ids = Tensor::<2, Int>::random([2, 7], Distribution::Uniform(0.0, 11.0), &device);
        let flags = Tensor::<2, Int>::zeros([2, 7], &device);
        let tokens = Tensor::stack::<3>(vec![ids, flags], 2);

        let (y_want, c_want, r_want) = v_ref.forward(tokens.clone(), None, ((), ()), Some(pad_bs.clone()));
        let (y_got, c_got, r_got) = v_fwd.forward(tokens.clone(), None, ((), ()), Some(pad_bs.clone()));
        assert!(max_rel_diff(y_got, y_want) <= tol, "{mode:?}: vocab forward outputs differ");
        assert!(cache_diff(as_ref_hnet_caches(c_got), c_want) <= tol, "{mode:?}: vocab forward caches differ");
        assert_same_routing(&r_want, &r_got, &format!("forward-only HNetVocab forward {mode:?}"));

        let (y_want, c_want, r_want) = v_ref.forward_opened(tokens.clone(), ((), ()), Some(pad_bs.clone()));
        let (y_got, c_got, r_got) = v_fwd.forward_opened(tokens, ((), ()), Some(pad_bs.clone()));
        assert!(max_rel_diff(y_got, y_want) <= tol, "{mode:?}: vocab forward_opened outputs differ");
        assert!(cache_diff(as_ref_hnet_caches(c_got), c_want) <= tol, "{mode:?}: vocab forward_opened caches differ");
        assert_same_routing(&r_want, &r_got, &format!("forward-only HNetVocab forward_opened {mode:?}"));
    }
}

/// Redraw residual weights and activate any zero-init `Predictor` routers so
/// tests exercise both the residual path and active chunking.
fn activate_bidi_stages(stages: &mut [HNetStage<BidiBlock<RefBlock>>]) {
    for stage in stages {
        stage.residual_proj.weight = stage.residual_proj.weight.clone().map(|w| {
            Tensor::random(w.shape(), Distribution::Normal(0.0, 0.3), &w.device())
                .set_require_grad(w.is_require_grad())
        });
        if let Router::Predictor(pred) = &mut stage.router {
            pred.proj.weight = pred.proj.weight.clone().map(|w| {
                Tensor::random(w.shape(), Distribution::Normal(0.0, 0.8), &w.device())
                    .set_require_grad(w.is_require_grad())
            });
            pred.proj.bias = pred.proj.bias.clone().map(|b| {
                b.map(|t| {
                    Tensor::random(t.shape(), Distribution::Normal(0.0, 0.2), &t.device())
                        .set_require_grad(t.is_require_grad())
                })
            });
        }
    }
}

/// A bidirectional 1-D H-Net (`BidiBlock<RefBlock>`) runs `forward` and
/// `zero_caches` in `Start` and `End` modes, with `Cosine` and `Predictor`
/// routers. Explicit `zero_caches` matches `None`. Right-padded rows match
/// each row run alone on outputs, caches and routing masks. Future tokens
/// affect earlier outputs, and every parameter gets a gradient.
#[test]
fn an_hnet_runs_bidirectional_blocks_in_start_and_end_modes() {
    let device = test_device().autodiff();
    let lens = [9usize, 4, 0];
    let seq = lens[0];
    let pad_bs = Tensor::<1, Int>::arange(0..seq as i64, &device)
        .reshape([1, seq])
        .expand([3, seq])
        .greater_equal(Tensor::<2, Int>::from_data([[9], [4], [0]], &device).expand([3, seq]));
    let x = randn3(3, seq, &device);
    let row_cache = |c: HNetCaches<BidiBlock<RefBlock>, BidiBlock<RefBlock>>, b: usize| {
        let idx = Tensor::<1, Int>::from_data([b as i64], &device);
        gather_rows(c, &idx)
    };

    let cases: [(&str, RoutingMode, RouterKind, OutputMergeConfig); 3] = [
        ("start-cosine", RoutingMode::Start, RouterKind::Cosine, OutputMergeConfig::CatLinear),
        ("end-cosine", RoutingMode::End, RouterKind::Cosine, OutputMergeConfig::Mean),
        ("end-predictor", RoutingMode::End, RouterKind::Predictor, OutputMergeConfig::CatLinear),
    ];

    for (name, mode, kind, merge) in cases {
        let stage0 = HNetStageShape::new(NetworkShape::new(2), NetworkShape::new(2))
            .with_routing_mode(mode)
            .with_router_kind(kind)
            .with_learnable_init_smooth(true)
            .with_force_last(mode == RoutingMode::End);
        let stage1 = HNetStageShape::new(NetworkShape::new(1), NetworkShape::new(1))
            .with_routing_mode(mode)
            .with_router_kind(RouterKind::Cosine)
            .with_force_last(mode == RoutingMode::End);
        let hnet_shape = HNetShape::new(vec![stage0, stage1], NetworkShape::new(2))
            .with_chunk_multiple(2)
            .with_smooth_scan_block(4);
        let stage_blocks = [
            BidiBlockConfig::new(RefBlockConfig::new(D_MODEL), merge.clone()),
            BidiBlockConfig::new(RefBlockConfig::new(D_MODEL + 2), merge.clone()),
        ];
        let main_block = BidiBlockConfig::new(RefBlockConfig::new(D_MODEL + 4), merge);
        let mut net = hnet_shape.init(&stage_blocks, &main_block, &device);
        activate_bidi_stages(&mut net.stages);

        // Explicit `zero_caches` matches `None` on outputs, caches and routing.
        let zero = net.zero_caches(3, &device);
        let (y_none, c_none, r_none) = net.forward(x.clone(), None, ((), ()), Some(pad_bs.clone()));
        let (y_zero, c_zero, r_zero) = net.forward(x.clone(), Some(zero.clone()), ((), ()), Some(pad_bs.clone()));
        assert_same_outputs(y_none.clone(), y_zero, &format!("{name}: zero_caches outputs"));
        let diff = cache_diff(c_zero, c_none.clone());
        assert!(diff <= dtype_tol(ROUNDING_TOL), "{name}: zero_caches final caches differ by {diff}");
        assert_same_routing(&r_none, &r_zero, &format!("{name}: zero_caches routing"));

        // Padded rows match each row run alone on outputs, caches and routing.
        let kept0 = bools(r_none[0].kept_bs.clone());
        let pad0 = bools(pad_bs.clone());
        for (idx, (&k, &p)) in kept0.iter().zip(&pad0).enumerate() {
            assert!(!(k && p), "{name}: stage 0 kept padded position {idx}");
        }
        for (b, &len) in lens.iter().enumerate() {
            if len == 0 {
                let diff = cache_diff(row_cache(c_none.clone(), b), row_cache(zero.clone(), b));
                assert!(diff < dtype_tol(TOL), "{name}: empty row {b} cache changed by {diff}");
                continue;
            }
            if mode == RoutingMode::Start {
                assert!(kept0[b * seq], "{name}: Start mode must keep position 0 of row {b}");
            } else {
                assert!(kept0[b * seq + len - 1], "{name}: End mode with force_last must keep last real position of row {b}");
            }
            let x_b = x.clone().narrow(0, b, 1).narrow(1, 0, len);
            let (y_b, c_b, r_b) = net.forward(x_b, None, ((), ()), None);
            let y_got = y_none.clone().narrow(0, b, 1).narrow(1, 0, len);
            assert_same_outputs(y_b, y_got, &format!("{name}: row {b} outputs"));
            let diff = cache_diff(row_cache(c_none.clone(), b), c_b);
            assert!(diff < dtype_tol(TOL), "{name}: row {b} final caches differ by {diff}");

            let p_got = r_none[0].prob_bs.clone().narrow(0, b, 1).narrow(1, 0, len);
            assert_same_outputs(r_b[0].prob_bs.clone(), p_got, &format!("{name}: row {b} stage 0 probs"));
            let k_got = bools(r_none[0].kept_bs.clone().narrow(0, b, 1).narrow(1, 0, len));
            assert_eq!(k_got, bools(r_b[0].kept_bs.clone()), "{name}: row {b} stage 0 kept mask");
        }

        // Bidirectionality: perturbing the last token changes the output at position 0.
        let x_unpadded = randn3(1, 6, &device);
        let delta = Tensor::<3>::zeros([1, 5, D_MODEL], &device);
        let bump = Tensor::<3>::ones([1, 1, D_MODEL], &device) * 2.0;
        let x_perturbed = x_unpadded.clone() + Tensor::cat(vec![delta, bump], 1);
        let (y_a, _, _) = net.forward(x_unpadded.clone(), None, ((), ()), None);
        let (y_b, _, _) = net.forward(x_perturbed, None, ((), ()), None);
        let pos0_diff = max_abs_diff(y_a.clone().narrow(1, 0, 1), y_b.narrow(1, 0, 1));
        assert!(
            pos0_diff > dtype_tol(1e-4),
            "{name}: position 0 did not react to a change at the last position ({pos0_diff})",
        );

        // Autodiff: every float parameter gets a gradient.
        let (y_ad, _, r_ad) = net.forward(x_unpadded, None, ((), ()), None);
        let loss = y_ad.sum() + r_ad[0].ratio_loss(2.0).sum() + r_ad[1].ratio_loss(2.0).sum();
        let grads = loss.backward();
        for (path, grad) in param_grads(&net, &grads) {
            assert!(grad.is_some(), "{name}: `{path}` got no gradient");
        }
    }

    // Zero-init `Predictor` in `End` mode keeps no position, so the inner
    // bidirectional H-Net skips cleanly and keeps its zero caches.
    let zero_stage = HNetStageShape::new(NetworkShape::new(1), NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::Predictor);
    let zero_shape = HNetShape::new(vec![zero_stage.clone(), zero_stage], NetworkShape::new(1));
    let zero_blocks = [
        BidiBlockConfig::new(RefBlockConfig::new(D_MODEL), OutputMergeConfig::Mean),
        BidiBlockConfig::new(RefBlockConfig::new(D_MODEL), OutputMergeConfig::Mean),
    ];
    let zero_net = zero_shape.init(&zero_blocks, &zero_blocks[0], &device);
    let zero_caches = zero_net.zero_caches(2, &device);
    let (y_skip, c_skip, r_skip) = zero_net.forward(randn3(2, 5, &device), None, ((), ()), None);
    assert_eq!(y_skip.dims(), [2, 5, D_MODEL]);
    assert!(bools(r_skip[0].kept_bs.clone()).iter().all(|&b| !b), "zero-init Predictor keeps no position");
    assert!(
        bools(r_skip[1].pad_bs.clone().expect("inner stage reports absent")).iter().all(|&b| b),
        "skipped inner stage reports all positions absent",
    );
    let main_diff = cache_diff(c_skip.main, zero_caches.main);
    assert!(main_diff <= dtype_tol(ROUNDING_TOL), "skipped main cache changed by {main_diff}");
}
