//! The bidirectional stacks: the pairs, their merges and their ignored
//! residuals.

use super::*;
use crate::modules::bidi::{BidiBlock, BidiBlockConfig, BidiCache, OutputMerge};
use crate::modules::NetworkShape;
use crate::utils::InitPolicy;

/// A bidi stack pairs a straight and a reversed pass. With more virtual than
/// real pairs, the per-pair merge must be indexed by the **real** pair.
#[test]
fn bidi_virtual_pairs_share_the_real_pair_merge() {
    let device = test_device().autodiff();
    let layers = BidiLayersBuilder {
        n_real_layers: 4,
        n_virtual_layers: Some((10, Default::default())),
        block: block_config(),
        ignore_first_residual: false,
        ignore_last_residual: false,
        outputs_merge: vec![OutputMergeConfig::CatLinear; 2],
        class_latents: Vec::new(),
        residuals: ResidualsConfig::Standard,
        untied: Vec::new(),
    }
    .init(&device);
    assert_eq!(layers.outputs_merge.len(), 2, "one merge for each real pair");

    let x = Tensor::random([2, 6, D_MODEL], Distribution::Normal(0.0, 1.0), &device)
        .require_grad();
    let (y, _) = layers.forward(x, None, (), None, None);
    assert_eq!(y.dims(), [2, 6, D_MODEL]);

    let grads = y.sum().backward();
    for pair in &layers.outputs_merge {
        if let crate::modules::OutputMerge::CatLinear(lin) = pair {
            assert!(
                lin.weight.val().grad(&grads).is_some(),
                "both real pairs' merges must be exercised, not dangling",
            );
        }
    }
}

/// Two forwards of a bidirectional stack over the same input agree. So the
/// straight passes, the reversed passes and the merges hold no hidden
/// randomness. The stack runs 6 virtual layers over 2 real layers with the
/// `StridedStretched` layer schedule.
#[test]
fn bidi_virtual_forward_is_deterministic() {
    let device = test_device();
    let layers = BidiLayersBuilder {
        n_real_layers: 2,
        n_virtual_layers: Some((6, BidiSchedule::StridedStretched)),
        block: block_config(),
        ignore_first_residual: false,
        ignore_last_residual: false,
        outputs_merge: OutputMergeConfig::mean(2),
        class_latents: Vec::new(),
        residuals: ResidualsConfig::Standard,
        untied: Vec::new(),
    }
    .init(&device);
    let x = randn3(2, 5, &device);

    let (y0, _) = layers.forward(x.clone(), None, (), None, None);
    let (y1, _) = layers.forward(x, None, (), None, None);

    assert!(max_abs_diff(y0, y1) < dtype_tol(TOL), "two forwards of the same input differ");
}

/// A bidirectional stack can ignore the residual of its first pair and of its
/// last pair. A pair with an ignored residual drops the input skip, and gives
/// its bare merge. With one pair, the stack with the skip gives the stack
/// with no skip plus the input.
///
/// The one pair is the first pair and also the last pair. So a swap of the
/// two flags does not show.
///
/// Each forward below runs the same weights. So the check also fails when a
/// forward draws new weights.
#[test]
fn bidi_ignored_residuals_drop_the_input_skip() {
    let device = test_device();
    let mut layers = BidiLayersBuilder {
        n_real_layers: 2,
        n_virtual_layers: None,
        block: block_config(),
        ignore_first_residual: false,
        ignore_last_residual: false,
        outputs_merge: OutputMergeConfig::cat_linear(2),
        class_latents: Vec::new(),
        residuals: ResidualsConfig::Standard,
        untied: Vec::new(),
    }
    .init(&device);
    let x = randn3(2, 5, &device);
    let (y_skip, _) = layers.forward(x.clone(), None, (), None, None);

    for (first, last) in [(true, false), (false, true), (true, true)] {
        layers.ignore_first_residual = first;
        layers.ignore_last_residual = last;
        let (y_bare, _) = layers.forward(x.clone(), None, (), None, None);
        let label = format!("ignore first {first}, ignore last {last}: the bare merge plus the input");
        assert_same_outputs(y_skip.clone(), y_bare + x.clone(), &label);
    }
}

/// The tolerance of a comparison of a bidirectional block with its inner
/// blocks. Both sides run the same ops, so only the rounding can differ.
const ROUNDING_TOL: f32 = 1e-6;

/// A bidirectional block of [`RefBlock`]s with `merge`.
fn bidi_config(merge: OutputMergeConfig) -> BidiBlockConfig<RefBlockConfig> {
    BidiBlockConfig::new(block_config(), merge)
}

/// Panic unless `diff` is in [`ROUNDING_TOL`].
fn assert_rounding(diff: f32, what: &str) {
    let tol = dtype_tol(ROUNDING_TOL);
    assert!(diff <= tol, "{what} differ by {diff}. The tolerance is {tol}.");
}

/// Panic unless `block` gives the merge of its two passes, computed from its
/// inner blocks. `reversed` is the inner block of the reversed pass. The
/// straight pass runs the straight block on `x`. The reversed pass runs
/// `reversed` on the flip of `x`, and its output flips back. Each pass starts
/// from its own cache. The check runs from the zero cache and from two warm
/// caches. The returned caches are those of the two inner calls.
fn assert_merges_both_passes(block: &BidiBlock<RefBlock>, reversed: &RefBlock, device: &Device) {
    let x = randn3(2, 5, device);
    let warm = |inner: &RefBlock| inner.block_forward(randn3(2, 3, device), inner.zero_cache(2, device), (), None).1;
    let warm = BidiCache { straight: warm(&block.straight), reversed: warm(reversed) };
    for (label, cache) in [("from the zero cache", block.zero_cache(2, device)), ("from two warm caches", warm)] {
        let (y_straight, straight) = block.straight.block_forward(x.clone(), cache.straight.clone(), (), None);
        let (y_reversed, reversed_cache) = reversed.block_forward(x.clone().flip([1]), cache.reversed.clone(), (), None);
        let y_reversed = y_reversed.flip([1]);
        let want = match &block.merge {
            OutputMerge::Mean(_) => (y_straight + y_reversed) / 2,
            OutputMerge::CatLinear(linear) => linear.forward(Tensor::cat(vec![y_straight, y_reversed], 2)),
        };

        let (got, got_cache) = block.block_forward(x.clone(), cache, (), None);
        assert_rounding(max_rel_diff(got, want), &format!("{label}, the outputs of the block and of the merge"));
        let what = format!("{label}, the straight caches of the block and of its inner call");
        assert_rounding(max_rel_diff(got_cache.straight.state_bd, straight.state_bd), &what);
        let what = format!("{label}, the reversed caches of the block and of its inner call");
        assert_rounding(max_rel_diff(got_cache.reversed.state_bd, reversed_cache.state_bd), &what);
    }
}

/// A bidirectional block merges its straight pass and its reversed pass. Each
/// pass runs its own inner block from its own cache. `Mean` gives
/// `(straight(x) + flip(reversed(flip(x)))) / 2`, and `CatLinear` gives its
/// linear map of the two outputs side by side.
#[test]
fn a_bidi_block_merges_its_straight_pass_and_its_reversed_pass() {
    let device = test_device();
    for merge in [OutputMergeConfig::Mean, OutputMergeConfig::CatLinear] {
        let block = bidi_config(merge).init_block(&device);
        let reversed = block.reversed.as_ref().expect("a block with no shared block holds two inner blocks");
        assert_merges_both_passes(&block, reversed, &device);
    }
}

/// Under `shared_block`, a bidirectional block holds one inner block, and
/// both passes run it.
#[test]
fn a_shared_bidi_block_runs_its_one_block_in_both_passes() {
    let device = test_device();
    for merge in [OutputMergeConfig::Mean, OutputMergeConfig::CatLinear] {
        let block = bidi_config(merge).with_shared_block(true).init_block(&device);
        assert!(block.reversed.is_none(), "a shared block holds one inner block");
        assert_merges_both_passes(&block, &block.straight, &device);
    }
}

/// A bidirectional stack is a layer stack, so it gets each mechanism of a
/// layer stack. Here, it has 5 virtual layers over 2 real layers, the
/// feed-forward, the init policy and the gradient horizon `Depth(1)`.
/// Virtual layers 0 to 2 are untracked, so the cut is at virtual layer 3.
///
/// The outputs and the caches equal those of the same stack with no horizon.
/// Each parameter gets a gradient. The init policy draws each weight of the
/// inner blocks with a small standard deviation.
#[test]
fn a_bidi_stack_takes_the_feed_forward_the_init_policy_and_the_gradient_horizon() {
    let device = test_device().autodiff();
    let shape = NetworkShape::new(2)
        .with_n_virtual_layers(Some((5, Schedule::Cyclic)))
        .with_mlp(Some(GatedMlpConfig::new(D_MODEL, 2 * D_MODEL)))
        .with_init(Some(InitPolicy::new()))
        .with_grad_horizon(Some(GradHorizon::Depth(1)));
    let cut = shape.init(bidi_config(OutputMergeConfig::CatLinear), &device);
    let whole = Layers { grad_horizon: None, ..cut.clone() };
    for layer in &cut.real_layers {
        assert!(layer.mlp.is_some(), "each layer has the feed-forward");
        // `InitPolicy::new()` draws from N(0, 0.02²). The default init of
        // Burn draws from U(-0.35, 0.35) for this width.
        let peak = layer.block.straight.in_proj.weight.val().abs().max().into_scalar::<f32>();
        assert!(peak < 0.15, "the init policy did not draw the inner block: its peak weight is {peak}");
    }
    let x = randn3(2, 6, &device);

    let (y_cut, caches_cut) = cut.forward(x.clone(), None, (), None, None);
    let (y_whole, caches_whole) = whole.forward(x, None, (), None, None);
    assert_same_outputs(y_whole, y_cut.clone(), "a stack with a cut and with no cut");
    let diff = crate::block_contract::cache_diff(caches_cut, caches_whole);
    assert!(diff < dtype_tol(TOL), "the final caches of a stack with a cut and with no cut differ by {diff}");

    let grads = y_cut.sum().backward();
    for (path, grad) in param_grads(&cut, &grads) {
        assert!(grad.is_some(), "`{path}` of the stack with a cut gets no gradient");
    }
}

/// Each real layer of a bidirectional stack holds its own merge. With more
/// virtual layers than real layers, the merge of each real layer gets a
/// gradient.
#[test]
fn the_merge_of_each_real_layer_of_a_bidi_stack_trains() {
    let device = test_device().autodiff();
    let layers = LayersBuilder {
        n_virtual_layers: Some((5, Schedule::Cyclic)),
        ..LayersBuilder::new(2, bidi_config(OutputMergeConfig::CatLinear))
    }
    .init(&device);

    let (y, _) = layers.forward(randn3(2, 6, &device), None, (), None, None);
    assert_eq!(y.dims(), [2, 6, D_MODEL]);

    let grads = y.sum().backward();
    for (i, layer) in layers.real_layers.iter().enumerate() {
        let OutputMerge::CatLinear(linear) = &layer.block.merge else {
            panic!("real layer {i} holds no `CatLinear` merge");
        };
        assert!(linear.weight.val().grad(&grads).is_some(), "the merge of real layer {i} gets no gradient");
    }
}

/// The dims of each float parameter of `module`, in the order of its visit.
fn param_dims(module: &impl Module) -> Vec<Vec<usize>> {
    struct Dims(Vec<Vec<usize>>);
    impl ModuleVisitor for Dims {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0.push(param.val().dims().to_vec());
        }
    }
    let mut dims = Dims(Vec::new());
    module.visit(&mut dims);
    dims.0
}

/// Noise on each float parameter, so that no parameter keeps its init value.
struct Noise;

impl ModuleMapper for Noise {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| {
            let noise = Tensor::random(t.shape(), Distribution::Normal(0.0, 0.3), &t.device());
            t + noise
        })
    }
}

/// `old` with the pre-norm of the straight pass of each pair also in its
/// reversed pass, and the `Layers<BidiBlock<_>>` with its weights. `new` is
/// the stack of the builder: each real layer of `new` gets the blocks, the
/// merge and the pre-norm of one real pair of `old`, and `new` gets the
/// residual modules and the class latents of `old`. Under `shared`, each
/// real layer of `old` is one real layer of `new`.
fn copied_into_bidi_blocks(
    mut old: crate::modules::BidiLayers<RefBlock>,
    mut new: Layers<BidiBlock<RefBlock>>,
    shared: bool,
) -> (crate::modules::BidiLayers<RefBlock>, Layers<BidiBlock<RefBlock>>) {
    let per_layer = if shared { 1 } else { 2 };
    assert_eq!(old.real_layers.len(), per_layer * new.real_layers.len(), "the real layer counts do not match");
    assert_eq!(old.outputs_merge.len(), new.real_layers.len(), "the merge counts do not match");
    assert_eq!(param_dims(&old.residuals), param_dims(&new.residuals), "the residual modules do not match");
    for (i, layer) in new.real_layers.iter_mut().enumerate() {
        let straight = &old.real_layers[per_layer * i];
        layer.norm = straight.norm.clone();
        layer.block.straight = straight.block.clone();
        layer.block.reversed = (!shared).then(|| old.real_layers[2 * i + 1].block.clone());
        layer.block.merge = old.outputs_merge[i].clone();
    }
    if !shared {
        for pair in old.real_layers.chunks_mut(2) {
            pair[1].norm = pair[0].norm.clone();
        }
    }
    new.residuals = old.residuals.clone();
    new.class_latents_emb = old.class_latents_emb.clone();
    (old, new)
}

/// A `BidiLayers` and the `Layers<BidiBlock<_>>` with its weights give the
/// same outputs and the same caches. Each case gives the largest difference
/// of the outputs and of the caches.
#[test]
fn the_bidi_layers_and_the_stack_of_bidi_blocks_agree() {
    use crate::modules::{BidiLayers, ResidualsConfig::MultiGate};
    let device = test_device();
    let tol = dtype_tol(1e-5);
    let mgr = MultiGate { n_stream: 2, init_bias: -1.0, init_bias_offset: 0.0, per_virtual_layer: false };
    let latents = vec![ClassLatent::Start, ClassLatent::End, ClassLatent::Middle];
    // (label, old builder, the virtual layers of the new stack, shared, padded)
    let cases: Vec<(&str, BidiLayersBuilder<RefBlockConfig>, Option<(usize, Schedule)>, bool, bool)> = vec![
        ("no layer schedule", old_builder(4, None, ResidualsConfig::Standard, Vec::new()), None, false, false),
        (
            "StridedStretched against Stretched",
            old_builder(4, Some((10, BidiSchedule::StridedStretched)), ResidualsConfig::Standard, Vec::new()),
            Some((5, Schedule::Stretched)),
            false,
            false,
        ),
        (
            "SymmetricCyclic with one real layer against shared_block",
            old_builder(1, Some((6, BidiSchedule::SymmetricCyclic)), ResidualsConfig::Standard, Vec::new()),
            Some((3, Schedule::Cyclic)),
            true,
            false,
        ),
        ("a padded batch", old_builder(4, None, ResidualsConfig::Standard, latents), None, false, true),
        (
            "MGR with ignored first and last residuals",
            BidiLayersBuilder {
                ignore_first_residual: true,
                ignore_last_residual: true,
                ..old_builder(4, Some((8, BidiSchedule::StridedCyclic)), mgr, Vec::new())
            },
            Some((4, Schedule::Cyclic)),
            false,
            false,
        ),
    ];
    for (label, old_builder, n_virtual_layers, shared, padded) in cases {
        let mut old: BidiLayers<RefBlock> = old_builder.init(&device);
        if old.outputs_merge.is_empty() {
            // The builder gives `n_real_layers / 2` merges: none for one real
            // layer. The old stack reads merge 0 for each pair.
            old.outputs_merge = vec![OutputMergeConfig::CatLinear.init(D_MODEL, &device)];
        }
        let old = old.map(&mut Noise);
        let new = LayersBuilder {
            n_virtual_layers,
            ignore_first_residual: old_builder.ignore_first_residual,
            ignore_last_residual: old_builder.ignore_last_residual,
            class_latents: old_builder.class_latents.clone(),
            residuals: old_builder.residuals.clone(),
            ..LayersBuilder::new(
                old.real_layers.len() / if shared { 1 } else { 2 },
                bidi_config(OutputMergeConfig::CatLinear).with_shared_block(shared),
            )
        }
        .init(&device);
        let (old, new) = copied_into_bidi_blocks(old, new, shared);

        let x = randn3(3, 5, &device);
        let pad = padded.then(|| {
            Tensor::<2, Int>::from_ints([[0, 0, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1]], &device).bool()
        });
        let (y_old, caches_old) = old.forward(x.clone(), None, (), None, pad.clone());
        let (y_new, caches_new) = new.forward(x, None, (), None, pad);
        let caches_new: Vec<RefCache> = caches_new.into_iter().flat_map(|c| [c.straight, c.reversed]).collect();
        let y_diff = max_rel_diff(y_new, y_old);
        let cache_diff = crate::block_contract::cache_diff(caches_new, caches_old);
        println!("agreement, {label}: the outputs differ by {y_diff}, the caches by {cache_diff}");
        assert!(y_diff <= tol, "{label}: the outputs differ by {y_diff}. The tolerance is {tol}.");
        assert!(cache_diff <= tol, "{label}: the caches differ by {cache_diff}. The tolerance is {tol}.");
    }
}

/// A `BidiLayers` builder of `n_real_layers` with `CatLinear` merges.
fn old_builder(
    n_real_layers: usize,
    n_virtual_layers: Option<(usize, BidiSchedule)>,
    residuals: ResidualsConfig,
    class_latents: Vec<ClassLatent>,
) -> BidiLayersBuilder<RefBlockConfig> {
    BidiLayersBuilder {
        n_real_layers,
        n_virtual_layers,
        block: block_config(),
        ignore_first_residual: false,
        ignore_last_residual: false,
        outputs_merge: OutputMergeConfig::cat_linear(n_real_layers),
        class_latents,
        residuals,
        untied: Vec::new(),
    }
}
