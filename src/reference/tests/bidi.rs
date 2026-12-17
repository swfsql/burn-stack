//! The bidirectional block against its inner blocks, and the bidirectional
//! stack: the mechanisms of a layer stack, its merges and its ignored
//! residuals.

use super::*;
use crate::modules::NetworkShape;
use crate::modules::bidi::{BidiBlock, BidiCache, OutputMerge};
use crate::utils::InitPolicy;

/// The tolerance of a comparison of a bidirectional block with its inner
/// blocks. Both sides run the same ops, so only the rounding can differ.
const ROUNDING_TOL: f32 = 1e-6;

/// Panic unless `diff` is in [`ROUNDING_TOL`].
fn assert_rounding(diff: f32, what: &str) {
    let tol = dtype_tol(ROUNDING_TOL);
    assert!(diff <= tol, "{what} differ by {diff}. The tolerance is {tol}.");
}

/// Panic unless `block` gives the merge of its two passes, computed from its
/// inner blocks. `reversed` is the inner block of the reversed pass. The
/// straight pass runs the straight block on `x`. The reversed pass runs
/// `reversed` on the flip of `x`, and its output flips back.
///
/// Each pass starts from its own cache. The check runs from the fresh cache
/// and from two warm caches. The returned caches are those of the two inner
/// calls.
fn assert_merges_both_passes(block: &BidiBlock<RefBlock>, reversed: &RefBlock, device: &Device) {
    let x = randn3(2, 5, device);
    let warm = |inner: &RefBlock| inner.block_forward(randn3(2, 3, device), inner.fresh_cache(2, device), (), None).1;
    let warm = BidiCache { straight: warm(&block.straight), reversed: warm(reversed) };
    for (label, cache) in [("from the fresh cache", block.fresh_cache(2, device)), ("from two warm caches", warm)] {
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
    assert_rounding(max_rel_diff(y_cut.clone(), y_whole), "the outputs of a stack with a cut and with no cut");
    let diff = crate::block_contract::cache_diff(caches_cut, caches_whole);
    assert_rounding(diff, "the final caches of a stack with a cut and with no cut");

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

/// Two forwards of a bidirectional stack over the same input agree. So the
/// straight passes, the reversed passes and the merges hold no hidden
/// randomness. The stack runs 3 virtual layers over 1 real layer with the
/// `Stretched` layer schedule.
#[test]
fn bidi_virtual_forward_is_deterministic() {
    let device = test_device();
    let layers = LayersBuilder {
        n_virtual_layers: Some((3, Schedule::Stretched)),
        ..LayersBuilder::new(1, bidi_config(OutputMergeConfig::Mean))
    }
    .init(&device);
    let x = randn3(2, 5, &device);

    let (y0, _) = layers.forward(x.clone(), None, (), None, None);
    let (y1, _) = layers.forward(x, None, (), None, None);

    assert!(max_abs_diff(y0, y1) < dtype_tol(TOL), "two forwards of the same input differ");
}

/// A bidirectional stack can ignore the residual of its first layer and of its
/// last layer. A layer with an ignored residual drops the input skip, and
/// gives its bare merge. With one layer, the stack with the skip gives the
/// stack with no skip plus the input.
///
/// The one layer is the first layer and also the last layer. So a swap of the
/// two flags does not show.
///
/// Each forward below runs the same weights. So the check also fails when a
/// forward draws new weights.
#[test]
fn bidi_ignored_residuals_drop_the_input_skip() {
    let device = test_device();
    let mut layers = LayersBuilder::new(1, bidi_config(OutputMergeConfig::CatLinear)).init(&device);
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
