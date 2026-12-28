//! H-Net over [`RefBlock`]. The tests check the parts against plain loops.
//! They check the whole H-Net against the contract of the containers:
//! forward = step unrolled, windows through the cache and right padding. The
//! checks compare the outputs, the caches and the gradients.

use super::chunk::plan;
use super::smooth::{P_MAX, P_MIN, smooth, smooth_step};
use super::*;
use crate::block_contract::cache_diff;
use crate::modules::{
    ActivationBias, CacheTensors, EitherBlock, EitherBlockConfig, EitherCache, NetworkShape, TensorZip,
    cache_detach,
};
use crate::reference::{RefBlock, RefBlockConfig, RefCache};
use crate::utils::test_helpers::{FixedDraws, dtype_tol, max_abs_diff, max_rel_diff, test_device};
use burn::module::{ModuleVisitor, Param};
use burn::tensor::{Distribution, Gradients, einsum};

type Net = HNet<RefBlock, RefBlock>;

const TOL: f32 = 1e-4;

/// Stage widths (outermost first) and the main width, in `mode`. Two layers
/// per stack.
fn shape_with_mode(n_stages: usize, mode: RoutingMode) -> HNetShape {
    let stack = || NetworkShape::new(2);
    HNetShape::new(
        (0..n_stages)
            .map(|_| HNetStageShape::with_stacks(stack(), stack()).with_routing_mode(mode))
            .collect(),
        stack(),
    )
    .with_smooth_scan_block(4)
}

/// Stage widths (outermost first) and the main width. Two layers per stack.
fn shape(n_stages: usize) -> HNetShape {
    shape_with_mode(n_stages, RoutingMode::Start)
}

/// Redraw the dechunking residual weights on `stages` so tests cover the
/// encoder-to-decoder residual path (zero at init).
fn redraw_residuals<E: Module>(stages: &mut [HNetStage<E>]) {
    for stage in stages {
        if let Some(proj) = &mut stage.residual_proj {
            proj.weight = proj.weight.clone().map(|w| {
                Tensor::random(w.shape(), Distribution::Normal(0.0, 0.3), &w.device())
                    .set_require_grad(w.is_require_grad())
            });
        }
    }
}

/// Build an H-Net from `hnet_shape` with redrawn residual weights, so that
/// tests cover the encoder-to-decoder residual path.
fn init_net(hnet_shape: &HNetShape, widths: &[usize], main: usize, device: &Device) -> Net {
    let blocks: Vec<_> = widths.iter().map(|&d| RefBlockConfig::new(d)).collect();
    let mut net = hnet_shape.init(&blocks, &RefBlockConfig::new(main), device);
    redraw_residuals(&mut net.stages);
    net
}

/// An H-Net whose stages have the widths `widths` and whose main stack has
/// the width `main`. The residual of each stage is redrawn, so that the
/// tests also cover it (it is zero at init).
fn net(widths: &[usize], main: usize, device: &Device) -> Net {
    init_net(&shape(widths.len()), widths, main, device)
}

/// Like [`net`], in [`RoutingMode::End`].
fn end_net(widths: &[usize], main: usize, device: &Device) -> Net {
    init_net(&shape_with_mode(widths.len(), RoutingMode::End), widths, main, device)
}

fn randn<const D: usize>(dims: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::random(dims, Distribution::Normal(0.0, 1.0), device)
}

/// Panic unless each stage keeps a position in at least one row.
///
/// When a stage keeps no position, `forward` does not run the stages inward
/// of it or the main stack, so their parameters get no gradient. A `Masked`
/// step runs them and gets a zero gradient (see
/// `predictor_initial_prob_is_half_and_skips_when_empty`). A test that
/// compares the gradients of the two calls needs this precondition.
fn assert_every_stage_keeps(routing: &[Routing], tag: &str) {
    for (s, r) in routing.iter().enumerate() {
        assert!(
            bools(r.kept_bs.clone()).iter().any(|&b| b),
            "{tag}: stage {s} keeps no position, so `forward` does not run the main stack"
        );
    }
}

/// Panic unless each stage keeps, in at least one row, a position with
/// `pₖ < 1`.
///
/// `ScaleKeptSte` and `SmoothDownsampled` send the task gradient to the router
/// only through `pₖ` of the kept positions. `force_last` sets `pₖ = 1` as a
/// constant (no gradient), and a router `pₖ` that is exactly 1 has a zero
/// slope. When a stage keeps no other position, its router gets a zero
/// gradient, below the `dtype_tol(1e-6)` that the tests ask for. The same
/// helper is in `reference/tests/forward_only.rs`.
fn assert_every_stage_keeps_a_router_decision(routing: &[Routing], tag: &str) {
    for (s, r) in routing.iter().enumerate() {
        let kept = bools(r.kept_bs.clone());
        let p: Vec<f32> = r.prob_bs.clone().into_data().iter::<f32>().collect();
        assert!(
            kept.iter().zip(&p).any(|(&k, &p)| k && p < 1.0),
            "{tag}: stage {s} keeps only positions with p = 1, so its router gets no task gradient"
        );
    }
}

fn bools<const D: usize>(t: Tensor<D, Bool>) -> Vec<bool> {
    t.int().into_data().iter::<i64>().map(|v| v != 0).collect()
}

/// Zero `W_q` on a cosine router so every non-forced position gets `p = 0.5`.
fn zero_cosine_q(router: &mut Router) {
    let Router::Cosine(cosine) = router else {
        panic!("expected a Cosine router");
    };
    cosine.q_proj.weight = cosine.q_proj.weight.clone().map(|w| w.zeros_like());
}

/// `step` unrolled over the positions of `x` (`[batch, sequence, d]`).
fn step_unrolled<E: CausalBlock, M: CausalBlock>(
    net: &HNet<E, M>,
    x: Tensor<3>,
    caches: Option<HNetCaches<E, M>>,
    mode: StepMode,
) -> (Tensor<3>, HNetCaches<E, M>, Vec<Tensor<2, Bool>>)
where
    E::Options: Clone,
    M::Options: Clone,
{
    let [_batch, sequence, _d] = x.dims();
    let mut caches = caches;
    let mut ys = Vec::new();
    let mut kept = Vec::new();
    for t in 0..sequence {
        let (y, c, routing) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, mode);
        caches = Some(c);
        ys.push(y.unsqueeze_dim(1));
        kept.push(routing[0].kept_bs.clone());
    }
    (Tensor::cat(ys, 1), caches.unwrap(), kept)
}

// ---------------------------------------------------------------------------
// The parts
// ---------------------------------------------------------------------------

/// The chunked scan of the smoothing module equals the recurrence, over
/// several scan blocks, from a carry, with absent chunks that hold the state.
/// `smooth_step` equals it too.
#[test]
fn smooth_equals_the_sequential_ema() {
    let device = test_device();
    let [batch, k, d] = [2, 23, 3];
    let x = randn([batch, k, d], &device);
    let p = Tensor::<2>::random([batch, k], Distribution::Uniform(0.0, 1.0), &device);
    let carry = randn([batch, d], &device);
    // Row 1 has 17 real chunks.
    let pad = Tensor::<1, Int>::arange(0..k as i64, &device)
        .reshape([1, k])
        .expand([batch, k])
        .greater_equal(Tensor::<2, Int>::from_data([[k as i64], [17]], &device).expand([batch, k]));

    let got = smooth(x.clone(), p.clone(), Some(pad.clone()), carry.clone(), 5);

    let mut z = carry.clone();
    let mut z_step = carry;
    let mut want = Vec::new();
    for i in 0..k {
        let x_i = x.clone().narrow(1, i, 1).squeeze_dim::<2>(1);
        let p_i = p.clone().narrow(1, i, 1).squeeze_dim::<1>(1);
        let real_i = pad.clone().narrow(1, i, 1).squeeze_dim::<1>(1).bool_not();
        let w = p_i.clone().clamp(P_MIN, P_MAX).mask_fill(real_i.clone().bool_not(), 0.0).unsqueeze_dim(1);
        z = w.clone() * x_i.clone() + (w.neg() + 1.0) * z;
        z_step = smooth_step(x_i, p_i, real_i, z_step);
        want.push(z.clone().unsqueeze_dim(1));
    }
    let want = Tensor::cat(want, 1);
    assert!(max_rel_diff(got.clone(), want) < dtype_tol(TOL));
    let last = got.narrow(1, k - 1, 1).squeeze_dim::<2>(1);
    assert!(max_rel_diff(last, z_step) < dtype_tol(TOL), "the absent chunks hold the last real chunk");
}

/// The cosine distance of hand-set `q`, `k` rows is `(1 − cos)/2`: equal,
/// orthogonal and opposite vectors, two angles between, and a zero `q` (which
/// the `ε` clamp normalizes to zero, so `cos = 0`).
#[test]
fn cos_distance_is_half_of_one_minus_the_cosine() {
    let device = test_device();
    let q_bsd = Tensor::<3>::from_floats(
        [[[1.0, 0.0], [1.0, 0.0], [3.0, 4.0]], [[1.0, 1.0], [0.0, 0.0], [1.0, 2.0]]],
        &device,
    );
    let k_bsd = Tensor::<3>::from_floats(
        [[[2.0, 0.0], [0.0, 2.0], [-3.0, -4.0]], [[1.0, 0.0], [0.0, 3.0], [2.0, 1.0]]],
        &device,
    );
    let cos_bs = [[1.0, 0.0, -1.0], [std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.8]];
    let want_bs = Tensor::<2>::from_floats(cos_bs.map(|row| row.map(|cos| (1.0 - cos) / 2.0)), &device);
    let got_bs = routing::cos_distance(q_bsd, k_bsd);
    assert_eq!(got_bs.dims(), [2, 3]);
    assert!(max_abs_diff(got_bs, want_bs) < dtype_tol(1e-5));
}

/// The plan of a hand-made mask. The test checks the kept positions (packed
/// left) and the inner padding (rounded up to the multiple). It also checks
/// the count of kept positions at or before each position.
#[test]
fn chunk_plan_points_at_the_kept_positions() {
    let device = test_device();
    let b = Tensor::<2, Int>::from_data([[1, 0, 1, 1, 0], [1, 0, 0, 0, 0]], &device).equal_elem(1);
    let p = plan(b.clone(), 1, None);
    assert_eq!(p.len, 3);
    assert!(p.tail_bs.is_none());
    let src: Vec<i64> = p.src_bk.into_data().iter::<i64>().collect();
    assert_eq!(src, vec![0, 2, 3, 0, 0, 0]);
    let upto: Vec<i64> = p.upto_bs.into_data().iter::<i64>().collect();
    assert_eq!(upto, vec![1, 1, 2, 3, 3, 1, 1, 1, 1, 1]);
    assert_eq!(bools(p.pad_bk.unwrap()), vec![false, false, false, false, true, true]);

    let p4 = plan(b, 4, None);
    assert_eq!(p4.len, 4, "the count rounds up to the multiple");
    assert!(p4.tail_bs.is_none());
    assert_eq!(bools(p4.pad_bk.unwrap()), vec![false, false, false, true, false, true, true, true]);
}

/// The ratio loss is 1 where `F = G = 1/N`, and the mean is over the real
/// tokens only.
#[test]
fn ratio_loss_is_one_at_the_target() {
    let device = test_device();
    let n = 4.0;
    // 8 real tokens, 2 kept positions (F = 1/4), p = 1/4 everywhere
    // (G = 1/4), and 4 padded positions with p = 1 that must not count.
    let b = Tensor::<2, Int>::from_data([[1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]], &device).equal_elem(1);
    let pad = Tensor::<2, Int>::from_data([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]], &device).equal_elem(1);
    let p = Tensor::<2>::full([1, 12], 0.25, &device).mask_fill(pad.clone(), 1.0);
    let routing = Routing { prob_bs: p, kept_bs: b, pad_bs: Some(pad) };
    let loss = routing.ratio_loss(n).into_scalar::<f32>();
    assert!((loss - 1.0).abs() < dtype_tol(1e-5), "loss = {loss}");
}

/// With f16 probabilities, `fractions` sums and divides in f32. `F` and `G`
/// are the f64 values to within one f16 rounding. The sum of the 4000 real
/// probabilities (about 1200) is above 1024, where the spacing of f16 is 1.
#[test]
fn fractions_of_f16_probabilities_sum_in_f32() {
    use burn::tensor::FloatDType;
    let device = test_device();
    let (seq, real) = (4096, 4000);
    let pad = Tensor::<1, Int>::arange(0..seq as i64, &device).greater_equal_elem(real as i64).reshape([1, seq]);
    let p = Tensor::<2>::random([1, seq], Distribution::Uniform(0.2, 0.4), &device).cast(FloatDType::F16);
    let kept = p.clone().greater_elem(0.3).bool_and(pad.clone().bool_not());
    let ps: Vec<f64> = p.clone().into_data().try_into_vec_as().unwrap();
    let want_g = ps[..real].iter().sum::<f64>() / real as f64;
    let want_f = bools(kept.clone()).iter().filter(|&&k| k).count() as f64 / real as f64;

    let routing = Routing { prob_bs: p, kept_bs: kept, pad_bs: Some(pad) };
    let (f, g) = routing.fractions();
    let (f, g) = (f.into_scalar::<f64>(), g.into_scalar::<f64>());
    let half_ulp = f64::from(FloatDType::F16.finfo().epsilon) / 2.0;
    assert!((g - want_g).abs() <= want_g * half_ulp, "G = {g}, want {want_g}");
    assert!((f - want_f).abs() <= want_f * half_ulp, "F = {f}, want {want_f}");
}

/// The router starts a chunk at the first position of a new sequence, and
/// only there. A call that continues a cache has no forced chunk start.
#[test]
fn only_a_new_sequence_forces_its_first_chunk_start() {
    let device = test_device();
    let mut net = net(&[8], 8, &device);
    // W_q = 0 gives cos = 0, so p = ½ and no position starts a chunk on its
    // own.
    zero_cosine_q(&mut net.stages[0].router);
    let x = randn([2, 6, 8], &device);

    let (_, caches, routing) = net.forward(x.clone(), None, ((), ()), None);
    let first_only = [true, false, false, false, false, false];
    assert_eq!(bools(routing[0].kept_bs.clone()), first_only.repeat(2));

    let (_, _, routing) = net.forward(x, Some(caches), ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone()).iter().all(|b| !b));
}

// ---------------------------------------------------------------------------
// The whole H-Net: the contract of the containers
// ---------------------------------------------------------------------------

/// `forward` equals `step` unrolled on the outputs, the caches and the
/// decisions. The cases are one and two stages (with a wider main stack), in
/// both step modes.
#[test]
fn forward_equals_step_unrolled() {
    let device = test_device();
    for (widths, main) in [(vec![8], 12), (vec![8, 8], 12), (vec![6, 10], 10)] {
        let net = net(&widths, main, &device);
        let x = randn([3, 12, widths[0]], &device);
        let (y_fwd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
        for mode in [StepMode::Masked, StepMode::Gathered] {
            let (y_step, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
            let tag = format!("{widths:?} → {main}, {mode:?}");
            assert_eq!(
                bools(routing[0].kept_bs.clone()),
                bools(Tensor::cat(kept, 1)),
                "{tag}: the decisions differ"
            );
            assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{tag}: outputs");
            assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{tag}: caches");
        }
    }
}

/// A `forward` split into two windows (the cache in between) equals one
/// `forward`. The second window can open with positions before its first
/// kept position, which read the last chunk of the first window.
#[test]
fn forward_splits_into_windows_through_the_cache() {
    let device = test_device();
    let net = net(&[8, 8], 12, &device);
    let x = randn([2, 13, 8], &device);
    let (y_all, c_all, _) = net.forward(x.clone(), None, ((), ()), None);
    let (y_a, c, _) = net.forward(x.clone().narrow(1, 0, 6), None, ((), ()), None);
    let (y_b, c, _) = net.forward(x.narrow(1, 6, 7), Some(c), ((), ()), None);
    assert!(max_rel_diff(y_all, Tensor::cat(vec![y_a, y_b], 1)) < dtype_tol(TOL));
    assert!(cache_diff(c_all, c) < dtype_tol(TOL));
}

/// In a right-padded batch, each row gives what it gives alone: the outputs
/// at its real tokens, and its caches. The batch runs from a warm cache and
/// from no cache. A row with no real token keeps its incoming cache. From no
/// cache, it gives its row of the fresh caches.
#[test]
fn padded_rows_match_each_row_alone() {
    let device = test_device();
    let net = net(&[8, 8], 12, &device);
    let lens = [11usize, 4, 0];
    let x = randn([3, 11, 8], &device);
    let pad = Tensor::<1, Int>::arange(0..11, &device)
        .reshape([1, 11])
        .expand([3, 11])
        .greater_equal(Tensor::<2, Int>::from_data([[11], [4], [0]], &device).expand([3, 11]));
    // A warm cache, so that the empty row has something to keep.
    let (_, warm, _) = net.forward(randn([3, 5, 8], &device), None, ((), ()), None);

    let row = |c: HNetCaches<RefBlock, RefBlock>, b: usize| {
        let idx = Tensor::<1, Int>::from_data([b as i64], &device);
        cache::gather_rows(c, &idx)
    };
    let zero = net.fresh_caches(3, &device);
    for (label, incoming) in [("from a warm cache", Some(warm)), ("from no cache", None)] {
        let (y, caches, _) = net.forward(x.clone(), incoming.clone(), ((), ()), Some(pad.clone()));
        for (b, &len) in lens.iter().enumerate() {
            let incoming_b = incoming.clone().map(|c| row(c, b));
            if len == 0 {
                let (want, want_b) = match incoming_b {
                    Some(incoming_b) => ("its incoming cache", incoming_b),
                    None => ("its row of the fresh caches", row(zero.clone(), b)),
                };
                let diff = cache_diff(row(caches.clone(), b), want_b);
                assert!(diff < dtype_tol(TOL), "{label}, row {b}: the final cache differs from {want} by {diff}");
                continue;
            }
            let x_b = x.clone().narrow(0, b, 1).narrow(1, 0, len);
            let (y_b, c_b, _) = net.forward(x_b, incoming_b, ((), ()), None);
            let y_real = y.clone().narrow(0, b, 1).narrow(1, 0, len);
            assert!(max_rel_diff(y_real, y_b) < dtype_tol(TOL), "{label}, row {b}: outputs");
            assert!(cache_diff(row(caches.clone(), b), c_b) < dtype_tol(TOL), "{label}, row {b}: caches");
        }
    }
}

/// A call in which no position is kept skips the inner H-Net. `forward` and
/// both step modes still agree (the gathered step takes its empty path).
#[test]
fn a_call_without_kept_positions_skips_the_inner_hnet() {
    let device = test_device();
    let mut net = net(&[8, 8], 12, &device);
    zero_cosine_q(&mut net.stages[1].router);
    zero_cosine_q(&mut net.stages[0].router);
    let x = randn([2, 9, 8], &device);
    let (_, warm, _) = net.forward(x.clone().narrow(1, 0, 3), None, ((), ()), None);
    let (y_fwd, c_fwd, routing) = net.forward(x.clone().narrow(1, 3, 6), Some(warm.clone()), ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone()).iter().all(|b| !b));
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step, c_step, _) = step_unrolled(&net, x.clone().narrow(1, 3, 6), Some(warm.clone()), mode);
        assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
    }
}

/// The gradients of `forward` equal those of `step` unrolled, for each float
/// parameter and for the input. The parameters include the routers, the
/// encoders, the decoders, the residuals, the main stack and the width
/// vector.
#[test]
fn forward_and_step_have_the_same_gradients() {
    let device = test_device().autodiff();
    let net = net(&[6, 10], 10, &device);
    let x = randn([2, 10, 6], &device).require_grad();
    let w_bsd = randn([2, 10, 6], &device);

    let grads_of = |y_bsd: Tensor<3>| einsum!("bsd,bsd->", y_bsd, &w_bsd).backward();
    let (y_fwd, _, _) = net.forward(x.clone(), None, ((), ()), None);
    let g_fwd = grads_of(y_fwd);
    let (y_step, _, _) = step_unrolled(&net, x.clone(), None, StepMode::Masked);
    let g_step = grads_of(y_step);

    let fwd = param_grads(&net, &g_fwd);
    let step = param_grads(&net, &g_step);
    assert!(
        fwd.iter().any(|(path, _)| path.contains("pad_dimension")),
        "the H-Net has no width vector. So the test checks no gradient of a width vector.",
    );
    for ((path, a), (_, b)) in fwd.into_iter().zip(step) {
        let a = a.unwrap_or_else(|| panic!("`{path}` gets no gradient from the forward"));
        let b = b.unwrap_or_else(|| panic!("`{path}` gets no gradient from the step"));
        let diff = max_rel_diff(b, a);
        assert!(diff < dtype_tol(1e-3), "the gradients of `{path}` differ by {diff}");
    }
    assert!(max_rel_diff(x.grad(&g_step).unwrap(), x.grad(&g_fwd).unwrap()) < dtype_tol(1e-3));
}

/// The gradient of each float parameter of `module` in `grads`, flattened,
/// with the path of the parameter. `None`: the parameter has no gradient.
///
/// `src/reference/tests/mod.rs` has a copy, private to its module.
fn param_grads(module: &impl Module, grads: &Gradients) -> Vec<(String, Option<Tensor<1>>)> {
    struct Collect<'a> {
        grads: &'a Gradients,
        path: Vec<String>,
        out: Vec<(String, Option<Tensor<1>>)>,
    }
    impl ModuleVisitor for Collect<'_> {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_string());
        }
        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let grad = param.val().grad(self.grads).map(|g| g.reshape([-1]));
            self.out.push((self.path.join("."), grad));
        }
    }
    let mut collect = Collect { grads, path: Vec::new(), out: Vec::new() };
    module.visit(&mut collect);
    collect.out
}

/// Build a right-padding mask `[lens.len(), seq]` where each row `b` has
/// `lens[b]` real positions followed by padding.
fn right_pad(lens: &[usize], seq: usize, device: &Device) -> Tensor<2, Bool> {
    let batch = lens.len();
    let lens_b1 = Tensor::<1, Int>::from_data(
        TensorData::new(lens.iter().map(|&l| l as i64).collect(), [batch]),
        device,
    )
    .reshape([batch, 1]);
    Tensor::<1, Int>::arange(0..seq as i64, device)
        .reshape([1, seq])
        .expand([batch, seq])
        .greater_equal(lens_b1.expand([batch, seq]))
}

/// Check that each row in a right-padded batch matches that row run alone
/// (outputs and caches). An empty row keeps `incoming` or the fresh cache.
/// Each call takes the default options.
fn assert_padded_rows_isolated<E: Block, M: Block>(
    net: &HNet<E, M>,
    x: &Tensor<3>,
    lens: &[usize],
    incoming: Option<HNetCaches<E, M>>,
    label: &str,
) where
    E::Options: Clone + Default,
    M::Options: Clone + Default,
{
    let [batch, seq, _d] = x.dims();
    let device = x.device();
    let pad = right_pad(lens, seq, &device);
    let row = |c: HNetCaches<E, M>, b: usize| {
        let idx = Tensor::<1, Int>::from_data([b as i64], &device);
        cache::gather_rows(c, &idx)
    };
    let zero = net.fresh_caches(batch, &device);
    let (y, caches, _) = net.forward(x.clone(), incoming.clone(), Default::default(), Some(pad));
    for (b, &len) in lens.iter().enumerate() {
        let incoming_b = incoming.clone().map(|c| row(c, b));
        if len == 0 {
            let want_b = incoming_b.unwrap_or_else(|| row(zero.clone(), b));
            let diff = cache_diff(row(caches.clone(), b), want_b);
            assert!(diff < dtype_tol(TOL), "{label}, row {b}: cache diff = {diff}");
            continue;
        }
        let x_b = x.clone().narrow(0, b, 1).narrow(1, 0, len);
        let (y_b, c_b, _) = net.forward(x_b, incoming_b, Default::default(), None);
        let y_real = y.clone().narrow(0, b, 1).narrow(1, 0, len);
        assert!(max_rel_diff(y_real, y_b) < dtype_tol(TOL), "{label}, row {b}: outputs");
        assert!(cache_diff(row(caches.clone(), b), c_b) < dtype_tol(TOL), "{label}, row {b}: caches");
    }
}

/// Check `cache_detach` on `caches`: every tensor keeps its values, device
/// autodiff flag and checkpointing strategy, drops its graph, and matches
/// `expected_tensors` in count.
fn assert_cache_detach(
    caches: HNetCaches<RefBlock, RefBlock>,
    expected_tensors: usize,
    device: &Device,
    label: &str,
) {
    struct Check<'a> {
        device: &'a Device,
        visited: usize,
        tracked_before: usize,
    }
    impl TensorZip for Check<'_> {
        fn zip<const D: usize>(&mut self, detached: Tensor<D>, original: Tensor<D>) -> Tensor<D> {
            let i = self.visited;
            self.tracked_before += usize::from(original.is_tracked());
            assert_eq!(detached.to_data(), original.to_data(), "tensor {i}: the values changed");
            assert_eq!(detached.is_autodiff(), self.device.is_autodiff(), "tensor {i}: autodiff flag");
            assert_eq!(
                detached.gradient_checkpointing_strategy(),
                self.device.gradient_checkpointing_strategy(),
                "tensor {i}: checkpointing strategy",
            );
            assert!(!detached.is_tracked(), "tensor {i}: the graph stays");
            self.visited += 1;
            detached
        }
    }
    let mut check = Check { device, visited: 0, tracked_before: 0 };
    let _ = cache_detach(caches.clone()).zip_tensors(caches, &mut check);
    assert_eq!(check.visited, expected_tensors, "{label}: traversal tensor count");
    assert_eq!(
        check.tracked_before > 0,
        device.is_autodiff(),
        "{label}: tracked tensors before detach"
    );
}

/// `cache_detach` on an `HNetCaches` keeps the values of each tensor of the
/// cache and cuts its graph. Each tensor returns to the device of the cache. A
/// plain tensor stays plain. An autodiff tensor gets the checkpointing strategy
/// of the device.
#[test]
fn detach_keeps_the_values_and_the_device_of_the_cache() {
    for device in [test_device(), test_device().autodiff().gradient_checkpointing()] {
        let net = net(&[8], 12, &device);
        let (_, caches, _) = net.forward(randn([2, 5, 8], &device), None, ((), ()), None);
        // Two layers in each stack, so two block caches each for the encoder,
        // the decoder and the main stack. The router holds two tensors, and
        // the stage holds the smoothed chunk.
        assert_cache_detach(caches, 9, &device, "Cosine");
    }
}

/// The vocab network: `forward` equals `step` unrolled on the logits.
#[test]
fn vocab_network_forward_equals_step_unrolled() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(8)];
    let net = HNetVocabShape::new(shape(1), 11)
        .with_missing_lm_head(true)
        .init(&blocks, &RefBlockConfig::new(12), &device);
    let ids = Tensor::<2, Int>::random([2, 9], Distribution::Uniform(0.0, 11.0), &device);
    let flags = Tensor::<2, Int>::random([2, 9], Distribution::Uniform(0.0, 2.0), &device);
    let x = Tensor::stack::<3>(vec![ids, flags], 2);
    let (logits, _, _) = net.forward(x.clone(), None, ((), ()), None);
    assert_eq!(logits.dims(), [2, 9, 12]);
    let mut caches = None;
    let mut steps = Vec::new();
    for t in 0..9 {
        let (l, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, StepMode::Masked);
        caches = Some(c);
        steps.push(l.unsqueeze_dim(1));
    }
    assert!(max_rel_diff(logits, Tensor::cat(steps, 1)) < dtype_tol(TOL));
}

/// The start embeddings: `forward_opened` equals `prime` then `step`
/// unrolled. The output at the last start embedding is the logits that
/// `prime` returns.
#[test]
fn start_embeddings_forward_equals_prime_then_steps() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(8)];
    let net = HNetVocabShape::new(shape(1), 11)
        .with_n_start_embeddings(3)
        .init(&blocks, &RefBlockConfig::new(8), &device);
    assert_eq!(net.n_start(), 3);
    let ids = Tensor::<2, Int>::random([2, 7], Distribution::Uniform(0.0, 11.0), &device);
    let flags = Tensor::<2, Int>::zeros([2, 7], &device);
    let x = Tensor::stack::<3>(vec![ids, flags], 2);
    let (logits, c_fwd, _) = net.forward_opened(x.clone(), ((), ()), None);
    assert_eq!(logits.dims(), [2, 10, 12]);

    let (first, caches) = net.prime(2, StepMode::Gathered).expect("the network has start embeddings");
    let mut caches = Some(caches);
    let mut steps = vec![first.unsqueeze_dim(1)];
    for t in 0..7 {
        let (l, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, StepMode::Gathered);
        caches = Some(c);
        steps.push(l.unsqueeze_dim(1));
    }
    assert!(max_rel_diff(logits.narrow(1, 2, 8), Tensor::cat(steps, 1)) < dtype_tol(TOL));
    assert!(cache_diff(c_fwd, caches.unwrap()) < dtype_tol(TOL));
}

/// The Muon plan scopes the specs of each stack. The `in_proj` of stage 0
/// (width 6) and that of the main stack (width 10) each match only their own
/// stack.
#[cfg(feature = "optim")]
#[test]
fn muon_plan_scopes_each_stack() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(6)];
    let main = RefBlockConfig::new(10);
    let mut shape = shape(1);
    shape.stages[0].learnable_init_smooth = true;
    let net = shape.init(&blocks, &main, &device);
    let plan = shape.muon_plan(&blocks, &main);
    let report = plan.describe(&net);
    let line = |path: &str| {
        report
            .lines()
            .find(|l| l.contains(path))
            .unwrap_or_else(|| panic!("no line for {path} in\n{report}"))
            .to_string()
    };
    assert!(line("stages.0.encoder.real_layers.0.block.in_proj.weight").ends_with("muon[all:6]"));
    assert!(line("stages.0.decoder.real_layers.1.block.out_proj.weight").ends_with("muon[all:6]"));
    assert!(line("main.layers.real_layers.0.block.in_proj.weight").ends_with("muon[all:10]"));
    assert!(line("stages.0.router.Cosine.q_proj.weight").ends_with("fallback"));
    assert!(line("stages.0.init_smooth").ends_with("fallback"));
    assert!(line("stages.0.residual_proj.weight").ends_with("fallback"));
}

// ---------------------------------------------------------------------------
// Paired routing mode: End
// ---------------------------------------------------------------------------

/// In `End` mode, a fresh row forces no position 0. With `W_q = 0`, every
/// position gets `p = 0.5` and no position is kept, so the inner H-Net skips
/// cleanly. `forward`, both step modes, `fractions` and `ratio_loss` agree.
#[test]
fn end_mode_forces_no_position_zero_and_skips_when_empty() {
    let device = test_device();
    let mut net = end_net(&[8, 8], 12, &device);
    for stage in &mut net.stages {
        zero_cosine_q(&mut stage.router);
    }
    let x = randn([2, 6, 8], &device);

    let (y_fwd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone()).iter().all(|b| !b));
    let (f, g) = routing[0].fractions();
    assert!(f.into_scalar::<f32>().abs() < dtype_tol(1e-5), "no position is kept");
    assert!((g.into_scalar::<f32>() - 0.5).abs() < dtype_tol(1e-5), "mean p is 0.5");
    // At F = 0, G = 0.5, N = 4: L = (4/3) * (0 + 1 * 0.5) = 2/3.
    let loss = routing[0].ratio_loss(4.0).into_scalar::<f32>();
    assert!((loss - 2.0 / 3.0).abs() < dtype_tol(1e-4), "loss = {loss}");

    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
        assert!(bools(Tensor::cat(kept, 1)).iter().all(|b| !b), "{mode:?}: kept mask");
        assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
    }
}

/// In `End` mode, `forward` equals `step` unrolled on outputs, caches and
/// `kept_bs` across 1 and 2 stages (with widening), in both step modes.
#[test]
fn end_mode_forward_equals_step_unrolled() {
    let device = test_device();
    for (widths, main) in [(vec![8], 12), (vec![8, 8], 12), (vec![6, 10], 10)] {
        let net = end_net(&widths, main, &device);
        let x = randn([3, 12, widths[0]], &device);
        let (y_fwd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
        // Position 0 is never kept on a fresh row under cosine End mode.
        let pos0 = bools(routing[0].kept_bs.clone().narrow(1, 0, 1));
        assert!(pos0.iter().all(|b| !b), "{widths:?} → {main}: position 0 must not be forced");
        for mode in [StepMode::Masked, StepMode::Gathered] {
            let (y_step, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
            let tag = format!("End {widths:?} → {main}, {mode:?}");
            assert_eq!(
                bools(routing[0].kept_bs.clone()),
                bools(Tensor::cat(kept, 1)),
                "{tag}: kept_bs differs"
            );
            assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{tag}: outputs");
            assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{tag}: caches");
        }
    }
}

/// Compare parameter gradients of `module` across two backward passes. When
/// `require_all` is true, every float parameter must carry a gradient in both.
fn assert_param_grads_match(
    module: &impl Module,
    g_fwd: &Gradients,
    g_step: &Gradients,
    require_all: bool,
    tag: &str,
) {
    let fwd = param_grads(module, g_fwd);
    let step = param_grads(module, g_step);
    for ((path, a), (_, b)) in fwd.into_iter().zip(step) {
        if require_all {
            let a = a.unwrap_or_else(|| panic!("{tag}: `{path}` gets no gradient from the forward"));
            let b = b.unwrap_or_else(|| panic!("{tag}: `{path}` gets no gradient from the step"));
            let diff = max_rel_diff(b, a);
            assert!(diff < dtype_tol(1e-3), "{tag}: gradients of `{path}` differ by {diff}");
        } else {
            assert_eq!(a.is_some(), b.is_some(), "{tag}: `{path}` gradient presence differs");
            if let (Some(a), Some(b)) = (a, b) {
                let diff = max_rel_diff(b, a);
                assert!(diff < dtype_tol(1e-3), "{tag}: gradients of `{path}` differ by {diff}");
            }
        }
    }
}

/// Run `prime` followed by `step` over every position of `x` (`[batch, seq, 2]`).
fn prime_then_step(
    net: &HNetVocabNetwork<RefBlock, RefBlock>,
    x: Tensor<3, Int>,
    mode: StepMode,
) -> (Tensor<3>, HNetCaches<RefBlock, RefBlock>) {
    let [batch, sequence, _] = x.dims();
    let (first, caches) = net.prime(batch, mode).expect("start embeddings present");
    let mut caches = Some(caches);
    let mut steps = vec![first.unsqueeze_dim(1)];
    for t in 0..sequence {
        let (l, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, mode);
        caches = Some(c);
        steps.push(l.unsqueeze_dim(1));
    }
    (Tensor::cat(steps, 1), caches.unwrap())
}

/// In `End` mode, `forward` and `step` unrolled produce the same gradients
/// for every float parameter and for the input, across both step modes.
#[test]
fn end_mode_forward_and_step_have_the_same_gradients() {
    let device = test_device().autodiff();
    let net = end_net(&[6, 10], 10, &device);
    let x = randn([2, 12, 6], &device).require_grad();
    let w_bsd = randn([2, 12, 6], &device);

    let grads_of = |y_bsd: Tensor<3>| einsum!("bsd,bsd->", y_bsd, &w_bsd).backward();
    let (y_fwd, _, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone().narrow(1, 0, 1)).iter().all(|b| !b));
    let g_fwd = grads_of(y_fwd);
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step, _, _) = step_unrolled(&net, x.clone(), None, mode);
        let g_step = grads_of(y_step);
        assert_param_grads_match(&net, &g_fwd, &g_step, true, &format!("{mode:?}"));
        assert!(
            max_rel_diff(x.grad(&g_step).unwrap(), x.grad(&g_fwd).unwrap()) < dtype_tol(1e-3),
            "{mode:?}: input grad"
        );
    }
}

/// In `End` mode, a `forward` split into two windows through the cache equals
/// one `forward`.
#[test]
fn end_mode_forward_splits_into_windows_through_the_cache() {
    let device = test_device();
    let net = end_net(&[8, 8], 12, &device);
    let x = randn([2, 13, 8], &device);
    let (y_all, c_all, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone().narrow(1, 0, 1)).iter().all(|b| !b));
    let (y_a, c, _) = net.forward(x.clone().narrow(1, 0, 6), None, ((), ()), None);
    let (y_b, c, _) = net.forward(x.narrow(1, 6, 7), Some(c), ((), ()), None);
    assert!(max_rel_diff(y_all, Tensor::cat(vec![y_a, y_b], 1)) < dtype_tol(TOL));
    assert!(cache_diff(c_all, c) < dtype_tol(TOL));
}

/// In `End` mode, each right-padded row matches that row run alone, from a
/// warm cache and from no cache, including an empty row.
#[test]
fn end_mode_padded_rows_match_each_row_alone() {
    let device = test_device();
    let net = end_net(&[8, 8], 12, &device);
    let lens = [11usize, 4, 0];
    let x = randn([3, 11, 8], &device);
    let pad = Tensor::<1, Int>::arange(0..11, &device)
        .reshape([1, 11])
        .expand([3, 11])
        .greater_equal(Tensor::<2, Int>::from_data([[11], [4], [0]], &device).expand([3, 11]));
    let (_, warm, _) = net.forward(randn([3, 5, 8], &device), None, ((), ()), None);

    let row = |c: HNetCaches<RefBlock, RefBlock>, b: usize| {
        let idx = Tensor::<1, Int>::from_data([b as i64], &device);
        cache::gather_rows(c, &idx)
    };
    let zero = net.fresh_caches(3, &device);
    for (label, incoming) in [("from a warm cache", Some(warm)), ("from no cache", None)] {
        let (y, caches, routing) = net.forward(x.clone(), incoming.clone(), ((), ()), Some(pad.clone()));
        if incoming.is_none() {
            assert!(bools(routing[0].kept_bs.clone().narrow(1, 0, 1)).iter().all(|b| !b));
        }
        for (b, &len) in lens.iter().enumerate() {
            let incoming_b = incoming.clone().map(|c| row(c, b));
            if len == 0 {
                let want_b = incoming_b.unwrap_or_else(|| row(zero.clone(), b));
                let diff = cache_diff(row(caches.clone(), b), want_b);
                assert!(diff < dtype_tol(TOL), "{label}, row {b}: cache diff = {diff}");
                continue;
            }
            let x_b = x.clone().narrow(0, b, 1).narrow(1, 0, len);
            let (y_b, c_b, _) = net.forward(x_b, incoming_b, ((), ()), None);
            let y_real = y.clone().narrow(0, b, 1).narrow(1, 0, len);
            assert!(max_rel_diff(y_real, y_b) < dtype_tol(TOL), "{label}, row {b}: outputs");
            assert!(cache_diff(row(caches.clone(), b), c_b) < dtype_tol(TOL), "{label}, row {b}: caches");
        }
    }
}

// ---------------------------------------------------------------------------
// Learnable initial smooth vector
// ---------------------------------------------------------------------------

/// A learnable `init_smooth` starts at zero, receives non-zero gradients
/// under zero-chunk skip, and matches between `forward` and `step` unrolled
/// (outputs, caches and gradients) in both step modes.
#[test]
fn learnable_init_smooth_feeds_zero_chunk_skip_and_matches_step() {
    let device = test_device().autodiff();
    let mut hnet_shape = shape_with_mode(1, RoutingMode::End);
    hnet_shape.stages[0].learnable_init_smooth = true;
    let mut net = init_net(&hnet_shape, &[8], 8, &device);

    // Zero-initialized at init.
    let init_vals = net.stages[0].init_smooth.as_ref().expect("init_smooth present").val();
    let max_init = init_vals.abs().max().into_scalar::<f32>();
    assert!(max_init == 0.0, "init_smooth must start at zero, got max {max_init}");

    // Force zero kept positions so every position reads `z̄₀`.
    zero_cosine_q(&mut net.stages[0].router);
    let x = randn([2, 6, 8], &device);
    let w_bsd = randn([2, 6, 8], &device);

    // At zero init, `init_smooth` still gets a non-zero gradient matching step.
    let (y_zero_bsd, _, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone()).iter().all(|b| !b));
    let g_fwd = einsum!("bsd,bsd->", &y_zero_bsd, &w_bsd).backward();
    let g_init_fwd = net.stages[0]
        .init_smooth
        .as_ref()
        .unwrap()
        .val()
        .grad(&g_fwd)
        .expect("init_smooth must receive a gradient under zero-chunk skip");
    assert!(g_init_fwd.clone().abs().max().into_scalar::<f32>() > 1e-6);

    // Set non-zero `init_smooth` and check output, cache and gradient parity.
    net.stages[0].init_smooth = net.stages[0].init_smooth.clone().map(|p| {
        p.map(|t| randn(t.dims(), &t.device()).set_require_grad(t.is_require_grad()))
    });
    let (y_fwd_bsd, c_fwd, _) = net.forward(x.clone(), None, ((), ()), None);
    assert!(
        max_rel_diff(y_fwd_bsd.clone(), y_zero_bsd) > 1e-3,
        "non-zero init_smooth must change the zero-chunk output"
    );
    let g_fwd = einsum!("bsd,bsd->", &y_fwd_bsd, &w_bsd).backward();
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step_bsd, c_step, _) = step_unrolled(&net, x.clone(), None, mode);
        assert!(max_rel_diff(y_fwd_bsd.clone(), y_step_bsd.clone()) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
        let g_step = einsum!("bsd,bsd->", y_step_bsd, &w_bsd).backward();
        let gf = net.stages[0].init_smooth.as_ref().unwrap().val().grad(&g_fwd).unwrap();
        let gs = net.stages[0].init_smooth.as_ref().unwrap().val().grad(&g_step).unwrap();
        assert!(max_rel_diff(gs, gf) < dtype_tol(1e-3), "{mode:?}: init_smooth grad");
    }
}

/// With active chunks in a 2-stage `End` H-Net, learnable `init_smooth`
/// matches between `forward` and `step` on outputs, caches and gradients.
#[test]
fn learnable_init_smooth_end_mode_matches_step_with_chunks() {
    let device = test_device().autodiff();
    let mut hnet_shape = shape_with_mode(2, RoutingMode::End);
    for stage in &mut hnet_shape.stages {
        stage.learnable_init_smooth = true;
    }
    let mut net = init_net(&hnet_shape, &[6, 10], 10, &device);
    for stage in &mut net.stages {
        stage.init_smooth = stage.init_smooth.clone().map(|p| {
            p.map(|t| randn(t.dims(), &t.device()).set_require_grad(t.is_require_grad()))
        });
    }
    let x = randn([2, 12, 6], &device).require_grad();
    let w_bsd = randn([2, 12, 6], &device);

    let (y_fwd_bsd, c_fwd, _) = net.forward(x.clone(), None, ((), ()), None);
    let g_fwd = einsum!("bsd,bsd->", &y_fwd_bsd, &w_bsd).backward();
    assert!(param_grads(&net, &g_fwd).iter().any(|(path, _)| path.contains("init_smooth")));
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step_bsd, c_step, _) = step_unrolled(&net, x.clone(), None, mode);
        let g_step = einsum!("bsd,bsd->", &y_step_bsd, &w_bsd).backward();
        assert!(max_rel_diff(y_fwd_bsd.clone(), y_step_bsd) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
        assert_param_grads_match(&net, &g_fwd, &g_step, true, &format!("{mode:?}"));
    }
}

// ---------------------------------------------------------------------------
// Forced chunk end at the last real position
// ---------------------------------------------------------------------------

/// `force_last` forces `p = 1.0` and keeps the last real position of every
/// non-empty row in `forward`, leaving empty rows untouched and preserving
/// padded-row isolation across stages.
#[test]
fn force_last_closes_the_last_real_position_of_each_non_empty_row() {
    let device = test_device();
    let mut hnet_shape = shape_with_mode(2, RoutingMode::End);
    for stage in &mut hnet_shape.stages {
        stage.force_last = true;
    }

    // With W_q = 0, the router alone outputs p = 0.5 everywhere, so only
    // `force_last` keeps positions.
    let mut zero_q = init_net(&hnet_shape, &[8, 8], 12, &device);
    for stage in &mut zero_q.stages {
        zero_cosine_q(&mut stage.router);
    }

    // Unpadded batch: column 5 is forced in both rows at stage 0, and column 0
    // is forced in stage 1.
    let x = randn([2, 6, 8], &device);
    let (_, _, routing) = zero_q.forward(x, None, ((), ()), None);
    let last_only = [false, false, false, false, false, true];
    assert_eq!(bools(routing[0].kept_bs.clone()), last_only.repeat(2));
    let probs0: Vec<f32> = routing[0].prob_bs.clone().into_data().try_into_vec_as().unwrap();
    for (idx, p) in probs0.iter().enumerate() {
        let want = if idx % 6 == 5 { 1.0 } else { 0.5 };
        assert!((p - want).abs() < dtype_tol(1e-5), "unpadded idx {idx}: got {p}, want {want}");
    }
    assert_eq!(bools(routing[1].kept_bs.clone()), vec![true, true]);

    // Right-padded batch with lengths [7, 3, 1, 0]: empty row 3 has no forced
    // position at either stage.
    let x_pad = randn([4, 7, 8], &device);
    let pad = Tensor::<1, Int>::arange(0..7, &device)
        .reshape([1, 7])
        .expand([4, 7])
        .greater_equal(Tensor::<2, Int>::from_data([[7], [3], [1], [0]], &device).expand([4, 7]));
    let (_, _, routing) = zero_q.forward(x_pad, None, ((), ()), Some(pad));
    let mut want_kept = vec![false; 4 * 7];
    want_kept[6] = true; // row 0, len 7
    want_kept[7 + 2] = true; // row 1, len 3
    want_kept[14] = true; // row 2, len 1
    assert_eq!(bools(routing[0].kept_bs.clone()), want_kept);
    let probs_pad: Vec<f32> = routing[0].prob_bs.clone().into_data().try_into_vec_as().unwrap();
    for (idx, p) in probs_pad.iter().enumerate() {
        let want = if want_kept[idx] { 1.0 } else { 0.5 };
        assert!((p - want).abs() < dtype_tol(1e-5), "padded idx {idx}: got {p}, want {want}");
    }
    assert_eq!(bools(routing[1].kept_bs.clone()), vec![true, true, true, false]);

    // Padded-row isolation with an active router and `force_last = true`.
    let active = init_net(&hnet_shape, &[8, 8], 12, &device);
    let iso_lens = [9usize, 4, 0];
    let x_iso = randn([3, 9, 8], &device);
    let pad_iso = Tensor::<1, Int>::arange(0..9, &device)
        .reshape([1, 9])
        .expand([3, 9])
        .greater_equal(Tensor::<2, Int>::from_data([[9], [4], [0]], &device).expand([3, 9]));
    let (y_iso, c_iso, _) = active.forward(x_iso.clone(), None, ((), ()), Some(pad_iso));
    let row = |c: HNetCaches<RefBlock, RefBlock>, b: usize| {
        let idx = Tensor::<1, Int>::from_data([b as i64], &device);
        cache::gather_rows(c, &idx)
    };
    let zero = active.fresh_caches(3, &device);
    for (b, &len) in iso_lens.iter().enumerate() {
        if len == 0 {
            assert!(cache_diff(row(c_iso.clone(), b), row(zero.clone(), b)) < dtype_tol(TOL));
            continue;
        }
        let (y_b, c_b, _) = active.forward(x_iso.clone().narrow(0, b, 1).narrow(1, 0, len), None, ((), ()), None);
        assert!(max_rel_diff(y_iso.clone().narrow(0, b, 1).narrow(1, 0, len), y_b) < dtype_tol(TOL));
        assert!(cache_diff(row(c_iso.clone(), b), c_b) < dtype_tol(TOL));
    }
}

// ---------------------------------------------------------------------------
// Forced chunk end on the last start embedding
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "start embedding")]
fn force_end_on_start_panics_without_start_embeddings() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(8)];
    let _ = HNetVocabShape::new(shape_with_mode(1, RoutingMode::End), 11)
        .with_force_end_on_start(true)
        .init(&blocks, &RefBlockConfig::new(8), &device);
}

#[test]
#[should_panic(expected = "End")]
fn force_end_on_start_panics_when_stage_zero_is_start_mode() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(8)];
    let _ = HNetVocabShape::new(shape(1), 11)
        .with_n_start_embeddings(2)
        .with_force_end_on_start(true)
        .init(&blocks, &RefBlockConfig::new(8), &device);
}

#[test]
#[should_panic(expected = "End")]
fn force_end_on_start_panics_without_stages() {
    let device = test_device();
    let blocks: [RefBlockConfig; 0] = [];
    let _ = HNetVocabShape::new(shape_with_mode(0, RoutingMode::End), 11)
        .with_n_start_embeddings(2)
        .with_force_end_on_start(true)
        .init(&blocks, &RefBlockConfig::new(8), &device);
}

/// `force_end_on_start` forces `p = 1.0` at stage 0 on the last start
/// embedding in both `forward_opened` and `prime`. Outputs, caches and
/// gradients match across 1 and 2 stages and both step modes. The subscript
/// `v` is the vocabulary axis.
#[test]
fn force_end_on_start_matches_prime_then_steps() {
    let device = test_device().autodiff();
    // With random draws, stage 1 can keep no position (`assert_every_stage_keeps`).
    // With seed 0, each stage keeps a position.
    let _draws = FixedDraws::new(&device, 0);

    // Deterministic forcing check with W_q = 0: only position `n_start - 1`
    // is kept at stage 0.
    let blocks1 = [RefBlockConfig::new(8)];
    let mut zero_q = HNetVocabShape::new(shape_with_mode(1, RoutingMode::End), 11)
        .with_n_start_embeddings(3)
        .with_force_end_on_start(true)
        .init(&blocks1, &RefBlockConfig::new(8), &device);
    zero_cosine_q(&mut zero_q.hnet.stages[0].router);
    let ids = Tensor::<2, Int>::random([2, 5], Distribution::Uniform(0.0, 11.0), &device);
    let flags = Tensor::<2, Int>::zeros([2, 5], &device);
    let x = Tensor::stack::<3>(vec![ids, flags], 2);

    let (logits_fwd, c_fwd, routing) = zero_q.forward_opened(x.clone(), ((), ()), None);
    let want_kept = [false, false, true, false, false, false, false, false];
    assert_eq!(bools(routing[0].kept_bs.clone()), want_kept.repeat(2));
    let probs: Vec<f32> = routing[0].prob_bs.clone().into_data().try_into_vec_as().unwrap();
    for (idx, p) in probs.iter().enumerate() {
        let want = if idx % 8 == 2 { 1.0 } else { 0.5 };
        assert!((p - want).abs() < dtype_tol(1e-5), "idx {idx}: got {p}, want {want}");
    }
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (logits_step, caches) = prime_then_step(&zero_q, x.clone(), mode);
        assert!(max_rel_diff(logits_fwd.clone().narrow(1, 2, 6), logits_step) < dtype_tol(TOL));
        assert!(cache_diff(c_fwd.clone(), caches) < dtype_tol(TOL));
    }

    // Active router across 1-stage (n_start = 1) and 2-stage (n_start = 3):
    // check outputs, caches and gradients across both step modes.
    for (n_stages, n_start) in [(1usize, 1usize), (2usize, 3usize)] {
        let blocks: Vec<_> = (0..n_stages).map(|_| RefBlockConfig::new(8)).collect();
        let mut net = HNetVocabShape::new(shape_with_mode(n_stages, RoutingMode::End), 11)
            .with_n_start_embeddings(n_start)
            .with_force_end_on_start(true)
            .init(&blocks, &RefBlockConfig::new(10), &device);
        redraw_residuals(&mut net.hnet.stages);
        let ids = Tensor::<2, Int>::random([2, 7], Distribution::Uniform(0.0, 11.0), &device);
        let flags = Tensor::<2, Int>::zeros([2, 7], &device);
        let x = Tensor::stack::<3>(vec![ids, flags], 2);
        let (logits_fwd_bsv, c_fwd, routing) = net.forward_opened(x.clone(), ((), ()), None);
        let forced_col = bools(routing[0].kept_bs.clone().narrow(1, n_start - 1, 1));
        assert!(forced_col.iter().all(|&b| b), "last start embedding must be kept");
        assert_every_stage_keeps(&routing, &format!("stages={n_stages}"));

        let w_bsv = randn([2, 8, 12], &device);
        let g_fwd = einsum!("bsv,bsv->", logits_fwd_bsv.clone().narrow(1, n_start - 1, 8), &w_bsv).backward();

        for mode in [StepMode::Masked, StepMode::Gathered] {
            let tag = format!("stages={n_stages}, n_start={n_start}, {mode:?}");
            let (logits_step_bsv, caches) = prime_then_step(&net, x.clone(), mode);
            assert!(
                max_rel_diff(logits_fwd_bsv.clone().narrow(1, n_start - 1, 8), logits_step_bsv.clone())
                    < dtype_tol(TOL),
                "{tag}: logits"
            );
            assert!(cache_diff(c_fwd.clone(), caches) < dtype_tol(TOL), "{tag}: caches");
            let g_step = einsum!("bsv,bsv->", logits_step_bsv, &w_bsv).backward();
            assert_param_grads_match(&net, &g_fwd, &g_step, false, &tag);
        }
    }
}

/// Default stage and vocab shapes select `Start` mode, `Cosine` router,
/// `DownsampleGrad::None`, and leave `learnable_init_smooth`, `force_last`
/// and `force_end_on_start` off.
#[test]
fn shape_defaults_keep_start_mode_and_flags_off() {
    let stack = NetworkShape::new(2);
    let enc_only = HNetStageShape::new(stack.clone());
    assert!(enc_only.decoder.is_none());
    assert_eq!(enc_only.routing_mode, RoutingMode::Start);
    assert_eq!(enc_only.router_kind, RouterKind::Cosine);
    assert_eq!(enc_only.downsample_grad, DownsampleGrad::None);
    assert!(!enc_only.learnable_init_smooth);
    assert!(!enc_only.force_last);

    let stage = HNetStageShape::with_stacks(stack.clone(), stack.clone());
    assert!(stage.decoder.is_some());
    assert_eq!(stage.routing_mode, RoutingMode::Start);
    assert_eq!(stage.router_kind, RouterKind::Cosine);
    assert_eq!(stage.downsample_grad, DownsampleGrad::None);
    assert!(!stage.learnable_init_smooth);
    assert!(!stage.force_last);
    let vocab = HNetVocabShape::new(HNetShape::new(vec![stage.clone()], stack), 11);
    assert!(!vocab.force_end_on_start);

    // Serializable round-trip: `decoder`, `RouterKind` and `DownsampleGrad` persist.
    let default_json = burn::config::config_to_json(&stage);
    let default_rt = HNetStageShape::load_binary(default_json.as_bytes()).unwrap();
    assert!(default_rt.decoder.is_some());
    assert_eq!(default_rt.router_kind, RouterKind::Cosine);
    assert_eq!(default_rt.downsample_grad, DownsampleGrad::None);

    let pred_stage = stage
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::Predictor);
    let pred_json = burn::config::config_to_json(&pred_stage);
    let pred_rt = HNetStageShape::load_binary(pred_json.as_bytes()).unwrap();
    assert_eq!(pred_rt.router_kind, RouterKind::Predictor);

    for grad in [DownsampleGrad::None, DownsampleGrad::ScaleKeptSte, DownsampleGrad::SmoothDownsampled] {
        let dg_stage = enc_only.clone().with_downsample_grad(grad);
        let dg_json = burn::config::config_to_json(&dg_stage);
        let dg_rt = HNetStageShape::load_binary(dg_json.as_bytes()).unwrap();
        assert!(dg_rt.decoder.is_none());
        assert_eq!(dg_rt.downsample_grad, grad);
    }
}

// ---------------------------------------------------------------------------
// Per-stage router kind: Predictor and mixed Cosine / Predictor
// ---------------------------------------------------------------------------

/// Build an `HNetShape` with per-stage `(RoutingMode, RouterKind)` settings.
fn shape_with_routers(stages: &[(RoutingMode, RouterKind)]) -> HNetShape {
    let stack = || NetworkShape::new(2);
    HNetShape::new(
        stages
            .iter()
            .map(|&(mode, kind)| {
                HNetStageShape::with_stacks(stack(), stack())
                    .with_routing_mode(mode)
                    .with_router_kind(kind)
            })
            .collect(),
        stack(),
    )
    .with_smooth_scan_block(4)
}

/// Draw non-zero weights on every `Predictor` router in `stages` so the tests
/// exercise both kept (`p > 0.5`) and non-kept (`p <= 0.5`) positions.
fn activate_predictors(stages: &mut [HNetStage<RefBlock>]) {
    for stage in stages {
        if let Router::Predictor(pred) = &mut stage.router {
            pred.proj.weight = pred.proj.weight.clone().map(|w| {
                Tensor::random(w.shape(), Distribution::Normal(0.0, 0.8), &w.device())
                    .set_require_grad(w.is_require_grad())
            });
            pred.proj.bias = pred.proj.bias.clone().map(|b| {
                b.map(|t| {
                    Tensor::full(t.shape(), 0.15, &t.device()).set_require_grad(t.is_require_grad())
                })
            });
        }
    }
}

/// Build an H-Net from per-stage router settings with active residual and
/// predictor weights.
fn mixed_net(
    stages: &[(RoutingMode, RouterKind)],
    widths: &[usize],
    main: usize,
    device: &Device,
) -> Net {
    let mut net = init_net(&shape_with_routers(stages), widths, main, device);
    activate_predictors(&mut net.stages);
    net
}

#[test]
#[should_panic(expected = "RoutingMode::End")]
fn predictor_in_start_mode_panics() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(8)];
    let shape = shape_with_routers(&[(RoutingMode::Start, RouterKind::Predictor)]);
    let _ = shape.init(&blocks, &RefBlockConfig::new(8), &device);
}

/// A fresh `Predictor` router starts with zero weight and bias and preserves
/// `require_grad`. It outputs `p = 0.5`, keeps no position, skips the inner
/// H-Net, matches `step` in both modes and gets ratio-loss gradients.
#[test]
fn predictor_initial_prob_is_half_and_skips_when_empty() {
    let device = test_device().autodiff();
    let hnet_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::Predictor),
        (RoutingMode::End, RouterKind::Predictor),
    ]);
    let net = init_net(&hnet_shape, &[8, 8], 12, &device);

    for stage in &net.stages {
        let Router::Predictor(pred) = &stage.router else {
            panic!("expected Predictor router");
        };
        let w = pred.proj.weight.val();
        let b = pred.proj.bias.as_ref().expect("predictor has bias").val();
        assert!(w.is_require_grad(), "predictor weight must keep require_grad");
        assert!(b.is_require_grad(), "predictor bias must keep require_grad");
        assert_eq!(w.abs().max().into_scalar::<f32>(), 0.0, "predictor weight must start at zero");
        assert_eq!(b.abs().max().into_scalar::<f32>(), 0.0, "predictor bias must start at zero");
    }

    let x = randn([2, 6, 8], &device);
    let w_loss_bsd = randn([2, 6, 8], &device);
    let (y_fwd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone()).iter().all(|b| !b));
    let probs0: Vec<f32> = routing[0].prob_bs.clone().into_data().try_into_vec_as().unwrap();
    for (idx, p) in probs0.iter().enumerate() {
        assert!((p - 0.5).abs() < dtype_tol(1e-5), "idx {idx}: expected p = 0.5, got {p}");
    }
    let (f, g) = routing[0].fractions();
    assert!(f.into_scalar::<f32>().abs() < dtype_tol(1e-5), "no position is kept");
    assert!((g.into_scalar::<f32>() - 0.5).abs() < dtype_tol(1e-5), "mean p is 0.5");
    let loss = routing[0].ratio_loss(4.0).into_scalar::<f32>();
    assert!((loss - 2.0 / 3.0).abs() < dtype_tol(1e-4), "loss = {loss}");

    // With zero kept positions and zero `z̄₀`, `up_bsd` is zero so the task
    // loss alone gives zero router gradient. `ratio_loss` drives non-zero
    // gradients into both weight and bias even at zero init.
    let g_ratio = routing[0].ratio_loss(4.0).backward();
    let Router::Predictor(pred0) = &net.stages[0].router else { unreachable!() };
    let gw_ratio = pred0.proj.weight.val().grad(&g_ratio).expect("predictor weight gets ratio_loss grad");
    let gb_ratio = pred0.proj.bias.as_ref().unwrap().val().grad(&g_ratio).expect("predictor bias gets ratio_loss grad");
    assert!(gw_ratio.abs().max().into_scalar::<f32>() > 1e-6);
    assert!(gb_ratio.abs().max().into_scalar::<f32>() > 1e-6);

    let (y_for_grad_bsd, _, _) = net.forward(x.clone(), None, ((), ()), None);
    let g_fwd = einsum!("bsd,bsd->", y_for_grad_bsd, &w_loss_bsd).backward();
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step_bsd, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
        assert!(bools(Tensor::cat(kept, 1)).iter().all(|b| !b), "{mode:?}: kept mask");
        assert!(max_rel_diff(y_fwd.clone(), y_step_bsd.clone()) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
        let g_step = einsum!("bsd,bsd->", y_step_bsd, &w_loss_bsd).backward();
        // `forward` and `Gathered` skip stage 1 (None grad), while `Masked`
        // runs stage 1 and zeroes its contribution (Some(0) grad).
        for ((path, a), (_, b)) in param_grads(&net, &g_fwd).into_iter().zip(param_grads(&net, &g_step)) {
            match (a, b) {
                (Some(a), Some(b)) => {
                    let diff = max_rel_diff(b, a);
                    assert!(diff < dtype_tol(1e-3), "{mode:?}: `{path}` grad diff = {diff}");
                }
                (None, Some(b)) if mode == StepMode::Masked => {
                    let max_g = b.abs().max().into_scalar::<f32>();
                    assert!(max_g < dtype_tol(1e-6), "{mode:?}: skipped `{path}` leaked grad {max_g}");
                }
                (None, None) => {}
                (a, b) => panic!("{mode:?}: `{path}` grad presence differs ({}, {})", a.is_some(), b.is_some()),
            }
        }
    }
}

/// `Router::Predictor` reads only `x̂ₜ` at each position (not `x̂ₜ₋₁`) and
/// matches `σ(w · x̂ₜ + b)`.
#[test]
fn predictor_reads_only_current_position() {
    let device = test_device();
    let mut router = Router::init(RouterKind::Predictor, 4, &device);
    let w_vals = [0.5f32, -1.0, 0.25, 0.75];
    let b_val = -0.3f32;
    let Router::Predictor(pred) = &mut router else { unreachable!() };
    let w_shape = pred.proj.weight.val().dims();
    pred.proj.weight = pred.proj.weight.clone().map(|w| {
        Tensor::<1>::from_data(w_vals, &w.device())
            .reshape(w_shape)
            .set_require_grad(w.is_require_grad())
    });
    pred.proj.bias = pred.proj.bias.clone().map(|b| {
        b.map(|t| Tensor::<1>::from_data([b_val], &t.device()).set_require_grad(t.is_require_grad()))
    });

    let x0 = [1.0f32, 2.0, -1.0, 0.5];
    let x1 = [-0.5f32, 0.4, 1.2, -0.8];
    let alt_x0 = [-3.0f32, 5.0, 4.0, -2.0];
    let seq_a = Tensor::<3>::from_data([[x0, x1]], &device);
    let seq_b = Tensor::<3>::from_data([[alt_x0, x1]], &device);

    let cache = router.fresh_cache(1, 4, &device);
    let pa: Vec<f32> = router
        .probs(seq_a, &cache, RoutingMode::End)
        .into_data()
        .try_into_vec_as()
        .unwrap();
    let pb: Vec<f32> = router
        .probs(seq_b, &cache, RoutingMode::End)
        .into_data()
        .try_into_vec_as()
        .unwrap();
    let expected = |x: [f32; 4]| {
        let logit: f32 = x.iter().zip(w_vals).map(|(a, b)| a * b).sum::<f32>() + b_val;
        1.0 / (1.0 + (-logit).exp())
    };
    assert!((pa[0] - expected(x0)).abs() < dtype_tol(1e-5), "pos 0: got {}", pa[0]);
    assert!((pa[1] - expected(x1)).abs() < dtype_tol(1e-5), "pos 1: got {}", pa[1]);
    assert!((pa[1] - pb[1]).abs() < dtype_tol(1e-6), "pos 1 must not depend on pos 0");
}

/// `RouterCache::Predictor` carries zero tensors across `CacheTensors`
/// traversal, while `Cosine` carries two. Both plain and autodiff+checkpoint
/// detaches preserve values, devices and strategies.
#[test]
fn predictor_cache_traversal_holds_no_router_tensors() {
    for device in [test_device(), test_device().autodiff().gradient_checkpointing()] {
        // 1-stage Predictor: 2 encoder + 0 router + 1 smooth + 2 decoder + 2 main = 7.
        let pred_net = mixed_net(&[(RoutingMode::End, RouterKind::Predictor)], &[8], 12, &device);
        let (_, caches, _) = pred_net.forward(randn([2, 5, 8], &device), None, ((), ()), None);
        assert!(matches!(caches.stages[0].router, RouterCache::Predictor));
        assert_cache_detach(caches, 7, &device, "1-stage Predictor");

        // 2-stage mixed [Cosine, Predictor]: (2+2+1+2) + (2+0+1+2) + 2 = 14.
        let mix_net = mixed_net(
            &[(RoutingMode::End, RouterKind::Cosine), (RoutingMode::End, RouterKind::Predictor)],
            &[8, 8],
            12,
            &device,
        );
        let (_, caches, _) = mix_net.forward(randn([2, 5, 8], &device), None, ((), ()), None);
        assert!(matches!(caches.stages[0].router, RouterCache::Cosine { .. }));
        assert!(matches!(caches.stages[1].router, RouterCache::Predictor));
        assert_cache_detach(caches, 14, &device, "mixed Cosine/Predictor");
    }
}

/// `End` with `Predictor` and mixed `Cosine` / `Predictor` stages: `forward`
/// equals `step` unrolled on outputs, caches and `kept_bs` in both step modes.
#[test]
fn predictor_and_mixed_forward_equals_step_unrolled() {
    let device = test_device();
    let cases: [(&str, &[(RoutingMode, RouterKind)], &[usize], usize); 5] = [
        ("pred-1", &[(RoutingMode::End, RouterKind::Predictor)], &[8], 12),
        (
            "pred-2",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Predictor)],
            &[6, 10],
            10,
        ),
        (
            "end-cos-pred",
            &[(RoutingMode::End, RouterKind::Cosine), (RoutingMode::End, RouterKind::Predictor)],
            &[6, 10],
            10,
        ),
        (
            "start-cos-pred",
            &[(RoutingMode::Start, RouterKind::Cosine), (RoutingMode::End, RouterKind::Predictor)],
            &[8, 8],
            12,
        ),
        (
            "pred-cos",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Cosine)],
            &[6, 10],
            10,
        ),
    ];
    for (name, stages, widths, main) in cases {
        let net = mixed_net(stages, widths, main, &device);
        let x = randn([3, 12, widths[0]], &device);
        let (y_fwd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
        let kept0 = bools(routing[0].kept_bs.clone());
        assert!(
            kept0.iter().any(|&b| b) && kept0.iter().any(|&b| !b),
            "{name}: expected both kept and non-kept positions at stage 0"
        );
        for mode in [StepMode::Masked, StepMode::Gathered] {
            let (y_step, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
            let tag = format!("{name}, {mode:?}");
            assert_eq!(kept0, bools(Tensor::cat(kept, 1)), "{tag}: kept_bs differs");
            assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{tag}: outputs");
            assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{tag}: caches");
        }
    }
}

/// `End` with `Predictor` and mixed `Cosine` / `Predictor` stages: `forward`
/// and `step` unrolled produce the same gradients for every float parameter
/// and for the input, across both step modes.
#[test]
fn predictor_and_mixed_forward_and_step_have_the_same_gradients() {
    let device = test_device().autodiff();
    // With random draws, stage 1 can keep no position (`assert_every_stage_keeps`).
    // With seed 0, each stage keeps a position.
    let _draws = FixedDraws::new(&device, 0);
    let cases: [(&str, &[(RoutingMode, RouterKind)]); 3] = [
        (
            "pred-pred",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Predictor)],
        ),
        (
            "cos-pred",
            &[(RoutingMode::End, RouterKind::Cosine), (RoutingMode::End, RouterKind::Predictor)],
        ),
        (
            "pred-cos",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Cosine)],
        ),
    ];
    for (name, stages) in cases {
        let net = mixed_net(stages, &[6, 10], 10, &device);
        let x = randn([2, 12, 6], &device).require_grad();
        let w_bsd = randn([2, 12, 6], &device);

        let grads_of = |y_bsd: Tensor<3>| einsum!("bsd,bsd->", y_bsd, &w_bsd).backward();
        let (y_fwd, _, routing) = net.forward(x.clone(), None, ((), ()), None);
        assert_every_stage_keeps(&routing, name);
        let g_fwd = grads_of(y_fwd);
        assert!(param_grads(&net, &g_fwd).iter().any(|(p, _)| p.contains("Predictor.proj.weight")));
        assert!(param_grads(&net, &g_fwd).iter().any(|(p, _)| p.contains("Predictor.proj.bias")));

        for mode in [StepMode::Masked, StepMode::Gathered] {
            let tag = format!("{name}, {mode:?}");
            let (y_step, _, _) = step_unrolled(&net, x.clone(), None, mode);
            let g_step = grads_of(y_step);
            assert_param_grads_match(&net, &g_fwd, &g_step, true, &tag);
            assert!(
                max_rel_diff(x.grad(&g_step).unwrap(), x.grad(&g_fwd).unwrap()) < dtype_tol(1e-3),
                "{tag}: input grad"
            );
        }
    }
}

/// `End` with `Predictor` and mixed `Cosine` / `Predictor` stages: a
/// `forward` split into two windows through the cache equals one `forward`.
#[test]
fn predictor_and_mixed_forward_splits_into_windows_through_the_cache() {
    let device = test_device();
    let cases: [(&str, &[(RoutingMode, RouterKind)]); 3] = [
        (
            "pred-pred",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Predictor)],
        ),
        (
            "cos-pred",
            &[(RoutingMode::End, RouterKind::Cosine), (RoutingMode::End, RouterKind::Predictor)],
        ),
        (
            "pred-cos",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Cosine)],
        ),
    ];
    for (name, stages) in cases {
        let net = mixed_net(stages, &[8, 8], 12, &device);
        let x = randn([2, 13, 8], &device);
        let (y_all, c_all, _) = net.forward(x.clone(), None, ((), ()), None);
        let (y_a, c, _) = net.forward(x.clone().narrow(1, 0, 6), None, ((), ()), None);
        let (y_b, c, _) = net.forward(x.narrow(1, 6, 7), Some(c), ((), ()), None);
        assert!(max_rel_diff(y_all, Tensor::cat(vec![y_a, y_b], 1)) < dtype_tol(TOL), "{name}: outputs");
        assert!(cache_diff(c_all, c) < dtype_tol(TOL), "{name}: caches");
    }
}

/// `End` with `Predictor` and mixed `Cosine` / `Predictor` stages: each
/// right-padded row matches that row run alone, from a warm cache and from
/// no cache, including an empty row.
#[test]
fn predictor_and_mixed_padded_rows_match_each_row_alone() {
    let device = test_device();
    let cases: [(&str, &[(RoutingMode, RouterKind)]); 2] = [
        (
            "pred-pred",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Predictor)],
        ),
        (
            "cos-pred",
            &[(RoutingMode::End, RouterKind::Cosine), (RoutingMode::End, RouterKind::Predictor)],
        ),
    ];
    let lens = [11usize, 4, 0];
    for (name, stages) in cases {
        let net = mixed_net(stages, &[8, 8], 12, &device);
        let x = randn([3, 11, 8], &device);
        let (_, warm, _) = net.forward(randn([3, 5, 8], &device), None, ((), ()), None);
        assert_padded_rows_isolated(&net, &x, &lens, Some(warm), &format!("{name}, warm"));
        assert_padded_rows_isolated(&net, &x, &lens, None, &format!("{name}, fresh"));
    }
}

/// With `Predictor` stages, `force_last` forces `p = 1.0` at the last real
/// position of every non-empty row, leaves empty rows untouched, and
/// preserves padded-row isolation.
#[test]
fn predictor_force_last_closes_the_last_real_position() {
    let device = test_device();
    let mut hnet_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::Predictor),
        (RoutingMode::End, RouterKind::Predictor),
    ]);
    for stage in &mut hnet_shape.stages {
        stage.force_last = true;
    }

    // Zero-initialized predictors output p = 0.5 everywhere, so only
    // `force_last` keeps positions.
    let zero_pred = init_net(&hnet_shape, &[8, 8], 12, &device);
    let x = randn([2, 6, 8], &device);
    let (_, _, routing) = zero_pred.forward(x, None, ((), ()), None);
    let last_only = [false, false, false, false, false, true];
    assert_eq!(bools(routing[0].kept_bs.clone()), last_only.repeat(2));
    let probs0: Vec<f32> = routing[0].prob_bs.clone().into_data().try_into_vec_as().unwrap();
    for (idx, p) in probs0.iter().enumerate() {
        let want = if idx % 6 == 5 { 1.0 } else { 0.5 };
        assert!((p - want).abs() < dtype_tol(1e-5), "unpadded idx {idx}: got {p}, want {want}");
    }
    assert_eq!(bools(routing[1].kept_bs.clone()), vec![true, true]);

    // Right-padded batch with lengths [7, 3, 1, 0].
    let x_pad = randn([4, 7, 8], &device);
    let pad = right_pad(&[7, 3, 1, 0], 7, &device);
    let (_, _, routing) = zero_pred.forward(x_pad, None, ((), ()), Some(pad));
    let mut want_kept = vec![false; 4 * 7];
    want_kept[6] = true;
    want_kept[7 + 2] = true;
    want_kept[14] = true;
    assert_eq!(bools(routing[0].kept_bs.clone()), want_kept);
    assert_eq!(bools(routing[1].kept_bs.clone()), vec![true, true, true, false]);

    // Padded-row isolation with active mixed [Cosine, Predictor] and `force_last`.
    let mut mixed_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::Cosine),
        (RoutingMode::End, RouterKind::Predictor),
    ]);
    for stage in &mut mixed_shape.stages {
        stage.force_last = true;
    }
    let mut active = init_net(&mixed_shape, &[8, 8], 12, &device);
    activate_predictors(&mut active.stages);
    let x_iso = randn([3, 9, 8], &device);
    assert_padded_rows_isolated(&active, &x_iso, &[9, 4, 0], None, "mixed force_last");
}

/// With a `Predictor` at stage 0, `force_end_on_start` forces `p = 1.0` on
/// the last start embedding in both `forward_opened` and `prime`. Outputs,
/// caches and gradients match across 1-stage `Predictor` and 2-stage mixed
/// `[Predictor, Cosine]` in both step modes. The subscript `v` is the
/// vocabulary axis.
#[test]
fn predictor_force_end_on_start_matches_prime_then_steps() {
    let device = test_device().autodiff();
    // With random draws, stage 1 can keep no position (`assert_every_stage_keeps`).
    // With seed 0, each stage keeps a position.
    let _draws = FixedDraws::new(&device, 0);

    // Zero-init 1-stage Predictor: only position `n_start - 1` is kept.
    let blocks1 = [RefBlockConfig::new(8)];
    let zero_pred = HNetVocabShape::new(
        shape_with_routers(&[(RoutingMode::End, RouterKind::Predictor)]),
        11,
    )
    .with_n_start_embeddings(3)
    .with_force_end_on_start(true)
    .init(&blocks1, &RefBlockConfig::new(8), &device);
    let ids = Tensor::<2, Int>::random([2, 5], Distribution::Uniform(0.0, 11.0), &device);
    let flags = Tensor::<2, Int>::zeros([2, 5], &device);
    let x = Tensor::stack::<3>(vec![ids, flags], 2);

    let (logits_fwd, c_fwd, routing) = zero_pred.forward_opened(x.clone(), ((), ()), None);
    let want_kept = [false, false, true, false, false, false, false, false];
    assert_eq!(bools(routing[0].kept_bs.clone()), want_kept.repeat(2));
    let probs: Vec<f32> = routing[0].prob_bs.clone().into_data().try_into_vec_as().unwrap();
    for (idx, p) in probs.iter().enumerate() {
        let want = if idx % 8 == 2 { 1.0 } else { 0.5 };
        assert!((p - want).abs() < dtype_tol(1e-5), "idx {idx}: got {p}, want {want}");
    }
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (logits_step, caches) = prime_then_step(&zero_pred, x.clone(), mode);
        assert!(max_rel_diff(logits_fwd.clone().narrow(1, 2, 6), logits_step) < dtype_tol(TOL));
        assert!(cache_diff(c_fwd.clone(), caches) < dtype_tol(TOL));
    }

    // Active 1-stage Predictor (n_start = 1) and 2-stage mixed [Predictor, Cosine] (n_start = 3).
    let cases: [(&str, &[(RoutingMode, RouterKind)], usize); 2] = [
        ("pred-1", &[(RoutingMode::End, RouterKind::Predictor)], 1),
        (
            "pred-cos-2",
            &[(RoutingMode::End, RouterKind::Predictor), (RoutingMode::End, RouterKind::Cosine)],
            3,
        ),
    ];
    for (name, stages, n_start) in cases {
        let blocks: Vec<_> = (0..stages.len()).map(|_| RefBlockConfig::new(8)).collect();
        let mut net = HNetVocabShape::new(shape_with_routers(stages), 11)
            .with_n_start_embeddings(n_start)
            .with_force_end_on_start(true)
            .init(&blocks, &RefBlockConfig::new(10), &device);
        redraw_residuals(&mut net.hnet.stages);
        activate_predictors(&mut net.hnet.stages);

        let ids = Tensor::<2, Int>::random([2, 7], Distribution::Uniform(0.0, 11.0), &device);
        let flags = Tensor::<2, Int>::zeros([2, 7], &device);
        let x = Tensor::stack::<3>(vec![ids, flags], 2);
        let (logits_fwd_bsv, c_fwd, routing) = net.forward_opened(x.clone(), ((), ()), None);
        let forced_col = bools(routing[0].kept_bs.clone().narrow(1, n_start - 1, 1));
        assert!(forced_col.iter().all(|&b| b), "{name}: last start embedding must be kept");
        assert_every_stage_keeps(&routing, name);

        let w_bsv = randn([2, 8, 12], &device);
        let g_fwd = einsum!("bsv,bsv->", logits_fwd_bsv.clone().narrow(1, n_start - 1, 8), &w_bsv).backward();

        for mode in [StepMode::Masked, StepMode::Gathered] {
            let tag = format!("{name}, n_start={n_start}, {mode:?}");
            let (logits_step_bsv, caches) = prime_then_step(&net, x.clone(), mode);
            assert!(
                max_rel_diff(logits_fwd_bsv.clone().narrow(1, n_start - 1, 8), logits_step_bsv.clone())
                    < dtype_tol(TOL),
                "{tag}: logits"
            );
            assert!(cache_diff(c_fwd.clone(), caches) < dtype_tol(TOL), "{tag}: caches");
            let g_step = einsum!("bsv,bsv->", logits_step_bsv, &w_bsv).backward();
            assert_param_grads_match(&net, &g_fwd, &g_step, false, &tag);
        }
    }
}

/// The Muon plan keeps `Predictor` router weights and biases on the fallback
/// optimizer while scoping layer-stack weights in mixed `Cosine` /
/// `Predictor` stages.
#[cfg(feature = "optim")]
#[test]
fn muon_plan_keeps_predictor_router_on_fallback() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(6), RefBlockConfig::new(8)];
    let main = RefBlockConfig::new(10);
    let shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::Cosine),
        (RoutingMode::End, RouterKind::Predictor),
    ]);
    let net = shape.init(&blocks, &main, &device);
    let plan = shape.muon_plan(&blocks, &main);
    let report = plan.describe(&net);
    let line = |path: &str| {
        report
            .lines()
            .find(|l| l.contains(path))
            .unwrap_or_else(|| panic!("no line for {path} in\n{report}"))
            .to_string()
    };
    assert!(line("stages.0.encoder.real_layers.0.block.in_proj.weight").ends_with("muon[all:6]"));
    assert!(line("stages.1.encoder.real_layers.0.block.in_proj.weight").ends_with("muon[all:8]"));
    assert!(line("main.layers.real_layers.0.block.in_proj.weight").ends_with("muon[all:10]"));
    assert!(line("stages.0.router.Cosine.q_proj.weight").ends_with("fallback"));
    assert!(line("stages.0.router.Cosine.k_proj.weight").ends_with("fallback"));
    assert!(line("stages.1.router.Predictor.proj.weight").ends_with("fallback"));
    assert!(line("stages.1.router.Predictor.proj.bias").ends_with("fallback"));
}

// ---------------------------------------------------------------------------
// Optional stage decoder, forward_main and DownsampleGrad
// ---------------------------------------------------------------------------

/// Build a decoder-less `HNetShape` with per-stage `(RoutingMode, RouterKind,
/// DownsampleGrad)` settings. Two layers per stack.
fn decoderless_shape(stages: &[(RoutingMode, RouterKind, DownsampleGrad)]) -> HNetShape {
    let stack = || NetworkShape::new(2);
    HNetShape::new(
        stages
            .iter()
            .map(|&(mode, kind, grad)| {
                HNetStageShape::new(stack())
                    .with_routing_mode(mode)
                    .with_router_kind(kind)
                    .with_downsample_grad(grad)
            })
            .collect(),
        stack(),
    )
    .with_smooth_scan_block(4)
}

#[test]
#[should_panic(expected = "all H-Net stages must either have a decoder or omit it")]
fn mixed_decoder_presence_some_then_none_panics() {
    let device = test_device();
    let stack = || NetworkShape::new(1);
    let shape = HNetShape::new(
        vec![HNetStageShape::with_stacks(stack(), stack()), HNetStageShape::new(stack())],
        stack(),
    );
    let blocks = [RefBlockConfig::new(6), RefBlockConfig::new(6)];
    let _ = shape.init(&blocks, &RefBlockConfig::new(6), &device);
}

#[test]
#[should_panic(expected = "all H-Net stages must either have a decoder or omit it")]
fn mixed_decoder_presence_none_then_some_panics() {
    let device = test_device();
    let stack = || NetworkShape::new(1);
    let shape = HNetShape::new(
        vec![HNetStageShape::new(stack()), HNetStageShape::with_stacks(stack(), stack())],
        stack(),
    );
    let blocks = [RefBlockConfig::new(6), RefBlockConfig::new(6)];
    let _ = shape.init(&blocks, &RefBlockConfig::new(6), &device);
}

#[test]
#[should_panic(expected = "decoder-less stage")]
fn scale_kept_ste_with_decoder_panics() {
    let device = test_device();
    let stack = || NetworkShape::new(1);
    let stage = HNetStageShape::with_stacks(stack(), stack())
        .with_downsample_grad(DownsampleGrad::ScaleKeptSte);
    let shape = HNetShape::new(vec![stage], stack());
    let _ = shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(6), &device);
}

#[test]
#[should_panic(expected = "decoder-less stage")]
fn smooth_downsampled_with_decoder_panics() {
    let device = test_device();
    let stack = || NetworkShape::new(1);
    let stage = HNetStageShape::with_stacks(stack(), stack())
        .with_downsample_grad(DownsampleGrad::SmoothDownsampled);
    let shape = HNetShape::new(vec![stage], stack());
    let _ = shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(6), &device);
}

/// Decoder-less stages allocate no decoder stacks, decoder norms or residual
/// projections. They hold empty decoder caches, count only encoder and main
/// residual branches, and omit absent decoders from the Muon plan.
#[test]
fn decoderless_stage_omits_decoder_weights_caches_and_muon_entries() {
    let blocks = [RefBlockConfig::new(6), RefBlockConfig::new(8)];
    let main = RefBlockConfig::new(10);
    let mut hnet_shape = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Cosine, DownsampleGrad::ScaleKeptSte),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::SmoothDownsampled),
    ]);
    hnet_shape.stages[0].learnable_init_smooth = true;

    // 2 layers per encoder, 0 decoder branches, 2 layers in main => depths [2, 4] and 6.
    assert_eq!(hnet_shape.residual_depths(), (vec![2, 4], 6));

    for device in [test_device(), test_device().autodiff().gradient_checkpointing()] {
        let net = hnet_shape.init(&blocks, &main, &device);
        assert!(!net.has_decoders());
        for stage in &net.stages {
            assert!(stage.decoder.is_none());
            assert!(stage.decoder_norm.is_none());
            assert!(stage.residual_proj.is_none());
        }

        let caches = net.fresh_caches(2, &device);
        for stage_cache in &caches.stages {
            assert!(stage_cache.decoder.is_empty());
        }
        // Stage 0 (Cosine): 2 enc + 2 router + 1 smooth + 0 dec = 5.
        // Stage 1 (Predictor): 2 enc + 0 router + 1 smooth + 0 dec = 3.
        // Main: 2. Total = 10.
        assert_cache_detach(caches, 10, &device, "decoder-less fresh_caches");
    }

    #[cfg(feature = "optim")]
    {
        let device = test_device();
        let net = hnet_shape.init(&blocks, &main, &device);
        let plan = hnet_shape.muon_plan(&blocks, &main);
        let report = plan.describe(&net);
        assert!(!report.contains(".decoder."), "unexpected decoder entry in:\n{report}");
        assert!(!report.contains("decoder_norm"), "unexpected decoder_norm entry in:\n{report}");
        assert!(!report.contains("residual_proj"), "unexpected residual_proj entry in:\n{report}");
        let line = |path: &str| {
            report
                .lines()
                .find(|l| l.contains(path))
                .unwrap_or_else(|| panic!("no line for {path} in\n{report}"))
                .to_string()
        };
        assert!(line("stages.0.encoder.real_layers.0.block.in_proj.weight").ends_with("muon[all:6]"));
        assert!(line("stages.1.encoder.real_layers.0.block.in_proj.weight").ends_with("muon[all:8]"));
        assert!(line("main.layers.real_layers.0.block.in_proj.weight").ends_with("muon[all:10]"));
        assert!(line("stages.0.init_smooth").ends_with("fallback"));
        assert!(line("stages.0.router.Cosine.q_proj.weight").ends_with("fallback"));
        assert!(line("stages.1.router.Predictor.proj.weight").ends_with("fallback"));
        assert!(line("stages.1.router.Predictor.proj.bias").ends_with("fallback"));
    }
}

#[test]
#[should_panic(expected = "HNet::forward requires a decoder")]
fn forward_on_decoderless_hnet_panics() {
    let device = test_device();
    let hnet_shape = decoderless_shape(&[(RoutingMode::End, RouterKind::Cosine, DownsampleGrad::None)]);
    let net = hnet_shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(8), &device);
    let _ = net.forward(randn([2, 5, 6], &device), None, ((), ()), None);
}

#[test]
#[should_panic(expected = "HNet::step requires a decoder")]
fn step_on_decoderless_hnet_panics() {
    let device = test_device();
    let hnet_shape = decoderless_shape(&[(RoutingMode::End, RouterKind::Cosine, DownsampleGrad::None)]);
    let net = hnet_shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(8), &device);
    let _ = net.step(randn([2, 6], &device), None, StepMode::Masked);
}

/// Real chunk count per row from an optional inner right-padding mask.
fn real_counts(pad_bk: Option<&Tensor<2, Bool>>, batch: usize, len: usize) -> Vec<usize> {
    match pad_bk {
        None => vec![len; batch],
        Some(pad) => {
            let flags = bools(pad.clone());
            (0..batch)
                .map(|b| flags[b * len..(b + 1) * len].iter().filter(|&&p| !p).count())
                .collect()
        }
    }
}

/// Assert that padded rows in `forward_main` match each row run alone on
/// real main-stack outputs, caches and stage-0 routing.
fn assert_forward_main_padded_rows_isolated(
    net: &Net,
    x: &Tensor<3>,
    lens: &[usize],
    warm: Option<HNetCaches<RefBlock, RefBlock>>,
    label: &str,
) {
    let [batch, seq, _] = x.dims();
    let device = x.device();
    let pad_bs = right_pad(lens, seq, &device);
    let (y_pad, pad_main, c_pad, r_pad) = net.forward_main(x.clone(), warm.clone(), ((), ()), Some(pad_bs));
    let [_, k_main, d_main] = y_pad.dims();
    assert_eq!(d_main, net.main.width(), "{label}: main output width");
    let counts = real_counts(pad_main.as_ref(), batch, k_main);
    let fresh_caches = net.fresh_caches(batch, &device);

    let row_cache = |c: HNetCaches<RefBlock, RefBlock>, b: usize| {
        let idx = Tensor::<1, Int>::from_data([b as i64], &device);
        cache::gather_rows(c, &idx)
    };

    for (b, &len) in lens.iter().enumerate() {
        let warm_b = warm.as_ref().map(|w| row_cache(w.clone(), b));
        if len == 0 {
            assert_eq!(counts[b], 0, "{label}: empty row {b} must have 0 main chunks");
            let base = warm_b.unwrap_or_else(|| row_cache(fresh_caches.clone(), b));
            assert!(cache_diff(row_cache(c_pad.clone(), b), base) < dtype_tol(TOL), "{label}: empty row {b} cache");
            continue;
        }
        let x_b = x.clone().narrow(0, b, 1).narrow(1, 0, len);
        let (y_b, pad_b, c_b, r_b) = net.forward_main(x_b, warm_b, ((), ()), None);
        let [_, k_b, _] = y_b.dims();
        let real_b = real_counts(pad_b.as_ref(), 1, k_b)[0];
        assert_eq!(counts[b], real_b, "{label}: row {b} main chunk count");
        if real_b > 0 {
            let y_got = y_pad.clone().narrow(0, b, 1).narrow(1, 0, real_b);
            let y_want = y_b.narrow(1, 0, real_b);
            assert!(max_rel_diff(y_want, y_got) < dtype_tol(TOL), "{label}: row {b} outputs");
        }
        assert!(cache_diff(row_cache(c_pad.clone(), b), c_b) < dtype_tol(TOL), "{label}: row {b} caches");
        if !r_pad.is_empty() {
            let p_got = r_pad[0].prob_bs.clone().narrow(0, b, 1).narrow(1, 0, len);
            assert!(max_rel_diff(r_b[0].prob_bs.clone(), p_got) < dtype_tol(TOL), "{label}: row {b} probs");
            let k_got = bools(r_pad[0].kept_bs.clone().narrow(0, b, 1).narrow(1, 0, len));
            assert_eq!(k_got, bools(r_b[0].kept_bs.clone()), "{label}: row {b} kept mask");
        }
    }
}

/// `HNet::forward_main` runs on 0-stage, 1-stage and 2-stage decoder-less
/// H-Nets, returns full `main.width()`, matches explicit `fresh_caches`,
/// splits cleanly into windows through the cache, and isolates padded rows.
#[test]
fn forward_main_runs_single_and_multi_stage_decoderless_hnet() {
    let device = test_device();

    // 0-stage H-Net (main stack alone): `forward_main` matches `forward` and
    // preserves input right padding.
    let zero_stage_shape = decoderless_shape(&[]);
    let net0: Net = zero_stage_shape.init::<RefBlockConfig, _>(&[], &RefBlockConfig::new(8), &device);
    let x0 = randn([2, 6, 8], &device);
    let pad0 = right_pad(&[6, 3], 6, &device);
    let (ym0, pm0, cm0, rm0) = net0.forward_main(x0.clone(), None, ((), ()), Some(pad0.clone()));
    let (yf0, cf0, rf0) = net0.forward(x0, None, ((), ()), Some(pad0.clone()));
    assert!(rm0.is_empty() && rf0.is_empty());
    assert_eq!(bools(pm0.expect("0-stage returns pad")), bools(pad0));
    assert!(max_rel_diff(yf0.clone().narrow(0, 0, 1), ym0.clone().narrow(0, 0, 1)) < dtype_tol(TOL));
    assert!(
        max_rel_diff(
            yf0.narrow(0, 1, 1).narrow(1, 0, 3),
            ym0.narrow(0, 1, 1).narrow(1, 0, 3),
        ) < dtype_tol(TOL)
    );
    assert!(cache_diff(cf0, cm0) < dtype_tol(TOL));

    // 1-stage and 2-stage decoder-less H-Nets (with widening `d_0 < d_1 < d_main`).
    let cases: [(&str, &[(RoutingMode, RouterKind, DownsampleGrad)], &[usize], usize); 3] = [
        ("1-stage-start", &[(RoutingMode::Start, RouterKind::Cosine, DownsampleGrad::None)], &[6], 10),
        ("1-stage-end-pred", &[(RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None)], &[6], 10),
        (
            "2-stage-end-mix",
            &[
                (RoutingMode::End, RouterKind::Cosine, DownsampleGrad::None),
                (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
            ],
            &[6, 8],
            12,
        ),
    ];

    for (name, stages, widths, main_d) in cases {
        let shape = decoderless_shape(stages).with_chunk_multiple(1);
        let blocks: Vec<_> = widths.iter().map(|&d| RefBlockConfig::new(d)).collect();
        let mut net = shape.init(&blocks, &RefBlockConfig::new(main_d), &device);
        activate_predictors(&mut net.stages);

        // Single-row windowed carry: two windows match one full `forward_main`.
        let x1 = randn([1, 32, widths[0]], &device);
        let (y_all, pad_all, c_all, r_all) = net.forward_main(x1.clone(), None, ((), ()), None);
        assert_eq!(y_all.dims()[2], main_d, "{name}: full main width");
        assert!(pad_all.is_none(), "{name}: single unpadded row has no inner padding");
        assert_eq!(r_all.len(), stages.len());
        let expected_k: usize = bools(r_all.last().unwrap().kept_bs.clone()).iter().filter(|&&b| b).count();
        assert_eq!(y_all.dims()[1], expected_k, "{name}: inner sequence length");
        assert!(expected_k > 0, "{name}: test needs active chunks");

        // Explicit `fresh_caches` matches `None`.
        let zero = net.fresh_caches(1, &device);
        let (y_z, pad_z, c_z, _) = net.forward_main(x1.clone(), Some(zero), ((), ()), None);
        assert!(pad_z.is_none());
        assert!(max_rel_diff(y_all.clone(), y_z) < dtype_tol(TOL), "{name}: fresh_caches outputs");
        assert!(cache_diff(c_all.clone(), c_z) < dtype_tol(TOL), "{name}: fresh_caches final caches");

        let (y_a, _, c_a, _) = net.forward_main(x1.clone().narrow(1, 0, 16), None, ((), ()), None);
        let (y_b, _, c_b, _) = net.forward_main(x1.narrow(1, 16, 16), Some(c_a), ((), ()), None);
        let parts: Vec<Tensor<3>> = [y_a, y_b].into_iter().filter(|t| t.dims()[1] > 0).collect();
        let y_cat = Tensor::cat(parts, 1);
        assert!(max_rel_diff(y_all, y_cat) < dtype_tol(TOL), "{name}: windowed outputs");
        assert!(cache_diff(c_all, c_b) < dtype_tol(TOL), "{name}: windowed caches");

        // Padded-row isolation (fresh and warm).
        let x_pad = randn([3, 11, widths[0]], &device);
        let (_, _, warm, _) = net.forward_main(randn([3, 4, widths[0]], &device), None, ((), ()), None);
        assert_forward_main_padded_rows_isolated(&net, &x_pad, &[11, 5, 0], None, &format!("{name} fresh"));
        assert_forward_main_padded_rows_isolated(&net, &x_pad, &[11, 5, 0], Some(warm), &format!("{name} warm"));
    }
}

/// `HNet::forward_main` also runs on a full H-Net (with decoders). Its
/// routing and encoder/router/main caches match `HNet::forward`, while
/// decoder caches stay untouched at zero.
#[test]
fn forward_main_runs_on_full_hnet_and_skips_decoders() {
    let device = test_device();
    let hnet_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::Cosine),
        (RoutingMode::End, RouterKind::Predictor),
    ]);
    let mut full = init_net(&hnet_shape, &[6, 8], 12, &device);
    activate_predictors(&mut full.stages);

    let x = randn([3, 24, 6], &device);
    let pad = right_pad(&[24, 12, 0], 24, &device);
    let zero = full.fresh_caches(3, &device);

    let (y_main, pad_main, c_main, r_main) = full.forward_main(x.clone(), None, ((), ()), Some(pad.clone()));
    let (y_main_z, _, c_main_z, _) = full.forward_main(x.clone(), Some(zero.clone()), ((), ()), Some(pad.clone()));
    let (_y_full, c_full, r_full) = full.forward(x.clone(), None, ((), ()), Some(pad));

    assert_eq!(y_main.dims()[2], 12, "full H-Net forward_main returns main.width()");
    assert!(y_main.dims()[1] > 0, "expected active chunks");
    assert!(pad_main.is_some(), "empty row 2 produces inner padding");
    assert!(max_rel_diff(y_main.clone(), y_main_z) < dtype_tol(TOL), "fresh_caches matches None");
    assert!(cache_diff(c_main.clone(), c_main_z) < dtype_tol(TOL), "fresh_caches cache matches None");

    // Encoder, router and main caches match `HNet::forward`, while decoder caches stay at zero.
    assert!(cache_diff(c_main.main.clone(), c_full.main) < dtype_tol(TOL), "main caches match forward");
    for s in 0..full.stages.len() {
        assert!(cache_diff(c_main.stages[s].encoder.clone(), c_full.stages[s].encoder.clone()) < dtype_tol(TOL));
        assert!(cache_diff(c_main.stages[s].router.clone(), c_full.stages[s].router.clone()) < dtype_tol(TOL));
        assert_eq!(c_main.stages[s].decoder.len(), zero.stages[s].decoder.len());
        assert!(
            cache_diff(c_main.stages[s].decoder.clone(), zero.stages[s].decoder.clone()) < dtype_tol(TOL),
            "stage {s} decoder cache must stay untouched",
        );
        assert_eq!(bools(r_main[s].kept_bs.clone()), bools(r_full[s].kept_bs.clone()));
        assert!(max_rel_diff(r_main[s].prob_bs.clone(), r_full[s].prob_bs.clone()) < dtype_tol(TOL));
    }

    // Build an identical decoder-less H-Net sharing weights: outputs must match bit-for-bit.
    let mut enc_only = full.clone();
    for stage in &mut enc_only.stages {
        stage.decoder = None;
        stage.decoder_norm = None;
        stage.residual_proj = None;
    }
    let (y_enc, _, _, _) = enc_only.forward_main(x, None, ((), ()), Some(right_pad(&[24, 12, 0], 24, &device)));
    assert!(max_rel_diff(y_main, y_enc) < dtype_tol(TOL));
}

/// On a decoder-less H-Net with `force_last`, `forward_main` closes the last
/// real position of each non-empty row, marks only empty rows as padded in
/// `pad_main`, and isolates padded rows.
#[test]
fn forward_main_force_last_closes_last_real_position_on_padded_batch() {
    let device = test_device();
    let mut hnet_shape = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
    ]);
    for stage in &mut hnet_shape.stages {
        stage.force_last = true;
    }

    // Zero-init predictors keep only the forced last real position per non-empty row.
    let zero_pred = hnet_shape.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
    let x_pad = randn([4, 7, 6], &device);
    let pad = right_pad(&[7, 3, 1, 0], 7, &device);
    let (y_main, pad_main, _, routing) = zero_pred.forward_main(x_pad, None, ((), ()), Some(pad));
    assert_eq!(y_main.dims(), [4, 1, 10]);
    assert_eq!(bools(pad_main.expect("row 3 is empty")), vec![false, false, false, true]);

    let mut want_kept0 = vec![false; 4 * 7];
    want_kept0[6] = true;
    want_kept0[7 + 2] = true;
    want_kept0[14] = true;
    assert_eq!(bools(routing[0].kept_bs.clone()), want_kept0);
    assert_eq!(bools(routing[1].kept_bs.clone()), vec![true, true, true, false]);

    // Active mixed [Cosine, Predictor] with `force_last` preserves padded-row isolation.
    let mut active_shape = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Cosine, DownsampleGrad::None),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
    ]);
    for stage in &mut active_shape.stages {
        stage.force_last = true;
    }
    let mut active = active_shape.init(
        &[RefBlockConfig::new(6), RefBlockConfig::new(8)],
        &RefBlockConfig::new(10),
        &device,
    );
    activate_predictors(&mut active.stages);
    let x_iso = randn([3, 9, 6], &device);
    assert_forward_main_padded_rows_isolated(&active, &x_iso, &[9, 4, 0], None, "decoderless force_last");
}

/// When any stage keeps zero positions, `HNet::forward_main` returns a
/// zero-length main sequence `[batch, 0, d_main]` with `pad = None`, reports
/// inner stages absent and leaves skipped caches unchanged.
#[test]
fn forward_main_zero_chunk_skip_returns_zero_length_sequence() {
    let device = test_device();

    // Case 1: stage 0 keeps zero positions (zero-init Predictor).
    let shape0 = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
    ]);
    let net0 = shape0.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
    let zero0 = net0.fresh_caches(2, &device);
    let (y0, pad0, c0, r0) = net0.forward_main(randn([2, 5, 6], &device), None, ((), ()), None);
    assert_eq!(y0.dims(), [2, 0, 10]);
    assert!(pad0.is_none());
    assert!(bools(r0[0].kept_bs.clone()).iter().all(|&b| !b));
    assert!(bools(r0[1].pad_bs.clone().expect("stage 1 absent")).iter().all(|&b| b));
    assert!(cache_diff(c0.stages[1].clone(), zero0.stages[1].clone()) < dtype_tol(TOL));
    assert!(cache_diff(c0.main, zero0.main) < dtype_tol(TOL));

    // Case 2: stage 0 keeps chunks (`Start` + `Cosine`), stage 1 keeps zero (zero-init `Predictor`).
    let shape1 = decoderless_shape(&[
        (RoutingMode::Start, RouterKind::Cosine, DownsampleGrad::None),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
    ]);
    let net1 = shape1.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
    let zero1 = net1.fresh_caches(2, &device);
    let (y1, pad1, c1, r1) = net1.forward_main(randn([2, 6, 6], &device), None, ((), ()), None);
    assert_eq!(y1.dims(), [2, 0, 10]);
    assert!(pad1.is_none());
    assert!(bools(r1[0].kept_bs.clone()).iter().any(|&b| b));
    assert!(bools(r1[1].kept_bs.clone()).iter().all(|&b| !b));
    assert!(cache_diff(c1.main, zero1.main) < dtype_tol(TOL));
}

/// Mask out padded positions of `y_bkd` before a sum loss so padded slots
/// contribute zero gradient.
fn masked_main_loss(y_bkd: Tensor<3>, pad_bk: Option<&Tensor<2, Bool>>, w_bkd: Tensor<3>) -> Tensor<1> {
    let prod = y_bkd * w_bkd;
    let prod = match pad_bk {
        Some(pad) => {
            let [batch, k, d] = prod.dims();
            prod.mask_fill(pad.clone().unsqueeze_dim::<3>(2).expand([batch, k, d]), 0.0)
        }
        None => prod,
    };
    prod.sum()
}

/// Max absolute value of a named parameter's gradient, or `None` when absent.
fn grad_max_abs(net: &Net, grads: &Gradients, needle: &str) -> Option<f32> {
    let (_, grad) = param_grads(net, grads)
        .into_iter()
        .find(|(path, _)| path.contains(needle))
        .unwrap_or_else(|| panic!("no parameter matching `{needle}`"));
    grad.map(|g| g.abs().max().into_scalar::<f32>())
}

/// With `DownsampleGrad::None`, task loss on `forward_main` sends no gradient
/// to any stage router while still differentiating encoders and main stack.
#[test]
fn downsample_grad_none_sends_no_task_gradient_to_router() {
    let device = test_device().autodiff();
    // The encoders and the main stack get a task gradient only when each
    // stage keeps a position (`assert_every_stage_keeps`). With seed 0, each
    // stage keeps one.
    let _draws = FixedDraws::new(&device, 0);
    let shape = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Cosine, DownsampleGrad::None),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::None),
    ]);
    let mut net = shape.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
    activate_predictors(&mut net.stages);

    let x = randn([2, 24, 6], &device);
    let (y_main, pad_main, _, r_main) = net.forward_main(x, None, ((), ()), None);
    let [b, k, d] = y_main.dims();
    assert_every_stage_keeps(&r_main, "None");
    assert!(k > 0, "expected active chunks");
    let grads = masked_main_loss(y_main, pad_main.as_ref(), randn([b, k, d], &device)).backward();

    assert!(grad_max_abs(&net, &grads, "stages.0.router.Cosine.q_proj.weight").is_none());
    assert!(grad_max_abs(&net, &grads, "stages.0.router.Cosine.k_proj.weight").is_none());
    assert!(grad_max_abs(&net, &grads, "stages.1.router.Predictor.proj.weight").is_none());
    assert!(grad_max_abs(&net, &grads, "stages.1.router.Predictor.proj.bias").is_none());
    assert!(
        grad_max_abs(&net, &grads, "stages.0.encoder.real_layers.0.block.in_proj.weight").unwrap()
            > dtype_tol(1e-6)
    );
    assert!(
        grad_max_abs(&net, &grads, "main.layers.real_layers.0.block.in_proj.weight").unwrap()
            > dtype_tol(1e-6)
    );
}

/// `DownsampleGrad::ScaleKeptSte` keeps the same forward outputs and caches as
/// `DownsampleGrad::None`, isolates padded rows, and routes non-zero task
/// gradients to every stage router of a multi-stage decoder-less H-Net.
#[test]
fn downsample_grad_scale_kept_ste_routes_task_gradients_to_every_stage_router() {
    let device = test_device().autodiff();
    // With random draws, a stage can keep only the `force_last` positions
    // (`assert_every_stage_keeps_a_router_decision`). With seed 0, each stage
    // keeps a router decision.
    let _draws = FixedDraws::new(&device, 0);
    let shape = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Cosine, DownsampleGrad::ScaleKeptSte),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::ScaleKeptSte),
    ]);
    let mut net = shape.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
    activate_predictors(&mut net.stages);

    let mut plain = net.clone();
    for stage in &mut plain.stages {
        stage.downsample_grad = DownsampleGrad::None;
    }

    let x = randn([2, 24, 6], &device);
    let (y_ste, pad_ste, c_ste, r_ste) = net.forward_main(x.clone(), None, ((), ()), None);
    let (y_plain, _, c_plain, _) = plain.forward_main(x, None, ((), ()), None);
    let [b, k, d] = y_ste.dims();
    assert!(k > 0, "expected active chunks");
    assert_every_stage_keeps_a_router_decision(&r_ste, "ScaleKeptSte");

    // Forward value of `STE(P_k)` is 1.0, so outputs and caches match `None`.
    assert!(max_rel_diff(y_plain, y_ste.clone()) < dtype_tol(TOL), "STE forward matches None");
    assert!(cache_diff(c_plain, c_ste) < dtype_tol(TOL), "STE caches match None");

    // Task loss alone reaches every stage router.
    let grads = masked_main_loss(y_ste, pad_ste.as_ref(), randn([b, k, d], &device)).backward();
    for path in [
        "stages.0.router.Cosine.q_proj.weight",
        "stages.0.router.Cosine.k_proj.weight",
        "stages.1.router.Predictor.proj.weight",
        "stages.1.router.Predictor.proj.bias",
        "stages.0.encoder.real_layers.0.block.in_proj.weight",
        "stages.1.encoder.real_layers.0.block.in_proj.weight",
        "main.layers.real_layers.0.block.in_proj.weight",
    ] {
        let g = grad_max_abs(&net, &grads, path)
            .unwrap_or_else(|| panic!("ScaleKeptSte: `{path}` got no gradient"));
        assert!(g > dtype_tol(1e-6), "ScaleKeptSte: `{path}` gradient too small ({g})");
    }

    // Padded-row isolation holds under `ScaleKeptSte`.
    let x_pad = randn([3, 10, 6], &device);
    assert_forward_main_padded_rows_isolated(&net, &x_pad, &[10, 4, 0], None, "ScaleKeptSte");
}

/// `DownsampleGrad::SmoothDownsampled` runs chunked EMA smoothing on the
/// downward path. It routes non-zero task gradients to every stage router and
/// `init_smooth`, carries `smooth_bd` across windows, isolates padded rows,
/// and skips cleanly on zero chunks.
#[test]
fn downsample_grad_smooth_downsampled_routes_task_gradients_and_carries_state() {
    let device = test_device().autodiff();
    // With random draws, a stage can keep only the `force_last` positions
    // (`assert_every_stage_keeps_a_router_decision`). With seed 0, each stage
    // keeps a router decision.
    let _draws = FixedDraws::new(&device, 0);
    let mut shape = decoderless_shape(&[
        (RoutingMode::End, RouterKind::Cosine, DownsampleGrad::SmoothDownsampled),
        (RoutingMode::End, RouterKind::Predictor, DownsampleGrad::SmoothDownsampled),
    ])
    .with_chunk_multiple(1);
    shape.stages[0].learnable_init_smooth = true;
    let mut net = shape.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
    activate_predictors(&mut net.stages);

    let mut plain = net.clone();
    for stage in &mut plain.stages {
        stage.downsample_grad = DownsampleGrad::None;
    }

    let x = randn([2, 24, 6], &device);
    let (y_sm, pad_sm, _, r_sm) = net.forward_main(x.clone(), None, ((), ()), None);
    let (y_plain, _, _, _) = plain.forward_main(x.clone(), None, ((), ()), None);
    let [b, k, d] = y_sm.dims();
    assert!(k > 0, "expected active chunks");
    assert_every_stage_keeps_a_router_decision(&r_sm, "SmoothDownsampled");
    if y_plain.dims() == y_sm.dims() {
        assert!(
            max_rel_diff(y_plain, y_sm.clone()) > dtype_tol(1e-3),
            "SmoothDownsampled must change the downsampled representations",
        );
    }

    // On a 1-stage H-Net, routing is identical so output shapes always match
    // and `SmoothDownsampled` visibly changes `y_main`.
    let one_shape = decoderless_shape(&[(RoutingMode::End, RouterKind::Cosine, DownsampleGrad::SmoothDownsampled)]);
    let one_sm = one_shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(10), &device);
    let mut one_plain = one_sm.clone();
    one_plain.stages[0].downsample_grad = DownsampleGrad::None;
    let (y1_sm, _, _, _) = one_sm.forward_main(x.clone(), None, ((), ()), None);
    let (y1_plain, _, _, _) = one_plain.forward_main(x, None, ((), ()), None);
    assert_eq!(y1_sm.dims(), y1_plain.dims());
    assert!(
        max_rel_diff(y1_plain, y1_sm) > dtype_tol(1e-3),
        "1-stage SmoothDownsampled must change the downsampled representations",
    );

    // Task loss alone reaches every stage router and learnable `init_smooth`.
    let grads = masked_main_loss(y_sm, pad_sm.as_ref(), randn([b, k, d], &device)).backward();
    for path in [
        "stages.0.router.Cosine.q_proj.weight",
        "stages.0.router.Cosine.k_proj.weight",
        "stages.0.init_smooth",
        "stages.1.router.Predictor.proj.weight",
        "stages.1.router.Predictor.proj.bias",
        "stages.0.encoder.real_layers.0.block.in_proj.weight",
        "stages.1.encoder.real_layers.0.block.in_proj.weight",
        "main.layers.real_layers.0.block.in_proj.weight",
    ] {
        let g = grad_max_abs(&net, &grads, path)
            .unwrap_or_else(|| panic!("SmoothDownsampled: `{path}` got no gradient"));
        assert!(g > dtype_tol(1e-6), "SmoothDownsampled: `{path}` gradient too small ({g})");
    }

    // Windowed cache carry matches a single `forward_main` (proves `smooth_bd` carry).
    let x1 = randn([1, 32, 6], &device);
    let (y_all, _, c_all, _) = net.forward_main(x1.clone(), None, ((), ()), None);
    let (y_a, _, c_a, _) = net.forward_main(x1.clone().narrow(1, 0, 16), None, ((), ()), None);
    let (y_b, _, c_b, _) = net.forward_main(x1.narrow(1, 16, 16), Some(c_a), ((), ()), None);
    assert!(y_all.dims()[1] > 0, "SmoothDownsampled windowed test needs active chunks");
    let parts: Vec<Tensor<3>> = [y_a, y_b].into_iter().filter(|t| t.dims()[1] > 0).collect();
    assert!(max_rel_diff(y_all, Tensor::cat(parts, 1)) < dtype_tol(TOL), "SmoothDownsampled windowed outputs");
    assert!(cache_diff(c_all, c_b) < dtype_tol(TOL), "SmoothDownsampled windowed caches");

    // Padded-row isolation (fresh and warm).
    let x_pad = randn([3, 10, 6], &device);
    let (_, _, warm, _) = net.forward_main(randn([3, 4, 6], &device), None, ((), ()), None);
    assert_forward_main_padded_rows_isolated(&net, &x_pad, &[10, 4, 0], None, "SmoothDownsampled fresh");
    assert_forward_main_padded_rows_isolated(&net, &x_pad, &[10, 4, 0], Some(warm), "SmoothDownsampled warm");

    // Zero-chunk skip under `SmoothDownsampled` preserves `smooth_bd` and returns `[batch, 0, d_main]`.
    let zero_shape = decoderless_shape(&[(RoutingMode::End, RouterKind::Predictor, DownsampleGrad::SmoothDownsampled)]);
    let zero_net = zero_shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(10), &device);
    let zero_c = zero_net.fresh_caches(2, &device);
    let (y_z, pad_z, c_z, _) = zero_net.forward_main(randn([2, 5, 6], &device), None, ((), ()), None);
    assert_eq!(y_z.dims(), [2, 0, 10]);
    assert!(pad_z.is_none());
    assert!(max_rel_diff(c_z.stages[0].smooth_bd.clone(), zero_c.stages[0].smooth_bd.clone()) < dtype_tol(TOL));
}

// ---------------------------------------------------------------------------
// Extended routers (DeltaMlp, ScaledCosine, LinearPredictor, MlpPredictor),
// gated_dechunk and width_proj
// ---------------------------------------------------------------------------

/// `DeltaMlp`, `ScaledCosine`, `LinearPredictor`, and `MlpPredictor` all match
/// between `forward`, `step` unrolled (Masked and Gathered), windowed `forward`,
/// and padded-row isolation, and deliver gradients to their parameters.
#[test]
fn extended_routers_forward_step_window_and_grad_parity() {
    let device = test_device().autodiff();
    let kinds = [
        RouterKind::DeltaMlp,
        RouterKind::ScaledCosine,
        RouterKind::LinearPredictor,
        RouterKind::MlpPredictor,
    ];
    for kind in kinds {
        let hnet_shape = shape_with_routers(&[
            (RoutingMode::End, kind),
            (RoutingMode::End, kind),
        ]);
        let mut net = init_net(&hnet_shape, &[8, 8], 10, &device);
        // Nudge biases slightly positive so both stages always have kept and
        // non-kept positions on a 16-token random input.
        for stage in &mut net.stages {
            match &mut stage.router {
                Router::DeltaMlp(r) => {
                    r.fc2.bias = r.fc2.bias.clone().map(|b| {
                        b.map(|t| Tensor::full(t.shape(), 0.2, &t.device()).set_require_grad(t.is_require_grad()))
                    });
                }
                Router::ScaledCosine(r) => {
                    r.bias = r.bias.clone().map(|t| {
                        Tensor::full(t.shape(), -2.0, &t.device()).set_require_grad(t.is_require_grad())
                    });
                }
                Router::Predictor(r) => {
                    r.proj.bias = r.proj.bias.clone().map(|b| {
                        b.map(|t| Tensor::full(t.shape(), 0.2, &t.device()).set_require_grad(t.is_require_grad()))
                    });
                }
                Router::MlpPredictor(r) => {
                    r.fc2.bias = r.fc2.bias.clone().map(|b| {
                        b.map(|t| Tensor::full(t.shape(), 0.2, &t.device()).set_require_grad(t.is_require_grad()))
                    });
                }
                _ => {}
            }
        }
        let x = randn([2, 16, 8], &device).require_grad();
        let w_bsd = randn([2, 16, 8], &device);

        // forward == step (outputs, caches, kept_bs, gradients)
        let (y_fwd_bsd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
        let kept0 = bools(routing[0].kept_bs.clone());
        let g_fwd = einsum!("bsd,bsd->", &y_fwd_bsd, &w_bsd).backward();
        for mode in [StepMode::Masked, StepMode::Gathered] {
            let tag = format!("{kind:?}, {mode:?}");
            let (y_step_bsd, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
            assert_eq!(kept0, bools(Tensor::cat(kept, 1)), "{tag}: kept_bs");
            assert!(max_rel_diff(y_fwd_bsd.clone(), y_step_bsd.clone()) < dtype_tol(TOL), "{tag}: outputs");
            assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{tag}: caches");
            let g_step = einsum!("bsd,bsd->", y_step_bsd, &w_bsd).backward();
            assert_param_grads_match(&net, &g_fwd, &g_step, false, &tag);
        }

        // windowed forward == single forward
        let xw = randn([2, 13, 8], &device);
        let (y_all, c_all, _) = net.forward(xw.clone(), None, ((), ()), None);
        let (y_a, c, _) = net.forward(xw.clone().narrow(1, 0, 6), None, ((), ()), None);
        let (y_b, c, _) = net.forward(xw.narrow(1, 6, 7), Some(c), ((), ()), None);
        assert!(max_rel_diff(y_all, Tensor::cat(vec![y_a, y_b], 1)) < dtype_tol(TOL), "{kind:?}: windowed");
        assert!(cache_diff(c_all, c) < dtype_tol(TOL), "{kind:?}: windowed caches");

        // padded-row isolation
        let xp = randn([3, 10, 8], &device);
        assert_padded_rows_isolated(&net, &xp, &[10, 4, 0], None, &format!("{kind:?}, fresh"));
    }
}

/// `gated_dechunk` starts as an exact identity (`2 * sigmoid(0) == 1.0`),
/// receives non-zero gradients on both weight and bias, and matches between
/// `forward`, `step` unrolled, and windowed `forward` even with non-zero weights.
#[test]
fn gated_dechunk_identity_init_and_step_parity() {
    let device = test_device().autodiff();
    // With random draws, the stage can keep no position, even with the router
    // bias below (`assert_every_stage_keeps`). With seed 0, it keeps positions.
    let _draws = FixedDraws::new(&device, 0);
    let mut base_shape = shape_with_routers(&[(RoutingMode::End, RouterKind::DeltaMlp)]);
    let mut gated_shape = base_shape.clone();
    gated_shape.stages[0].gated_dechunk = true;

    let mut net = init_net(&gated_shape, &[8], 8, &device);
    // A router bias of 0.2 (`σ(0.2) ≈ 0.55`, as in the router-kind test) makes
    // the stage keep positions. At the init bias (-0.4), the stage can keep no
    // position. Then the main stack does not run in `forward`, and the masked
    // step gives it a zero gradient that `forward` does not give.
    if let Router::DeltaMlp(r) = &mut net.stages[0].router {
        r.fc2.bias = r.fc2.bias.clone().map(|b| {
            b.map(|t| Tensor::full(t.shape(), 0.2, &t.device()).set_require_grad(t.is_require_grad()))
        });
    }
    let gate = net.stages[0].dechunk_gate.as_ref().expect("dechunk_gate present");
    assert_eq!(gate.weight.val().abs().max().into_scalar::<f32>(), 0.0);
    assert_eq!(gate.bias.as_ref().unwrap().val().abs().max().into_scalar::<f32>(), 0.0);

    // At zero init, removing `dechunk_gate` gives the exact same output.
    let mut ungated = net.clone();
    ungated.stages[0].dechunk_gate = None;
    let x = randn([2, 10, 8], &device);
    let (y_gated0, _, _) = net.forward(x.clone(), None, ((), ()), None);
    let (y_ungated, _, _) = ungated.forward(x.clone(), None, ((), ()), None);
    assert!(max_rel_diff(y_gated0, y_ungated) < dtype_tol(TOL), "zero-init gate must be identity");

    // Activate non-zero gate weights and verify forward == step == windowed + grads.
    if let Some(g) = &mut net.stages[0].dechunk_gate {
        g.weight = g.weight.clone().map(|w| {
            Tensor::random(w.shape(), Distribution::Normal(0.0, 0.5), &w.device())
                .set_require_grad(w.is_require_grad())
        });
        g.bias = g.bias.clone().map(|b| {
            b.map(|t| {
                Tensor::random(t.shape(), Distribution::Normal(0.0, 0.3), &t.device())
                    .set_require_grad(t.is_require_grad())
            })
        });
    }
    let w_bsd = randn([2, 10, 8], &device);
    let (y_fwd_bsd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert_every_stage_keeps(&routing, "gated_dechunk");
    let g_fwd = einsum!("bsd,bsd->", &y_fwd_bsd, &w_bsd).backward();
    assert!(
        grad_max_abs(&net, &g_fwd, "stages.0.dechunk_gate.weight").unwrap() > dtype_tol(1e-6),
        "dechunk_gate.weight must receive gradient"
    );
    assert!(
        grad_max_abs(&net, &g_fwd, "stages.0.dechunk_gate.bias").unwrap() > dtype_tol(1e-6),
        "dechunk_gate.bias must receive gradient"
    );
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step_bsd, c_step, _) = step_unrolled(&net, x.clone(), None, mode);
        assert!(max_rel_diff(y_fwd_bsd.clone(), y_step_bsd.clone()) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
        let g_step = einsum!("bsd,bsd->", y_step_bsd, &w_bsd).backward();
        assert_param_grads_match(&net, &g_fwd, &g_step, false, &format!("gated_dechunk {mode:?}"));
    }
    let _ = &mut base_shape;
}

/// `width_proj` adds zero-init `up_proj` / `down_proj` when inner width exceeds
/// outer width, starts identical to plain pad/truncate, and preserves forward == step
/// and gradient parity once active.
#[test]
fn width_proj_zero_init_and_step_parity() {
    let device = test_device().autodiff();
    // With random draws, the stage can keep no position, even with the router
    // bias below. Then `forward` does not run the main stack and its
    // projections get no gradient (`assert_every_stage_keeps`). With seed 0,
    // the stage keeps positions.
    let _draws = FixedDraws::new(&device, 0);
    let mut hnet_shape = shape_with_routers(&[(RoutingMode::End, RouterKind::DeltaMlp)]);
    hnet_shape.width_proj = true;

    let mut net = init_net(&hnet_shape, &[6], 10, &device);
    assert!(net.main.up_proj.is_some());
    assert!(net.main.down_proj.is_some());
    if let Router::DeltaMlp(r) = &mut net.stages[0].router {
        r.fc2.bias = r.fc2.bias.clone().map(|b| {
            b.map(|t| Tensor::full(t.shape(), 0.2, &t.device()).set_require_grad(t.is_require_grad()))
        });
    }

    // Zero init matches no-proj pad/truncate.
    let mut plain = net.clone();
    plain.main.pad_dimension = Some(Param::from_tensor(Tensor::zeros([4], &device)));
    plain.main.up_proj = None;
    plain.main.down_proj = None;
    let x = randn([2, 12, 6], &device);
    let (y0, _, _) = net.forward(x.clone(), None, ((), ()), None);
    let (yp, _, _) = plain.forward(x.clone(), None, ((), ()), None);
    assert!(max_rel_diff(y0, yp) < dtype_tol(TOL), "zero-init width_proj must match pad/truncate");

    // Non-zero weights: forward == step (outputs, caches, grads) and both projections learn.
    for proj in [&mut net.main.up_proj, &mut net.main.down_proj] {
        if let Some(lin) = proj {
            lin.weight = lin.weight.clone().map(|w| {
                Tensor::random(w.shape(), Distribution::Normal(0.0, 0.3), &w.device())
                    .set_require_grad(w.is_require_grad())
            });
        }
    }
    let w_bsd = randn([2, 12, 6], &device);
    let (y_fwd_bsd, c_fwd, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert_every_stage_keeps(&routing, "width_proj");
    let g_fwd = einsum!("bsd,bsd->", &y_fwd_bsd, &w_bsd).backward();
    assert!(grad_max_abs(&net, &g_fwd, "main.up_proj.weight").unwrap() > dtype_tol(1e-6));
    assert!(grad_max_abs(&net, &g_fwd, "main.down_proj.weight").unwrap() > dtype_tol(1e-6));
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step_bsd, c_step, _) = step_unrolled(&net, x.clone(), None, mode);
        assert!(max_rel_diff(y_fwd_bsd.clone(), y_step_bsd.clone()) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
        let g_step = einsum!("bsd,bsd->", y_step_bsd, &w_bsd).backward();
        assert_param_grads_match(&net, &g_fwd, &g_step, false, &format!("width_proj {mode:?}"));
    }
}

// ---------------------------------------------------------------------------
// Per-stage chunk caps
// ---------------------------------------------------------------------------

/// Set a positive bias on `MlpPredictor` or `DeltaMlp` routers so stages keep
/// many positions and exercise chunk-cap truncation deterministically.
fn bias_routers_high(net: &mut Net, bias: f32) {
    for stage in &mut net.stages {
        match &mut stage.router {
            Router::MlpPredictor(r) => {
                r.fc2.bias = r.fc2.bias.clone().map(|b| {
                    b.map(|t| Tensor::full(t.shape(), bias, &t.device()).set_require_grad(t.is_require_grad()))
                });
            }
            Router::DeltaMlp(r) => {
                r.fc2.bias = r.fc2.bias.clone().map(|b| {
                    b.map(|t| Tensor::full(t.shape(), bias, &t.device()).set_require_grad(t.is_require_grad()))
                });
            }
            Router::Predictor(r) => {
                r.proj.weight = r.proj.weight.clone().map(|w| {
                    Tensor::random(w.shape(), Distribution::Normal(0.0, 0.3), &w.device())
                        .set_require_grad(w.is_require_grad())
                });
                r.proj.bias = r.proj.bias.clone().map(|b| {
                    b.map(|t| Tensor::full(t.shape(), bias, &t.device()).set_require_grad(t.is_require_grad()))
                });
            }
            _ => {}
        }
    }
}

/// Real token length of each row from a right-padding mask `[batch, seq]`.
fn valid_lengths(pad_bs: &Tensor<2, Bool>) -> Vec<usize> {
    let [batch, seq] = pad_bs.dims();
    let flat = bools(pad_bs.clone());
    (0..batch)
        .map(|b| {
            let row = &flat[b * seq..(b + 1) * seq];
            let first_pad = row.iter().position(|&p| p).unwrap_or(seq);
            assert!(row[first_pad..].iter().all(|&p| p), "row {b}: pad mask must be right padding");
            first_pad
        })
        .collect()
}

/// `ChunkCap::limit` resolves each variant and rejects invalid fractions.
#[test]
fn chunk_cap_limit_resolves_and_validates() {
    assert_eq!(ChunkCap::PerRow(5).limit(3, 20), 5);
    assert_eq!(ChunkCap::PerRow(0).limit(3, 20), 0);
    assert_eq!(ChunkCap::BatchTokens(10).limit(3, 20), 3);
    assert_eq!(ChunkCap::BatchTokens(2).limit(3, 20), 0);
    assert_eq!(ChunkCap::Fraction(0.5).limit(2, 10), 5);
    assert_eq!(ChunkCap::Fraction(0.25).limit(2, 5), 2);
    assert_eq!(ChunkCap::Fraction(0.0).limit(2, 10), 0);
    assert_eq!(ChunkCap::Fraction(1.0).limit(2, 10), 10);

    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        let res = std::panic::catch_unwind(|| ChunkCap::Fraction(bad).limit(1, 10));
        assert!(res.is_err(), "Fraction({bad}) must panic");
    }
    let bad_shape = HNetShape::new(
        vec![HNetStageShape::with_stacks(NetworkShape::new(1), NetworkShape::new(1))
            .with_chunk_cap(Some(ChunkCap::Fraction(1.5)))],
        NetworkShape::new(1),
    );
    let device = test_device();
    let init_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        bad_shape.init(&[RefBlockConfig::new(4)], &RefBlockConfig::new(4), &device)
    }));
    assert!(init_res.is_err(), "invalid Fraction in HNetStageShape must panic on init");
}

/// `chunk::plan` caps only overflowing rows and marks `tail_bs` from the
/// `(limit + 1)`-th kept position on.
#[test]
fn chunk_plan_with_cap_truncates_only_overflowing_rows() {
    let device = test_device();
    // Row 0 keeps 4 positions (0, 2, 3, 5). Row 1 keeps 2 positions (0, 2).
    let b = Tensor::<2, Int>::from_data([[1, 0, 1, 1, 0, 1], [1, 0, 1, 0, 0, 0]], &device).equal_elem(1);

    let uncapped = plan(b.clone(), 1, Some(4));
    assert_eq!(uncapped.len, 4);
    assert!(uncapped.tail_bs.is_none());

    let capped = plan(b.clone(), 1, Some(2));
    assert_eq!(capped.len, 2);
    assert!(capped.pad_bk.is_none());
    let src: Vec<i64> = capped.src_bk.into_data().iter::<i64>().collect();
    assert_eq!(src, vec![0, 2, 0, 2]);
    let upto: Vec<i64> = capped.upto_bs.into_data().iter::<i64>().collect();
    assert_eq!(upto, vec![1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2]);
    // Row 0 drops positions 3..6 (starting at the 3rd kept position). Row 1 is untouched.
    assert_eq!(
        bools(capped.tail_bs.unwrap()),
        vec![false, false, false, true, true, true, false, false, false, false, false, false],
    );

    let zero = plan(b, 2, Some(0));
    assert_eq!(zero.len, 0);
    assert!(zero.pad_bk.is_none());
    assert_eq!(bools(zero.tail_bs.unwrap()), vec![true; 12]);
}

/// A capped single-stage H-Net matches an uncapped shorter prefix on outputs,
/// kept positions, ratio loss and parameter gradients.
#[test]
fn chunk_cap_single_stage_matches_prefix_outputs_and_gradients() {
    let device = test_device().autodiff();
    // `bias_routers_high` does not bias a Cosine router, so with random draws
    // a `Start/Cosine` row can keep 3 positions or fewer, and not overflow the
    // cap. With seed 0, each row keeps more than 3 positions.
    let _draws = FixedDraws::new(&device, 0);
    for (tag, mode, kind) in [
        ("Start/Cosine", RoutingMode::Start, RouterKind::Cosine),
        ("End/MlpPredictor", RoutingMode::End, RouterKind::MlpPredictor),
    ] {
        let mut hnet_shape = shape_with_routers(&[(mode, kind)]);
        hnet_shape.stages[0].chunk_cap = Some(ChunkCap::PerRow(3));
        let mut net = init_net(&hnet_shape, &[8], 10, &device);
        bias_routers_high(&mut net, 1.5);

        // Two rows in one batch so both overflowing and shorter sequences run together.
        let x = randn([2, 14, 8], &device);
        let w_bsd = randn([2, 14, 8], &device);

        // Uncapped override disables the default stage cap.
        let (y_uncapped, _, r_uncapped) =
            net.forward_with_caps(x.clone(), None, ((), ()), None, &[None]);
        assert!(r_uncapped[0].pad_bs.is_none(), "{tag}: uncapped override must not pad");
        let raw_kept = bools(r_uncapped[0].kept_bs.clone());
        let raw_counts: Vec<usize> = (0..2)
            .map(|b| raw_kept[b * 14..(b + 1) * 14].iter().filter(|&&k| k).count())
            .collect();
        assert!(
            raw_counts.iter().all(|&c| c > 3),
            "{tag}: test requires overflow (each row keeps more than 3 positions), got {raw_counts:?}"
        );

        // Default `forward` applies `stage.chunk_cap` and matches explicit `forward_with_caps`.
        let (y_cap, _, r_cap) = net.forward(x.clone(), None, ((), ()), None);
        let (y_cap2, _, _) =
            net.forward_with_caps(x.clone(), None, ((), ()), None, &[Some(ChunkCap::PerRow(3))]);
        assert!(max_rel_diff(y_cap.clone(), y_cap2) < dtype_tol(TOL), "{tag}: default matches override");
        let _ = y_uncapped;

        let pad_bs = r_cap[0].pad_bs.clone().expect("overflowing batch produces pad_bs");
        let lens = valid_lengths(&pad_bs);
        for (b, &len) in lens.iter().enumerate() {
            assert!(len > 0 && len < 14, "{tag}: row {b} must truncate cleanly, got len={len}");
            let kept_row: Vec<bool> = bools(r_cap[0].kept_bs.clone())[b * 14..(b + 1) * 14].to_vec();
            assert_eq!(kept_row.iter().filter(|&&k| k).count(), 3, "{tag}: row {b} kept count");
            assert!(kept_row[len..].iter().all(|&k| !k), "{tag}: tail kept positions must be false");

            // Single-row capped run matches an uncapped run on `0..len` on outputs and gradients.
            let xb = x.clone().narrow(0, b, 1);
            let w_row_bsd = w_bsd.clone().narrow(0, b, 1);
            let (y_row_cap_bsd, _, rb_cap) = net.forward(xb.clone(), None, ((), ()), None);
            let pb = rb_cap[0].pad_bs.clone().unwrap();
            let real_row_bs = pb.bool_not().float();
            let loss_cap =
                einsum!("bsd,bsd,bs->", &y_row_cap_bsd, &w_row_bsd, real_row_bs) + rb_cap[0].ratio_loss(3.0).sum();
            let g_cap = loss_cap.backward();

            let x_short = xb.narrow(1, 0, len);
            let w_short_bsd = w_row_bsd.narrow(1, 0, len);
            let (y_row_ref_bsd, _, rb_ref) =
                net.forward_with_caps(x_short, None, ((), ()), None, &[None]);
            let loss_ref = einsum!("bsd,bsd->", &y_row_ref_bsd, w_short_bsd) + rb_ref[0].ratio_loss(3.0).sum();
            let g_ref = loss_ref.backward();

            assert!(
                max_rel_diff(y_row_cap_bsd.narrow(1, 0, len), y_row_ref_bsd) < dtype_tol(TOL),
                "{tag} row {b}: prefix outputs must match shorter uncapped sequence",
            );
            assert_eq!(
                bools(rb_cap[0].kept_bs.clone().narrow(1, 0, len)),
                bools(rb_ref[0].kept_bs.clone()),
                "{tag} row {b}: prefix kept_bs must match",
            );
            assert_param_grads_match(&net, &g_cap, &g_ref, false, &format!("{tag} row {b}"));
        }
    }
}

/// In a 2-stage H-Net, overflow at stage 1 propagates upward into stage 0.
/// The unmasked prefix matches an uncapped shorter sequence on outputs and
/// gradients.
#[test]
fn chunk_cap_two_stage_propagates_inner_truncation_upward() {
    let device = test_device().autodiff();
    let mut hnet_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::MlpPredictor),
        (RoutingMode::End, RouterKind::MlpPredictor),
    ]);
    // Stage 0 has no cap. Stage 1 caps at 2 chunks per row.
    hnet_shape.stages[1].chunk_cap = Some(ChunkCap::PerRow(2));
    let mut net = init_net(&hnet_shape, &[6, 8], 10, &device);
    bias_routers_high(&mut net, 1.5);

    let x = randn([1, 16, 6], &device);
    let w_bsd = randn([1, 16, 6], &device);

    let (y_cap_bsd, _, r_cap) = net.forward(x.clone(), None, ((), ()), None);
    let pad0 = r_cap[0].pad_bs.clone().expect("stage 1 overflow must propagate to stage 0 pad_bs");
    let len0 = valid_lengths(&pad0)[0];
    assert!(len0 > 0 && len0 < 16, "expected stage-1 truncation inside 1..16, got {len0}");

    // Stage 1 kept at most 2 positions, and stage 0 kept mask is false on its masked tail.
    let kept1_count = bools(r_cap[1].kept_bs.clone()).iter().filter(|&&k| k).count();
    assert_eq!(kept1_count, 2, "stage 1 must keep exactly 2 positions");
    let kept0 = bools(r_cap[0].kept_bs.clone());
    assert!(kept0[len0..].iter().all(|&k| !k), "stage 0 masked tail must have kept = false");

    let real0_bs = pad0.bool_not().float();
    let loss_cap = einsum!("bsd,bsd,bs->", &y_cap_bsd, &w_bsd, real0_bs)
        + r_cap[0].ratio_loss(2.0).sum()
        + r_cap[1].ratio_loss(2.0).sum();
    let g_cap = loss_cap.backward();

    let (y_ref_bsd, _, r_ref) =
        net.forward_with_caps(x.narrow(1, 0, len0), None, ((), ()), None, &[None, None]);
    let loss_ref = einsum!("bsd,bsd->", &y_ref_bsd, w_bsd.narrow(1, 0, len0))
        + r_ref[0].ratio_loss(2.0).sum()
        + r_ref[1].ratio_loss(2.0).sum();
    let g_ref = loss_ref.backward();

    assert!(
        max_rel_diff(y_cap_bsd.narrow(1, 0, len0), y_ref_bsd) < dtype_tol(TOL),
        "2-stage prefix outputs must match shorter uncapped sequence",
    );
    assert_eq!(
        bools(r_cap[0].kept_bs.clone().narrow(1, 0, len0)),
        bools(r_ref[0].kept_bs.clone()),
        "2-stage stage 0 prefix kept_bs must match",
    );
    assert_param_grads_match(&net, &g_cap, &g_ref, false, "2-stage inner truncation");
}

/// `ChunkCap::PerRow(0)`, `BatchTokens`, `Fraction`, `forward_main_with_caps`
/// and `HNetVocabNetwork::forward_opened_with_caps` all enforce their bounds.
#[test]
fn chunk_cap_variants_zero_cap_forward_main_and_vocab_opened() {
    let device = test_device().autodiff();

    // 1. PerRow(0) on End mode skips the inner H-Net cleanly and masks from the first kept position.
    let hnet_shape = shape_with_routers(&[(RoutingMode::End, RouterKind::MlpPredictor)]);
    let mut net = init_net(&hnet_shape, &[6], 8, &device);
    bias_routers_high(&mut net, 0.4);
    let x = randn([2, 10, 6], &device);
    let (y_zero, _, r_zero) =
        net.forward_with_caps(x.clone(), None, ((), ()), None, &[Some(ChunkCap::PerRow(0))]);
    assert!(bools(r_zero[0].kept_bs.clone()).iter().all(|&k| !k));
    if let Some(pad0) = &r_zero[0].pad_bs {
        for (b, &len) in valid_lengths(pad0).iter().enumerate() {
            if len > 0 {
                let (y_short, _, _) =
                    net.forward_with_caps(x.clone().narrow(0, b, 1).narrow(1, 0, len), None, ((), ()), None, &[None]);
                assert!(
                    max_rel_diff(y_zero.clone().narrow(0, b, 1).narrow(1, 0, len), y_short) < dtype_tol(TOL),
                    "PerRow(0) prefix must match shorter uncapped run",
                );
            }
        }
    }

    // 2. BatchTokens and Fraction on a 2-stage decoder-less `forward_main`.
    for dg in [DownsampleGrad::None, DownsampleGrad::ScaleKeptSte, DownsampleGrad::SmoothDownsampled] {
        let dl_shape = decoderless_shape(&[
            (RoutingMode::End, RouterKind::MlpPredictor, dg),
            (RoutingMode::End, RouterKind::MlpPredictor, dg),
        ]);
        let mut dl_net = dl_shape.init(&[RefBlockConfig::new(6), RefBlockConfig::new(8)], &RefBlockConfig::new(10), &device);
        bias_routers_high(&mut dl_net, 1.5);
        let x2 = randn([2, 12, 6], &device);
        // BatchTokens(6) on batch=2 gives limit 3 per row on stage 0. Fraction(0.5) on stage 1 gives limit 2.
        let caps = [Some(ChunkCap::BatchTokens(6)), Some(ChunkCap::Fraction(0.5))];
        let (y_main_bsd, pad_main, _, r_main) =
            dl_net.forward_main_with_caps(x2.clone(), None, ((), ()), None, &caps);
        assert!(y_main_bsd.dims()[1] <= 2, "{dg:?}: inner main length must obey stage 1 cap");
        assert!(r_main[0].pad_bs.is_some(), "{dg:?}: truncation must mark routing[0].pad_bs");
        let loss = match pad_main {
            Some(pad_bs) => einsum!("bsd,bs->", y_main_bsd, pad_bs.bool_not().float()),
            None => y_main_bsd.sum(),
        } + r_main[0].ratio_loss(2.0).sum()
            + r_main[1].ratio_loss(2.0).sum();
        let _grads = loss.backward();
    }

    // 3. HNetVocabNetwork::forward_opened_with_caps with start embeddings.
    let mut s0 = HNetStageShape::with_stacks(NetworkShape::new(1), NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::MlpPredictor)
        .with_chunk_cap(Some(ChunkCap::PerRow(3)));
    s0.learnable_init_smooth = true;
    let vocab_shape = HNetVocabShape::new(HNetShape::new(vec![s0], NetworkShape::new(1)), 12)
        .with_missing_lm_head(true)
        .with_n_start_embeddings(2)
        .with_force_end_on_start(true);
    let mut vnet = vocab_shape.init(&[RefBlockConfig::new(6)], &RefBlockConfig::new(6), &device);
    bias_routers_high(&mut vnet.hnet, 1.5);
    let toks = Tensor::<3, Int>::zeros([2, 10, 2], &device);
    let (logits_cap, _, r_cap) = vnet.forward_opened(toks.clone(), ((), ()), None);
    assert_eq!(logits_cap.dims()[1], 12);
    let pad = r_cap[0].pad_bs.clone().expect("default cap truncates forward_opened");
    assert_eq!(pad.dims(), [2, 12]);
    let (_, _, r_uncap) = vnet.forward_opened_with_caps(toks, ((), ()), None, &[None]);
    assert!(r_uncap[0].pad_bs.is_none(), "override &[None] disables configured cap");
}

/// `ChunkCap` works on bidirectional blocks, caps inner length and yields
/// finite gradients.
#[test]
fn chunk_cap_works_with_bidirectional_blocks() {
    use crate::modules::{BidiBlock, BidiBlockConfig, OutputMergeConfig};

    let device = test_device().autodiff();
    let stage_shape = HNetStageShape::with_stacks(NetworkShape::new(1), NetworkShape::new(1))
        .with_routing_mode(RoutingMode::End)
        .with_router_kind(RouterKind::MlpPredictor)
        .with_chunk_cap(Some(ChunkCap::PerRow(3)));
    let hnet_shape = HNetShape::new(vec![stage_shape], NetworkShape::new(1));
    let bidi = BidiBlockConfig::new(RefBlockConfig::new(6), OutputMergeConfig::Mean);
    let mut net: HNet<BidiBlock<RefBlock>, BidiBlock<RefBlock>> = hnet_shape.init(&[bidi.clone()], &bidi, &device);
    if let Router::MlpPredictor(r) = &mut net.stages[0].router {
        r.fc2.bias = r.fc2.bias.clone().map(|b| {
            b.map(|t| Tensor::full(t.shape(), 1.5, &t.device()).set_require_grad(t.is_require_grad()))
        });
    }

    let x = randn([2, 12, 6], &device);
    let (y_bsd, _, routing) = net.forward(x, None, ((), ()), None);
    let pad = routing[0].pad_bs.clone().expect("bidi H-Net must truncate overflowing rows");
    for (b, &len) in valid_lengths(&pad).iter().enumerate() {
        assert!(len < 12, "row {b}: expected truncation under high router bias");
    }
    let kept = bools(routing[0].kept_bs.clone());
    for b in 0..2 {
        assert_eq!(kept[b * 12..(b + 1) * 12].iter().filter(|&&k| k).count(), 3);
    }
    let real_bs = pad.bool_not().float();
    let loss = einsum!("bsd,bs->", y_bsd, real_bs) + routing[0].ratio_loss(2.0).sum();
    let grads = loss.backward();
    let Router::MlpPredictor(r) = &net.stages[0].router else { unreachable!() };
    let bias_grad = r.fc2.bias.as_ref().unwrap().val().grad(&grads).expect("router bias gradient");
    let g_max = bias_grad.abs().max().into_scalar::<f32>();
    assert!(g_max.is_finite(), "bidi capped gradient must be finite, got {g_max}");
}

/// `HNetStageShape::chunk_cap` survives JSON round-trips for every variant,
/// and JSON without `chunk_cap` loads as `None`.
#[test]
fn chunk_cap_config_json_round_trip_and_backward_compat() {
    use burn::config::config_to_json;

    let stack = || NetworkShape::new(1);
    for cap in [
        None,
        Some(ChunkCap::PerRow(64)),
        Some(ChunkCap::BatchTokens(2048)),
        Some(ChunkCap::Fraction(0.5)),
    ] {
        let stage = HNetStageShape::with_stacks(stack(), stack()).with_chunk_cap(cap);
        let json = config_to_json(&stage);
        let parsed = HNetStageShape::load_binary(json.as_bytes()).expect("chunk_cap JSON parses");
        assert_eq!(parsed.chunk_cap, cap);
    }

    // Legacy JSON without `chunk_cap` loads with `chunk_cap == None`.
    let stage = HNetStageShape::with_stacks(stack(), stack());
    let json = config_to_json(&stage);
    let legacy: String = json.lines().filter(|l| !l.contains("\"chunk_cap\"")).collect::<Vec<_>>().join("\n");
    let legacy = legacy.replace(",\n}", "\n}");
    let parsed = HNetStageShape::load_binary(legacy.as_bytes()).expect("legacy JSON without chunk_cap parses");
    assert_eq!(parsed.chunk_cap, None);
}

/// A padded batch with mixed rows under `chunk_multiple > 1` isolates each
/// row in a 2-stage H-Net.
#[test]
fn chunk_cap_mixed_padded_batch_with_chunk_multiple_isolates_rows() {
    let device = test_device();
    let mut hnet_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::MlpPredictor),
        (RoutingMode::End, RouterKind::MlpPredictor),
    ])
    .with_chunk_multiple(4);
    hnet_shape.stages[1].chunk_cap = Some(ChunkCap::PerRow(2));
    let mut net = init_net(&hnet_shape, &[6, 8], 10, &device);
    bias_routers_high(&mut net, 1.5);

    let x = randn([3, 16, 6], &device);
    // Row 0 has 16 real tokens and overflows stage 1. Row 1 has 2 real tokens
    // and stays below the cap. Row 2 has 0 real tokens.
    let pad_in = right_pad(&[16, 2, 0], 16, &device);
    let (y_batch, _, r_batch) = net.forward(x.clone(), None, ((), ()), Some(pad_in));
    let pad0 = r_batch[0].pad_bs.clone().expect("mixed batch must produce pad_bs");
    let lens = valid_lengths(&pad0);
    assert!(lens[0] > 0 && lens[0] < 16, "row 0 must truncate, got {}", lens[0]);
    assert_eq!(lens[1], 2, "short row 1 must stay untouched");
    assert_eq!(lens[2], 0, "empty row 2 must stay empty");

    // Each non-empty row matches an uncapped single-row forward over its valid prefix.
    for b in [0, 1] {
        let len = lens[b];
        let (y_ref, _, _) = net.forward_with_caps(
            x.clone().narrow(0, b, 1).narrow(1, 0, len),
            None,
            ((), ()),
            None,
            &[None, None],
        );
        assert!(
            max_rel_diff(y_batch.clone().narrow(0, b, 1).narrow(1, 0, len), y_ref) < dtype_tol(TOL),
            "row {b}: mixed padded batch output must match single-row prefix",
        );
    }
}

/// `force_keep_all` keeps every real position before applying `ChunkCap` and
/// leaves router activations in the autodiff graph.
#[test]
fn force_keep_all_exercises_stage_caps_and_keeps_router_gradients() {
    let device = test_device().autodiff();
    // Zero-init Predictor routers produce p = 0.5 everywhere and keep zero
    // positions on their own.
    let hnet_shape = shape_with_routers(&[
        (RoutingMode::End, RouterKind::Predictor),
        (RoutingMode::End, RouterKind::Predictor),
    ]);
    let mut net = init_net(&hnet_shape, &[6, 8], 10, &device);
    assert!(!net.force_keep_all, "force_keep_all defaults to false");

    let x = randn([2, 10, 6], &device);
    let pad_in = right_pad(&[10, 7], 10, &device);

    // Without `force_keep_all`, zero-init predictors keep nothing.
    let (y_empty, _, _, _) = net.forward_main(x.clone(), None, ((), ()), Some(pad_in.clone()));
    assert_eq!(y_empty.dims()[1], 0);

    // With `force_keep_all` and no caps, every real position enters the inner
    // stages while padded positions stay false.
    net.force_keep_all = true;
    let (y_full, _, _, r_full) = net.forward_main(x.clone(), None, ((), ()), Some(pad_in.clone()));
    assert_eq!(y_full.dims()[1], 10);
    let kept0 = bools(r_full[0].kept_bs.clone());
    assert_eq!(kept0[0..10].iter().filter(|&&k| k).count(), 10);
    assert_eq!(kept0[10..20].iter().filter(|&&k| k).count(), 7);
    assert!(kept0[17..20].iter().all(|&k| !k), "padded positions stay false");

    // With `force_keep_all` and caps [5, 3], each stage hits its exact cap and
    // backward reaches both the main stack and the routers.
    let caps = [Some(ChunkCap::PerRow(5)), Some(ChunkCap::PerRow(3))];
    let (y_main_cap, _, _, _) =
        net.forward_main_with_caps(x.clone(), None, ((), ()), Some(pad_in.clone()), &caps);
    assert_eq!(y_main_cap.dims()[1], 3);

    let (y_fwd_bsd, _, r_fwd) = net.forward_with_caps(x, None, ((), ()), Some(pad_in), &caps);
    let pad0 = r_fwd[0].pad_bs.clone().expect("caps truncate overflowing rows");
    assert_eq!(valid_lengths(&pad0), vec![3, 3]);
    let real0_bs = pad0.bool_not().float();
    let loss = einsum!("bsd,bs->", y_fwd_bsd, real0_bs)
        + r_fwd[0].ratio_loss(2.0).sum()
        + r_fwd[1].ratio_loss(2.0).sum();
    let grads = loss.backward();
    let g_router0 = grad_max_abs(&net, &grads, "stages.0.router.Predictor.proj.bias").unwrap();
    let g_router1 = grad_max_abs(&net, &grads, "stages.1.router.Predictor.proj.bias").unwrap();
    let g_main = grad_max_abs(&net, &grads, "main.norm.gamma").unwrap();
    assert!(g_router0 > 0.0 && g_router0.is_finite(), "stage 0 router grad: {g_router0}");
    assert!(g_router1 > 0.0 && g_router1.is_finite(), "stage 1 router grad: {g_router1}");
    assert!(g_main > 0.0 && g_main.is_finite(), "main stack grad: {g_main}");
}

// ---------------------------------------------------------------------------
// One list of block configs for each stack: a mixed H-Net
// ---------------------------------------------------------------------------

/// A block of a mixed stack: a [`RefBlock`] in each variant.
type Mixed = EitherBlock<RefBlock, RefBlock>;
/// The config of [`Mixed`].
type MixedConfig = EitherBlockConfig<RefBlockConfig, RefBlockConfig>;
/// An H-Net with mixed stacks.
type MixedNet = HNet<Mixed, Mixed>;

/// The stage widths of the mixed H-Net (outermost first). Stage 1 is wider,
/// so the H-Net holds a width vector.
const MIXED_WIDTHS: [usize; 2] = [6, 10];
/// The width of the main stack of the mixed H-Net.
const MIXED_MAIN_WIDTH: usize = 10;
/// The layout of the encoder and of the decoder of each stage: the variant of
/// each real layer. The decoder of a stage mirrors its encoder, so a swap of
/// the two lists changes the layout.
const STAGE_LAYOUTS: [(&str, &str); 2] = [("LR", "RL"), ("RL", "LR")];
/// The layout of the main stack.
const MAIN_LAYOUT: &str = "LLR";
/// The schedule of the main stack: `[L0, L1, L0, R2, L1, L0, L1]`. Real
/// layers 0 and 1 have 3 applications each.
const MAIN_SCHEDULE: [usize; 7] = [0, 1, 0, 2, 1, 0, 1];
/// The variant of the fresh cache of each virtual layer of the main stack
/// under [`MAIN_SCHEDULE`].
const MAIN_CACHE_LAYOUT: &str = "LLLRLLL";

/// A config of the variant `variant` (`'L'` or `'R'`) and width `d`. The
/// `Right` config has an activation bias, so a `Right` layer gives another
/// output than a `Left` layer. Its gate projection is untied, so its Muon
/// spec differs from that of a `Left` layer.
fn mixed_config(variant: char, d: usize) -> MixedConfig {
    match variant {
        'L' => EitherBlockConfig::Left(RefBlockConfig::new(d)),
        'R' => EitherBlockConfig::Right(
            RefBlockConfig::new(d)
                .with_untied(vec![crate::reference::RefUntied::GateProj])
                .with_activation_bias(Some(ActivationBias::Adaptive)),
        ),
        _ => panic!("the variant `{variant}` is neither L nor R"),
    }
}

/// One config of width `d` for each variant of `layout`.
fn mixed_configs(layout: &str, d: usize) -> Vec<MixedConfig> {
    layout.chars().map(|variant| mixed_config(variant, d)).collect()
}

/// The shape of the mixed H-Net in `mode`: two stages of two real layers in
/// each stack, and a main stack of 3 real layers under [`MAIN_SCHEDULE`].
fn mixed_shape(mode: RoutingMode) -> HNetShape {
    let stack = || NetworkShape::new(2);
    HNetShape::new(
        (0..2).map(|_| HNetStageShape::with_stacks(stack(), stack()).with_routing_mode(mode)).collect(),
        NetworkShape::new(3)
            .with_n_virtual_layers(Some((MAIN_SCHEDULE.len(), crate::utils::Schedule::Custom(MAIN_SCHEDULE.to_vec())))),
    )
    .with_smooth_scan_block(4)
}

/// The block config lists of the mixed H-Net: [`STAGE_LAYOUTS`] at
/// [`MIXED_WIDTHS`], and [`MAIN_LAYOUT`] at [`MIXED_MAIN_WIDTH`].
fn mixed_blocks() -> (Vec<HNetStageBlocks<MixedConfig>>, Vec<MixedConfig>) {
    let stages = MIXED_WIDTHS
        .into_iter()
        .zip(STAGE_LAYOUTS)
        .map(|(d, (encoder, decoder))| HNetStageBlocks {
            encoder: mixed_configs(encoder, d),
            decoder: Some(mixed_configs(decoder, d)),
        })
        .collect();
    (stages, mixed_configs(MAIN_LAYOUT, MIXED_MAIN_WIDTH))
}

/// The variant of each real layer of `layers`.
fn layout_of(layers: &Layers<Mixed>) -> String {
    let variant = |block: &Mixed| match block {
        EitherBlock::Left(_) => 'L',
        EitherBlock::Right(_) => 'R',
    };
    layers.real_layers.iter().map(|layer| variant(&layer.block)).collect()
}

/// The variant of each cache.
fn cache_layout_of(caches: &[EitherCache<RefCache, RefCache>]) -> String {
    caches
        .iter()
        .map(|cache| match cache {
            EitherCache::Left(_) => 'L',
            EitherCache::Right(_) => 'R',
        })
        .collect()
}

/// Panic unless each stack of `net` has its layout, and the fresh caches of
/// the main stack follow [`MAIN_SCHEDULE`].
fn assert_mixed_layout(net: &MixedNet, device: &Device) {
    for (s, (stage, (encoder, decoder))) in net.stages.iter().zip(STAGE_LAYOUTS).enumerate() {
        assert_eq!(layout_of(&stage.encoder), encoder, "the layout of the encoder of stage {s}");
        let stage_decoder = stage.decoder.as_ref().expect("each stage of the mixed H-Net has a decoder");
        assert_eq!(layout_of(stage_decoder), decoder, "the layout of the decoder of stage {s}");
    }
    assert_eq!(layout_of(&net.main.layers), MAIN_LAYOUT, "the layout of the main stack");
    let fresh = net.fresh_caches(2, device);
    assert_eq!(cache_layout_of(&fresh.main), MAIN_CACHE_LAYOUT, "the fresh caches of the main stack");
}

/// The mixed H-Net in `mode`, with redrawn residuals (see [`init_net`]). The
/// build checks the layout of each stack.
fn mixed_stacks_net(mode: RoutingMode, device: &Device) -> MixedNet {
    let (stage_blocks, main_blocks) = mixed_blocks();
    let mut net = mixed_shape(mode).init_of(&stage_blocks, &main_blocks, device);
    redraw_residuals(&mut net.stages);
    assert_mixed_layout(&net, device);
    net
}

/// The options of each call of the mixed H-Net.
const MIXED_OPTIONS: (((), ()), ((), ())) = (((), ()), ((), ()));

/// On the mixed H-Net, `forward` equals `step` unrolled on the outputs, the
/// caches and the decisions. The cases are both routing modes and both step
/// modes.
#[test]
fn a_mixed_hnet_forward_equals_step_unrolled() {
    let device = test_device();
    for routing_mode in [RoutingMode::Start, RoutingMode::End] {
        let net = mixed_stacks_net(routing_mode, &device);
        let x = randn([3, 12, MIXED_WIDTHS[0]], &device);
        let (y_fwd, c_fwd, routing) = net.forward(x.clone(), None, MIXED_OPTIONS, None);
        if routing_mode == RoutingMode::End {
            // Position 0 is never kept on a fresh row under cosine End mode.
            let pos0 = bools(routing[0].kept_bs.clone().narrow(1, 0, 1));
            assert!(pos0.iter().all(|b| !b), "End: position 0 must not be forced");
        }
        for mode in [StepMode::Masked, StepMode::Gathered] {
            let (y_step, c_step, kept) = step_unrolled(&net, x.clone(), None, mode);
            let tag = format!("{routing_mode:?}, {mode:?}");
            assert_eq!(
                bools(routing[0].kept_bs.clone()),
                bools(Tensor::cat(kept, 1)),
                "{tag}: the decisions differ"
            );
            assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{tag}: outputs");
            assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{tag}: caches");
        }
    }
}

/// On the mixed H-Net, a `forward` split into two windows (the cache in
/// between) equals one `forward`, in both routing modes.
#[test]
fn a_mixed_hnet_splits_into_windows_through_the_cache() {
    let device = test_device();
    for routing_mode in [RoutingMode::Start, RoutingMode::End] {
        let net = mixed_stacks_net(routing_mode, &device);
        let x = randn([2, 13, MIXED_WIDTHS[0]], &device);
        let (y_all, c_all, _) = net.forward(x.clone(), None, MIXED_OPTIONS, None);
        let (y_a, c, _) = net.forward(x.clone().narrow(1, 0, 6), None, MIXED_OPTIONS, None);
        let (y_b, c, _) = net.forward(x.narrow(1, 6, 7), Some(c), MIXED_OPTIONS, None);
        let tag = format!("{routing_mode:?}");
        assert!(max_rel_diff(y_all, Tensor::cat(vec![y_a, y_b], 1)) < dtype_tol(TOL), "{tag}: outputs");
        assert!(cache_diff(c_all, c) < dtype_tol(TOL), "{tag}: caches");
    }
}

/// On the mixed H-Net, each row of a right-padded batch gives what it gives
/// alone, from a warm cache and from no cache. A row with no real token keeps
/// its incoming cache, or its row of the fresh caches.
#[test]
fn a_mixed_hnet_padded_rows_match_each_row_alone() {
    let device = test_device();
    let net = mixed_stacks_net(RoutingMode::Start, &device);
    let x = randn([3, 11, MIXED_WIDTHS[0]], &device);
    let (_, warm, _) = net.forward(randn([3, 5, MIXED_WIDTHS[0]], &device), None, MIXED_OPTIONS, None);
    assert_padded_rows_isolated(&net, &x, &[11, 4, 0], Some(warm), "from a warm cache");
    assert_padded_rows_isolated(&net, &x, &[11, 4, 0], None, "from no cache");
}

/// On the mixed H-Net, the gradients of `forward` equal those of `step`
/// unrolled, for each float parameter and for the input. The parameters
/// include the `Left` and the `Right` blocks of each stack and the width
/// vector.
#[test]
fn a_mixed_hnet_forward_and_step_have_the_same_gradients() {
    let device = test_device().autodiff();
    let net = mixed_stacks_net(RoutingMode::Start, &device);
    let x = randn([2, 10, MIXED_WIDTHS[0]], &device).require_grad();
    let w_bsd = randn([2, 10, MIXED_WIDTHS[0]], &device);

    let grads_of = |y_bsd: Tensor<3>| einsum!("bsd,bsd->", y_bsd, &w_bsd).backward();
    let (y_fwd, _, _) = net.forward(x.clone(), None, MIXED_OPTIONS, None);
    let g_fwd = grads_of(y_fwd);
    let (y_step, _, _) = step_unrolled(&net, x.clone(), None, StepMode::Masked);
    let g_step = grads_of(y_step);

    let paths: Vec<String> = param_grads(&net, &g_fwd).into_iter().map(|(path, _)| path).collect();
    for needle in ["block.Left.", "block.Right.", "pad_dimension"] {
        assert!(
            paths.iter().any(|path| path.contains(needle)),
            "the mixed H-Net has no parameter `{needle}`. So the test checks no gradient of it.",
        );
    }
    assert_param_grads_match(&net, &g_fwd, &g_step, true, "the mixed H-Net");
    assert!(max_rel_diff(x.grad(&g_step).unwrap(), x.grad(&g_fwd).unwrap()) < dtype_tol(1e-3));
}

/// The path and the element count of each float parameter of `module`.
fn param_shapes(module: &impl Module) -> Vec<(String, usize)> {
    struct Collect {
        path: Vec<String>,
        out: Vec<(String, usize)>,
    }
    impl ModuleVisitor for Collect {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_string());
        }
        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.out.push((self.path.join("."), param.val().shape().num_elements()));
        }
    }
    let mut collect = Collect { path: Vec::new(), out: Vec::new() };
    module.visit(&mut collect);
    collect.out
}

/// `init` with one config per stage and `init_of` with
/// [`HNetStageBlocks::uniform`] give the same parameter paths, the same
/// parameter shapes and the same parameter count. The cases are an H-Net
/// with decoders and a decoder-less H-Net.
#[test]
fn init_of_with_uniform_lists_matches_init() {
    let device = test_device();
    let blocks = [RefBlockConfig::new(6), RefBlockConfig::new(10)];
    let main = RefBlockConfig::new(12);
    let decoderless = decoderless_shape(&[
        (RoutingMode::Start, RouterKind::Cosine, DownsampleGrad::None),
        (RoutingMode::Start, RouterKind::Cosine, DownsampleGrad::None),
    ]);
    for (label, hnet_shape, has_decoder) in [("decoders", shape(2), true), ("decoder-less", decoderless, false)] {
        let net = hnet_shape.init(&blocks, &main, &device);
        let stage_blocks: Vec<_> =
            blocks.iter().map(|block| HNetStageBlocks::uniform(block.clone(), has_decoder)).collect();
        let net_of = hnet_shape.init_of(&stage_blocks, std::slice::from_ref(&main), &device);
        assert_eq!(param_shapes(&net), param_shapes(&net_of), "{label}: the parameters");
        assert_eq!(net.num_params(), net_of.num_params(), "{label}: the parameter count");
        assert_eq!(net_of.stages.iter().all(|stage| stage.decoder.is_some()), has_decoder, "{label}");
    }
}

/// The Muon plan of the mixed H-Net scopes the specs of each real layer of
/// each stack. A `Right` layer holds one gate projection for each application,
/// so its spec is tiled (`×` and the count of its copies). The spec of a
/// `Left` layer is not tiled. Muon owns the three projections of each real layer, and no weight
/// outside the stacks. The plan of the vocab network is that of its backbone.
#[cfg(feature = "optim")]
#[test]
fn muon_plan_of_scopes_each_real_layer_of_each_stack() {
    let device = test_device();
    let hnet_shape = mixed_shape(RoutingMode::Start);
    let (stage_blocks, main_blocks) = mixed_blocks();
    let net = mixed_stacks_net(RoutingMode::Start, &device);
    let report = hnet_shape.muon_plan_of(&stage_blocks, &main_blocks).describe(&net);
    let line = |path: &str| report_line(&report, path);
    let mut stacks: Vec<(String, &str, usize)> = Vec::new();
    for (s, (d, (encoder, decoder))) in MIXED_WIDTHS.into_iter().zip(STAGE_LAYOUTS).enumerate() {
        stacks.push((format!("stages.{s}.encoder."), encoder, d));
        stacks.push((format!("stages.{s}.decoder."), decoder, d));
    }
    stacks.push(("main.layers.".to_string(), MAIN_LAYOUT, MIXED_MAIN_WIDTH));
    let mut n_real_layers = 0;
    for (prefix, layout, d) in &stacks {
        for (i, variant) in layout.chars().enumerate() {
            n_real_layers += 1;
            let (name, gate) = match variant {
                'L' => ("Left", format!("muon[all:{d}]")),
                _ => ("Right", format!("muon[all:{d}]×1")),
            };
            let block = format!("{prefix}real_layers.{i}.block.{name}.");
            assert!(line(&format!("{block}in_proj.weight")).ends_with(&format!("muon[all:{d}]")), "{block}in_proj");
            assert!(line(&format!("{block}gate_proj.weight")).ends_with(&gate), "{block}gate_proj");
            assert!(line(&format!("{block}out_proj.weight")).ends_with(&format!("muon[all:{d}]")), "{block}out_proj");
        }
    }
    let on_muon: Vec<&str> = report.lines().filter(|l| l.contains("muon[")).collect();
    assert_eq!(on_muon.len(), 3 * n_real_layers, "Muon owns 3 projections of each real layer:\n{report}");
    for owned in on_muon {
        assert!(
            stacks.iter().any(|(prefix, _, _)| owned.contains(&format!("{prefix}real_layers."))),
            "Muon owns a weight outside the real layers of the stacks: {owned}",
        );
    }

    let vocab_shape = HNetVocabShape::new(hnet_shape, 11);
    let vocab = vocab_shape.init_of(&stage_blocks, &main_blocks, &device);
    let vocab_report = vocab_shape.muon_plan_of(&stage_blocks, &main_blocks).describe(&vocab);
    let vocab_on_muon = vocab_report.lines().filter(|l| l.contains("muon[")).count();
    assert_eq!(vocab_on_muon, 3 * n_real_layers, "the vocab plan:\n{vocab_report}");
    let right_gate = report_line(&vocab_report, "hnet.main.layers.real_layers.2.block.Right.gate_proj.weight");
    assert!(right_gate.ends_with(&format!("muon[all:{MIXED_MAIN_WIDTH}]×1")), "{right_gate}");
}

/// The first line of a [`MuonPlan::describe`](crate::optim::MuonPlan::describe)
/// report that holds `path`. Panics if no line holds it.
#[cfg(feature = "optim")]
fn report_line<'a>(report: &'a str, path: &str) -> &'a str {
    report
        .lines()
        .find(|l| l.contains(path))
        .unwrap_or_else(|| panic!("no line for {path} in\n{report}"))
}

/// The panic message of `f`. Panics if `f` does not panic.
fn panic_message(label: &str, f: impl FnOnce()) -> String {
    let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) else {
        panic!("{label}: no panic");
    };
    crate::utils::test_helpers::panic_text(&*payload).unwrap_or_default()
}

/// `init_of` and `muon_plan_of` refuse lists that do not fit the stacks. Each
/// message names the stage or the stack, and the values.
#[test]
fn init_of_refuses_lists_that_do_not_fit_the_stacks() {
    let device = test_device();
    let hnet_shape = mixed_shape(RoutingMode::Start);
    let (stage_blocks, main_blocks) = mixed_blocks();
    let with_stage_1 = |edit: &dyn Fn(&mut HNetStageBlocks<MixedConfig>)| {
        let mut stage_blocks = stage_blocks.clone();
        edit(&mut stage_blocks[1]);
        stage_blocks
    };
    let decoderless = HNetShape::new(
        (0..2).map(|_| HNetStageShape::new(NetworkShape::new(2))).collect(),
        NetworkShape::new(1),
    );
    let cases: Vec<(&str, HNetShape, Vec<HNetStageBlocks<MixedConfig>>, Vec<MixedConfig>, Vec<&str>)> = vec![
        (
            "one list for two stages",
            hnet_shape.clone(),
            stage_blocks[..1].to_vec(),
            main_blocks.clone(),
            vec!["one `HNetStageBlocks` per stage", "2 stages, but 1"],
        ),
        (
            "a decoder list without a decoder shape",
            decoderless,
            stage_blocks.clone(),
            main_blocks.clone(),
            vec!["stage 0 has no decoder shape", "decoder list of 2 block configs"],
        ),
        (
            "a decoder shape without a decoder list",
            hnet_shape.clone(),
            with_stage_1(&|stage| stage.decoder = None),
            main_blocks.clone(),
            vec!["stage 1 has a decoder shape", "no decoder list"],
        ),
        (
            "a decoder list of another width",
            hnet_shape.clone(),
            with_stage_1(&|stage| stage.decoder = Some(mixed_configs("LR", 12))),
            main_blocks.clone(),
            vec!["stage 1", "decoder block configs give d_model 12", "encoder block configs give d_model 10"],
        ),
        (
            "an empty encoder list",
            hnet_shape.clone(),
            with_stage_1(&|stage| stage.encoder = Vec::new()),
            main_blocks.clone(),
            vec!["the encoder of stage 1 of the H-Net has no block config"],
        ),
        (
            "an empty main list",
            hnet_shape.clone(),
            stage_blocks.clone(),
            Vec::new(),
            vec!["the main stack of the H-Net has no block config"],
        ),
        (
            "a main list of another length",
            hnet_shape.clone(),
            stage_blocks.clone(),
            mixed_configs("LR", MIXED_MAIN_WIDTH),
            vec!["the main stack of the H-Net has 3 real layers, but 2 block configs"],
        ),
        (
            "two widths in one list",
            hnet_shape.clone(),
            with_stage_1(&|stage| stage.decoder = Some(vec![mixed_config('L', 10), mixed_config('R', 12)])),
            main_blocks.clone(),
            vec!["in the decoder of stage 1", "real layer 0 has d_model 10", "real layer 1 has d_model 12"],
        ),
    ];
    for (label, hnet_shape, stage_blocks, main_blocks, words) in cases {
        let init = panic_message(label, || {
            let _ = hnet_shape.init_of(&stage_blocks, &main_blocks, &device);
        });
        for word in &words {
            assert!(init.contains(word), "{label}: the init_of panic `{init}` has no `{word}`");
        }
        #[cfg(feature = "optim")]
        {
            let plan = panic_message(label, || {
                let _ = hnet_shape.muon_plan_of(&stage_blocks, &main_blocks);
            });
            for word in &words {
                assert!(plan.contains(word), "{label}: the muon_plan_of panic `{plan}` has no `{word}`");
            }
        }
    }
}

/// `HNetStageBlocks` loads back from its JSON (through `config_to_json` and
/// `load_binary`). A JSON with no `decoder` field loads as `None`.
#[test]
fn stage_blocks_json_round_trip_and_missing_decoder() {
    use burn::config::{Config, config_to_json};

    // The variant and the width of each config of a list.
    let summary = |configs: &[MixedConfig]| -> Vec<(char, usize)> {
        configs
            .iter()
            .map(|config| match config {
                EitherBlockConfig::Left(config) => ('L', config.d_model),
                EitherBlockConfig::Right(config) => ('R', config.d_model),
            })
            .collect()
    };
    let (stage_blocks, _) = mixed_blocks();
    let cases = [
        (stage_blocks[0].clone(), Some(vec![('R', 6), ('L', 6)])),
        (HNetStageBlocks { encoder: mixed_configs("RL", 6), decoder: None }, None),
    ];
    for (blocks, want_decoder) in cases {
        let json = config_to_json(&blocks);
        let loaded = HNetStageBlocks::<MixedConfig>::load_binary(json.as_bytes()).expect("the JSON loads");
        assert_eq!(summary(&loaded.encoder), summary(&blocks.encoder), "the encoder of {json}");
        assert_eq!(loaded.decoder.as_deref().map(summary), want_decoder, "the decoder of {json}");
        assert_eq!(config_to_json(&loaded), json);
    }
    let json = format!(r#"{{ "encoder": [{}] }}"#, config_to_json(&mixed_config('L', 6)));
    let loaded = HNetStageBlocks::<MixedConfig>::load_binary(json.as_bytes()).expect("a JSON with no decoder loads");
    assert!(loaded.decoder.is_none());
    assert_eq!(loaded.encoder.len(), 1);
    assert!(matches!(&loaded.encoder[0], EitherBlockConfig::Left(config) if config.d_model == 6));
}

/// `HNetVocabShape::init_of` builds a vocab network over the mixed H-Net.
/// Its `forward` equals its `step` unrolled on the logits.
#[test]
fn a_mixed_vocab_network_forward_equals_step_unrolled() {
    let device = test_device();
    let (stage_blocks, main_blocks) = mixed_blocks();
    let net = HNetVocabShape::new(mixed_shape(RoutingMode::Start), 11)
        .with_missing_lm_head(true)
        .init_of(&stage_blocks, &main_blocks, &device);
    assert_mixed_layout(&net.hnet, &device);
    let ids = Tensor::<2, Int>::random([2, 9], Distribution::Uniform(0.0, 11.0), &device);
    let flags = Tensor::<2, Int>::random([2, 9], Distribution::Uniform(0.0, 2.0), &device);
    let x = Tensor::stack::<3>(vec![ids, flags], 2);
    let (logits, _, _) = net.forward(x.clone(), None, MIXED_OPTIONS, None);
    assert_eq!(logits.dims(), [2, 9, 12]);
    let mut caches = None;
    let mut steps = Vec::new();
    for t in 0..9 {
        let (l, c, _) = net.step(x.clone().narrow(1, t, 1).squeeze_dim(1), caches, StepMode::Masked);
        caches = Some(c);
        steps.push(l.unsqueeze_dim(1));
    }
    assert!(max_rel_diff(logits, Tensor::cat(steps, 1)) < dtype_tol(TOL));
}
