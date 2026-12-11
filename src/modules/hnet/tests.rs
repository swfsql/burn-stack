//! H-Net over [`RefBlock`]. The tests check the parts against plain loops.
//! They check the whole H-Net against the contract of the containers:
//! forward = step unrolled, windows through the cache and right padding. The
//! checks compare the outputs, the caches and the gradients.

use super::chunk::plan;
use super::smooth::{P_MAX, P_MIN, smooth, smooth_step};
use super::*;
use crate::block_contract::cache_diff;
use crate::modules::{CacheTensors, NetworkShape, TensorZip, cache_detach};
use crate::reference::{RefBlock, RefBlockConfig};
use crate::utils::test_helpers::{dtype_tol, max_rel_diff, test_device};
use burn::module::{ModuleVisitor, Param};
use burn::tensor::{Distribution, Gradients};

type Net = HNet<RefBlock, RefBlock>;

const TOL: f32 = 1e-4;

/// Stage widths (outermost first) and the main width, in `mode`. Two layers
/// per stack.
fn shape_with_mode(n_stages: usize, mode: RoutingMode) -> HNetShape {
    let stack = || NetworkShape::new(2);
    HNetShape::new(
        (0..n_stages)
            .map(|_| HNetStageShape::new(stack(), stack()).with_routing_mode(mode))
            .collect(),
        stack(),
    )
    .with_smooth_scan_block(4)
}

/// Stage widths (outermost first) and the main width. Two layers per stack.
fn shape(n_stages: usize) -> HNetShape {
    shape_with_mode(n_stages, RoutingMode::Start)
}

/// Build an H-Net from `hnet_shape` with redrawn residual weights, so that
/// tests cover the encoder-to-decoder residual path.
fn init_net(hnet_shape: &HNetShape, widths: &[usize], main: usize, device: &Device) -> Net {
    let blocks: Vec<_> = widths.iter().map(|&d| RefBlockConfig::new(d)).collect();
    let mut net = hnet_shape.init(&blocks, &RefBlockConfig::new(main), device);
    for stage in &mut net.stages {
        stage.residual_proj.weight = stage.residual_proj.weight.clone().map(|w| {
            Tensor::random(w.shape(), Distribution::Normal(0.0, 0.3), &w.device())
                .set_require_grad(w.is_require_grad())
        });
    }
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

fn bools<const D: usize>(t: Tensor<D, Bool>) -> Vec<bool> {
    t.int().into_data().iter::<i64>().map(|v| v != 0).collect()
}

/// `step` unrolled over the positions of `x` (`[batch, sequence, d]`).
fn step_unrolled(
    net: &Net,
    x: Tensor<3>,
    caches: Option<HNetCaches<RefBlock, RefBlock>>,
    mode: StepMode,
) -> (Tensor<3>, HNetCaches<RefBlock, RefBlock>, Vec<Tensor<2, Bool>>) {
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

/// The plan of a hand-made mask. The test checks the kept positions (packed
/// left) and the inner padding (rounded up to the multiple). It also checks
/// the count of kept positions at or before each position.
#[test]
fn chunk_plan_points_at_the_kept_positions() {
    let device = test_device();
    let b = Tensor::<2, Int>::from_data([[1, 0, 1, 1, 0], [1, 0, 0, 0, 0]], &device).equal_elem(1);
    let p = plan(b.clone(), 1);
    assert_eq!(p.len, 3);
    let src: Vec<i64> = p.src_bk.into_data().iter::<i64>().collect();
    assert_eq!(src, vec![0, 2, 3, 0, 0, 0]);
    let upto: Vec<i64> = p.upto_bs.into_data().iter::<i64>().collect();
    assert_eq!(upto, vec![1, 1, 2, 3, 3, 1, 1, 1, 1, 1]);
    assert_eq!(bools(p.pad_bk.unwrap()), vec![false, false, false, false, true, true]);

    let p4 = plan(b, 4);
    assert_eq!(p4.len, 4, "the count rounds up to the multiple");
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

/// The router starts a chunk at the first position of a new sequence, and
/// only there. A call that continues a cache has no forced chunk start.
#[test]
fn only_a_new_sequence_forces_its_first_chunk_start() {
    let device = test_device();
    let mut net = net(&[8], 8, &device);
    // W_q = 0 gives cos = 0, so p = ½ and no position starts a chunk on its
    // own.
    let q = &mut net.stages[0].router.q_proj;
    q.weight = q.weight.clone().map(|w| w.zeros_like());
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
/// cache, it gives its row of the zero caches.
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
    let zero = net.zero_caches(3, &device);
    for (label, incoming) in [("from a warm cache", Some(warm)), ("from no cache", None)] {
        let (y, caches, _) = net.forward(x.clone(), incoming.clone(), ((), ()), Some(pad.clone()));
        for (b, &len) in lens.iter().enumerate() {
            let incoming_b = incoming.clone().map(|c| row(c, b));
            if len == 0 {
                let (want, want_b) = match incoming_b {
                    Some(incoming_b) => ("its incoming cache", incoming_b),
                    None => ("its row of the zero caches", row(zero.clone(), b)),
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
    let q = &mut net.stages[1].router.q_proj;
    q.weight = q.weight.clone().map(|w| w.zeros_like());
    let q = &mut net.stages[0].router.q_proj;
    q.weight = q.weight.clone().map(|w| w.zeros_like());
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
    let w = randn([2, 10, 6], &device);

    let grads_of = |y: Tensor<3>| (y * w.clone()).sum().backward();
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

/// `cache_detach` on an `HNetCaches` keeps the values of each tensor of the
/// cache and cuts its graph. Each tensor returns to the device of the cache. A
/// plain tensor stays plain. An autodiff tensor gets the checkpointing strategy
/// of the device.
#[test]
fn detach_keeps_the_values_and_the_device_of_the_cache() {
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
    for device in [test_device(), test_device().autodiff().gradient_checkpointing()] {
        let net = net(&[8], 12, &device);
        let (_, caches, _) = net.forward(randn([2, 5, 8], &device), None, ((), ()), None);
        let mut check = Check { device: &device, visited: 0, tracked_before: 0 };
        let _ = cache_detach(caches.clone()).zip_tensors(caches, &mut check);
        // Two layers in each stack, so two block caches each for the encoder,
        // the decoder and the main stack. The router holds two tensors, and
        // the stage holds the smoothed chunk.
        assert_eq!(check.visited, 9, "the traversal visits each tensor of the cache");
        // On the autodiff device, the forward builds a graph for the detach
        // to cut.
        assert_eq!(check.tracked_before > 0, device.is_autodiff(), "the tracked tensors before the detach");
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
    assert!(line("stages.0.router.q_proj.weight").ends_with("fallback"));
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
        let q = &mut stage.router.q_proj;
        q.weight = q.weight.clone().map(|w| w.zeros_like());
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
    let w = randn([2, 12, 6], &device);

    let grads_of = |y: Tensor<3>| (y * w.clone()).sum().backward();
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
    let zero = net.zero_caches(3, &device);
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
    let q = &mut net.stages[0].router.q_proj;
    q.weight = q.weight.clone().map(|w| w.zeros_like());
    let x = randn([2, 6, 8], &device);
    let w = randn([2, 6, 8], &device);

    // At zero init, `init_smooth` still gets a non-zero gradient matching step.
    let (y_zero, _, routing) = net.forward(x.clone(), None, ((), ()), None);
    assert!(bools(routing[0].kept_bs.clone()).iter().all(|b| !b));
    let g_fwd = (y_zero.clone() * w.clone()).sum().backward();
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
    let (y_fwd, c_fwd, _) = net.forward(x.clone(), None, ((), ()), None);
    assert!(
        max_rel_diff(y_fwd.clone(), y_zero) > 1e-3,
        "non-zero init_smooth must change the zero-chunk output"
    );
    let g_fwd = (y_fwd.clone() * w.clone()).sum().backward();
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step, c_step, _) = step_unrolled(&net, x.clone(), None, mode);
        assert!(max_rel_diff(y_fwd.clone(), y_step.clone()) < dtype_tol(TOL), "{mode:?}: outputs");
        assert!(cache_diff(c_fwd.clone(), c_step) < dtype_tol(TOL), "{mode:?}: caches");
        let g_step = (y_step * w.clone()).sum().backward();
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
    let w = randn([2, 12, 6], &device);

    let (y_fwd, c_fwd, _) = net.forward(x.clone(), None, ((), ()), None);
    let g_fwd = (y_fwd.clone() * w.clone()).sum().backward();
    assert!(param_grads(&net, &g_fwd).iter().any(|(path, _)| path.contains("init_smooth")));
    for mode in [StepMode::Masked, StepMode::Gathered] {
        let (y_step, c_step, _) = step_unrolled(&net, x.clone(), None, mode);
        let g_step = (y_step.clone() * w.clone()).sum().backward();
        assert!(max_rel_diff(y_fwd.clone(), y_step) < dtype_tol(TOL), "{mode:?}: outputs");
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
        let q = &mut stage.router.q_proj;
        q.weight = q.weight.clone().map(|w| w.zeros_like());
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
    let zero = active.zero_caches(3, &device);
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
/// gradients match across 1 and 2 stages and both step modes.
#[test]
fn force_end_on_start_matches_prime_then_steps() {
    let device = test_device().autodiff();

    // Deterministic forcing check with W_q = 0: only position `n_start - 1`
    // is kept at stage 0.
    let blocks1 = [RefBlockConfig::new(8)];
    let mut zero_q = HNetVocabShape::new(shape_with_mode(1, RoutingMode::End), 11)
        .with_n_start_embeddings(3)
        .with_force_end_on_start(true)
        .init(&blocks1, &RefBlockConfig::new(8), &device);
    zero_q.hnet.stages[0].router.q_proj.weight =
        zero_q.hnet.stages[0].router.q_proj.weight.clone().map(|w| w.zeros_like());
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
        for stage in &mut net.hnet.stages {
            stage.residual_proj.weight = stage.residual_proj.weight.clone().map(|w| {
                Tensor::random(w.shape(), Distribution::Normal(0.0, 0.3), &w.device())
                    .set_require_grad(w.is_require_grad())
            });
        }
        let ids = Tensor::<2, Int>::random([2, 7], Distribution::Uniform(0.0, 11.0), &device);
        let flags = Tensor::<2, Int>::zeros([2, 7], &device);
        let x = Tensor::stack::<3>(vec![ids, flags], 2);
        let (logits_fwd, c_fwd, routing) = net.forward_opened(x.clone(), ((), ()), None);
        let forced_col = bools(routing[0].kept_bs.clone().narrow(1, n_start - 1, 1));
        assert!(forced_col.iter().all(|&b| b), "last start embedding must be kept");

        let w = randn([2, 8, 12], &device);
        let g_fwd = (logits_fwd.clone().narrow(1, n_start - 1, 8) * w.clone()).sum().backward();

        for mode in [StepMode::Masked, StepMode::Gathered] {
            let tag = format!("stages={n_stages}, n_start={n_start}, {mode:?}");
            let (logits_step, caches) = prime_then_step(&net, x.clone(), mode);
            assert!(
                max_rel_diff(logits_fwd.clone().narrow(1, n_start - 1, 8), logits_step.clone())
                    < dtype_tol(TOL),
                "{tag}: logits"
            );
            assert!(cache_diff(c_fwd.clone(), caches) < dtype_tol(TOL), "{tag}: caches");
            let g_step = (logits_step * w.clone()).sum().backward();
            assert_param_grads_match(&net, &g_fwd, &g_step, false, &tag);
        }
    }
}

/// Default stage and vocab shapes select `Start` mode and leave
/// `learnable_init_smooth`, `force_last` and `force_end_on_start` off.
#[test]
fn shape_defaults_keep_start_mode_and_flags_off() {
    let stack = NetworkShape::new(2);
    let stage = HNetStageShape::new(stack.clone(), stack.clone());
    assert_eq!(stage.routing_mode, RoutingMode::Start);
    assert!(!stage.learnable_init_smooth);
    assert!(!stage.force_last);
    let vocab = HNetVocabShape::new(HNetShape::new(vec![stage], stack), 11);
    assert!(!vocab.force_end_on_start);
}
