//! A mixed stack: a layer stack of [`EitherBlock`]s whose real layers hold
//! two variants. Each virtual layer starts from the fresh cache of its own
//! real layer. The stack keeps forward/step parity, windows through the
//! caches, the prime and packed rows. Its reset alignment is the least common
//! multiple of those of its real layers. The tests also check the horizon
//! refusal, the variant checks, the parameter paths and the record.

use super::*;
use super::horizon_refusal::{HorizonSwitchBlock, HorizonSwitchBlockConfig, refusing_config};
use super::packed::{packed_segments, segment_of};
use crate::modules::{EitherBlock, EitherBlockConfig, EitherCache, Layer};
use crate::utils::ClassCursors;
use crate::utils::test_helpers::panic_text;

/// A block of the mixed stack: a [`RefBlock`] in each variant.
type Mixed = EitherBlock<RefBlock, RefBlock>;
/// The config of [`Mixed`].
type MixedConfig = EitherBlockConfig<RefBlockConfig, RefBlockConfig>;
/// The cache of [`Mixed`].
type MixedCache = EitherCache<RefCache, RefCache>;

/// The schedule of the mixed stack: `[L0, L1, R2, L0, L1, L0, R3]`.
const SCHEDULE: [usize; 7] = [0, 1, 2, 0, 1, 0, 3];
/// The variant of the cache of each virtual layer under [`SCHEDULE`].
const VARIANTS: [char; 7] = ['L', 'L', 'R', 'L', 'L', 'L', 'R'];

/// The builder of the mixed stack: 4 real layers of the `Left` config, with
/// 7 virtual layers under [`SCHEDULE`]. [`mixed_stack_from`] changes real
/// layers 2 and 3 to the `Right` variant.
fn mixed_builder() -> LayersBuilder<MixedConfig> {
    let left = block_config().with_reset_align(4);
    LayersBuilder::new(4, EitherBlockConfig::Left(left))
        .with_n_virtual_layers(Some((7, Schedule::Custom(SCHEDULE.to_vec()))))
}

/// The stack of `builder`, with real layers 2 and 3 in the `Right` variant.
/// Each of them has 1 application under [`SCHEDULE`].
fn mixed_stack_from(builder: LayersBuilder<MixedConfig>, device: &Device) -> Layers<Mixed> {
    let right: MixedConfig = EitherBlockConfig::Right(block_config().with_reset_align(6));
    let mut layers = builder.init(device);
    for r in [2, 3] {
        set_real_layer(&mut layers, r, &right, device);
    }
    layers
}

/// Put a new layer of `config` in place of real layer `r` of `layers`, for 1
/// application, with no feed-forward.
fn set_real_layer<C: BlockConfig>(layers: &mut Layers<C::Block>, r: usize, config: &C, device: &Device) {
    layers.real_layers[r] = Layer::init(config.init_block(device), D_MODEL, None, &[], 1, device);
}

/// The mixed stack of [`mixed_builder`].
fn mixed_stack(device: &Device) -> Layers<Mixed> {
    mixed_stack_from(mixed_builder(), device)
}

/// The variant of each cache: `L` or `R`.
fn variants(caches: &[MixedCache]) -> Vec<char> {
    caches
        .iter()
        .map(|cache| match cache {
            EitherCache::Left(_) => 'L',
            EitherCache::Right(_) => 'R',
        })
        .collect()
}

/// The [`RefCache`] of a cache of either variant.
fn ref_cache(cache: &MixedCache) -> &RefCache {
    match cache {
        EitherCache::Left(cache) | EitherCache::Right(cache) => cache,
    }
}

/// Panic unless each cache in `got` has the variant and the state of its
/// cache in `want`.
fn assert_same_mixed_caches(want: &[MixedCache], got: &[MixedCache], label: &str) {
    assert_eq!(variants(want), variants(got), "{label}: the variants of the caches differ");
    let inner = |caches: &[MixedCache]| caches.iter().map(|cache| ref_cache(cache).clone()).collect::<Vec<_>>();
    assert_same_caches(&inner(want), &inner(got), label);
}

/// The fresh cache of each virtual layer has the variant of its own real
/// layer, not that of real layer 0.
#[test]
fn fresh_caches_follow_the_real_layer_of_each_virtual_layer() {
    let device = test_device();
    let caches = mixed_stack(&device).fresh_caches(2, &device);
    assert_eq!(variants(&caches), VARIANTS);
}

/// The forward of a mixed stack equals its step unrolled, on the outputs and
/// on the caches. Both start from no caches.
#[test]
fn a_mixed_stack_forward_equals_step_unrolled() {
    let device = test_device();
    let layers = mixed_stack(&device);
    let x = randn3(2, 5, &device);

    let (y_fwd, caches_fwd) = layers.forward(x.clone(), None, ((), ()), None, None);
    let (y_step, caches_step) = step_unrolled_with_caches(&layers, x);

    assert_same_outputs(y_fwd, y_step, "the forward and the step unrolled");
    assert_same_mixed_caches(&caches_fwd, &caches_step, "the forward and the step unrolled");
}

/// A forward of 12 positions equals a forward of 5 positions and then of 7
/// positions, through the caches.
#[test]
fn a_mixed_stack_splits_into_windows_through_the_caches() {
    let device = test_device();
    let layers = mixed_stack(&device);
    let x = randn3(2, 12, &device);

    let (want, want_caches) = layers.forward(x.clone(), None, ((), ()), None, None);
    let (first, caches) = layers.forward(x.clone().narrow(1, 0, 5), None, ((), ()), None, None);
    let (second, got_caches) = layers.forward(x.narrow(1, 5, 7), Some(caches), ((), ()), None, None);

    assert_same_outputs(want, Tensor::cat(vec![first, second], 1), "one window and two windows");
    assert_same_mixed_caches(&want_caches, &got_caches, "one window and two windows");
}

/// A reset in a packed row must be a multiple of the reset alignment of each
/// layer. So the alignment of the stack is the least common multiple of 4 and
/// 6, which is 12. The maximum (6) and the product (24) are wrong.
#[test]
fn the_reset_alignment_of_a_stack_is_the_lcm_of_its_layers() {
    let device = test_device();
    assert_eq!(mixed_stack(&device).reset_align(&((), ())), Some(12));
}

/// A mixed stack with a `Start` class latent primes from no caches. The prime
/// gives the output of the latent. The steps after it give the outputs of the
/// tokens of a forward over the sequence with that latent.
#[test]
fn a_mixed_stack_primes_from_no_caches() {
    let device = test_device();
    let builder = mixed_builder().with_class_latents(vec![ClassLatent::Start]);
    let layers = mixed_stack_from(builder, &device);
    let (batch, sequence) = (2, 3);
    let x = randn3(batch, sequence, &device);
    let at = |y: &Tensor<3>, t: usize| y.clone().narrow(1, t, 1).squeeze_dim::<2>(1);

    // S u0 u1 u2.
    let (want, want_caches) = layers.forward(x.clone(), None, ((), ()), None, None);

    let mut class = ClassCursors::new(sequence);
    let (primed, mut caches) = layers.prime(batch, None, Some(&mut class));
    assert_same_outputs(at(&want, 0), primed.expect("the Start latent waits"), "the prime");
    for t in 0..sequence {
        let (y, c) = layers.step(at(&x, t), caches, Some(&mut class));
        assert_same_outputs(at(&want, t + 1), y, &format!("the step of token {t}"));
        caches = Some(c);
    }
    assert_same_mixed_caches(&want_caches, &caches.expect("the steps give caches"), "the forward and the steps");
}

/// A mixed stack over packed rows gives each segment the outputs that the
/// segment gives alone, with the class latents in its opening slots. Each
/// start is a multiple of the reset alignment of the stack (12). The layout
/// also crosses the cuts of a gradient horizon, and a class latent still
/// trains.
#[test]
fn a_mixed_stack_forward_packed_equals_each_segment_alone() {
    let device = test_device().autodiff();
    let lead = 2;
    let builder = LayersBuilder {
        class_latents: vec![ClassLatent::Start; lead],
        grad_horizon: Some(GradHorizon::Mask(vec![true, false, true, true, false, true, true])),
        ..mixed_builder()
    };
    let layers = mixed_stack_from(builder, &device);
    let align = layers.reset_align(&((), ())).expect("the mixed stack takes packed rows");
    let (starts, width) = (vec![vec![0, align], vec![0]], 2 * align);
    let packed = Packed::from_starts(&starts, align, lead, width, &device);
    let x = randn3(2, width, &device);

    let (y, caches) = layers.forward_packed(x.clone(), None, None, ((), ()), &packed);

    for (b, start, end) in packed_segments(&starts, width) {
        let label = format!("row {b} at [{start}, {end})");
        let tokens = segment_of(x.clone(), b, start + lead, end);
        let (alone, alone_caches) = layers.forward(tokens, None, ((), ()), None, None);
        assert_same_outputs(alone, segment_of(y.clone(), b, start, end), &label);
        if end == width {
            assert_eq!(variants(&alone_caches), variants(&caches), "{label}: the variants of the caches differ");
            let rows: Vec<RefCache> = caches
                .iter()
                .map(|cache| RefCache { state_bd: ref_cache(cache).state_bd.clone().narrow(0, b, 1) })
                .collect();
            let alone: Vec<RefCache> = alone_caches.iter().map(|cache| ref_cache(cache).clone()).collect();
            assert_same_caches(&alone, &rows, &label);
        }
    }

    let grads = y.sum().backward();
    let emb = layers.class_latents_emb.as_ref().expect("latent table");
    assert!(emb.val().grad(&grads).is_some(), "a class latent trains from its slots");
}

/// An either block whose `Right` variant is a [`HorizonSwitchBlock`]: a block
/// that takes no packed rows, and that can refuse a gradient horizon.
type MixedWithSwitch = EitherBlock<RefBlock, HorizonSwitchBlock>;

/// A stack of 2 real layers: a `Left` [`RefBlock`], then a `Right`
/// [`HorizonSwitchBlock`] that gives `takes_grad_horizon`. The
/// `HorizonSwitchBlock` takes no packed rows.
fn switch_stack(takes_grad_horizon: bool, device: &Device) -> Layers<MixedWithSwitch> {
    type Config = EitherBlockConfig<RefBlockConfig, HorizonSwitchBlockConfig>;
    let right: Config = EitherBlockConfig::Right(refusing_config().with_takes_grad_horizon(takes_grad_horizon));
    let mut layers = LayersBuilder::new(2, Config::Left(block_config())).init(device);
    set_real_layer(&mut layers, 1, &right, device);
    layers
}

/// A stack with a layer that takes no packed rows has no reset alignment. Its
/// packed forward panics before its loop, and the message names that layer.
#[test]
fn a_stack_with_a_layer_without_packed_rows_has_no_reset_alignment() {
    let device = test_device();
    let layers = switch_stack(true, &device);
    assert_eq!(layers.reset_align(&((), ())), None);

    let packed = Packed::from_starts(&[vec![0]], 1, 0, 4, &device);
    let run = || drop(layers.forward_packed(randn3(1, 4, &device), None, None, ((), ()), &packed));
    let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) else {
        panic!("the packed forward does not panic");
    };
    let message = panic_text(&*payload).unwrap_or_default();
    assert!(
        message.contains("real layer 1 takes no packed rows"),
        "the panic `{message}` does not name the layer that takes no packed rows",
    );
}

/// One block that refuses a gradient horizon refuses it for the whole mixed
/// stack. The test sets the horizon after the build, so the forward panics.
#[test]
#[should_panic(expected = "takes_grad_horizon")]
fn a_mixed_stack_refuses_a_horizon_when_one_block_refuses_it() {
    let device = test_device().autodiff();
    let mut layers = switch_stack(false, &device);
    layers.grad_horizon = Some(GradHorizon::last(1, 2));
    let _ = layers.forward(randn3(2, 4, &device), None, ((), ()), None, None);
}

/// A `Left` block that gets a `Right` cache panics. It does not run the cache
/// of another block.
#[test]
#[should_panic(expected = "does not match the variant")]
fn a_cache_of_the_other_variant_panics() {
    let device = test_device();
    let block = MixedConfig::Left(block_config()).init_block(&device);
    let wrong = EitherCache::Right(block_config().init(&device).fresh_cache(2, &device));
    let _ = block.block_forward(randn3(2, 3, &device), wrong, ((), ()), None);
}

/// A [`TensorZip`] that keeps the tensor of the receiving cache.
struct KeepFirst;

impl TensorZip for KeepFirst {
    fn zip<const D: usize>(&mut self, a: Tensor<D>, _b: Tensor<D>) -> Tensor<D> {
        a
    }
}

/// A `Left` cache and a `Right` cache do not zip: their tensors belong to
/// different blocks.
#[test]
#[should_panic(expected = "differ in variant")]
fn either_caches_of_two_variants_do_not_zip() {
    let device = test_device();
    let cache = || block_config().init(&device).fresh_cache(2, &device);
    let left: MixedCache = EitherCache::Left(cache());
    let _ = left.zip_tensors(EitherCache::Right(cache()), &mut KeepFirst);
}

/// The path of each float parameter of `module`.
fn param_paths(module: &impl Module) -> Vec<String> {
    struct Paths {
        path: Vec<String>,
        out: Vec<String>,
    }
    impl ModuleVisitor for Paths {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_string());
        }
        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }
        fn visit_float<const D: usize>(&mut self, _param: &Param<Tensor<D>>) {
            self.out.push(self.path.join("."));
        }
    }
    let mut paths = Paths { path: Vec::new(), out: Vec::new() };
    module.visit(&mut paths);
    paths.out
}

/// The derive of an enum module enters each variant by its name. So the
/// variant is a segment of each parameter path of the block.
#[test]
fn the_variant_is_a_segment_of_each_parameter_path() {
    let paths = param_paths(&mixed_stack(&test_device()));
    for want in ["real_layers.0.block.Left.in_proj.weight", "real_layers.2.block.Right.in_proj.weight"] {
        assert!(paths.iter().any(|path| path == want), "no parameter has the path `{want}`: {paths:?}");
    }
}

/// The record of a mixed stack keeps the stack, in memory and through bytes.
/// A new stack differs until it loads the record.
#[test]
fn a_mixed_stack_record_round_trip_keeps_the_stack() {
    use burn::store::ModuleRecord;

    let device = test_device();
    let stack = mixed_stack(&device);
    let x = randn3(2, 4, &device);
    let (want, _) = stack.forward(x.clone(), None, ((), ()), None, None);
    let (other, _) = mixed_stack(&device).forward(x.clone(), None, ((), ()), None, None);
    assert!(max_abs_diff(want.clone(), other) > 0.0, "two new stacks give the same outputs");

    let loaded = mixed_stack(&device).load_record(stack.clone().into_record());
    let (got, _) = loaded.forward(x.clone(), None, ((), ()), None, None);
    assert_eq!(max_abs_diff(want.clone(), got), 0.0, "the stack loaded in memory gives other outputs");

    let bytes = stack.into_record().into_bytes().expect("the record goes to bytes");
    let record = ModuleRecord::from_bytes(bytes).expect("the bytes give a record");
    let (got, _) = mixed_stack(&device).load_record(record).forward(x, None, ((), ()), None, None);
    assert_eq!(max_abs_diff(want, got), 0.0, "the stack loaded from bytes gives other outputs");
}
