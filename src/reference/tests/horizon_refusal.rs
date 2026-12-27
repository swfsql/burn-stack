//! A block that takes no gradient horizon: [`Block::takes_grad_horizon`]
//! returns `false`. A stack over such a block, bare or inside a [`BidiBlock`],
//! panics when its `grad_horizon` is `Some`. The build panics, and so does
//! each call when the caller sets the horizon after the build. With no
//! horizon, the stack runs as usual.
//!
//! `grad_horizon.rs` covers a stack over a block that takes a horizon.

use super::*;
use crate::modules::bidi::BidiBlock;
use crate::utils::UntiedParam;
use crate::utils::test_helpers::panic_text;
use burn::config::Config;

/// The tolerance of a comparison with [`RefBlock`]. Both stacks run the same
/// ops, so only the rounding can differ.
const ROUNDING_TOL: f32 = 1e-6;

/// A [`RefBlock`] that states whether it takes a gradient horizon. It is a
/// causal block with the default [`CausalBlock::reset_align`] (`None`), so it
/// takes no packed rows. `either.rs` puts it in a mixed stack.
#[derive(Module, Debug)]
pub(super) struct HorizonSwitchBlock {
    inner: RefBlock,
    /// The answer of [`Block::takes_grad_horizon`].
    #[module(skip)]
    takes_grad_horizon: bool,
}

impl Block for HorizonSwitchBlock {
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

    fn fresh_cache(&self, batch: usize, device: &Device) -> RefCache {
        self.inner.fresh_cache(batch, device)
    }

    fn untied_params(&self) -> Vec<UntiedParam> {
        self.inner.untied_params()
    }

    fn takes_grad_horizon(&self) -> bool {
        self.takes_grad_horizon
    }
}

impl CausalBlock for HorizonSwitchBlock {
    fn block_step(&self, x_bd: Tensor<2>, cache: RefCache) -> (Tensor<2>, RefCache) {
        self.inner.block_step(x_bd, cache)
    }
}

/// Config for [`HorizonSwitchBlock`].
#[derive(Config, Debug)]
pub(super) struct HorizonSwitchBlockConfig {
    inner: RefBlockConfig,
    #[config(default = true)]
    takes_grad_horizon: bool,
}

impl BlockConfig for HorizonSwitchBlockConfig {
    type Block = HorizonSwitchBlock;

    fn d_model(&self) -> usize {
        self.inner.d_model
    }

    fn init_block(&self, device: &Device) -> HorizonSwitchBlock {
        HorizonSwitchBlock {
            inner: self.inner.init_block(device),
            takes_grad_horizon: self.takes_grad_horizon,
        }
    }

    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<crate::optim::ProjSpec> {
        self.inner.muon_projections()
    }
}

/// The config of a block that takes no gradient horizon.
pub(super) fn refusing_config() -> HorizonSwitchBlockConfig {
    HorizonSwitchBlockConfig::new(block_config()).with_takes_grad_horizon(false)
}

/// The configs of a [`BidiBlock`] over a block that takes no gradient
/// horizon: with two inner blocks, and with one shared inner block.
fn refusing_bidi_configs() -> [BidiBlockConfig<HorizonSwitchBlockConfig>; 2] {
    [false, true].map(|shared| {
        BidiBlockConfig::new(refusing_config(), OutputMergeConfig::Mean).with_shared_block(shared)
    })
}

/// The plain device and the autodiff device. A refusal does not depend on
/// autodiff.
fn plain_and_autodiff() -> [Device; 2] {
    [test_device(), test_device().autodiff()]
}

/// The message of the panic of `run`. Panic unless `run` panics with a message
/// that names `takes_grad_horizon`.
fn refusal(label: &str, run: impl FnOnce()) -> String {
    let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) else {
        panic!("{label}: the run does not panic");
    };
    let message = panic_text(&*payload).unwrap_or_default();
    assert!(message.contains("takes_grad_horizon"), "{label}: the panic `{message}` does not name the hook");
    message
}

/// The message of the panic of the build of 2 layers of `block` with a
/// horizon.
fn build_refusal<C: BlockConfig>(block: C, device: &Device, label: &str) -> String {
    let builder = LayersBuilder::new(2, block).with_grad_horizon(Some(GradHorizon::last(1, 2)));
    refusal(&format!("{label}, the build"), || drop(builder.init(device)))
}

/// A stack of 2 layers of `block`, built with no horizon. Its horizon is set
/// after the build.
fn stack_with_a_late_horizon<C: BlockConfig>(block: C, device: &Device) -> Layers<C::Block> {
    let mut layers = LayersBuilder::new(2, block).init(device);
    layers.grad_horizon = Some(GradHorizon::last(1, 2));
    layers
}

/// The build of a stack with a horizon panics on every device.
#[test]
fn a_build_with_a_horizon_refuses_a_block_that_takes_none() {
    for device in plain_and_autodiff() {
        build_refusal(refusing_config(), &device, &format!("autodiff {}", device.is_autodiff()));
    }
}

/// A horizon that the caller sets after the build panics in the forward and in
/// the step, on every device. The message is that of the build.
#[test]
fn a_call_with_a_late_horizon_refuses_a_block_that_takes_none() {
    for device in plain_and_autodiff() {
        let label = format!("autodiff {}", device.is_autodiff());
        let want = build_refusal(refusing_config(), &device, &label);
        let layers = stack_with_a_late_horizon(refusing_config(), &device);
        let x = randn3(2, 4, &device);
        let x_t = x.clone().narrow(1, 0, 1).squeeze_dim::<2>(1);

        let forward = refusal(&format!("{label}, the forward"), || drop(layers.forward(x, None, (), None, None)));
        assert_eq!(forward, want, "{label}: the messages of the forward and of the build differ");
        let step = refusal(&format!("{label}, the step"), || drop(layers.step(x_t, None, None)));
        assert_eq!(step, want, "{label}: the messages of the step and of the build differ");
    }
}

/// One layer whose block takes no horizon is sufficient for the panic, at the
/// bottom of the stack and at its top.
#[test]
fn one_refusing_layer_refuses_the_horizon_of_the_stack() {
    let device = test_device().autodiff();
    for refusing in 0..2 {
        let taking = refusing_config().with_takes_grad_horizon(true);
        let mut layers = stack_with_a_late_horizon(taking, &device);
        layers.real_layers[refusing].block.takes_grad_horizon = false;
        let x = randn3(2, 4, &device);
        refusal(&format!("layer {refusing}"), || drop(layers.forward(x, None, (), None, None)));
    }
}

/// With no horizon, a stack over a block that takes none builds and runs. Its
/// outputs are those of the same stack over the inner [`RefBlock`]s.
#[test]
fn a_stack_with_no_horizon_runs_a_block_that_takes_none() {
    let tol = dtype_tol(ROUNDING_TOL);
    for device in plain_and_autodiff() {
        let refusing = LayersBuilder::new(2, refusing_config()).init(&device);
        // The norm and the block hold every parameter of these layers.
        let mut reference = layers(2, &device);
        for (reference, refusing) in reference.real_layers.iter_mut().zip(&refusing.real_layers) {
            reference.norm = refusing.norm.clone();
            reference.block = refusing.block.inner.clone();
        }
        let x = randn3(2, 7, &device);

        let (want, _) = reference.forward(x.clone(), None, (), None, None);
        let (got, _) = refusing.forward(x, None, (), None, None);
        let diff = max_rel_diff(got, want);
        let autodiff = device.is_autodiff();
        assert!(diff <= tol, "autodiff {autodiff}: the outputs differ by {diff}. The tolerance is {tol}.");
    }
}

/// A [`BidiBlock`] does not hide the refusal of its inner blocks: the build
/// and the forward panic with the same message, on every device.
#[test]
fn a_bidi_block_keeps_the_refusal_of_its_inner_blocks() {
    for block in refusing_bidi_configs() {
        for device in plain_and_autodiff() {
            let label = format!("shared_block {}, autodiff {}", block.shared_block, device.is_autodiff());
            let want = build_refusal(block.clone(), &device, &label);
            let layers = stack_with_a_late_horizon(block.clone(), &device);
            let x = randn3(2, 4, &device);

            let forward = refusal(&format!("{label}, the forward"), || drop(layers.forward(x, None, (), None, None)));
            assert_eq!(forward, want, "{label}: the messages of the forward and of the build differ");
        }
    }
}

/// A [`BidiBlock`] takes a horizon only when its straight block and its
/// reversed block both take one. Under `shared_block`, the straight block
/// gives the answer.
#[test]
fn a_bidi_block_takes_a_horizon_only_when_both_inner_blocks_do() {
    let device = test_device();
    let inner = |takes| refusing_config().with_takes_grad_horizon(takes).init_block(&device);
    for (straight, reversed, want) in [
        (true, Some(true), true),
        (true, Some(false), false),
        (false, Some(true), false),
        (false, Some(false), false),
        (true, None, true),
        (false, None, false),
    ] {
        let block = BidiBlock {
            straight: inner(straight),
            reversed: reversed.map(inner),
            merge: OutputMergeConfig::Mean.init(D_MODEL, &device),
        };
        assert_eq!(block.takes_grad_horizon(), want, "straight {straight}, reversed {reversed:?}");
    }
}
