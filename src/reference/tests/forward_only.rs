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
use crate::modules::{Block, BlockConfig, LatentNetwork, Layer};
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
