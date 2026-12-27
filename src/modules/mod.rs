//! # Composition modules
//!
//! The block-generic composition types ([`Layer`], [`Layers`],
//! [`LatentNetwork`]/[`VocabNetwork`], [`BidiBlock`], [`Residuals`]) plus the
//! shared neural pieces that they use (activations, norms, losses, small
//! tensor helpers).
//!
//! The layer, the layer stacks and the networks take the block `M: `[`Block`]
//! as a type parameter. Their forward needs only this trait. Their step,
//! their prime and their packed rows need [`CausalBlock`]. A family
//! implements both traits to join the crate. A [`BidiBlock`] of the blocks of
//! a family is a block and not a causal block, so a bidirectional stack is a
//! `Layers<BidiBlock<M>>`. An [`EitherBlock`] holds a block of one of two
//! types, so a `Layers<EitherBlock<A, B>>` holds real layers of two block
//! types.
//!
//! The [`shape`] types are their *serializable* counterparts
//! ([`NetworkShape`]/[`LatentShape`]/[`VocabShape`]): the same knobs, with the
//! block generic split off. So the model config of a consumer is the pair
//! `{ shape, block }`, and no family restates the architecture.

use burn::config::Config;
use burn::prelude::*;

/// Custom activations (`silu`, `relu`, `gelu`, `sigmoid`, `tanh`, `softplus`,
/// `log_sigmoid`) and post-activation bias correction ([`ActivationBias`]).
pub mod activation;
/// Bidirectional blocks: a straight pass and a reversed pass, with their
/// outputs merged ([`BidiBlock`]).
pub mod bidi;
/// The cache traversal ([`CacheTensors`]) and the backend hop that follows
/// from it.
pub mod cache;
/// The either block: one block of one of two block types ([`EitherBlock`]).
pub mod either;
/// A Pre-LN norm around one block, with an optional feed-forward part
/// ([`Layer`]).
pub mod layer;
/// The layer stack: virtual layers over real layers ([`Layers`]).
pub mod layers;
/// Loss functions (binary cross-entropy, cross-entropy, mean squared error,
/// the L2-warp penalty).
pub mod loss;
/// Tensor helpers: `segsum`, `gqa`, `prefix_sum`, typed `split`, and
/// `sanity` guards.
pub mod misc;
/// H-Net: layer stacks at several resolutions, with dynamic chunking between
/// stages ([`HNet`]).
pub mod hnet;
/// The SwiGLU feed-forward sub-block that follows the block of a layer
/// ([`GatedMlp`]).
pub mod mlp;
/// The config → module interface of a generic training loop
/// ([`ModelConfigExt`]).
pub mod model_config;
/// Multi-Gate Residuals: multi-stream gated depth-wise residuals
/// ([`MultiGate`]).
pub mod multi_gate;
/// Block-generic networks ([`LatentNetwork`] / [`VocabNetwork`]).
pub mod network;
/// RMS norms ([`RmsNorm`] and [`RmsNormGated`]), fp16-safe.
pub mod norm;
/// The residual schemes of a layer stack, and the residual join of each
/// ([`Residuals`]).
pub mod residuals;
/// Serializable network shapes: a stack without its block ([`NetworkShape`]).
pub mod shape;

pub use activation::bias::ActivationBias;
pub use activation::gelu::Gelu;
pub use activation::log_sigmoid::log_sigmoid;
pub use activation::relu::Relu;
pub use activation::sigmoid::Sigmoid;
pub use activation::silu::Silu;
pub use activation::softplus::softplus;
pub use activation::tanh::Tanh;
pub use misc::gqa::gqa_expand_to_heads;
pub use misc::prefix_sum::prefix_sum;
pub use misc::sanity::sanity;
pub use misc::segsum::segsum;
pub use misc::split::split_into;
pub use mlp::{GatedMlp, GatedMlpConfig};
pub use model_config::ModelConfigExt;
pub use norm::rms_norm::{RmsNorm, RmsNormConfig};
pub use norm::rms_norm_gated::{RmsNormGated, RmsNormGatedConfig};
pub use norm::rms_score::{normed_score, rms_denom, score_scale};

pub use bidi::{BidiBlock, BidiBlockConfig, BidiCache, OutputMerge, OutputMergeConfig};
pub use either::{EitherBlock, EitherBlockConfig, EitherCache};
pub use cache::{
    CacheTensors, TensorZip, cache_detach, cache_device, cache_from_inner, cache_to_inner, lift,
};
pub use hnet::{
    ChunkCap, DownsampleGrad, HNet, HNetCaches, HNetShape, HNetStageBlocks, HNetStageShape, HNetVocabNetwork,
    HNetVocabShape, RouterKind, Routing, RoutingMode, StepMode,
};
pub use layer::{Layer, LayerUntied};
pub use layers::{Layers, LayersBuilder};
pub use multi_gate::{MultiGate, MultiGateResidual, MultiGateResidualConfig};
pub use residuals::{Residuals, ResidualsConfig};
pub use shape::{LatentShape, NetworkShape, VocabShape};
pub use network::{
    LatentNetwork, LatentNetworkBuilder, VocabNetwork, VocabNetworkBuilder,
};

/// The interface of a block: its forward. The forward path of each container
/// calls it.
///
/// Implement it once for each family (a selective SSM, a form of attention, a
/// gated convolution, …). Then the forward of each container applies
/// unchanged: layers, layer stacks, bidirectional blocks, latent/vocab
/// networks, H-Nets, class markers, the gradient horizon and the Muon plan.
/// The step, the prime and the packed rows also need [`CausalBlock`].
///
/// `ModuleDisplay` is a supertrait, so that the generic containers are
/// themselves `Module`s (the derive of Burn requires it of every module-typed
/// generic). The `valid` of `Module` lets
/// [`Layers::grad_horizon`](crate::modules::Layers::grad_horizon) move the
/// stack to the inner backend for its untracked spans. A
/// `#[derive(Module)]` block satisfies both.
///
/// A block always gets a cache. A container starts each virtual layer from
/// the [`Self::fresh_cache`] of its own real layer. The caches of a layer
/// stack are a `Vec<Self::Cache>`, one cache for each virtual layer. Outside
/// of this trait, the API of a family can take an `Option` of its cache.
pub trait Block: Module + burn::module::ModuleDisplay {
    /// The cache of one block (the state of one layer). Its traversal
    /// ([`CacheTensors`]) gives the backend hop and the detach of the cache.
    type Cache: CacheTensors;
    /// Per-call algorithm/chunking options threaded down to
    /// [`Self::block_forward`]. `()` for a block with nothing to select.
    type Options;

    /// The forward: the parallel call over a window, for training and prefill.
    ///
    /// `pad` (`[batch, sequence]`, `true` at padding, `None` ⇒ no padding) is
    /// **right** padding: in every row, it follows all of the real tokens. A
    /// padded position is absent. The outputs of the real tokens and the
    /// returned cache are exactly those of the real tokens of the row run
    /// alone. The output of a padded position is unspecified. The containers
    /// keep the mask right-padded, whatever class markers they splice (see
    /// [`crate::utils::padding`]).
    fn block_forward(
        &self,
        x: Tensor<3>,
        cache: Self::Cache,
        options: Self::Options,
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Self::Cache);

    /// The fresh cache of one layer, for `batch` rows on `device`. The same
    /// cache serves `block_forward`, and `block_step` of a [`CausalBlock`]. A
    /// container starts each virtual layer from the fresh cache of the block
    /// of its own real layer, because a block always gets a cache. So in a
    /// stack of real layers of different blocks (for example of
    /// [`EitherBlock`]s), each virtual layer gets the cache of its block. A
    /// container calls it once for each virtual layer, so each virtual layer
    /// has its own buffers (a captured step writes each cache in place).
    fn fresh_cache(&self, batch: usize, device: &Device) -> Self::Cache;

    /// The parameters of this block that its layer holds **once per
    /// application** of its real layer (not once), each with the axis of its
    /// copies. Empty when its config unties nothing. The [`BlockConfig`]
    /// decides which they are, and the layer
    /// [tiles](crate::utils::untied::tile) them when it is built for several
    /// applications. The containers run the block only through
    /// [`Layer::application`]. It narrows each one to the copy of the running
    /// application, and the containers also size the fresh cache from that
    /// view. See [`crate::utils::untied`].
    fn untied_params(&self) -> Vec<crate::utils::UntiedParam>;

    /// Whether this block supports a gradient horizon
    /// ([`Layers::grad_horizon`](crate::modules::Layers::grad_horizon)). The
    /// default is `true`.
    ///
    /// `false` means that a layer stack must not cut at this block: a cut
    /// could give wrong gradients with no error. So a stack with such a block
    /// panics when its horizon is `Some`, on every device. A horizon that
    /// tracks every layer panics too. These calls panic:
    ///
    /// - [`LayersBuilder::init`](crate::modules::LayersBuilder::init), when the
    ///   builder has a horizon,
    /// - [`Layers::forward`](crate::modules::Layers::forward),
    ///   [`Layers::forward_packed`](crate::modules::Layers::forward_packed),
    ///   [`Layers::step`](crate::modules::Layers::step) and
    ///   [`Layers::prime`](crate::modules::Layers::prime), when the caller sets
    ///   the horizon after the build. A `prime` that runs no class latent does
    ///   not panic.
    ///
    /// A block that wraps other blocks gives `true` only when each inner block
    /// gives `true`.
    fn takes_grad_horizon(&self) -> bool {
        true
    }
}

/// A causal block: a [`Block`] whose output at a position reads only that
/// position and the positions before it. So a causal block has these
/// properties:
///
/// - the forward of a row equals [`Self::block_step`] unrolled over its real
///   tokens, from the same cache,
/// - a forward splits into windows through the cache,
/// - a row can hold packed segments ([`Self::block_forward_packed`]).
///
/// The step, the prime and the packed rows of each container need it,
/// including [`HNet::step`]. A family implements both traits (ADR-0011).
pub trait CausalBlock: Block {
    /// The step: the recurrent call over one token of each row, for decode.
    fn block_step(&self, x: Tensor<2>, cache: Self::Cache) -> (Tensor<2>, Self::Cache);

    /// [`Block::block_forward`] over **packed** rows: each row holds several
    /// segments, one after another (see [`crate::utils::packing`]).
    ///
    /// `reset` (`[batch, sequence]`) is `true` at the first token of each
    /// segment. At a reset in row `b`, the block starts again from row `b` of
    /// `origin`, the cache of the start of each segment. The positions before
    /// the first reset of a row continue from `cache`. The output of each
    /// segment is that of the segment run alone from its row of `origin`. The
    /// returned cache is that of the last segment of each row.
    ///
    /// The origin gets a gradient from each segment that starts from it. A
    /// container gives the fresh cache as the origin when its caller gives
    /// none.
    ///
    /// A block accepts a reset only at the multiples of its
    /// [`Self::reset_align`] (for example, at the start of a chunk). The
    /// caller places the resets there, and
    /// [`Packed::from_starts`](crate::utils::Packed::from_starts) checks them.
    /// The default panics: a block that does not override it takes no packed
    /// rows.
    fn block_forward_packed(
        &self,
        x: Tensor<3>,
        cache: Self::Cache,
        origin: Self::Cache,
        options: Self::Options,
        reset: Tensor<2, Bool>,
    ) -> (Tensor<3>, Self::Cache) {
        let _ = (x, cache, origin, options, reset);
        panic!("this block takes no packed rows (it does not implement `block_forward_packed`)");
    }

    /// The reset alignment of this block for `options`: the block accepts a
    /// reset only at a multiple of this value. `None` means that the block
    /// takes no packed rows, which matches the default of
    /// [`Self::block_forward_packed`]. A layer stack combines the values of
    /// its real layers ([`Layers::reset_align`]).
    fn reset_align(&self, options: &Self::Options) -> Option<usize> {
        let _ = options;
        None
    }
}

/// A block *config* that knows its `d_model` and how to build its [`Block`].
/// Lets the generic builders construct `Layers<M>` without knowing the family.
pub trait BlockConfig: Config {
    /// The block this config builds.
    type Block: Block;
    /// Model width, used to size the pre-norm of each layer.
    fn d_model(&self) -> usize;
    /// Allocate and initialise the block on `device`. The block holds one copy
    /// of each parameter. A layer built for several applications then
    /// [tiles](crate::utils::untied::tile) each parameter of
    /// [`Block::untied_params`].
    fn init_block(&self, device: &Device) -> Self::Block;

    /// The 2-D weights of the block that Muon can own, and the sub-projections
    /// of each fused projection. See [`crate::optim`] for what is (and is not)
    /// listed.
    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<crate::optim::ProjSpec>;
}
