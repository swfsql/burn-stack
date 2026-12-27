//! # burn-stack: block-generic layer/network composition on Burn
//!
//! Everything *around* a sequence-mixing block:
//!
//! - the Pre-LN [`Layer`](modules::Layer),
//! - the layer stack [`Layers`](modules::Layers),
//! - bidirectional blocks,
//! - latent/vocabulary networks,
//! - multi-stream gated residuals,
//! - class markers,
//! - layer schedules,
//! - the Muon plan over fused projections.
//!
//! The crate knows nothing about any particular family. A family joins it with
//! three traits:
//!
//! - [`Block`](modules::Block): `block_forward` (parallel, for training and
//!   prefill), `fresh_cache` and `untied_params`, plus the associated
//!   `Cache` / `Options` types. The forward of each container needs only
//!   this trait.
//! - [`CausalBlock`](modules::CausalBlock): `block_step` (recurrent, for
//!   decoding) and the packed rows. The output at a position reads only that
//!   position and the positions before it. The step, the prime and the
//!   packed rows need this trait.
//! - [`BlockConfig`](modules::BlockConfig): `d_model`, `init_block`, and the
//!   Muon-eligible projections of the block.
//!
//! A family implements all three.
//!
//! Its cache implements [`CacheTensors`](modules::CacheTensors), the cache
//! traversal: the one list of the tensors of a cache. The backend hop of
//! [`Layers::grad_horizon`](modules::Layers::grad_horizon) follows from that
//! list. The caches of a layer stack are a `Vec` of block caches, one for
//! each virtual layer, so the family writes no type for them.
//!
//! ## Composition hierarchy
//!
//! ```text
//! VocabNetwork<M>   embedding → Layers<M> → final RMSNorm → LM head → logits
//! LatentNetwork<M>  in_proj → Layers<M> → [norm_f] → out_proj (continuous I/O)
//! Layers<M>         a stack of N virtual layers over R real layers
//! Layer<M>          Pre-LN sub-blocks: Block(RMSNorm(x)), then the optional
//!                   SwiGLU MLP over norm2. Layers owns the outer residual
//! M: Block          the block of a family, supplied by the caller, a
//!                   BidiBlock<M> of such blocks, or an EitherBlock<A, B>
//!                   that holds a block of one of two types
//! ```
//!
//! ## Three calls
//!
//! Every layer and network has three calls. Over a block that is not causal,
//! for example a bidirectional block, only `forward()` compiles:
//!
//! - `forward()`: parallel, for training and prefill. It needs a `Block`.
//! - `step()`: recurrent, token-by-token decode, O(state)/token. It needs a
//!   `CausalBlock`.
//! - `prime()`: `step()` without a user token. It emits the class markers
//!   that wait for the next token. It needs a `CausalBlock`.
//!
//! On a causal block, `forward()` from any cache equals `step()` unrolled
//! from that same cache, on the outputs, on the final cache and on the
//! gradients. The containers assume it. A block family must keep its half of
//! that contract. `block_contract::forward_equals_step_unrolled` (feature
//! `test-helpers`) compares the outputs and the final cache of a block.
//!
//! ## Where the pieces live
//!
//! - [`modules`]: the composition types and the shared NN modules
//!   (activations, norms, losses, small tensor helpers).
//! - [`utils`]: layer schedules and LR schedules, class markers, padding,
//!   captured steps, and the custom-backward plumbing that a family needs to
//!   register its own kernels.
//! - [`optim`]: the Muon plan over fused projections.
//! - `examples` (feature `examples-common`): the CLI/training/dataset
//!   scaffolding that the `examples/` directories of the consumer crates
//!   share.

#![warn(missing_docs)]
#![allow(clippy::let_and_return)]
#![allow(clippy::module_inception)]

#[cfg(any(test, feature = "test-helpers"))]
pub mod block_contract;
#[cfg(feature = "examples-common")]
pub mod examples;
pub mod modules;
#[cfg(feature = "optim")]
pub mod optim;
#[cfg(any(test, feature = "test-helpers"))]
pub mod reference;
pub mod utils;

/// Convenience re-exports: `use burn_stack::prelude::*;` brings the composition
/// types and the three block traits into scope.
pub mod prelude {
    pub use crate::modules::{
        ActivationBias, BidiBlock, BidiBlockConfig, Block, BlockConfig, CacheTensors, CausalBlock,
        GatedMlp, GatedMlpConfig, LatentNetwork, Layer, LayerUntied, Layers, LayersBuilder,
        MultiGateResidualConfig, OutputMerge, OutputMergeConfig, Residuals, ResidualsConfig,
        RmsNorm, RmsNormConfig, VocabNetwork,
    };
    pub use crate::utils::{ClassLatent, ClassToken, GradHorizon, InitPolicy, Schedule};

    #[cfg(feature = "optim")]
    pub use crate::optim::{MuonPlan, ProjSpec, SubProjection, muon_config};
}

/// When `true`, [`modules::sanity`] panics if it observes a `NaN`.
///
/// Compiled-in guard (off by default) to debug numerical issues. When it is
/// `false`, the compiler removes the check.
#[cfg(feature = "check-nan")]
pub const DENY_NAN: bool = true;
/// When `true`, [`modules::sanity`] panics if it observes a `NaN`.
#[cfg(not(feature = "check-nan"))]
pub const DENY_NAN: bool = false;

/// When `true`, [`modules::sanity`] panics if it observes an `Inf`.
///
/// Compiled-in guard (off by default), companion to [`DENY_NAN`].
#[cfg(feature = "check-inf")]
pub const DENY_INF: bool = true;
/// When `true`, [`modules::sanity`] panics if it observes an `Inf`.
#[cfg(not(feature = "check-inf"))]
pub const DENY_INF: bool = false;
