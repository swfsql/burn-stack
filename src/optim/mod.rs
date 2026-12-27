//! The Muon plan: which weights Muon updates, and how the fused projections
//! split into sub-projections before Muon sees them. (Also [`sgd`]: the plain
//! SGD that a captured training step can replay.)
//!
//! [Muon](burn::optim::Muon) replaces the momentum update of a 2-D weight with
//! the nearest orthogonal matrix (Newton–Schulz). That makes sense only for a
//! parameter that *is* one linear map. This excludes three things in this
//! crate:
//!
//! 1. **Rank ≠ 2.** The `Muon::step` of Burn asserts `D == 2`. So biases, norm
//!    gains, the per-head scalars of a block, a depthwise conv weight, and
//!    every 3-D tensor must stay on the fallback optimizer. Muon panics on
//!    them. This is why the plan built here is an **allowlist**: only the
//!    weights that a [`ProjSpec`] names move off the fallback (AdamW or plain
//!    SGD, [`FallbackConfig`]).
//! 2. **I/O weights.** The token embedding, the LM head, the input and output
//!    projections of `LatentNetwork` and the class marker tables are rank 2.
//!    But they are I/O weights: lookup and readout tables at the input or the
//!    output of a network. The usual Muon recipe keeps them on AdamW. The plan
//!    never lists them.
//! 3. **Fused projections.** Every family concatenates several independent
//!    maps into one `Linear` (`in_proj` most of all). To orthogonalise that
//!    concatenation ties together maps that share nothing but an allocation.
//!    So the plan holds the column seams, and [`Segmented`] applies Muon **to
//!    each sub-projection**. The model does not change: the forward pass keeps
//!    its single fused GEMM.
//!
//! Within a fused projection, one more distinction applies. The
//! sub-projections that emit *per-head scalars* (a step size, a decay rate)
//! are gains, not feature maps. They stay on the fallback optimizer
//! ([`SubProjection::adamw`]).
//!
//! ## Why 3-D tensors are never "stacked matrices"
//!
//! A `[heads, r, dim]` tensor looks like a stack of matrices that a
//! stack-aware Muon could take one slice at a time. In practice, it almost
//! never is one. The shapes at rank 3 in a block are per-head *diagonals*, a
//! bias, an initial condition, or a depthwise filter. A per-head diagonal is
//! a learnable gain vector, broadcast over the output of a projection. To
//! orthogonalise any of these shapes would constrain a set of gains, not a
//! linear map.
//!
//! The part of a block that really is an R-fold matrix expansion lives in a
//! fused 2-D projection. A sub-projection of a [`ProjSpec`] reaches it. So the
//! rule stays simple: rank 2, named explicitly, or the fallback.
//!
//! So the seams of a [`ProjSpec`] are **per named sub-projection**, not per
//! head or group. These are the same seams as the `split_into` of the
//! forward. They also follow the usual Muon convention: the `W_q` of a
//! transformer goes to Muon with all heads fused. A caller who wants to test
//! a finer split can give [`ProjSpec::block`] more sub-projections.
//!
//! ## Usage
//!
//! ```ignore
//! let plan = model_config.muon_plan();
//! let mut optim = plan.build(&FallbackConfig::AdamW(adamw_config), &muon_config);
//! // ... then the usual `optim.step(lr, model, grads)`.
//! ```
//!
//! ## Learning rate
//!
//! Muon and its fallback share the one learning rate of the `optim.step`
//! call. [`AdjustLrFn::MatchRmsAdamW`] rescales the update of Muon, so that
//! its per-element RMS is `0.2·lr` (the range of AdamW). So an LR schedule
//! tuned for AdamW works unchanged. [`muon_config`] returns this. The default
//! [`AdjustLrFn::Original`] instead expects a Muon-specific (typically much
//! larger) LR.

/// [`MuonPlan::describe`]: the optimizer of each parameter, to check a plan
/// against a real model.
pub mod report;
/// [`Segmented`]: one optimizer for each sub-projection of a fused projection.
pub mod segmented;
/// [`SgdConfig`]: plain SGD, the optimizer that a captured training step can
/// replay.
pub mod sgd;
/// [`ProjSpec`]: the sub-projections of a fused projection.
pub mod spec;

pub use segmented::{Segmented, SegmentedState, SubProjectionState};
pub use sgd::SgdConfig;
pub use spec::{BLOCK_CONTAINERS, ProjScope, ProjSpec, SubProjection};

use burn::grad_clipping::GradientClipping;
use burn::optim::{AdamW, AdamWConfig, AdjustLrFn, ModuleOptimizer, MuonConfig, Sgd};
use burn::prelude::*;

/// The Muon defaults that this crate recommends: the `MatchRmsAdamW` LR
/// adjustment, so Muon and AdamW can share one learning rate and one weight
/// decay.
///
/// `weight_decay` should be that of the AdamW config (Muon applies it after
/// orthogonalisation, with the *unadjusted* LR).
pub fn muon_config(weight_decay: f32) -> MuonConfig {
    MuonConfig::new()
        .with_adjust_lr_fn(AdjustLrFn::MatchRmsAdamW)
        .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(weight_decay)))
}

/// The optimizer of every parameter that Muon does not own (or of every
/// parameter, when there is no Muon).
#[derive(Config, Debug)]
pub enum FallbackConfig {
    /// AdamW.
    AdamW(AdamWConfig),
    /// Plain SGD, the one optimizer that a captured training step replays.
    Sgd(SgdConfig),
}

impl FallbackConfig {
    /// The whole-module optimizer, gradient clipping included.
    pub fn init(&self) -> ModuleOptimizer {
        match self {
            Self::AdamW(adamw) => adamw.init(),
            Self::Sgd(sgd) => sgd.init(),
        }
    }

    /// The bare optimizer, for one sub-projection of a [`Segmented`].
    pub fn build(&self) -> Fallback {
        match self {
            Self::AdamW(adamw) => Fallback::AdamW(adamw.build()),
            Self::Sgd(sgd) => Fallback::Sgd(sgd.build()),
        }
    }
}

impl From<AdamWConfig> for FallbackConfig {
    fn from(adamw: AdamWConfig) -> Self {
        Self::AdamW(adamw)
    }
}

impl From<SgdConfig> for FallbackConfig {
    fn from(sgd: SgdConfig) -> Self {
        Self::Sgd(sgd)
    }
}

/// A built [`FallbackConfig`].
#[derive(Clone)]
pub enum Fallback {
    /// AdamW.
    AdamW(AdamW),
    /// Plain SGD: stateless (no momentum).
    Sgd(Sgd),
}

impl From<AdamW> for Fallback {
    fn from(adamw: AdamW) -> Self {
        Self::AdamW(adamw)
    }
}

impl From<Sgd> for Fallback {
    fn from(sgd: Sgd) -> Self {
        Self::Sgd(sgd)
    }
}

/// Which weights Muon owns in a model, and the sub-projections of each fused
/// projection.
///
/// It holds the specs of a *block* config
/// ([`BlockConfig::muon_projections`]). The specs of a bidirectional block
/// also hold its `CatLinear` output merge
/// ([`BidiBlockConfig`](crate::modules::BidiBlockConfig)). The `muon_plan` of
/// a shape also adds the specs of the shape: the feed-forward
/// ([`NetworkShape::muon_plan`], through [`Self::with_mlp`]). The specs match
/// as path substrings, so the plan is independent of the network topology.
/// They cover a plain stack, a virtual-layer stack, and a bidirectional stack
/// alike. A stack with one block config for each real layer scopes the specs
/// of each real layer to that layer ([`NetworkShape::muon_plan_of`], through
/// [`Self::within`]).
///
/// [`BlockConfig::muon_projections`]: crate::modules::BlockConfig::muon_projections
/// [`NetworkShape::muon_plan`]: crate::modules::NetworkShape::muon_plan
/// [`NetworkShape::muon_plan_of`]: crate::modules::NetworkShape::muon_plan_of
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MuonPlan {
    /// The fused projections (and the plain weights) that Muon can update.
    pub specs: Vec<ProjSpec>,
}

impl MuonPlan {
    /// An empty plan: everything stays on the fallback optimizer.
    pub fn empty() -> Self {
        Self::default()
    }

    /// A plan over the given specs.
    pub fn new(specs: Vec<ProjSpec>) -> Self {
        Self { specs }
    }

    /// Append the specs of another plan.
    pub fn extend(mut self, other: Self) -> Self {
        self.specs.extend(other.specs);
        self
    }

    /// Add the [`GatedMlp`](crate::modules::GatedMlp) weights of the optional
    /// feed-forward sub-block of a layer.
    pub fn with_mlp(self, mlp: Option<&crate::modules::GatedMlpConfig>) -> Self {
        match mlp {
            None => self,
            Some(mlp) => {
                let hidden = mlp.hidden();
                self.extend(Self::new(vec![
                    // fc1 fuses the SwiGLU value and gate halves.
                    ProjSpec::path(
                        "mlp.fc1.weight",
                        vec![
                            SubProjection::muon("value", hidden),
                            SubProjection::muon("gate", hidden),
                        ],
                    ),
                    ProjSpec::path_whole("mlp.fc2.weight", mlp.d_model),
                ]))
            }
        }
    }

    /// Every spec of this plan, matched only under the path substring `scope`
    /// (see [`ProjSpec::within`]). A model with stacks of different widths
    /// builds one plan per stack, scopes each one to its stack, and joins them
    /// with [`Self::extend`].
    pub fn within(mut self, scope: &str) -> Self {
        self.specs = self.specs.into_iter().map(|spec| spec.within(scope)).collect();
        self
    }

    /// Remove every sub-projection named `name` from the ownership of Muon (it
    /// goes to the fallback optimizer). So a caller can opt out a
    /// sub-projection without a rebuild of the plan.
    pub fn without_sub_projection(mut self, name: &str) -> Self {
        for spec in &mut self.specs {
            for sub_projection in &mut spec.sub_projections {
                if sub_projection.name == name {
                    sub_projection.muon = false;
                }
            }
        }
        self
    }

    /// Assemble the [`ModuleOptimizer`]: the fallback everywhere, Muon on the
    /// planned weights.
    ///
    /// The group of the fallback must match everything. So any parameter that
    /// the plan does not name keeps it, every 1-D and 3-D tensor included.
    /// Every sub-projection that Muon does not own also keeps it. The gradient
    /// clipping of the fallback applies to every group.
    pub fn build(&self, fallback: &FallbackConfig, muon: &MuonConfig) -> ModuleOptimizer {
        let mut optim = fallback.init();
        let clipping: Option<GradientClipping> = optim.grad_clipping().cloned();

        for spec in &self.specs {
            if !spec.has_muon() {
                continue;
            }
            let group = spec.param_group();
            optim = if spec.is_whole_muon() {
                // Unfused: stock Muon, stock state.
                optim.with_group(group, muon.build(), clipping.clone())
            } else {
                optim.with_group(
                    group,
                    Segmented::new(spec, muon.build(), fallback.build(), 1),
                    clipping.clone(),
                )
            };
        }

        optim
    }
}
