//! Serializable **network shapes**: everything about a stack *except* its
//! block.
//!
//! The builders next door ([`LayersBuilder`], [`LatentNetworkBuilder`],
//! [`VocabNetworkBuilder`]) carry the block config `C`. So they cannot be
//! `#[derive(Config)]` unless serde also handles that generic. A split of the
//! block leaves plain, block-*independent* structs that can:
//!
//! - [`NetworkShape`] is the whole stack: depth, layer schedule, residuals,
//!   the feed-forward, the init policy.
//! - [`LatentShape`] / [`VocabShape`] add only their own input and output maps
//!   to it.
//!
//! The serializable model config of a family is then the pair
//! `{ shape, block }`. `block` chooses the family, and no family restates
//! *anything* about the surrounding architecture. Every knob that the
//! `model_config()` of an example can turn is declared here, once. So one file
//! describes what any stack in any consumer crate does:
//!
//! ```text
//!   NetworkShape   depth, virtual layers, gradient horizon, residuals, class
//!                  latents, the feed-forward and its mask, untied norms, the
//!                  global init policy
//!   LatentShape    + input_size / output_size / final_norm / class tokens
//!   VocabShape     + vocab_size / vocab padding / tied LM head
//! ```
//!
//! A bidirectional stack has the same split: its config is a [`NetworkShape`]
//! and a [`BidiBlockConfig`].
//!
//! **One block config for each real layer.** A stack of real layers of two
//! block types holds one [`EitherBlockConfig`] for each real layer. Its config
//! is the pair `{ shape, blocks }`. The shape stays free of blocks, so one
//! shape serves a `{ shape, block }` config and a `{ shape, blocks }` config.
//! The methods that take
//! one config build each real layer from it. A method with the suffix `_of`
//! takes a list with one config for each real layer:
//!
//! | One config | One config for each real layer |
//! |---|---|
//! | [`NetworkShape::layers`] | [`NetworkShape::layers_of`] |
//! | [`NetworkShape::init`] | [`NetworkShape::init_of`] |
//! | [`NetworkShape::muon_plan`] | [`NetworkShape::muon_plan_of`] |
//! | [`LatentShape::build`], [`LatentShape::init`] | [`LatentShape::build_of`], [`LatentShape::init_of`] |
//! | [`VocabShape::build`], [`VocabShape::init`] | [`VocabShape::build_of`], [`VocabShape::init_of`] |
//!
//! The per-layer Muon plan scopes the specs of each real layer to the path
//! substring `real_layers.{i}.`. Two configs can give one path two column
//! layouts, and the scope gives each weight the spec of its own real layer.
//!
//! **The feed-forward mask.** [`NetworkShape::mlp_layers`] holds one flag for
//! each real layer. It selects the real layers that have the one feed-forward
//! [`NetworkShape::mlp`]. So each feed-forward of a stack has one width, and
//! one Muon spec fits each of them. `None` gives the feed-forward to each real
//! layer. [`NetworkShape::residual_branches`] counts the block and the
//! feed-forward of each virtual layer, and the init rescale reads it.
//!
//! [`EitherBlockConfig`]: crate::modules::EitherBlockConfig
//!
//! **The reference architecture.** The reference language models of the
//! recurrent families follow the macro design of Llama, with a recurrent
//! block in place of self-attention. So a faithful stack sets
//! [`NetworkShape::mlp`] (`GatedMlpConfig::from_hidden_ratio(d_model, 4)`) and
//! [`NetworkShape::init`] ([`InitPolicy`](crate::utils::InitPolicy), the reference
//! `initializer_range`). A stack of blocks with no feed-forward and the
//! per-module defaults of Burn is the ablation, not the default. The knobs
//! with no reference counterpart ([`NetworkShape::n_virtual_layers`],
//! [`NetworkShape::grad_horizon`],
//! [`Residuals::MultiGate`](crate::modules::Residuals)) buy depth or memory at
//! a parameter budget that the reference never has to work under. Each one is
//! off unless you ask for it.

use crate::modules::{
    Block, BlockConfig, GatedMlpConfig, LatentNetwork, LatentNetworkBuilder, LayerUntied, Layers,
    LayersBuilder, ResidualsConfig, VocabNetwork, VocabNetworkBuilder,
};
use crate::modules::layers::{
    assert_block_count, assert_mask_and_schedule_fit, block_of, real_layer_has_mlp, stack_real_idx,
};
use crate::utils::{ClassLatent, ClassToken, GradHorizon, InitPolicy, Schedule};
use burn::prelude::*;

// ===========================================================================
// NetworkShape
// ===========================================================================

/// The block-independent half of a network config: everything about the
/// *stack* rather than the block.
#[derive(Config, Debug)]
pub struct NetworkShape {
    /// Number of real layers.
    pub n_real_layers: usize,

    /// Optional layer schedule: run `n` virtual layers over the real layers,
    /// mapped by a [`Schedule`]. Depth at no parameter cost. The reference
    /// architectures do not do this.
    #[config(default = "None")]
    pub n_virtual_layers: Option<(usize, Schedule)>,

    /// The gradient horizon (for deep recursion): which virtual layers
    /// back-propagate. The others run on the inner backend. `None` ⇒ track the
    /// whole stack. See [`Layers::grad_horizon`].
    #[config(default = "None")]
    pub grad_horizon: Option<GradHorizon>,

    /// Stack-level class latents, spliced into the sequence before the first
    /// layer (width `d_model`).
    #[config(default = "Vec::new()")]
    pub class_latents: Vec<ClassLatent>,

    /// Suppress the first virtual layer's residual.
    #[config(default = false)]
    pub ignore_first_residual: bool,

    /// Suppress the last virtual layer's residual (the output is then the
    /// transform of the last layer alone).
    #[config(default = false)]
    pub ignore_last_residual: bool,

    /// Inter-layer residual scheme (plain additive vs Multi-Gate). The
    /// reference architectures are `Standard`.
    #[config(default = "ResidualsConfig::Standard")]
    pub residuals: ResidualsConfig,

    /// Optional per-layer SwiGLU feed-forward sub-block, with its own pre-norm
    /// and inner residual. `None` ⇒ each layer has only its block.
    ///
    /// Every reference language model of the recurrent families has one. The
    /// architecture is the macro design of Llama, with a recurrent block in
    /// place of self-attention. So a SwiGLU MLP of
    /// [`GatedMlpConfig::from_hidden_ratio`] width follows each block.
    #[config(default = "None")]
    pub mlp: Option<GatedMlpConfig>,

    /// The feed-forward mask: one flag for each real layer. Real layer `i`
    /// has the feed-forward [`Self::mlp`] when `mlp` is `Some` and this mask
    /// is `None` or `mlp_layers[i]` is `true`. A mask needs `mlp`. A JSON with
    /// no `mlp_layers` field loads as `None`.
    ///
    /// The mask keeps one feed-forward width in the stack. For example, a
    /// stack of two block types can give the feed-forward to the layers of
    /// one type only.
    #[config(default = "None")]
    pub mlp_layers: Option<Vec<bool>>,

    /// The parameters of the layer itself that it holds once per application
    /// of its real layer, not tied across them. The block config names those
    /// of the block. Only virtual layers give a real layer more than one
    /// application. See [`crate::utils::untied`].
    #[config(default = "Vec::new()")]
    pub untied: Vec<LayerUntied>,

    /// Optional post-build re-initialisation of the whole network (the
    /// reference `initializer_range` + residual rescale). `None` ⇒ keep the
    /// per-module defaults of Burn. See [`InitPolicy`].
    #[config(default = "None")]
    pub init: Option<InitPolicy>,
}

impl NetworkShape {
    /// Whether real layer `real` has the feed-forward (see
    /// [`Self::mlp_layers`]).
    fn has_mlp(&self, real: usize) -> bool {
        real_layer_has_mlp(self.mlp.is_some(), self.mlp_layers.as_deref(), real)
    }

    /// The number of residual branches of this stack: for each virtual layer,
    /// 1 for its block, plus 1 when its real layer has the feed-forward. An
    /// [`InitPolicy`] rescale counts over this number.
    ///
    /// # Panics
    /// If [`Self::mlp_layers`] or a [`Schedule::Custom`] vector does not fit
    /// the stack, with the messages of [`LayersBuilder::init`].
    pub fn residual_branches(&self) -> usize {
        assert_mask_and_schedule_fit(
            self.mlp.is_some(),
            self.mlp_layers.as_deref(),
            &self.n_virtual_layers,
            self.n_real_layers,
        );
        (0..self.n_applied_layers())
            .map(|i| stack_real_idx(&self.n_virtual_layers, self.n_real_layers, i))
            .map(|real| 1 + usize::from(self.has_mlp(real)))
            .sum()
    }

    /// The depth of the stack in *applied* layers: the virtual count when
    /// there is one, else the real count.
    pub fn n_applied_layers(&self) -> usize {
        self.n_virtual_layers
            .as_ref()
            .map(|(l, _)| *l)
            .unwrap_or(self.n_real_layers)
    }

    /// The [`InitPolicy`] to apply after the build, with its rescale resolved
    /// against the depth of this stack.
    pub fn init_policy(&self) -> Option<InitPolicy> {
        self.init
            .clone()
            .map(|init| {
                init.with_default_residual_depth(self.residual_branches())
            })
    }

    /// Apply [`Self::init_policy`] to a built module (a no-op when unset).
    pub fn apply_init<M: Module>(&self, module: M) -> M {
        match self.init_policy() {
            Some(init) => init.apply(module),
            None => module,
        }
    }

    /// `builder` with each knob of this shape.
    fn configure<C: BlockConfig>(&self, builder: LayersBuilder<C>) -> LayersBuilder<C> {
        LayersBuilder { n_real_layers: self.n_real_layers, ..builder }
            .with_n_virtual_layers(self.n_virtual_layers.clone())
            .with_grad_horizon(self.grad_horizon.clone())
            .with_residuals(self.residuals.clone())
            .with_ignore_first_residual(self.ignore_first_residual)
            .with_ignore_last_residual(self.ignore_last_residual)
            .with_class_latents(self.class_latents.clone())
            .with_mlp(self.mlp.clone())
            .with_mlp_layers(self.mlp_layers.clone())
            .with_untied(self.untied.clone())
    }

    /// The layer-stack builder for a given block config.
    pub fn layers<C: BlockConfig>(&self, block: C) -> LayersBuilder<C> {
        self.configure(LayersBuilder::new(self.n_real_layers, block))
    }

    /// The layer-stack builder with one block config for each real layer
    /// ([`LayersBuilder::per_layer`]). A list with one config builds each
    /// real layer. The build panics on a list of another length.
    pub fn layers_of<C: BlockConfig>(&self, blocks: Vec<C>) -> LayersBuilder<C> {
        self.configure(LayersBuilder::per_layer(blocks))
    }

    /// Allocate the bare layer stack on `device`, with the init policy applied.
    pub fn init<C: BlockConfig>(&self, block: C, device: &Device) -> Layers<C::Block> {
        self.apply_init_and_retie(self.layers(block).init(device))
    }

    /// [`Self::init`] with one block config for each real layer (see
    /// [`Self::layers_of`]).
    pub fn init_of<C: BlockConfig>(&self, blocks: Vec<C>, device: &Device) -> Layers<C::Block> {
        self.apply_init_and_retie(self.layers_of(blocks).init(device))
    }

    /// A built stack with the init policy applied and its untied copies tied
    /// again.
    fn apply_init_and_retie<M: Block>(&self, layers: Layers<M>) -> Layers<M> {
        self.retie(self.apply_init(layers))
    }

    /// Tie the untied copies of a stack back together after
    /// [`Self::apply_init`]. Its redraw of every 2-D `weight` would start each
    /// application from a draw of its own (see [`Layers::retie`]). A no-op
    /// without an init policy.
    pub fn retie<M: Block>(&self, layers: Layers<M>) -> Layers<M> {
        match self.init {
            Some(_) => layers.retie(),
            None => layers,
        }
    }

    /// The [`MuonPlan`](crate::optim::MuonPlan) for a stack of this shape at
    /// `block`: the fused projections of the block, plus those of the optional
    /// MLP.
    ///
    /// The I/O weights of a network (`in_proj`/`out_proj`, the embedding
    /// and LM head, class-marker tables) stay out on purpose (see
    /// [`crate::optim`]).
    #[cfg(feature = "optim")]
    pub fn muon_plan<C: BlockConfig>(&self, block: &C) -> crate::optim::MuonPlan {
        crate::optim::MuonPlan::new(block.muon_projections()).with_mlp(self.mlp.as_ref())
    }

    /// The [`MuonPlan`](crate::optim::MuonPlan) for a stack of this shape
    /// with one block config for each real layer (see [`Self::layers_of`]).
    ///
    /// The plan of real layer `i` holds the specs of its block config, and
    /// the specs of the feed-forward when real layer `i` has one. Each of its
    /// specs matches only under the path substring `real_layers.{i}.` (see
    /// [`ProjSpec::within`](crate::optim::ProjSpec::within)).
    ///
    /// The specs match path substrings. So two configs can give one path two
    /// column layouts, for example two block configs of different sizes, or
    /// an untied and a tied projection. The scope gives each weight the spec
    /// of its own real layer. `real_layers.1.` is not a substring of `real_layers.10.`.
    ///
    /// # Panics
    /// If `blocks` holds neither 1 config nor 1 config for each real layer.
    #[cfg(feature = "optim")]
    pub fn muon_plan_of<C: BlockConfig>(&self, blocks: &[C]) -> crate::optim::MuonPlan {
        use crate::optim::MuonPlan;
        assert_block_count(blocks.len(), self.n_real_layers);
        (0..self.n_real_layers)
            .map(|real| {
                let mlp = self.mlp.as_ref().filter(|_| self.has_mlp(real));
                MuonPlan::new(block_of(blocks, real).muon_projections())
                    .with_mlp(mlp)
                    .within(&format!("real_layers.{real}."))
            })
            .fold(MuonPlan::empty(), MuonPlan::extend)
    }
}

// ===========================================================================
// LatentShape
// ===========================================================================

/// The knobs that only a [`LatentNetwork`] has, on top of [`NetworkShape`].
#[derive(Config, Debug)]
pub struct LatentShape {
    /// Input feature width, fed to `in_proj`.
    pub input_size: usize,
    /// Output feature width, produced by `out_proj`.
    pub output_size: usize,
    /// The knobs of the stack.
    pub stack: NetworkShape,
    /// Insert a final RMSNorm before `out_proj`: the counterpart of the
    /// unconditional `norm_f` that a [`VocabNetwork`] puts before its LM head.
    #[config(default = false)]
    pub final_norm: bool,
    /// Network-level class tokens, spliced into the input before `in_proj`
    /// (width `input_size`, unlike the class latents of the stack).
    #[config(default = "Vec::new()")]
    pub class_tokens: Vec<ClassToken>,
}

impl LatentShape {
    /// The builder for this shape around a given block config.
    pub fn build<C: BlockConfig>(&self, block: C) -> LatentNetworkBuilder<C> {
        self.build_with(self.stack.layers(block))
    }

    /// [`Self::build`] with one block config for each real layer (see
    /// [`NetworkShape::layers_of`]).
    pub fn build_of<C: BlockConfig>(&self, blocks: Vec<C>) -> LatentNetworkBuilder<C> {
        self.build_with(self.stack.layers_of(blocks))
    }

    /// The network builder for this shape around the stack builder `layers`.
    fn build_with<C: BlockConfig>(&self, layers: LayersBuilder<C>) -> LatentNetworkBuilder<C> {
        LatentNetworkBuilder {
            input_size: self.input_size,
            layers,
            output_size: self.output_size,
            final_norm: self.final_norm,
            class_tokens: self.class_tokens.clone(),
        }
    }

    /// Allocate the network on `device`, with the init policy of the stack
    /// applied.
    pub fn init<C: BlockConfig>(&self, block: C, device: &Device) -> LatentNetwork<C::Block> {
        self.apply_init_and_retie(self.build(block).init(device))
    }

    /// [`Self::init`] with one block config for each real layer (see
    /// [`NetworkShape::layers_of`]).
    pub fn init_of<C: BlockConfig>(&self, blocks: Vec<C>, device: &Device) -> LatentNetwork<C::Block> {
        self.apply_init_and_retie(self.build_of(blocks).init(device))
    }

    /// A built network with the init policy of the stack applied, and the
    /// untied copies of its stack tied again.
    fn apply_init_and_retie<M: Block>(&self, net: LatentNetwork<M>) -> LatentNetwork<M> {
        let mut net = self.stack.apply_init(net);
        net.layers = self.stack.retie(net.layers);
        net
    }
}

// ===========================================================================
// VocabShape
// ===========================================================================

/// The knobs that only a [`VocabNetwork`] has, on top of [`NetworkShape`].
#[derive(Config, Debug)]
pub struct VocabShape {
    /// Unpadded vocabulary size.
    pub vocab_size: usize,
    /// The knobs of the stack.
    pub stack: NetworkShape,
    /// Round `vocab_size` up to a multiple of this (1 disables rounding).
    #[config(default = 1)]
    pub pad_vocab_size_multiple: usize,
    /// Tie the LM head to the (transposed) embedding weights.
    #[config(default = true)]
    pub missing_lm_head: bool,
}

impl VocabShape {
    /// The builder for this shape around a given block config.
    pub fn build<C: BlockConfig>(&self, block: C) -> VocabNetworkBuilder<C> {
        self.build_with(self.stack.layers(block))
    }

    /// [`Self::build`] with one block config for each real layer (see
    /// [`NetworkShape::layers_of`]).
    pub fn build_of<C: BlockConfig>(&self, blocks: Vec<C>) -> VocabNetworkBuilder<C> {
        self.build_with(self.stack.layers_of(blocks))
    }

    /// The network builder for this shape around the stack builder `layers`.
    fn build_with<C: BlockConfig>(&self, layers: LayersBuilder<C>) -> VocabNetworkBuilder<C> {
        VocabNetworkBuilder {
            vocab_size: self.vocab_size,
            pad_vocab_size_multiple: self.pad_vocab_size_multiple,
            layers,
            missing_lm_head: self.missing_lm_head,
        }
    }

    /// Allocate the model on `device`, with the init policy of the stack
    /// applied.
    pub fn init<C: BlockConfig>(&self, block: C, device: &Device) -> VocabNetwork<C::Block> {
        self.apply_init_and_retie(self.build(block).init(device))
    }

    /// [`Self::init`] with one block config for each real layer (see
    /// [`NetworkShape::layers_of`]).
    pub fn init_of<C: BlockConfig>(&self, blocks: Vec<C>, device: &Device) -> VocabNetwork<C::Block> {
        self.apply_init_and_retie(self.build_of(blocks).init(device))
    }

    /// A built network with the init policy of the stack applied, and the
    /// untied copies of its stack tied again.
    fn apply_init_and_retie<M: Block>(&self, net: VocabNetwork<M>) -> VocabNetwork<M> {
        let mut net = self.stack.apply_init(net);
        net.layers = self.stack.retie(net.layers);
        net
    }
}
