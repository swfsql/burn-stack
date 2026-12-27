//! The serializable shapes of an H-Net: everything except the block configs.
//!
//! As for the other networks of this crate (see [`crate::modules::shape`]),
//! the model config of a consumer is a shape plus its block configs. Each
//! layer stack (the encoder and optional decoder of each stage, and the main
//! stack) has its own [`NetworkShape`](crate::modules::NetworkShape). Either
//! every stage has a decoder or none does. The config has one of two forms:
//!
//! - `{ shape: HNetShape, stage_blocks: Vec<CE>, main_block: CM }`: one block
//!   config for each stage. It builds each real layer of the encoder and of
//!   the optional decoder of that stage ([`HNetShape::init`]).
//! - `{ shape: HNetShape, stage_blocks: Vec<HNetStageBlocks<CE>>,
//!   main_blocks: Vec<CM> }`: one list of block configs for each stack
//!   ([`HNetShape::init_of`]). A list holds one config for each real layer of
//!   its stack, or one config for all of them. So one stack can hold real
//!   layers of two block types, for example through an
//!   [`EitherBlockConfig`](crate::modules::EitherBlockConfig).
//!
//! **The widths.** The `d_model` of the encoder configs of stage `s` sets the
//! width of that stage. The decoder configs of the stage must give the same
//! `d_model`. The `d_model` of the main configs sets the width of the main
//! stack. The configs of one stack must give one `d_model`. The widths must
//! not decrease inward.
//!
//! **The init.** Each stack takes the
//! [`InitPolicy`](crate::utils::InitPolicy) of its own shape. Its
//! residual rescale counts the residual branches of every stack from the
//! outermost encoder down to that stack, as the reference does. Stage `s`
//! counts the encoders and present decoders of stages `0..=s`. The main stack
//! counts those and its own.
//!
//! The router (`Cosine` identity, `Predictor` zero) keeps its own init. The
//! initial smooth vectors, the dechunking residual and the width vectors also
//! start at zero.

use crate::modules::hnet::{
    ChunkCap, DownsampleGrad, HNet, HNetMain, HNetStage, HNetVocabNetwork, Router, RouterKind,
    RoutingMode,
};
use crate::modules::network::padded_vocab;
use crate::modules::{ActivationBias, BlockConfig, Layers, NetworkShape, RmsNormConfig};
use crate::utils::InitPolicy;
use crate::utils::class::init_class_emb;
use burn::config::Config;
use burn::module::Param;
use burn::nn::{EmbeddingConfig, LinearConfig};
use burn::prelude::*;

/// The block configs of the stacks of one stage, for
/// [`HNetShape::init_of`]: one list for the encoder, and one for the optional
/// decoder.
///
/// Each list holds one config for each real layer of its stack, or one
/// config for all the real layers of its stack
/// ([`NetworkShape::layers_of`]).
///
/// The `#[derive(Config)]` of Burn 0.22.1 takes no generics. So this struct
/// derives the serde traits, and this file writes the empty [`Config`] impl
/// and [`Display`](core::fmt::Display) by hand, as for
/// [`EitherBlockConfig`](crate::modules::EitherBlockConfig). The derive
/// writes no `new` for a generic struct, so this type has none. A JSON with
/// no `decoder` field loads as `None`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HNetStageBlocks<C> {
    /// The block configs of the encoder.
    pub encoder: Vec<C>,
    /// The block configs of the decoder. `None` for a decoder-less stage.
    pub decoder: Option<Vec<C>>,
}

// The part of `#[derive(Config)]`, written by hand (see `HNetStageBlocks`).
impl<C: BlockConfig> Config for HNetStageBlocks<C> {}

// The part of `#[derive(Config)]`, written by hand (see `HNetStageBlocks`).
impl<C: BlockConfig> core::fmt::Display for HNetStageBlocks<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&burn::config::config_to_json(self))
    }
}

impl<C: Clone> HNetStageBlocks<C> {
    /// One config for each real layer of the encoder, and of the decoder
    /// when `has_decoder` is `true`.
    pub fn uniform(block: C, has_decoder: bool) -> Self {
        Self { decoder: has_decoder.then(|| vec![block.clone()]), encoder: vec![block] }
    }
}

impl<C> HNetStageBlocks<C> {
    /// The lists of this stage, borrowed.
    fn lists(&self) -> StageLists<'_, C> {
        StageLists { encoder: &self.encoder, decoder: self.decoder.as_deref() }
    }
}

/// The block configs of the stacks of one stage, borrowed. So
/// [`HNetShape::muon_plan`] gives one config to each stack with no clone.
struct StageLists<'a, C> {
    /// The block configs of the encoder.
    encoder: &'a [C],
    /// The block configs of the decoder, if the stage has a decoder.
    decoder: Option<&'a [C]>,
}

/// The stacks and routing settings of one stage.
#[derive(Config, Debug)]
pub struct HNetStageShape {
    /// The encoder stack.
    pub encoder: NetworkShape,
    /// The optional decoder stack (`None` for a decoder-less stage).
    pub decoder: Option<NetworkShape>,
    /// Paired routing mode ([`RoutingMode::Start`] default, or
    /// [`RoutingMode::End`]).
    #[config(default = "RoutingMode::Start")]
    pub routing_mode: RoutingMode,
    /// Which router computes `pₜ` ([`RouterKind::Cosine`] default, or
    /// [`RouterKind::Predictor`]). `Predictor` requires [`RoutingMode::End`].
    #[config(default = "RouterKind::Cosine")]
    pub router_kind: RouterKind,
    /// Use a learnable zero-initialized vector as the fresh-row initial smooth
    /// carry `z̄₀` instead of a constant zero vector.
    #[config(default = false)]
    pub learnable_init_smooth: bool,
    /// Force `p = 1.0` at the last real (non-padded) position of each
    /// non-empty row in a finite `forward` or `forward_main`.
    #[config(default = false)]
    pub force_last: bool,
    /// Downsampler gradient path on a decoder-less stage
    /// ([`DownsampleGrad::None`] default). Must be [`DownsampleGrad::None`]
    /// when `decoder` is `Some`.
    #[config(default = "DownsampleGrad::None")]
    pub downsample_grad: DownsampleGrad,
    /// Enable an MGR-inspired input-dependent dechunk gate (`d → 2`, zero at
    /// init so `2·σ(0) = 1.0`) scaling `(up, residual)` before combining.
    #[config(default = false)]
    pub gated_dechunk: bool,
    /// Optional default cap on the kept positions per row in `forward` and
    /// `forward_main` ([`ChunkCap`]).
    #[config(default = "None")]
    pub chunk_cap: Option<ChunkCap>,
    /// Optional post-activation bias correction for MLP routers
    /// ([`RouterKind::MlpPredictor`] and [`RouterKind::DeltaMlp`]).
    #[config(default = "None")]
    pub router_activation_bias: Option<ActivationBias>,
}

impl HNetStageShape {
    /// Build a two-stack stage with both an encoder and a decoder.
    pub fn with_stacks(encoder: NetworkShape, decoder: NetworkShape) -> Self {
        Self::new(encoder).with_decoder(Some(decoder))
    }
}

/// The block-independent half of an [`HNet`] config.
#[derive(Config, Debug)]
pub struct HNetShape {
    /// The stages, outermost first. Empty ⇒ the main stack alone.
    pub stages: Vec<HNetStageShape>,
    /// The main stack.
    pub main: NetworkShape,
    /// See [`HNet::chunk_multiple`].
    #[config(default = 1)]
    pub chunk_multiple: usize,
    /// See [`HNet::smooth_scan_block`].
    #[config(default = 64)]
    pub smooth_scan_block: usize,
    /// Use zero-initialized residual width projections (`up_proj` / `down_proj`)
    /// instead of static `pad_dimension` + channel truncation when an inner
    /// stack is wider than its outer stage.
    #[config(default = false)]
    pub width_proj: bool,
}

/// The residual branches of a stack (for the init rescale).
fn branches(shape: &NetworkShape) -> usize {
    shape.residual_branches()
}

/// The width of one stack of an H-Net: the `d_model` of its block configs.
/// `what` names the stack in each panic message.
///
/// # Panics
/// - If `blocks` is empty.
/// - If `blocks` holds neither 1 config nor 1 config for each real layer.
/// - If two configs give different `d_model` values.
fn stack_width<C: BlockConfig>(shape: &NetworkShape, blocks: &[C], what: &str) -> usize {
    let n_real_layers = shape.n_real_layers;
    let Some(first) = blocks.first() else {
        panic!(
            "the {what} of the H-Net has no block config. \
             Give 1 block config, or 1 block config for each of its {n_real_layers} real layers.",
        );
    };
    assert!(
        blocks.len() == 1 || blocks.len() == n_real_layers,
        "the {what} of the H-Net has {n_real_layers} real layers, but {} block configs. \
         Give 1 block config, or 1 block config for each real layer.",
        blocks.len(),
    );
    let d_model = first.d_model();
    for (real, block) in blocks.iter().enumerate().skip(1) {
        let other = block.d_model();
        assert_eq!(
            other, d_model,
            "in the {what} of the H-Net, real layer 0 has d_model {d_model}, but real layer {real} \
             has d_model {other}. Each block config of a stack must give the same d_model.",
        );
    }
    d_model
}

/// Build one stack of an H-Net from its block configs (see
/// [`NetworkShape::layers_of`]), with its init policy over `depth` residual
/// branches.
fn init_stack<C: BlockConfig + Clone>(
    shape: &NetworkShape,
    blocks: &[C],
    depth: usize,
    what: &str,
    device: &Device,
) -> Layers<C::Block> {
    assert!(
        shape.class_latents.is_empty(),
        "the {what} of an H-Net takes no class latents: they would move the positions that the chunks point at"
    );
    let layers = shape.layers_of(blocks.to_vec()).init(device);
    match &shape.init {
        Some(init) => shape.retie(init.clone().with_default_residual_depth(depth).apply(layers)),
        None => layers,
    }
}

impl HNetShape {
    /// The init depth of each stack: `(per stage, main)`. See the module
    /// header.
    pub fn residual_depths(&self) -> (Vec<usize>, usize) {
        let mut depth = 0;
        let stages = self
            .stages
            .iter()
            .map(|stage| {
                depth += branches(&stage.encoder) + stage.decoder.as_ref().map_or(0, branches);
                depth
            })
            .collect();
        (stages, depth + branches(&self.main))
    }

    /// Allocate and initialise the H-Net on `device`. `stage_blocks` holds one
    /// block config per stage (outermost first). It builds each real layer of
    /// the encoder and of the optional decoder of its stage. `main_block`
    /// builds each real layer of the main stack. The widths must not decrease
    /// inward. See [`Self::init_of`] for one list of configs for each stack.
    pub fn init<CE: BlockConfig + Clone, CM: BlockConfig + Clone>(
        &self,
        stage_blocks: &[CE],
        main_block: &CM,
        device: &Device,
    ) -> HNet<CE::Block, CM::Block> {
        self.init_of(&self.uniform_blocks(stage_blocks), std::slice::from_ref(main_block), device)
    }

    /// One [`HNetStageBlocks::uniform`] for each stage: the block config of
    /// the stage for each real layer of its stacks.
    fn uniform_blocks<C: Clone>(&self, stage_blocks: &[C]) -> Vec<HNetStageBlocks<C>> {
        self.assert_one_block_per_stage(stage_blocks.len());
        self.stages
            .iter()
            .zip(stage_blocks)
            .map(|(stage, block)| HNetStageBlocks::uniform(block.clone(), stage.decoder.is_some()))
            .collect()
    }

    /// Panic unless the H-Net has `n_blocks` stages.
    fn assert_one_block_per_stage(&self, n_blocks: usize) {
        assert_eq!(
            n_blocks,
            self.stages.len(),
            "one block config per stage: the H-Net has {} stages, but {n_blocks} block configs",
            self.stages.len(),
        );
    }

    /// Check the block config lists against the stacks, and give the width
    /// of each stage and that of the main stack (see the module header). Each
    /// panic message names the stage or the stack.
    fn check_lists<CE: BlockConfig, CM: BlockConfig>(
        &self,
        stage_lists: &[StageLists<'_, CE>],
        main_blocks: &[CM],
    ) -> (Vec<usize>, usize) {
        assert_eq!(
            stage_lists.len(),
            self.stages.len(),
            "one `HNetStageBlocks` per stage: the H-Net has {} stages, but {} `HNetStageBlocks`",
            self.stages.len(),
            stage_lists.len(),
        );
        let widths = self
            .stages
            .iter()
            .zip(stage_lists)
            .enumerate()
            .map(|(s, (shape, lists))| {
                let d = stack_width(&shape.encoder, lists.encoder, &format!("encoder of stage {s}"));
                match (&shape.decoder, lists.decoder) {
                    (Some(decoder), Some(blocks)) => {
                        let d_decoder = stack_width(decoder, blocks, &format!("decoder of stage {s}"));
                        assert_eq!(
                            d_decoder, d,
                            "stage {s}: the decoder block configs give d_model {d_decoder}, but the \
                             encoder block configs give d_model {d}. The decoder of a stage has the \
                             width of its encoder.",
                        );
                    }
                    (Some(_), None) => panic!(
                        "stage {s} has a decoder shape, but its `HNetStageBlocks` has no decoder list. \
                         Give a decoder list, or remove the decoder shape.",
                    ),
                    (None, Some(blocks)) => panic!(
                        "stage {s} has no decoder shape, but its `HNetStageBlocks` has a decoder list \
                         of {} block configs. Set the decoder list to None, or add a decoder shape.",
                        blocks.len(),
                    ),
                    (None, None) => {}
                }
                d
            })
            .collect();
        (widths, stack_width(&self.main, main_blocks, "main stack"))
    }

    /// Allocate and initialise the H-Net on `device`, with one list of block
    /// configs for each stack. `stage_blocks` holds one [`HNetStageBlocks`]
    /// per stage (outermost first). `main_blocks` builds the main stack. Each
    /// list holds one config for each real layer of its stack, or one config
    /// for all of them ([`NetworkShape::layers_of`]). The module header gives
    /// the widths.
    ///
    /// # Panics
    /// - If `stage_blocks` does not hold one [`HNetStageBlocks`] per stage.
    /// - If the decoder list of a stage is `Some` and the stage has no
    ///   decoder shape, or the reverse.
    /// - If a list is empty, or holds neither 1 config nor 1 config for each
    ///   real layer of its stack.
    /// - If the configs of one stack give different `d_model` values, or the
    ///   decoder configs of a stage give another `d_model` than its encoder
    ///   configs.
    /// - On each check of [`Self::init`]: the decoder of each stage, the
    ///   router settings, the widths, and the class latents of each stack.
    pub fn init_of<CE: BlockConfig + Clone, CM: BlockConfig + Clone>(
        &self,
        stage_blocks: &[HNetStageBlocks<CE>],
        main_blocks: &[CM],
        device: &Device,
    ) -> HNet<CE::Block, CM::Block> {
        if let Some(first) = self.stages.first() {
            let has_decoder = first.decoder.is_some();
            assert!(
                self.stages.iter().all(|s| s.decoder.is_some() == has_decoder),
                "all H-Net stages must either have a decoder or omit it",
            );
        }
        let stage_lists: Vec<_> = stage_blocks.iter().map(HNetStageBlocks::lists).collect();
        let (widths, main_width) = self.check_lists(&stage_lists, main_blocks);
        let (depths, main_depth) = self.residual_depths();
        let zero_linear = |in_dim: usize, out_dim: usize, with_bias: bool| {
            let mut linear = LinearConfig::new(in_dim, out_dim).with_bias(with_bias).init(device);
            linear.weight = linear.weight.map(|w| w.zeros_like().set_require_grad(w.is_require_grad()));
            linear.bias = linear
                .bias
                .map(|b| b.map(|t| t.zeros_like().set_require_grad(t.is_require_grad())));
            linear
        };
        let width_transition = |d_in: Option<usize>, d: usize| {
            let Some(d_in) = d_in else {
                return (None, None, None);
            };
            assert!(d >= d_in, "the H-Net widths must not decrease inward: {d_in} → {d}");
            if d == d_in {
                return (None, None, None);
            }
            let extra = d - d_in;
            if self.width_proj {
                (None, Some(zero_linear(d_in, extra, true)), Some(zero_linear(extra, d_in, false)))
            } else {
                (Some(Param::from_tensor(Tensor::zeros([extra], device))), None, None)
            }
        };
        let mut d_in = None;
        let stages = self
            .stages
            .iter()
            .zip(stage_blocks)
            .zip(widths.into_iter().zip(depths))
            .enumerate()
            .map(|(s, ((shape, blocks), (d, depth)))| {
                let needs_end = matches!(
                    shape.router_kind,
                    RouterKind::Predictor | RouterKind::LinearPredictor | RouterKind::MlpPredictor
                );
                assert!(
                    !needs_end || shape.routing_mode == RoutingMode::End,
                    "stage {s}: {:?} requires RoutingMode::End",
                    shape.router_kind,
                );
                assert!(
                    shape.decoder.is_none() || shape.downsample_grad == DownsampleGrad::None,
                    "stage {s}: non-None DownsampleGrad requires a decoder-less stage",
                );
                if let Some(cap) = shape.chunk_cap {
                    cap.validate();
                }
                let (pad_dimension, up_proj, down_proj) = width_transition(d_in, d);
                let (residual_proj, dechunk_gate, decoder, decoder_norm) =
                    match (&shape.decoder, blocks.decoder.as_deref()) {
                        (Some(dec_shape), Some(dec_blocks)) => (
                            Some(zero_linear(d, d, true)),
                            shape.gated_dechunk.then(|| zero_linear(d, 2, true)),
                            Some(init_stack(dec_shape, dec_blocks, depth, &format!("decoder of stage {s}"), device)),
                            Some(RmsNormConfig::new(d).init(device)),
                        ),
                        // `check_lists` refuses a decoder list without a decoder
                        // shape, and the reverse.
                        _ => (None, None, None, None),
                    };
                let stage = HNetStage {
                    pad_dimension,
                    up_proj,
                    down_proj,
                    encoder: init_stack(&shape.encoder, &blocks.encoder, depth, &format!("encoder of stage {s}"), device),
                    encoder_norm: RmsNormConfig::new(d).init(device),
                    router: Router::init(shape.router_kind, d, device)
                        .with_activation_bias(shape.router_activation_bias),
                    routing_mode: shape.routing_mode,
                    force_last: shape.force_last,
                    downsample_grad: shape.downsample_grad,
                    chunk_cap: shape.chunk_cap,
                    init_smooth: shape
                        .learnable_init_smooth
                        .then(|| Param::from_tensor(Tensor::zeros([d], device))),
                    residual_proj,
                    dechunk_gate,
                    decoder,
                    decoder_norm,
                };
                d_in = Some(d);
                stage
            })
            .collect();
        let (main_pad, main_up, main_down) = width_transition(d_in, main_width);
        HNet {
            stages,
            main: HNetMain {
                pad_dimension: main_pad,
                up_proj: main_up,
                down_proj: main_down,
                layers: init_stack(&self.main, main_blocks, main_depth, "main stack", device),
                norm: RmsNormConfig::new(main_width).init(device),
            },
            chunk_multiple: self.chunk_multiple,
            smooth_scan_block: self.smooth_scan_block,
            force_keep_all: false,
        }
    }

    /// The [`MuonPlan`](crate::optim::MuonPlan) of the H-Net: the plan of each
    /// stack at its own block config, scoped to that stack
    /// ([`MuonPlan::within`](crate::optim::MuonPlan::within)). The router, the
    /// initial smooth vector, the residual of the dechunking and the width
    /// vectors stay on the fallback optimizer.
    #[cfg(feature = "optim")]
    pub fn muon_plan<CE: BlockConfig, CM: BlockConfig>(
        &self,
        stage_blocks: &[CE],
        main_block: &CM,
    ) -> crate::optim::MuonPlan {
        self.assert_one_block_per_stage(stage_blocks.len());
        // `CE` need not be `Clone`. So each stack borrows the one config of its
        // stage, in place of a clone in an `HNetStageBlocks`.
        let stage_lists: Vec<_> = self
            .stages
            .iter()
            .zip(stage_blocks)
            .map(|(stage, block)| StageLists {
                encoder: std::slice::from_ref(block),
                decoder: stage.decoder.is_some().then_some(std::slice::from_ref(block)),
            })
            .collect();
        self.muon_plan_of_lists(&stage_lists, std::slice::from_ref(main_block))
    }

    /// The [`MuonPlan`](crate::optim::MuonPlan) of the H-Net with one list of
    /// block configs for each stack (see [`Self::init_of`]). Each stack takes
    /// [`NetworkShape::muon_plan_of`] of its list, scoped to that stack as in
    /// [`Self::muon_plan`]. So the specs of real layer `i` of a stack match
    /// only that real layer.
    ///
    /// # Panics
    /// On each check of the lists in [`Self::init_of`].
    #[cfg(feature = "optim")]
    pub fn muon_plan_of<CE: BlockConfig, CM: BlockConfig>(
        &self,
        stage_blocks: &[HNetStageBlocks<CE>],
        main_blocks: &[CM],
    ) -> crate::optim::MuonPlan {
        let stage_lists: Vec<_> = stage_blocks.iter().map(HNetStageBlocks::lists).collect();
        self.muon_plan_of_lists(&stage_lists, main_blocks)
    }

    /// The plan of [`Self::muon_plan_of`], from borrowed lists.
    #[cfg(feature = "optim")]
    fn muon_plan_of_lists<CE: BlockConfig, CM: BlockConfig>(
        &self,
        stage_lists: &[StageLists<'_, CE>],
        main_blocks: &[CM],
    ) -> crate::optim::MuonPlan {
        self.check_lists(stage_lists, main_blocks);
        let mut plan = crate::optim::MuonPlan::empty();
        for (s, (shape, lists)) in self.stages.iter().zip(stage_lists).enumerate() {
            plan = plan.extend(shape.encoder.muon_plan_of(lists.encoder).within(&format!("stages.{s}.encoder.")));
            if let (Some(decoder), Some(blocks)) = (&shape.decoder, lists.decoder) {
                plan = plan.extend(decoder.muon_plan_of(blocks).within(&format!("stages.{s}.decoder.")));
            }
        }
        plan.extend(self.main.muon_plan_of(main_blocks).within("main.layers."))
    }
}

/// The block-independent half of an [`HNetVocabNetwork`] config.
#[derive(Config, Debug)]
pub struct HNetVocabShape {
    /// The backbone.
    pub hnet: HNetShape,
    /// The unpadded vocabulary size.
    pub vocab_size: usize,
    /// Round the vocabulary up to a multiple of this (1 disables it).
    #[config(default = 1)]
    pub pad_vocab_size_multiple: usize,
    /// Tie the LM head to the transposed embedding.
    #[config(default = false)]
    pub missing_lm_head: bool,
    /// The init of the LM head and the flag head (`None` ⇒ the defaults of
    /// Burn). The embedding keeps `N(0, 1)`, as in the reference.
    #[config(default = "None")]
    pub head_init: Option<InitPolicy>,
    /// The number of learnable start embeddings that open a sequence (see
    /// [`HNetVocabNetwork`]). `0` ⇒ none.
    #[config(default = 0)]
    pub n_start_embeddings: usize,
    /// Force a chunk end (`p = 1.0`) at stage 0 on the last start embedding
    /// in [`HNetVocabNetwork::forward_opened`] and
    /// [`HNetVocabNetwork::prime`]. Requires `n_start_embeddings > 0` and
    /// stage 0 in [`RoutingMode::End`].
    #[config(default = false)]
    pub force_end_on_start: bool,
}

impl HNetVocabShape {
    /// Allocate and initialise the network on `device` (see
    /// [`HNetShape::init`]).
    pub fn init<CE: BlockConfig + Clone, CM: BlockConfig + Clone>(
        &self,
        stage_blocks: &[CE],
        main_block: &CM,
        device: &Device,
    ) -> HNetVocabNetwork<CE::Block, CM::Block> {
        self.init_of(&self.hnet.uniform_blocks(stage_blocks), std::slice::from_ref(main_block), device)
    }

    /// Allocate and initialise the network on `device`, with one list of
    /// block configs for each stack of the backbone (see
    /// [`HNetShape::init_of`]).
    ///
    /// # Panics
    /// - On each check of [`HNetShape::init_of`].
    /// - If [`Self::force_end_on_start`] is `true`, and the network has no
    ///   start embedding or stage 0 does not use [`RoutingMode::End`].
    pub fn init_of<CE: BlockConfig + Clone, CM: BlockConfig + Clone>(
        &self,
        stage_blocks: &[HNetStageBlocks<CE>],
        main_blocks: &[CM],
        device: &Device,
    ) -> HNetVocabNetwork<CE::Block, CM::Block> {
        if self.force_end_on_start {
            assert!(
                self.n_start_embeddings > 0,
                "force_end_on_start requires at least one start embedding",
            );
            assert!(
                self.hnet.stages.first().is_some_and(|s| s.routing_mode == RoutingMode::End),
                "force_end_on_start requires stage 0 to use RoutingMode::End",
            );
        }
        let hnet = self.hnet.init_of(stage_blocks, main_blocks, device);
        let d = hnet.width();
        let vocab = padded_vocab(self.vocab_size, self.pad_vocab_size_multiple);
        let head = |linear: burn::nn::Linear| match &self.head_init {
            Some(init) => init.apply(linear),
            None => linear,
        };
        HNetVocabNetwork {
            embedding: EmbeddingConfig::new(vocab, d).init(device),
            flag_embedding: Param::from_tensor(Tensor::zeros([d], device)),
            hnet,
            lm_head: (!self.missing_lm_head)
                .then(|| head(LinearConfig::new(d, vocab).with_bias(false).init(device))),
            flag_head: head(LinearConfig::new(d, 1).init(device)),
            start_emb: init_class_emb(self.n_start_embeddings, d, device),
            force_end_on_start: self.force_end_on_start,
        }
    }

    /// The [`MuonPlan`](crate::optim::MuonPlan) of the network: that of the
    /// backbone. The embedding and the heads stay on the fallback optimizer.
    #[cfg(feature = "optim")]
    pub fn muon_plan<CE: BlockConfig, CM: BlockConfig>(
        &self,
        stage_blocks: &[CE],
        main_block: &CM,
    ) -> crate::optim::MuonPlan {
        self.hnet.muon_plan(stage_blocks, main_block)
    }

    /// The [`MuonPlan`](crate::optim::MuonPlan) of the network with one list
    /// of block configs for each stack of the backbone: that of
    /// [`HNetShape::muon_plan_of`]. The embedding and the heads stay on the
    /// fallback optimizer.
    #[cfg(feature = "optim")]
    pub fn muon_plan_of<CE: BlockConfig, CM: BlockConfig>(
        &self,
        stage_blocks: &[HNetStageBlocks<CE>],
        main_blocks: &[CM],
    ) -> crate::optim::MuonPlan {
        self.hnet.muon_plan_of(stage_blocks, main_blocks)
    }
}
