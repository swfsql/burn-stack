//! The serializable shapes of an H-Net: everything except the block configs.
//!
//! As for the other networks of this crate (see [`crate::modules::shape`]),
//! the model config of a consumer is a shape plus its block configs:
//! `{ shape: HNetShape, stage_blocks: Vec<CE>, main_block: CM }`. The block
//! config of stage `s` sets the width of that stage, and it builds both its
//! encoder and its optional decoder. Either every stage has a decoder or none
//! does. Each layer stack (the encoder and optional decoder of each stage,
//! and the main stack) has its own
//! [`NetworkShape`](crate::modules::NetworkShape).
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
use burn::module::Param;
use burn::nn::{EmbeddingConfig, LinearConfig};
use burn::prelude::*;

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
    shape.residuals_per_layer() * shape.n_applied_layers()
}

/// Build one stack of an H-Net, with its init policy over `depth` residual
/// branches.
fn init_stack<C: BlockConfig + Clone>(
    shape: &NetworkShape,
    block: &C,
    depth: usize,
    what: &str,
    device: &Device,
) -> Layers<C::Block> {
    assert!(
        shape.class_latents.is_empty(),
        "the {what} of an H-Net takes no class latents: they would move the positions that the chunks point at"
    );
    let layers = shape.layers(block.clone()).init(device);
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
    /// block config per stage (outermost first). The widths must not
    /// decrease inward.
    pub fn init<CE: BlockConfig + Clone, CM: BlockConfig + Clone>(
        &self,
        stage_blocks: &[CE],
        main_block: &CM,
        device: &Device,
    ) -> HNet<CE::Block, CM::Block> {
        assert_eq!(stage_blocks.len(), self.stages.len(), "one block config per stage");
        if let Some(first) = self.stages.first() {
            let has_decoder = first.decoder.is_some();
            assert!(
                self.stages.iter().all(|s| s.decoder.is_some() == has_decoder),
                "all H-Net stages must either have a decoder or omit it",
            );
        }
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
            .zip(depths)
            .enumerate()
            .map(|(s, ((shape, block), depth))| {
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
                let d = block.d_model();
                let (pad_dimension, up_proj, down_proj) = width_transition(d_in, d);
                let (residual_proj, dechunk_gate, decoder, decoder_norm) = match &shape.decoder {
                    Some(dec_shape) => (
                        Some(zero_linear(d, d, true)),
                        shape.gated_dechunk.then(|| zero_linear(d, 2, true)),
                        Some(init_stack(dec_shape, block, depth, &format!("decoder {s}"), device)),
                        Some(RmsNormConfig::new(d).init(device)),
                    ),
                    None => (None, None, None, None),
                };
                let stage = HNetStage {
                    pad_dimension,
                    up_proj,
                    down_proj,
                    encoder: init_stack(&shape.encoder, block, depth, &format!("encoder {s}"), device),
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
        let d = main_block.d_model();
        let (main_pad, main_up, main_down) = width_transition(d_in, d);
        HNet {
            stages,
            main: HNetMain {
                pad_dimension: main_pad,
                up_proj: main_up,
                down_proj: main_down,
                layers: init_stack(&self.main, main_block, main_depth, "main stack", device),
                norm: RmsNormConfig::new(d).init(device),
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
        assert_eq!(stage_blocks.len(), self.stages.len(), "one block config per stage");
        let mut plan = crate::optim::MuonPlan::empty();
        for (s, (shape, block)) in self.stages.iter().zip(stage_blocks).enumerate() {
            plan = plan.extend(shape.encoder.muon_plan(block).within(&format!("stages.{s}.encoder.")));
            if let Some(decoder) = &shape.decoder {
                plan = plan.extend(decoder.muon_plan(block).within(&format!("stages.{s}.decoder.")));
            }
        }
        plan.extend(self.main.muon_plan(main_block).within("main.layers."))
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
        let hnet = self.hnet.init(stage_blocks, main_block, device);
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
}
