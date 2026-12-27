//! # H-Net: dynamic chunking between layer stacks
//!
//! An H-Net (Hwang, Wang & Gu, *Dynamic Chunking for End-to-End Hierarchical
//! Sequence Modeling*, 2025) is a U-Net over the sequence axis. Each **stage**
//! runs a layer stack at the resolution of its input. A learned router marks
//! either chunk starts ([`RoutingMode::Start`]) or chunk ends
//! ([`RoutingMode::End`]). The stage gathers the kept positions (zero-delay
//! pairing, ADR-0014), gives that shorter sequence to its inner H-Net, and
//! expands the result back:
//!
//! ```text
//!   x̂ˢ      = Eˢ(xˢ)                                encoder (a stack + RMSNorm)
//!   pˢ, bˢ  = Router(x̂ˢ)                            Cosine or Predictor, bₜ = [pₜ > ½]
//!   xˢ⁺¹    = x̂ˢ[bˢ]                                chunk: gather the kept positions
//!   ẑˢ⁺¹    = the inner H-Net on xˢ⁺¹               the next stage, or the main stack M
//!   z̄ₖ      = Pₖ ẑₖ + (1 − Pₖ) z̄ₖ₋₁                 smoothing (EMA over the chunks)
//!   zₜˢ     = STE(cₜ) · z̄_{upto(t)} + W_r x̂ₜˢ       dechunk: repeat, confidence, residual
//!   ẑˢ      = Dˢ(zˢ)                                decoder (a stack + RMSNorm)
//! ```
//!
//! - In [`RoutingMode::Start`], a fresh row forces `p₀ = 1` at position 0.
//!   In [`RoutingMode::End`], a fresh row forces no position 0. Positions
//!   before the first chunk end read the initial smooth carry (`z̄₋₁`: zeros,
//!   or a learnable vector when `learnable_init_smooth` is true). Any open
//!   chunk at the end of a sequence closes only when `force_last` is true in a
//!   finite `forward` or `forward_main`.
//! - Stages can omit decoders (all stages must match). A decoder-less H-Net
//!   runs [`HNet::forward_main`], which returns the main-stack sequence at
//!   full `main.width()` and its optional right-padding mask.
//!   [`HNet::forward_main`] also runs on a full H-Net and skips its decoders.
//!   On a decoder-less stage, [`DownsampleGrad`] routes task gradients to the
//!   router on the downward path before the inner H-Net:
//!   - [`DownsampleGrad::None`]: pass `xˢ⁺¹` unchanged.
//!   - [`DownsampleGrad::ScaleKeptSte`]: multiply `xˢ⁺¹` by `STE(Pₖ)`.
//!   - [`DownsampleGrad::SmoothDownsampled`]: run the chunked EMA
//!     `z̄ₖ = Pₖ xˢ⁺¹ₖ + (1 − Pₖ) z̄ₖ₋₁` over `xˢ⁺¹`, reusing the stage smooth
//!     carry.
//!
//! - `cₜ = pₜ` where `bₜ = 1`, else `1 − pₜ`: the confidence of the decision
//!   at position `t`. `STE(c) = c + sg(1 − c)` is `1` in the forward pass,
//!   with the gradient of `c`. So the router gets a gradient through every
//!   position, and through the smoothing.
//! - `W_r` (`residual_proj`) starts at zero, so at init each stage passes the
//!   coarse path only. The reference computes it in fp32.
//! - Each encoder, each decoder and the main stack end in an RMSNorm (the
//!   *network normalization* of the paper). Without it, the deep main stack
//!   would drown the residual of the encoder.
//! - A stage can be wider than its input. It then appends a learnable vector
//!   (shared by all positions) to the input at each position, and returns the
//!   first columns of its output. So the widths must not decrease inward.
//!
//! The submodules hold the details:
//!
//! - [`routing`](crate::modules::hnet::routing): the router and the ratio
//!   loss.
//! - `chunk`: the index math.
//! - [`smooth`](crate::modules::hnet::smooth): the EMA as a chunked scan.
//! - [`cache`](crate::modules::hnet::cache): the caches and the per-row cache
//!   operations.
//!
//! ## Two block families
//!
//! `HNet<E, M>`: every encoder and decoder is a [`Layers<E>`], and the main
//! stack is a [`Layers<M>`]. The reference uses Mamba-2 outside (it handles
//! the fine-grained positions well) and attention inside. Each layer stack
//! has its own block configs (so its own width) and its own
//! [`NetworkShape`] (virtual layers, MLP, residuals, …). See [`HNetShape`].
//!
//! An `HNet<EitherBlock<A, B>, EitherBlock<A, B>>` holds both block types in
//! each stack ([`EitherBlock`], ADR-0016). [`HNetShape::init_of`] takes one
//! list of [`BlockConfig`]s for each stack. A [`HNetStageBlocks`] holds the
//! lists of the encoder and the decoder of a stage. So each real layer of a
//! stack can have the config of either block type.
//!
//! `forward`, `forward_main` and `fresh_caches` need only [`Block`], so a
//! bidirectional block ([`BidiBlock`]) can run in a 1-D H-Net (ADR-0015).
//! `step` needs [`CausalBlock`].
//!
//! ## Execution
//!
//! - `forward` takes a right-padded batch, like every container of this
//!   crate. The chunk count differs from row to row. So the inner sequence
//!   gets right padding up to the largest count, and the inner H-Net runs
//!   under the padding contract of [`Block`]. That count is a shape, so
//!   `forward` reads it to the host once per stage. So a captured step cannot
//!   contain a `forward`.
//! - Each stage takes an optional [`ChunkCap`] (default on
//!   [`HNetStageShape::chunk_cap`], or per-call through
//!   [`HNet::forward_with_caps`] and [`HNet::forward_main_with_caps`]). When a
//!   row keeps more than its resolved limit `M`, the stage drops every
//!   position from the `(M + 1)`-th kept position on. That suffix becomes
//!   right padding in the stage [`Routing`], in its decoder, and in every
//!   outer stage. This bounds inner sequence shapes during training.
//! - `step` takes one token of each row. The inner H-Net must step only the
//!   rows whose token is a kept position. [`StepMode::Masked`] steps it on
//!   every row and keeps the old inner cache on the other rows. Every call
//!   runs the same kernels, so a captured step replays it.
//!   [`StepMode::Gathered`] reads the decisions to the host and steps only the
//!   rows whose token is a kept position (no inner work when no token is).
//! - `forward` from any cache equals `step` unrolled from that cache, on the
//!   outputs, the caches and the gradients. The router and the smoothing keep
//!   their own state ([`HNetStageCache`](crate::modules::hnet::HNetStageCache)),
//!   so a sequence can split into any number of calls.
//!
//! ## Not supported
//!
//! - Class markers in a layer stack of an H-Net: they would move the
//!   positions that the chunk indices point at. [`HNetShape`] refuses them.
//! - Packed rows: a reset must reach the inner H-Net at a position that the
//!   block accepts (the start of a chunk of a chunked SSD). Dynamic chunking
//!   can put it at any position.

/// The caches of an H-Net and the per-row cache operations of its `step`.
pub mod cache;
pub(crate) mod chunk;
/// The vocab network over an H-Net ([`HNetVocabNetwork`]).
pub mod network;
/// The routing module and the ratio loss.
pub mod routing;
/// The serializable shapes of an H-Net ([`HNetShape`], [`HNetVocabShape`]).
pub mod shape;
/// The smoothing module (the EMA over the chunks).
pub mod smooth;

#[cfg(all(test, feature = "_dev-test"))]
mod tests;

pub use cache::{HNetCaches, HNetStageCache};
pub use network::HNetVocabNetwork;
pub use routing::{
    CosineRouter, DeltaMlpRouter, MlpPredictorRouter, PredictorRouter, Router, RouterCache, RouterKind,
    Routing, RoutingMode, ScaledCosineRouter,
};
pub use shape::{HNetShape, HNetStageBlocks, HNetStageShape, HNetVocabShape};

use crate::modules::{Block, CausalBlock, Layers, RmsNorm};
use crate::utils::{downcast, upcast};
use burn::module::Param;
use burn::nn::Linear;
use burn::prelude::*;
use burn::tensor::activation::sigmoid;
use cache::{gather_rows, merge_rows, select_rows};
use smooth::{smooth, smooth_step};

/// How [`HNet::step`] runs the inner H-Net of a stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StepMode {
    /// Step the inner H-Net on every row, then keep the old inner cache on
    /// the rows whose token is not kept. Every step runs the same launches, so
    /// a captured step can replay it. This mode saves no compute.
    #[default]
    Masked,
    /// Read the decisions to the host, and step the inner H-Net only on the
    /// rows whose token is kept. When no token is kept, the inner H-Net does
    /// not run. This saves the inner compute, but it is not capturable.
    Gathered,
}

/// How a decoder-less stage routes task gradients to its router on the
/// downward path before the inner H-Net.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DownsampleGrad {
    /// Pass gathered encoder vectors to the inner H-Net unchanged.
    #[default]
    None,
    /// Multiply gathered encoder vectors by `STE(Pₖ)` before the inner H-Net.
    ScaleKeptSte,
    /// Run the chunked EMA smoothing over gathered encoder vectors before the
    /// inner H-Net, reusing the stage smooth carry.
    SmoothDownsampled,
}

/// Cap on the kept positions per row that one stage passes to its inner H-Net.
///
/// The cap applies to `forward` and `forward_main`, and not to `step`.
/// [`ChunkCap::limit`] resolves it to a per-row limit `M`. The inner length
/// rounds up to [`HNet::chunk_multiple`], so it is at most
/// `M.div_ceil(chunk_multiple) * chunk_multiple`.
///
/// When a row has more than `M` kept positions, the stage drops every position
/// from the `(M + 1)`-th kept position on. It marks that suffix as padding in
/// its [`Routing`], in its decoder, and in every outer stage. On causal blocks
/// with `force_last = false`, the unmasked prefix matches a shorter input that
/// ends before the dropped suffix. Because the encoder already processed the
/// full input, returned caches do not continue a truncated row into a next
/// window.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ChunkCap {
    /// At most `n` kept positions per row.
    PerRow(usize),
    /// At most `tokens / batch` kept positions per row.
    BatchTokens(usize),
    /// At most `ceil(sequence * ratio)` kept positions per row (`0.0..=1.0`).
    Fraction(f64),
}

impl ChunkCap {
    /// Validate any invariant of this cap.
    pub(crate) fn validate(self) {
        if let Self::Fraction(ratio) = self {
            assert!(
                ratio.is_finite() && (0.0..=1.0).contains(&ratio),
                "ChunkCap::Fraction must be finite and in [0.0, 1.0], got {ratio}",
            );
        }
    }

    /// Resolve this cap to the maximum kept positions per row for a stage
    /// input of shape `[batch, sequence, d]`.
    pub fn limit(self, batch: usize, sequence: usize) -> usize {
        assert!(batch > 0, "batch size must be at least 1");
        self.validate();
        match self {
            Self::PerRow(n) => n,
            Self::BatchTokens(tokens) => tokens / batch,
            Self::Fraction(ratio) => (((sequence as f64) * ratio).ceil() as usize).min(sequence),
        }
    }
}

/// One stage of an [`HNet`]: an encoder, a router and an optional decoder
/// (with dechunking residual), around the inner H-Net.
#[derive(Module, Debug)]
pub struct HNetStage<E: Module> {
    /// The vector appended to the input at each position when this stage is
    /// wider than its input (`None` at equal width, at stage 0, or when
    /// `up_proj` is used).
    pub pad_dimension: Option<Param<Tensor<1>>>,
    /// Optional learned residual widening projection `d_in → (d - d_in)`
    /// (zero at init). Replaces `pad_dimension` when `width_proj` is enabled.
    pub up_proj: Option<Linear>,
    /// Optional learned residual narrowing projection `(d - d_in) → d_in`
    /// (zero at init). Adds the extra channels back instead of discarding them.
    pub down_proj: Option<Linear>,
    /// The encoder stack.
    pub encoder: Layers<E>,
    /// The final RMSNorm of the encoder.
    pub encoder_norm: RmsNorm,
    /// The routing module.
    pub router: Router,
    /// The paired routing mode of this stage ([`RoutingMode`]).
    #[module(skip)]
    pub routing_mode: RoutingMode,
    /// Force `p = 1.0` at the last real position of each non-empty row in a
    /// finite `forward` or `forward_main`.
    #[module(skip)]
    pub force_last: bool,
    /// Downsampler gradient path for decoder-less stages ([`DownsampleGrad`]).
    #[module(skip)]
    pub downsample_grad: DownsampleGrad,
    /// Optional default cap on the kept positions per row in `forward` and
    /// `forward_main` ([`ChunkCap`]).
    #[module(skip)]
    pub chunk_cap: Option<ChunkCap>,
    /// Optional learnable fresh-row initial smooth vector `z̄₀` (`[d]`), zero
    /// at init. `None` uses a constant zero carry.
    pub init_smooth: Option<Param<Tensor<1>>>,
    /// `W_r`: the residual from the encoder output to the decoder input. Zero
    /// at init. `None` on a decoder-less stage.
    pub residual_proj: Option<Linear>,
    /// Optional MGR-inspired input-dependent dechunk gate (`d → 2`, zero at
    /// init so `2·σ(0) = 1.0`) scaling `(up, residual)` before combining.
    pub dechunk_gate: Option<Linear>,
    /// The optional decoder stack (`None` on a decoder-less stage).
    pub decoder: Option<Layers<E>>,
    /// The final RMSNorm of the decoder (`None` on a decoder-less stage).
    pub decoder_norm: Option<RmsNorm>,
}

/// The main stack of an [`HNet`]: the innermost layer stack, on the most
/// compressed sequence.
#[derive(Module, Debug)]
pub struct HNetMain<M: Module> {
    /// The vector appended to the input at each position when the main stack
    /// is wider than its input. `None` at equal width, when the H-Net has
    /// no stage, or when `up_proj` is used.
    pub pad_dimension: Option<Param<Tensor<1>>>,
    /// Optional learned residual widening projection `d_in → (d - d_in)`
    /// (zero at init).
    pub up_proj: Option<Linear>,
    /// Optional learned residual narrowing projection `(d - d_in) → d_in`
    /// (zero at init).
    pub down_proj: Option<Linear>,
    /// The layer stack.
    pub layers: Layers<M>,
    /// The final RMSNorm.
    pub norm: RmsNorm,
}

/// An H-Net over `[batch, sequence, d₀]`: the stages (outermost first) and
/// the main stack. See the module header.
#[derive(Module, Debug)]
pub struct HNet<E: Module, M: Module> {
    /// The stages, outermost first. Empty ⇒ the main stack alone (an
    /// isotropic stack with a final norm).
    pub stages: Vec<HNetStage<E>>,
    /// The main stack.
    pub main: HNetMain<M>,
    /// The inner chunk count of a `forward` is rounded up to a multiple of
    /// this. A larger value gives fewer distinct inner shapes in a run.
    #[module(skip)]
    pub chunk_multiple: usize,
    /// The length of a scan block of the smoothing ([`smooth()`]), in chunks.
    #[module(skip)]
    pub smooth_scan_block: usize,
    /// Keep every non-padded position of every stage in `forward` and
    /// `forward_main` before applying [`ChunkCap`].
    ///
    /// The router still runs so its activations stay in the autodiff graph.
    /// Set this to `true` to exercise worst-case VRAM at each stage cap.
    /// Does not affect `step`.
    #[module(skip)]
    pub force_keep_all: bool,
}

/// Widen `x` with either a learned `up_proj` (`[x, up_proj(x)]`) or the static
/// `pad_dimension` vector, or return `x` unchanged when neither is present.
fn widen<const D: usize>(
    x: Tensor<D>,
    pad: &Option<Param<Tensor<1>>>,
    up_proj: Option<&Linear>,
) -> Tensor<D> {
    if let Some(proj) = up_proj {
        let extra = proj.forward(x.clone());
        return Tensor::cat(vec![x, extra], D - 1);
    }
    let Some(pad) = pad else { return x };
    let pad = pad.val();
    let [extra] = pad.dims();
    let mut dims = x.dims();
    dims[D - 1] = extra;
    let mut shape = [1usize; D];
    shape[D - 1] = extra;
    Tensor::cat(vec![x, pad.reshape(shape).expand(dims)], D - 1)
}

/// Project `x` back to `width` columns: either `x[..width] + down_proj(x[width..])`
/// when `down_proj` is present, or `x[..width]`.
fn narrow_last<const D: usize>(x: Tensor<D>, width: usize, down_proj: Option<&Linear>) -> Tensor<D> {
    let d = x.dims()[D - 1];
    if d == width {
        return x;
    }
    let head = x.clone().narrow(D - 1, 0, width);
    match down_proj {
        Some(proj) => head + proj.forward(x.narrow(D - 1, width, d - width)),
        None => head,
    }
}

/// Apply optional MGR-inspired input-dependent dechunk gates `2·σ(W_g x̂ + b_g)`
/// to `(up, residual)` before combining. At init (`W_g = 0, b_g = 0`), both
/// gates equal `1.0`.
fn apply_dechunk_gate(
    gate: Option<&Linear>,
    xh_bsd: &Tensor<3>,
    up_bsd: Tensor<3>,
    residual_bsd: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    let Some(gate) = gate else {
        return (up_bsd, residual_bsd);
    };
    let (logits, dtype) = upcast(gate.forward(xh_bsd.clone()));
    let gates = downcast(sigmoid(logits) * 2.0, dtype);
    let g_up = gates.clone().narrow(2, 0, 1);
    let g_res = gates.narrow(2, 1, 1);
    (up_bsd * g_up, residual_bsd * g_res)
}

/// The dechunked output: `STE(c) · up + residual`, with `c = p` where `b`,
/// else `1 − p`. `STE(c)` is `1` in value and carries the gradient of `c`.
fn confident(up_bsd: Tensor<3>, p_bs: Tensor<2>, b_bs: Tensor<2, Bool>, residual_bsd: Tensor<3>) -> Tensor<3> {
    let c_bs = (p_bs.clone().neg() + 1.0).mask_where(b_bs, p_bs);
    let ste_bs = (c_bs.clone() - c_bs.detach()) + 1.0;
    up_bsd * ste_bs.unsqueeze_dim(2) + residual_bsd
}

/// Column indices `[batch, sequence]` on `device`.
fn cols_grid(batch: usize, sequence: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<1, Int>::arange(0..sequence as i64, device)
        .reshape([1, sequence])
        .expand([batch, sequence])
}

/// Force `p = 1.0` at column `pos` of every row in `p_bs`.
fn force_pos_col(p_bs: Tensor<2>, pos: usize) -> Tensor<2> {
    let [batch, sequence] = p_bs.dims();
    let mask = cols_grid(batch, sequence, &p_bs.device()).equal_elem(pos as i64);
    p_bs.mask_fill(mask, 1.0)
}

/// Force `p = 1.0` at the last real (non-padded) position of each non-empty
/// row of `p_bs`. An empty row (all positions padded) is untouched.
fn force_last_real(p_bs: Tensor<2>, pad_bs: Option<&Tensor<2, Bool>>) -> Tensor<2> {
    let [batch, sequence] = p_bs.dims();
    let cols_bs = cols_grid(batch, sequence, &p_bs.device());
    let last_bs = match pad_bs {
        None => cols_bs.equal_elem((sequence - 1) as i64),
        Some(pad_bs) => {
            // For an empty row (`len == 0`), `len - 1 == -1` matches no column.
            let last_col_b1 = pad_bs.clone().bool_not().int().sum_dim(1) - 1;
            cols_bs.equal(last_col_b1.expand([batch, sequence]))
        }
    };
    p_bs.mask_fill(last_bs, 1.0)
}

impl<E: Module> HNetStage<E> {
    /// The width of this stage.
    pub fn width(&self) -> usize {
        self.encoder_norm.gamma.dims()[0]
    }

    /// The fresh-row initial smooth carry `z̄₀` for `batch` rows on `device`.
    fn initial_smooth(&self, batch: usize, device: &Device) -> Tensor<2> {
        let d = self.width();
        match &self.init_smooth {
            Some(init) => init.val().unsqueeze_dim::<2>(0).expand([batch, d]),
            None => Tensor::zeros([batch, d], device),
        }
    }
}

impl<M: Module> HNetMain<M> {
    /// The width of the main stack.
    pub fn width(&self) -> usize {
        self.norm.gamma.dims()[0]
    }
}

impl<M: Block> HNetMain<M>
where
    M::Options: Clone,
{
    fn forward_full(
        &self,
        x_bsd: Tensor<3>,
        caches: Option<Vec<M::Cache>>,
        options: M::Options,
        pad_bs: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Vec<M::Cache>) {
        let x_bsd = widen(x_bsd, &self.pad_dimension, self.up_proj.as_ref());
        let (y_bsd, caches) = self.layers.forward(x_bsd, caches, options, None, pad_bs);
        (self.norm.forward(y_bsd), caches)
    }

    fn forward(
        &self,
        x_bsd: Tensor<3>,
        caches: Option<Vec<M::Cache>>,
        options: M::Options,
        pad_bs: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Vec<M::Cache>) {
        let [_batch, _sequence, d_in] = x_bsd.dims();
        let (y_bsd, caches) = self.forward_full(x_bsd, caches, options, pad_bs);
        (narrow_last(y_bsd, d_in, self.down_proj.as_ref()), caches)
    }
}

impl<M: CausalBlock> HNetMain<M>
where
    M::Options: Clone,
{
    fn step(&self, x_bd: Tensor<2>, caches: Vec<M::Cache>) -> (Tensor<2>, Vec<M::Cache>) {
        let [_batch, d_in] = x_bd.dims();
        let x_bd = widen(x_bd, &self.pad_dimension, self.up_proj.as_ref());
        let (y_bd, caches) = self.layers.step(x_bd, Some(caches), None);
        (narrow_last(self.norm.forward(y_bd), d_in, self.down_proj.as_ref()), caches)
    }
}

/// Outputs of the downward encode-and-route half of one stage in `forward`
/// or `forward_main`.
struct StageDownward<E: Block, M: Block> {
    xh_bsd: Tensor<3>,
    p_bs: Tensor<2>,
    b_bs: Tensor<2, Bool>,
    eff_pad_bs: Option<Tensor<2, Bool>>,
    self_truncated: bool,
    routing_idx: usize,
    plan: chunk::ChunkPlan,
    enc: Vec<E::Cache>,
    router: RouterCache,
    carry_bd: Tensor<2>,
    dec: Option<Vec<E::Cache>>,
    rest: Option<HNetCaches<E, M>>,
}

/// Union `base` with `extra` into one right-padding mask.
fn union_pad(base: Option<Tensor<2, Bool>>, extra: Tensor<2, Bool>) -> Tensor<2, Bool> {
    match base {
        Some(pad_bs) => pad_bs.bool_or(extra),
        None => extra,
    }
}

/// Map an inner truncated padding mask `[batch, K]` back to the outer stage
/// `[batch, sequence]`, and update the stage routing entry in place.
fn apply_inner_truncation(
    upto_bs: &Tensor<2, Int>,
    eff_pad_bs: Option<Tensor<2, Bool>>,
    b_bs: Tensor<2, Bool>,
    inner_eff_pad_bk: &Tensor<2, Bool>,
    routing_entry: &mut Routing,
) -> (Tensor<2, Bool>, Tensor<2, Bool>) {
    let [batch, sequence] = upto_bs.dims();
    let inner_valid_b1 = inner_eff_pad_bk.clone().bool_not().int().sum_dim(1);
    let inner_tail_bs = upto_bs.clone().greater(inner_valid_b1.expand([batch, sequence]));
    let eff_pad_bs = union_pad(eff_pad_bs, inner_tail_bs);
    let b_bs = b_bs.bool_and(eff_pad_bs.clone().bool_not());
    routing_entry.kept_bs = b_bs.clone();
    routing_entry.pad_bs = Some(eff_pad_bs.clone());
    (eff_pad_bs, b_bs)
}

impl<E: Module, M: Module> HNet<E, M> {
    /// The width of the input (and of the output): that of stage 0, or that
    /// of the main stack when there is no stage.
    pub fn width(&self) -> usize {
        match self.stages.first() {
            Some(stage) => stage.width(),
            None => self.main.width(),
        }
    }

    /// Whether every stage has a decoder (always `true` when there are no
    /// stages).
    fn has_decoders(&self) -> bool {
        self.stages
            .iter()
            .all(|s| s.decoder.is_some() && s.decoder_norm.is_some() && s.residual_proj.is_some())
    }
}

impl<E: Block, M: Block> HNet<E, M>
where
    E::Options: Clone,
    M::Options: Clone,
{
    /// The full-sequence pass: `[batch, sequence, d₀]` → the same shape.
    ///
    /// `options` goes to every encoder and decoder (`.0`) and to the main
    /// stack (`.1`). `pad` (`[batch, sequence]`, `true` at padding, `None` ⇒
    /// none) is right padding. The outputs at the real tokens and the caches
    /// of each row are those of that row run alone. The output at a padded
    /// position is unspecified.
    ///
    /// Returns the output, the caches, and one [`Routing`] per stage
    /// (outermost first). A stage that no token reached (its outer stage kept
    /// no position in this call, in any row) reports all of its positions
    /// absent.
    pub fn forward(
        &self,
        x: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: (E::Options, M::Options),
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, HNetCaches<E, M>, Vec<Routing>) {
        self.forward_with_forced_pos(x, caches, options, pad, None, None)
    }

    /// [`Self::forward`] with per-stage [`ChunkCap`] overrides (`caps`, one
    /// per stage, outermost first). Pass `None` entries to disable caps for
    /// this call, for example during evaluation.
    pub fn forward_with_caps(
        &self,
        x: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: (E::Options, M::Options),
        pad: Option<Tensor<2, Bool>>,
        caps: &[Option<ChunkCap>],
    ) -> (Tensor<3>, HNetCaches<E, M>, Vec<Routing>) {
        assert_eq!(caps.len(), self.stages.len(), "one chunk cap per stage");
        self.forward_with_forced_pos(x, caches, options, pad, None, Some(caps))
    }

    /// The downward-only full-sequence pass through the encoders and main
    /// stack: `[batch, sequence, d₀]` → `[batch, K_main, d_main]`.
    ///
    /// Runs on both decoder-less H-Nets and full H-Nets (skipping every
    /// decoder). Returns the main-stack outputs at full `main.width()`, the
    /// optional right-padding mask, the updated caches, and one [`Routing`]
    /// per stage. The padding mask passes `pad` through when there are no
    /// stages, or is `None` when every row has length `K_main` (including
    /// `K_main == 0`). When any stage keeps zero positions, returns a
    /// zero-length tensor `[batch, 0, d_main]` with `pad = None`.
    pub fn forward_main(
        &self,
        x: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: (E::Options, M::Options),
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Option<Tensor<2, Bool>>, HNetCaches<E, M>, Vec<Routing>) {
        self.forward_main_impl(x, caches, options, pad, None)
    }

    /// [`Self::forward_main`] with per-stage [`ChunkCap`] overrides (`caps`,
    /// one per stage, outermost first). Pass `None` entries to disable caps
    /// for this call.
    pub fn forward_main_with_caps(
        &self,
        x: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: (E::Options, M::Options),
        pad: Option<Tensor<2, Bool>>,
        caps: &[Option<ChunkCap>],
    ) -> (Tensor<3>, Option<Tensor<2, Bool>>, HNetCaches<E, M>, Vec<Routing>) {
        assert_eq!(caps.len(), self.stages.len(), "one chunk cap per stage");
        self.forward_main_impl(x, caches, options, pad, Some(caps))
    }

    fn forward_main_impl(
        &self,
        x: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: (E::Options, M::Options),
        pad: Option<Tensor<2, Bool>>,
        caps: Option<&[Option<ChunkCap>]>,
    ) -> (Tensor<3>, Option<Tensor<2, Bool>>, HNetCaches<E, M>, Vec<Routing>) {
        if let Some(caches) = &caches {
            assert_eq!(caches.stages.len(), self.stages.len(), "one cache per stage");
        }
        let mut routing = Vec::with_capacity(self.stages.len());
        let (y, pad_main, _trunc, caches) =
            self.forward_main_from(0, x, caches, &options, pad, caps, &mut routing);
        (y, pad_main, caches, routing)
    }

    /// Run the encode, route and chunk-plan prelude shared by `forward_from`
    /// and `forward_main_from` on `stage`.
    #[allow(clippy::too_many_arguments)]
    fn encode_and_route(
        &self,
        stage: &HNetStage<E>,
        x_bsd: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        enc_options: E::Options,
        pad_bs: Option<&Tensor<2, Bool>>,
        force_pos: Option<usize>,
        cap: Option<ChunkCap>,
        routing: &mut Vec<Routing>,
    ) -> StageDownward<E, M> {
        let [batch, sequence, _d_in] = x_bsd.dims();
        let device = x_bsd.device();
        let d = stage.width();
        let (head, rest) = match caches {
            Some(mut c) => {
                let head = c.stages.remove(0);
                (Some(head), Some(c))
            }
            None => (None, None),
        };
        let (enc, router, carry_bd, dec) = match head {
            Some(h) => (Some(h.encoder), h.router, h.smooth_bd, Some(h.decoder)),
            None => (
                None,
                stage.router.fresh_cache(batch, d, &device),
                stage.initial_smooth(batch, &device),
                None,
            ),
        };

        // Encode.
        let x_bsd = widen(x_bsd, &stage.pad_dimension, stage.up_proj.as_ref());
        let (xh_bsd, enc) = stage.encoder.forward(x_bsd, enc, enc_options, None, pad_bs.cloned());
        let xh_bsd = stage.encoder_norm.forward(xh_bsd);

        // Route. No absent position is kept.
        let mut p_bs = stage.router.probs(xh_bsd.clone(), &router, stage.routing_mode);
        if let Some(pos) = force_pos {
            p_bs = force_pos_col(p_bs, pos);
        }
        if stage.force_last {
            p_bs = force_last_real(p_bs, pad_bs);
        }
        let b_bs = if self.force_keep_all {
            Tensor::<2, Int>::zeros([batch, sequence], &device).equal_elem(0)
        } else {
            p_bs.clone().greater_elem(0.5)
        };
        let b_bs = match pad_bs {
            Some(pad_bs) => b_bs.bool_and(pad_bs.clone().bool_not()),
            None => b_bs,
        };
        let limit = cap.map(|c| c.limit(batch, sequence));
        let plan = chunk::plan(b_bs.clone(), self.chunk_multiple, limit);
        let (eff_pad_bs, b_bs, self_truncated) = match &plan.tail_bs {
            Some(tail_bs) => {
                let eff_pad_bs = union_pad(pad_bs.cloned(), tail_bs.clone());
                let b_bs = b_bs.bool_and(tail_bs.clone().bool_not());
                (Some(eff_pad_bs), b_bs, true)
            }
            None => (pad_bs.cloned(), b_bs, false),
        };
        let routing_idx = routing.len();
        routing.push(Routing {
            prob_bs: p_bs.clone(),
            kept_bs: b_bs.clone(),
            pad_bs: eff_pad_bs.clone(),
        });
        StageDownward {
            xh_bsd,
            p_bs,
            b_bs,
            eff_pad_bs,
            self_truncated,
            routing_idx,
            plan,
            enc,
            router,
            carry_bd,
            dec,
            rest,
        }
    }

    /// [`Self::forward_main`] from stage `s` inward. `caches` holds the stages
    /// from `s` inward (its stage `0` is stage `s`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_main_from(
        &self,
        s: usize,
        x_bsd: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: &(E::Options, M::Options),
        pad_bs: Option<Tensor<2, Bool>>,
        caps: Option<&[Option<ChunkCap>]>,
        routing: &mut Vec<Routing>,
    ) -> (Tensor<3>, Option<Tensor<2, Bool>>, Option<Tensor<2, Bool>>, HNetCaches<E, M>) {
        let Some(stage) = self.stages.get(s) else {
            let main = caches.map(|c| c.main);
            let (y_bsd, main) = self.main.forward_full(x_bsd, main, options.1.clone(), pad_bs.clone());
            return (y_bsd, pad_bs, None, HNetCaches { stages: Vec::new(), main });
        };
        let [batch, _sequence, _d_in] = x_bsd.dims();
        let device = x_bsd.device();
        let dtype = x_bsd.dtype();
        let d = stage.width();
        let cap = caps.map_or(stage.chunk_cap, |slice| slice[s]);
        let down = self.encode_and_route(
            stage,
            x_bsd,
            caches,
            options.0.clone(),
            pad_bs.as_ref(),
            None,
            cap,
            routing,
        );
        let dec = down.dec.unwrap_or_else(|| {
            stage
                .decoder
                .as_ref()
                .map_or_else(Vec::new, |dec| dec.fresh_caches(batch, &device))
        });

        let (y_main, pad_main, eff_pad_bs, truncated, smooth_bd, mut rest) = if down.plan.len == 0 {
            // No position is kept, so the inner H-Net does not run.
            let rest = down.rest.unwrap_or_else(|| self.fresh_caches_from(s + 1, batch, &device));
            routing.extend((s + 1..self.stages.len()).map(|_| Routing::absent(batch, &device)));
            let empty = Tensor::zeros([batch, 0, self.main.width()], (&device, dtype));
            (empty, None, down.eff_pad_bs, down.self_truncated, down.carry_bd, rest)
        } else {
            let x_inner_bkd = chunk::gather_positions(down.xh_bsd.clone(), down.plan.src_bk.clone());
            let (x_inner_bkd, smooth_bd) = match stage.downsample_grad {
                DownsampleGrad::None => (x_inner_bkd, down.carry_bd),
                DownsampleGrad::ScaleKeptSte => {
                    let p_bk = down.p_bs.gather(1, down.plan.src_bk);
                    let p_bk = match &down.plan.pad_bk {
                        Some(pad_bk) => p_bk.mask_fill(pad_bk.clone(), 0.0),
                        None => p_bk,
                    };
                    let ste_bk = (p_bk.clone() - p_bk.detach()) + 1.0;
                    (x_inner_bkd * ste_bk.unsqueeze_dim(2), down.carry_bd)
                }
                DownsampleGrad::SmoothDownsampled => {
                    let p_bk = down.p_bs.gather(1, down.plan.src_bk);
                    let zbar_bkd = smooth(
                        x_inner_bkd,
                        p_bk,
                        down.plan.pad_bk.clone(),
                        down.carry_bd,
                        self.smooth_scan_block,
                    );
                    let smooth_bd = zbar_bkd.clone().narrow(1, down.plan.len - 1, 1).reshape([batch, d]);
                    (zbar_bkd, smooth_bd)
                }
            };
            let (y_main, pad_main, inner_trunc_bk, rest) = self.forward_main_from(
                s + 1,
                x_inner_bkd,
                down.rest,
                options,
                down.plan.pad_bk,
                caps,
                routing,
            );
            let (eff_pad_bs, truncated) = match inner_trunc_bk {
                Some(inner_eff_pad_bk) => {
                    let (eff_pad_bs, _b_bs) = apply_inner_truncation(
                        &down.plan.upto_bs,
                        down.eff_pad_bs,
                        down.b_bs,
                        &inner_eff_pad_bk,
                        &mut routing[down.routing_idx],
                    );
                    (Some(eff_pad_bs), true)
                }
                None => (down.eff_pad_bs, down.self_truncated),
            };
            (y_main, pad_main, eff_pad_bs, truncated, smooth_bd, rest)
        };

        let router = down.router.after_positions(down.xh_bsd, eff_pad_bs.as_ref());
        let trunc_out = truncated.then(|| eff_pad_bs.expect("truncated stage has eff_pad_bs"));
        rest.stages.insert(
            0,
            HNetStageCache { encoder: down.enc, router, smooth_bd, decoder: dec },
        );
        (y_main, pad_main, trunc_out, rest)
    }

    /// [`Self::forward`] with an optional position forced to `p = 1.0` at
    /// stage 0 and optional per-stage [`ChunkCap`] overrides.
    pub(crate) fn forward_with_forced_pos(
        &self,
        x: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: (E::Options, M::Options),
        pad: Option<Tensor<2, Bool>>,
        force_stage0_pos: Option<usize>,
        caps: Option<&[Option<ChunkCap>]>,
    ) -> (Tensor<3>, HNetCaches<E, M>, Vec<Routing>) {
        assert!(
            self.has_decoders(),
            "HNet::forward requires a decoder on every stage. Call HNet::forward_main on a decoder-less H-Net.",
        );
        if let Some(caches) = &caches {
            assert_eq!(caches.stages.len(), self.stages.len(), "one cache per stage");
        }
        if let Some(caps) = caps {
            assert_eq!(caps.len(), self.stages.len(), "one chunk cap per stage");
        }
        let mut routing = Vec::with_capacity(self.stages.len());
        let (y, _trunc, caches) =
            self.forward_from(0, x, caches, &options, pad, force_stage0_pos, caps, &mut routing);
        (y, caches, routing)
    }

    /// The fresh caches of the whole H-Net, for `batch` rows on `device`. The
    /// same caches serve `forward`, `forward_main` and `step`.
    pub fn fresh_caches(&self, batch: usize, device: &Device) -> HNetCaches<E, M> {
        self.fresh_caches_from(0, batch, device)
    }

    /// The fresh caches of the stages from `s` inward, and of the main stack.
    fn fresh_caches_from(&self, s: usize, batch: usize, device: &Device) -> HNetCaches<E, M> {
        let stages = self.stages[s..]
            .iter()
            .map(|stage| {
                let d = stage.width();
                HNetStageCache {
                    encoder: stage.encoder.fresh_caches(batch, device),
                    router: stage.router.fresh_cache(batch, d, device),
                    smooth_bd: stage.initial_smooth(batch, device),
                    decoder: stage
                        .decoder
                        .as_ref()
                        .map_or_else(Vec::new, |dec| dec.fresh_caches(batch, device)),
                }
            })
            .collect();
        HNetCaches { stages, main: self.main.layers.fresh_caches(batch, device) }
    }

    /// [`Self::forward`] from stage `s` inward. `caches` holds the stages
    /// from `s` inward (its stage `0` is stage `s`).
    #[allow(clippy::too_many_arguments)]
    fn forward_from(
        &self,
        s: usize,
        x_bsd: Tensor<3>,
        caches: Option<HNetCaches<E, M>>,
        options: &(E::Options, M::Options),
        pad_bs: Option<Tensor<2, Bool>>,
        force_pos: Option<usize>,
        caps: Option<&[Option<ChunkCap>]>,
        routing: &mut Vec<Routing>,
    ) -> (Tensor<3>, Option<Tensor<2, Bool>>, HNetCaches<E, M>) {
        let Some(stage) = self.stages.get(s) else {
            let main = caches.map(|c| c.main);
            let (y_bsd, main) = self.main.forward(x_bsd, main, options.1.clone(), pad_bs);
            return (y_bsd, None, HNetCaches { stages: Vec::new(), main });
        };
        let [batch, _sequence, d_in] = x_bsd.dims();
        let device = x_bsd.device();
        let d = stage.width();
        let cap = caps.map_or(stage.chunk_cap, |slice| slice[s]);
        let down = self.encode_and_route(
            stage,
            x_bsd,
            caches,
            options.0.clone(),
            pad_bs.as_ref(),
            force_pos,
            cap,
            routing,
        );
        let residual_proj = stage.residual_proj.as_ref().expect("decoder stage has residual_proj");
        let residual_bsd = residual_proj.forward(down.xh_bsd.clone());

        // Chunk, run the inner H-Net, and smooth. `z_all` is `[carry, z̄…]`.
        let (z_all_bkd, eff_pad_bs, b_bs, truncated, rest) = if down.plan.len == 0 {
            // No position is kept, so the inner H-Net does not run.
            let rest = down.rest.unwrap_or_else(|| self.fresh_caches_from(s + 1, batch, &device));
            routing.extend((s + 1..self.stages.len()).map(|_| Routing::absent(batch, &device)));
            (
                down.carry_bd.unsqueeze_dim(1),
                down.eff_pad_bs,
                down.b_bs,
                down.self_truncated,
                rest,
            )
        } else {
            let x_inner_bkd = chunk::gather_positions(down.xh_bsd.clone(), down.plan.src_bk.clone());
            let (z_inner_bkd, inner_trunc_bk, rest) = self.forward_from(
                s + 1,
                x_inner_bkd,
                down.rest,
                options,
                down.plan.pad_bk.clone(),
                None,
                caps,
                routing,
            );
            let (eff_pad_bs, b_bs, smooth_pad_bk, truncated) = match inner_trunc_bk {
                Some(inner_eff_pad_bk) => {
                    let (eff_pad_bs, b_bs) = apply_inner_truncation(
                        &down.plan.upto_bs,
                        down.eff_pad_bs,
                        down.b_bs,
                        &inner_eff_pad_bk,
                        &mut routing[down.routing_idx],
                    );
                    (Some(eff_pad_bs), b_bs, Some(inner_eff_pad_bk), true)
                }
                None => (down.eff_pad_bs, down.b_bs, down.plan.pad_bk.clone(), down.self_truncated),
            };
            let p_bk = down.p_bs.clone().gather(1, down.plan.src_bk.clone());
            let zbar_bkd = smooth(
                z_inner_bkd,
                p_bk,
                smooth_pad_bk,
                down.carry_bd.clone(),
                self.smooth_scan_block,
            );
            (
                Tensor::cat(vec![down.carry_bd.unsqueeze_dim(1), zbar_bkd], 1),
                eff_pad_bs,
                b_bs,
                truncated,
                rest,
            )
        };
        // The inner padding holds the state. So the last column is the last
        // real chunk of each row, or the carry for a row with none.
        let smooth_bd = z_all_bkd.clone().narrow(1, down.plan.len, 1).reshape([batch, d]);
        let up_bsd = chunk::upsample(z_all_bkd, down.plan.upto_bs);

        // Dechunk, then decode.
        let (up_bsd, residual_bsd) =
            apply_dechunk_gate(stage.dechunk_gate.as_ref(), &down.xh_bsd, up_bsd, residual_bsd);
        let z_bsd = confident(up_bsd, down.p_bs, b_bs, residual_bsd);
        let decoder = stage.decoder.as_ref().expect("decoder stage has decoder");
        let decoder_norm = stage.decoder_norm.as_ref().expect("decoder stage has decoder_norm");
        let (y_bsd, dec) = decoder.forward(z_bsd, down.dec, options.0.clone(), None, eff_pad_bs.clone());
        let y_bsd = narrow_last(decoder_norm.forward(y_bsd), d_in, stage.down_proj.as_ref());
        let router = down.router.after_positions(down.xh_bsd, eff_pad_bs.as_ref());
        let trunc_out = truncated.then(|| eff_pad_bs.expect("truncated stage has eff_pad_bs"));

        let mut caches = rest;
        caches.stages.insert(
            0,
            HNetStageCache { encoder: down.enc, router, smooth_bd, decoder: dec },
        );
        (y_bsd, trunc_out, caches)
    }
}

impl<E: CausalBlock, M: CausalBlock> HNet<E, M>
where
    E::Options: Clone,
    M::Options: Clone,
{
    /// The step call, on one token of each row: `[batch, d₀]` → the same
    /// shape. `mode` selects how the inner H-Net of each stage runs
    /// ([`StepMode`]). Returns the output, the caches, and one [`Routing`] per
    /// stage (each `[batch, 1]`).
    pub fn step(
        &self,
        x: Tensor<2>,
        caches: Option<HNetCaches<E, M>>,
        mode: StepMode,
    ) -> (Tensor<2>, HNetCaches<E, M>, Vec<Routing>) {
        self.step_with_forced_stage0(x, caches, mode, false)
    }

    /// [`Self::step`] with an option to force `p = 1.0` at stage 0 on every
    /// row.
    pub(crate) fn step_with_forced_stage0(
        &self,
        x: Tensor<2>,
        caches: Option<HNetCaches<E, M>>,
        mode: StepMode,
        force_stage0: bool,
    ) -> (Tensor<2>, HNetCaches<E, M>, Vec<Routing>) {
        assert!(
            self.has_decoders(),
            "HNet::step requires a decoder on every stage. Call HNet::forward_main on a decoder-less H-Net.",
        );
        let [batch, _d] = x.dims();
        let caches = caches.unwrap_or_else(|| self.fresh_caches(batch, &x.device()));
        assert_eq!(caches.stages.len(), self.stages.len(), "one cache per stage");
        let mut routing = Vec::with_capacity(self.stages.len());
        let (y, caches) = self.step_from(0, x, caches, mode, force_stage0, &mut routing);
        (y, caches, routing)
    }

    /// [`Self::step`] from stage `s` inward. `caches` holds the stages from
    /// `s` inward.
    fn step_from(
        &self,
        s: usize,
        x_bd: Tensor<2>,
        caches: HNetCaches<E, M>,
        mode: StepMode,
        force_this: bool,
        routing: &mut Vec<Routing>,
    ) -> (Tensor<2>, HNetCaches<E, M>) {
        let Some(stage) = self.stages.get(s) else {
            let (y_bd, main) = self.main.step(x_bd, caches.main);
            return (y_bd, HNetCaches { stages: Vec::new(), main });
        };
        let [batch, d_in] = x_bd.dims();
        let device = x_bd.device();
        let mut rest = caches;
        let head = rest.stages.remove(0);

        // Encode.
        let x_bd = widen(x_bd, &stage.pad_dimension, stage.up_proj.as_ref());
        let (xh_bd, enc) = stage.encoder.step(x_bd, Some(head.encoder), None);
        let xh_bd = stage.encoder_norm.forward(xh_bd);
        let residual_proj = stage.residual_proj.as_ref().expect("decoder stage has residual_proj");
        let residual_bd = residual_proj.forward(xh_bd.clone());

        // Route.
        let mut p_b = stage.router.step_prob(xh_bd.clone(), &head.router, stage.routing_mode);
        if force_this {
            let all_b = Tensor::<1, Int>::zeros([batch], &device).equal_elem(0);
            p_b = p_b.mask_fill(all_b, 1.0);
        }
        let b_b = p_b.clone().greater_elem(0.5);
        routing.push(Routing {
            prob_bs: p_b.clone().reshape([batch, 1]),
            kept_bs: b_b.clone().reshape([batch, 1]),
            pad_bs: None,
        });
        let router = head.router.after_step(xh_bd.clone());
        let carry_bd = head.smooth_bd;

        // The inner H-Net, on the rows whose token is kept.
        let first = routing.len();
        let (z_bd, mut rest) = match mode {
            StepMode::Masked => {
                let (z_bd, new) = self.step_from(s + 1, xh_bd.clone(), rest.clone(), mode, false, routing);
                (z_bd, select_rows(rest, new, &b_b))
            }
            StepMode::Gathered => {
                let take: Vec<bool> = b_b.clone().int().into_data().iter::<i64>().map(|v| v != 0).collect();
                let idx: Vec<i64> = (0..batch as i64).filter(|&i| take[i as usize]).collect();
                if idx.is_empty() {
                    routing.extend((s + 1..self.stages.len()).map(|_| Routing::absent(batch, &device)));
                    (carry_bd.clone(), rest)
                } else {
                    let r = idx.len();
                    let idx_r = Tensor::<1, Int>::from_data(TensorData::new(idx, [r]), &device);
                    // Row i of the full batch is row i of `[full; sub]`, or the
                    // row of `sub` that holds it.
                    let mut next = batch as i64;
                    let map: Vec<i64> = (0..batch)
                        .map(|i| match take[i] {
                            true => {
                                next += 1;
                                next - 1
                            }
                            false => i as i64,
                        })
                        .collect();
                    let map_b = Tensor::<1, Int>::from_data(TensorData::new(map, [batch]), &device);
                    let x_sub_rd = xh_bd.clone().select(0, idx_r.clone());
                    let rest_sub = gather_rows(rest.clone(), &idx_r);
                    let mut sub_routing = Vec::new();
                    let (z_sub_rd, rest_sub) =
                        self.step_from(s + 1, x_sub_rd, rest_sub, mode, false, &mut sub_routing);
                    routing.extend(sub_routing.into_iter().map(|r| r.merged(&map_b)));
                    let z_bd = Tensor::cat(vec![carry_bd.clone(), z_sub_rd], 0).select(0, map_b.clone());
                    (z_bd, merge_rows(rest, rest_sub, &map_b))
                }
            }
        };
        // The token of a row that was not kept did not reach the stages
        // inward.
        for r in &mut routing[first..] {
            *r = r.clone().reached(&b_b);
        }

        // Smooth, dechunk, decode.
        let zbar_bd = smooth_step(z_bd, p_b.clone(), b_b.clone(), carry_bd);
        let (up_b1d, res_b1d) = apply_dechunk_gate(
            stage.dechunk_gate.as_ref(),
            &xh_bd.unsqueeze_dim(1),
            zbar_bd.clone().unsqueeze_dim(1),
            residual_bd.unsqueeze_dim(1),
        );
        let z_bd = confident(
            up_b1d,
            p_b.reshape([batch, 1]),
            b_b.reshape([batch, 1]),
            res_b1d,
        )
        .squeeze_dim(1);
        let decoder = stage.decoder.as_ref().expect("decoder stage has decoder");
        let decoder_norm = stage.decoder_norm.as_ref().expect("decoder stage has decoder_norm");
        let (y_bd, dec) = decoder.step(z_bd, Some(head.decoder), None);
        let y_bd = narrow_last(decoder_norm.forward(y_bd), d_in, stage.down_proj.as_ref());

        rest.stages.insert(0, HNetStageCache { encoder: enc, router, smooth_bd: zbar_bd, decoder: dec });
        (y_bd, rest)
    }
}

impl Routing {
    /// This routing of a gathered sub-batch, written back into the full
    /// batch: row `i` reads row `map_b[i]` of `[absent rows; sub-batch]`.
    fn merged(self, map_b: &Tensor<1, Int>) -> Self {
        let [batch] = map_b.dims();
        let [rows, sequence] = self.prob_bs.dims();
        let device = self.prob_bs.device();
        let merge_f = |sub: Tensor<2>, fill: f32| {
            Tensor::cat(vec![Tensor::full([batch, sequence], fill, &device), sub], 0).select(0, map_b.clone())
        };
        let merge_b = |sub: Tensor<2, Bool>, fill: f32| merge_f(sub.float(), fill).greater_elem(0.5);
        let pad_sub = self.pad_bs.unwrap_or_else(|| Tensor::<2>::zeros([rows, sequence], &device).greater_elem(0.5));
        Self {
            prob_bs: merge_f(self.prob_bs, 0.0),
            kept_bs: merge_b(self.kept_bs, 0.0),
            pad_bs: Some(merge_b(pad_sub, 1.0)),
        }
    }

    /// This routing with every row where `reached_b` is `false` marked absent
    /// (and not kept).
    fn reached(self, reached_b: &Tensor<1, Bool>) -> Self {
        let [batch, sequence] = self.prob_bs.dims();
        let reached_bs = reached_b.clone().reshape([batch, 1]).expand([batch, sequence]);
        let absent_bs = reached_bs.clone().bool_not();
        Self {
            prob_bs: self.prob_bs,
            kept_bs: self.kept_bs.bool_and(reached_bs),
            pad_bs: Some(match self.pad_bs {
                Some(pad_bs) => pad_bs.bool_or(absent_bs),
                None => absent_bs,
            }),
        }
    }
}
