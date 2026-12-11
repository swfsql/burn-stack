//! The routing module of H-Net: it marks chunk starts or chunk ends.
//!
//! ```text
//!   pₜ = ½·(1 − cos(W_q x̂ₜ₋₁, W_k x̂ₜ)) ∈ [0, 1]      bₜ = [pₜ > ½]
//! ```
//!
//! `x̂` is the output of the encoder. A position is kept (`bₜ = 1`) when its
//! `x̂` turns away from the `x̂` of the position before it. [`RoutingMode`]
//! pairs the marked chunk edge with the kept position (ADR-0014):
//!
//! - [`RoutingMode::Start`]: `bₜ = 1` marks a chunk start and keeps `t`. A
//!   fresh row has no position before position 0, so `p₀ = 1`.
//! - [`RoutingMode::End`]: `bₜ = 1` marks a chunk end and keeps `t`. A fresh
//!   row forces no position 0. Positions before the first chunk end read the
//!   initial smooth vector `z̄₀`.
//!
//! The paper writes `q` on the current position and `k` on the previous
//! position. The reference code (and this module) projects the previous
//! position with `W_q` and the current position with `W_k`. Both maps are
//! learnable and start as the identity, so the two forms span the same
//! function class. The reference also decides `p > ½`, not `p ≥ ½`, in both
//! `forward` and `step`.
//!
//! The router has a state: the `x̂` of the last position, and whether the row
//! saw a token at all ([`RouterCache`]). So a `forward` of one window and a
//! `step` both continue a sequence where the previous call stopped.

use crate::utils::{div_eps, downcast, upcast};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;

/// Paired routing mode of an H-Net stage (ADR-0014).
///
/// Both modes keep the marked position (`t`), so a step adds no latency and
/// needs no upsample shift.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RoutingMode {
    /// Mark chunk starts and keep position `t`. A fresh row forces `p₀ = 1`.
    #[default]
    Start,
    /// Mark chunk ends and keep position `t`. A fresh row forces no position 0
    /// and reads the initial smooth vector `z̄₀` before the first chunk end.
    End,
}

/// The routing module: two `d_model × d_model` maps, no bias, identity at
/// init. So at init, `pₜ` is the cosine distance of two adjacent encoder
/// outputs.
#[derive(Module, Debug)]
pub struct Router {
    /// The map of the previous position (`W_q`).
    pub q_proj: Linear,
    /// The map of the current position (`W_k`).
    pub k_proj: Linear,
}

impl Router {
    /// A router of width `d_model` with identity maps.
    pub fn init(d_model: usize, device: &Device) -> Self {
        let identity = || {
            let mut linear = LinearConfig::new(d_model, d_model).with_bias(false).init(device);
            // `Param::map` reads the flag again from the tensor that it gets.
            linear.weight = linear
                .weight
                .map(|w| Tensor::eye(d_model, &w.device()).set_require_grad(w.is_require_grad()));
            linear
        };
        Self { q_proj: identity(), k_proj: identity() }
    }

    /// `pₜ` for every position of `x_bsd`, continued from `cache`. Under
    /// [`RoutingMode::Start`], a row that saw no token before this call gets
    /// `p₀ = 1`. Under [`RoutingMode::End`], position 0 is not forced.
    pub fn probs(&self, x_bsd: Tensor<3>, cache: &RouterCache, mode: RoutingMode) -> Tensor<2> {
        let [batch, sequence, _d_model] = x_bsd.dims();
        // The previous vector of each position: the cached vector, then the
        // vectors of all positions but the last.
        let cached_b1d = cache.last_bd.clone().unsqueeze_dim(1);
        let prev_bsd = match sequence {
            1 => cached_b1d,
            _ => Tensor::cat(vec![cached_b1d, x_bsd.clone().narrow(1, 0, sequence - 1)], 1),
        };
        let p_bs = cos_distance(self.q_proj.forward(prev_bsd), self.k_proj.forward(x_bsd));
        match mode {
            RoutingMode::Start => {
                // `p₀ = 1` where the row is new. Only column 0 can hold the
                // first token.
                let fresh_b1 = cache.seen_b.clone().lower_elem(0.5).reshape([batch, 1]);
                let first_bs = Tensor::<1, Int>::arange(0..sequence as i64, &p_bs.device())
                    .reshape([1, sequence])
                    .equal_elem(0)
                    .expand([batch, sequence]);
                let force_bs = first_bs.bool_and(fresh_b1.expand([batch, sequence]));
                p_bs.mask_fill(force_bs, 1.0)
            }
            RoutingMode::End => p_bs,
        }
    }

    /// `p` of the new token `x_bd` of each row, continued from `cache`.
    pub fn step_prob(&self, x_bd: Tensor<2>, cache: &RouterCache, mode: RoutingMode) -> Tensor<1> {
        let p_bs = cos_distance(
            self.q_proj.forward(cache.last_bd.clone()).unsqueeze_dim(1),
            self.k_proj.forward(x_bd).unsqueeze_dim(1),
        );
        let [batch, 1] = p_bs.dims() else { unreachable!() };
        let p_b = p_bs.reshape([batch]);
        match mode {
            RoutingMode::Start => {
                let fresh_b = cache.seen_b.clone().lower_elem(0.5);
                p_b.mask_fill(fresh_b, 1.0)
            }
            RoutingMode::End => p_b,
        }
    }
}

/// `½·(1 − cos(q, k))` along the last axis, clamped to `[0, 1]`. It
/// divides each vector by `max(‖v‖, ε)`, as `F.normalize` does. It computes in
/// f32 when the inputs are f16/bf16.
///
/// The clamp is on `‖v‖²`, before the square root. A zero vector (the cached
/// vector of a new row) then gets a finite derivative. The derivative of `√0`
/// is infinite, and `0·∞` would put a NaN into the gradient.
fn cos_distance(q_bsd: Tensor<3>, k_bsd: Tensor<3>) -> Tensor<2> {
    let (q_bsd, dtype) = upcast(q_bsd);
    let (k_bsd, _) = upcast(k_bsd);
    let eps = div_eps(q_bsd.dtype());
    let norm = |v: Tensor<3>| v.clone() / v.square().sum_dim(2).clamp_min(eps * eps).sqrt();
    let cos_bs1 = (norm(q_bsd) * norm(k_bsd)).sum_dim(2);
    let [batch, sequence, 1] = cos_bs1.dims() else { unreachable!() };
    let p_bs = ((cos_bs1.neg() + 1.0) * 0.5).clamp(0.0, 1.0).reshape([batch, sequence]);
    downcast(p_bs, dtype)
}

/// The state of a [`Router`] between calls.
#[derive(Clone, Debug)]
pub struct RouterCache {
    /// The encoder output `x̂` at the last real token of each row,
    /// `[batch, d_model]`.
    pub last_bd: Tensor<2>,
    /// `1` where the row saw a real token, else `0`, `[batch]`. A float (not
    /// a bool), so that a captured step can write it back in place.
    pub seen_b: Tensor<1>,
}

impl RouterCache {
    /// The state of `batch` rows that saw no token.
    pub fn zeros(batch: usize, d_model: usize, device: &Device) -> Self {
        Self {
            last_bd: Tensor::zeros([batch, d_model], device),
            seen_b: Tensor::zeros([batch], device),
        }
    }

    /// The state after the positions `x_bsd` of a `forward`. `pad_bs` (right
    /// padding, `None` ⇒ none) marks the absent positions. A row with no real
    /// token keeps its state.
    pub(crate) fn after_positions(self, x_bsd: Tensor<3>, pad_bs: Option<&Tensor<2, Bool>>) -> Self {
        let [batch, sequence, d_model] = x_bsd.dims();
        let Some(pad_bs) = pad_bs else {
            let last_bd = x_bsd.narrow(1, sequence - 1, 1).reshape([batch, d_model]);
            return Self { seen_b: self.seen_b.ones_like(), last_bd };
        };
        let len_b = pad_bs.clone().bool_not().int().sum_dim(1).reshape([batch]);
        let has_b = len_b.clone().greater_elem(0);
        let idx_b11 = (len_b - 1).clamp_min(0).reshape([batch, 1, 1]);
        let x_last_bd = x_bsd
            .gather(1, idx_b11.expand([batch, 1, d_model]))
            .reshape([batch, d_model]);
        let has_bd = has_b.clone().reshape([batch, 1]).expand([batch, d_model]);
        Self {
            last_bd: self.last_bd.mask_where(has_bd, x_last_bd),
            seen_b: self.seen_b.mask_fill(has_b, 1.0),
        }
    }
}

/// What the router of one stage decided in one call.
///
/// A training loop reads it for the ratio loss ([`Self::ratio_loss`]), and a
/// sampler reads it to show each kept position (chunk start or chunk end).
#[derive(Clone, Debug)]
pub struct Routing {
    /// `pₜ`, `[batch, sequence]`.
    pub prob_bs: Tensor<2>,
    /// `bₜ = [pₜ > ½]`, `[batch, sequence]`: `true` at each kept position
    /// (chunk start in `Start` mode, chunk end in `End` mode). It is `false`
    /// on every absent position.
    pub kept_bs: Tensor<2, Bool>,
    /// The absent positions of this stage, `[batch, sequence]` (`None` ⇒
    /// none): the padding of the call. A position is also absent when its
    /// token did not reach this stage (the outer stage did not keep it). This
    /// occurs in a `step`, and in a `forward` that no token of this stage
    /// reached.
    pub pad_bs: Option<Tensor<2, Bool>>,
}

impl Routing {
    /// A stage that no token reached in a call (every position absent).
    pub(crate) fn absent(batch: usize, device: &Device) -> Self {
        Self {
            prob_bs: Tensor::zeros([batch, 1], device),
            kept_bs: Tensor::<2, Int>::zeros([batch, 1], device).equal_elem(1),
            pad_bs: Some(Tensor::<2, Int>::zeros([batch, 1], device).equal_elem(0)),
        }
    }

    /// `(F, G)`, each `[1]`: the share of the real tokens that are kept
    /// positions, and the mean `p` over the real tokens. A call with no real
    /// token gives `0`.
    pub fn fractions(&self) -> (Tensor<1>, Tensor<1>) {
        let kept_bs = self.kept_bs.clone().float();
        match &self.pad_bs {
            None => (kept_bs.mean(), self.prob_bs.clone().mean()),
            Some(pad_bs) => {
                let real_bs = pad_bs.clone().bool_not().float();
                let n = real_bs.clone().sum().clamp_min(1.0);
                let f = kept_bs.sum() / n.clone();
                let g = (self.prob_bs.clone() * real_bs).sum() / n;
                (f, g)
            }
        }
    }

    /// The ratio loss of the paper, toward a mean chunk length of `target`
    /// positions (`N > 1`), `[1]`:
    ///
    /// ```text
    ///   L = N/(N−1) · ((N−1)·F·G + (1−F)·(1−G))
    /// ```
    ///
    /// `F` has no gradient (it counts decisions). `G` carries the gradient to
    /// the router. At `F = G = 1/N`, `L = 1`. The reference weights it by
    /// `α = 0.03` per stage, beside the language-model loss.
    pub fn ratio_loss(&self, target: f64) -> Tensor<1> {
        assert!(target > 1.0, "the target chunk length must be above 1 position, got {target}");
        let (f, g) = self.fractions();
        let a = f.clone() * g.clone() * (target - 1.0);
        let b = (f.neg() + 1.0) * (g.neg() + 1.0);
        (a + b) * (target / (target - 1.0))
    }
}
