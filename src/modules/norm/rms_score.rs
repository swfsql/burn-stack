//! The RMSNorm-then-dot **score**: a parameter-free RMS normalisation folded
//! into a dot product against a learnable query.
//!
//! It is the scoring primitive of
//! [`MultiGateResidual`](crate::modules::MultiGateResidual), which scores the
//! residual *streams* that it pools. It is public for a downstream container
//! that mixes some other set of parallel items (a pool of streaming caches,
//! for example). Such a container can weight its items by the same rule, not
//! by a new projection from `d_model`. A query dotted against RMS-normalised
//! *content* is scale-free in the content and needs no temperature. The
//! normalisation fixes the scale at which the query reads, and the query
//! itself learns how sharp the resulting mixture is.
//!
//! The RMS denominator is constant along the feature axis, so
//! [`normed_score`](crate::modules::normed_score) folds it *out* of the
//! reduction. It never materialises the full-width normalised tensor, and
//! computes exactly `Σ_feat(rms_norm(x) · w) · scale`.

use super::rms;
use crate::utils::{downcast, upcast};
use burn::prelude::*;
use burn::tensor::{FloatDType, einsum};

/// The parameter-free RMS denominator `d(x) ∈ [‥, 1]` such that the RMSNorm
/// (matching [`RmsNorm`] math with `γ ≡ 1`) is `x / d(x)`, shape `[‥, 1]`.
///
/// As in [`RmsNorm`], an f16 or bf16 input computes in f32. The result is in
/// the dtype of `x`.
///
/// [`RmsNorm`]: crate::modules::RmsNorm
pub fn rms_denom<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let (x, half) = upcast(x);
    downcast(rms(x), half)
}

/// The RMSNorm-then-dot score `scale · Σ_feat(x · w) / rms(x)`, shape
/// `[‥, 1]`.
///
/// `x` is `[‥, d]`, with `D ≥ 1`. `w` has the same rank, and is full width on
/// the feature axis `d` (`D-1`). On each other axis, `w` has the size of `x`
/// or size 1, which broadcasts. `scale` is the `1/√width` temperature of the
/// query. An f16 or bf16 input computes in f32, the dot product included.
///
/// The subscript `u` is the unit axis of the result. It comes from `scale`
/// as a `[1]` tensor.
pub fn normed_score<const D: usize>(x: Tensor<D>, w: Tensor<D>, scale: f64) -> Tensor<D> {
    let (x, half) = upcast(x);
    let w = match half {
        Some(_) => w.cast(FloatDType::F32),
        None => w,
    };
    let scale_u = Tensor::<1>::full([1], scale, (&x.device(), x.dtype()));
    let dot_u: Tensor<D> = einsum!("...d,...d,u->...u", x.clone(), w, scale_u);
    downcast(dot_u / rms(x), half)
}

/// `1/√width`: the temperature that keeps a `width`-wide dot product `O(1)`.
pub fn score_scale(width: usize) -> f64 {
    (width as f64).powf(-0.5)
}
