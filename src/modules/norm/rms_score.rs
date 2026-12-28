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
/// `[‥, n, 1]`.
///
/// `x_nd` is `[‥, n, d]`: `n` items (the streams of an MGR pool) of width `d`.
/// The query `w_ud` is `[‥, 1, d]`. Its axis `u` must have size 1, and its
/// leading axes broadcast against those of `x_nd`. `scale` is the `1/√width`
/// temperature of the query. An f16 or bf16 input computes in f32, the dot
/// product included.
pub fn normed_score<const D: usize>(x_nd: Tensor<D>, w_ud: Tensor<D>, scale: f64) -> Tensor<D> {
    assert_eq!(w_ud.dims()[D - 2], 1, "the query of a normed score has a unit item axis");
    let (x_nd, half) = upcast(x_nd);
    let w_ud = match half {
        Some(_) => w_ud.cast(FloatDType::F32),
        None => w_ud,
    };
    let dot_nu: Tensor<D> = einsum!("...nd,...ud->...nu", x_nd.clone(), w_ud);
    downcast(dot_nu * scale / rms(x_nd), half)
}

/// `1/√width`: the temperature that keeps a `width`-wide dot product `O(1)`.
pub fn score_scale(width: usize) -> f64 {
    (width as f64).powf(-0.5)
}
