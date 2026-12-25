//! Post-activation bias correction (Peng et al., 2026).
//!
//! Nonlinear activation functions with positive expectation shift the mean of
//! each layer output away from zero. Subtracting that bias improves
//! optimization stability across architectures:
//!
//! - [`ActivationBias::Fixed`](crate::modules::ActivationBias::Fixed)`(b)`:
//!   `φ(z) − b` (paper §2 and Appendix A). The constants on
//!   [`ActivationBias`](crate::modules::ActivationBias) give the analytical or
//!   numerical values under `Z ~ N(0, 1/3)`.
//! - [`ActivationBias::Adaptive`](crate::modules::ActivationBias::Adaptive):
//!   `φ(z) − mean(φ(z), axis = D − 1)` (paper §4). Subtracts the live mean
//!   across the last axis (channels) at each position.
//!
//! Both modes act point-wise in the sequence axis. Causal `forward` and `step`
//! produce identical outputs and require no cache state.

use crate::utils::{downcast, upcast};
use burn::prelude::*;

/// Post-activation bias correction applied after a nonlinear activation.
///
/// Wrap this type in `Option<ActivationBias>` on config structs so `None`
/// keeps the unshifted activation and preserves backward-compatible JSON
/// loading.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ActivationBias {
    /// Subtract a fixed scalar `b` from the activation output: `φ(z) − b`.
    Fixed(f64),
    /// Subtract the mean along the last axis (`D - 1`) at each position:
    /// `φ(z) − mean(φ(z), axis = D − 1)`.
    Adaptive,
}

impl ActivationBias {
    /// Fixed shift for ReLU under `Z ~ N(0, 1/3)`: `1 / √(6π)`.
    pub const RELU_SHIFT: f64 = 0.230_329_432_980_890_34;
    /// Fixed shift for GELU under `Z ~ N(0, 1/3)`: `1 / √(24π)`.
    pub const GELU_SHIFT: f64 = 0.115_164_716_490_445_17;
    /// Fixed shift for SiLU (Swish) under `Z ~ N(0, 1/3)`: `E[Z · σ(Z)]`.
    pub const SILU_SHIFT: f64 = 0.077_334_340_672_340_2;
    /// Fixed shift for tanh under `Z ~ N(0, 1/3)`: `0`.
    pub const TANH_SHIFT: f64 = 0.0;
    /// Fixed shift for sigmoid under `Z ~ N(0, 1/3)`: `0.5`.
    pub const SIGMOID_SHIFT: f64 = 0.5;

    /// Fixed shift for ReLU ([`Self::RELU_SHIFT`]).
    pub const fn fixed_relu() -> Self {
        Self::Fixed(Self::RELU_SHIFT)
    }

    /// Fixed shift for GELU ([`Self::GELU_SHIFT`]).
    pub const fn fixed_gelu() -> Self {
        Self::Fixed(Self::GELU_SHIFT)
    }

    /// Fixed shift for SiLU ([`Self::SILU_SHIFT`]).
    pub const fn fixed_silu() -> Self {
        Self::Fixed(Self::SILU_SHIFT)
    }

    /// Alias for [`Self::fixed_silu`] (Swish in Peng et al., 2026).
    pub const fn fixed_swish() -> Self {
        Self::fixed_silu()
    }

    /// Fixed shift for tanh ([`Self::TANH_SHIFT`]).
    pub const fn fixed_tanh() -> Self {
        Self::Fixed(Self::TANH_SHIFT)
    }

    /// Fixed shift for sigmoid ([`Self::SIGMOID_SHIFT`]).
    pub const fn fixed_sigmoid() -> Self {
        Self::Fixed(Self::SIGMOID_SHIFT)
    }

    /// Check that any fixed shift value is finite.
    ///
    /// # Panics
    /// If [`Self::Fixed`] holds a non-finite value (`NaN` or `±Inf`).
    pub fn validate(self) {
        if let Self::Fixed(shift) = self {
            assert!(
                shift.is_finite(),
                "ActivationBias::Fixed shift must be finite, got {shift}",
            );
        }
    }

    /// Apply this bias correction to the post-activation tensor `y`.
    ///
    /// [`Self::Adaptive`] computes the mean along axis `D - 1` in f32 when `y`
    /// is f16 or bf16.
    pub fn apply<const D: usize>(self, y: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Fixed(shift) => {
                if shift == 0.0 {
                    y
                } else {
                    y.sub_scalar(shift)
                }
            }
            Self::Adaptive => {
                let (y_up, half) = upcast(y);
                let mean = y_up.clone().mean_dim(D - 1);
                downcast(y_up - mean, half)
            }
        }
    }

    /// Apply `bias` to `y` when `Some`, or return `y` unchanged when `None`.
    pub fn apply_opt<const D: usize>(bias: Option<Self>, y: Tensor<D>) -> Tensor<D> {
        match bias {
            Some(bias) => bias.apply(y),
            None => y,
        }
    }
}
