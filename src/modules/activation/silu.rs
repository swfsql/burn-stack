//! SiLU (a.k.a. swish) activation: `silu(x) = x · sigmoid(x)`.
//!
//! Implemented as `x / (1 + exp(−x))`, which is fp16-aware (no separate
//! `sigmoid` op). The gating branches of this crate use it, with optional
//! post-activation bias correction
//! ([`ActivationBias`](crate::modules::ActivationBias)).

use super::bias::ActivationBias;
use burn::prelude::*;

/// SiLU activation module: `silu(x) = x · sigmoid(x) = x / (1 + exp(−x))`,
/// with optional post-activation bias correction.
#[derive(Module, Debug, Default)]
pub struct Silu {
    /// Optional post-activation bias correction ([`ActivationBias`]).
    #[module(skip)]
    pub bias: Option<ActivationBias>,
}

impl Silu {
    /// Create an unshifted SiLU module.
    pub fn new() -> Self {
        Self { bias: None }
    }

    /// Set the post-activation bias correction ([`ActivationBias`]).
    pub fn with_bias(mut self, bias: Option<ActivationBias>) -> Self {
        if let Some(b) = bias {
            b.validate();
        }
        self.bias = bias;
        self
    }

    /// Create a SiLU module with the fixed shift [`ActivationBias::SILU_SHIFT`].
    pub fn fixed_bias() -> Self {
        Self::new().with_bias(Some(ActivationBias::fixed_silu()))
    }

    /// Create a SiLU module with [`ActivationBias::Adaptive`].
    pub fn adaptive() -> Self {
        Self::new().with_bias(Some(ActivationBias::Adaptive))
    }

    /// Applies the forward pass on the input tensor.
    ///
    /// # Shapes
    ///
    /// - input: `[..., any]`
    /// - output: `[..., any]`
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        // silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
        let y = input.clone() / ((-input).exp() + 1.0);
        ActivationBias::apply_opt(self.bias, y)
    }
}
