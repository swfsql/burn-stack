//! GELU activation: `gelu(x) = x · Φ(x)`, with optional
//! [`ActivationBias`](crate::modules::ActivationBias).

use super::bias::ActivationBias;
use burn::prelude::*;

/// GELU activation module with optional post-activation bias correction.
#[derive(Module, Debug, Default)]
pub struct Gelu {
    /// Optional post-activation bias correction ([`ActivationBias`]).
    #[module(skip)]
    pub bias: Option<ActivationBias>,
}

impl Gelu {
    /// Create an unshifted GELU module.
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

    /// Create a GELU module with the fixed shift [`ActivationBias::GELU_SHIFT`].
    pub fn fixed_bias() -> Self {
        Self::new().with_bias(Some(ActivationBias::fixed_gelu()))
    }

    /// Create a GELU module with [`ActivationBias::Adaptive`].
    pub fn adaptive() -> Self {
        Self::new().with_bias(Some(ActivationBias::Adaptive))
    }

    /// Apply the activation to `input`.
    ///
    /// # Shapes
    ///
    /// - input: `[..., any]`
    /// - output: `[..., any]`
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        let y = burn::tensor::activation::gelu(input);
        ActivationBias::apply_opt(self.bias, y)
    }
}
