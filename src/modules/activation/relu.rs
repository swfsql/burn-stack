//! ReLU activation: `relu(x) = max(0, x)`, with optional
//! [`ActivationBias`](crate::modules::ActivationBias).

use super::bias::ActivationBias;
use burn::prelude::*;

/// ReLU activation module with optional post-activation bias correction.
#[derive(Module, Debug, Default)]
pub struct Relu {
    /// Optional post-activation bias correction ([`ActivationBias`]).
    #[module(skip)]
    pub bias: Option<ActivationBias>,
}

impl Relu {
    /// Create an unshifted ReLU module.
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

    /// Create a ReLU module with the fixed shift [`ActivationBias::RELU_SHIFT`].
    pub fn fixed_bias() -> Self {
        Self::new().with_bias(Some(ActivationBias::fixed_relu()))
    }

    /// Create a ReLU module with [`ActivationBias::Adaptive`].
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
        let y = burn::tensor::activation::relu(input);
        ActivationBias::apply_opt(self.bias, y)
    }
}
