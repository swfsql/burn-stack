//! Sigmoid activation: `sigmoid(x) = 1 / (1 + exp(−x))`, with optional
//! [`ActivationBias`](crate::modules::ActivationBias).

use super::bias::ActivationBias;
use burn::prelude::*;

/// Sigmoid activation module with optional post-activation bias correction.
#[derive(Module, Debug, Default)]
pub struct Sigmoid {
    /// Optional post-activation bias correction ([`ActivationBias`]).
    #[module(skip)]
    pub bias: Option<ActivationBias>,
}

impl Sigmoid {
    /// Create an unshifted Sigmoid module.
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

    /// Create a Sigmoid module with the fixed shift
    /// [`ActivationBias::SIGMOID_SHIFT`].
    pub fn fixed_bias() -> Self {
        Self::new().with_bias(Some(ActivationBias::fixed_sigmoid()))
    }

    /// Create a Sigmoid module with [`ActivationBias::Adaptive`].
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
        let y = burn::tensor::activation::sigmoid(input);
        ActivationBias::apply_opt(self.bias, y)
    }
}
