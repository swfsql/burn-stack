//! Cross-entropy loss accepting floating-point target distributions.
//!
//! A lighter form of [`burn::nn::loss::CrossEntropyLoss`]: it takes soft
//! float targets (one-hot, soft labels, or raw logits) rather than integer
//! class indices, and drops padding/weights/label-smoothing.  `output_logits`
//! and `target_logits` control whether the loss normalises each side
//! (log-softmax / softmax) first.
//!
//! An f16 or bf16 input computes in f32, with the `ε` of f32, and the loss
//! has the dtype of the input. f32 and f64 compute in their own dtype, with
//! their own `ε`.

use crate::utils::{div_eps, downcast, upcast};
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::einsum;

/// Configuration to create a [`CrossEntropyLoss`] using the [`CrossEntropyLossConfig::init`].
#[derive(Config, Debug)]
pub struct CrossEntropyLossConfig {
    /// Treat the outputs as logits, applying log-softmax when computing the loss.
    ///
    /// When `false`, the loss takes the outputs as probabilities (e.g. post-softmax).
    #[config(default = true)]
    pub output_logits: bool,

    /// Treat the targets as logits, applying softmax to normalize them before computing the loss.
    ///
    /// When `false`, the loss takes the targets as a valid probability distribution already
    /// (e.g. one-hot or soft labels that sum to 1).
    #[config(default = false)]
    pub target_logits: bool,
}

impl CrossEntropyLossConfig {
    /// Initialize [`CrossEntropyLoss`].
    pub fn init(&self) -> CrossEntropyLoss {
        CrossEntropyLoss {
            output_logits: self.output_logits,
            target_logits: self.target_logits,
        }
    }
}

/// Calculate the cross-entropy loss from the output logits and the targets.
///
/// Unlike the full [`burn::nn::loss::CrossEntropyLoss`], this loss accepts
/// floating-point targets (e.g. one-hot, soft label distributions, or un-normalized logits)
/// rather than integer class indices. It also omits padding, per-class weights, and label
/// smoothing.
///
/// Create it with [`CrossEntropyLossConfig`].
#[derive(Module, Debug)]
pub struct CrossEntropyLoss {
    /// Treat the outputs as logits.
    pub output_logits: bool,
    /// Treat the targets as logits.
    pub target_logits: bool,
}

impl CrossEntropyLoss {
    /// Compute the criterion on the output tensor.
    ///
    /// # Shapes
    ///
    /// - logits: `[batch_size, num_classes]`
    /// - targets: `[batch_size, num_classes]`
    ///
    /// The subscripts: `b` is `batch_size`, and `c` is `num_classes`.
    pub fn forward(&self, logits: Tensor<2>, targets: Tensor<2>) -> Tensor<1> {
        let (logits, half) = upcast(logits);
        let targets = targets.cast(logits.dtype());
        let log_probs_bc = if self.output_logits {
            // Numerically stable via log-softmax
            log_softmax(logits, 1)
        } else {
            // The outputs are probabilities. eps *inside* the log floors both
            // the value and the `1/x` backward for a zero-probability class
            // (as the log(0) of BCE does). This eps is the `div_eps` of the
            // dtype that the loss computes in. In f16, the `div_eps` of f16
            // (`7.1e-4`) would floor every probability below it.
            let eps = div_eps(logits.dtype());
            (logits + eps).log()
        };

        let targets_bc = if self.target_logits {
            softmax(targets, 1)
        } else {
            targets
        };

        downcast(einsum!("bc,bc->b", targets_bc, log_probs_bc).mean().neg(), half)
    }
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
