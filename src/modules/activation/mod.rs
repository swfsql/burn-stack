/// Post-activation bias correction ([`bias::ActivationBias`]).
pub mod bias;
/// GELU activation with optional bias correction.
pub mod gelu;
/// Numerically-stable log-sigmoid (fp16-aware).
pub mod log_sigmoid;
/// ReLU activation with optional bias correction.
pub mod relu;
/// Sigmoid activation with optional bias correction.
pub mod sigmoid;
/// SiLU activation (fp16-aware) with optional bias correction.
pub mod silu;
/// Softplus activation (fp16-aware).
pub mod softplus;
/// Hyperbolic tangent activation with optional bias correction.
pub mod tanh;

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
