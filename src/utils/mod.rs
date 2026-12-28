//! # Shared utilities
//!
//! The lower-level plumbing under the composition modules:
//!
//! - layer schedules and the gradient horizon (`schedule`), and untied
//!   parameters (`untied`),
//! - class markers (`class`), right-padded batches (`padding`) and packed
//!   rows (`packing`),
//! - the custom-backward helpers that a block family needs to register its own
//!   memory-efficient backwards (`backend_macros` / `recompute_node` / `fprim`
//!   / `f_einsum`),
//! - no-grad regions (`detach`) and the captured step (`capture`),
//! - the whole-model init policy (`init`) and the LR schedules (`scheduler`),
//! - the per-dtype numerical constants below.

use burn::prelude::ToElement;
use burn::tensor::{DType, FloatDType, Tensor};

/// `impl_backend_ext_for_burn_backends!`: the per-backend `BackendExt` impls
/// with the default body.
#[macro_use]
pub mod backend_macros;
/// The captured step: a call of a fixed shape that the backend records once
/// and then replays, with its caches written back in place.
pub mod capture;
/// Class markers: the learnable class tokens and class latents that the
/// containers splice into a sequence.
pub mod class;
/// Detach a module's parameters, so a no-grad prefix builds no autodiff graph.
pub mod detach;
/// `f_einsum!`: one einsum equation on `F` operands, planned once for each
/// call site and run with the primitive ops of the backend.
pub mod f_einsum;
/// Rank-tagged `FloatTensor` primitive wrapper mirroring the `Tensor` method
/// API, used by custom-backward gradient math.
pub mod fprim;
/// A whole-model init policy, applied to a module after its build.
pub mod init;
/// Packed rows: several segments one after another in each row, each from a
/// reset, with reserved opening slots for the class latents.
pub mod packing;
/// Right-padded batches: which positions are padding, and the place of each
/// position in the sequence of its own row after each class-marker splice.
pub mod padding;
/// The recompute node: one autodiff node for a custom backward with two
/// outputs.
#[cfg(feature = "autodiff")]
pub mod recompute_node;
/// Layer schedules (the real layer of each virtual layer), applications and
/// the gradient horizon.
pub mod schedule;
/// LR schedules: cosine annealing with a warmup, constant, a linear ramp, and
/// a chain of LR schedules.
pub mod scheduler;
/// The test device, dtype-aware tolerances and comparisons, a guard that
/// fixes the random draws, and the gradient-comparison macros used across the
/// test suites.
#[cfg(any(test, feature = "test-helpers"))]
pub mod test_helpers;
/// Untied parameters: a real layer holds them once for each of its
/// applications.
pub mod untied;

pub use capture::{CapturedStep, StepInput};
#[cfg(feature = "autodiff")]
pub use capture::Weights;
pub use class::{ClassCursor, ClassCursors, ClassLatent, ClassToken};
pub use detach::detach_params;
pub use init::InitPolicy;
pub use packing::Packed;
pub use padding::Padding;
pub use schedule::{Applications, GradHorizon, Schedule};
pub use untied::UntiedParam;
pub use scheduler::{ConstantLr, CosineAnnealingLr, LinearLr, Lr, LrLink};

/// A small `dtype`-specific epsilon for safe division (`x / (y + eps)`),
/// returned as `f32`.
///
/// The value of each float format is the geometric mean (average in log10
/// space) of two reference magnitudes:
///
/// - a scaled function of the minimum exponent of the format,
/// - the machine epsilon of the format.
///
/// For each of f64/f32/f16/bf16, this places `eps` well above the
/// denormal/underflow floor, and keeps it negligible relative to typical
/// activations. The comments in the code note the resulting constants.
/// `dtype` is the runtime float dtype of the tensor to divide (e.g.
/// `x.dtype()`). Panics on non-float dtypes.
pub fn div_eps(dtype: DType) -> f32 {
    match dtype {
        // 4.0693917e-16
        DType::F64 => {
            let raw_exp = -(-f64::MIN_EXP as f32 * 2.3f32).powf(0.35f32);
            let eps_exp = (f64::EPSILON as f32).log10();
            let avg = (raw_exp + eps_exp) / 2f32;
            10f32.powf(avg)
        }
        // 8.1584695e-8
        DType::F32 | DType::Flex32 => {
            let raw_exp = -(-f32::MIN_EXP as f32 * 2.3f32).powf(0.35f32);
            let eps_exp = f32::EPSILON.log10();
            let avg = (raw_exp + eps_exp) / 2f32;
            10f32.powf(avg)
        }
        // 7.1209995e-4
        DType::F16 => {
            let raw_exp = -(-burn::tensor::f16::MIN_EXP.to_f32() * 2.3f32).powf(0.35f32);
            let eps_exp = burn::tensor::f16::EPSILON.to_f32().log10();
            let avg = (raw_exp + eps_exp) / 2f32;
            10f32.powf(avg)
        }
        // 2.0885676e-5
        DType::BF16 => {
            let raw_exp = -(-burn::tensor::bf16::MIN_EXP.to_f32() * 2.3f32).powf(0.35f32);
            let eps_exp = burn::tensor::bf16::EPSILON.to_f32().log10();
            let avg = (raw_exp + eps_exp) / 2f32;
            10f32.powf(avg)
        }
        DType::I64
        | DType::I32
        | DType::I16
        | DType::I8
        | DType::U64
        | DType::U32
        | DType::U16
        | DType::U8
        | DType::Bool(_) => {
            unreachable!()
        }
        DType::QFloat(_) => {
            unimplemented!()
        }
    }
}

/// `x` in the dtype that a precision-sensitive computation (a norm, a loss,
/// the sampler) runs in. The second output is the dtype of `x`, if the result
/// must have that dtype again.
///
/// f16 and bf16 go to f32. f32 and f64 stay as they are. The `ε` of such a
/// computation is the [`div_eps`] of the dtype that it runs in. So an f16,
/// bf16 or f32 input computes the same function, and an f64 input computes it
/// in f64.
pub(crate) fn upcast<const D: usize>(x: Tensor<D>) -> (Tensor<D>, Option<DType>) {
    match x.dtype() {
        dtype @ (DType::F16 | DType::BF16) => (x.cast(FloatDType::F32), Some(dtype)),
        _ => (x, None),
    }
}

/// `x` cast back to the dtype that [`upcast`] returned, if any.
pub(crate) fn downcast<const D: usize>(x: Tensor<D>, dtype: Option<DType>) -> Tensor<D> {
    match dtype {
        Some(dtype) => x.cast(dtype),
        None => x,
    }
}
