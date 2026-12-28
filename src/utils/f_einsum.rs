//! # `f_einsum!`: einsum on the `F` primitive wrapper
//!
//! [`f_einsum!`](crate::f_einsum) is the [`F`](crate::utils::fprim::F) counterpart of
//! [`burn::tensor::einsum!`]. A custom `Backward` node runs with a generic
//! backend `B`, and `einsum!` runs only on the high-level `Tensor`. So the
//! gradient math of a custom backward writes a contraction as
//! `f_einsum!("bmhp,bmhr->bhpr", v_bmhp, k_bmhr)`. The operands are `F<B, _>`
//! values, and the result is `F<B, D>`, with `D` from the type that the caller
//! gives the result.
//!
//! ## Plan once for each call site
//!
//! The expansion holds a `static` `PlanCell`. The first call parses the
//! equation and plans it with the `burn-einsum` crate, as `einsum!` does. Each
//! later call of the same call site uses that plan again, with any operand
//! sizes. The plan does not depend on the sizes or on `B`.
//!
//! ## The executor
//!
//! The executor runs the plan on the raw
//! [`FloatTensor<B>`](burn::backend::BackendTypes::FloatTensorPrimitive) primitives with
//! the `B::float_*` ops. It follows the `einsum!` executor
//! (`../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`), step by
//! step:
//!
//! 1. Check the operand count, the devices, the dtypes and the ranks.
//! 2. Align each operand to the canonical layout of the plan. Extract each
//!    diagonal of a repeated label (an index `select`) and permute. Then
//!    insert a size-1 axis for each absent label.
//! 3. Check that each pair of aligned sizes is equal, or that one of them
//!    is 1.
//! 4. Combine the operands from left to right. Before each combination, sum
//!    each axis whose last use is on one side only. Contract an axis early if
//!    each later use of it has size 1. Use a batched `matmul` when the plan
//!    has one and the sizes allow it. Use a broadcast `mul`, and a sum or a
//!    `matmul` of the contracted axes, if not.
//! 5. Sum the axes that remain, and reshape to the output rank (shape `[1]`
//!    for a scalar result).
//!
//! The pure shape functions come from `burn::tensor::__einsum`. This module
//! ports the steps that take the `Tensor`-kind values of `einsum!`.
//!
//! The executor uses only the primitive ops of `B`. On the inner backend of a
//! `Backward` node, it builds no autodiff graph.
//!
//! ## Panics
//!
//! Each panic message starts with `f_einsum:`, the equation and the operand
//! shapes. A call panics on:
//!
//! - an invalid equation (at the first call of its call site),
//! - an operand count that is not the count of the equation,
//! - two devices or two dtypes, or a quantized operand,
//! - an operand rank `D` that is not the rank that its subscript sets (a
//!   subscript with no ellipsis), or a primitive whose rank is not its `D`,
//! - a result rank `D` that is not the rank of the equation,
//! - two sizes of one label that do not broadcast, or a diagonal whose two
//!   sizes are not equal.

use crate::utils::fprim::F;
use burn::backend::Backend;
use burn::backend::tensor::FloatTensor;
use burn::backend::{DType, IntDType, Scalar, Shape, TensorMetadata};
use burn::tensor::__einsum::{alignment_shape, axes, can_contract_early, can_matmul, matmul_shapes};
use burn_einsum::{Axis, ContractionPlan, InputPlan, Plan};
use std::sync::OnceLock;

/// Einstein summation on [`F`](crate::utils::fprim::F) operands.
///
/// `f_einsum!("<equation>", a, b, ...)` takes the equation syntax of
/// [`burn::tensor::einsum!`] and one or more `F<B, _>` operands by value. Its
/// result is `F<B, D>`, with `D` from the type that the caller gives the
/// result. A scalar result has `D = 1` and shape `[1]`.
///
/// Each call site parses and plans its equation once, at its first call. The
/// plan runs on the primitives of `B` with the `B::float_*` ops, so the macro
/// builds no autodiff graph on the inner backend of a `Backward` node.
///
/// ```
/// use burn_stack::f_einsum;
/// use burn_stack::utils::fprim::F;
/// use burn::backend::{Backend, tensor::FloatTensor};
///
/// /// `out_bhpr = Σₘ v_bmhp · k_bmhr`.
/// fn outer_sum<B: Backend>(v_bmhp: FloatTensor<B>, k_bmhr: FloatTensor<B>) -> F<B, 4> {
///     let v_bmhp = F::<B, 4>::new(v_bmhp);
///     let k_bmhr = F::<B, 4>::new(k_bmhr);
///     f_einsum!("bmhp,bmhr->bhpr", v_bmhp, k_bmhr)
/// }
/// ```
///
/// # Panics
///
/// Each message starts with `f_einsum:`, the equation and the operand shapes.
/// The macro panics on an invalid equation or a wrong operand count. It
/// panics on two devices or two dtypes. It panics on an operand rank or a
/// result rank that the equation does not give, and on sizes that do not
/// broadcast. The module header of `utils::f_einsum` gives the full list.
#[macro_export]
macro_rules! f_einsum {
    ($equation:literal, $($operand:expr),+ $(,)?) => {{
        static PLAN: $crate::utils::f_einsum::PlanCell =
            $crate::utils::f_einsum::PlanCell::new($equation);
        PLAN.run([$($crate::utils::f_einsum::Operand::from($operand)),+])
    }};
}

/// The equation of one [`f_einsum!`](crate::f_einsum) call site and its plan,
/// which the first call builds.
#[doc(hidden)]
pub struct PlanCell {
    equation: &'static str,
    plan: OnceLock<Plan>,
}

impl PlanCell {
    /// A cell for `equation`, with no plan yet.
    pub const fn new(equation: &'static str) -> Self {
        Self {
            equation,
            plan: OnceLock::new(),
        }
    }

    /// The plan of the equation. The first call parses and plans it.
    fn plan(&self) -> &Plan {
        self.plan.get_or_init(|| {
            burn_einsum::parse(self.equation)
                .unwrap_or_else(|error| panic!("f_einsum: \"{}\": {error}", self.equation))
                .plan()
        })
    }

    /// Run the equation on `operands`.
    pub fn run<B: Backend, const D: usize, const N: usize>(
        &self,
        operands: [Operand<B>; N],
    ) -> F<B, D> {
        let plan = self.plan();
        let context = Context {
            equation: self.equation,
            shapes: operands.iter().map(|operand| full_shape::<B>(&operand.primitive)).collect(),
        };
        F::new(execute::<B, D>(&context, plan, operands.into()))
    }
}

/// An `F<B, D>` operand with its rank tag `D` kept as a value.
#[doc(hidden)]
pub struct Operand<B: Backend> {
    primitive: FloatTensor<B>,
    rank: usize,
}

impl<B: Backend, const D: usize> From<F<B, D>> for Operand<B> {
    fn from(tensor: F<B, D>) -> Self {
        Self {
            primitive: tensor.inner(),
            rank: D,
        }
    }
}

/// The equation and the operand shapes of one call, for the panic messages.
struct Context<'a> {
    equation: &'a str,
    shapes: Vec<Vec<usize>>,
}

impl Context<'_> {
    fn fail(&self, message: core::fmt::Arguments) -> ! {
        panic!(
            "f_einsum: \"{}\" with operand shapes {:?}: {message}",
            self.equation, self.shapes
        )
    }
}

/// The runtime shape of `tensor`, with all its axes. [`F::dims`] gives only
/// the first `D` sizes.
fn full_shape<B: Backend>(tensor: &FloatTensor<B>) -> Vec<usize> {
    tensor.shape().iter().copied().collect()
}

/// The checked operands, and the widths that bind the symbolic ellipsis axes.
struct Prepared<B: Backend> {
    operands: Vec<FloatTensor<B>>,
    ellipsis_width: usize,
    output_rank: usize,
}

/// Check the operand metadata, and bind the plan to the operand ranks.
///
/// A port of `prepare` of `einsum!`, which takes its `Tensor`-kind values. It
/// also checks the rank tag of each operand against its subscript.
fn prepare<B: Backend>(context: &Context, plan: &Plan, operands: Vec<Operand<B>>) -> Prepared<B> {
    if operands.len() != plan.inputs.len() {
        context.fail(format_args!(
            "{} operands, but the equation has {}",
            operands.len(),
            plan.inputs.len()
        ));
    }
    let device = operands[0].primitive.device();
    let dtype = operands[0].primitive.dtype();
    if matches!(dtype, DType::QFloat(_)) {
        context.fail(format_args!("a quantized operand is not supported"));
    }
    let mut ellipsis_width = 0;
    for (index, (operand, input)) in operands.iter().zip(&plan.inputs).enumerate() {
        if operand.primitive.device() != device {
            context.fail(format_args!("operand {index} is on another device than operand 0"));
        }
        if operand.primitive.dtype() != dtype {
            context.fail(format_args!("operand {index} has another dtype than operand 0"));
        }
        let rank = context.shapes[index].len();
        if !input.has_ellipsis {
            let fixed = input.named_rank.max(1);
            if operand.rank != fixed {
                context.fail(format_args!(
                    "operand {index} is `F<_, {}>`, but its subscript sets rank {fixed}",
                    operand.rank
                ));
            }
        }
        if rank != operand.rank {
            context.fail(format_args!(
                "operand {index} is `F<_, {}>`, but its primitive has rank {rank}",
                operand.rank
            ));
        }
        if input.has_ellipsis {
            if rank < input.named_rank {
                context.fail(format_args!(
                    "operand {index} has fewer axes than its {} named subscripts",
                    input.named_rank
                ));
            }
            ellipsis_width = ellipsis_width.max(rank - input.named_rank);
        } else if input.named_rank == 0 && context.shapes[index] != [1] {
            context.fail(format_args!("the scalar operand {index} must have shape [1]"));
        }
    }
    let output_rank = if plan.ellipsis.is_some_and(|start| start < plan.output_dimensions) {
        plan.output_dimensions - 1 + ellipsis_width
    } else {
        plan.output_dimensions
    };
    Prepared {
        operands: operands.into_iter().map(|operand| operand.primitive).collect(),
        ellipsis_width,
        output_rank,
    }
}

/// Run `plan` on `operands`, and return the result with rank `D`.
fn execute<B: Backend, const D: usize>(
    context: &Context,
    plan: &Plan,
    operands: Vec<Operand<B>>,
) -> FloatTensor<B> {
    let prepared = prepare(context, plan, operands);
    if D != prepared.output_rank.max(1) {
        context.fail(format_args!(
            "the result is `F<_, {D}>`, but the equation gives rank {} \
             (a scalar result has rank 1)",
            prepared.output_rank.max(1)
        ));
    }
    let width = prepared.ellipsis_width;
    let aligned: Vec<_> = prepared
        .operands
        .into_iter()
        .zip(&plan.inputs)
        .enumerate()
        .map(|(operand_index, (operand, input))| {
            align::<B>(context, operand, input, plan, width, operand_index)
        })
        .collect();
    let shapes: Vec<_> = aligned.iter().map(full_shape::<B>).collect();
    let last_use = validate_broadcast(context, &shapes, &plan.labels, width);
    let mut aligned = aligned.into_iter();
    let mut result = aligned.next().expect("the plan has at least one input");
    for (index, (right, contraction)) in aligned.zip(&plan.contractions).enumerate() {
        result = contract::<B>(result, right, contraction, width, &last_use, index + 1);
    }
    let result = sum_dims::<B>(result, &axes(&plan.final_reduce, width));
    let shape = if prepared.output_rank == 0 {
        vec![1]
    } else {
        full_shape::<B>(&result)[..prepared.output_rank].to_vec()
    };
    reshape::<B>(result, shape)
}

/// The index of a diagonal axis, bound to the ellipsis width.
///
/// A port of the private `axis` of `einsum!`.
fn diagonal_axis(axis: Axis, width: usize) -> usize {
    match axis {
        Axis::Index(index) => index,
        Axis::AfterEllipsis(index) => index + width,
        Axis::Ellipsis(_) => unreachable!("a diagonal always references a named axis"),
    }
}

/// Extract the diagonals of `operand`, permute it to the canonical order,
/// and insert the size-1 axes of the absent labels.
fn align<B: Backend>(
    context: &Context,
    mut operand: FloatTensor<B>,
    input: &InputPlan,
    plan: &Plan,
    width: usize,
    operand_index: usize,
) -> FloatTensor<B> {
    let local_width = if input.has_ellipsis {
        full_shape::<B>(&operand).len() - input.named_rank
    } else {
        0
    };
    for diagonal in &input.diagonals {
        let first = diagonal_axis(diagonal.first, local_width);
        let second = diagonal_axis(diagonal.second, local_width);
        let shape = full_shape::<B>(&operand);
        if shape[first] != shape[second] {
            context.fail(format_args!(
                "operand {operand_index}: the repeated label '{}' has sizes {} and {}",
                diagonal.label, shape[first], shape[second]
            ));
        }
        operand = select_diagonal::<B>(
            operand,
            &axes(&diagonal.permutation, local_width),
            &axes(&diagonal.restore, local_width),
        );
    }
    let operand = permute::<B>(operand, &axes(&input.permutation, local_width));
    let shape = alignment_shape(&full_shape::<B>(&operand), &input.axes, plan.ellipsis, width);
    reshape::<B>(operand, shape)
}

/// Check that the aligned sizes of each axis are equal or 1. Return the last
/// operand with a size other than 1 on each axis.
///
/// A port of `validate_broadcast` of `einsum!`, which takes its `Tensor`-kind
/// values.
fn validate_broadcast(
    context: &Context,
    shapes: &[Vec<usize>],
    labels: &[Option<char>],
    width: usize,
) -> Vec<usize> {
    let mut sizes = vec![1; shapes[0].len()];
    let mut last_use = vec![0; sizes.len()];
    for (index, shape) in shapes.iter().enumerate() {
        for (axis, (size, &dimension)) in sizes.iter_mut().zip(shape).enumerate() {
            if dimension == 1 {
                continue;
            }
            if *size != 1 && *size != dimension {
                // The ellipsis has one position in the plan, but `width` aligned axes.
                let ellipsis = labels.iter().position(Option::is_none);
                let previous = last_use[axis];
                if let Some(start) = ellipsis
                    && (start..start + width).contains(&axis)
                {
                    context.fail(format_args!(
                        "the ellipsis axis {} from the right has size {size} in operand \
                         {previous} and size {dimension} in operand {index}",
                        start + width - axis
                    ));
                }
                let position = match ellipsis {
                    Some(start) if axis >= start + width => axis + 1 - width,
                    _ => axis,
                };
                let label = labels[position].expect("a broadcast mismatch has a named label");
                context.fail(format_args!(
                    "the label '{label}' has size {size} in operand {previous} and size \
                     {dimension} in operand {index}"
                ));
            }
            *size = dimension;
            last_use[axis] = index;
        }
    }
    last_use
}

/// Combine the accumulator `left` with the next operand `right`.
///
/// A port of the private `contract` of `einsum!`. Its early-contraction
/// branch also holds the port of `contract_early`, which takes the
/// `Tensor`-kind values of `einsum!`.
fn contract<B: Backend>(
    left: FloatTensor<B>,
    right: FloatTensor<B>,
    plan: &ContractionPlan,
    width: usize,
    last_use: &[usize],
    operand_index: usize,
) -> FloatTensor<B> {
    let mut left = sum_dims::<B>(left, &axes(&plan.left_reduce, width));
    let mut right = sum_dims::<B>(right, &axes(&plan.right_reduce, width));
    let deferred = axes(&plan.deferred_reduce, width);
    if !deferred.is_empty()
        && can_contract_early(
            &full_shape::<B>(&left),
            &full_shape::<B>(&right),
            &deferred,
            last_use,
            operand_index,
        )
    {
        let mut contraction = plan
            .matmul
            .as_ref()
            .map(|matrix| axes(&matrix.contraction, width))
            .unwrap_or_default();
        contraction.extend(
            deferred
                .iter()
                .copied()
                .filter(|&axis| last_use[axis] <= operand_index),
        );
        contraction.sort_unstable();
        return broadcast_contract::<B>(left, right, &contraction);
    }
    let Some(matrix) = &plan.matmul else {
        return B::float_mul(left, right);
    };
    if matrix.swap {
        core::mem::swap(&mut left, &mut right);
    }
    let shared = axes(&matrix.shared, width);
    let left_axes = axes(&matrix.left, width);
    let right_axes = axes(&matrix.right, width);
    let contraction = axes(&matrix.contraction, width);
    let left_shape = full_shape::<B>(&left);
    let right_shape = full_shape::<B>(&right);
    if !can_matmul(&left_shape, &right_shape, &shared, &left_axes, &right_axes, &contraction) {
        return broadcast_contract::<B>(left, right, &contraction);
    }
    let shapes = matmul_shapes(
        &left_shape,
        &right_shape,
        &shared,
        &left_axes,
        &right_axes,
        &contraction,
    );
    let left = permute::<B>(left, &axes(&matrix.left_permutation, width));
    let left = reshape::<B>(left, shapes.left);
    let right = permute::<B>(right, &axes(&matrix.right_permutation, width));
    let right = reshape::<B>(right, shapes.right);
    let product = reshape::<B>(B::float_matmul(left, right), shapes.output);
    permute::<B>(product, &axes(&matrix.output_permutation, width))
}

/// Contract the `contraction` axes of `left` and `right` when a size-1 axis
/// or an empty axis changes the planned lowering.
///
/// A port of `broadcast_contract` of `einsum!`, which takes its `Tensor`-kind
/// values.
fn broadcast_contract<B: Backend>(
    mut left: FloatTensor<B>,
    mut right: FloatTensor<B>,
    contraction: &[usize],
) -> FloatTensor<B> {
    let left_shape = full_shape::<B>(&left);
    let right_shape = full_shape::<B>(&right);
    let mut sum = Vec::new();
    for &axis in contraction {
        match (left_shape[axis] != 1, right_shape[axis] != 1) {
            (true, true) => sum.push(axis),
            (true, false) => left = sum_dims::<B>(left, &[axis]),
            (false, true) => right = sum_dims::<B>(right, &[axis]),
            (false, false) => {}
        }
    }
    if sum.is_empty() {
        B::float_mul(left, right)
    } else {
        sumproduct_pair::<B>(left, right, &sum)
    }
}

/// `Σ left · right` over the `sum_axes`, as a batched `matmul`, with the
/// summed axes kept as size-1 axes.
///
/// A port of the private `sumproduct_pair` of `einsum!`.
fn sumproduct_pair<B: Backend>(
    mut left: FloatTensor<B>,
    mut right: FloatTensor<B>,
    sum_axes: &[usize],
) -> FloatTensor<B> {
    let left_shape = full_shape::<B>(&left);
    let right_shape = full_shape::<B>(&right);
    if left_shape.contains(&0) || right_shape.contains(&0) {
        // Some backends cannot run an empty matmul. The product is empty too,
        // so `mul` and `sum` need no large intermediate.
        let mut result = B::float_mul(left, right);
        for &axis in sum_axes {
            result = B::float_sum_dim(result, axis);
        }
        return result;
    }
    let mut shared = Vec::new();
    let mut left_output = Vec::new();
    let mut right_output = Vec::new();
    for axis in 0..left_shape.len() {
        if sum_axes.contains(&axis) {
            continue;
        }
        match (left_shape[axis] != 1, right_shape[axis] != 1) {
            (true, true) => shared.push(axis),
            (true, false) => left_output.push(axis),
            _ => right_output.push(axis),
        }
    }
    // When each right output axis comes before each left output axis, swap
    // the operands, as the `einsum!` reference does.
    if let (Some(&last_right), Some(&first_left)) = (right_output.last(), left_output.first())
        && last_right < first_left
    {
        core::mem::swap(&mut left, &mut right);
        core::mem::swap(&mut left_output, &mut right_output);
    }
    let left_shape = full_shape::<B>(&left);
    let right_shape = full_shape::<B>(&right);
    let batch = dimension_product(&left_shape, &shared);
    let rows = dimension_product(&left_shape, &left_output);
    let columns = dimension_product(&right_shape, &right_output);
    let contracted = dimension_product(&left_shape, sum_axes);
    let mut output_shape: Vec<_> = shared
        .iter()
        .chain(&left_output)
        .map(|&axis| left_shape[axis])
        .collect();
    output_shape.extend(core::iter::repeat_n(1, sum_axes.len()));
    output_shape.extend(right_output.iter().map(|&axis| right_shape[axis]));
    let left_permutation: Vec<_> = shared
        .iter()
        .chain(&left_output)
        .chain(sum_axes)
        .chain(&right_output)
        .copied()
        .collect();
    let right_permutation: Vec<_> = shared
        .iter()
        .chain(sum_axes)
        .chain(&right_output)
        .chain(&left_output)
        .copied()
        .collect();
    let mut output_permutation = vec![0; left_permutation.len()];
    for (grouped, &original) in left_permutation.iter().enumerate() {
        output_permutation[original] = grouped;
    }
    let left = permute::<B>(left, &left_permutation);
    let left = reshape::<B>(left, vec![batch, rows, contracted]);
    let right = permute::<B>(right, &right_permutation);
    let right = reshape::<B>(right, vec![batch, contracted, columns]);
    let product = reshape::<B>(B::float_matmul(left, right), output_shape);
    permute::<B>(product, &output_permutation)
}

/// The diagonal of the last two axes of `permutation`, at the position that
/// `restore` gives.
///
/// A port of the private `diagonal` of `einsum!`. It selects the diagonal
/// positions, not a product with an identity mask, so an off-diagonal `NaN`
/// does not reach the result.
fn select_diagonal<B: Backend>(
    tensor: FloatTensor<B>,
    permutation: &[usize],
    restore: &[usize],
) -> FloatTensor<B> {
    let shape = full_shape::<B>(&tensor);
    let size = shape[permutation[permutation.len() - 1]];
    let remaining = &permutation[..permutation.len() - 2];
    let mut flattened: Vec<_> = remaining.iter().map(|&axis| shape[axis]).collect();
    flattened.push(size.checked_mul(size).expect("f_einsum: diagonal size overflow"));
    let device = tensor.device();
    let tensor = reshape::<B>(permute::<B>(tensor, permutation), flattened);
    let end = i64::try_from(size).expect("f_einsum: diagonal index overflow");
    let step = end.checked_add(1).expect("f_einsum: diagonal index overflow");
    // A small matrix can have diagonal offsets outside the I8 or I16 range,
    // so the index dtype does not come from the device default.
    let index_dtype = if size.saturating_mul(size) <= i32::MAX as usize {
        IntDType::I32
    } else {
        IntDType::I64
    };
    let indices = B::int_arange(0..end, &device, index_dtype);
    let indices = B::int_mul_scalar(indices, Scalar::from(step));
    let tensor = B::float_select(tensor, remaining.len(), indices);
    permute::<B>(tensor, restore)
}

/// The product of the sizes of `axes`.
fn dimension_product(shape: &[usize], axes: &[usize]) -> usize {
    axes.iter()
        .try_fold(1usize, |product, &axis| product.checked_mul(shape[axis]))
        .expect("f_einsum: dimension product overflow")
}

/// `B::float_permute`, or `tensor` itself for the identity order.
fn permute<B: Backend>(tensor: FloatTensor<B>, axes: &[usize]) -> FloatTensor<B> {
    if axes.iter().enumerate().all(|(index, &axis)| index == axis) {
        tensor
    } else {
        B::float_permute(tensor, axes)
    }
}

/// `B::float_reshape`, or `tensor` itself if it has `shape` already.
fn reshape<B: Backend>(tensor: FloatTensor<B>, shape: Vec<usize>) -> FloatTensor<B> {
    if full_shape::<B>(&tensor) == shape {
        tensor
    } else {
        B::float_reshape(tensor, Shape::from(shape))
    }
}

/// Sum each of `axes` with a size other than 1, and keep it as a size-1 axis.
fn sum_dims<B: Backend>(mut tensor: FloatTensor<B>, axes: &[usize]) -> FloatTensor<B> {
    for &axis in axes {
        if full_shape::<B>(&tensor)[axis] != 1 {
            tensor = B::float_sum_dim(tensor, axis);
        }
    }
    tensor
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
