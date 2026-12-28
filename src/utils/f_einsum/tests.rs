//! `f_einsum!` on the primitives of the test backend gives the values of
//! `burn::tensor::einsum!` on `Tensor` for the same equation and operands.
//!
//! The operand values are a fixed function of the element index, so the tests
//! use no random draws.
//!
//! The subscripts `i`, `j`, `k`, `x` and `y` are abstract axes of the test
//! equations, not the letters of `../burn-mamba/docs/notation.md`. The other
//! subscripts take their meaning from that table.

use crate::utils::fprim::F;
use crate::utils::test_helpers::{dtype_tol, max_rel_diff, test_device};
use burn::backend::Dispatch;
use burn::prelude::*;
use burn::tensor::einsum;

const TOL: f32 = 1e-5;

/// A tensor of shape `shape` with distinct values in `[-1, 1]`. `salt`
/// makes two operands of one case different.
fn values<const D: usize>(shape: [usize; D], salt: f32) -> Tensor<D> {
    let count = shape.iter().product::<usize>();
    let data: Vec<f32> = (0..count)
        .map(|index| (index as f32 * 0.37 + salt).sin())
        .collect();
    Tensor::from_data(TensorData::new(data, shape), &test_device())
}

/// The primitive of `tensor`, as an `F` operand.
fn prim<const D: usize>(tensor: Tensor<D>) -> F<Dispatch, D> {
    F::new(tensor.into_dispatch())
}

/// Assert that the `f_einsum!` result `got` equals the `einsum!` result
/// `want` in shape and in value.
///
/// The check reads the full shape of each primitive. `dims()` gives only the
/// first `D` sizes, so it does not see a primitive of another rank.
fn assert_matches<const D: usize>(label: &str, got: F<Dispatch, D>, want: Tensor<D>) {
    let got = Tensor::<D>::from_dispatch(got.inner());
    assert_eq!(got.shape(), want.shape(), "{label}: shape");
    let diff = max_rel_diff(got, want);
    let tol = dtype_tol(TOL);
    assert!(diff < tol, "{label}: max rel diff {diff}, tol {tol}");
}

/// One call site of `"ij,jk->ik"`, for the test of the cached plan.
fn matmul_call_site(a_ij: F<Dispatch, 2>, b_jk: F<Dispatch, 2>) -> F<Dispatch, 2> {
    crate::f_einsum!("ij,jk->ik", a_ij, b_jk)
}

#[test]
fn matmul() {
    let a_ij = values([3, 4], 0.0);
    let b_jk = values([4, 5], 1.0);
    let want: Tensor<2> = einsum!("ij,jk->ik", a_ij.clone(), b_jk.clone());
    let got: F<Dispatch, 2> = crate::f_einsum!("ij,jk->ik", prim(a_ij), prim(b_jk));
    assert_matches("ij,jk->ik", got, want);
}

#[test]
fn batched_matmul() {
    let a_bij = values([2, 3, 4], 0.0);
    let b_bjk = values([2, 4, 5], 1.0);
    let want: Tensor<3> = einsum!("bij,bjk->bik", a_bij.clone(), b_bjk.clone());
    let got: F<Dispatch, 3> = crate::f_einsum!("bij,bjk->bik", prim(a_bij), prim(b_bjk));
    assert_matches("bij,bjk->bik", got, want);
}

/// The left operand has a size-1 batch axis, which broadcasts to the size of
/// the right operand.
#[test]
fn broadcast_batch_axis() {
    let a_bij = values([1, 3, 4], 0.0);
    let b_bjk = values([2, 4, 5], 1.0);
    let want: Tensor<3> = einsum!("bij,bjk->bik", a_bij.clone(), b_bjk.clone());
    let got: F<Dispatch, 3> = crate::f_einsum!("bij,bjk->bik", prim(a_bij), prim(b_bjk));
    assert_matches("bij,bjk->bik, b = 1 on the left", got, want);
}

#[test]
fn outer_product() {
    let a_bi = values([2, 3], 0.0);
    let b_bj = values([2, 4], 1.0);
    let want: Tensor<3> = einsum!("bi,bj->bij", a_bi.clone(), b_bj.clone());
    let got: F<Dispatch, 3> = crate::f_einsum!("bi,bj->bij", prim(a_bi), prim(b_bj));
    assert_matches("bi,bj->bij", got, want);
}

/// `s` occurs in one operand only, so the executor sums it before the `mul`.
/// The first equation has `s` on the right, the second on the left.
#[test]
fn one_sided_reduction() {
    let a_b = values([3], 0.0);
    let b_bs = values([3, 4], 1.0);
    let want: Tensor<1> = einsum!("b,bs->b", a_b.clone(), b_bs.clone());
    let got: F<Dispatch, 1> = crate::f_einsum!("b,bs->b", prim(a_b.clone()), prim(b_bs.clone()));
    assert_matches("b,bs->b", got, want);

    let want: Tensor<1> = einsum!("bs,b->b", b_bs.clone(), a_b.clone());
    let got: F<Dispatch, 1> = crate::f_einsum!("bs,b->b", prim(b_bs), prim(a_b));
    assert_matches("bs,b->b", got, want);
}

#[test]
fn multi_axis_reduction() {
    let a_bnlhp = values([2, 3, 4, 2, 5], 0.0);
    let b_bnlhp = values([2, 3, 4, 2, 5], 1.0);
    let want: Tensor<3> = einsum!("bnlhp,bnlhp->bhn", a_bnlhp.clone(), b_bnlhp.clone());
    let got: F<Dispatch, 3> =
        crate::f_einsum!("bnlhp,bnlhp->bhn", prim(a_bnlhp), prim(b_bnlhp));
    assert_matches("bnlhp,bnlhp->bhn", got, want);
}

#[test]
fn diagonal() {
    let a_ii = values([4, 4], 0.0);
    let want: Tensor<1> = einsum!("ii->i", a_ii.clone());
    let got: F<Dispatch, 1> = crate::f_einsum!("ii->i", prim(a_ii));
    assert_matches("ii->i", got, want);
}

#[test]
fn trace() {
    let a_ii = values([4, 4], 0.0);
    let want: Tensor<1> = einsum!("ii->", a_ii.clone());
    let got: F<Dispatch, 1> = crate::f_einsum!("ii->", prim(a_ii));
    assert_matches("ii->", got, want);
}

/// The ellipsis covers two batch axes on the left and none on the right.
#[test]
fn ellipsis_with_two_operand_ranks() {
    let a_xyij = values([2, 3, 4, 5], 0.0);
    let b_jk = values([5, 6], 1.0);
    let want: Tensor<4> = einsum!("...ij,...jk->...ik", a_xyij.clone(), b_jk.clone());
    let got: F<Dispatch, 4> =
        crate::f_einsum!("...ij,...jk->...ik", prim(a_xyij), prim(b_jk));
    assert_matches("...ij,...jk->...ik", got, want);
}

#[test]
fn three_operands() {
    let a_bh = values([2, 3], 0.0);
    let b_bhr = values([2, 3, 4], 1.0);
    let c_bhp = values([2, 3, 5], 2.0);
    let want: Tensor<4> =
        einsum!("bh,bhr,bhp->bhpr", a_bh.clone(), b_bhr.clone(), c_bhp.clone());
    let got: F<Dispatch, 4> =
        crate::f_einsum!("bh,bhr,bhp->bhpr", prim(a_bh), prim(b_bhr), prim(c_bhp));
    assert_matches("bh,bhr,bhp->bhpr", got, want);
}

#[test]
fn reorder() {
    let a_bnlh = values([2, 3, 4, 5], 0.0);
    let want: Tensor<4> = einsum!("bnlh->bhnl", a_bnlh.clone());
    let got: F<Dispatch, 4> = crate::f_einsum!("bnlh->bhnl", prim(a_bnlh));
    assert_matches("bnlh->bhnl", got, want);
}

/// The contracted axis `m` has size 1.
#[test]
fn singleton_contracted_axis() {
    let v_bmhp = values([2, 1, 3, 4], 0.0);
    let k_bmhr = values([2, 1, 3, 5], 1.0);
    let want: Tensor<4> = einsum!("bmhp,bmhr->bhpr", v_bmhp.clone(), k_bmhr.clone());
    let got: F<Dispatch, 4> = crate::f_einsum!("bmhp,bmhr->bhpr", prim(v_bmhp), prim(k_bmhr));
    assert_matches("bmhp,bmhr->bhpr, m = 1", got, want);
}

/// The third operand uses `j` again. With `j = 1` on it, the first
/// combination contracts `j` early. With `j = 4` on it, the last combination
/// contracts `j`.
#[test]
fn later_use_of_a_contracted_axis() {
    for j_later in [1, 4] {
        let a_ij = values([3, 4], 0.0);
        let b_jk = values([4, 5], 1.0);
        let c_j = values([j_later], 2.0);
        let want: Tensor<2> = einsum!("ij,jk,j->ik", a_ij.clone(), b_jk.clone(), c_j.clone());
        let got: F<Dispatch, 2> =
            crate::f_einsum!("ij,jk,j->ik", prim(a_ij), prim(b_jk), prim(c_j));
        assert_matches(&format!("ij,jk,j->ik, j = {j_later} on the third"), got, want);
    }
}

/// A scalar result has shape `[1]`.
#[test]
fn empty_output() {
    let a_bsd = values([2, 3, 4], 0.0);
    let b_bsd = values([2, 3, 4], 1.0);
    let want: Tensor<1> = einsum!("bsd,bsd->", a_bsd.clone(), b_bsd.clone());
    let got: F<Dispatch, 1> = crate::f_einsum!("bsd,bsd->", prim(a_bsd), prim(b_bsd));
    assert_eq!(want.shape(), Shape::new([1]));
    assert_matches("bsd,bsd->", got, want);
}

/// The plan of one call site does not depend on the sizes of its first call.
#[test]
fn one_call_site_serves_two_sizes() {
    for (i, j, k) in [(3, 4, 5), (2, 6, 3)] {
        let a_ij = values([i, j], 0.0);
        let b_jk = values([j, k], 1.0);
        let want: Tensor<2> = einsum!("ij,jk->ik", a_ij.clone(), b_jk.clone());
        let got = matmul_call_site(prim(a_ij), prim(b_jk));
        assert_matches(&format!("ij,jk->ik, sizes {i}, {j}, {k}"), got, want);
    }
}

#[test]
#[should_panic(expected = "f_einsum: \"ij,jk->iz\": ")]
fn invalid_equation_panics() {
    let _: F<Dispatch, 2> =
        crate::f_einsum!("ij,jk->iz", prim(values([3, 4], 0.0)), prim(values([4, 5], 1.0)));
}

#[test]
#[should_panic(expected = "f_einsum: \"ij,jk->ik\" with operand shapes [[2, 3, 4], [4, 5]]: \
                           operand 0 is `F<_, 3>`, but its subscript sets rank 2")]
fn operand_rank_mismatch_panics() {
    let _: F<Dispatch, 2> =
        crate::f_einsum!("ij,jk->ik", prim(values([2, 3, 4], 0.0)), prim(values([4, 5], 1.0)));
}

#[test]
#[should_panic(expected = "f_einsum: \"ij,jk->ik\" with operand shapes [[3, 4], [4, 5]]: \
                           the result is `F<_, 3>`, but the equation gives rank 2")]
fn result_rank_mismatch_panics() {
    let _: F<Dispatch, 3> =
        crate::f_einsum!("ij,jk->ik", prim(values([3, 4], 0.0)), prim(values([4, 5], 1.0)));
}

#[test]
#[should_panic(expected = "f_einsum: \"ij,jk->ik\" with operand shapes [[3, 4], [5, 6]]: \
                           the label 'j' has size 4 in operand 0 and size 5 in operand 1")]
fn size_mismatch_panics() {
    let _: F<Dispatch, 2> =
        crate::f_einsum!("ij,jk->ik", prim(values([3, 4], 0.0)), prim(values([5, 6], 1.0)));
}
