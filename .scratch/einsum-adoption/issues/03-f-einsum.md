# 03: f_einsum! on the F primitive wrapper

Repo: burn-stack

Status: resolved

Blocked by: 01-tensor-sites-and-coding-standard.md

Spec: `../burn-mamba/.scratch/einsum-adoption/spec.md`

**What to build:** custom-backward math on `F<B, D>` can write a contraction
as `f_einsum!("bmhp,bmhr->bhpr", v_bmhp, k_bmhr)`, as `Tensor` code writes
`einsum!`. Each call site parses and plans its equation once. The plan runs
on the primitives of `B`. The burn-stack test kernel of `recompute_node` is
the first user.

## Context

Burn's `einsum!` runs only on the high-level `Tensor`, which Burn 0.22 pins to
`Dispatch`. A custom `Backward` node runs with a generic `B`, so its math uses
`F<B, D>` (`src/utils/fprim.rs`). About 20 burn-mamba sites on `F` wait for
this ticket: tickets 10 and 11 move the burn-mamba pin to its commit.

## The macro

- [x] `burn-einsum = "0.22.1"` (the version of the Burn pin) becomes a direct
  dependency, `default-features = false` if it has features (it is `no_std`
  with `alloc`).
- [x] `f_einsum!("<equation>", a, b, ...)` is a `#[macro_export]`
  `macro_rules!` macro, documented beside `F`. Its result is `F<B, D>`, with
  `D` from the type that the caller gives the result. Operands are `F<B, _>`
  values (by value, as the rest of `F` takes them).
- [x] The expansion holds a `static` lazily built `burn_einsum::Plan`
  (`std::sync::LazyLock` or `OnceLock`), so each call site parses and plans its
  equation once. An invalid equation panics at its first call with the
  `burn_einsum::ParseError` message and the equation.
- [x] An executor runs a `Plan` on `FloatTensor<B>` with `B::float_*` ops. It
  follows `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`:
  diagonals, alignment to the canonical layout, last-use reductions, early
  contraction of singleton axes, batched `matmul` when `can_matmul` holds, the
  broadcast `mul` + `sum` fallback otherwise, and the output permute. Use the
  pure shape functions that `burn::tensor::__einsum` exports (`axes`,
  `alignment_shape`, `can_matmul`, `matmul_shapes`, `can_contract_early`)
  where their signatures fit. They are `#[doc(hidden)]`: if one does not fit,
  port it and say so in a comment. Do not change `../burn`.
- [x] The S1 inventory, `## F wrapper`
  (`../burn-mamba/.scratch/einsum-adoption/inventory/S1.md`), lists what `F`
  lacks: runtime-rank values and the index `select` of a diagonal. The
  executor works on the raw `FloatTensor<B>` inside, and wraps the result in
  `F<B, D>` at the end.
- [x] A rank, a size or a device mismatch panics with `f_einsum:`, the
  equation and the operand shapes, as `einsum!` panics with `einsum:`.
- [x] The `D` of each operand is checked against the rank its subscript fixes
  (no ellipsis), and the result rank against `D` of the result, at run time.
- [x] This adds API only: burn-stack stays at 0.54.0.

## First user

- [x] S1-14 (`src/utils/recompute_node/tests.rs`, the forward and the backward
  of `TestOp`): `f_einsum!("b,bs->b", ..)`. Its plain-autodiff twin S1-15 is
  the oracle and stays as it is.

## Coding standard

- [x] `CODING_STANDARDS.md`: the einsum rule of ticket 01 adds "On `F<B, D>`,
  use `f_einsum!`".
- [x] The module header of `src/utils/fprim.rs` names `f_einsum!`.
  `docs/file-map.md` and the module list of `src/utils/mod.rs` name the new
  module.

## Tests

The seam is "One module alone" (`docs/agents/testing.md`): a new `tests.rs`
beside the module of `f_einsum!`.

- [x] Each case runs one equation through `f_einsum!` on the primitives of the
  test backend and through `burn::tensor::einsum!` on `Tensor` with the same
  values, and compares them at `dtype_tol(1e-5)` (relative to the max
  magnitude, as the other `fprim` users do). Cases, each with non-trivial
  sizes (no axis of size 1 unless the case asks for one):
  - [x] matmul `ij,jk->ik`, and batched `bij,bjk->bik`.
  - [x] broadcast batch axes, one operand with a size-1 batch axis.
  - [x] outer product `bi,bj->bij`.
  - [x] multi-axis reduction `bnlhp,bnlhp->bhn`.
  - [x] a diagonal `ii->i`, and a trace `ii->`.
  - [x] an ellipsis `...ij,...jk->...ik` with two operand ranks.
  - [x] three operands `bh,bhr,bhp->bhpr`.
  - [x] a reorder `bnlh->bhnl`.
  - [x] a singleton contracted axis `bmhp,bmhr->bhpr` with `m == 1`.
  - [x] an empty output `bsd,bsd->` (shape `[1]`).
- [x] One test per panic: an invalid equation, a rank mismatch, a size mismatch.
  Each `#[should_panic(expected = "f_einsum")]`.
- [x] One test calls one call site twice with different sizes: the cached plan
  serves both.
- [x] Follow "A test that cannot fail first" (`docs/agents/testing.md`): the tests need the new macro to compile, so
  break the executor once per case kind and record the **Mutation result**
  under `## Comments`.
- [x] `cargo test --lib -- --test-threads=1` and `./scripts/check.sh` pass.

## Commit and push

- [x] Commit, then push when the ticket finishes review. Write the pushed hash
  under `## Comments`: tickets 10 and 11 move the burn-mamba pin to it.

## References

- `src/utils/fprim.rs` (the wrapper, 438 lines), `src/utils/recompute_node.rs`
  and its tests (the custom-backward harness).
- `../burn/crates/burn-einsum/src/{lib,plan}.rs` (the `Plan` fields and their
  docs), `../burn/crates/burn-tensor/src/tensor/api/einsum/{mod,execution}.rs`
  (the executor to follow), `../burn/crates/burn-tensor/src/einsum_macros.rs`
  (the rules).
- Burn autodiff rules: `docs/burn/autodiff-semantics.md` §6 (one op with mixed
  inputs) and §11 (traps): `f_einsum!` runs inside a `Backward` on the inner
  backend, and must not build an autodiff graph.

## Comments

- Commits `03ce899` (the macro, the executor, the tests, S1-14 and the docs)
  and `1aadf6d` (the review fixes). Tickets 10 and 11 move the burn-mamba pin
  to `1aadf6d`. The push also holds the commit of this ticket file, which
  changes only `.scratch/`.
- The macro is in a new module `utils::f_einsum` (`src/utils/f_einsum.rs`),
  with its tests in `src/utils/f_einsum/tests.rs`. The header of `fprim.rs`
  links to it. `burn-einsum` has no features, so the dependency has no
  `default-features = false`.
- The executor uses `axes`, `alignment_shape`, `can_matmul`, `matmul_shapes`
  and `can_contract_early` from `burn::tensor::__einsum`. It ports `prepare`,
  `validate_broadcast`, `broadcast_contract`, `contract_early` (inside
  `contract`), `sumproduct_pair` and `diagonal`, and a comment names each port.
- The panic tests also check the full message: the equation, the operand
  shapes and the cause. An extra test checks the rank of the result.
- Two extra cases cover executor branches that the ticket list does not
  reach. `one_sided_reduction` (`"b,bs->b"`, `"bs,b->b"`) covers the
  one-sided last-use sums. `later_use_of_a_contracted_axis`
  (`"ij,jk,j->ik"`, `j` of size 1 or 4 on the third operand) covers the
  early contraction.
- The operand values are a fixed function of the element index. The tests
  use no random draws.
- `Shape::dims::<D>()` copies only the first `D` sizes. So `F::dims()` and
  `Tensor::dims()` do not show a primitive of another rank. The test helper
  compares the full shapes.
- **Mutation result.** Each break below failed the tests that it names, and
  each break was undone:
  - The `matmul` output permute removed: `matmul`, `batched_matmul`,
    `singleton_contracted_axis`, `one_call_site_serves_two_sizes`.
  - The `sumproduct_pair` output permute removed: `broadcast_batch_axis`,
    `ellipsis_with_two_operand_ranks`, `later_use_of_a_contracted_axis`.
  - `mul` replaced by `add` where the plan has no `matmul`: `outer_product`,
    `three_operands`, `later_use_of_a_contracted_axis`, and three
    `recompute_node` tests (S1-14).
  - Only the first contracted axis given to the `matmul`:
    `multi_axis_reduction`, `empty_output`.
  - The diagonal index step `n` in place of `n + 1`: `diagonal`, `trace`.
  - The final sum skipped: `trace`.
  - The ellipsis width from the last operand, not the maximum:
    `ellipsis_with_two_operand_ranks`.
  - The operands after the second ignored: `three_operands`,
    `later_use_of_a_contracted_axis`.
  - The alignment permute skipped: `reorder` and 9 other tests.
  - The early-contraction branch returns `add`:
    `later_use_of_a_contracted_axis`.
  - The scalar result not reshaped to `[1]`: `empty_output`. A first try,
    the shape `dims[..1]`, is an equivalent mutant: each axis of a scalar
    result has size 1 before the reshape. A second try, with no reshape,
    passed until the helper compared the full shapes.
  - The output shape of the first call kept for each call site:
    `one_call_site_serves_two_sizes`.
  - The parse panic with no `f_einsum:` prefix: `invalid_equation_panics`.
  - The rank check of an operand, of the result and of the sizes removed:
    `operand_rank_mismatch_panics`, `result_rank_mismatch_panics`,
    `size_mismatch_panics`.
  - The right-side last-use sum skipped: `one_sided_reduction` and four
    `recompute_node` tests. The left-side sum skipped:
    `one_sided_reduction`, through its `"bs,b->b"` half. The first run had
    no such half, and no test failed.
- At `1aadf6d`, `cargo test --lib -- --test-threads=1` passes (367 passed,
  4 ignored). `scripts/check.sh` passes, with its prose step (415 passed,
  4 ignored).
- Left over: no test checks the device mismatch panic, because the test
  backend has one device. The early contraction changes no value, so the
  tests show that the branch runs and gives the right value, not that it
  saves memory.
