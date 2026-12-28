# 03: f_einsum! on the F primitive wrapper

Repo: burn-stack

Status: ready-for-agent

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

- [ ] `burn-einsum = "0.22.1"` (the version of the Burn pin) becomes a direct
  dependency, `default-features = false` if it has features (it is `no_std`
  with `alloc`).
- [ ] `f_einsum!("<equation>", a, b, ...)` is a `#[macro_export]`
  `macro_rules!` macro, documented beside `F`. Its result is `F<B, D>`, with
  `D` from the type that the caller gives the result. Operands are `F<B, _>`
  values (by value, as the rest of `F` takes them).
- [ ] The expansion holds a `static` lazily built `burn_einsum::Plan`
  (`std::sync::LazyLock` or `OnceLock`), so each call site parses and plans its
  equation once. An invalid equation panics at its first call with the
  `burn_einsum::ParseError` message and the equation.
- [ ] An executor runs a `Plan` on `FloatTensor<B>` with `B::float_*` ops. It
  follows `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`:
  diagonals, alignment to the canonical layout, last-use reductions, early
  contraction of singleton axes, batched `matmul` when `can_matmul` holds, the
  broadcast `mul` + `sum` fallback otherwise, and the output permute. Use the
  pure shape functions that `burn::tensor::__einsum` exports (`axes`,
  `alignment_shape`, `can_matmul`, `matmul_shapes`, `can_contract_early`)
  where their signatures fit. They are `#[doc(hidden)]`: if one does not fit,
  port it and say so in a comment. Do not change `../burn`.
- [ ] The S1 inventory, `## F wrapper`
  (`../burn-mamba/.scratch/einsum-adoption/inventory/S1.md`), lists what `F`
  lacks: runtime-rank values and the index `select` of a diagonal. The
  executor works on the raw `FloatTensor<B>` inside, and wraps the result in
  `F<B, D>` at the end.
- [ ] A rank, a size or a device mismatch panics with `f_einsum:`, the
  equation and the operand shapes, as `einsum!` panics with `einsum:`.
- [ ] The `D` of each operand is checked against the rank its subscript fixes
  (no ellipsis), and the result rank against `D` of the result, at run time.
- [ ] This adds API only: burn-stack stays at 0.54.0.

## First user

- [ ] S1-14 (`src/utils/recompute_node/tests.rs`, the forward and the backward
  of `TestOp`): `f_einsum!("b,bs->b", ..)`. Its plain-autodiff twin S1-15 is
  the oracle and stays as it is.

## Coding standard

- [ ] `CODING_STANDARDS.md`: the einsum rule of ticket 01 adds "On `F<B, D>`,
  use `f_einsum!`".
- [ ] The module header of `src/utils/fprim.rs` names `f_einsum!`.
  `docs/file-map.md` and the module list of `src/utils/mod.rs` name the new
  module.

## Tests

The seam is "One module alone" (`docs/agents/testing.md`): a new `tests.rs`
beside the module of `f_einsum!`.

- [ ] Each case runs one equation through `f_einsum!` on the primitives of the
  test backend and through `burn::tensor::einsum!` on `Tensor` with the same
  values, and compares them at `dtype_tol(1e-5)` (relative to the max
  magnitude, as the other `fprim` users do). Cases, each with non-trivial
  sizes (no axis of size 1 unless the case asks for one):
  - [ ] matmul `ij,jk->ik`, and batched `bij,bjk->bik`;
  - [ ] broadcast batch axes, one operand with a size-1 batch axis;
  - [ ] outer product `bi,bj->bij`;
  - [ ] multi-axis reduction `bnlhp,bnlhp->bhn`;
  - [ ] a diagonal `ii->i`, and a trace `ii->`;
  - [ ] an ellipsis `...ij,...jk->...ik` with two operand ranks;
  - [ ] three operands `bh,bhr,bhp->bhpr`;
  - [ ] a reorder `bnlh->bhnl`;
  - [ ] a singleton contracted axis `bmhp,bmhr->bhpr` with `m == 1`;
  - [ ] an empty output `bsd,bsd->` (shape `[1]`).
- [ ] One test per panic: an invalid equation, a rank mismatch, a size mismatch.
  Each `#[should_panic(expected = "f_einsum")]`.
- [ ] One test calls one call site twice with different sizes: the cached plan
  serves both.
- [ ] Follow "A test that cannot fail first" (`docs/agents/testing.md`): the tests need the new macro to compile, so
  break the executor once per case kind and record the **Mutation result**
  under `## Comments`.
- [ ] `cargo test --lib -- --test-threads=1` and `./scripts/check.sh` pass.

## Commit and push

- [ ] Commit, then push when the ticket finishes review. Write the pushed hash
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
