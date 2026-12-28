# 02: einsum! for the gradient-seed losses of the burn-stack tests

Repo: burn-stack

Status: ready-for-agent

Blocked by: 01-tensor-sites-and-coding-standard.md

Spec: `../burn-mamba/.scratch/einsum-adoption/spec.md`

**What to build:** the gradient-seed losses of the burn-stack tests, such as
`(y * w).sum()` and `(y * w * real.unsqueeze_dim(2)).sum()`, read as one
`einsum!` call each, for example `einsum!("bsd,bsd->", y_bsd, w_bsd)`. Each
test checks what it checked before.

## Context

Ticket 01 added the coding standard and converted the production sites. This
ticket applies the same rule to the test seeds. Ticket 03 (`f_einsum!`) does
not depend on it.

## Sites

From `../burn-mamba/.scratch/einsum-adoption/inventory/S1.md`:

- [ ] S1-17: the real-masked seeds in `src/modules/hnet/tests.rs`. The mask
  becomes a 2-D operand, and its `unsqueeze_dim` goes.
- [ ] S1-18: the plain weighted sums at each location the entry lists. The
  subscripts follow the rank of the operands.
- [ ] A seed operand with no shape suffix gets one when the line changes, if the
  rename stays inside the test.

Out of this ticket: S1-16 (`masked_main_loss`, and its twin in
`reference/tests/forward_only.rs`): the `mask_fill` sits between the `mul`
and the `sum`, so `einsum!` gains nothing. S1-15 is an oracle and stays.

## Tests

- [ ] The changed tests pass at their existing tolerances. A seed only sets the
  upstream gradient: a change of summation order can move a gradient by a few
  ULP. If a test then fails, record it under `## Comments` and ask the user
  before loosening it.
- [ ] `cargo test --lib -- --test-threads=1` and `./scripts/check.sh` pass.

## References

- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`. A scalar
  result has shape `[1]`, as `.sum()` has.
- Burn autodiff rules: `docs/burn/autodiff-semantics.md` §5.2 (backward and
  gradients).

## Comments
