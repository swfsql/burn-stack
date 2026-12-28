# 02: einsum! for the gradient-seed losses of the burn-stack tests

Repo: burn-stack

Status: resolved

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

- [x] S1-17: the real-masked seeds in `src/modules/hnet/tests.rs`. The mask
  becomes a 2-D operand, and its `unsqueeze_dim` goes.
- [x] S1-18: the plain weighted sums at each location the entry lists. The
  subscripts follow the rank of the operands.
- [x] A seed operand with no shape suffix gets one when the line changes, if the
  rename stays inside the test.

Out of this ticket: S1-16 (`masked_main_loss`, and its twin in
`reference/tests/forward_only.rs`): the `mask_fill` sits between the `mul`
and the `sum`, so `einsum!` gains nothing. S1-15 is an oracle and stays.

## Tests

- [x] The changed tests pass at their existing tolerances. A seed only sets the
  upstream gradient: a change of summation order can move a gradient by a few
  ULP. If a test then fails, record it under `## Comments` and ask the user
  before loosening it.
- [x] `cargo test --lib -- --test-threads=1` and `./scripts/check.sh` pass.

## References

- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`. A scalar
  result has shape `[1]`, as `.sum()` has.
- Burn autodiff rules: `docs/burn/autodiff-semantics.md` §5.2 (backward and
  gradients).

## Comments

- Commits `6ad3448` (the seeds) and `615bbd7` (the review fixes). No tolerance
  changed. All 5 S1-17 sites and all 31 S1-18 sites use `einsum!`. S1-15 and
  S1-16 did not change.
- At `6ad3448`, the lib tests (346) and `scripts/check.sh` (394 tests) pass.
- At `615bbd7`, `scripts/check.sh` failed 2 times in 3 runs. Each time, only
  `predictor_force_end_on_start_matches_prime_then_steps` failed. The failure
  is the gradient presence of `hnet.main.pad_dimension`, not a tolerance.
- This test has failed since before this ticket, because its random draws have
  no seed. At `e6a3ad5` (before this ticket), it failed 3 times in 30 runs
  alone, and 1 time in 20 full suite runs. At `615bbd7`, it failed 0 times in
  30 runs alone, and 0 times in 20 full suite runs.
- The doc comments name the subscripts `v` (vocabulary or logit axis) and `n`
  (stream axis).
- Left over: the flaky test needs fixed draws, or a router bias that makes
  each stage keep a position. That is a separate ticket.
- Flaky test fixed in `08ff30c`. The cause is the test, not the code or
  `einsum!`. With some draws, stage 1 (`Cosine`, `End`) of `pred-cos-2` keeps
  no position (`plan.len == 0`). Then `forward` skips the main stack and
  `hnet.main.pad_dimension` gets no gradient. A `Masked` step runs it and gets
  a zero gradient.
- Verified with `--features examples-common`: seeds 13, 40, 48, 65, 90 and 94
  of 0-99 fail, each with `plan.len == 0` at stage 1. The same seeds fail at
  `73a1f6a`, so tickets 01 and 02 did not cause it. Fails in 200 runs: 15 at
  `73a1f6a`, 9 at `e6a3ad5`, 10 at `c2793b5`.
- The same cause fails `force_end_on_start_matches_prime_then_steps` (4 in
  200 seeds) and `predictor_and_mixed_forward_and_step_have_the_same_gradients`
  (5 in 200). `08ff30c` fixes all three: `FixedDraws` seeds the RNG with 0,
  and `assert_every_stage_keeps` states the precondition.
- After the fix: each of the three tests passed 200 of 200 runs, and
  `scripts/check.sh` passed (394 tests). The seed holds only with
  `--test-threads=1`, as `scripts/check.sh` runs.
- Not verified: the rate of the plain `cargo test --lib` (no
  `examples-common`), and the plain run after the fix. Both draw from entropy,
  so the 0 in 50 plain fails above is probably chance.
- Left over: `chunk_cap_single_stage_matches_prefix_outputs_and_gradients`
  fails 5 in 200 seeds ("test requires overflow"), another draw precondition.
