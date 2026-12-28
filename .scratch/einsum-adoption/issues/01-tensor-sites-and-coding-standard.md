# 01: einsum! at the burn-stack Tensor sites, and the coding standard

Repo: burn-stack

Status: resolved

Blocked by: None (can start immediately)

Spec: `../burn-mamba/.scratch/einsum-adoption/spec.md`

**What to build:** the contractions of burn-stack's `Tensor` code read as one
`burn::tensor::einsum!` call each, with shape-suffix subscripts. Outputs and
gradients do not change. `CODING_STANDARDS.md` states the rule, so the later
tickets and reviews can cite it.

## Context

This is the first of 11 tickets (spec, "Repos"). It sets the rule. Ticket 02
converts the burn-stack test loss seeds, and ticket 03 adds `f_einsum!` for the
`F<B, D>` code. Tickets 04-11 are in burn-mamba. No pin moves: `einsum!` ships
in Burn 0.22.1, which burn-stack already pins.

## Sites

The inventory `../burn-mamba/.scratch/einsum-adoption/inventory/S1.md` gives
each site: its location, the proposed equation, the lowering and the oracle.
Nothing there was compiled, so check each equation.

- [x] S1-01 `normed_score`, S1-02 `MultiGateResidual::pool` and S1-03
  `Residuals::close_span` (one group). S1-01 needs the unit penultimate axis
  of `w`: check the callers, and state the narrower contract in the doc
  comment.
- [x] S1-04 `cos_distance` (the `reshape` and the `dims()` unpack go).
- [x] S1-05, S1-06, S1-07 `smooth` (one group). `decay_bnll` and the unnamed
  `[b, n, n]` decay repeat a letter: use the subscripts of the inventory (`i`,
  `j`, local to the call).
- [x] S1-11 the tied branch of `apply_vocab_heads`: the temporary `Linear` with
  a transposed weight goes. Name the vocabulary letter in the doc comment.
- [x] S1-12 `CrossEntropyLoss::forward` and S1-13 `Routing::fractions`
  (partial: only the dot).
- [x] Each operand of a converted call has a shape-suffix name. A name with no
  suffix (`x`, `w`, `alpha`, `streams`) gets one when the call changes. A
  letter outside `../burn-mamba/docs/notation.md` (stream count, marker count,
  vocabulary) is named in the doc comment of its function.
- [x] A comment that cites an einsum string for code that is now that einsum is
  deleted or shortened. Doc comments keep their math formula.

Out of this ticket: the `Int` splice of `padding.rs` (S1-08, S1-09, S1-10)
stays as it is (spec, "Excluded sites"). S1-14 is ticket 03. S1-15 is an
oracle and stays. S1-16..18 are ticket 02.

## Coding standard

- [x] `CODING_STANDARDS.md`, `## Code`: one rule. Write a contraction, outer
  product, multi-axis reduction, broadcast scale or axis reorder as
  `burn::tensor::einsum!` (the literal macro, never `Tensor::einsum`), with the
  shape-suffix letters of the operands as subscripts. A suffix that repeats a
  letter for two axes takes distinct subscripts (`docs/notation.md` of
  burn-mamba gives the rules). Exceptions: a test oracle whose code under test
  uses `einsum!` for the same contraction, and the SISO twins of burn-mamba.
  Do not mention `F<B, D>` yet: ticket 03 adds `f_einsum!` and its sentence.

## Tests

The seam is "One module alone" (`docs/agents/testing.md`): the sibling
`tests.rs` of each module. The inventory names the oracle of each site.

- [x] S1-04 has no direct test of `cos_distance`. Add one in
  `src/modules/hnet/tests.rs`: the cosine distance of hand-set `q`, `k` rows
  against the closed form `(1 - cos) / 2` (or the form the function
  documents), at `dtype_tol(1e-5)`.
- [x] All other checks are the existing tests, at their existing tolerances. If
  a test fails only by tolerance, record the test, the old and new
  differences and the reason under `## Comments`, and ask the user before
  loosening it.
- [x] `cargo test --lib -- --test-threads=1` passes. `./scripts/check.sh`
  passes.

## References

- `einsum!` syntax and rules: `../burn/crates/burn-tensor/src/einsum_macros.rs`.
  Its lowering: `../burn/crates/burn-tensor/src/tensor/api/einsum/execution.rs`.
- Shape letters: `../burn-mamba/docs/notation.md`.
- Burn autodiff rules: `docs/burn/autodiff-semantics.md` §1 (rules to
  remember) and §11 (traps), because the H-Net and MGR tests check gradients.
- Commit rules: `../burn-mamba/AGENTS.md` "Commits and pushes", and
  `../burn-mamba/docs/agents/issue-tracker.md` "Changes in both repos". Push
  the commit when the ticket finishes review.

## Comments

- Commits `e66e322` (the sites, the new `cos_distance` test and the rule) and
  `8d1aea4` (the review fixes). No tolerance changed. The lib tests (394) and
  each step of `scripts/check.sh` pass, except the prose step.
- The prose step fails only on two files of earlier commits that this ticket
  did not change: `.scratch/einsum-adoption/issues/03-f-einsum.md` (9
  semicolons and passive forms) and `.scratch/hnet-causal-router/research-2d.md`
  (one paragraph of 7 sentences).
- `normed_score` asserts that the query has a unit item axis. A full-width
  query on that axis now panics. The version stays at 0.54.0, as the spec
  says. All callers meet the contract.
- The review added one site that is not in the inventory: the write `P·x` of
  `smooth` (`"bk,bkd->bkd"`), a broadcast scale with an `unsqueeze`.
- `Routing::fractions` casts the real mask to the dtype of `prob_bs`, because
  `einsum!` panics on two dtypes.
- The rule points at the repeated-letter rules of
  `../burn-mamba/docs/notation.md`. Ticket 04 adds that section.
- Left over: `embed_pairs` (`network.rs`) has an outer product
  `flag_bs1 * flag_d.reshape([1, 1, d_model])` that the inventory does not
  list.
- `e0e81c4` fixes `Routing::fractions`. With f16 probabilities, `G` summed
  in f16, and the division by the f32 count panicked on flex ("binary_op:
  dtype mismatch"). It now upcasts `prob_bs` to f32, as `cos_distance` and
  `smooth` do, and casts `F` and `G` back. The new test
  `fractions_of_f16_probabilities_sum_in_f32` panics before the fix.
- `4474717` restores the broadcast contract of `normed_score`. The
  einsum is `"...d,...d,u->...u"`, with `scale` as the `[1]` operand `u`.
  `w` broadcasts on each non-feature axis, and any `D ≥ 1` works. The new
  test `normed_score_broadcasts_the_query_on_each_other_axis` compares it
  with the old formula. It fails on the ticket-01 code. No version bump,
  because the old contract comes back.
