# 01: einsum! at the burn-stack Tensor sites, and the coding standard

Repo: burn-stack

Status: ready-for-agent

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

- [ ] S1-01 `normed_score`, S1-02 `MultiGateResidual::pool` and S1-03
  `Residuals::close_span` (one group). S1-01 needs the unit penultimate axis
  of `w`: check the callers, and state the narrower contract in the doc
  comment.
- [ ] S1-04 `cos_distance` (the `reshape` and the `dims()` unpack go).
- [ ] S1-05, S1-06, S1-07 `smooth` (one group). `decay_bnll` and the unnamed
  `[b, n, n]` decay repeat a letter: use the subscripts of the inventory (`i`,
  `j`, local to the call).
- [ ] S1-11 the tied branch of `apply_vocab_heads`: the temporary `Linear` with
  a transposed weight goes. Name the vocabulary letter in the doc comment.
- [ ] S1-12 `CrossEntropyLoss::forward` and S1-13 `Routing::fractions`
  (partial: only the dot).
- [ ] Each operand of a converted call has a shape-suffix name. A name with no
  suffix (`x`, `w`, `alpha`, `streams`) gets one when the call changes. A
  letter outside `../burn-mamba/docs/notation.md` (stream count, marker count,
  vocabulary) is named in the doc comment of its function.
- [ ] A comment that cites an einsum string for code that is now that einsum is
  deleted or shortened. Doc comments keep their math formula.

Out of this ticket: the `Int` splice of `padding.rs` (S1-08, S1-09, S1-10)
stays as it is (spec, "Excluded sites"). S1-14 is ticket 03. S1-15 is an
oracle and stays. S1-16..18 are ticket 02.

## Coding standard

- [ ] `CODING_STANDARDS.md`, `## Code`: one rule. Write a contraction, outer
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

- [ ] S1-04 has no direct test of `cos_distance`. Add one in
  `src/modules/hnet/tests.rs`: the cosine distance of hand-set `q`, `k` rows
  against the closed form `(1 - cos) / 2` (or the form the function
  documents), at `dtype_tol(1e-5)`.
- [ ] All other checks are the existing tests, at their existing tolerances. If
  a test fails only by tolerance, record the test, the old and new
  differences and the reason under `## Comments`, and ask the user before
  loosening it.
- [ ] `cargo test --lib -- --test-threads=1` passes. `./scripts/check.sh`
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
