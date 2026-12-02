# 19: Each block contract moves the weights away from their init

Status: resolved

Blocked by: `../burn-mamba/.scratch/arch-review-backlog/issues/19-initial-state-zero-cache.md`

**Problem:** Three block contracts add noise to each float parameter before they run
the block (`Jitter`): `record_round_trip_keeps_the_block`,
`json_round_trip_keeps_the_config` and
`untied_stack_equals_the_stack_of_its_application_views`. The other contracts that run
a block use it as its config builds it. A parameter that starts at zero then has no
effect in them. So these contracts cannot see a call that ignores such a parameter.

Burn-mamba ticket 19 found a bug of this class. The Mamba-2 `step` did not read the
learnable initial state, which starts at zero. The forward read it. No contract failed,
because no contract gave that state another value.

## Agent brief

**Category:** enhancement

**Summary:** Each block contract that runs a block or a stack adds noise to its float
parameters first, as the three contracts above do.

**Current behaviour:** These contracts run the block or the stack with the parameters
of the init:

- `forward_equals_step_unrolled`
- `forward_splits_into_windows_through_the_cache`
- `padded_rows_equal_each_row_alone`
- `packed_segments_equal_each_segment_alone`
- `cache_traversal_moves_every_field`
- `cut_keeps_the_outputs_and_the_caches`

The two Muon contracts read the names and the shapes of the weights. They run no block.

**Desired behaviour:**

- Each contract of the list above applies `Jitter` to the block or to the stack after
  its build, and before its first call.
- When a contract compares two blocks or two stacks, both sides hold the same
  jittered parameters. For example, the stack with a cut and the stack with no cut of
  `cut_keeps_the_outputs_and_the_caches` hold the same values.
- The doc of each changed contract says that noise moves each float parameter away
  from its initial value first. The doc of `Jitter` gives the reason: a parameter at its
  init value can hide a call that ignores it.

**Key interfaces:**

- `Jitter` keeps its noise: normal, standard deviation 0.1.
- The signatures of the contracts do not change.

**Burn autodiff rules** (`docs/burn/autodiff-semantics.md`):

- `Jitter` uses `Param::map`. It keeps the `ParamId` and the configured state of each
  parameter (§9.1). The untied views find a parameter by its id, so `Jitter` must keep
  the id.
- `Module::map` does not visit a plain `Tensor` field or a `#[module(skip)]` field
  (§9.3, trap 4). So the noise does not reach them. The doc of `Jitter` states this
  limit.
- `cut_keeps_the_outputs_and_the_caches` runs on `test_device().autodiff()`. There, a
  jittered value `t + noise` is a derived tensor, not a leaf (§3). No contract of the
  list reads a gradient, so this has no effect now. If a contract needs leaves, re-root
  each parameter in `Jitter` and keep its `ParamId`. A new `Param::from_tensor` gives a
  new id (§9.1), and `require_grad` panics on a plain tensor (trap 10).
- In the cut contract, apply `Jitter` to `no_cut` before `cut` copies it. A second
  `Jitter` draws other noise, so the two stacks would differ.

**Constraints:**

- Do not change a tolerance or an expected value.
- If a contract fails on `RefBlock` with the noise, stop. Report the contract and the
  difference under `## Comments`.
- The real families run these contracts in their own crates. Before the commit, run the
  block contracts of burn-mamba against this change:
  - Use the `[patch]` of the burn-mamba `Cargo.toml`. Its
    `docs/agents/issue-tracker.md` gives the rules of the pin.
  - Run `cargo test --lib -- --test-threads=1 block_contract` in burn-mamba.
  - Do not commit in burn-mamba, and turn its `[patch]` off again.
  - If a setting fails, stop. Report the setting, the contract and the difference
    under `## Comments`. Do not change a tolerance in either repo.
  - A failure of a burn-mamba setting under the noise is a finding about that family.
    The cause can be a call that ignores a parameter, or a tolerance that holds only at
    the init values. The maintainer decides what to do. Do not make the contract weaker, and
    do not leave the setting out.
- This change does not break the public API. The version does not change.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`.

**Acceptance criteria:**

- [ ] Each contract of the list above calls `.map(&mut Jitter)` on what it runs, or
      calls a helper that does.
- [ ] A mutation check: make `RefBlock::block_step` ignore `decay_raw` (use
      `σ(0)` in place of `σ(decay_raw)`). `decay_raw` starts at zeros, so the contracts
      of BASE do not see this change. After this ticket, `forward_equals_step_unrolled`
      fails on `RefBlock`. Run the check on BASE and after the change. Undo the
      mutation. Write both results under `## Comments`.
- [ ] `cargo test --lib -- --test-threads=1` passes in burn-stack.
- [ ] The block contracts of burn-mamba pass against this change, as **Constraints**
      gives. Write the count of passed tests under `## Comments`.
- [ ] `./scripts/check.sh` passes.

BASE is the last commit before the first commit of this ticket.

**Benches:** none. Only the tests change.

**Out of scope:**

- A new contract.
- Another noise or another standard deviation.
- burn-mamba: no change, and no commit there.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Implementation notes

BASE is `2f0065d`. The pin of burn-mamba is the same commit.

Each of the six contracts applies `Jitter` with `.map(&mut Jitter)` after its build. The
cut contract applies it to `no_cut` before `cut` copies it. The header of
`src/block_contract.rs` has a new bullet under "The form of a contract": a contract
that runs a block or a stack adds noise first.

One more change in the same file: the JSON contract had two statements on one line. They
are on two lines now. No behaviour changes.

### Mutation result

The mutation: `RefBlock::block_step` reads `σ(0)` in place of `σ(decay_raw)`. The forward
does not change. Each run is `cargo test --lib -- --test-threads=1 block_contract`.

- At BASE: 25 passed, 2 failed. `ref_block_keeps_forward_equals_step_unrolled` passes, so
  `forward_equals_step_unrolled` does not see the mutation. The 2 failures come from
  `untied_stack_equals_the_stack_of_its_application_views`, which applies `Jitter` at
  BASE. So one contract of BASE sees the mutation, on the untied settings only:
  - `ref_block_keeps_untied_stack_equals_the_stack_of_its_application_views`: "the
    outputs of the forward and of the step unrolled of the untied stack differ by
    0.009867115".
  - `a_broken_block_without_a_breach_keeps_every_contract`: the same check, 0.01757866.
- After the change: 24 passed, 3 failed.
  - `ref_block_keeps_forward_equals_step_unrolled`: "the outputs of the forward and of
    the step unrolled differ by 0.015874758".
  - `a_broken_block_without_a_breach_keeps_every_contract`: it now fails first in
    `forward_equals_step_unrolled`, 0.029559948.
  - `ref_block_keeps_untied_stack_equals_the_stack_of_its_application_views`: as at
    BASE, 0.010395946.
- The tolerance is 1e-6. The mutation is undone.

The other contracts that run the step compare a step with a step: the record, the JSON,
the cache traversal and the cut. So a change of the step alone does not show in them.

### Test results

- burn-stack, `cargo test --lib -- --test-threads=1`: 212 passed, 0 failed, 4 ignored.
- burn-mamba, with the `[patch]`, `cargo test --lib -- --test-threads=1 block_contract`:
  11 passed, 0 failed. Each test runs its contract on each block setting. So no setting
  fails under the noise. The `[patch]` is off again, and `Cargo.lock` is as at its HEAD.
  There is no commit in burn-mamba.
- burn-stack, `./scripts/check.sh`: it passes. The prose step finds 0 hard violations
  in `src/block_contract.rs`, as at BASE.

These runs were before the review. The fixes of the review change only docs.

### Review

`/mattpocock-skills:code-review` ran on `git diff 2f0065d`, with one Standards agent and
then one Spec agent. The reports are `tmp/t19/review-standards.md` and
`tmp/t19/review-spec.md`. The Spec agent found no missing requirement and no defect.

Fixed:

- The example of the `Jitter` doc was a learnable initial state. In burn-mamba the caller
  gives that state in a cache, so `Jitter` cannot reach it. The example is the decay of
  `RefBlock`, which starts at zero.
- The header bullet said that two compared blocks hold the same values. That is false for
  the tied view of the untied contract and for the record and JSON contracts. The rule
  is for a block or a stack and its copy.
- The `Jitter` doc says why a derived value changes no check.

Not changed: the six `.map(&mut Jitter)` calls stay inline, as in the three contracts of
BASE. The acceptance criteria permit this.
