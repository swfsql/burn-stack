# 18: A packed call takes the origin of each slot

Status: resolved

Blocked by: None

This ticket is the burn-stack half of burn-mamba ticket 19
(`../burn-mamba/.scratch/arch-review-backlog/issues/19-initial-state-zero-cache.md`).
That ticket was split by repo at its triage. Its **Triage notes** give the checks
against the code and the decisions of the maintainer. Burn-mamba ticket 19 starts after
the commits of this ticket are pushed, because each burn-mamba commit builds against
the pin.

## Agent brief

**Category:** enhancement

**Summary:** `Block::block_forward_packed` takes an origin: the cache that each segment
starts from. The packed forward of each container takes an optional origin for each
slot.

**Why:** burn-mamba ticket 19 moves the learnable initial state of Mamba-2 and Mamba-3
out of the block. A caller then gives a start state as a cache. The cache of a call
gives the start of each row, and the origin gives the start of each segment. The family
API of burn-mamba already takes both.

A container cannot take an origin today: each segment starts from the zero cache of
its slot. So a caller can give a start state to the rows of a stack, but not to its
segments. This ticket closes that gap.

**Current behaviour:**

- `Block::block_forward_packed(&self, x, cache, options, reset)` takes no origin. At
  each reset, the block starts again from a zero cache. The doc of the method and the
  contract `packed_segments_equal_each_segment_alone` say so.
- `Layer::forward_packed`, `Layers::forward_packed` and `VocabNetwork::forward_packed`
  take the caches of the rows only. Each segment starts from the zero cache of its slot.
- `RefBlock::block_forward_packed` sets its state to zeros at each reset.
- The `Block` adapters of burn-mamba call the family `forward_packed` with
  `origin: None`.

**Desired behaviour:**

- At a reset in row `b`, the block starts again from row `b` of the origin.
- With the zero cache as the origin, each value is the same as today.
- A container takes an optional `Vec` of origins, one for each virtual layer, in the
  order of its caches. `None` gives each slot its zero cache, as for the caches.
- The positions before the first reset of a row continue from the cache of that row,
  as today.
- An origin gets a gradient from each segment that starts from it.
- Under a gradient horizon, the origin of an untracked slot makes the same backend hop
  as the cache of that slot. It gets no gradient.
- The call returns no origin. The returned caches are those of the last segment of each
  row, as today.

**Key interfaces:**

- **`Block::block_forward_packed(&self, x, cache: Self::Cache, origin: Self::Cache, options, reset)`**:
  - The origin is a cache, not an `Option`. A block always gets a cache (ticket 12), and
    a container gives the zero cache when the caller gives no origin.
  - The doc: at a reset in row `b`, the block starts again from row `b` of `origin`. The
    output of each segment is that of the segment run alone from its row of `origin`.
  - The default method still panics: a block that does not override it takes no packed
    rows.
- **`Layer::forward_packed`**: takes `origin: M::Cache` after `cache`.
- **`Layers::forward_packed`** and **`VocabNetwork::forward_packed`**: take
  `origins: Option<Vec<M::Cache>>` after `caches`. They assert one origin for each
  virtual layer, as for the caches.
- **`RefBlock::block_forward_packed`**: at a reset in row `b`, the state becomes row `b`
  of the state of the origin.
- **The contract `packed_segments_equal_each_segment_alone`**:
  - The origin is a warm cache: the cache of a forward over random tokens. Use another
    warm cache than the incoming cache, so that a block that mixes the two fails.
  - Each segment equals the segment alone from its row of the origin.
  - The positions before the first reset of a row continue from the incoming cache, as
    today.
- **The broken block of the contract tests** (`BrokenBlock`): one more breach. The block
  ignores the origin and starts each segment from the zero cache. The packed contract
  must fail on it.
- **The docs**:
  - `GLOSSARY.md` gets the term **Origin** in its packing section, after **Reset**:
    "The cache that each segment of a packed call starts from. A container gives the
    zero cache when the caller gives none." Add `_Avoid_: initial cache`. This entry
    moves here from the glossary of burn-mamba. Burn-mamba ticket 19 removes its copy.
  - The doc of each `forward_packed` above and the module header of `utils::packing`
    name the origin in place of "a zero cache".
  - The module header of `reference` says that `block_forward_packed` unrolls the
    recurrence "from a zero state at each reset". It names the origin.

**References:**

- The semantics to copy: the module header of `../burn-mamba/src/packing.rs`, and the
  doc of `Mamba2::forward_packed` in `../burn-mamba/src/mamba2/mamba2.rs`. A family
  already takes `cache` and `origin`, with one row of the origin for each row of the
  batch. Each sequence gives what its own row gives in a batch of plain calls from the
  origin.
- The hop: `BackendHop::layer` in `src/modules/layers.rs` takes the cache of one slot,
  moves it to the inner backend for an untracked layer, and lifts the advanced cache.
  The origin of the slot takes the same move to the inner backend, and no lift.
  ADR-0003 gives the reason for the hop.
- The tests to extend or copy:
  - `src/reference/tests/packed.rs`: the packed tests of `Layer`, `Layers` and
    `VocabNetwork`.
  - `src/reference/tests/grad_horizon.rs`: a stack with a gradient horizon on
    `test_device().autodiff()`, and its checks of the gradients.
  - `src/block_contract/tests.rs`: `BrokenBlock` and its `Breach` cases.
- `docs/agents/testing.md`: the seams and the coverage gate of this repo.

**Constraints:**

- Read `docs/burn/autodiff-semantics.md` before you write the hop of the origins and
  the gradient tests: §1, §3 and §11. ADR-0003 gives the hop.
  - The origin of an untracked slot moves to the inner backend with `cache_to_inner`,
    as its cache does. On a plain origin, this does nothing (rule 3). The origin gets
    no lift, because the call does not return it.
  - An origin from the caller follows the rules of a cache. It has the checkpointing
    strategy of the stack, or an op panics (rule 2, trap 2). An origin that an earlier
    backward used needs a detach or a round trip first (trap 11). The docs of
    `Layers::forward_packed` say this.
  - `test_device()` gives a plain device. The gradient tests run on
    `test_device().autodiff()`, as the tests of `grad_horizon.rs` do.
  - A leaf origin is `t.detach().require_grad()` on that device (trap 10). A test reads
    the gradient of a leaf with `grad`. The leaf of an untracked slot gets no gradient.
- With the zero cache as the origin, no value changes. Do not change an expected value
  or a tolerance.
- The `Cargo.toml` version goes to 0.46.0 in the first commit that breaks the public
  API. The commit message states the breaks.
- Do not change burn-mamba. Its ticket 19 changes its adapters, and it needs the pushed
  commits of this ticket. The burn-mamba build uses its pin, so it does not break in the
  meantime.
- burn-deltanet implements `Block`, so it breaks at its next move of the pin. It is
  outside the access allowlist. State the break in the commit message, and do no work
  in burn-deltanet.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [ ] `Block::block_forward_packed`, `Layer::forward_packed`, `Layers::forward_packed`
      and `VocabNetwork::forward_packed` take an origin, as **Key interfaces** gives.
- [ ] A new test: a `Layers<RefBlock>` stack of 2 virtual layers runs `forward_packed`
      with a warm origin for each slot. Each segment gives the outputs that the stack
      gives over that segment alone, with those origins as its caches. A loss over the
      outputs gives a non-zero gradient to each origin.
- [ ] A new test: under a gradient horizon that leaves virtual layer 0 untracked, the
      origin of slot 0 gets no gradient. The origin of slot 1 gets a non-zero gradient.
- [ ] `packed_segments_equal_each_segment_alone` passes on `RefBlock`, and it fails on
      the new breach of `BrokenBlock`.
- [ ] The existing packed tests pass with `None` origins and with no other change.
- [ ] `cargo test --lib -- --test-threads=1` passes.
- [ ] `./scripts/check.sh` passes.
- [ ] `python3 scripts/coverage.py --base BASE` shows no lost condition. The base build
      takes some minutes, so run it in the background. Copy its lost items into a
      **Coverage result** under `## Comments`.
- [ ] `Cargo.toml` has version 0.46.0.

BASE is the last commit before the first commit of this ticket.

**Benches:** none in this repo. With the zero cache as the origin, no tensor op of a
forward changes.

**Out of scope:**

- burn-mamba: its ticket 19. It passes the origin in its adapters, and it moves the
  learnable initial state to the caller.
- An origin for `step`, `prime` or the forward with no packing. They have no resets.
- An origin for `BidiLayers` or for an H-Net. Neither takes packed rows.
- The noise on the weights in each block contract: ticket 19 of this repo.
- A change of `zero_caches_for`. The zero cache does not depend on the parameters, so
  application 0 gives the same zero cache as every other application.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Implementation notes

BASE is `8090359`. Its lib tests: 209 listed, 205 passed, 4 ignored. After the change:
212 listed, 208 passed, 4 ignored. The 3 new tests:

- `a_packed_forward_that_ignores_its_origin_breaks_packed_segments_equal_each_segment_alone`
  (`src/block_contract/tests.rs`).
- `a_packed_stack_starts_each_segment_from_the_origins` and
  `the_origin_of_an_untracked_layer_gets_no_gradient` (`src/reference/tests/packed.rs`).
  They are in `packed.rs`, not in `grad_horizon.rs`, because they use the layout helpers
  of `packed.rs`.

Choices that **Key interfaces** does not name:

- `BackendHop::to_layer(i, cache)` moves one cache to the backend of the virtual layer
  `i`. `BackendHop::layer` moves the cache with it, and the loop of `forward_rows` moves
  the origin with it. `BackendHop::tracks(i)` gives the tracked flag to both.
- `forward_rows` takes `Option<(&Packed, Vec<M::Cache>)>`: only packed rows have
  origins, so the layout and the origins go together. `run_layer` takes the layout with
  the origin of one layer.
- `Layers::forward_packed` makes the zero origins with `zero_caches`, on the device of
  the input after the class latents go into their slots. `forward_rows` makes the zero
  caches in the same way.
- `cache_row` of `block_contract` is `pub(crate)`. The stack test reads row `b` of the
  `Vec` of origins with it, as `src/modules/hnet/tests.rs` uses `cache_diff`.
- The contract draws `x`, then the incoming cache, then the origin. So `x` and the
  incoming cache get the same random values as at BASE.

The red runs:

- Before `RefBlock` took the origin, `ref_block_keeps_packed_segments_equal_each_segment_alone`
  failed: "the outputs of row 0 at [0, 3) when packed and alone differ by 0.10142427".
- Before `BrokenBlock` had the behaviour of `Breach::Origin`, its `should_panic` test
  failed.

`scripts/check.sh` of burn-stack has no prose check (the one in **Constraints** is in
burn-mamba). A hand run of the same compare (`tmp/prose-18.sh`, `ste-lint.py --enable
history` against `origin/main`) found no new hard violation in a changed file.

### Mutation result

The signature change needed the stack code before the two stack tests, so these tests
did not fail first. Two mutations show that they can fail. Each change is undone.

1. The loop gave the origin to the layer with no `hop.to_layer`. Then the horizon test
   failed: the origin of the untracked layer 0 got a gradient. The stack test passed.
2. The loop gave the origins in reverse order. Then both stack tests failed.

These runs were before the review. The review then made the stack test stronger (see
**Review**).

### Coverage result

`python3 scripts/coverage.py --base tmp/coverage-base-8090359.json`. The report is the
`--save` report of BASE `8090359` from its git worktree.

| measure | base | working tree |
|---|---|---|
| lines | 3975 of 4508 (88.2%) | 3999 of 4532 (88.2%) |
| branches | 295 of 412 (71.6%) | 295 of 412 (71.6%) |
| conditions | 121 of 206 (58.7%) | 121 of 206 (58.7%) |

Lost items: 0 lines, 0 branches, 0 conditions.

### Review

`/mattpocock-skills:code-review` ran on `git diff 8090359`, with one Standards agent and
then one Spec agent. The reports are `tmp/review-t18-standards.md` and
`tmp/review-t18-spec.md`. The Spec agent found no missing requirement, no scope creep
and no defect.

Fixed:

- The doc of `Block::block_forward_packed` had 7 sentences on two topics. The gradient
  of the origin and the default of a container are a paragraph of their own.
- The docs and the horizon test said "untracked slot" and "tracked slot". They use the
  glossary terms **Untracked layer** and **Tracked layer**. The test name is
  `the_origin_of_an_untracked_layer_gets_no_gradient`.
- The doc of `to_layer` had two phrasal verbs. The git history of this ticket gives
  them. It says "moves the cache to the inner backend" and "does not move back to the
  autodiff backend".
- "Slot" had two senses in the docs of `Layers::forward_packed` and
  `VocabNetwork::forward_packed`: a cache of the stack and an opening slot. A cache of
  the stack is "each virtual layer". The origin of a layer has one wording, "row `b` of
  its origin", in the docs of the block, the layer, the stack, the network and
  `utils::packing`.
- "The call does not return the origins." was in the paragraph on the class latents. It
  is in the paragraph on the origins.
- The header of `src/reference/tests/packed.rs` names the origins.
- `BackendHop::tracks(i)` replaces two copies of `is_none_or(|t| t[i])`.
- The test helper `rows_of` repeated `cache_row`. It is gone.
- Three names: the per-layer `packed` of the loop (another type than the `packed` of
  the call) is `packed_origin`. The `x_bsd` of the closure in the contract is
  `tokens_bsd`. The closure `zero` of the layer test is `zero_rows`.
- Spec note 1: no stack test checked "The positions before the first reset of a row
  continue from the cache of that row". In
  `a_packed_stack_starts_each_segment_from_the_origins`, the first segment of row 1
  starts at 6, and the incoming caches are warm caches that differ from the origins. The
  test compares positions 0..6 of row 1 with the stack alone from its incoming caches.
- Spec note 2: the doc of `VocabNetwork::forward_packed` said "from `origins`". It says
  "row `b` of its origin in `origins`".

Not fixed:

- The count of the origins has an `assert_eq!` in `Layers::forward_packed` and an
  `expect` in the loop. The assert gives the caller error with a clear message. The
  `expect` unwraps the iterator, and it cannot fail after the assert.
- `forward_rows` takes a tuple, not a named struct. One private call path builds it, and
  the name `packed_origin` of the per-layer tuple makes its content clear.
- The `cache, origin` pair in four signatures is the **Key interfaces** of the ticket.
