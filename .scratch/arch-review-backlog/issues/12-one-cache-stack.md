# 12: The cache stack is one type of burn-stack

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of burn-stack
commit `b198fa5` and burn-mamba commit `7807d31b`. The review compiled nothing.

**Files:** `src/modules/cache.rs:44-66` (`CacheStack`), `src/modules/mod.rs:104-110`
(`Block::Caches`), `src/modules/layers.rs:424-450,597-629,799-808`,
`src/modules/bidi.rs:316-385`, `src/modules/hnet/cache.rs`,
`src/block_contract.rs:140,545`, `src/reference.rs:47-69`,
`../burn-mamba/src/family/adapters.rs`, `../burn-mamba/src/family/cache_traversal.rs`,
`../burn-mamba/src/family/block.rs` (`MambaCaches`), the `cache.rs` of each family.

**Problem:** Each family writes a struct around a `Vec`, a `CacheStack` impl and a
cache traversal that only forwards to the `Vec`. There are 7 such types: `RefCaches`,
`Mamba1Caches`, `Mamba2Caches`, `Mamba3DoubleSsdCaches`, `Mamba3SingleSsdCaches`,
`Mamba3Caches` and `MambaCaches`. The 5 `CacheStack` impls do not agree:

- 4 of them unwrap an empty slot in `from_slots`. `MambaCaches` keeps it.
- `Mamba3Caches::from_slots` guesses the pathway from slot 0.

The contract `cache_stack_moves_every_slot` tests only these impls. Deletion test:
with the 7 types deleted, no complexity reappears, because `modules/cache.rs` already
gives `Vec<C>` a cache traversal.

**Direction:** The containers hold `Vec<M::Cache>`. `Block::Caches` and `CacheStack`
go. The detach of a stack is one function over the cache traversal.

**Second step, same seam:** A slot is never empty. `block_forward` and `block_step`
take `Self::Cache`, and the container calls `zero_cache`. Then the rule "the zero
cache equals no cache" leaves the interface of `Block`, with its contract
`zero_cache_equals_no_cache`. `Layers::prime` with no caches is the one path that
starts from empty slots now (`layers.rs:622-627`). Decide this step at triage.

**Cost:** A break of the public API of both crates. The LM loops and the examples name
the cache stack types (`MambaCaches`, `HNetCaches`).

**Related:** `../burn-mamba/.scratch/arch-review-backlog/issues/18-pathway-option.md`
deletes the enum `Mamba3Caches` first, which makes this ticket smaller.

Split this ticket by repo at triage.

## Triage notes

**Checks against the code** (burn-stack at `ebea2bf`, which has the code of the pin
`ec7c913`, and burn-mamba at `6a4633a5`):

- After burn-mamba ticket 18, 5 types wrap a `Vec`: `RefCaches`, `Mamba1Caches`,
  `Mamba2Caches`, `Mamba3Caches` and `MambaCaches`. Each has a `CacheStack` impl. The
  test block of the contract tests has a sixth impl, `BrokenCaches`.
- 4 of the 5 impls unwrap an empty slot in `from_slots`. `MambaCaches` keeps it. Only
  the burn-mamba test `the_flat_caches_keep_empty_slots` uses that.
- The cache traversals of `RefCaches`, `Mamba1Caches`, `Mamba2Caches` and
  `Mamba3Caches` only forward to the `Vec`. `impl CacheTensors for Vec<C>` already
  exists in `src/modules/cache.rs`.
- `Layers::forward`, `Layers::step` and `BidiLayers::forward` build the zero caches
  when they get `None`. Then each layer gets `Some(cache)`. Only `Layers::prime` with
  no caches starts from empty slots. Its cascade fills each slot before it returns.
- Mamba-1, Mamba-2, Mamba-3 and `RefBlock` replace a missing cache with their own zero
  cache. So a call with the zero cache gives the values of a call with `None`.
- `CacheStack::detach` puts each slot onto its own device. `cache_detach` on a `Vec`
  puts each tensor onto the device of the first tensor, and it panics on an empty
  `Vec`.
  - The backend hop lifts each slot onto the device of the stack. So no code puts the
    slots of one stack on different devices.
  - A stack with no layer already panics in `Layers::zero_caches`.
- `src/reference/tests/class.rs` and `src/reference/tests/grad_horizon.rs` call
  `prime` with no caches. So they cover a `prime` that starts from the zero caches,
  also with a cut.
- 7 tests serve only the two contracts that go: `ref_block_keeps_zero_cache_equals_no_cache`,
  `a_zero_cache_of_ones_breaks_zero_cache_equals_no_cache`,
  `a_step_from_no_cache_of_ones_breaks_zero_cache_equals_no_cache`,
  `an_empty_row_from_no_cache_with_a_state_of_ones_breaks_padded_rows_equal_each_row_alone`,
  `ref_block_keeps_cache_stack_moves_every_slot`,
  `slots_out_of_order_break_cache_stack_moves_every_slot` and
  `a_traversal_that_skips_a_slot_breaks_cache_stack_moves_every_slot`.
- 5 breaches of the test block serve only these tests: `ZeroCache`, `NoCacheStep`,
  `EmptyRowFromNoCache`, `StackSlots` and `StackTraversal`. After the change, no block
  gets `None`, so `NoCacheStep` and `EmptyRowFromNoCache` cannot occur.
- The burn-mamba bench calls `block_forward` with `None` in its forward and train
  runners, and `block_step` from `None` in its step runner.
- No `.out-of-scope/` directory exists in either repo.

**Decisions of the maintainer** (a grilling session):

1. The second step is part of this ticket. A block always gets a cache.
2. The containers hold a bare `Vec<M::Cache>`. Neither repo adds an alias for it.
   `HNetCaches` stays a struct, because it holds stages and is not a list.
3. The free function `cache_detach` is the one detach. `CacheStack::detach` and
   `HNetCaches::detach` go. One call detaches all the caches of a stack:
   `cache_detach(caches)`. No extension trait gives a method form.
4. `zero_caches_for` does not change. burn-mamba ticket 19 builds each slot from its
   own real layer and application.
5. `cache_stack_moves_every_slot` goes. One container test checks the traversal of a
   `Vec` of caches.
6. The burn-mamba half is the new burn-mamba ticket 23, blocked by this ticket. This
   ticket lands before tickets 15 and 16, because they change the same signatures.
7. The family API of burn-mamba keeps its `Option` (ticket 23).
8. The methods of one `Layer` take `M::Cache`. The methods of each container keep
   `Option`.
9. `zero_cache_equals_no_cache` goes, and no contract replaces it. Its doc gave the
   reason for it: `Layers::prime` started from no cache. The other contracts start
   from `zero_cache`.
10. No ADR. The doc of `Block` states the rule.
11. burn-mamba ticket 19 waits for burn-mamba ticket 23.
12. No new glossary term. The docs say "the caches of a layer stack". The phrase
    "cache stack" goes, because it names the deleted trait.

**One change after the grilling:** decision 5 put the new test in
`src/modules/cache/tests.rs`. The test needs a stack of `RefBlock` layers, so it is a
container test. ADR-0005 and `docs/agents/testing.md` put a container test in
`src/reference/tests/`. So the test goes into `src/reference/tests/cache.rs`, beside
`detach_keeps_the_device_of_each_slot`.

## Agent brief

**Category:** enhancement

**Summary:** The caches of a layer stack are a `Vec` of block caches, and a block
always gets a cache. `CacheStack` and `Block::Caches` go.

**Current behaviour:**

- `Block` has the associated type `Caches: CacheStack<Cache = Self::Cache>`. Each
  family writes a struct around a `Vec`, a `CacheStack` impl and a cache traversal
  that forwards to the `Vec`.
- `CacheStack` has `slot_count`, `into_slots`, `from_slots` and the provided method
  `detach`.
- `block_forward`, `block_forward_packed` and `block_step` take
  `Option<Self::Cache>`. A `None` starts from the zero cache. The contract
  `zero_cache_equals_no_cache` states that the two starts give the same values.
- `Layer::forward`, `Layer::forward_packed` and `Layer::step` take
  `Option<M::Cache>`.
- `Layers::prime` with no caches starts each slot from no cache, and the block fills
  the slot.
- `HNetStageCache` and `HNetCaches` hold `E::Caches` and `M::Caches`. They need the
  bounds `E::Caches: CacheTensors` and `M::Caches: CacheTensors`, and two
  hand-written `Clone` impls. `HNetCaches::detach` calls `cache_detach`.
- The contract `cache_stack_moves_every_slot` tests `from_slots`, `into_slots` and the
  traversal of `Block::Caches`.

**Desired behaviour:**

- Each container gives the same outputs and the same caches as before, for each call.
- The caches of a layer stack are `Vec<M::Cache>`, one cache for each virtual layer.
  A container takes `Option<Vec<M::Cache>>` and returns `Vec<M::Cache>`.
- A block always gets a cache. For a call with no caches, a container builds the zero
  caches and gives each layer its cache.
- One function detaches each kind of cache: `cache_detach`. It takes one block cache,
  the caches of a stack, an `HNetCaches` or a tuple of caches.

**Key interfaces:**

- **`Block`**:
  - The associated type `Caches` goes. `Cache: CacheTensors` stays.
  - The three calls take the cache with no `Option`:
    `block_forward(&self, x, cache: Self::Cache, options, pad)`,
    `block_forward_packed(&self, x, cache: Self::Cache, options, reset)` and
    `block_step(&self, x, cache: Self::Cache)`. The return types do not change.
  - The trait doc and the doc of `zero_cache` state the rule: a block always gets a
    cache, and a container starts a slot from `zero_cache`. A family can accept no
    cache in its own API. The paragraph "The zero cache equals no cache" goes.
- **`CacheStack`** goes, with its four methods. No module and no prelude exports it.
- **`Layer`**: `forward`, `forward_packed` and `step` take `M::Cache`.
- **The containers** keep an `Option` for the incoming caches: `Layers`,
  `BidiLayers`, `LatentNetwork`, `VocabNetwork`, `HNet` and `HNetVocabNetwork`. The
  type in the `Option` is `Vec<M::Cache>`, or `HNetCaches`.
  - `Layers::zero_caches` returns `Vec<M::Cache>`.
  - `Layers::prime` with no caches builds the zero caches when at least one latent is
    due. When no latent is due, it returns the caches as they came, `None` included.
  - Inside `Layers`, the private slot list can stay `Vec<Option<M::Cache>>`.
- **`HNetStageCache` and `HNetCaches`** keep their fields. The `encoder`, `decoder`
  and `main` fields are `Vec<E::Cache>` or `Vec<M::Cache>`.
  - The bounds `E::Caches: CacheTensors` and `M::Caches: CacheTensors` go from each
    item. No new bound replaces them.
  - `Clone` is a derive.
  - `HNetCaches::detach` goes.
- **`cache_detach`** does not change. Its doc says that one call also detaches all
  the caches of a stack.
- **`RefBlock`**: `RefCaches` goes, with its `type Caches`.
- **The `examples` module**:
  - `LmModel` keeps its associated type `Caches`. The doc of
    `LmModel::detach_caches` names `cache_detach`.
  - The sampler of tiny-stories loses the bound `M::Caches: CacheTensors`. Its
    `Prefill` holds `Vec<M::Cache>`.
- **The block contracts**:
  - `zero_cache_equals_no_cache` and `cache_stack_moves_every_slot` go, with
    `check_slots`. The two-stack contracts compare the caches of a stack with the
    cache traversal of the `Vec`.
  - Each other contract starts from `block.zero_cache(…)` where it gave `None`.
  - `padded_rows_equal_each_row_alone` runs from a warm cache and from the zero
    cache. In both runs, an empty row gives its row of the incoming cache. The special
    case "its row of the zero cache" goes.
  - The docs of the contracts say "from the zero cache", not "from no cache".
  - The module header names no removed contract and no `Block::Caches`.
- **The contract tests**:
  - The 7 tests of the **Triage notes** go.
  - The breaches `ZeroCache`, `NoCacheStep`, `EmptyRowFromNoCache`, `StackSlots` and
    `StackTraversal` go, with `BrokenCaches`.
  - `a_broken_block_without_a_breach_keeps_every_contract` does not call the two
    removed contracts.
- **The container tests**:
  - `detach_keeps_the_device_of_each_slot` calls `cache_detach` on the caches of the
    stack. Its checks do not change.
  - `detach_keeps_the_values_and_the_device_of_the_cache` of the H-Net calls
    `cache_detach`. Its checks do not change.
  - **A new test, `the_caches_of_a_stack_move_each_slot`**, goes beside
    `detach_keeps_the_device_of_each_slot`. It is a container test (ADR-0005). It
    has these parts:
    - A stack of 2 `RefBlock` layers gives two caches: the first after one window, and
      the second after one more window.
    - `assign_in_place` of the second caches into the owned buffers of the first
      caches gives each slot of the second caches, in its place.
    - The traversal of two lists with different lengths panics with "the two caches
      differ in slot count". The test checks the panic with `catch_unwind`.
- **The docs**:
  - The phrase "cache stack" goes from each doc. The docs say "the caches of a layer
    stack".
  - The module header of `modules::cache` describes the caches of a layer stack as a
    `Vec` of block caches, with no trait.
  - The header of `src/lib.rs` gives the plug-in surface with no `CacheStack` and no
    `Caches` type.
  - `README.md`: the family example has no `MyCaches` and no `CacheStack` impl. Its
    `Block` impl takes the cache with no `Option`.
  - `CLAUDE.md`: the first paragraph and the File Map line of `cache.rs` name no
    `CacheStack`.
  - `GLOSSARY.md` does not change.

**Constraints:**

- Do not change a value, an expected value or a tolerance. A test changes only in
  these cases:
  - It names a removed item.
  - It gives `None` to a block or to a layer.
  - **Key interfaces** names it.
- Add only the test of **Key interfaces**.
- Do not change `zero_caches_for`. It builds each slot from application 0 of the
  first real layer. Ticket 19 of burn-mamba changes it.
- The `Cargo.toml` version goes to 0.44.0 in the first commit that breaks the public
  API. The commit message states the breaks.
- Do not change burn-mamba. Its ticket 23 changes it, and it needs the pushed commits
  of this ticket. The burn-mamba build uses its pin, so it does not break in the
  meantime.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [x] This command finds nothing:
      `rg -w 'CacheStack|RefCaches|BrokenCaches|from_slots|into_slots|slot_count|zero_cache_equals_no_cache|cache_stack_moves_every_slot|check_slots|ZeroCache|NoCacheStep|EmptyRowFromNoCache|StackSlots|StackTraversal' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] This command finds nothing:
      `rg -i -e 'cache stack' -e 'zero cache equals no cache' -e 'from the zero cache and from no cache' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] `rg -n '::Caches\b|type Caches' src` finds only lines of the `examples` module,
      and each line names the associated type of `LmModel`.
- [x] `cargo test --lib -- --list` lists 6 tests fewer than BASE. One of them is
      `the_caches_of_a_stack_move_each_slot`.
- [x] `cargo test --lib -- --test-threads=1` passes. It has 6 passed tests fewer than
      BASE, and the same count of ignored tests.
- [x] A mutation check: in the traversal of `Vec<C>`, reverse the order of the second
      list. Then `the_caches_of_a_stack_move_each_slot` fails. Undo the change. Write
      the result under `## Comments`.
- [x] `./scripts/check.sh` passes.
- [x] `python3 scripts/coverage.py --base BASE` shows no lost condition. The base build
      takes some minutes, so run it in the background. Copy its lost items into a
      **Coverage result** under `## Comments`.
- [x] `Cargo.toml` has version 0.44.0.

BASE is the last commit before the first commit of this ticket.

**Benches:** none in this repo. The burn-mamba bench changes in ticket 23.

**Out of scope:**

- burn-mamba: its ticket 23.
- A slot built from its own real layer and application: burn-mamba ticket 19.
- The detach of the carried caches in the LM loop: ticket 15.
- `Block::Options`: ticket 16.
- A method form of the detach, or an extension trait for it.
- burn-deltanet.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Names after burn-mamba ticket 18

The maintainer accepted burn-mamba ticket 18
(`../burn-mamba/.scratch/arch-review-backlog/issues/18-pathway-option.md`). After it,
these parts of this ticket change:

- `Mamba3DoubleSsdCaches` and `Mamba3SingleSsdCaches` go. So the wrappers around a
  `Vec` are 5 types, not 7: `RefCaches`, `Mamba1Caches`, `Mamba2Caches`,
  `Mamba3Caches` and `MambaCaches`. The two removed types have no `CacheStack` impl,
  so the impls stay 5.
- `Mamba3Caches` is a struct `{ caches: Vec<Mamba3Cache> }`, with the form of
  `Mamba2Caches`. Its `from_slots` unwraps each slot, as the impls of the other
  families do. The bullet "`Mamba3Caches::from_slots` guesses the pathway from slot 0"
  is stale. The one difference between the impls that stays: `MambaCaches` keeps an
  empty slot.
- `Mamba3Cache` is one struct, and the scan options select the pathway. So the
  containers can hold `Vec<Mamba3Cache>` with no pathway rule.
- `Mamba3Caches` stays in ticket 18, because `Block::Caches` needs a `CacheStack`
  type. The pinned burn-stack has no `impl CacheStack for Vec<C>`, and the orphan
  rule stops burn-mamba from adding one for `Vec<Mamba3Cache>`.

### Implementation notes

BASE is `a52c6b1`. Its lib tests: 216 listed, 212 passed, 4 ignored. After the change:
210 listed, 206 passed, 4 ignored.

Two choices that **Key interfaces** does not name:

- `BidiLayerPair::forward` takes `M::Cache` for each pass, as `Layer` does. Its
  helper calls `block_forward`. No code in burn-stack or in burn-mamba calls it.
- Inside `Layers` and `BidiLayers`, the caches of the loop are a plain `Vec<M::Cache>`.
  The backend hop of one layer takes a cache and returns the advanced cache. So the
  loop has no empty slot.

The `zero_caches_for` change is only its return type (`Vec<M::Cache>`). It still
builds each slot from application 0 of the first real layer.

### Mutation result

In `impl CacheTensors for Vec<C>`, `.zip(other)` became `.zip(other.into_iter().rev())`.
Then `the_caches_of_a_stack_move_each_slot` failed:
`slot 0 of the moved caches and of their source differ by 1.695455`. The change is
undone.

### Coverage result

`python3 scripts/coverage.py --base tmp/coverage-base-a52c6b1.json`. The report is the
`--save` report of BASE `a52c6b1` from its git worktree.

| measure | base | working tree |
|---|---|---|
| lines | 4131 of 4665 (88.6%) | 4027 of 4560 (88.3%) |
| branches | 299 of 418 (71.5%) | 299 of 418 (71.5%) |
| conditions | 122 of 209 (58.4%) | 122 of 209 (58.4%) |

Lost items: 0 lines, 0 branches, 0 conditions. The line count drops because
the change deletes covered code (`CacheStack`, `RefCaches`, the two contracts).

### Review

`/code-review` ran on `git diff a52c6b1`, with one Standards agent and then one Spec
agent. The reports are `tmp/review-t12-standards.md` and `tmp/review-t12-spec.md`.
No hard violation, and no missing requirement.

Fixed:

- The doc of `detach_keeps_the_device_of_each_slot` said that each slot returns to
  its own device. `cache_detach` on a `Vec` puts each tensor onto the device of
  the first tensor. The doc now says "the device of the stack".
- The doc of `Block`: "A family can accept no cache in its own API" can also mean
  that a family refuses each cache. The doc now says that the API of a family can
  take an `Option` of its cache, outside of the trait.
- Names: the advanced caches of the loops of `Layers` and `BidiLayers` are
  `advanced`, not `out`. The inner list of the cascade is `after`, so it does not
  hide the `next` of the loop. `STACK_LAYERS` is `CUT_REAL_LAYERS`, because only the
  cut contract uses it. In the contracts, the closure that takes a block is
  `zero_of`.

Not fixed:

- The slot check of `the_caches_of_a_stack_move_each_slot` does not call
  `assert_same_caches`. Its message names "the final caches of virtual layer", and
  the moved caches are not final caches.
- The test does not share `assert_panics_with` of `grad_horizon.rs`. A move of that
  helper changes a test file that **Constraints** does not let this ticket change.
- `BackendHop` does not own the loop over the caches. That refactor is outside this
  ticket.
- `BidiLayerPair::forward` takes `M::Cache` (see the implementation notes). The
  commit message names it with the breaks.

### Decision 4 after the triage of burn-mamba ticket 19

Burn-mamba ticket 19 does not change `zero_caches_for`. The learnable initial state
moves out of the block, into a cache that the caller gives. So no zero cache reads a
parameter, and application 0 gives the same zero cache as each other application. The
change of decision 4 is not necessary. ADR-0009 of burn-mamba keeps its consequence
for a hand-built mixed stack.
