# 20: A causal block is a block with a step

Status: resolved

Blocked by: None

The triage of ticket 14 (`14-stack-unit.md`) split it into three tickets. This ticket
is the first one. The **Triage notes** of ticket 14 give the checks against the code,
the decisions of the maintainer and the rejected options.

## Agent Brief

**Category:** enhancement

**Summary:** The `Block` trait splits in two. `Block` keeps the forward part, which
every block has. A new trait `CausalBlock: Block` holds the step and the packed rows.
Each container asks for `CausalBlock` only on a call that needs it. The five block
contracts that also check the step each split into a forward contract and a step
contract.

**Context:** The order of the tickets:

1. This ticket. It changes no value: each output of each call stays the same. It does
   not touch burn-mamba, which builds against its pin. Push the commits when the
   ticket is complete and reviewed.
2. `14-stack-unit.md` (this repo): `BidiBlock<M>`, a bidirectional block, implements
   `Block` and not `CausalBlock`. A bidirectional stack becomes a `Layers<BidiBlock<M>>`.
   Ticket 14 needs these parts of this ticket: the forward of `Layer`, `Layers`,
   `LatentNetwork` and `VocabNetwork` on `M: Block`, and the forward contracts.
3. burn-mamba `.scratch/arch-review-backlog/issues/27-bidi-block.md`: the Mamba blocks
   implement both traits, and the pin moves.

**Current behavior:**

- `Block` has the associated types `Cache` and `Options`, and these methods:
  `block_forward`, `block_forward_packed` (its default panics), `reset_align` (its
  default is `None`), `block_step`, `zero_cache` and `untied_params`. The doc of
  `block_forward` also says that the run of a row "equals `step` unrolled over" its
  real tokens.
- Each container has one impl block, bound by `M: Block`, for its forward and its
  step: `Layer`, `Layers` (with `BackendHop` and `zero_caches_for`), `LatentNetwork`,
  `VocabNetwork`, `HNet`, `HNetMain` and `HNetVocabNetwork`. The H-Net caches and
  `examples::tiny_stories::sample::generate` also take `M: Block`.
- Only `Layer::step` and `Layer::forward_packed` call a causal method, apart from the
  block contracts.
- The crate has 11 block contracts. Five of them check the forward, and then also the
  step:
  - `record_round_trip_keeps_the_block` and `json_round_trip_keeps_the_config` compare
    the outputs of `step_unrolled` before and after the load.
  - `cache_traversal_moves_every_field` makes its two caches with `step_unrolled`. It
    compares the forward and then the step from the moved cache.
  - `untied_stack_equals_the_stack_of_its_application_views` compares the forward of
    the untied stack with `layers_step_unrolled`.
  - `cut_keeps_the_outputs_and_the_caches` compares the forward, and then
    `layers_step_unrolled`, with a cut and with no cut.
- `forward_equals_step_unrolled`, `forward_splits_into_windows_through_the_cache` and
  `packed_segments_equal_each_segment_alone` are causal. `padded_rows_equal_each_row_alone`
  and the two Muon contracts use only the forward.

**Desired behavior:**

- `Block` holds `Cache`, `Options`, `block_forward`, `zero_cache` and `untied_params`.
  `CausalBlock: Block` holds `block_step`, `block_forward_packed` and `reset_align`,
  with the defaults of today.
- The doc of `CausalBlock` states the causal property. The output at a position reads
  only that position and the positions before it. So a causal block has these
  properties:
  - the forward of a row equals `block_step` unrolled over its real tokens,
  - a forward splits into windows through the cache,
  - a row can hold packed segments.

  The sentence about `step` moves from the doc of `block_forward` to this doc.
- The containers split their impl blocks by call:
  - `Layer`, `Layers`, `LatentNetwork` and `VocabNetwork`: each call of the forward
    path takes `M: Block`. This includes `forward_padded`, the gradient horizon and
    its `BackendHop`, `zero_caches`, `class_latent_output_indices` and `retie`.
    `step`, `prime`, `forward_packed` and the helpers that only they call take
    `M: CausalBlock`.
  - The H-Net and `generate` take `CausalBlock` as a whole. The routing of the H-Net
    reads the previous token, and its decode steps.
  - A struct keeps the bound that it has today (`M: Module` or `M: Block`).
  - `BidiLayers` calls only `block_forward`, so it stays on `M: Block`. Ticket 14
    deletes it.
- `RefBlock`, the private `BrokenBlock` and every other block in the tests implement
  both traits.
- A new private test block implements `Block` and not `CausalBlock`. For example, it
  wraps a `RefBlock`. It shows that the forward path needs only `Block`.
- The five mixed contracts each split in two. The forward half keeps the name, takes
  `C::Block: Block` and holds the forward checks of today. The step half takes
  `C::Block: CausalBlock` and holds the step checks of today:

  | Contract today | Forward half (`Block`) | Step half (`CausalBlock`) |
  |---|---|---|
  | `record_round_trip_keeps_the_block` | same name | `record_round_trip_keeps_the_block_in_the_step` |
  | `json_round_trip_keeps_the_config` | same name | `json_round_trip_keeps_the_config_in_the_step` |
  | `cache_traversal_moves_every_field` | same name | `cache_traversal_moves_every_field_in_the_step` |
  | `untied_stack_equals_the_stack_of_its_application_views` | same name | `untied_stack_equals_the_stack_of_its_application_views_in_the_step` |
  | `cut_keeps_the_outputs_and_the_caches` | same name | `cut_keeps_the_outputs_and_the_caches_in_the_step` |

  The names of the step halves can change. The forward half of
  `cache_traversal_moves_every_field` makes its two caches with `block_forward` calls,
  not with `step_unrolled`.
- `forward_equals_step_unrolled`, `forward_splits_into_windows_through_the_cache` and
  `packed_segments_equal_each_segment_alone` take `C::Block: CausalBlock`.
  `padded_rows_equal_each_row_alone` and the two Muon contracts take `Block`. So the
  crate has 16 contracts: 8 on `Block` and 8 on `CausalBlock`.
- The module header of `block_contract` names the two groups. A contract on `Block`
  applies to every block. A contract on `CausalBlock` applies to a causal block. Its
  example of a contract that does not apply (a `reset_align` of `None`) names
  `CausalBlock::reset_align`.

**Key interfaces:**

```rust
pub trait Block: Module + burn::module::ModuleDisplay {
    type Cache: CacheTensors;
    type Options;
    fn block_forward(&self, x: Tensor<3>, cache: Self::Cache, options: Self::Options,
        pad: Option<Tensor<2, Bool>>) -> (Tensor<3>, Self::Cache);
    fn zero_cache(&self, batch: usize, device: &Device) -> Self::Cache;
    fn untied_params(&self) -> Vec<crate::utils::UntiedParam>;
}

pub trait CausalBlock: Block {
    fn block_step(&self, x: Tensor<2>, cache: Self::Cache) -> (Tensor<2>, Self::Cache);
    fn block_forward_packed(&self, x: Tensor<3>, cache: Self::Cache, origin: Self::Cache,
        options: Self::Options, reset: Tensor<2, Bool>) -> (Tensor<3>, Self::Cache) { /* panics */ }
    fn reset_align(&self, options: &Self::Options) -> Option<usize> { None }
}
```

`BlockConfig` does not change: `type Block: Block`. A caller that needs a causal block
adds `C::Block: CausalBlock`. The crate root and `modules` export `CausalBlock`.

**Names that stay:**

| Name | What it is |
|---|---|
| `Block` | The name stays. The trait now holds only the forward part. |
| `BlockConfig` | No change. |
| The 11 contract names of today | Each one stays, as a whole contract or as the forward half of a split. |
| `step_unrolled`, `layers_step_unrolled` | The private helpers of the step halves. |
| `BidiLayers`, `BidiLayerPair`, `BidiShape`, `BidiSchedule` | No change here. Ticket 14 deletes them. |

**References:**

- The module headers: `src/modules/mod.rs` (the docs of `Block` and `BlockConfig`),
  `src/block_contract.rs` (the form of a contract), `src/reference.rs` (`RefBlock`),
  `src/lib.rs` (the plug-in surface and the three calls).
- The tests to copy: `src/block_contract/tests.rs`. Each contract has a
  `ref_block_keeps_*` test, and each breach of `Breach` has an `a_*_breaks_*` test.
  `a_broken_block_without_a_breach_keeps_every_contract` runs each contract.
- The seams of `docs/agents/testing.md`: "Block contracts" and "Containers with
  `RefBlock`".
- ADR-0002 (the code is block-agnostic) and ADR-0005 (`RefBlock` is load-bearing).

**Burn autodiff rules** (`docs/burn/autodiff-semantics.md`): the two halves of the cut
contract move caches to the inner backend and back, as the whole contract does today.
§1 rules 2 and 8, §6 and §11 trap 4 apply. The split must not change which tensors
move.

**Acceptance criteria:**

- [ ] `Block` and `CausalBlock` have the members of **Key interfaces**, with a doc for
      each one. The doc of `CausalBlock` states the causal property.
- [ ] The forward path of `Layer`, `Layers`, `LatentNetwork` and `VocabNetwork` takes
      `M: Block`. `step`, `prime` and `forward_packed` take `M: CausalBlock`. The H-Net
      and `generate` take `CausalBlock`.
- [ ] A test runs the private block with no `CausalBlock` impl in a `Layers` forward
      with a cut (`GradHorizon::last(1, 2)`) and in a `LatentNetwork` forward. The
      outputs equal those of the same weights in `RefBlock`, within `dtype_tol(1e-6)`
      with `max_rel_diff`. The same block passes the 8 forward contracts.
- [ ] The crate has the 16 contracts of **Desired behavior**, each with the bound of
      its group.
- [ ] Each half keeps the tests of its whole:
      - a `ref_block_keeps_*` test on each `RefBlock` setting of `ref_configs`,
      - each `a_*_breaks_*` test, on each half that its breach breaks.

      The JSON breach that writes `Step` breaks only the step half of the JSON
      contract. So the forward half gets a new breach whose parsed config changes the
      forward. `a_broken_block_without_a_breach_keeps_every_contract` runs all 16.
- [ ] No expected value and no tolerance of an existing test changes.
- [ ] The docs describe the code of this ticket:
      - `GLOSSARY.md` has the new term **Causal block** in "Blocks and layers". Add it
        through `/mattpocock-skills:domain-modeling`. For example: "A block whose
        output at a position reads only that position and the positions before it. It
        has a step." The term **Block contract** does not say "every block", because a
        causal block has more contracts than a block.
      - The header of `src/lib.rs` names both traits in the plug-in surface. A family
        implements both.
      - The header of `src/block_contract.rs` names the two groups.
- [ ] A test that passes at its first run gets the check of "A test that cannot fail
      first" (`docs/agents/testing.md`). The **Mutation result** under `## Comments`
      gives each break and the tests that it failed.
- [ ] `Cargo.toml` takes the next minor version (0.48.0 when it is free) in the first
      commit that breaks the public API.
- [ ] `cargo test --lib --features examples-common -- --test-threads=1` passes.
- [ ] `./scripts/check.sh` passes. `cargo check --all-targets --features
      examples-common` and `cargo doc --no-deps --features examples-common` give no
      warnings.
- [ ] The coverage gate of `docs/agents/testing.md`, with `BASE` the last commit
      before this ticket. Save the base report at the start, in the background. The
      compare shows no lost item, or the **Coverage result** under `## Comments` names
      each lost item with its reason.

**Out of scope:**

- Each bidirectional type, and the bidirectional block: ticket 14.
- burn-mamba: ticket 27. burn-deltanet is outdated, and a change does not need to
  update it.
- `Block::Options` and the `options` parameters: ticket 16.
- A change of a value or of the order of an op.

## Comments

### Implementation notes

BASE is `c62e1a4`. The pin of burn-mamba is `3d1ab02`, and its `[patch]` is off. So
burn-mamba builds as before.

- `Layers::forward_rows` serves the forward and the packed forward, and it needs only
  `Block`. `Layers::forward_packed` gives it `Layer::forward_packed` as a function
  pointer (the private alias `LayerForwardPacked`). So the order of the ops and the
  tensors that the backend hop moves do not change.
- `Layers::only_start_latents` stays on `Block`. It reads only the class latents, and
  the captured-step tests and `generate` also call it.
- The H-Net caches keep `Block` (a struct and its `CacheTensors` impl). The impls of
  `HNetMain`, `HNet` and `HNetVocabNetwork` take `CausalBlock`. The H-Net builders
  (`HNetShape::init`, `HNetVocabShape::init`, `muon_plan`) keep a plain `BlockConfig`,
  as `LayersBuilder` does. So an H-Net of a block with no step builds, but it does not
  run.
- `CausalBlock` is in `modules` and in `prelude`. The crate root exports `Block` only
  through these two, so `CausalBlock` follows it.
- The forward half of each split contract keeps the random draws of the whole
  contract, in the same order. The forward half of the cache traversal makes its two
  caches with `block_forward` over one token each.
- The new breach `Breach::JsonForward` writes `Record` in the JSON. So the block of the
  parsed config adds its own constant to each output. The breach that writes `Step`
  has the name `Breach::JsonStep`.
- `a_config_that_its_json_changes_breaks_json_round_trip_keeps_the_config` uses
  `JsonForward` and expects the message of the forward. Its breach that writes `Step`
  and its message of the step are in
  `a_config_that_its_json_changes_breaks_json_round_trip_keeps_the_config_in_the_step`.
  There, the contract name in the message is that of the step half. No other expected
  value and no tolerance changes.
- The untied contract had no breach test. Its step half has one:
  `a_step_that_differs_breaks_untied_stack_equals_the_stack_of_its_application_views_in_the_step`,
  with `Breach::Step` on an untied block. Mutation A6 below fails it.
- The private block with no step is `ForwardOnlyBlock` in
  `src/reference/tests/forward_only.rs`. It wraps a `RefBlock`. The tests build the
  `RefBlock` stack or network, and then wrap each of its blocks. So both hold the same
  weights.
- The docs: the header of `src/lib.rs`, the headers of `src/modules/mod.rs`,
  `src/block_contract.rs`, `src/reference.rs` and the H-Net, `README.md`, `CLAUDE.md`,
  `docs/agents/testing.md` and the links of `src/utils/packing.rs`. `GLOSSARY.md` has
  **Causal block**, and **Block contract** does not say "every block".

### Mutation result

Each run is `cargo test --lib --features examples-common -- --test-threads=1` with a
filter. Each mutation is undone. `rg MUTATION src` finds nothing.

- **A. Each step half, and the new JSON forward test, loses its check.** The checks of
  the step in the record, JSON, cache traversal and cut halves become no-ops. The
  forward check of the JSON forward half becomes a no-op. 5 tests fail with "should
  panic" and no panic:
  - `a_constant_outside_the_record_breaks_record_round_trip_keeps_the_block_in_the_step`
  - `a_config_that_its_json_changes_breaks_json_round_trip_keeps_the_config`
  - `a_config_that_its_json_changes_breaks_json_round_trip_keeps_the_config_in_the_step`
  - `a_traversal_that_skips_the_state_breaks_cache_traversal_moves_every_field_in_the_step`
  - `a_block_that_differs_on_the_inner_backend_breaks_cut_keeps_the_outputs_and_the_caches_in_the_step`
- **A6. The untied step half loses its check.** This run came after the review, which
  asked for the breach test of the untied step half.
  `a_step_that_differs_breaks_untied_stack_equals_the_stack_of_its_application_views_in_the_step`
  fails with "should panic" and no panic.
- **B. Each step half gives a new random input to one side of its compare** (record,
  JSON, cache traversal, untied, cut). 6 tests fail. The tolerance is 1e-6:
  - `ref_block_keeps_record_round_trip_keeps_the_block_in_the_step`: 0.904
  - `ref_block_keeps_json_round_trip_keeps_the_config_in_the_step`: 1.002
  - `ref_block_keeps_cache_traversal_moves_every_field_in_the_step`: 1.045
  - `ref_block_keeps_untied_stack_equals_the_stack_of_its_application_views_in_the_step`:
    1.331
  - `ref_block_keeps_cut_keeps_the_outputs_and_the_caches_in_the_step`: 1.038
  - `a_broken_block_without_a_breach_keeps_every_contract`: it fails first in
    `record_round_trip_keeps_the_block_in_the_step`, 0.655.
- **C. The forward path needs `CausalBlock` again.** The mutation has these parts:
  - `Layers::forward` and `VocabNetwork::forward` get `where M: CausalBlock`.
  - The forward halves of the untied and cut contracts get `C::Block: CausalBlock`.
  - The first impl block of `LatentNetwork` takes `M: CausalBlock`.

  The lib builds. The three tests of `forward_only.rs` do not build, each with "the
  trait bound `ForwardOnlyBlock: CausalBlock` is not satisfied" or E0599 at its call:
  - `a_stack_with_a_cut_runs_a_block_without_a_step`: `Layers::forward`.
  - `a_latent_network_runs_a_block_without_a_step`: `LatentNetwork::forward`.
  - `a_block_without_a_step_keeps_the_contracts_on_block`: the untied and the cut
    contracts.

At BASE, `ForwardOnlyBlock` does not build: `Block` asks for `block_step`.

### Coverage result

`./scripts/check.sh --coverage-base tmp/t20/coverage-base.json`. The report is the
`--save` report of BASE `c62e1a4` from its git worktree, with
`--features examples-common`.

| measure | BASE | working tree |
|---|---|---|
| lines | 5233 of 6889 (76.0%) | 5340 of 6996 (76.3%) |
| branches | 407 of 684 (59.5%) | 411 of 688 (59.7%) |
| conditions | 162 of 342 (47.4%) | 164 of 344 (47.7%) |

Lost items: 0 lines, 0 branches, 0 conditions.

### Review

`/mattpocock-skills:code-review` ran on `git diff c62e1a4`, with one Standards agent and
then one Spec agent. The reports are `tmp/t20/review-standards.md` and
`tmp/t20/review-spec.md`. The Spec agent found no missing requirement.

Fixed:

- The File Map line of `modules/` in `CLAUDE.md` names `CausalBlock`.
- The docs did not agree on who implements `CausalBlock`. Each doc now says "A family
  implements both", as the ticket does.
- The breach test of the untied step half (see the implementation notes).
- `Breach::Json` has the name `Breach::JsonStep`. The tolerance of
  `forward_only.rs` has the name `ROUNDING_TOL`.
- The line wrap of the H-Net header is that of BASE again.
- The implementation notes name the bound of the H-Net builders.

Not changed:

- The packed tuple of `forward_rows` (a possible data clump) and the copy between the
  two halves of the cache traversal. Each contract stays readable alone, as at BASE.
- The destructuring of `Layer`, `Layers` and `LatentNetwork` in `forward_only.rs`. A
  new field of these structs fails the build there.
- No ADR records the split. The ticket does not ask for one. The maintainer decides.

### Test results

- `cargo test --lib --features examples-common -- --test-threads=1`: 274 passed, 0
  failed, 4 ignored. This run is after the fixes of the review.
- `./scripts/check.sh --coverage-base tmp/t20/coverage-base.json`: it passes.
  `cargo check --all-targets --features examples-common` and
  `cargo doc --no-deps --features examples-common` give no warnings.
