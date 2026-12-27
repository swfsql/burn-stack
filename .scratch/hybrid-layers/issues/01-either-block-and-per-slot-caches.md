# 01: The either block, and the fresh cache of each virtual layer

Repo: burn-stack

Status: ready-for-agent

Blocked by: None

Spec: `../burn-mamba/.scratch/hybrid-layers/spec.md`

**What to build:** a generic `EitherBlock<A, B>` holds one block of type `A` or
one block of type `B`. A `Layers<EitherBlock<A, B>>` can then hold real layers of
two block types. This ticket also makes the stack start each virtual layer from
the fresh cache of its own real layer, and it adds `Layers::reset_align`. The
builder that takes a config for each real layer comes in ticket 02. So the tests
of this ticket build their mixed stack by hand.

### Step 1: the compile check

- [x] Before any other work, check that this derive compiles on Burn 0.22.1:

  ```rust
  #[derive(Module, Debug)]
  pub enum EitherBlock<A: Module, B: Module> {
      Left(A),
      Right(B),
  }
  ```

  Burn tests a generic enum module with one generic only
  (`burn-core-0.22.1/tests/test_derive_module.rs`, `ModuleEnumWithGenericModule`).
  Also check that `Layers<EitherBlock<RefBlock, RefBlock>>` compiles, with a
  `Module::valid` call and a `Module::visit` call on it.
- [x] If the derive does not compile, stop. Record the compiler error under
  `## Comments`, and set `Status: needs-info`.

### Types

- [x] Add the module `src/modules/either.rs`, and export `EitherBlock`,
  `EitherCache` and `EitherBlockConfig` from `src/modules/mod.rs`. Give the
  module a header that states the variants, the options, the cache rule and the
  path segment of each variant.
- [x] `EitherBlock<A: Module, B: Module> { Left(A), Right(B) }`, with
  `#[derive(Module, Debug)]`. Add `#[allow(clippy::large_enum_variant)]` if
  clippy asks for it.
- [x] `EitherCache<CA, CB> { Left(CA), Right(CB) }`, with `#[derive(Clone, Debug)]`.
  It holds run-time state, and it is not a `Module`.
- [x] `impl<CA: CacheTensors, CB: CacheTensors> CacheTensors for EitherCache<CA, CB>`.
  `zip_tensors` pairs `Left` with `Left` and `Right` with `Right`. Two different
  variants panic with the message "the two caches differ in variant". Copy
  `impl CacheTensors for MambaCache` of burn-mamba (`src/family/block.rs`).

### `Block` and `CausalBlock`

- [x] `impl<A: Block, B: Block> Block for EitherBlock<A, B>`:
  - `type Cache = EitherCache<A::Cache, B::Cache>`.
  - `type Options = (A::Options, B::Options)`. A `Left` block reads `options.0`,
    and a `Right` block reads `options.1`. So one value serves each layer of a
    stack. `Layers` needs `Options: Clone`, and the tuple is `Clone` when both
    halves are.
  - `block_forward`, `fresh_cache`, `untied_params` and `takes_grad_horizon` each
    call the method of the block of `self`.
  - A cache of the other variant panics with the message "the cache variant does
    not match the variant of the block".
- [x] `impl<A: CausalBlock, B: CausalBlock> CausalBlock for EitherBlock<A, B>`:
  - `block_step` and `block_forward_packed` call the method of the block of
    `self`. The cache and the origin must both have the variant of the block.
    Each one panics with the message above if not.
  - `reset_align(options)` gives `a.reset_align(&options.0)` for `Left` and
    `b.reset_align(&options.1)` for `Right`. One block has one variant, so the
    block does not combine two values.
- [x] Each impl has a doc comment that gives its rule. `takes_grad_horizon` gives
  the answer of the one block that the variant holds.

### `EitherBlockConfig`

- [x] `EitherBlockConfig<CA, CB> { Left(CA), Right(CB) }`. It derives `Debug`,
  `Clone`, `serde::Serialize` and `serde::Deserialize`. It does not derive
  `Config`, because the derive of Burn 0.22.1 takes no generics.
- [x] Write the parts of `#[derive(Config)]` by hand, as `BidiBlockConfig` in
  `src/modules/bidi.rs` does:
  - `impl<CA: BlockConfig, CB: BlockConfig> Config for EitherBlockConfig<CA, CB> {}`,
  - `Display` through `burn::config::config_to_json`.
  - The derive of an enum writes no `new`, so this type has none.
- [x] `impl<CA: BlockConfig, CB: BlockConfig> BlockConfig for EitherBlockConfig<CA, CB>`,
  with `type Block = EitherBlock<CA::Block, CB::Block>`. `d_model` and
  `init_block` call the config of the variant. Add the bounds on the options
  that the compiler asks for.
- [x] `muon_projections` gives the specs of the config of the variant, with no
  more scope. Ticket 02 scopes the specs of each real layer.

### The stack

- [x] `Layers::fresh_caches` makes one `application(0)` view for each real layer.
  It then makes the fresh cache of virtual layer `i` from the view of real layer
  `real_idx(i)`. It still calls `fresh_cache` once for each virtual layer, so
  each virtual layer has its own buffers. Remove `fresh_caches_for`, or change
  it to take the views.
- [x] Update the docs of `Layers::fresh_caches` and of `Block::fresh_cache` in
  `src/modules/mod.rs`. Each virtual layer gets the fresh cache of its own real
  layer.
- [x] Add `Layers::reset_align(&self, options: &M::Options) -> Option<usize>` in
  the `impl<M: CausalBlock>` of `Layers`. It gives `None` when a real layer gives
  `None`. If not, it gives the least common multiple of the values of the real
  layers. Use `application(0)` of each real layer. Write a private `gcd` helper.
- [x] `Layers::forward_packed` asserts that `Layers::reset_align(&options)` is
  `Some`, before its loop. The message names the first real layer that gives
  `None`: "real layer {r} takes no packed rows (its reset_align is None)".
- [x] Update the module docs of `src/utils/packing.rs`. A caller of a stack
  gives `Layers::reset_align` to `Packed::from_starts`.

### Docs

- [x] Add an entry **Either block** to `GLOSSARY.md`, next to **Bidirectional
  block**: "A block that holds one block of one of two block types. Its variant
  selects the type."
- [x] Update the `modules/` line of `docs/file-map.md` if it needs the new type.
- [x] Keep the version `0.53.0`. This ticket adds items and fixes a panic, and it
  breaks no API. Ticket 02 bumps the version.

### Tests: block contracts

Seam "Block contracts" of `docs/agents/testing.md`.

- [x] In `src/block_contract/tests.rs`, run each contract on
  `EitherBlockConfig::<RefBlockConfig, RefBlockConfig>::Left(RefBlockConfig::new(D_MODEL).with_reset_align(4))`
  and on `Right(RefBlockConfig::new(D_MODEL).with_reset_align(6))`. Use the
  tolerance of the other `RefBlock` runs of that file. The options are
  `((), ())`.

### Tests: the mixed stack

Seam "Containers with `RefBlock`" of `docs/agents/testing.md`. Add
`src/reference/tests/either.rs`, and register it in
`src/reference/tests/mod.rs`. Each comparison uses `dtype_tol(TOL)`, with
`TOL = 1e-4` from `src/reference/tests/mod.rs`.

Write a helper `mixed_stack(device)`. It builds the stack of the spec:

- `LayersBuilder::new(4, EitherBlockConfig::Left(left))` with
  `with_n_virtual_layers(Some((7, Schedule::Custom(vec![0, 1, 2, 0, 1, 0, 3]))))`.
  `left` is `RefBlockConfig::new(D_MODEL).with_reset_align(4)`.
- Then it replaces `real_layers[2]` and `real_layers[3]` with
  `Layer::init(EitherBlockConfig::Right(right).init_block(device), D_MODEL, None, &[], 1, device)`.
  `right` is `RefBlockConfig::new(D_MODEL).with_reset_align(6)`. Real layers 2
  and 3 each have 1 application under this schedule.

The tests:

- [x] `fresh_caches_follow_the_real_layer_of_each_virtual_layer`. The variants of
  `mixed_stack().fresh_caches(2, &device)` are `[L, L, R, L, L, L, R]`. Before
  the fix, each cache is `Left`.
- [x] `a_mixed_stack_forward_equals_step_unrolled`. Start both runs from `None`
  caches. Copy `layers_forward_equals_step_unrolled` of
  `src/reference/tests/layers.rs`. Compare the outputs and the caches.
- [x] `a_mixed_stack_splits_into_windows_through_the_caches`. A forward of 12
  positions equals a forward of 5 positions and then of 7 positions, through
  the caches.
- [x] `a_mixed_stack_primes_from_no_caches`. A stack with one `ClassLatent::Start`
  primes from `None`. Then a step gives the output of a forward over the
  sequence with that latent.
- [x] `the_reset_alignment_of_a_stack_is_the_lcm_of_its_layers`.
  `mixed_stack().reset_align(&((), ()))` is `Some(12)`. The maximum (6) and the
  product (24) are wrong.
- [x] `a_mixed_stack_forward_packed_equals_each_segment_alone`. Use starts that
  are multiples of 12, for example `[[0, 12], [0]]` over 24 positions. Copy
  `layers_forward_packed_equals_each_segment_alone` of
  `src/reference/tests/packed.rs`.
- [x] `a_stack_with_a_layer_without_packed_rows_has_no_reset_alignment`. Make
  `HorizonSwitchBlock` of `src/reference/tests/horizon_refusal.rs` visible to
  `either.rs`. It is a causal block with the default `reset_align` (`None`).
  Build a `Layers<EitherBlock<RefBlock, HorizonSwitchBlock>>` with one real layer
  of each. `reset_align` gives `None`, and `forward_packed` panics with "takes no
  packed rows". Use `panic_text` of `crate::utils::test_helpers`.
- [x] `a_mixed_stack_refuses_a_horizon_when_one_block_refuses_it`. The same stack
  with `takes_grad_horizon: false` and `grad_horizon` set after the build panics
  at `forward`.
- [x] `a_cache_of_the_other_variant_panics`. A `Left` block gets an
  `EitherCache::Right`: `block_forward` panics with "does not match the variant".
- [x] `either_caches_of_two_variants_do_not_zip`. `zip_tensors` of a `Left` cache
  and a `Right` cache panics with "differ in variant".
- [x] `the_variant_is_a_segment_of_each_parameter_path`. The parameter paths of
  `mixed_stack()` hold `real_layers.0.block.Left.in_proj.weight` and
  `real_layers.2.block.Right.in_proj.weight`. Read them with a
  `ModuleVisitor` that records the path, or with `float_params` of
  `crate::optim::report` under the feature `optim`.
- [x] `a_mixed_stack_record_round_trip_keeps_the_stack`. Copy
  `a_latent_network_record_round_trip_keeps_the_network` of
  `src/reference/tests/layers.rs`. The output after the round trip equals the
  output before it.

### Close

- [x] Add `src/reference/tests/either.rs` to the row "Containers with `RefBlock`"
  of `docs/agents/testing.md`.
- [x] Do a mutation run for each new test that did not fail first. Record each
  result under `## Comments`. Include these breaks:
  - `fresh_caches` reads `real_layers[0]` again,
  - `Layers::reset_align` gives the maximum, not the least common multiple,
  - `Layers::reset_align` skips a `None`,
  - `EitherBlock::block_forward` reads `options.0` for a `Right` block.
- [x] Run `cargo test --lib --features examples-common -- --test-threads=1`.
- [x] The complete check passes: `./scripts/check.sh`.

## Context

This effort has three tickets. Each ticket changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `../burn-stack/.scratch/hybrid-layers/issues/01-either-block-and-per-slot-caches.md` (this ticket) | burn-stack | none |
| `../burn-stack/.scratch/hybrid-layers/issues/02-per-layer-block-configs.md` | burn-stack | 01 |
| `.scratch/hybrid-layers/issues/03-hybrid-stack-integration.md` | burn-mamba | 01, 02 |

What the later tickets do:

- **Ticket 02.** `LayersBuilder` takes one block config for each real layer, and
  `NetworkShape` gets a feed-forward mask and a per-layer Muon plan. It writes
  burn-stack ADR-0016, which records this ticket too. It bumps burn-stack to
  0.54.0.
- **Ticket 03.** burn-mamba uses `EitherBlock<MambaBlock, CausalSoftmaxAttention>`.

Facts and reasons from the design:

- **The cache bug.** `fresh_caches_for(&self.real_layers[0], ...)` sizes the
  cache of each virtual layer from real layer 0. So a mixed stack gives the cache
  of the wrong block to some layers. burn-mamba ADR-0009 records this panic.
  `RefBlock` caches have one shape, but the variants of an either cache differ.
  So `EitherBlock<RefBlock, RefBlock>` shows the bug.
- **Why a tuple of options.** `Layers::forward` takes one options value and
  clones it for each layer. With `(A::Options, B::Options)`, each layer takes its
  own half, and no family sees the options of the other family.
- **Why the stack combines the alignments.** One `EitherBlock` holds one variant,
  so its `reset_align` has one value. A reset in a packed row must be a multiple
  of the alignment of each layer, so the stack value is the least common
  multiple. No container reads `reset_align` today. A caller of burn-mamba reads
  `real_layers[0]` (`examples/tiny-stories/training.rs`), and ticket 03 moves it
  to `Layers::reset_align`.
- **Why the assert in `forward_packed`.** Without it, a layer with no packed rows
  panics deep in the loop, in the default `block_forward_packed`. That message
  names no layer.
- **A horizon over a mixed stack.** `Layers` already checks `takes_grad_horizon`
  of each real layer. One block that refuses refuses the horizon for the whole
  stack. The softmax attention block of burn-mamba refuses it.
- **Why the Muon specs have no variant scope.** A scope like `.Left.` cannot
  separate two `Left` configs of different sizes. Under nesting, an outer
  `.Right.` also matches `.Left.Right.`. Ticket 02 scopes by real layer instead.
- **The name.** `Left` and `Right` follow the usual name of a sum of two types.
  Each variant name is a segment of each parameter path.

## Names that stay

| Name | What it is |
|---|---|
| `BidiBlock`, `BidiCache`, `BidiBlockConfig` | The bidirectional block. It holds two passes of one block type. It is not an either block. |
| `OutputMerge`, `OutputMergeConfig` | The merge of a bidirectional block |
| `MambaBlock`, `MambaCache` (burn-mamba) | The run-time choice between Mamba families. Ticket 03 puts it in the `Left` variant. |

Do not write "slot" for the cache of a virtual layer. In the glossary, a slot is
one entry of a buffer of a fixed size.

## Burn autodiff rules

These rules come from `docs/burn/autodiff-semantics.md`.

- **§9.5, "Enum modules".** `#[derive(Module)]` on an enum enters each variant by
  its variant name. So each parameter path holds `Left` or `Right`, for example
  `real_layers.2.block.Right.in_proj.weight`. A record of one variant does not
  load into the other variant.
- **§9.3, and §11 trap 4.** `Module::map` skips plain `Tensor` fields. So
  `EitherCache` needs its hand-written `CacheTensors`. The backend hop of
  `grad_horizon` and `cache_detach` follow from that traversal.
- **§9.2, "Module lifecycle".** The backend hop runs untracked layers on
  `Module::valid` of the stack. The derive of an enum writes `valid` for each
  variant, so the hop needs no change.
- **§5.2, and §11 trap 11.** Burn permits one backward for each graph. A test
  that compares two runs builds two graphs.

## Burn config rules

These rules come from `docs/burn/config-semantics.md`.

- **§2, "What `#[derive(Config)]` generates".** The macro writes `impl Name` with
  no generics, so `EitherBlockConfig<CA, CB>` cannot derive `Config`. Copy the
  hand-written parts of `BidiBlockConfig` in `src/modules/bidi.rs`.
- **§1 rule 4, and §6 trap 3.** Derive `Clone`, `Serialize` and `Deserialize` on
  this type, because it does not derive `Config`.
- **§4, the paragraph on enums.** The serde form is externally tagged:
  `{"Left": {...}}` or `{"Right": {...}}`.
- **§5, "Round-trip I/O and tests".** The JSON contracts of
  `src/block_contract.rs` do the round trip of the config. Do not add another
  one.

## References

- `docs/adr/0002-block-agnostic-code.md`,
  `docs/adr/0011-a-causal-block-is-a-block-with-a-step.md` and
  `docs/adr/0012-a-bidirectional-stack-is-a-stack-of-blocks.md`.
- `GLOSSARY.md`: **Block**, **Causal block**, **Real layer**, **Virtual layer**,
  **Application**, **Slot**.
- Code to copy: `src/modules/bidi.rs` (a block that wraps blocks, and a
  hand-written config), and `src/family/block.rs` of burn-mamba (an enum block
  and its cache traversal).
- The code to change: `src/modules/layers.rs` (`fresh_caches`,
  `fresh_caches_for`, `forward_packed`), `src/modules/mod.rs` (the docs of
  `Block` and `CausalBlock`), and `src/utils/packing.rs`.
- Tests to copy: `src/reference/tests/layers.rs`,
  `src/reference/tests/packed.rs`, `src/reference/tests/horizon_refusal.rs` and
  `src/block_contract/tests.rs`.
- Burn 0.22.1, in the cargo registry: `burn-derive-0.22.1/src/module/codegen_enum.rs`
  and `burn-derive-0.22.1/src/config/analyzer_enum.rs`.
- Seams in `docs/agents/testing.md`: "Containers with `RefBlock`" and "Block
  contracts".

## Comments

### Step 1: the compile check

The derive of `EitherBlock<A: Module, B: Module>` compiles on Burn 0.22.1. A
function that calls `Module::valid` and `Module::visit` on a
`Layers<EitherBlock<RefBlock, RefBlock>>` also compiles. So the ticket goes on,
and the item "If the derive does not compile, stop" does not apply.

### Test result

- `cargo test --lib --features examples-common -- --test-threads=1`: 366 passed,
  0 failed, 4 ignored.
- `./scripts/check.sh`: exit 0. The first run found 4 hard STE violations in the
  new prose. The second run passed after the fix.
- `cargo check --all-targets --features examples-common` and
  `cargo doc --no-deps` give no warnings.

Tests that failed first, before the change that they check:

- `fresh_caches_follow_the_real_layer_of_each_virtual_layer`: the variants were
  `[L, L, L, L, L, L, L]`.
- `a_mixed_stack_forward_equals_step_unrolled`,
  `a_mixed_stack_splits_into_windows_through_the_caches` and
  `a_mixed_stack_primes_from_no_caches`: each one panicked with "the cache
  variant does not match the variant of the block".
- `a_stack_with_a_layer_without_packed_rows_has_no_reset_alignment`: the panic
  came from the default `block_forward_packed` and named no layer. The test
  asks for "real layer 1 takes no packed rows".
- `the_reset_alignment_of_a_stack_is_the_lcm_of_its_layers`: it did not compile
  (no `Layers::reset_align`). The mutation runs below also check it.

### Mutation result

Each run is `cargo test --lib --features examples-common -- --test-threads=1`
with the filter `either`. Each mutation is undone, and a search for each break
finds nothing.

- **M1. `fresh_caches` reads `real_layers[0]` again.** 6 tests fail:
  `fresh_caches_follow_the_real_layer_of_each_virtual_layer`,
  `a_mixed_stack_forward_equals_step_unrolled`,
  `a_mixed_stack_splits_into_windows_through_the_caches`,
  `a_mixed_stack_primes_from_no_caches`,
  `a_mixed_stack_forward_packed_equals_each_segment_alone` and
  `a_mixed_stack_record_round_trip_keeps_the_stack`.
- **M2. `Layers::reset_align` gives the maximum.** It gives `Some(6)`.
  `the_reset_alignment_of_a_stack_is_the_lcm_of_its_layers` fails.
- **M3. `Layers::reset_align` skips a `None`** (`unwrap_or(1)`).
  `a_stack_with_a_layer_without_packed_rows_has_no_reset_alignment` fails.
- **M4. `EitherBlock::block_forward` reads `options.0` for a `Right` block.**
  The compiler rejects it (E0308: expected `<B as Block>::Options`, found
  `<A as Block>::Options`). The generic impl cannot give the options of one
  variant to the other variant.
- **M5. The packed forward of a `Right` block ignores its resets and its
  origin** (a plain `block_forward`). `either_blocks_keep_every_contract`
  fails in `packed_segments_equal_each_segment_alone` on the `Right` setting.
  `a_mixed_stack_forward_packed_equals_each_segment_alone` also fails.
- **M6. The traversal of a `Left` cache skips its tensors.**
  `either_blocks_keep_every_contract` fails in
  `padded_rows_equal_each_row_alone`, from a warm cache.
- **M7. `takes_grad_horizon` of a `Right` block always gives `true`.**
  `a_mixed_stack_refuses_a_horizon_when_one_block_refuses_it` fails.
- **M8. `EitherBlock::reset_align` of a `Right` block gives 1.** The stack
  gives `Some(4)`. `the_reset_alignment_of_a_stack_is_the_lcm_of_its_layers`
  fails.
- **M9. The two variant panics lose their messages.**
  `a_cache_of_the_other_variant_panics` and
  `either_caches_of_two_variants_do_not_zip` fail.
- **M10. The test helper keeps real layers 2 and 3 in the `Left` variant.**
  The parameter paths come from the derive of Burn, so no code of this ticket
  makes them. `the_variant_is_a_segment_of_each_parameter_path` fails, and so
  do the fresh-cache and the reset-alignment tests.
- **M11. The record test loads the record of the mixed stack into a stack whose
  real layers are all `Left`.** `a_mixed_stack_record_round_trip_keeps_the_stack`
  fails: Burn reports the `Left` tensors of real layers 2 and 3 as missing.

### Decisions

- `Layers::forward_packed` checks the reset alignment of each real layer
  through a private `real_reset_aligns`, which `Layers::reset_align` also reads.
  So the message can name the first real layer that gives `None`.
- The test of a layer without packed rows asks for "real layer 1 takes no
  packed rows", not only "takes no packed rows". The default
  `block_forward_packed` also says "takes no packed rows", so the shorter text
  passes without the new assert.
- `step_unrolled_with_caches` of `src/reference/tests/mod.rs` is generic over
  the causal block, so `either.rs` uses it. `packed_segments` and `segment_of`
  of `packed.rs`, and `HorizonSwitchBlock`, its config and `refusing_config` of
  `horizon_refusal.rs`, are `pub(super)`.
- The packed test also crosses the cuts of a `GradHorizon::Mask`, as the test
  that it copies does.
- `docs/file-map.md` does not change: the name `either.rs` states what it
  holds, and the `modules/` line lists only the items of `mod.rs`.
- The header of `src/lib.rs` names `EitherBlock<A, B>` beside `BidiBlock<M>`.
  The prelude does not change.
- The version stays `0.53.0`.

### Review result

`/mattpocock-skills:code-review` of the commits since `909c9e4`. The two agents
ran one after the other.

Standards, fixed:

- The header of `src/modules/mod.rs` said "two families". An either block of
  two `RefBlock`s holds one family, so it says "two block types".
- The config docs of `either.rs` and `bidi.rs` said "takes no generics today"
  and told what a later derive replaces. They state the rule of Burn 0.22.1
  only.
- `Layers::fresh_caches` and `Layers::real_reset_aligns` each built the view
  of the first application of each real layer. The private
  `Layers::first_applications` builds it for both.
- In `either.rs` (tests), `assert_same_mixed_caches` calls
  `assert_same_caches`, one accessor `ref_cache` replaces three matches, a
  helper `set_real_layer` replaces two `Layer::init` calls, and the type
  `Switch` is `MixedWithSwitch`.

Standards, not changed:

- The list of the contracts in `block_contract/tests.rs` is a third copy. It
  follows the two lists that the file already has.
- The `'L'` and `'R'` characters of the tests stay: they are local to one file.
- The `0` branch of `lcm` stays: it stops a division by zero.

Spec: no missing or wrong item. Three notes, each accepted: the assert of
`forward_packed` reads `real_reset_aligns`, so it can name the layer. The record
test compares with `== 0.0`, as the test that it copies. M4 does not compile.
The extra doc lines and the `pub(super)` helpers serve the ticket.
