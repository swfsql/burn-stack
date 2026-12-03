# 14: One stack loop for a layer and for a bidirectional pair

Status: resolved

Blocked by: 20

From the architecture review of 2026-11-16. Line numbers are those of commit
`b198fa5`. The review compiled nothing.

**Files:** `src/modules/bidi.rs:150-388,390-469`,
`src/modules/layers.rs:403-451,674-782`, `src/modules/shape.rs:284-351` (`BidiShape`),
`src/utils/schedule/` (`BidiSchedule`).

**Problem:** `BidiLayers` repeats these parts of the stack loop of `Layers`:

- the fields,
- the splice of the class latents (`insert_latents`),
- the lookup of the layer schedule,
- the applications,
- the loop of the residual join.

A mechanism that `Layers` gets does not reach the copy. `BidiLayers` has no gradient
horizon, no feed-forward and no init policy, and `BidiShape` is not a `NetworkShape`.
`bidi_pair_forward` takes `norm` and `block` out of a `Layer`, past `Layer::forward`.

**Direction:** The stack loop runs a unit. A layer is one adapter of that seam, and a
bidirectional pair is the other, so the seam is real. A layer uses one cache slot and
has a forward and a step. A pair uses two cache slots, has its merge, and has only a
forward. The class latents, the layer schedule, the residual join and the backend hop
then serve both.

**Against it:** Only `mnist-ae` of burn-mamba (work in progress) uses the
bidirectional stack. If that stack gets no new mechanism, the copy costs little.

**Not checked:** How `BidiSchedule` differs from `Schedule`, and whether the
straight-through carry is correct across a pair.

## Comments

### Triage

The maintainer chose another seam than the **Direction** above. A bidirectional pair
is a block, not a unit of the stack. The **Triage notes** below give the reasons and
the rejected options.

## Agent Brief

**Category:** enhancement

**Summary:** A bidirectional pair becomes a block. `BidiBlock<M>` runs a straight pass
and a reversed pass of the blocks of one family, and merges their outputs. A
bidirectional stack is then a plain `Layers<BidiBlock<M>>`, and it gets each mechanism
of the layer stack. `BidiLayers`, `BidiLayerPair`, `BidiSchedule` and `BidiShape` go.

**Context:** The triage split this ticket into three tickets. The order:

1. `20-causal-block.md` (this repo): `Block` keeps the forward part, and
   `CausalBlock: Block` holds `block_step`, `block_forward_packed` and `reset_align`.
   The forward of `Layer`, `Layers`, `LatentNetwork` and `VocabNetwork` takes
   `M: Block`. The block contracts are 8 forward contracts on `Block` and 8 step
   contracts on `CausalBlock`.
2. This ticket. It does not touch burn-mamba, which builds against its pin. Push the
   commits when the ticket is complete and reviewed.
3. burn-mamba `.scratch/arch-review-backlog/issues/27-bidi-block.md`: `MambaBidiLayers`
   becomes a `Layers<BidiBlock<MambaBlock>>`, `mnist-ae` moves to it, and the pin moves
   to the pushed commit of this ticket.

The line numbers above are stale. At burn-stack `3d1ab02`, `bidi_pair_forward` and
`BidiLayers::forward` are at `bidi.rs:152-389`, and the loop of `Layers` is
`forward_rows` at `layers.rs:429-484`.

**Current behavior:**

- `BidiLayers<M>` copies the stack loop of `Layers`: the fields, `insert_latents`, the
  lookup of the layer schedule, the applications and the loop of the residual join.
  It has no gradient horizon, no feed-forward (its builder gives `Layer::init` no
  `mlp`) and no init policy. `BidiShape` is a shape of its own, not a `NetworkShape`.
- `n_real_layers` and `n_virtual_layers` count passes, so both must be even.
  `BidiSchedule` maps each pass to a real layer.
- Each pair has two `Layer`s, so two pre-norms. `bidi_pair_forward` takes the `norm`
  and the `block` of each layer, and calls them past `Layer::forward`.
- The stack holds one merge and one MGR module for each real pair. It reads them at
  `straight_idx / 2`.
- The forward takes and returns the caches of both passes, in one flat `Vec` (two for
  each pair).
- Under padding, the reversed pass reads the real tokens of each row in reverse order
  (`Padding::reversed`). The padding stays last.
- `BLOCK_CONTAINERS` lists `straight_block.` and `reverse_block.`, the fields of
  `BidiLayerPair`.

**Desired behavior:**

- `BidiBlock<M: Block>` is a module. It implements `Block` and not `CausalBlock`. It
  holds the straight block, the reversed block and one `OutputMerge`. Under
  `shared_block`, it holds one block, and both passes run it.
- `BidiBlock::block_forward(x, cache, options, pad)`:
  - The straight pass runs the straight block on `x`, from `cache.straight`.
  - The reversed pass runs the reversed block (or the shared block) on each row, read
    from its last real token to its first, from `cache.reversed`. With no padding,
    this is the flip of the sequence. With padding, the padding stays last, as
    `Padding::reversed` gives. The output of the reversed pass then returns to the
    order of `x`.
  - Both passes take the same `options`.
  - The output is `merge(straight, reversed)`.
  - The returned cache holds the final cache of each pass. For the straight pass,
    that is the state after the last real token of each row. For the reversed pass,
    it is the state after the first token of each row.
  - The block meets the padding contract of `Block::block_forward`: the output and the
    cache of each row equal those of the row alone.
- The cache is `BidiCache<C> { straight: C, reversed: C }`, with a `CacheTensors` impl
  that visits both. `zero_cache` gives a zero cache for each pass, also under
  `shared_block`.
- A caller can give existing caches for both passes. The crate does not define how a
  caller splits a sequence into windows. The docs say what each cache holds at the
  end of a call, and nothing more.
- `untied_params` gives those of the straight block, then those of the reversed block.
  Under `shared_block`, it gives those of the one block. The merge is a tied parameter.
- `BidiBlockConfig<C: BlockConfig>` has the fields `block: C`,
  `merge: OutputMergeConfig` and `shared_block: bool`. It implements `BlockConfig`:
  - `d_model` is that of `block`.
  - `init_block` builds two blocks (one under `shared_block`) and the merge.
  - `muon_projections` gives the specs of `block`, plus
    `ProjSpec::path_whole("CatLinear.weight", d_model)` when the merge is `CatLinear`.
    The specs of the inner blocks match under the `block.` of their layer.
- Burn's `#[derive(Config)]` takes no generics. So `BidiBlockConfig<C>` derives
  `Debug`, `Clone`, `serde::Serialize` and `serde::Deserialize`. Its other parts are
  written by hand, as the derive would give them:
  - an empty `impl<C: BlockConfig> Config for BidiBlockConfig<C>`,
  - `new(block, merge)`,
  - `with_shared_block`, with the default `false`.

  A comment on these parts says that Burn's derive takes no generics today. When it
  does, the derive replaces them.
- A bidirectional stack is a `Layers<BidiBlock<M>>`, from
  `NetworkShape::layers(BidiBlockConfig)` or `LayersBuilder::new(n, BidiBlockConfig)`.
  One virtual layer runs one bidirectional block, so the counts of real and virtual
  layers count pairs. With no code of its own, the stack has these parts:
  - one pre-norm for each layer,
  - the optional feed-forward, after the merge,
  - the layer schedule (the plain `Schedule`),
  - the class latents,
  - the residual join, with one MGR module for each real layer,
  - the gradient horizon and its backend hop, which moves the caches of both passes,
  - the init policy and `retie`,
  - the untied parameters,
  - the padding.

  It has no `step`, `prime` or `forward_packed`: these need `CausalBlock`, so a call
  does not compile.
- These go: `BidiLayers`, `BidiLayersBuilder`, `BidiLayerPair`, `bidi_pair_forward`,
  `BidiSchedule`, `BidiShape` with `BidiShape::muon_plan`, `OutputMergeConfig::mean`
  and `OutputMergeConfig::cat_linear` (the vectors of one merge for each pair), and the
  `straight_block.` and `reverse_block.` entries of `BLOCK_CONTAINERS`.

**Key interfaces:**

```rust
#[derive(Module, Debug)]
pub struct BidiBlock<M: Module> {
    pub straight: M,
    /// `None` under `shared_block`: both passes run `straight`.
    pub reversed: Option<M>,
    pub merge: OutputMerge,
}

pub struct BidiCache<C> { pub straight: C, pub reversed: C }

impl<M: Block> Block for BidiBlock<M> where M::Options: Clone {
    type Cache = BidiCache<M::Cache>;
    type Options = M::Options;
    // block_forward, zero_cache, untied_params
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BidiBlockConfig<C> { pub block: C, pub merge: OutputMergeConfig, pub shared_block: bool }

impl<C: BlockConfig> BlockConfig for BidiBlockConfig<C> { type Block = BidiBlock<C::Block>; /* … */ }
```

The field names can change. The behavior of **Desired behavior** cannot.

**Move or removal:** The capability moves. A bidirectional stack becomes a
`Layers<BidiBlock<M>>`. Before the deletion, a temporary test checks that the old
stack and the new stack agree. It builds a `BidiLayers<RefBlock>`, then copies its
weights into a `Layers<BidiBlock<RefBlock>>`. Both pre-norms of each old pair get the
gain of the new pre-norm. The outputs agree within `dtype_tol(1e-5)` with
`max_rel_diff` in these cases:

1. no layer schedule,
2. `BidiSchedule::StridedStretched` with more virtual than real layers, against
   `Schedule::Stretched` over the pairs,
3. `BidiSchedule::SymmetricCyclic` with one real layer, against `shared_block`,
4. a padded batch,
5. MGR residuals, with `ignore_first_residual` and `ignore_last_residual`.

Delete the test with the old code. The **Agreement result** under `## Comments` gives
each case and its difference.

**Names that stay:**

| Name | What it is |
|---|---|
| `Layers`, `LayersBuilder`, `Layer` | The stack and the layer. A bidirectional stack is a `Layers<BidiBlock<M>>`. |
| `Schedule` | The layer schedule of each stack. `BidiSchedule` goes. |
| `NetworkShape` | The shape of each stack. `BidiShape` goes. |
| `OutputMerge`, `OutputMergeConfig` (`Mean`, `CatLinear`) | The merge of a bidirectional block. Only the helpers `mean` and `cat_linear` go. |
| `NoOp` | The parameterless placeholder of `OutputMerge::Mean`. |
| `Padding::reversed` | The order of the reversed pass. Its doc names `BidiBlock`. |
| `BLOCK_CONTAINERS` | It stays, with the entry `block.` only. |
| `GradHorizon`, `Applications` | No change. |

**References:**

- The module headers: `src/modules/bidi.rs` (today's pair, the reversed row order),
  `src/modules/layers.rs` (the gradient horizon and the backend hop),
  `src/modules/layer.rs` (the pre-norm and the feed-forward), `src/utils/padding.rs`
  (`in_row_order`, `reversed`), `src/modules/shape.rs` (`NetworkShape`, the init
  policy) and `src/optim/spec.rs` (`BLOCK_CONTAINERS`, `ProjScope`).
- The bidirectional tests of today, which move onto `Layers<BidiBlock<RefBlock>>`:
  - `src/reference/tests/bidi.rs`: all three tests.
  - `src/reference/tests/multi_gate.rs`: `bidi_multi_gate_forward_and_grads`,
    `bidi_multi_gate_class_latents_forward`.
  - `src/reference/tests/untied.rs`: `bidi_untied_copies_each_train`.
  - `src/utils/padding/tests.rs`: `padded_bidi_layers_are_each_row_alone`.
  - `src/reference/tests/muon.rs`: `bidi_plan_holds_the_cat_linear_spec_only_for_cat_linear_merges`
    (two cases now: `CatLinear` and `Mean`), `bidi_plan_fits_the_model`.
  - `src/utils/schedule/tests.rs`: `bidi_layer_schedule` and the `BidiSchedule` case of
    `applications_count_each_real_layers_uses_bottom_up` go with `BidiSchedule`.
- The seams of `docs/agents/testing.md`: "Containers with `RefBlock`" (the stack
  tests), "Block contracts" (the forward contracts on a `BidiBlockConfig`) and "The
  Muon plan".
- ADR-0002, ADR-0004 (one Muon plan for each kind of stack), ADR-0005, ADR-0007 (the
  config is a shape plus a block).

**Burn autodiff rules** (`docs/burn/autodiff-semantics.md`):

- §1 rule 2 and §6: under a cut, the caches of both passes hop with their layer. The
  traversal of `BidiCache` must visit both, or an op mixes the backends and panics.
- §1 rule 8 and §11 trap 4: `Module::valid` copies both inner blocks and the merge.
  `shared_block` is a `#[module(skip)]` flag or follows from the `Option`, never a
  tensor.
- §1 rule 9: a plain `Tensor` field of a module is a constant. The merge holds its
  weights as `Param`s.
- A gradient test builds the stack on `test_device().autodiff()`.

**Acceptance criteria:**

- [ ] `BidiBlock`, `BidiCache` and `BidiBlockConfig` have the shapes of **Key
      interfaces** and the behavior of **Desired behavior**, with a doc for each public
      item. A comment on the hand-written `Config` parts says that Burn's derive will
      replace them when it takes generics.
- [ ] The items of **Desired behavior** that go are gone, and no doc names them.
- [ ] The old and the new stack agree, as **Move or removal** says, before the
      deletion.
- [ ] New tests in the "Containers with `RefBlock`" seam, each within `dtype_tol(1e-6)`
      with `max_rel_diff`:
      1. A `BidiBlock<RefBlock>` with the `Mean` merge gives
         `(straight(x) + flip(reversed(flip(x)))) / 2`, computed from its inner blocks.
         The same with `CatLinear` and its weights. Both from the zero cache and from
         given caches (each pass from its own cache). The returned caches equal those
         of the inner calls.
      2. Under `shared_block`, the block holds one inner block, and its output equals
         test 1 with the straight block in both passes.
      3. A stack from a `NetworkShape` with the feed-forward, the init policy and
         `GradHorizon::Depth(1)`, with more virtual layers than real layers. Its
         outputs equal those of the same stack with no horizon. Each parameter gets a
         gradient.
      4. In a stack with 2 real layers and 5 virtual layers, the merge of each real
         layer gets a gradient.
- [ ] The moved tests of **References** pass on `Layers<BidiBlock<RefBlock>>`. Under
      `shared_block`, the untied test shows that both passes of one application read
      one copy.
- [ ] The 8 forward contracts run on `BidiBlockConfig<RefBlockConfig>` settings in
      `src/block_contract/tests.rs`: the `Mean` and `CatLinear` merges, `shared_block`
      on and off, and an untied `RefBlockConfig` inside.
- [ ] The docs describe the code of this ticket:
      - The header of `bidi.rs` gives the mechanism: the two passes, the reversed row
        order, the merge, the cache of each pass, no step. It links the ADR.
      - `GLOSSARY.md`, through `/mattpocock-skills:domain-modeling`: **Bidirectional
        block** replaces **Bidirectional pair**. For example: "A block that runs two
        blocks of one family over the same sequence, a straight pass and a reversed
        pass. It merges their outputs. It is not a causal block." **Straight pass**
        and **Reversed pass** name the passes of a bidirectional block.
      - A new ADR, `docs/adr/0011-a-bidirectional-pair-is-a-block.md`, gives the
        decision and the rejected options of the **Triage notes**.
      - Each doc that names a removed item or a "bidirectional pair" changes. Search
        for `Bidi` and `bidirectional`. These docs name them today:
        - the header of `src/lib.rs`, also in "except the forward-only bidirectional
          stack",
        - the header of `src/modules/mod.rs` and the doc of `Block`,
        - the headers of `src/modules/shape.rs` and `src/utils/schedule/mod.rs`,
        - `src/utils/class/mod.rs`, `src/utils/padding.rs`, `src/optim/mod.rs` and
          `src/optim/spec.rs`,
        - `README.md`, ADR-0004 and ADR-0007.
- [ ] A test that passes at its first run gets the check of "A test that cannot fail
      first" (`docs/agents/testing.md`). The **Mutation result** under `## Comments`
      gives each break and the tests that it failed.
- [ ] `Cargo.toml` takes the next minor version after ticket 20 in the first commit
      that breaks the public API.
- [ ] `cargo test --lib --features examples-common -- --test-threads=1` passes.
- [ ] `./scripts/check.sh` passes. `cargo check --all-targets --features
      examples-common` and `cargo doc --no-deps --features examples-common` give no
      warnings.
- [ ] The coverage gate of `docs/agents/testing.md`, with `BASE` the last commit of
      ticket 20. Save the base report at the start, in the background. The compare
      shows no lost item, or the **Coverage result** under `## Comments` names each
      lost item with its reason. The deleted code of `BidiLayers` and `BidiSchedule`
      is an expected loss.

**Out of scope:**

- A bidirectional network: no alias and no config of `LatentNetwork<BidiBlock<M>>` or
  `VocabNetwork<BidiBlock<M>>`. The types allow them, and the forward runs.
- A bidirectional H-Net, and packed rows in a bidirectional block.
- burn-mamba: ticket 27. burn-deltanet is outdated, and a change does not need to
  update it.
- Ticket 16 (`Block::Options`).

### Triage notes

**Checks against the code** (burn-stack `3d1ab02`). The triage read the code and ran
nothing.

- The claims of the ticket hold. The two `insert_latents` are the same, except the name
  in their messages. `bidi_applications` copies `stack_applications`.
  `BidiLayersBuilder::init` gives `Layer::init` no `mlp`.
- Each of the 12 commits that changed `bidi.rs` also changed `layers.rs`. So the copy
  follows each change of the stack, and the **Against it** above is weak.
- `BidiSchedule` is a `Schedule` over the pairs, plus a kind of pair:
  - `Strided{X}` maps pass `2i + d` to `2 · X(i, n/2, real/2) + d`. Each pair has two
    real layers, `2k` and `2k + 1`.
  - `Symmetric{X}` maps pass `2i + d` to `X(i, n/2, real)`. Both passes run one real
    layer.
  - `Custom` maps each pass. It is the only variant that does not fit.
- A possible defect, found by reading: the comment at `bidi.rs:350` says that the
  straight index of a pair is even. This holds only under `Strided*` and with no
  schedule. An example: `SymmetricCyclic` with 4 real layers and 10 virtual layers. The
  pairs run the real layers 0, 1, 2, 3, 0, and they read the merges 0, 0, 1, 1, 0. So
  two different blocks share one merge and one MGR module, with no message. After this
  ticket, each real layer owns its merge, so the defect cannot occur.
- The straight-through carry across a pair: the stack has no horizon, so no carry runs
  today. With the pair as a block, the residual join sees only the output of the
  layer, so the rule of `src/modules/residuals.rs` applies unchanged.
- Burn's `#[derive(Config)]` takes no generics: `ConfigAnalyzerFactory::create_analyzer`
  (`burn-derive/src/config/analyzer.rs`) keeps only `item.ident`. Each impl that it
  writes is `impl … for #name`. The trait `Config` needs only `Debug`, `Serialize` and
  `DeserializeOwned`, and its `save` and `load` have defaults. Burn, burn-stack and
  burn-mamba have no hand-written generic `Config` today.
- `Padding::in_row_order` gives the block each row in its own order, with a
  right-padded mask. So a block can make the reversed order of each row from that mask
  alone.
- The untracked directory `src/modules/bidi/layer` holds no tracked file.

**Decisions of the maintainer, with the rejected options:**

- A bidirectional pair is a block (`BidiBlock<M>` in a plain `Layer`), and the `Block`
  trait splits (ticket 20).
  - Rejected: the seam of the **Direction** above, a stack generic over a unit. It
    needs a new public trait, and the backend hop and the horizon checks must go
    through it. A network still cannot hold a bidirectional stack, and each pair keeps
    two pre-norms.
  - Rejected: a private loop that both stacks share. The fields, the builders and the
    shapes stay copied, and the horizon still needs a generic backend hop.
  - Rejected: one `Block` trait whose `block_step` panics for a bidirectional block.
    It breaks "a block has the block contracts", and a `step` on a bidirectional stack
    compiles and panics at run time.
- A virtual layer of a bidirectional stack is one whole pair. The per-pass `Custom`
  schedule goes.
- The stack gets the gradient horizon, the feed-forward and the init policy. Packed
  rows, `step` and `prime` stay out.
- The block keeps a cache for each pass, and a caller can give existing caches.
  - Rejected: no cache (`Cache = ()`), with each call one whole sequence. The
    maintainer wants a caller to be able to give the caches of both passes. How the
    caller connects windows is not a concern of this crate.
- The cache is a named struct, not the tuple `(C, C)`, so a caller cannot swap the two
  caches with no error.
- One block for both passes is the flag `shared_block`, not `tied_directions`. In the
  glossary, "tied" means shared by the applications of a real layer.
- One merge kind for the whole stack. Only a Muon test mixes `CatLinear` and `Mean`
  today.
- The config of a bidirectional stack is `{ shape: NetworkShape, block:
  BidiBlockConfig<C> }` (ADR-0007). `BidiShape` goes.
  - Rejected: a non-generic settings struct next to the block config. `BlockConfig`
    needs `Config`, so the generic impl is necessary anyway.
  - Rejected: no `Config` supertrait on `BlockConfig`. It widens the change.
- No bidirectional network alias or config in burn-mamba for now.
- The five block contracts that also check the step split into a forward half and a
  step half (ticket 20).
  - Rejected: keep them whole on `CausalBlock`. Then no contract checks the cache
    traversal of a bidirectional block, but the backend hop of the horizon moves that
    cache.

### Implementation notes

BASE is `b682595`, the last commit of ticket 20 (its ADR). Two commits hold the code:

1. `adf12dd` adds `BidiBlock`, `BidiCache`, `BidiBlockConfig`, the new tests and the
   temporary agreement test. The old stack stays.
2. The next commit deletes the old stack and the agreement test, moves the tests of
   **References**, changes the docs and takes the version 0.49.0.

- `BidiBlockConfig` also writes `Display` by hand. The derive of Burn writes it too
  (`config_to_json`).
- Under padding, `Layer::forward` gives the block each row in its own order, with a
  right-padded mask. The block makes `Padding::new(pad).reversed()` from that mask. So
  the reversed pass gathers two times, where the old pair gathered one time. A gather is
  exact: the agreement test gives 0.
- Under `shared_block`, `untied_params` gives those of the one block. A real layer holds
  one copy for each virtual layer that runs it. The old stack counted each pass as an
  application.
- The **Burn autodiff rules** of this ticket say that a traversal that skips a cache
  makes an op mix the backends and panic. In Burn 0.22.1, an op with a plain input and
  an autodiff input does not panic: the plain input is a constant (§6 of
  `docs/burn/autodiff-semantics.md`). Under mutation M5 below, the reversed cache stays
  on the autodiff backend, and the values do not change. So the stack test with a cut
  does not find M5. The contracts find it.
- The ADR is `docs/adr/0012-a-bidirectional-stack-is-a-stack-of-blocks.md`. ADR-0011 is
  the causal block of ticket 20. The title does not use "bidirectional pair", which the
  glossary lists under _Avoid_. ADR-0011 names the bidirectional block as its example.
- The 8 contracts on `Block` run on 4 settings (`bidi_configs`). Each pair of the three
  choices (the merge, `shared_block`, an untied inner block) has each of its four
  combinations once.
- `zero_caches_for` is private: only `Layers::zero_caches` calls it.
- The doc of `Schedule` says "a layer stack", with no "unidirectional".
- burn-mamba does not change. Its pin stays at `3d1ab02`.

### Agreement result

`the_bidi_layers_and_the_stack_of_bidi_blocks_agree` ran at `adf12dd`, and the next
commit deleted it. Its output is `tmp/t14/agreement.log`. The weights of the old stack
got noise first, with a standard deviation of 0.3. The merges are `CatLinear`. The
tolerance is `dtype_tol(1e-5)` with `max_rel_diff`.

| case | old stack | new stack | outputs | caches |
|---|---|---|---|---|
| 1. no layer schedule | 4 real layers | 2 real layers | 0 | 0 |
| 2. more virtual than real layers | `StridedStretched`, 10 over 4 | `Stretched`, 5 over 2 | 0 | 0 |
| 3. one real layer | `SymmetricCyclic`, 6 over 1 | `shared_block`, `Cyclic`, 3 over 1 | 0 | 0 |
| 4. a padded batch | 4 real layers, `Start`, `End` and `Middle` latents | 2 real layers, same latents | 0 | 0 |
| 5. MGR, both residuals ignored | `StridedCyclic`, 8 over 4, 2 streams | `Cyclic`, 4 over 2 | 0 | 0 |

In case 3, the old builder gives `n_real_layers / 2 = 0` merges, and the old forward
reads merge 0. So the test set that merge by hand. The compare of each case covers each
position, the padded ones included.

### Mutation result

Each new test and each moved test passed at its first run. Each run is
`cargo test --lib --features examples-common -- --test-threads=1 bidi` (M17:
`bidi_multi_gate`). The logs are `tmp/t14/mutation-<name>.log`. Each mutation is
undone, and `rg MUTATION src` finds nothing. The names of the tests are short here:
"contracts" is `bidi_blocks_keep_the_contracts_on_block`, and "test 1" to "test 4" are
the new tests of the acceptance criteria.

Round 1, on the code of `adf12dd` (the new tests, the contracts and the agreement test):

| break | the tests that fail |
|---|---|
| M1. The reversed pass does not flip its output back. | test 1, test 2, agreement, contracts (padded rows) |
| M2. The reversed pass starts from the zero cache. | test 1 and test 2 ("from two warm caches"), contracts (padded rows) |
| M3. The reversed pass runs the straight block. | test 1, test 3 (`block.reversed.in_proj.weight` gets no gradient), agreement |
| M4. `init_block` ignores `shared_block`. | test 2 |
| M5. The traversal of `BidiCache` skips the reversed cache. | contracts (padded rows, through `cache_row`). Test 3 passes: see the implementation notes. |
| M6. `untied_params` leaves out the reversed block. | contracts (`muon_projections_name_existing_rank_2_weights`: 8 columns, not 2 × 8) |
| M7. The merge takes the two outputs in swapped order. | test 1, test 2, agreement |
| M8. Under padding, the reversed pass reads each row in order. | contracts (padded rows), agreement (case 4) |
| M9. The `CatLinear` merge skips its linear map. | test 1, test 2, test 3, test 4, and the old `bidi_virtual_pairs_share_the_real_pair_merge` |
| M10. The block adds 1 to its output off the autodiff backend. | test 1, test 2, test 3 (the outputs with a cut), agreement, contracts (cut) |
| M11. `NetworkShape::init` skips the init policy. | test 3 (the peak weight is 0.34) |

Round 2, on the working tree of the second commit (the moved tests):

| break | the tests that fail |
|---|---|
| M6 again | `bidi_untied_copies_each_train` (`shared_block` off), contracts |
| M8 again | `padded_bidi_stack_is_each_row_alone`, contracts |
| M12. `muon_projections` leaves out the `CatLinear.weight` spec. | `bidi_plan_holds_the_cat_linear_spec_only_for_cat_linear_merges` |
| M13. Each spec of the inner block matches only under `straight.`. | `bidi_plan_fits_the_model` |
| M14. The block detaches its output. | `bidi_multi_gate_forward_and_grads`, `bidi_untied_copies_each_train`, test 3, test 4 |
| M15. The block adds a random draw to its output. | `bidi_virtual_forward_is_deterministic`, `bidi_ignored_residuals_drop_the_input_skip`, `padded_bidi_stack_is_each_row_alone`, test 1, test 2, test 3, contracts |
| M16. `Layers::join_at` ignores `ignore_first_residual`. | `bidi_ignored_residuals_drop_the_input_skip` |
| M17. `Layers::forward_rows` splices no class latents. | `bidi_multi_gate_class_latents_forward` |

The review renamed the padded test from `padded_bidi_layers_are_each_row_alone` (round 2
ran under that name). Test 3 compares with `dtype_tol(1e-6)` since the review. M10 and
M15 change its outputs by 0.27 or more, and the other breaks fail its other checks. So
the new tolerance changes no row of the tables.

### Review

`/mattpocock-skills:code-review` ran on `git diff b682595`, with one Standards agent and
then one Spec agent. The reports are `tmp/t14/review-standards.md` and
`tmp/t14/review-spec.md`. The Spec agent found no wrong implementation.

Fixed:

- Test 3 compared with `TOL = 1e-4`. It uses `dtype_tol(1e-6)` now, as the acceptance
  criteria say.
- The padded test name kept `bidi_layers`. It is `padded_bidi_stack_is_each_row_alone`.
- The tensors of `OutputMerge::forward` have shape suffixes. The input of the reversed
  pass has no name of its own (it was `x_reversed_bsd`, a tensor in order).
- `bidi_plan_fits_the_model` says "pass", not "direction".
- `GLOSSARY.md` has **Inner block** and **Bidirectional stack**. **Bidirectional block**
  and the doc of `BidiBlock` say "the blocks of one family … in two passes", so they also
  hold under `shared_block`.
- ADR-0012 gives the cost of the rejected option "no `Config` supertrait".
- The header list of `bidi.rs` names the backend hop.
- The docs of `BLOCK_CONTAINERS`, `ProjScope::Block` and `ProjSpec::predicates` speak of
  one entry. `predicates` names the inner block as a second case of a block that does
  not sit directly under `block.`.
- The mutations M16 to M18 are M15 to M17, as their logs. `tmp/t14.discard` tags the
  ticket directory.

Not changed:

- The `BidiBlockConfig` comment "takes no generics today … When the derive takes
  generics, it replaces them": the acceptance criteria ask for it.
- The comment on each of the three hand-written impls: the criteria ask for "a comment
  on these parts".
- The cache of each pass is in the module header and in the doc of `block_forward`. The
  criteria ask for it in the header, and the doc of the method shows in rustdoc.
- `BLOCK_CONTAINERS` stays a list: **Names that stay** keeps it, with one entry.
- The file name of ADR-0012 is a short form of its title, as for ADR-0007.
- The Spec agent could not read `burn-derive` to check the serde default of
  `shared_block`. The derive of Burn 0.22.1 (`burn-derive/src/config/analyzer_struct.rs`)
  writes a serde struct with each field and no `#[serde(default)]`. So the JSON of a
  derived config also needs each field, and the hand-written config agrees.
- The public `BidiBlock::reversed_block` stays. It holds the rule of `shared_block` in
  one place: `block_forward` and `zero_cache` call it, and a caller gets the block of
  the reversed pass with no `match`.

### Coverage result

`./scripts/check.sh --coverage-base tmp/t14/coverage-base.json`. The report is the
`--save` report of BASE `b682595` from its git worktree, with
`--features examples-common`. The log is `tmp/t14/check-final.log`.

| measure | BASE | working tree |
|---|---|---|
| lines | 5340 of 6996 (76.3%) | 5182 of 6815 (76.0%) |
| branches | 411 of 688 (59.7%) | 399 of 672 (59.4%) |
| conditions | 164 of 344 (47.7%) | 160 of 336 (47.6%) |

Lost items: 3 lines, 0 branches, 0 conditions. The 3 lines are `src/modules/bidi.rs`
160, 270 and 293. Each holds only a closing brace with no counter: the end of
`impl Block for BidiBlock`, the end of the `match` of `OutputMerge::forward` and the end
of `impl OutputMergeConfig`. The `git diff` of the two trees matches each of them to a
covered closing brace of a function of the old `bidi.rs`. The code around each line runs
in the tests. The run before the review gave 0 lost items.

The covered items on changed lines are 229 lines, 14 branches and 6 conditions. They are
the deleted code of `BidiLayers`, `BidiShape` and `BidiSchedule` (`bidi.rs`, `shape.rs`,
`schedule/mod.rs`), the expected loss, and the signature of `zero_caches_for`
(`layers.rs`).

### Test results

- `cargo test --lib --features examples-common -- --test-threads=1`: 277 passed, 0
  failed, 4 ignored. This run is after the fixes of the review. Three tests went with the
  old code: `bidi_virtual_pairs_share_the_real_pair_merge` (test 4 replaces it),
  `bidi_layer_schedule` and the agreement test.
- `./scripts/check.sh --coverage-base tmp/t14/coverage-base.json`: it passes.
  `cargo check --all-targets --features examples-common` and
  `cargo doc --no-deps --features examples-common` give no warnings.
