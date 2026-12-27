# 01: One block config list for each stack of an H-Net

Repo: burn-stack

Status: ready-for-agent

Spec: `../burn-mamba/.scratch/hybrid-hnet/spec.md`

**What to build:** an H-Net whose stacks can hold a different block config on
each real layer. Today `HNetShape::init` takes one block config for each stage
(it builds every real layer of that stage's encoder and decoder) and one for
the main stack. Add `HNetStageBlocks<C>`, which holds one config list for the
encoder and one for the optional decoder of a stage, and the methods
`HNetShape::init_of`, `HNetShape::muon_plan_of`, `HNetVocabShape::init_of` and
`HNetVocabShape::muon_plan_of`. With `EitherBlockConfig` (hybrid-layers ticket
01), one H-Net then holds Mamba layers and attention layers in each stack. The
current methods stay, and they call the new ones. The change only adds API.

### `HNetStageBlocks`

- [ ] Add `pub struct HNetStageBlocks<C> { pub encoder: Vec<C>, pub decoder:
  Option<Vec<C>> }` in `src/modules/hnet/shape.rs`. Export it from
  `src/modules/hnet/mod.rs` beside `HNetShape`.
- [ ] Each list holds one config for each real layer of its stack, or one config
  for all the real layers of its stack. This is the rule of
  `LayersBuilder::per_layer` / `NetworkShape::layers_of`, and the build of the
  stack applies it.
- [ ] Derive `Debug`, `Clone`, `serde::Serialize` and `serde::Deserialize`, and
  write the empty `Config` impl by hand, as `EitherBlockConfig` does in
  `src/modules/either.rs` (Burn 0.22.1: `#[derive(Config)]` takes no generics).
  Bound the impls on `C: BlockConfig` the same way.
- [ ] Add `HNetStageBlocks::uniform(block: C, has_decoder: bool) -> Self`: one
  config for every real layer of the encoder, and of the decoder when
  `has_decoder`.

### `HNetShape` and `HNetVocabShape`

- [ ] Add `HNetShape::init_of<CE: BlockConfig + Clone, CM: BlockConfig + Clone>(
  &self, stage_blocks: &[HNetStageBlocks<CE>], main_blocks: &[CM], device) ->
  HNet<CE::Block, CM::Block>`. It builds each stack with `shape.layers_of(list)`
  (or `init_of`) in place of `shape.layers(block)`. The init rescale, the
  `retie`, the class-latent refusal and every other check of `init_stack` stay.
- [ ] The width of stage `s` is the `d_model` of its encoder list. `init_of`
  panics with a clear message in each of these cases. Each message names the
  stage (or "main stack") and the values:
  - `stage_blocks.len() != self.stages.len()` (the current message
    "one block config per stage" becomes "one `HNetStageBlocks` per stage"),
  - the decoder list is `Some` and the stage has no decoder shape, or the
    reverse,
  - the decoder list gives another `d_model` than the encoder list,
  - an empty list. `LayersBuilder::per_layer` already panics on it. Check that
    the message reaches the caller and names the stack, or check first.
  The length rule (1 or `n_real_layers`) and the `d_model` agreement inside a
  list stay with `LayersBuilder::init`. Check that their messages are clear
  through `init_of`. Add the stack name when they are not.
- [ ] `main_blocks` builds the main stack. Its `d_model` sets the main width.
- [ ] `HNetShape::init(stage_blocks: &[CE], main_block: &CM, device)` keeps its
  signature and its behavior. It calls `init_of` with
  `HNetStageBlocks::uniform(block.clone(), stage.decoder.is_some())` for each
  stage and `&[main_block.clone()]`. Every current test must pass unchanged.
- [ ] Add `HNetShape::muon_plan_of(&self, stage_blocks: &[HNetStageBlocks<CE>],
  main_blocks: &[CM])` (behind `feature = "optim"`). Each stack uses
  `NetworkShape::muon_plan_of(list)`, scoped as today (`stages.{s}.encoder.`,
  `stages.{s}.decoder.`, `main.layers.`). `muon_plan` calls it with one-config
  lists.
- [ ] Add `HNetVocabShape::init_of` and `HNetVocabShape::muon_plan_of` with the
  same lists. `HNetVocabShape::init` and `muon_plan` call them. The
  `force_end_on_start` checks stay in one place for both paths.

### Docs

- [ ] The header of `src/modules/hnet/shape.rs`: the config of a consumer is
  `{ shape, stage_blocks, main_block }` with one config per stage, or
  `{ shape, stage_blocks: Vec<HNetStageBlocks<C>>, main_blocks: Vec<C> }` with
  one list per stack. Give the width rule.
- [ ] The "Two block families" section of `src/modules/hnet/mod.rs`: an
  `HNet<EitherBlock<A, B>, EitherBlock<A, B>>` holds both families in each
  stack, through `init_of`.
- [ ] `docs/adr/0016-*.md` of burn-stack: replace the consequence that a hybrid
  stage of the H-Net is later work. State that `HNetShape::init_of` takes one
  list for each stack.
- [ ] `GLOSSARY.md`: if the entry **Hybrid stack** says that the H-Net cannot
  hold one, update it.

### Tests

The seam is "One module alone" (`docs/agents/testing.md`):
`src/modules/hnet/tests.rs`, with `RefBlock` (ADR-0005). Use
`EitherBlock<RefBlock, RefBlock>` as `src/reference/tests/either.rs` does,
with `Left` and `Right` configs that differ (for example a different
`reset_align`, or another setting of `RefBlockConfig` that changes the cache or
the output), so that a swap of the variants would fail a test. Tolerance
`dtype_tol(TOL)`, `TOL = 1e-4` (the constant of that file).

- [ ] A 2-stage mixed H-Net: each encoder, each decoder and the main stack hold
  at least one `Left` and one `Right` real layer. At least one stack uses
  `Schedule::Custom` with a real layer applied twice (for example the main
  stack `[L0, L1, L0, R2, L1, L0, L1]`, `Schedule::Custom(vec![0, 1, 0, 2, 1,
  0, 1])`).
- [ ] `forward` equals `step` unrolled on that net, for `StepMode::Masked` and
  for `StepMode::Gathered` (outputs and caches). Copy
  `forward_equals_step_unrolled` and `end_mode_forward_equals_step_unrolled`.
- [ ] `forward` splits into windows through the cache on that net (copy
  `forward_splits_into_windows_through_the_cache`).
- [ ] Padded rows match each row alone (copy `padded_rows_match_each_row_alone`).
- [ ] `forward` and `step` have the same gradients (copy
  `forward_and_step_have_the_same_gradients`).
- [ ] `muon_plan_of` scopes each real layer of each stack: the plan reaches the
  weights of `stages.0.encoder.real_layers.<i>.block.Left…` and
  `…block.Right…` of each stack, and no weight outside the stacks. Copy
  `muon_plan_scopes_each_stack`, and read the real path format from a param
  visitor before you write the expected paths.
- [ ] `init` with one config per stage and `init_of` with
  `HNetStageBlocks::uniform` give the same param paths and the same param
  count.
- [ ] A panic test for each new check of `init_of`: the stage count, the
  decoder list against the decoder shape (both directions), the width of the
  decoder list. Use `panic_text` from `crate::utils::test_helpers`, and check
  a word of each message.
- [ ] `HNetVocabShape::init_of` builds a mixed vocab network, and
  `vocab_network_forward_equals_step_unrolled` holds on it.

A test of a new signature passes at its first run. Break the new code once for
each such test (for example, build every stack from the first config of its
list, or swap the encoder and decoder lists), and run the test. It must fail.
Record each break in **Mutation result**.

### Close

- [ ] `cargo test --lib hnet -- --test-threads=1`, then
  `cargo test --lib -- --test-threads=1`, then `./scripts/check.sh` pass.
- [ ] Commit to the current branch (title, short body, `Co-Authored-By:`
  trailer). Then run `/mattpocock-skills:code-review` on the commits of this
  ticket, and commit the fixes on top.
- [ ] Push the commits (burn-mamba ticket 02 pins burn-stack to the pushed
  commit). Give the pushed commit hash in **Comments**.
- [ ] Set `Status: resolved` and commit this file.

## Context

The tickets of the spec, in order:

1. This ticket (burn-stack).
2. `../burn-mamba/.scratch/hybrid-hnet/issues/02-mamba-hybrid-hnet-config.md`:
   the burn-mamba config of a hybrid H-Net. It pins burn-stack to the pushed
   commit of this ticket.
3. `…/03-multiword-chunk-probe.md`, 4. `…/04-hnet-stories-hybrid-model.md`,
   5. `…/05-gen-py-attention-layouts.md`: the example and the research
   tooling.

What already exists (hybrid-layers tickets 01 and 02, resolved):

- `EitherBlock<A, B>`, `EitherBlockConfig<CA, CB>`, `EitherCache<A, B>`
  (`src/modules/either.rs`). Each virtual layer starts from the fresh cache of
  its own real layer, so `Layers::fresh_caches` and the caches of
  `HNet::fresh_caches` already have the right variant.
- `LayersBuilder::per_layer`, `NetworkShape::layers_of`, `init_of`,
  `muon_plan_of` (`src/modules/shape.rs`), and the checks of
  `Schedule::Custom`.
- The row operations of the H-Net caches (`select_rows`, `gather_rows`,
  `merge_rows` in `src/modules/hnet/cache.rs`) are generic over
  `CacheTensors`. `EitherCache` implements it. The step-mode tests check that
  this holds.

`HNet<E, M>` keeps one block type for every stage stack and one for the main
stack. A hybrid H-Net sets `E = M = EitherBlock<A, B>`. This ticket does not
change the types of `HNet`, `HNetStage` or `HNetMain`.

## Rejected options

- **A list per stage, shared by the encoder and the decoder.** The encoder and
  the decoder of a stage differ in depth and in layout (for example `T1m4` and
  `m4T1` in the 2-stage reference). One list cannot serve both.
- **A breaking change of `HNetShape::init`.** It would force a change on every
  consumer (burn-mamba `MambaHNetVocabNetConfig`, the examples) for no gain.
  The new methods sit beside the old ones, as `NetworkShape::layers_of` sits
  beside `layers`.

## Burn config rules

These rules come from `docs/burn/config-semantics.md`.

- **§1 rule 4, and §6 trap 3.** `HNetStageBlocks` does not use
  `#[derive(Config)]` (it has a generic). Derive the serde traits and `Clone`,
  and write the empty `Config` impl by hand, as `EitherBlockConfig` does.
- **§1 rule 3.** `decoder` is an `Option`, so a JSON without it loads as
  `None`. Check this with `load_binary` in a test, or state why the field must
  be present.
- **§1 rule 5, and §5.** Test a JSON round trip with
  `burn::config::config_to_json` and `load_binary`, not `serde_json`.

## Burn autodiff rules

The gradient test reads `docs/burn/autodiff-semantics.md`. Copy the setup of
`forward_and_step_have_the_same_gradients` (the autodiff backend, the
`require_grad` of the params, the comparison of `param_grads`). The caches of
the step are detached as in that test.

## References

- `src/modules/hnet/shape.rs` (`init_stack`, `HNetShape::init`, `muon_plan`),
  `src/modules/hnet/mod.rs` (header), `src/modules/hnet/tests.rs` (the tests to
  copy).
- `src/modules/shape.rs` (`layers_of`, `muon_plan_of`), `src/modules/layers.rs`
  (`LayersBuilder::per_layer`, `d_model`, the checks of `init`).
- `src/modules/either.rs` (the hand-written `Config` and serde impls),
  `src/reference/tests/either.rs` and `src/reference/tests/per_layer.rs` (mixed
  stacks of `RefBlock`).
- `docs/adr/0016-*.md`, `.scratch/hybrid-layers/issues/02-per-layer-block-configs.md`
  ("The H-Net" notes).
- `docs/agents/testing.md` (the seams).

## Comments
