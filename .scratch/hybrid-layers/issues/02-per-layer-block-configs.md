# 02: A block config for each real layer, and a feed-forward mask

Repo: burn-stack

Status: ready-for-agent

Blocked by: 01-either-block-and-per-slot-caches.md

Spec: `../burn-mamba/.scratch/hybrid-layers/spec.md`

**What to build:** `LayersBuilder` takes one block config for each real layer.
With the `EitherBlockConfig` of ticket 01, one builder then makes a mixed stack.
`NetworkShape` gets a feed-forward mask, shape methods that take one config for
each real layer, and a Muon plan that scopes each real layer. The build checks
the widths and `Schedule::Custom`. The change breaks the API, so burn-stack moves
to 0.54.0.

### `LayersBuilder`

- [ ] Replace `pub block: C` with `pub blocks: Vec<C>`. Each other field stays.
- [ ] `LayersBuilder::new(n_real_layers, block)` sets `blocks = vec![block]`. The
  build uses that config for each real layer.
- [ ] Add `LayersBuilder::per_layer(blocks: Vec<C>)`. It sets
  `n_real_layers = blocks.len()`, with the other defaults of `new`. It panics on
  an empty list.
- [ ] Add `LayersBuilder::block(&self, real: usize) -> &C`. It gives `blocks[0]`
  when the list has one config, and `blocks[real]` if not.
- [ ] Add `LayersBuilder::d_model(&self) -> usize`. It panics when two configs give
  different `d_model` values. The message names both real layers and both
  widths.
- [ ] Add `pub mlp_layers: Option<Vec<bool>>` and `with_mlp_layers`. Real layer
  `i` has the feed-forward when `mlp` is `Some` and `mlp_layers` is `None` or
  `mlp_layers[i]` is `true`.
- [ ] `LayersBuilder::init` panics with a clear message in each of these cases:
  - the length of `blocks` is not 1 and not `n_real_layers`,
  - two configs give different `d_model` values,
  - `mlp_layers` is `Some` and `mlp` is `None`,
  - the length of `mlp_layers` is not `n_real_layers`,
  - the map of `Schedule::Custom` has a length other than the virtual layer
    count,
  - an index of `Schedule::Custom` is not less than `n_real_layers`. The message
    names the virtual layer and the index.
- [ ] A real layer that `Schedule::Custom` does not reach stays legal. The build
  still makes it once, as the test of `Applications` in
  `src/utils/schedule/tests.rs` states. Write this rule in the docs of
  `Schedule::Custom`. Its weights get no gradient.
- [ ] `LayerUntied::Norm2` unties the second pre-norm of each real layer that has
  a feed-forward. The build gives `Layer::init` the untied list without `Norm2`
  for a real layer with no feed-forward. A stack with `Norm2` and no
  feed-forward on any real layer still panics with the current message of
  `Layer::init`.
- [ ] `LatentNetworkBuilder::init` and `VocabNetworkBuilder::init` read
  `self.layers.d_model()`.

### `NetworkShape`

- [ ] Add `pub mlp_layers: Option<Vec<bool>>`, with `#[config(default = "None")]`
  as the other `Option` fields. An old JSON with no `mlp_layers` loads as `None`.
  `NetworkShape::layers` gives it to the builder.
- [ ] Replace `residuals_per_layer()` with `residual_branches()`. It gives the sum
  over the virtual layers of 1, plus 1 when the real layer of that virtual layer
  has a feed-forward. Use `Schedule::real_idx` for the real layer.
- [ ] `init_policy()` gives `residual_branches()` to
  `with_default_residual_depth`. `branches` in `src/modules/hnet/shape.rs` also
  reads `residual_branches()`.
- [ ] Add the methods that take one config for each real layer. The methods that
  take one config stay as they are.

  | Method | Gives |
  |---|---|
  | `NetworkShape::layers_of(blocks: Vec<C>)` | the builder, with `blocks` |
  | `NetworkShape::init_of(blocks: Vec<C>, device)` | the stack, with the init policy and the retie |
  | `NetworkShape::muon_plan_of(blocks: &[C])` | the per-layer plan (below) |
  | `LatentShape::build_of`, `LatentShape::init_of` | as `build` and `init` |
  | `VocabShape::build_of`, `VocabShape::init_of` | as `build` and `init` |

- [ ] `muon_plan_of` builds the plan of each real layer `i`:
  `MuonPlan::new(block_i.muon_projections())`, then `with_mlp` when real layer `i`
  has a feed-forward, then `.within(&format!("real_layers.{i}."))`. It joins the
  plans with `extend`. `block_i` is `blocks[0]` when the list has one config.
- [ ] `muon_plan` (one config) does not change. A feed-forward mask needs no
  scope there, because all the feed-forwards have one width.
- [ ] Update the module header of `src/modules/shape.rs`: the table of knobs, the
  feed-forward mask and the per-layer methods.

### ADR and version

- [ ] Write `docs/adr/0016-a-layer-stack-mixes-blocks-through-an-either-block.md`.
  It records ticket 01 and this ticket. Use the reasons of the Context below, and
  give the options of **Rejected options** as its considered options. Its
  consequences:
  - each parameter path holds `Left` or `Right`, and the JSON of a config holds
    `{"Left": ...}` or `{"Right": ...}`,
  - three or more block types nest,
  - one block that refuses a horizon refuses it for the whole stack,
  - a stack takes packed rows only when each real layer takes them,
  - the per-layer lists of an H-Net are later work.
- [ ] Bump the version to `0.54.0` in `Cargo.toml`.

### Tests

Seams "Containers with `RefBlock`" and "The Muon plan" of
`docs/agents/testing.md`. Add `src/reference/tests/per_layer.rs`, and register it
in `src/reference/tests/mod.rs`. Each comparison uses `dtype_tol(TOL)`, with
`TOL = 1e-4` from `src/reference/tests/mod.rs`.

The stack of the spec: `LayersBuilder::per_layer` over
`[Left(a), Left(a), Right(b), Right(b)]`, with
`Schedule::Custom(vec![0, 1, 2, 0, 1, 0, 3])` over 7 virtual layers. `a` and `b`
are `RefBlockConfig`s with `reset_align` 4 and 6, as in ticket 01.

- [ ] `a_per_layer_stack_holds_the_variant_of_each_config`. Real layers 0 and 1
  are `Left`, and real layers 2 and 3 are `Right`.
- [ ] `a_per_layer_stack_forward_equals_step_unrolled`. Start both runs from
  `None` caches.
- [ ] `one_config_builds_each_real_layer`. `LayersBuilder::new(3, a)` gives 3 real
  layers. The current tests of `src/reference/tests/` still pass.
- [ ] `a_block_list_of_the_wrong_length_panics`. 2 configs for 3 real layers.
- [ ] `two_widths_in_one_stack_panic`. `d_model` 8 and `d_model` 12.
- [ ] `a_short_custom_schedule_panics` and `a_custom_index_past_the_real_layers_panics`.
- [ ] `a_custom_schedule_that_skips_a_real_layer_builds`. `Custom(vec![0, 0, 2, 0])`
  over 3 real layers builds, and real layer 1 has 1 application.
- [ ] `the_feed_forward_mask_selects_the_layers_with_a_feed_forward`. With
  `mlp_layers = Some(vec![false, false, true, true])`, only real layers 2 and 3
  have `mlp` and `norm2`.
- [ ] `a_masked_stack_forward_equals_step_unrolled`.
- [ ] `a_mask_without_a_feed_forward_panics` and
  `a_mask_of_the_wrong_length_panics`.
- [ ] `norm2_unties_only_the_layers_with_a_feed_forward`. With
  `untied = vec![LayerUntied::Norm2]` and the mask above, the build passes, and
  `norm2` of each layer with a feed-forward holds one copy for each application.
  Under the schedule of the spec, real layers 2 and 3 have 1 application each. So
  also run a cyclic schedule of 8 virtual layers over the mask
  `[false, true, false, true]`.
- [ ] `the_residual_branches_count_the_feed_forward_of_each_virtual_layer`. Under
  the schedule of the spec and the mask above, `residual_branches()` is
  `7 + 2 = 9`. With no mask and a feed-forward, it is `7 × 2 = 14`.
- [ ] `an_old_network_shape_json_loads_with_no_mask`. A JSON of `NetworkShape`
  with no `mlp_layers` field loads through `NetworkShape::load_binary`, and
  `mlp_layers` is `None`.
- [ ] In `src/reference/tests/muon.rs`, add
  `a_per_layer_plan_scopes_each_real_layer`. The stack of the spec with
  `untied = vec![RefUntied::GateProj]` in `a` only. Real layers 0 and 1 then hold
  3 and 2 copies of `gate_proj`, and real layers 2 and 3 hold 1 each. Check these
  properties with `MuonPlan::describe` and `assert_plan_fits`:
  - exactly one spec selects each `gate_proj.weight`,
  - the specs of real layers 0 and 1 have `tiled = true`, and the specs of real
    layers 2 and 3 have `tiled = false`,
  - no spec selects an I/O weight (`assert_plan_selects_no_io_weight`).
- [ ] Also in `muon.rs`: `a_per_layer_plan_scopes_each_feed_forward`. With the mask
  above, the plan has `mlp.fc1.weight` specs for real layers 2 and 3 only, and
  each one selects one weight.

### Close

- [ ] Fix each user of `LayersBuilder::block` and of `residuals_per_layer` in this
  repo, for example `src/block_contract.rs`, `src/modules/network.rs`,
  `src/modules/hnet/shape.rs`, the tests and `src/examples/`.
- [ ] Add `src/reference/tests/per_layer.rs` to the row "Containers with
  `RefBlock`" of `docs/agents/testing.md`.
- [ ] Do a mutation run for each new test that did not fail first. Record each
  result under `## Comments`. Include these breaks:
  - `muon_plan_of` drops the scope `real_layers.{i}.`,
  - `residual_branches` ignores the mask,
  - the build keeps `Norm2` for a layer with no feed-forward,
  - the check of a `Custom` index uses `<=`.
- [ ] Run `cargo test --lib --features examples-common -- --test-threads=1`.
- [ ] The complete check passes: `./scripts/check.sh`.

## Context

This effort has three tickets. Each ticket changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `../burn-stack/.scratch/hybrid-layers/issues/01-either-block-and-per-slot-caches.md` | burn-stack | none |
| `../burn-stack/.scratch/hybrid-layers/issues/02-per-layer-block-configs.md` (this ticket) | burn-stack | 01 |
| `.scratch/hybrid-layers/issues/03-hybrid-stack-integration.md` | burn-mamba | 01, 02 |

What ticket 01 delivers:

- `EitherBlock<A, B>`, `EitherCache<CA, CB>` and `EitherBlockConfig<CA, CB>` in
  `src/modules/either.rs`. The options are `(A::Options, B::Options)`.
- `Layers::fresh_caches` gives each virtual layer the fresh cache of its own
  real layer.
- `Layers::reset_align`, and the assert of `Layers::forward_packed`.
- burn-stack stays at 0.53.0.

Facts and reasons from the design:

- **Why a list in the builder.** A list with one config keeps the current
  callers of `new`. A second field next to `block` would give two sources of
  truth.
- **Why the per-layer methods live on the shape.** `NetworkShape` stays free of
  blocks (ADR-0007). The consumer config holds `{ shape, blocks }`, so the JSON of
  `{ shape, block }` does not change.
- **Why a mask for the feed-forward.** The hybrid stacks of the H-Net use one
  feed-forward width in each stack. A mask over the one `mlp` keeps one width,
  so `MuonPlan::with_mlp` stays valid. An `Option` field keeps old JSON loadable.
- **Why the scope of each real layer.** The specs match path substrings. Two
  configs can give one path two column layouts: two `Left` configs of different
  sizes, or an untied and a tied `gate_proj`. An unscoped union then selects one
  weight with two specs. `real_layers.1.` is not a substring of
  `real_layers.10.`. In an H-Net, the scope of the stack (`main.layers.`) is one
  more predicate, so both scopes apply.
- **Why the checks of `Schedule::Custom`.** Today a short map panics on an
  `unwrap` in `Schedule::real_idx`. An index past the real layers panics on an
  index in `Applications::new`. Neither message names the error.
- **The H-Net.** `HNetShape::init` still takes one config for each stage. The
  2-stage H-Net needs a list for each stack (`T1m4` for the encoder and `m4T1`
  for the decoder). That is later work. The feed-forward mask already reaches
  each stack of an H-Net through `NetworkShape::layers`.
- **The attention rescale.** `InitPolicy::default_residual_paths` does not name
  `core.output.weight`, the output projection of softmax attention in
  burn-mamba. Ticket 03 records it. This ticket does not change it.

## Rejected options

- **A concrete hybrid enum in burn-mamba.** It gives readable paths and JSON, and
  `#[derive(Config)]` works on it. But burn-stack then needs a two-variant block
  for its own tests anyway, and each family crate writes its own dispatch.
- **Trait objects (`Box<dyn Block>`).** `Block` holds associated types (`Cache`,
  `Options`), and `#[derive(Module)]` needs a concrete type.
- **A stack generic over a list of block types.** It cannot be a `Vec`, and the
  schedule maps a virtual layer to any real layer.
- **A field next to `block` (`Option<Vec<C>>`).** Two sources of truth.
- **A scope for each variant (`.Left.`) in the Muon specs.** It cannot separate
  two configs of one variant. Under nesting, an outer `.Right.` also matches
  `.Left.Right.`.
- **One feed-forward config for each real layer
  (`Vec<Option<GatedMlpConfig>>`).** No target model uses two widths in one
  stack, and each width would need its own Muon spec.
- **A named options struct (`EitherOptions { left, right }`).** The tuple needs no
  new API.
- **A panic on a real layer that `Schedule::Custom` does not reach.** The current
  behavior and its test permit it.

## Names that stay

| Name | What it is |
|---|---|
| `NetworkShape::layers`, `init`, `muon_plan` | The methods that take one config. They do not change. |
| `LatentShape::build`, `init`, `VocabShape::build`, `init` | As above |
| `HNetShape::init`, `HNetShape::muon_plan` | One config for each stage. They do not change. |
| `NetworkShape::mlp` | The one feed-forward config. The mask selects the layers that have it. |
| `NetworkShape::n_applied_layers` | The virtual layer count. It does not change. |

The items that go: `LayersBuilder::block` and `NetworkShape::residuals_per_layer`.

## Burn autodiff rules

These rules come from `docs/burn/autodiff-semantics.md`.

- **§9.5, "Enum modules".** A parameter path of a mixed stack holds the variant
  name, for example `real_layers.2.block.Right.in_proj.weight`. The Muon specs
  match path substrings, so a spec with the scope `real_layers.2.` still matches.
- **§9.1, "`Param<T>`", and §10, the recipe of a new trainable leaf.** The untied
  copies of `norm2` come from `crate::utils::untied::tile`, as today. Do not tile
  by hand.
- **§5.2, and §11 trap 11.** The Muon test runs one training step. Build a new
  graph for each backward.

## Burn config rules

These rules come from `docs/burn/config-semantics.md`.

- **§1 rule 3, and §4.** A missing `Option` field loads as `None`. A non-`Option`
  field would break old JSON, so `mlp_layers` is an `Option`.
- **§1 rule 1, and §6 trap 1.** `#[config(default = "None")]` sets only the default
  of `new(...)`. The serde default of the field comes from its `Option` type.
- **§3, "Struct field classification".** `with_mlp_layers` comes from the derive.
  The field adds no argument to `NetworkShape::new`.
- **§1 rule 5, and §5.** Test the old JSON with `NetworkShape::load_binary`, not
  with `serde_json`.

## References

- `docs/adr/0002-block-agnostic-code.md`,
  `docs/adr/0007-model-config-is-shape-plus-block.md`,
  `docs/adr/0008-untied-copies-on-an-existing-axis.md` and
  `docs/adr/0013-the-depth-init-follows-the-derivation-of-the-source.md`.
- `GLOSSARY.md`: **Real layer**, **Virtual layer**, **Application**,
  **Feed-forward**.
- The code to change: `src/modules/layers.rs` (`LayersBuilder`),
  `src/modules/layer.rs` (`Layer::init`), `src/modules/network.rs`,
  `src/modules/shape.rs`, `src/modules/hnet/shape.rs`, `src/utils/schedule/mod.rs`
  and `src/optim/mod.rs`.
- Tests to copy: `src/reference/tests/layers.rs`, `src/reference/tests/untied.rs`,
  `src/reference/tests/muon.rs` and `src/utils/schedule/tests.rs`.
- Seams in `docs/agents/testing.md`: "Containers with `RefBlock`" and "The Muon
  plan".

## Comments
