# A layer stack mixes blocks through an either block

A layer stack holds one block type `M`. To mix two block types, for example
Mamba layers and softmax attention layers, the stack holds
`EitherBlock<A, B>`: a generic enum module with the variants `Left(A)` and
`Right(B)` (`src/modules/either.rs`). Its config `EitherBlockConfig<CA, CB>`
writes the parts of `#[derive(Config)]` by hand, because the derive of Burn
0.22.1 takes no generics. Its options are the tuple
`(A::Options, B::Options)`. Each layer reads its own half, so one options
value serves each layer of the stack.

`LayersBuilder` holds one block config for each real layer
(`blocks: Vec<C>`). A list with one config keeps each caller of
`LayersBuilder::new`, and a second field next to the block would give two
sources of truth. `NetworkShape` stays free of blocks (ADR-0007). So the
methods that take one config for each real layer live on the shape. They are
`layers_of`, `init_of` and `muon_plan_of`, and `build_of` and `init_of` on the
network shapes. The consumer config is `{ shape, blocks }`, and the JSON of
`{ shape, block }` does not change.

The stack starts each virtual layer from the fresh cache of its own real
layer. `Layers::reset_align` combines the reset alignments of the real layers
into their least common multiple.

`NetworkShape::mlp_layers` is a feed-forward mask over the one `mlp`. The
target hybrid models use one feed-forward width in each stack, so the mask
keeps one width, and `MuonPlan::with_mlp` stays valid. The field is an
`Option`, so an old JSON with no mask loads as `None`.

`muon_plan_of` scopes the specs of real layer `i` to the path substring
`real_layers.{i}.`. The specs match path substrings. So two configs can give
one path two column layouts, for example two `Left` configs of different
sizes, or an untied and a tied projection. An unscoped union then selects one
weight with two specs. `real_layers.1.` is not a substring of `real_layers.10.`.

The build checks `Schedule::Custom`. Without the check, a short map panics on
an `unwrap` in `Schedule::real_idx`, and an index past the real layers panics
on an index in `Applications::new`. Neither message names the error.

## Considered Options

- **A concrete hybrid enum in each family crate.** It gives readable paths and
  JSON, and `#[derive(Config)]` works on it. But burn-stack then needs a
  two-variant block for its own tests anyway, and each family crate writes its
  own dispatch.
- **Trait objects (`Box<dyn Block>`).** `Block` holds associated types
  (`Cache`, `Options`), and `#[derive(Module)]` needs a concrete type.
- **A stack generic over a list of block types.** It cannot be a `Vec`, and
  the layer schedule maps a virtual layer to any real layer.
- **A field next to `block` (`Option<Vec<C>>`).** Two sources of truth.
- **A scope for each variant (`.Left.`) in the Muon specs.** It cannot separate
  two configs of one variant. Under nesting, an outer `.Right.` also matches
  `.Left.Right.`.
- **One feed-forward config for each real layer
  (`Vec<Option<GatedMlpConfig>>`).** No target model uses two widths in one
  stack, and each width would need its own Muon spec.
- **A named options struct (`EitherOptions { left, right }`).** The tuple needs
  no new API.
- **A panic on a real layer that `Schedule::Custom` does not reach.** The
  stack builds such a layer once, and a test of `Applications` states it.

## Consequences

- Each parameter path of an either block holds `Left` or `Right`, for example
  `real_layers.2.block.Right.in_proj.weight`. The JSON of its config holds
  `{"Left": ...}` or `{"Right": ...}`. A record of one variant does not load
  into the other variant.
- Three or more block types nest, for example
  `EitherBlock<EitherBlock<A, B>, C>`.
- One block that refuses a gradient horizon refuses it for the whole stack.
- A stack takes packed rows only when each real layer takes them.
- `HNetShape::init_of` takes one list of block configs for each stack of an
  H-Net. Each stage has an `HNetStageBlocks`: one list for the encoder and one
  for the optional decoder. The main stack has one list. So an
  `HNet<EitherBlock<A, B>, EitherBlock<A, B>>` holds both block types in each
  stack. `HNetShape::init` takes one block config for each stage. The
  feed-forward mask reaches each stack of an H-Net through its
  `NetworkShape`.
