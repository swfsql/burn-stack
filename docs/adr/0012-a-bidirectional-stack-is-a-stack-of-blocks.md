# A bidirectional stack is a layer stack of bidirectional blocks

A bidirectional block (`BidiBlock<M>`) holds the block of its straight pass,
the block of its reversed pass and one merge. It implements `Block` and not
`CausalBlock` (ADR-0011). A bidirectional stack is a plain
`Layers<BidiBlock<M>>`. So each mechanism of the forward of the layer stack
applies to it with no second copy:

- the pre-norm and the feed-forward of each layer,
- the layer schedule and the class latents,
- the residual join, the gradient horizon and its backend hop,
- the init policy and the untied parameters.

## Considered Options

- **A layer stack that is generic over its unit, or a private loop that two
  stacks share**: ADR-0011 gives the reasons against them.
- **A block with no cache (`Cache = ()`), with each call one whole
  sequence**: then a caller cannot give the caches of the two passes. The
  block keeps a cache for each pass. How a caller splits a sequence into
  windows is not a concern of this crate.
- **The cache as the tuple `(C, C)`**: a caller can swap the two caches with
  no error. `BidiCache` names the cache of each pass.
- **A layer schedule for each pass**: one virtual layer runs one whole
  bidirectional block, so the plain `Schedule` applies. No schedule maps
  each pass to a real layer of its own.
- **`tied_directions` as the name of one block for both passes**: in the
  glossary, "tied" means shared by the applications of a real layer. The
  flag is `shared_block`.
- **A merge kind for each real layer**: a stack has one block config, so it
  has one merge kind.
- **A settings struct with no generic next to the block config**:
  `BlockConfig` needs `Config`, so the generic impl is necessary anyway. The
  `#[derive(Config)]` of Burn takes no generics, so `BidiBlockConfig<C>`
  writes its parts by hand.
- **No `Config` supertrait on `BlockConfig`**: then each caller that saves or
  loads a block config needs a `Config` bound of its own. A model config and
  the JSON contract are two such callers.

## Consequences

- Each real layer owns its merge and its MGR module. A layer schedule cannot
  give two different blocks one merge.
- A bidirectional stack has no step, no prime and no packed rows. A call of
  one of them does not compile.
- The config of a bidirectional stack is `{ shape: NetworkShape, block:
  BidiBlockConfig<C> }` (ADR-0007).
- `BLOCK_CONTAINERS` holds only `block.`. The specs of the inner blocks match
  under the `block.` of their layer.
