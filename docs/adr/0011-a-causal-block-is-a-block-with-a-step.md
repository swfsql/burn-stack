# A causal block is a block with a step

`Block` holds the forward of a block: `block_forward`, `fresh_cache` and
`untied_params`. `CausalBlock: Block` holds the step and the packed rows:
`block_step`, `block_forward_packed` and `reset_align`. A block whose output at
a position reads a later position cannot step. An example is a bidirectional
block (ADR-0012). The forward of each container needs only `Block`, so such a
block runs in the containers, and no call of it panics.

## Considered Options

- **One `Block` trait, whose `block_step` panics for a block with no step**:
  then "a block has the block contracts" is false. Also, a `step` on a stack of
  such blocks compiles and panics at run time.
- **A layer stack that is generic over its unit**: the unit is a layer or a
  straight pass and a reversed pass of two layers. The stack needs a new
  public trait for the unit, and the backend hop and the horizon checks must
  go through it. A network still cannot hold a bidirectional stack, and each
  unit of two layers keeps two pre-norms.
- **A private loop that the layer stack and the bidirectional stack share**:
  the fields, the builders and the shapes stay copied. The gradient horizon
  still needs a generic backend hop.
- **The five mixed contracts stay whole, on `CausalBlock`**: these contracts
  check the forward and the step. Then no contract checks the cache traversal
  of a block with no step. But the backend hop of the gradient horizon moves
  that cache.

## Consequences

- A family implements both traits. `BlockConfig` does not change. A caller
  that needs a causal block adds `C::Block: CausalBlock`.
- The H-Net needs `CausalBlock` also for its forward: its router reads the
  previous token, and it decodes with the step.
- Five properties have one contract on each trait: the record round trip, the
  JSON round trip, the cache traversal, the untied stack and the cut. The
  contract on `CausalBlock` adds `_in_the_step` to the name.
- `Layers::forward_rows` serves the forward and the packed forward, and it
  needs only `Block`. `Layers::forward_packed` gives it the packed forward of a
  layer as a function pointer.
