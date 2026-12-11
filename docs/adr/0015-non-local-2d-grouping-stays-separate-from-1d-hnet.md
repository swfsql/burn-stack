# Non-local 2D grouping stays separate from 1-D H-Net

A 1-D H-Net splits a sequence into contiguous chunks with a prefix sum and
selects one kept position for each chunk. It smooths inner outputs with a
causal EMA and steps one token at a time (`CausalBlock`). Multi-dimensional
image H-Nets (such as HiT and Cartesia Fig 15) partition grid positions into
non-contiguous groups through bidirectional pairwise similarity. They pool
across all positions (`P^T H`) and read back through soft attention (`A M(Z)`),
with no EMA and no step.

Non-local 2D grouping therefore lives in a separate `Block`-only module
(ADR-0011) rather than inside the 1-D `HNetStage`. The 1-D `HNet` keeps its
contiguous chunk mechanics and its `CausalBlock` step.

## Considered Options

- **A pluggable chunk-and-dechunk trait inside `HNetStage`.** `HNetStage`,
  `HNetStageCache` and `StepMode` would carry stateless dense pooling paths that
  cannot step and do not use prefix sums or EMA smoothing.
- **Flattening 2D grids in a 1-D order (raster, snake, Hilbert or Z-order) and
  reusing 1-D `HNet`.** Measurements on Cartesia Fig 15 show that at most 20 %
  of multi-cell units form one interval in any tested 1-D order. Also, 52.4 %
  split into multiple 4-connected parts. A 1-D contiguous chunker cannot express
  disjoint regions.

## Consequences

- The 1-D `HNet` stays compact, supports causal stepping and avoids dense `N×N`
  affinity matrices.
- A 2D grouping container needs only `Block`, works with `BidiBlock` and future
  2D blocks, and exposes no `step`, `Cache` or `StepMode`.
- Both containers still share `Layers`, `Block`, `BlockConfig` and `MuonPlan`.
- Note on ADR-0011: ADR-0011 states that `HNet::forward` needs `CausalBlock`.
  Relaxing 1-D `HNet::forward` to `Block` (while keeping `HNet::step` on
  `CausalBlock`) aligns `HNet` with `Layers` and lets bidirectional 1-D models
  run `HNet::forward`.
