# H-Net routing mode pairs chunk edge and kept position

A causal selection router marks either a chunk start or a chunk end. The kept
position pairs with that edge. Keeping the marked position gives zero-position
delay in the step and needs no upsample shift. Keeping the other edge adds a
one-position delay and reduces the inner context at that position.

So the H-Net config selects a single paired routing mode (`Start` or `End`)
rather than two separate enums for the marked edge and the kept side. A separate
boolean option forces a chunk end at the last position of a finite forward, for
a stage with no decoder.

## Considered Options

- **A separate kept-side option (first or last) beside the marked edge.** The
  cross-product invites two delayed pairs by accident, and each delayed pair
  needs extra cache state or an upsample shift for less inner context.
- **Delayed end-marking (reading the previous chunk at the chunk end).** This
  variant lets the inner H-Net overlap with the next outer encoder step. It
  adds one position of latency and gives stale inner context when the decoder
  predicts the first token of the next chunk. If a benchmark justifies it later,
  it can join the enum as an explicit delayed mode.
- **A separate stage type for each mode.** Start-marking and end-marking share
  downsampling, upsampling, smoothing and batched stepping. Two stage types
  duplicate those modules.

## Consequences

- `Start` forces `p_0 = 1.0` on a fresh row and keeps position `t`. `End` forces
  no start, keeps position `t`, and reads slot 0 (`z̄_0`) before the first chunk
  end.
- `chunk.rs`, `smooth.rs` and both `StepMode` paths (`Masked` and `Gathered`)
  work across both zero-delay modes without algorithmic changes.
- Both router forms under `End` (cosine similarity on adjacent positions, or a
  predictor on `x̂_t` alone) share the same paired mode contract.
- Renaming the public boundary mask field on `Routing` to match chunk start and
  chunk end breaks the public API and bumps the minor version.
