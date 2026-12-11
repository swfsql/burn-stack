# 01: Paired routing mode, kept mask rename, learnable initial smooth and forced chunk ends

Status: ready-for-agent

Blocked by: None (can start immediately)

Spec: `../burn-mamba/.scratch/hnet-causal-router/spec.md`

**What to build:** A model author can run a 1-D H-Net stage in either `Start`
(default, chunk start) or `End` (zero-delay chunk end, ADR-0014) routing mode.
Both modes keep the marked position with zero latency in the step. Under `End`
mode, a fresh row forces no chunk start at position 0 and reads an initial
smooth vector `z̄_0` before the first chunk end.

Each stage can make `z̄_0` a learnable zero-initialized parameter. It can also
force a chunk end at the last real position of each non-empty row in a finite
forward. A vocab network over an H-Net can also force a chunk end on the last
start embedding in `End` mode, with exact parity between `forward_opened` and
`prime` plus `step`. The public routing mask field uses the glossary name
`kept_bs`, and burn-stack bumps to minor version 0.51.0.

- [ ] Bump burn-stack to `0.51.0`, rename `Routing::chunk_boundary_bs` to
  `Routing::kept_bs`, and align headers, comments and source-term mappings with
  the glossary terms chunk start, chunk end and kept position.
- [ ] Add serializable `RoutingMode` (`Start` default, `End`) to the stage
  shape so `Start` keeps existing numerical behavior and `End` forces no
  position 0 on fresh rows.
- [ ] Add `learnable_init_smooth` (default `false`) to the stage shape, using a
  learnable zero-initialized 1-D vector as fresh-row `z̄_0` and keeping it on the
  fallback optimizer in the Muon plan.
- [ ] Add `force_last` (default `false`) to the stage shape so `forward` forces
  `p = 1.0` at the last real (non-padded) position of each non-empty row.
- [ ] Add `force_end_on_start` (default `false`) to the vocab shape, checking at
  `init` that `n_start_embeddings > 0` and stage 0 runs in `End` mode, and
  forcing `p = 1.0` at the last start embedding in both `forward_opened` and
  `prime`.
- [ ] Add H-Net `RefBlock` tests for `End` mode forward-versus-step parity
  (outputs, caches, `kept_bs` and gradients) across masked and gathered step
  modes. Also check windowed carry, padded rows, zero-chunk skip with zero and
  learnable `z̄_0`, `force_last`, `force_end_on_start` parity, `fractions`,
  `ratio_loss` and Muon plan coverage.
- [ ] Run `./scripts/check.sh` and record any mutation checks for tests that
  cannot fail first under `## Comments`.
