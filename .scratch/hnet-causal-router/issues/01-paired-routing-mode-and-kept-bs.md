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

- [x] Bump burn-stack to `0.51.0`, rename `Routing::chunk_boundary_bs` to
  `Routing::kept_bs`, and align headers, comments and source-term mappings with
  the glossary terms chunk start, chunk end and kept position.
- [x] Add serializable `RoutingMode` (`Start` default, `End`) to the stage
  shape so `Start` keeps existing numerical behavior and `End` forces no
  position 0 on fresh rows.
- [x] Add `learnable_init_smooth` (default `false`) to the stage shape, using a
  learnable zero-initialized 1-D vector as fresh-row `z̄_0` and keeping it on the
  fallback optimizer in the Muon plan.
- [x] Add `force_last` (default `false`) to the stage shape so `forward` forces
  `p = 1.0` at the last real (non-padded) position of each non-empty row.
- [x] Add `force_end_on_start` (default `false`) to the vocab shape, checking at
  `init` that `n_start_embeddings > 0` and stage 0 runs in `End` mode, and
  forcing `p = 1.0` at the last start embedding in both `forward_opened` and
  `prime`.
- [x] Add H-Net `RefBlock` tests for `End` mode forward-versus-step parity
  (outputs, caches, `kept_bs` and gradients) across masked and gathered step
  modes. Also check windowed carry, padded rows, zero-chunk skip with zero and
  learnable `z̄_0`, `force_last`, `force_end_on_start` parity, `fractions`,
  `ratio_loss` and Muon plan coverage.
- [x] Run `./scripts/check.sh` and record any mutation checks for tests that
  cannot fail first under `## Comments`.

## Context

This ticket is 1 of 4 in `burn-stack`, followed by `02`, `03` and `04`, then
`../burn-mamba/.scratch/hnet-causal-router/issues/01-adopt-burn-stack-0-51-and-hnet-routing.md`.

## Names that stay

- Fixed-length scan wording in `src/block_contract.rs` ("chunk boundary" between
  fixed scan chunks) stays unchanged. Rename only H-Net's `Routing::chunk_boundary_bs`
  and H-Net docs, tests and `docs/source-terms.md` entries.

## Constraints

- Keep `HNetStage::residual_proj` bias and dtype unchanged so existing `Start`
  checkpoints stay numerically identical.
- Keep `Start` as the default `RoutingMode` and `false` as the default for
  `learnable_init_smooth`, `force_last` and `force_end_on_start`.

## References

- Design and ADRs: `GLOSSARY.md`, `docs/adr/0014-hnet-routing-mode-pairs-edge-and-kept-position.md`,
  `docs/source-terms.md`, `.scratch/hnet-causal-router/research.md` (§2, §5.1–5.4).
- Module headers: `src/modules/hnet/mod.rs`, `routing.rs`, `chunk.rs`,
  `smooth.rs`, `cache.rs`, `shape.rs`, `network.rs`.
- Test seam (`docs/agents/testing.md`): `src/modules/hnet/tests.rs` over
  `RefBlock`, using `test_device()` and `dtype_tol`.
- Burn autodiff (`docs/burn/autodiff-semantics.md`): §9.1 (`Param<T>`,
  `Param::from_tensor` for `init_smooth`) and §11 (Traps).
- Verification commands: `cargo test --lib --features examples-common -- --test-threads=1`
  and `./scripts/check.sh`.

## Comments

### Mutation result

Two mutations checked the tests that passed on their first run:

- Routing `RoutingMode::End` through the `Start` fresh-row force in `Router::probs` failed all nine `End`-mode tests (`end_mode_forces_no_position_zero_and_skips_when_empty`, `end_mode_forward_and_step_have_the_same_gradients`, `end_mode_forward_equals_step_unrolled`, `end_mode_forward_splits_into_windows_through_the_cache`, `end_mode_padded_rows_match_each_row_alone`, `force_end_on_start_matches_prime_then_steps`, `force_last_closes_the_last_real_position_of_each_non_empty_row`, `learnable_init_smooth_end_mode_matches_step_with_chunks`, `learnable_init_smooth_feeds_zero_chunk_skip_and_matches_step`).
- Adding `stages.{s}.init_smooth` to `HNetShape::muon_plan` failed `muon_plan_scopes_each_stack`.

