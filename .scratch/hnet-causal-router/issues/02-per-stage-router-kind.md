# 02: Per-stage router kind (Cosine and Predictor)

Status: ready-for-agent

Blocked by: `01-paired-routing-mode-and-kept-bs.md`

Spec: `../burn-mamba/.scratch/hnet-causal-router/spec.md`

**What to build:** A model author can select a per-stage router kind on each
H-Net stage. Options are adjacent-position `Cosine` distance (default) and a
single-position `Predictor` (bias-enabled linear layer from `d_model` to 1 plus
sigmoid). The `Predictor` router initializes to probability 0.5 and holds an
empty router cache across cache traversal and both step modes. It leaves its
weights on the fallback optimizer. Isolating `Cosine` inside a router kind enum
leaves room for richer predictor variants later.

- [x] Add serializable `RouterKind` (`Cosine` default, `Predictor`) to the stage
  shape without changing existing default configs or `Cosine` behavior.
- [x] Implement the `Predictor` router as a zero-initialized bias-enabled linear
  layer (`d_model` to 1) followed by sigmoid, reading only `x̂_t` at each
  position.
- [x] Represent the router cache so `Predictor` carries no tensors while
  preserving cache traversal and masked and gathered step row operations.
- [x] Keep `Predictor` parameters on the fallback optimizer in the Muon plan.
- [x] Add H-Net `RefBlock` tests for `End` with `Predictor` and mixed
  `Cosine` / `Predictor` stages. Check initial probability 0.5,
  forward-versus-step parity (outputs, caches, `kept_bs` and gradients) in both
  step modes, windowed carry, padding isolation, `force_last`,
  `force_end_on_start` and Muon plan coverage.
- [x] Run `./scripts/check.sh` and record any mutation checks for tests that
  cannot fail first under `## Comments`.

## Context

Ticket 2 of 4 in `burn-stack`. Blocker `01` delivers `RoutingMode`, `kept_bs`,
`learnable_init_smooth`, `force_last` and `force_end_on_start`.

## Constraints

- Keep `RouterKind::Cosine` as the default so existing configs load and run
  unchanged.
- Zero-initialize both weight and bias of `Predictor` (preserving `require_grad`
  via `Param::map`) so initial probabilities equal 0.5.

## References

- Design: `.scratch/hnet-causal-router/research.md` (§2 R2, §5.4).
- Module headers: `src/modules/hnet/routing.rs`, `cache.rs`, `shape.rs`, `mod.rs`.
- Test seam (`docs/agents/testing.md`): `src/modules/hnet/tests.rs` over
  `RefBlock`, using `test_device()` and `dtype_tol`.
- Burn autodiff (`docs/burn/autodiff-semantics.md`): §9.1 (`Param::map` keeping
  `require_grad`) and §11 (Traps).
- Verification commands: `cargo test --lib --features examples-common -- --test-threads=1`
  and `./scripts/check.sh`.

## Comments

### Mutation result

Three mutations checked the tests that passed on their first run:

- Negating logits in `PredictorRouter::step_prob` failed `predictor_and_mixed_forward_equals_step_unrolled`, `predictor_and_mixed_forward_and_step_have_the_same_gradients` and `predictor_force_end_on_start_matches_prime_then_steps`.
- Coupling batch rows and sequence positions in `PredictorRouter::probs` failed `predictor_reads_only_current_position`, `predictor_and_mixed_forward_equals_step_unrolled`, `predictor_and_mixed_forward_and_step_have_the_same_gradients`, `predictor_and_mixed_forward_splits_into_windows_through_the_cache`, `predictor_and_mixed_padded_rows_match_each_row_alone`, `predictor_force_last_closes_the_last_real_position` and `predictor_force_end_on_start_matches_prime_then_steps`.
- Removing the `RoutingMode::End` guard for `Predictor` in `HNetShape::init`, adding `stages.{s}.router.Predictor.proj.weight` to `HNetShape::muon_plan`, and visiting an extra tensor for `RouterCache::Predictor` in `HNetStageCache::zip_tensors` failed `predictor_in_start_mode_panics`, `muon_plan_keeps_predictor_router_on_fallback` and `predictor_cache_traversal_holds_no_router_tensors`.

