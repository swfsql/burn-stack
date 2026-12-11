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

- [ ] Add serializable `RouterKind` (`Cosine` default, `Predictor`) to the stage
  shape without changing existing default configs or `Cosine` behavior.
- [ ] Implement the `Predictor` router as a zero-initialized bias-enabled linear
  layer (`d_model` to 1) followed by sigmoid, reading only `x̂_t` at each
  position.
- [ ] Represent the router cache so `Predictor` carries no tensors while
  preserving cache traversal and masked and gathered step row operations.
- [ ] Keep `Predictor` parameters on the fallback optimizer in the Muon plan.
- [ ] Add H-Net `RefBlock` tests for `End` with `Predictor` and mixed
  `Cosine` / `Predictor` stages. Check initial probability 0.5,
  forward-versus-step parity (outputs, caches, `kept_bs` and gradients) in both
  step modes, windowed carry, padding isolation, `force_last`,
  `force_end_on_start` and Muon plan coverage.
- [ ] Run `./scripts/check.sh` and record any mutation checks for tests that
  cannot fail first under `## Comments`.
