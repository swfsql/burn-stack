# 03: Relax HNet::forward to Block for bidirectional 1-D stacks

Status: ready-for-agent

Blocked by: `01-paired-routing-mode-and-kept-bs.md`

Spec: `../burn-mamba/.scratch/hnet-causal-router/spec.md`

**What to build:** A model author can run `HNet::forward` and
`HNet::zero_caches` over any `Block` (including a bidirectional block or a
forward-only block) while `HNet::step` remains restricted to `CausalBlock`
(ADR-0015). This aligns H-Net with layer stacks and latent networks without
altering causal step contracts.

- [ ] Split the `HNet` impl blocks so `forward` and `zero_caches` require only
  `E: Block` and `M: Block`, while `step` keeps `E: CausalBlock` and
  `M: CausalBlock`.
- [ ] Add container tests in the forward-only `RefBlock` suite running
  `HNet::forward` over `ForwardOnlyBlock` and over `BidiBlock<RefBlock>` (in
  both `Start` and `End` modes), checking outputs, caches and routing masks.
- [ ] Check Muon plan fit for an H-Net built with bidirectional blocks.
- [ ] Run `./scripts/check.sh` and record any mutation checks for tests that
  cannot fail first under `## Comments`.
