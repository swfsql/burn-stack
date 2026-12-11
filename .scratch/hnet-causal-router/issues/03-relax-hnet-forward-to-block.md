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

## Context

Ticket 3 of 4 in `burn-stack`. Blocker `01` lands first to avoid merge churn in
`src/modules/hnet/mod.rs`. Ticket `04` adds `HNet::forward_main` onto the
relaxed `Block` impl block that this ticket creates.

## References

- ADRs: `docs/adr/0011-a-causal-block-is-a-block-with-a-step.md`,
  `docs/adr/0012-a-bidirectional-stack-is-a-stack-of-blocks.md`,
  `docs/adr/0015-non-local-2d-grouping-stays-separate-from-1d-hnet.md`.
- Existing forward-only harness: `src/reference/tests/forward_only.rs` and
  `src/reference/tests/muon.rs` (`docs/agents/testing.md`).
- Verification commands: `cargo test --lib --features examples-common -- --test-threads=1`
  and `./scripts/check.sh`.

