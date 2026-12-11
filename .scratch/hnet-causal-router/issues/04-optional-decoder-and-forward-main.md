# 04: Optional stage decoder, HNet::forward_main and downsampler gradient path

Status: ready-for-agent

Blocked by: `01-paired-routing-mode-and-kept-bs.md`, `03-relax-hnet-forward-to-block.md`

Spec: `../burn-mamba/.scratch/hnet-causal-router/spec.md`

**What to build:** A model author can build an encoder-only H-Net whose stages
omit decoders. `HNet::forward_main` returns the main-stack sequence and its
optional right-padding mask. A configurable downsampler gradient path routes
task gradients to the router without a decoder. `HNet::forward_main` also runs
on a full H-Net with decoders, enabling a training-only auxiliary decoder
skipped at inference.

- [ ] Change `HNetStageShape::decoder` to `Option<NetworkShape>` (keeping a
  convenience constructor for two-stack stages) and enforce at `init` that
  either every stage has a decoder or none does.
- [ ] Omit decoder stacks, decoder norms and residual projections when stages
  have no decoder. Store an empty decoder cache list per stage and omit absent
  decoders from the Muon plan.
- [ ] Add `HNet::forward_main` on the `Block` impl block returning main-stack
  outputs, optional inner right-padding mask, caches and per-stage routing.
  Return a zero-length inner sequence cleanly when a stage keeps zero positions.
- [ ] Panic with a clear message when a caller runs `HNet::forward` or
  `HNet::step` on a decoder-less H-Net.
- [ ] Add serializable `DownsampleGrad` (`None` default, `ScaleKeptSte`,
  `SmoothDownsampled`) on the stage shape, applying `STE(P_k)` scaling or
  chunked EMA smoothing on the downward path before the inner H-Net.
- [ ] Add tests over `RefBlock` and `ForwardOnlyBlock` checking single-stage and
  multi-stage decoder-less `forward_main`, plus `forward_main` on a full H-Net.
  Also check `force_last` on padded batches, zero-chunk skip, mixed-decoder and
  missing-decoder panics, Muon plan coverage, and non-zero router gradients
  under `ScaleKeptSte` and `SmoothDownsampled`.
- [ ] Run `./scripts/check.sh` and record any mutation checks for tests that
  cannot fail first under `## Comments`.

## Context

Ticket 4 of 4 in `burn-stack`. Blocker `01` delivers `End` mode and
`force_last`. Blocker `03` delivers the `Block`-bounded `HNet` impl block where
`forward_main` belongs.

## Constraints

- Keep a convenience constructor on `HNetStageShape` for the common two-stack
  (encoder plus decoder) stage so existing callers stay ergonomic.
- Run `DownsampleGrad` on the downward path before the inner H-Net so every
  stage in a multi-stage encoder-only H-Net receives router gradients.

## References

- Design: `.scratch/hnet-causal-router/research.md` (§4.4, §5.4) and `GLOSSARY.md`
  (**Stage**).
- Module headers: `src/modules/hnet/mod.rs`, `shape.rs`, `smooth.rs`, `cache.rs`.
- Test seams (`docs/agents/testing.md`): `src/modules/hnet/tests.rs` and
  `src/reference/tests/forward_only.rs` over `RefBlock`, using `test_device()`
  and `dtype_tol`.
- Burn autodiff (`docs/burn/autodiff-semantics.md`): §5.2 (Backward and
  gradients), §9.1 (`Param<T>`) and §11 (Traps).
- Verification commands: `cargo test --lib --features examples-common -- --test-threads=1`
  and `./scripts/check.sh`.

