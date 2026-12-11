# Handoff: the research note on causal H-Net routers

The note is `.scratch/hnet-causal-router/research.md`. The
`/mattpocock-skills:research` skill started it. A burn-mamba session runs the
agents, one at a time.

## Batches

| Batch | Scope | State |
|---|---|---|
| 1 | LH-Net and the new H-Net, from the local sources | Done: sections 1, 2 and Open questions. |
| 2a | Other published causal router designs, from the web | Done: section 3, Open questions 9–13. |
| 2b | Images | Done: section 4, Open question 1 (partial), Open questions 14–15. |
| 3 | The map onto `src/modules/hnet/` | Done: section 5, Open question 10 (answered), Open question 16. |

## Resume

1. All four batches (1, 2a, 2b, 3) are done in `research.md`.
2. Domain modeling is done: `GLOSSARY.md` adds Chunk start, Chunk end, Group
   and Kept position, and makes Stage's decoder optional. `ADR-0014` and
   `ADR-0015` record the paired routing mode and the 1-D vs 2D separation.
3. Next tickets after this note:
   - Implement the paired `RoutingMode` enum (`Start` / `End`, R1 and R2,
     optional `z̄_0`, optional `force_last`) and rename `chunk_boundary_bs` in
     `src/modules/hnet/`.
   - Build the 1-D image example (`../burn-mamba/examples/mnist-class` or
     `mnist-ae`) and prototype the separate `Block`-only 2D grouping module.

## Inputs for batch 2b

- Fig 15: fetch its data as "Not extracted" in
  `../papers/hnet/cartesia/README.md` says. Put each download in its own new
  directory under `.scratch/hnet-causal-router/downloads/`. Run the five-step
  test of "Images in the posts" in `research.md`.
- The user sees in Fig 15 that a chunk groups pixels in a free 2D shape, not
  in a run of raster order.
- HiT, "Hierarchical Diffusion Transformer for End-to-End Image Generation":
  <https://arxiv.org/abs/2611.22962>, code
  <https://github.com/Nicholas0228/HiT-Released>. It is a diffusion model, so
  its router does not need to be causal.
- nvSubquadratic, "Native Multi-Dimensional Subquadratic Operators via Input
  Dependent Long Convolutions": <https://arxiv.org/abs/2607.19378>, code
  <https://github.com/NVIDIA-BioNeMo/nvSubquadratic>. A side source for a
  native 2D operator (hypothesis (c) of Fig 15).
- The user knows of one more reproduction. It has no code, no paper and no
  post. Do not cite it.
- The gradient path to the router in an H-Net with no dechunk. Options: scale
  each kept vector by its probability, a smoothing on the downsampled side, a
  small auxiliary decoder.
- Two hosts for an image example. The example is a separate ticket after the
  note.
  - `../burn-mamba/examples/mnist-class`: causal, 784 pixels in raster order,
    the class at the last pixel. It is tuned (954 parameters, about 90 %). An
    H-Net on it has no decoder. It needs end selection and a forced end at
    pixel 783.
  - `../burn-mamba/examples/mnist-ae`: bidirectional, a sequence of patches,
    a decoder. It gives the full H-Net shape with a dechunk. It is not tuned.

## Inputs for batch 3

- For each design, give the changes in `src/modules/hnet/routing.rs`,
  `chunk.rs`, `smooth.rs` and `cache.rs`, and in the header of `mod.rs`.
- The user proposes an enum for the kept byte (the first byte or the last
  byte). Batch 1 found that the enum selects a pair: the meaning of the router
  boundary and the kept side. See "The kept byte as an option".
- `GLOSSARY.md` has no term for "chunk end" or "kept byte". Add them later
  through `/mattpocock-skills:domain-modeling`.

## Files

- `scripts/`: the check scripts that the note cites (`CHK1`, `CHK2`, `CHK3`).
- `downloads/`: the Cartesia JS bundles (`cartesia-fig1/`, `cartesia-fig15/`).
- `tmp/hnet-causal-router/` holds the cloned third-party sources (`hit/`,
  `nvsubquadratic/`). Its tag is `tmp/hnet-causal-router.discard`.
- Move an item to `/tmp` only to delete it. A restart of the box clears
  `/tmp`.
