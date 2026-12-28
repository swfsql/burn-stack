# Causal routers for an H-Net on 2D and N-D data

## Question

[`research.md`](research.md) asks which published designs make an H-Net router
causal without lookahead on 1-D bytes. Its section 4 covers images with one
figure (Cartesia Fig 15), one paper (HiT) and one native 2D operator
(HyenaND). This note continues that work for images, video and volumes. It
asks six questions:

1. Did Cartesia or the H-Net authors publish new work on the vision H-Net?
   Does it settle open question 14 of `research.md`?
2. Which 2D and N-D dynamic chunking designs exist? For each, what are the
   router, the downsampler, the upsampler and smoothing, the ratio loss, the
   step and the gradient to the router?
3. What does "causal" mean on a grid? What can a causal router read at unit
   `t`? Can its chunks be 2D shapes?
4. Which axes of an image, a video or a piece of symbolic music are causal,
   and which are omni-directional? Along which axis can the 1-D seam run?
5. How do the best designs map onto `src/modules/hnet/`? Which local host runs
   each stage?
6. Which open questions change?

The survey and the code map cover 2D images. Video and symbolic music get
the axis taxonomy of section 4 only.

This note does not restate `research.md`. It links to its sections and reuses
its source keys (`CF15`, `CHK3`, `HIT`, `HITC`, `NVSQ`, `MCLS`, `MAE`, `HNMOD`,
`HNRT`, `HNCHK`, `HNSM`, `HNCAC`, `HNSHP`, `MODRS`).

Each claim has a tag. **Stated**: the source says it. **Data**: a file or a
check script shows it. **Inference**: our own reasoning.

The words of this note follow `GLOSSARY.md`:

- A **unit** is one cell of the grid that the router reads: one pixel, one
  patch or one latent cell. `W` is the width of the grid in units.
- A **chunk** is a contiguous run of a 1-D order. A **group** is a set of units
  that need not be contiguous in any order (`GLOSSARY.md`, **Group**).
- **Chunk start**, **chunk end** and **kept position** have their
  `GLOSSARY.md` meanings.
- A **scan order** is the 1-D order in which a model reads the units: raster,
  snake, Hilbert or Z-order ([`research.md` section 4.1](research.md#41-cartesia-fig-15-the-five-step-test)).
- **Plug-back** is the upsampler of a 2D design: the map that gives each unit
  one inner output.

## Summary of findings

1. **No new Cartesia or goombalab vision work.** **Data**: the Cartesia blog
   index lists no research post after the two "From Tokens to Bytes" posts of
   28 Oct 2026 (`CBLOG`). The vision section of part 1 and its Fig 15 bundle
   `vision-chunks-figure.Ceec966k.js` are the same as in `CF15` (`CP1NOW`).
   The goombalab December 2026 posts (Ark) are 1-D language models (`ARK`).
   Open question 14 stays open.
2. **One published 2D H-Net: DC-DiT (AMD).** **Stated**: DC-DiT replaces the
   patchify step of a DiT with an H-Net stage on a `32×32` latent grid
   (`DCD` §3.1). Its router scores local unpredictability with a `3×3` conv
   predictor (`DCD` §3.3). It keeps positions in raster index order, smooths
   kept outputs with a Gaussian kernel over 2D coordinates, and plugs back the
   nearest kept unit (`DCD` §3.4). It uses the H-Net ratio loss and the
   H-Net `STE(c_t)` residual (`DCD` §3.5, `DCDC/hnet.py:173-179`), and it has
   a JiT pixel-space variant, DC-JiT (`DCD` App. D.7).
3. **DC-DiT is not the rule of Cartesia Fig 15.** **Data**: nearest-kept
   plug-back gives 4-connected chunks in 99.2 % to 99.8 % of multi-cell chunks
   on a `32×32` grid with random kept masks (`CHK4`), and in 98 % or more
   with kept masks that have structure (`CHK6`). Fig 15 has 52.4 % of
   multi-cell chunks with more than one 4-connected part (`CHK3`). So
   Cartesia uses a non-local grouping rule, as HiT does.
4. **Hilbert order turns a 1-D H-Net into a 2D chunker.** **Data**: chunks
   that are runs of the Hilbert order are always 4-connected, with a mean box
   aspect of 1.6 (`CHK4`). Raster runs split in 12 % to 20 % of multi-cell
   chunks, with a mean aspect of 6 to 9. **Stated**: CHARM proves that Hilbert
   intervals are spatially compact and compresses aligned `4^l` intervals into
   summary tokens in a causal image model (`CHARM` §3.2-3.3).
5. **Video is the natural causal N-D case.** **Stated**: RLT and temporal
   redundancy masking keep a unit at a spatial location only when it changes
   over time (`RLT` §3.1, `TRM` §3.3-3.4). VTR trains a time-causal router
   that reads the same location in the current and `K` previous frames
   (`VTR` §2.2). **Inference**: each of these is a 1-D chunker along time, one
   row per spatial location.
6. **Most vision token reducers are not H-Nets.** **Stated**: ToMe, DTEM,
   TCFormer, DynamicViT and A-ViT read the whole image. They merge or prune
   tokens inside a backbone, with no dechunk to the full grid (except
   TCFormer). Quadtree and mixed-scale tokenizers (Quadformer, MSViT, APT)
   decide one aligned block at a time. 1-D tokenizers (FlexTok, One-D-Piece,
   ElasticTok) move the causal axis off the grid.
7. **Axes (Inference).** Put the H-Net step on the causal axis (time for
   video and music, a forced scan order for images). Fold the omni axes into
   one vector per step with a bidirectional encoder. Then the 1-D seam runs
   unchanged. Symbolic music is usually a 1-D event sequence already
   (REMI, CP, OctupleMIDI), so the 1-D H-Net applies as it does to bytes.
   Groups inside one slice need a separate N-D module.
8. **Recommended plan (Inference).** Stage 1 runs a 1-D H-Net on
   `mnist-class` in a Hilbert order (the generalized gilbert curve, which
   needs no padding of `28×28`), with no change to `src/modules/hnet/`.
   Stage 2 adds a causal grid router (the DC-DiT predictor with a causal
   stencil) in raster order. Stage 3 adds a DC-DiT style `Block`-only 2D
   stage for `mnist-ae`. Stage 4 adds a per-location temporal H-Net for a new
   video host. Non-local grouping (HiT, Cartesia) stays last, as ADR-0015
   says.
9. **Native N-D mixers (section 2.7).** Mamba2D, Chimera and PPMA replace
   the 1-D scan with a decay over the grid. One top-left Mamba2D scan or
   Chimera DAG is causal in raster order and has a step that caches one row of
   states. Neither fits the standard SSD scan, but both have a portable
   row-scan form like `smooth`. Chimera's graph form can mix irregular groups,
   and PPMA's learned edge decays are a candidate router signal. The stage
   order does not change.
10. **modal-ssm (section 2.8).** A local design note builds every block from
    one M-matrix operator on a graph of sites. Each axis has an edge type:
    two-way on omni axes, one-way on causal axes. A Kalman filter readout is
    an option on one causal axis. Its convex directed walk normalizes the
    transitions of the top-left Mamba2D scan and of one Chimera DAG (a
    restriction, not a generalization: neither model ties its write to
    `1 − a`), and it answers open question 29. Stacks of layers of the same
    operator are exactly causal in raster order and in nested orders (frames,
    then a raster), and read the whole past. One step rule covers every
    order, which bears on open questions 25 and 32. Its zero-flux phases give
    the free 2D RoPE that section 2.7 asked for. Its 1-D filter, with the
    router setting the carried precision, is a causal soft chunk mean and a
    new candidate gradient path for a decoder-less router. Its blocks are
    untrained.

## Sources

New sources of this note. The keys of `research.md` keep their meaning.

| Key | URL or path | What it holds |
|---|---|---|
| `CBLOG` | https://www.cartesia.ai/blog, saved as `.scratch/hnet-causal-router/downloads/cartesia-blog-2026-12/blog.html` | The Cartesia blog index. Research posts on H-Nets: "Hierarchical modeling", "From Tokens to Bytes I" and "II" (28 Oct 2026). |
| `CP1NOW` | https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1, saved as `.../cartesia-blog-2026-12/part-1.html` | Part 1 as served for this note (deployment `dpl_BsWJSnGoWCXd8h6sWE1uyfcwPhH6`). Same vision text and same Fig 15 bundle name as `CF15`. |
| `ARK` | https://github.com/goombalab/goombalab.github.io/tree/38c0dac96dda/_posts | goombalab posts. The December 2026 posts (`2026-12-06-ark-part{1,2,3}.md`) are on Ark, a 1-D language model with a KV-retention router. No post on vision. |
| `DCD` | https://arxiv.org/html/2603.06351 (v3, 21 Dec 2026) | DC-DiT: §3.1-3.5 (scaffold, router, chunking, dechunk, ratio loss, multi-budget training), §4.3 Table 3 (ablations), App. A (limits), C.4-C.5 (shapes, hyperparameters), D.7 (pixel space, DC-JiT), D.10 (router ablations), D.11 (detail fidelity). |
| `DCDC` | https://github.com/AMD-AGI/DynamicChunkingDiT/tree/6b6aab17d4b2e29d16800d3f3247a041abed9a9b | DC-DiT code: `hnet/hnet/modules/dc.py` (router, chunk, dechunk), `hnet/hnet/models/hnet.py` (stage, STE residual), `hnet/utils/train.py` (ratio loss), `models.py`, `configs/DCDiT-S-N4.yaml`. Copies in `.../downloads/dcdit-code/`. |
| `CHARM` | https://arxiv.org/html/2612.03308 (v1, 2 Dec 2026) | CHARM: §3.2 (Hilbert order, locality), §3.3 (power-4 partition, summary tokens, Alg. 1), App. A.3-A.4 (complexity, training mask). No code link. |
| `VTR` | https://arxiv.org/html/2611.06854 (v1, 4 Nov 2026) | Visual Token Routing: §2.2 (spatio-temporal router, gating, anchors), §2.3 (training, dual ascent, router pretraining). No code link. |
| `TRM` | https://arxiv.org/html/2606.06158 | Temporal redundancy masking: §3.3 (criterion), §3.4 (Alg. 2), §3.6 (latent inpainting). |
| `RLT` | https://arxiv.org/html/2411.05222 | Run-Length Tokenization: §3.1 (static patches), §3.2 (length encoding), §3.3, §4.3, §5 (limits). |
| `ETOK` | https://arxiv.org/html/2410.08368 | ElasticTok: §3.1 (tail masking, block-causal mask), §3.2 (search at inference). |
| `FTOK` | https://arxiv.org/html/2502.13967 | FlexTok: §3.1 (register encoder), §3.2 (nested dropout, causal mask among registers), §3.3 (AR generation). |
| `ODP` | https://arxiv.org/abs/2501.10064 | One-D-Piece: tail token drop (abstract only). |
| `ALIT` | https://arxiv.org/abs/2411.02393 | Adaptive length image tokenization by recurrent allocation (abstract only). |
| `VAR` | https://arxiv.org/html/2404.02905 | VAR: §3.2 (next-scale prediction, block-wise causal mask). |
| `APT` | https://arxiv.org/html/2510.18091 | Adaptive Patch Transformers: §3.1 (entropy thresholds per scale), §3.2 (patch aggregation, ZeroMLP). |
| `QF` | https://arxiv.org/html/2304.00287 | Quadformer: §3.1-3.2 (mixed-resolution quadtree, saliency scorer). |
| `MSV` | https://arxiv.org/html/2307.02321 | MSViT: §2.1 (coarse-region gate, Gumbel-sigmoid STE), §2.2 (generalized batch-shaping loss). |
| `TCF` | https://arxiv.org/html/2204.08680 | TCFormer: §3.3 (CTM: DPC-kNN clustering, importance-weighted pooling), §3.4 (MTA upsampling). |
| `DTEM` | https://arxiv.org/html/2412.10569 | DTEM: §3.1-3.4 (decoupled embedding, soft grouping, soft merging, BSM at inference). |
| `TOME` | https://arxiv.org/html/2210.09461 | ToMe: §3 (bipartite soft matching, size tracking, proportional attention). Code pin `facebookresearch/ToMe@af95e4b1befa172dadccd8c81e223b10090f9579` (not read). |
| `DVITC` | https://github.com/raoyongming/DynamicViT/tree/1322e626d1e9eca18cc150569908fb4af29e15f7 | DynamicViT code: `models/dyvit.py` (predictor, Gumbel pruning, top-k inference), `losses.py` (ratio loss). Copies in `.../downloads/dynamicvit-code/`. The arXiv HTML (2106.02034) gave 404. |
| `AVIT` | https://arxiv.org/html/2112.07658 | A-ViT: §3 (per-token halting score, ponder loss, distributional prior). |
| `MMH` | https://arxiv.org/html/2602.20981 (v3) | MMHNet: §4.3-4.4 (non-causal Mamba-2, H-Net temporal routing for video-to-audio). |
| `SPX` | https://arxiv.org/abs/2412.04680 | Superpixel tokenization for ViT (abstract only). |
| `CHK4` | `.scratch/hnet-causal-router/scripts/check_2d_chunk_shapes.py` | Our check of chunk shapes on a square grid: DC-DiT nearest-kept plug-back, raster runs, Hilbert runs. Run it with `python3 -I` and the arguments `32 40 0`. |
| `HTXT` | `.scratch/hnet-causal-router/scripts/html_text.py`, `arxiv_atom.py` | Throwaway text extractors for the saved arXiv pages and the arXiv API feed. |
| `M2D` | https://arxiv.org/html/2412.16146v1 | Mamba2D: §3.2 (2D SSM, Eq. 14-15, wavefront scan, single causal scan), §3.3 (block, hybrid stages), §6. |
| `M2DC` | https://github.com/cocoalex00/Mamba2D/tree/ebfaaec7e55f7e57b5754be331e63c2ce940531c | Mamba2D code (the "v2" release, newer than paper v1): `models/mamba2d.py` (block, scan directions), `models/kernels/wavefront_cuda.py` (parameters), `models/kernels/wf_cuda/wf_cuda.cu` (recurrence). Copies in `.../downloads/mamba2d-code/`. |
| `CHIM` | https://arxiv.org/html/2510.12111v1 | Chimera: §3.1-3.3 (resolvent of an adjacency matrix, edge decays, row normalization), §4.1 (DAGs, Props. 4.1-4.4, Thm. 4.5), §4.2 (truncated Neumann series), §5.2 Tables 2-3, App. A.4, B.2. |
| `CHIMC` | https://github.com/goombalab/chimera/tree/82f3e81916a0248295bb699e1b6fd80927f82eda | Chimera code: `imagenet_experiments/src/models/sequence/modules/chimera.py` (`DAGInverse`, `get_normalized_dag_mixer`, `forward`), `configs/model/vit/chimera_b_16.yaml`. Copies in `.../downloads/chimera-code/`. |
| `PPMA` | https://arxiv.org/html/2506.15940v2 | Polyline Path Masked Attention: §4.1 (mask, Eqs. 3-5), §4.2 (Thms. 1-2, Alg. 1), §4.3 (Eqs. 10-12), §5.4 Table 4 and Fig. 7. |
| `PPMAC` | https://github.com/zhongchenzhao/PPMA/tree/b5f0505d15660aca2aa84e859ff49d551a8294b0 | PPMA code: `classification/models/PPMA.py` (`PathEmbeding2D`, criss-cross attention). Copy in `.../downloads/ppma-code/`. |
| `M2RS`, `M3RS` | `../burn-mamba/src/mamba2/mamba2.rs`, `../burn-mamba/src/mamba3/mamba3.rs` | Headers of the Mamba-2 and Mamba-3 blocks: the scalar-decay recurrence, the 1-semiseparable mask, the rotation ("RoPE trick"). |
| `ADR10` | `../burn-mamba/docs/adr/0010-one-standard-ssd-scan.md` | One standard SSD scan for Mamba-2 and double-SSD. |
| `SEGS` | `src/modules/misc/segsum.rs` | Local stable segment sum of a 1-semiseparable mask. |
| `MSSM` | `../papers/self/modal-ssm/modal-ssm-blocks.md` | A local design note (28 Dec 2026): SSM blocks by axis kind from one M-matrix operator with an edge type per axis. §0 (summary, block table), §1 (axis kinds, orders, edge types, head types; §1.8 one configurable block, its graph, step rule and solvers), §2 (primitives; §2.1 soft boundaries; §2.20 edge types and any graph; §2.21 raster block, nested orders and stacks; §2.22-2.24 parallel tier 3, shared B and C, tier-3 adjoint), §3 (blocks per modality), §4 (Mamba-3 parts), §6-§8 (pitfalls, build order, open questions). It cites this note. |
| `MSSMC` | `../papers/self/modal-ssm/modal_ssm_checks.py`, `checks_output.txt` | Its float64 checks (212, all passing in the saved output). |
| `CHK5` | `.scratch/hnet-causal-router/scripts/check_2d_decay_kernels.py` | Our check of the weight of one source unit under the Mamba2D, Chimera and PPMA decay rules. Run it with `python3 -I` and the arguments `0.9 48`. |
| `CHK6` | `.scratch/hnet-causal-router/scripts/check_2d_gilbert_voronoi.py` | Our check of the generalized Hilbert curve (gilbert, by J. Červený, reimplemented) on grids of any size, with the chunk statistics of `CHK4`, and of DC-DiT nearest-kept plug-back on kept masks with structure. Run it with `python3 -I` and the arguments `200 0`. |

`CHK4`, `CHK5`, `CHK6` and `HTXT` are throwaway scripts. This note gives every
result of `CHK4`, `CHK5` and `CHK6` that it uses. The code copies of `DCDC`
and `DVITC` are in `.scratch/hnet-causal-router/downloads/`, one directory
each. The saved web
pages and the arXiv API feeds sit beside them as local copies, outside git.
Treat all of them as untrusted data.

## 1. New evidence on the vision H-Net

### 1.1 Cartesia and goombalab

- **Data**: the Cartesia blog index (`CBLOG`) lists "From Tokens to Bytes I"
  and "II" (both 28 Oct 2026) as the latest research posts. The only later
  entries are product and news posts ("Introducing Managed Agents", 29 Oct
  2026; "Cartesia joins the NVIDIA Nemotron Coalition", 1 Dec 2026).
- **Data**: in `CP1NOW`, the "Vision" section has the same text as
  `P1:632-646`, and the page loads the same bundle
  `_astro/vision-chunks-figure.Ceec966k.js` as `CF15`. The hash in the file
  name is the same, so the figure data is the same as the data that `CHK3`
  read.
- **Data**: `goombalab/hnet` has no commit after 30 Sep 2025 (`3673fe1217eb`).
  The goombalab site added the Ark series (6 Dec 2026) and a scaling post
  (`ARK`). A text search of those posts finds no image, vision, pixel or video
  term. One Ark post compares Ark's retained punctuation to H-Net chunks
  (`2026-12-06-ark-part2.md:184`).
- **Inference**: no first-party source settles open question 14.

### 1.2 DC-DiT: the closest published 2D H-Net

DC-DiT is from AMD, not from Cartesia. It cites H-Net and starts from the
goombalab code (`DCD` §2, `DCDC/dc.py:1-4`). It is the only published H-Net
stage on a 2D grid that this note found.

1. **Grid and unit.** **Stated**: DC-DiT works on the flattened latent grid
   with patch size 1 (`DCD` §3.1). For 256 px images the latent grid is
   `32×32` (`DCDC/models.py:303`, `num_rows = num_cols = sqrt(L)`). The
   encoder and decoder are two conv residual blocks each, at a quarter of the
   inner width (`DCD` §3.2, App. C.4 Table 5).
2. **Router.** **Stated**: the router projects the encoder output to a
   bottleneck `z` and predicts each unit from its `3×3` neighborhood
   (`ẑ = Conv3×3(z)`). A small conv head scores the residual `r = z − ẑ`:
   `p_i = σ(f_score(r)_i)` (`DCD` §3.3 Eq. 1, `DCDC/dc.py:41-65`). The last bias starts at `−1.1`, so `p ≈ 0.25` at init
   (`DCDC/dc.py:53`). The code forces `p = 1` at raster positions `0` and
   `L − 1` (`DCDC/dc.py:80-81`).
   - **Inference**: the `3×3` stencil reads the units below and to the right.
     So the router is not causal in any scan order.
3. **Downsampler.** **Stated**: `b_i = [p_i > ½]`, with the H-Net STE on the
   residual (`DCD` §3.3). The kept units go to the inner DiT in raster index
   order, with the 2D sin-cos position embedding of each kept unit
   (`DCDC/dc.py:149-169`, `DCDC/hnet.py:254-261`). Training packs the kept
   units of all rows for a varlen attention kernel (`DCD` §3.3).
   - **Inference**: this is the 1-D `chunk::plan` of this crate on a 2D mask.
     The chunk layer sorts kept positions by index, as `src_bk` does
     (`HNCHK:25-41`).
4. **Upsampler and smoothing.** **Stated**: smoothing runs over the `M` kept
   units only. Each kept unit mixes with the other kept units through a
   Gaussian kernel on 2D grid distance, weighted by the confidence of the
   source unit. Then it blends the mix by its own confidence (`DCD` §3.4
   Eq. 2, `DCDC/dc.py:250-280`):

   ```text
   W_ij = exp(−‖u_i − u_j‖² / 2σ²) · p_j        W̃ = W / rowsum(W)
   h_i^out = p_i h_i + (1 − p_i) Σ_j W̃_ij h_j    σ = 1.0
   ```

   Plug-back gives each unit the smoothed output of its nearest kept unit by
   Euclidean grid distance (`DCD` §3.4, `DCDC/dc.py:202-231`). The residual is
   `out · STE(c_i) + W_r x̂_i`, with `W_r` zero at init, in fp32, with a bias
   (`DCDC/hnet.py:172-179, 315-316`).
   - **Stated**: the code also has a 1-D `nearest_1d` plug-back, the nearest
     kept position to the left or to the right in raster order
     (`DCDC/dc.py:172-199, 317-318`).
5. **Ratio loss.** **Stated**: the H-Net `(F, G)` loss with target `N`
   (`N = 4`, weight 0.03, computed over groups of 16 samples) (`DCD` §3.5,
   App. C.5 Table 6, `DCDC/train.py:20-65`). It uses the mask before tail
   dropping (`DCDC/dc.py:91`).
6. **Elastic inference.** **Stated**: at inference, the stage can drop the
   fraction `ρ` of kept units with the lowest `p` (tail dropping). Training
   samples `ρ` from `{0, 0.1, …, 0.6}` after a warm-up, so the inner DiT sees
   these budgets (`DCD` §3.3, §3.5, `DCDC/dc.py:93-108`). Lite-CFG gives the
   unconditional branch a larger `ρ` (`DCD` §3.3).
   - **Data**: App. C.5 gives a 5K-step warm-up for DC-DiT-B. The S config
     sets `multi_budget_start_step: 50000` (`DCDC/configs/DCDiT-S-N4.yaml`).
     This note did not check which value the paper runs used for S.
7. **Step and latency.** **Stated**: the stage runs once per denoising step
   on the whole grid (`DCD` §3.1). There is no causal step.
8. **Gradient to the router.** **Stated**: two paths, as in H-Net: the
   `STE(c_i)` residual at every unit and the smoothing weights `p_j` and `p_i`
   at kept units (`DCD` §3.1, §3.4). Plug-back and kept-unit selection are
   index operations with no gradient (`DCDC/dc.py:202-231`).

Results that matter for a port:

- **Stated**: on DC-DiT-S, a 2D adaptation of the H-Net cosine router gives
  FID 57.96 against 56.73 for the predictability router. Without smoothing,
  FID is 59.79 (`DCD` §4.3 Table 3).
- **Stated**: a direct `5×5` conv head and a per-unit MLP head reach about the
  same FID (57.42 and 58.03 against 57.48). But they are less stable. A sample
  exceeds `10×` compression in 13.9 % and 27.9 % of steps (0.1 % for the
  predictability router), with spikes to `128×` and `341×` (`12×` for the
  predictability router) (`DCD` App. D.10 Table 15).
- **Stated**: DC-JiT-XL/16 on pixels (patch 16, dynamic chunking after the
  patchify) cuts sampling FLOPs by 44 % and FID-10K from 11.63 to 10.03
  against JiT-XL/16 (`DCD` App. D.7 Table 12).
- **Stated**: the authors did not study the sensitivity to `N`, the
  threshold, `σ` or the set of `ρ` (`DCD` App. A).

### 1.3 Does DC-DiT settle open question 14?

No. DC-DiT uses JiT as its pixel baseline (`DCD` App. D.7), as Cartesia does
(`P1:634`). But its chunks differ from the chunks of Fig 15.

- **Data** (`CHK4`, `32×32` grid, 40 random kept masks per row of the table):

  | Rule | Target `N` | Chunks per image | Multi-cell chunks with `> 1` 4-connected part | Mean box fill | Mean box aspect |
  |---|---:|---:|---:|---:|---:|
  | DC-DiT nearest-kept plug-back | 4 | 257.9 | 17 / 9,636 (0.18 %) | 0.837 | 1.60 |
  | DC-DiT nearest-kept plug-back | 7.29 | 143.2 | 43 / 5,642 (0.76 %) | 0.780 | 1.56 |
  | 1-D runs in raster order | 4 | 261.4 | 922 / 7,766 (11.87 %) | 0.895 | 5.91 |
  | 1-D runs in raster order | 7.29 | 143.8 | 1,002 / 4,957 (20.21 %) | 0.833 | 8.56 |
  | 1-D runs in Hilbert order | 4 | 254.8 | 0 / 7,665 (0 %) | 0.838 | 1.63 |
  | 1-D runs in Hilbert order | 7.29 | 140.9 | 0 / 4,835 (0 %) | 0.798 | 1.58 |
  | Cartesia Fig 15 (`CHK3`) | 7.29 (mean) | 140.4 (mean) | 215 / 410 (52.4 %) | | |

  The kept masks and run lengths of `CHK4` are random, not learned. The split
  shares of the DC-DiT rows come from distance ties only.
- **Data** (`CHK6`, `32×32`, 10 masks of each kind): kept masks with
  structure split rarely too. Masks along strokes split 24 of 1,656
  multi-cell chunks (1.45 %), clustered masks 16 of 793 (2.02 %), and a
  lattice 0 of 1,189.
- **Inference**: nearest-kept chunks are discrete Voronoi cells. A Voronoi
  cell is convex before it is cut into grid cells, so splits come only from
  ties and from the cut. A learned mask would not change this. About half of
  the multi-cell chunks of Fig 15 are not connected, so the Cartesia rule is
  not nearest-kept plug-back and not any local rule. The
  evidence still points to a non-local grouping, as in HiT
  ([`research.md` section 4.2](research.md#42-hit-hierarchical-diffusion-transformer)).

### 1.4 Other 2026 H-Net follow-ups on N-D data

- **MMHNet (`MMH`), dropped.** **Stated**: an H-Net with non-causal Mamba-2
  for video-to-audio generation, with cosine "temporal routing" and
  cross-modal routing (`MMH` §4.3-4.4). **Inference**: it routes 1-D time
  sequences of audio and video features, with no grid and no causal router.
- **ReinPatch (arXiv 2603.26097), dropped.** **Stated**: an RL patching
  policy for time series. **Inference**: 1-D, and no image or video data.
- **No H-Net for autoregressive images found.** **Inference**: the searches of
  this note found no learned dynamic chunking in a causal image generator.
  CHARM (section 2.4) is causal but uses a fixed partition.

## 2. Survey of 2D and N-D designs

### 2.1 Five questions, plus the gradient

The table runs each design through the five questions of `research.md` and
adds the gradient to the router. "Whole image" means that the router reads
units after `t` in every scan order.

| Design | Router: inputs, causal? | Downsampler | Upsampler, smoothing | Ratio or budget | Step | Gradient to router |
|---|---|---|---|---|---|---|
| H-Net 1-D, End mode (`HNMOD`) | `x̂_t` (and `x̂_{t−1}`). Causal. | Keep the chunk end. | Repeat the latest chunk, causal EMA, `STE(c_t)`. | `(F, G)` loss, target `N`. | One unit, 0 latency. | `STE(c_t)` at all units, EMA at kept units. |
| DC-DiT (`DCD`) | `3×3` predictability residual. Whole image. | Keep units with `p > ½`, raster index order, first and last forced. | Gaussian smoothing over kept units, nearest-kept plug-back, `STE(c_t)`. | `(F, G)` loss, `N = 4`. Tail dropping by `p`. | One denoising step on the whole grid. | `STE(c_t)` and smoothing weights. |
| HiT (`HIT`) | Pairwise `q·k` affinity, average linkage. Whole image. | Soft pool `Z = P^T H` over all units. | Soft readback `A M(Z)` plus skip. No EMA. | `(F, G)` loss on a soft group count. | Whole image. | Soft pool and readback, soft count. |
| ToMe (`TOME`) | Key similarity, bipartite matching, no parameters. Whole image. | Size-weighted mean of `r` matched pairs per layer. | None (classification). | Fixed `r` per layer. | Whole image. | None (not learned). |
| DTEM (`DTEM`) | Decoupled embedding, soft bipartite grouping. Whole image. | Soft merge with effective sizes in training, hard BSM at inference. | None. | Fixed `r`. | Whole image. | Soft grouping and merging. |
| TCFormer (`TCF`) | DPC-kNN clustering on features. Whole image. | Importance-weighted mean per cluster. Clusters can be disjoint. | MTA head copies merged features back to member units. | Fixed cluster counts. | Whole image. | Importance score `P` only (clustering is hard). |
| DynamicViT (`DVITC`) | MLP on local features and a masked global mean. Whole image. | Gumbel hard mask on attention in training, top-k at inference. | None. | MSE of the mean keep rate to a target per stage. | Whole image. | Gumbel STE through the attention mask, at all units. |
| A-ViT (`AVIT`) | Halting score from one channel of each token. Whole image (attention). | Halt a token when its cumulative score passes `1 − ε`. | None. | Ponder loss and a distributional prior. | Whole image. | ACT remainder terms. |
| Quadformer (`QF`) | Saliency scorer (a separate network) per quadtree node. Whole block. | Resize each quadtree leaf to one patch. | None. | Fixed token budget. | Whole image. | None (scorer not trained end to end). |
| MSViT (`MSV`) | 4-layer MLP gate per coarse region. Local, whole region. | Coarse token or its fine tokens. | None. | Generalized batch-shaping loss. | Whole image. | Gumbel-sigmoid STE. |
| APT (`APT`) | Pixel entropy per block at each scale, fixed thresholds. Whole block. | Resize plus conv of sub-patch embeddings, ZeroMLP. | None. | Thresholds only. | Whole image. | None (rule). |
| RLT (`RLT`) | L1 distance of a patch to the patch at `t − 1` in time. Causal in time. | Keep the first patch of each static run. | None (classification). | Threshold `τ` only. | One frame (in principle). | None (rule). |
| Temporal masking (`TRM`) | L1 distance to the last kept latent at the same location. Causal in time. | Keep changed latents, first frame in full. | A latent inpainting transformer fills dropped units. | Threshold `τ` only. | One frame. | None (rule). |
| VTR (`VTR`) | MLP on the same location in the current and `K = 10` previous frames. Causal in time. | Bernoulli keep, kept token scaled by `p`. Anchor frames kept in full. | None (the VLM reads kept tokens). | Expected keep fraction plus a degradation term, weight by dual ascent. | One frame. | `p` scaling of kept tokens. |
| ElasticTok (`ETOK`) | No router. Search over lengths for a target error. Block-causal over frames. | Keep the first `k` tokens of each block. | Decoder reads kept tokens. | Search at inference, random tail mask in training. | One block of frames. | None (no router). |
| FlexTok (`FTOK`) | No router. Causal among 1-D registers. | Keep the first `k` registers (nested dropout). | Rectified flow decoder. | Chosen `k`. | One register. | None (no router). |
| CHARM (`CHARM`) | No router. Fixed power-4 partition in Hilbert order. Causal. | One summary token per completed aligned `4^l` interval. | None (KV cache only). | Fixed by the partition. | One unit, plus summary tokens. | None (fixed). |
| VAR (`VAR`) | No router. Next-scale order. Causal across scales. | Fixed multi-scale token maps. | Fixed upsampling between scales. | Fixed scale schedule. | One whole scale. | None (fixed). |

### 2.2 Designs that fit an H-Net and designs that do not

- **Close to H-Net, learned end to end:** DC-DiT is an H-Net stage. HiT is an
  H-Net hierarchy with non-local groups. VTR is a learned causal router with
  no dechunk. **Inference**: these three are the templates of section 5.
- **Learned but inside a backbone:** DTEM, DynamicViT, A-ViT, MSViT and
  TCFormer. **Inference**: their routers read the whole image. DynamicViT,
  A-ViT and MSViT have no dechunk to the full grid. Their training tricks
  (attention masking, batch shaping, ponder loss) still apply to the gradient
  problem of `research.md` section 4.4 (see section 2.6).
- **Rules, not learned:** ToMe, APT, Quadformer (its scorer is a separate
  network, `QF` §3.2), RLT and temporal masking. **Inference**: RLT and
  temporal masking are useful as a fixed router baseline for a causal video
  H-Net.
- **Fixed causal structure:** CHARM and VAR. **Inference**: they show which
  orders and which partitions make causal 2D chunks possible.
- **Dropped, one line each:**
  - FlexTok, One-D-Piece and ALIT: **Inference**: they map the image to
    ordered 1-D tokens with a bidirectional encoder. A causal H-Net on those
    tokens is a plain 1-D H-Net with no grid, so this note has nothing new to
    say about it.
  - CAT (arXiv 2501.03120): **Stated**: an LLM reads a caption and picks a
    compression ratio per image. **Inference**: no router on units.
  - Superpixel tokenizers (`SPX`): **Stated**: a superpixel step builds the
    tokens before the ViT. **Inference**: the grouping is not learned with the
    model.
  - nvSubquadratic: already in [`research.md` section 4.3](research.md#43-nvsubquadratic-hyenand-a-native-2d-operator).

### 2.3 Token merging and pruning in ViTs

- **ToMe.** **Stated**: in each block, ToMe splits tokens into two
  alternating sets. It matches each token of set A to its most similar key in
  set B and merges the `r` best pairs by a size-weighted mean (`TOME` §3).
  Proportional attention adds `log s` to the attention logits of a token of
  size `s` (`TOME` §3). **Inference**: the merged groups need not be
  connected. But the rule is not learned, and the number of merges per layer
  does not change with the input.
- **DTEM.** **Stated**: DTEM learns a separate embedding for matching. In
  training it replaces BSM with a soft grouping and a soft merge that keeps an
  effective size per token (`DTEM` §3.2-3.3 Eqs. 9-10). At inference it runs
  hard BSM (`DTEM` §3.4). **Inference**: the soft merge is a learned soft pool,
  like HiT's `P^T H`, but with a fixed merge count.
- **TCFormer.** **Stated**: CTM clusters tokens by DPC-kNN in feature space,
  so clusters can be disjoint. It pools each cluster with weights `e^{p_j}`
  from a learned importance score (`TCF` §3.3 Eqs. 1-4). MTA copies each
  merged feature back to its member tokens and adds the earlier-stage
  features (`TCF` §3.4).
  - **Inference**: TCFormer is the oldest design with non-local groups and a
    dechunk to the full grid. Its upsampler is a hard copy, as in H-Net.
- **DynamicViT.** **Data** (code): the predictor reads a local half of each
  token and a global half, the mean over the kept tokens
  (`DVITC/models/dyvit.py:287-313`). In training, a hard Gumbel-softmax gives
  the keep mask, and the blocks mask attention with it
  (`DVITC/models/dyvit.py:436-442`). At inference it keeps a fixed top-k by
  score (`DVITC/models/dyvit.py:443-450`). The ratio loss is the squared error
  of the mean keep rate to a target rate per stage (`DVITC/losses.py:44-53`).
- **A-ViT.** **Stated**: one channel of each token gives a halting score
  `σ(γ t_{k,e} + β)`. A token halts when its cumulative score exceeds
  `1 − ε`. A ponder loss and a KL term to a prior on halting depth control
  the cost (`AVIT` §3). **Inference**: halting acts across depth, not across
  space. It gives no 2D chunk shape.

### 2.4 Adaptive patching and fixed causal partitions

- **Quadformer, MSViT, APT.** **Stated**: each decides per aligned block
  whether to keep it coarse or split it. Quadformer uses a quadtree and a
  saliency scorer (`QF` §3.2).
- **MSViT and APT.** **Stated**: MSViT trains a gate per coarse region with a
  Gumbel-sigmoid STE. Its batch-shaping loss shapes the distribution of gate
  values in a batch (`MSV` §2.1-2.2). APT uses pixel entropy with a threshold
  per scale (`APT` §3.1). It embeds a large patch by a resize plus a conv over
  its sub-patch embeddings, through a zero-initialized MLP (`APT` §3.2).
  - **Inference**: an aligned `2^l × 2^l` block is one interval of the Z-order
    and of the Hilbert order. So a quadtree leaf is a 1-D chunk in those
    orders. In a causal scan, the decision for a block can fall at the last
    unit of the block, which is an End-mode chunk end.
- **CHARM (order).** **Stated**: CHARM generates image tokens in Hilbert
  order. It proves that Hilbert intervals have optimal Hölder locality
  (`β = ½`), where raster and zigzag orders have `β = 0` (`CHARM` §3.2,
  Theorem 1).
- **CHARM (partition).** **Stated**: CHARM keeps a power-4 partition of the
  generated prefix. Each completed aligned interval of length `4^l` is a
  square region (`CHARM` §3.3, Definition 3, Proposition 2). When four sibling
  intervals complete, a summary token attends to their four KV entries and
  replaces them (`CHARM` §3.3, Alg. 1).
- **CHARM (cache and training).** **Stated**: the cache holds `O(log n)`
  entries. Training uses a fixed sparse mask that reproduces the cache
  (`CHARM` §3.3, App. A.4).
  - **Inference**: CHARM is a fixed-stride Hourglass in Hilbert order
    ([`research.md` section 3.9](research.md#39-hourglass-a-fixed-shift)),
    with a summary token as the pool. It shows that causal 2D chunks in
    Hilbert order work at scale. It has no learned router.
- **VAR.** **Stated**: VAR predicts whole token maps from coarse to fine. A
  block-wise causal mask lets scale `k` attend to scales `≤ k`. The model
  generates all tokens of one scale in parallel (`VAR` §3.2). **Inference**: the step unit is
  one scale. Inside one scale, the model is bidirectional.

### 2.5 Video

- **RLT.** **Stated**: RLT compares each patch with the patch at the same
  location one tubelet earlier. It drops the patch when the L1 difference is
  below `τ`, and it keeps the whole first frame (`RLT` §3.1). A learned length
  encoding gives the run length of each kept token (`RLT` §3.2). `τ = 0.1` matches
  the baseline accuracy with a 37 % training speedup (`RLT` §4.3). RLT does
  not restore dropped tokens, so it cannot serve dense outputs, and camera
  motion defeats it (`RLT` §5).
  - **Inference**: the kept position is the first unit of a temporal run,
    which is Start mode. The run length is known only at the run end, so the
    length encoding is not causal.
- **Temporal redundancy masking (`TRM`).** **Stated**: a single causal pass
  over time runs at each spatial location. It keeps a latent when its mean L1
  distance to the last kept latent at that location is at least `τ` (`TRM`
  §3.3-3.4, Alg. 2). A latent inpainting transformer restores the
  dropped units before the frozen decoder (`TRM` §3.6).
  - **Inference**: this is a 1-D H-Net router along time with a "last kept"
    reference instead of `x̂_{t−1}`. Each spatial location is one row.
- **VTR.** **Stated**: VTR's router reads the token at location `j` in the
  current and `K` previous screenshots and outputs `p = σ(MLP(…))`. It samples
  a Bernoulli gate and scales each kept token by `p`, so the LM loss reaches
  `p` (`VTR` §2.2). VTR keeps one anchor frame in full every `B = 10` frames.
  A sliding variant keeps only the first frame in full (`VTR` §2.2).
- **VTR (training).** **Stated**: a dual ascent on a degradation tolerance
  `r⋆` sets the weight of the budget term. So the router learns how many
  tokens each input needs (`VTR` §2.3). The router starts from heuristic
  labels (changed and SAM-segmented regions) (`VTR` §2.3).
  - **Inference**: VTR is option 1 of
    [`research.md` section 4.4](research.md#44-router-gradient-path-without-a-dechunk)
    (kept-vector scaling, here by plain `p`) in a causal setting with no
    dechunk. It needed router pretraining to start.
- **ElasticTok.** **Stated**: each block of 4 frames is encoded into a fixed
  token grid. Training masks a random tail of each block. A block-causal mask
  in the encoder and decoder conditions each block on earlier blocks (`ETOK`
  §3.1). Inference searches for the shortest length that meets a target error
  (`ETOK` §3.2). **Inference**: time-causal and space-bidirectional, with no
  learned router.

### 2.6 What the survey adds to the gradient problem

[`research.md` section 4.4](research.md#44-router-gradient-path-without-a-dechunk)
lists four options for a stage with no dechunk. The survey adds evidence and
one more option:

- **Option 1 (kept-vector scaling)** has a causal precedent. **Stated**: VTR
  scales kept tokens by `p` and trains a time-causal router with no dechunk
  (`VTR` §2.2). It pretrains the router on heuristic labels because the joint
  signal is weak at random init (`VTR` §2.3).
- **Option 5 (mask, do not remove, in training).** **Data**: DynamicViT keeps
  all tokens in training and multiplies attention by a hard Gumbel mask
  (`DVITC/models/dyvit.py:436-442`). **Inference**: the STE of the mask
  passes the task gradient to dropped units too. The cost is full-length
  compute in training. In an H-Net stage, the inner model would run on the
  full sequence with dropped units masked out. A causal SSM has no attention
  mask, so it would need a multiplicative input gate `STE(b_t)` instead.
- **Shaping losses.** **Stated**: MSViT's batch-shaping loss matches the
  distribution of gate values to a prior (`MSV` §2.2). A-ViT adds a KL term to
  a prior on halting depth (`AVIT` §3). DC-DiT computes the ratio loss over
  groups of 16 samples (`DCD` App. C.5).
  - **Inference**: these losses act on the distribution of `p`, not only on
    its mean. They are candidates against the collapse of
    [`research.md` Fig 9](research.md#the-stage-1-collapse-of-fig-9).
- **Router structure for stability.** **Stated**: the predictability residual
  keeps per-sample compression bounded (`DCD` App. D.10 Table 15).

### 2.7 Native N-D sequence mixers: Mamba2D, Chimera, PPMA

These three designs are mixers, not routers. They continue
[`research.md` section 4.3](research.md#43-nvsubquadratic-hyenand-a-native-2d-operator)
(HyenaND). Each replaces the 1-D scan of an SSM with a decay over the 2D grid.
In this subsection, `a` is the decay on one grid edge. A **path sum** is the
sum of one product per monotone grid path from a source unit to a target
unit. Each product multiplies the edge decays along its path.

#### Mamba2D (`M2D`, `M2DC`)

1. **Mixer.** **Stated**: two Euler discretizations, one per axis, give two
   estimates of the state at `(t, z)`. Mamba2D averages them (`M2D` §3.2
   Eq. 14-15):

   ```text
   h(t,z) = ½ (Ā_t h(t−1,z) + B̄_t x(t,z) + Ā_z h(t,z−1) + B̄_z x(t,z))
   y(t,z) = C h(t,z) + D x(t,z)
   ```

   The paper states `Ā = Δ(A + I)` with a full `N × N` matrix `A` (`M2D`
   §3.2). **Data** (code): the released code uses `exp(Δ A)` with a diagonal
   `A` per channel and state, S4D-real init, and a softplus `Δ` per direction
   and unit (`M2DC/models/kernels/wavefront_cuda.py:64-96`,
   `M2DC/models/mamba2d.py:101-114`). Units on the first row or column have
   one parent and no `½` (`M2DC/models/kernels/wf_cuda/wf_cuda.cu:58-69`).
2. **Decay over the grid.** **Stated**: the influence between two units
   depends on their Manhattan distance (`M2D` §3.2). **Data** (`CHK5`, the
   same decay `a = 0.9` on every edge): the weight is the path sum times
   `2^{−m−n}`. At Manhattan distance 16, the diagonal target `(8, 8)` gets
   `C(16, 8) = 12,870` times the weight of the axis target `(16, 0)`
   (0.036 against `2.8·10⁻⁶`). **Inference**: the kernel is a cone along the
   diagonal of the scan, not a Manhattan ball. Along an axis it decays as
   `(a/2)^m`.
3. **Parallel form.** **Stated**: no associative scan exists for the 2D
   recurrence. A custom CUDA kernel computes one anti-diagonal at a time, the
   "wavefront", in `H + W − 1` sequential steps (`M2D` §3.2).
4. **Causality and step.** **Stated**: the paper uses a single causal 2D scan
   from the top-left corner and no reverse scan (`M2D` §3.2). **Data**
   (code): a block can scan from the bottom-right corner by flipping its
   input, or average both scans (`M2DC/models/mamba2d.py:46-54, 157-203`).
   The released T config alternates the direction per block
   (`inter_flip: true`, `M2DC/configs/M2D-T-ImageNet.yaml:100`).
   - **Inference**: one top-left scan reads only the unit above and the unit
     to the left, which are both earlier in raster order. So it has a raster
     step. The step cache holds the states of the last row, `[W, E, N]` per
     row of the batch, plus a column counter. An alternating stack is not
     causal.

#### Chimera (`CHIM`, `CHIMC`)

1. **Mixer.** **Stated**: an SSM is `y = (L ⊙ C B̄ᵀ) V`, where
   `L = (I − A)^{-1}` is the resolvent of the adjacency matrix `A` of a
   directed line graph (`CHIM` §3.2 Prop. 3.3). Chimera puts the adjacency
   matrix of any graph in place of that line graph, with edge decays
   `A_ij = exp(−(Δ_i + Δ_j + Δ'_ij)/3)` and a row normalization for general
   graphs (`CHIM` §3.3).
2. **DAG form and decay.** **Stated**: on a DAG, `A` is nilpotent, so `L` is
   a finite path sum. The normalized recurrence is
   `h_i = |p(i)|^{−½} Σ_{j ∈ p(i)} (A_ij h_j − ln(A_ij) B_i v_i)`
   (`CHIM` §4.1 Props. 4.1-4.3). A grid splits into four directed grid DAGs,
   one per corner (`CHIM` §4.1, Fig. 3).
   - **Data** (code): the image layer builds one dense `L × L` adjacency per
     head and per DAG. The edge weight is `exp(−Δ)` of the target unit, with
     one `Δ` per unit for each of the two directions. Each row is divided by
     `√(incoming edges)` (`CHIMC/chimera.py:261-342, 392`). The layer sums
     the four DAGs and divides by `√4` (`CHIMC/chimera.py:428-467`,
     `chimera_b_16.yaml`: `include_headnodes: "1111"`). The decay is one
     scalar per head, as in Mamba-2.
   - **Data** (`CHK5`): with `1/√2` at each merge, the diagonal weight is
     `C(2k, k)(a/√2)^{2k}`. At `a = 0.9` it reaches 9.3 at `(8, 8)`.
     **Inference**: for a uniform decay above `1/√2`, the weight of one source
     grows along the diagonal. Prop. 4.3 bounds the output variance only for
     i.i.d. Gaussian inputs (`CHIM` §4.1).
3. **Parallel form.** **Stated**: on a DAG, `(I − A)^{-1} = (I + A)(I + A²)
   (I + A⁴)⋯` needs `O(log dia)` matmuls. The backward needs `O(1)`
   matmuls (`CHIM` Thm. 4.5, App. A.4). A general graph truncates the
   Neumann series at the diameter (`CHIM` §4.2).
   - **Data** (code): `DAGInverse` runs the products with a cached inverse for
     the backward, at `n = H + W` (`CHIMC/chimera.py:12-39, 431-432`).
4. **Causality and step.** **Stated**: on a directed line graph, Chimera is
   Mamba-2 (`CHIM` Prop. 3.3, §4.1.2). A DAG has a recurrent form in
   topological order (`CHIM` Props. 4.2, 4.4).
   - **Inference**: one top-left DAG is causal in raster order and has the
     same row-of-states step as Mamba2D. The four-DAG image layer is not
     causal.
5. **Results.** **Stated**: Chimera-ViT-B reaches 81.4 % top-1 against 78.8 %
   for ViT-B. At 22M parameters, the 2D DAG reaches 77.8 % against 76.5 % for
   a forward and reverse 1-D scan (`CHIM` §5.2 Tables 2-3).

#### PPMA (`PPMA`, `PPMAC`)

1. **Mixer.** **Stated**: each unit has a horizontal decay `α_ij` and a
   vertical decay `β_ij`, from MLPs. The mask entry from `(k, l)` to `(i, j)`
   sums two products of decays. One follows the L-shaped path that goes
   vertical then horizontal. The other goes horizontal then vertical (`PPMA`
   §4.1 Eqs. 3-5).
   - **Data** (`CHK5`): the weight is `2a^{m+n}` off the axes, so the
     diagonal-to-axis ratio is 2 at every distance. PPMA is the only one of
     the three with a Manhattan kernel.
2. **Parallel form.** **Stated**: the mask factors into one 1-semiseparable
   matrix per column and one per row. So `Lx` is a column scan followed by a
   row scan (`PPMA` §4.2 Thms. 1-2, Alg. 1). PPMA multiplies the mask into
   softmax attention, full or criss-cross (`PPMA` §4.3 Eqs. 10-12).
3. **Code.** **Data**: the code builds each row and column mask as a
   symmetric segment sum of `Δ·A` from a cumulative sum. It adds the log mask
   to the attention logits before the softmax (`PPMAC/PPMA.py:143-200,
   281-287`). Eq. 10 writes a Hadamard product after the softmax.
   **Inference**: the two forms differ, because the code normalizes the rows
   after the mask.
4. **Causality and step.** **Data** (code): both triangles are filled, so the
   mask is symmetric (`PPMAC/PPMA.py:143-157`). **Inference**: PPMA has no
   causal axis and no step. A raster-causal mask is not separable into one
   column scan and one row scan, because a unit can read any column of an
   earlier row.
5. **Results.** **Stated**: in PPMA-T, the 2D polyline mask gives 82.60 %
   top-1 against 82.44 % for a Hilbert scan mask and 82.28 % with no mask.
   Shared decays (`α = β`) give 82.37 % (`PPMA` §5.4 Table 4). The learned
   `α` and `β` follow semantic continuity along each direction (`PPMA` §5.4,
   Fig. 7).

#### Relation to Mamba-2 and Mamba-3 SSD in burn-mamba

| Mixer | Decay | Same as the SSD scan of `ADR10`? | Portable form (ADR-0001) |
|---|---|---|---|
| Mamba2D | Per channel and state (code), path sum with `½` | No. The SSD scan has one scalar decay per head and a rank-1 input `B xᵀ` (`M2RS:13-45`). A 2D state receives a full state from the row above. | `H` sequential row scans. Each row is a 1-D recurrence `h_j = ½ a_L h_{j−1} + u_j` with `u_j = ½ a_T h(i−1, j) + B̄ x`. A per-element decay needs the Mamba-1 form of the scan. |
| Chimera DAG | Scalar per head, path sum with `1/√k` | No, for the same reason. On a line graph it is Mamba-2. | Dense `L × L` adjacency and `log₂(H + W)` matmuls, with a custom backward from the cached inverse (allowed by ADR-0001). Or the row scans above, with a scalar decay. |
| PPMA | Scalar per head, product along two L-paths | Its row and column masks are 1-semiseparable, as `L` of SSD is (`M2RS:37-42`). | `segsum` per row and per column (`SEGS`), then matmuls inside softmax attention. No scan. |

- **Inference**: with a scalar decay per head, the row recurrence is a
  scalar-decay scan over a state vector of `N · P` entries per head. This is
  the form of `smooth` in `src/modules/hnet/` (`HNSM:1-60`): a chunked EMA
  through `segsum` matmuls. So a portable Chimera or scalar-decay Mamba2D
  needs a new caller of that scan form, not a new kernel. The standard SSD
  scan of `ADR10` does not take a full-state input per position.
- **Inference**: the rotation of Mamba-3 telescopes because one path links
  two positions (`M3RS:76-87`). On a grid, many paths link two units. The
  cumulative rotation is then path-dependent unless the per-edge angles form
  a gradient field, for example `θ(i, j) = θ_row(i) + θ_col(j)`. So the
  "RoPE trick" does not carry over to Mamba2D or Chimera as it is. Section
  2.8 gives the checked form of this remark (`MSSM` §2.3, §2.5).

#### Roles in a 2D H-Net

| Mixer | (a) Outer encoder or decoder on the grid | (b) Inner stack over chunks or groups | (c) Router signal |
|---|---|---|---|
| Mamba2D | Yes. One top-left scan is a causal raster encoder for `mnist-class` (Design B). Two scans serve `mnist-ae`. | No. The recurrence needs grid neighbors. | `Δ_T` and `Δ_L` per unit are the retention gates toward the unit above and to the left. |
| Chimera | Yes. One DAG for a causal host, four for a bidirectional host. | Yes, in its general-graph form (below). | The edge decay `A_ij` is a learned affinity between neighbors. |
| PPMA | Yes, for bidirectional hosts only (`mnist-ae`). | No. The mask needs grid rows and columns. | `−ln α_ij` and `−ln β_ij` are learned edge strengths, horizontal and vertical (`PPMA` Fig. 7). |

- **Inference (Chimera over groups)**: a HiT or Cartesia style group has no
  grid position, so an N-D FFT or a grid scan cannot mix groups. Chimera
  needs only an adjacency matrix. A stage can build a `[batch, K, K]` graph
  over its `K` groups, for example "two groups share a border" from the
  plug-back map, or `k` nearest group centroids. Then the truncated Neumann
  series (`CHIM` §4.2) or the exact inverse at small `K` mixes the groups.
  - With edges only from earlier groups in creation order, the graph is a
    DAG. So it fits the causal group map of section 3.2.
  - At the group counts of Fig 15 (34 to 361), a dense `K × K` inverse is
    small.
- **Inference (router signal)**: in 1-D, the H-Net router is a separate
  module from the encoder. A 2D router could read the encoder's own decays:
  a low `α_ij` or `a_ij` means the encoder forgets across that edge. This
  ties the router to the encoder parameters. DC-DiT's predictability residual
  (`DCD` App. D.10) is the tested alternative.

### 2.8 modal-ssm: one operator, an edge type per axis

`MSSM` is a local design note, not a paper. It is a catalogue of SSM blocks,
one per modality, with float64 checks of the algebra (`MSSMC`). It cites this
note and answers some of its open questions. **Stated**: no block in it is
trained (`MSSM` §0, §9).

#### What it proposes

1. **One operator.** **Stated**: every block is the resolvent
   `G = A⁻¹ diag(g)` of an M-matrix `A = diag(g) + Σ_k L_k(r_k)`. On axis `k`,
   the later site of an edge reads the earlier one with weight `w`, and the
   earlier site reads the later one with weight `r_k w`: `r = 1` on omni
   axes, `r = 0` on causal axes, `0 < r < 1` for bounded lookahead (`MSSM` §0,
   §2.20). With every `r_k = 1` it is the Green's function of a
   screened-diffusion energy:

   ```text
   E(h) = ½ Σ_s g_s |h_s|² + ½ Σ_(s,t) p_st |h_s − e^{iθ_st} h_t|² − Re⟨h, F⟩,   F = g ⊙ (B ⊗ x)
   A = diag(g) + L_θ      G = A⁻¹ diag(g)      Y = ((C Bᵀ) ∘ G) X
   ```

   `g_s` is a ground (an observation precision), `p_st` an edge (a smoothness
   precision) and `θ_st` a phase on the edge. With `θ = 0`, `G ≥ 0` and its
   rows sum to 1 (`MSSM` §1.3).
2. **Axis kinds.** **Stated**: an axis is causal (C), causal with a bounded
   lookahead (C+L), omni-directional (O), periodic (P), a set (S), or a graph
   or tree (G). Each kind adds its own edges: chains, rings, complete graphs
   or the graph (`MSSM` §1.1).
3. **Causality is an edge type; the filter is an option on one axis.**
   **Stated**: one-way edges (`r = 0`) make an axis causal. On one causal
   axis in block order, a head may instead read the two-way operator through
   its prefix filter (the Kalman readout), so one set of coefficients
   `(p, g, θ)` serves causal and bidirectional heads (`MSSM` §1.3). With two
   or more causal axes the prefix filter is not cheap, so `MSSM` uses
   one-way edges there.
4. **1-D chain.** **Data** (`MSSMC` §2.1): the filter is a convex EMA
   `c_t = (1 − K_t) c_{t−1} + K_t u_t` with a Kalman gain `K_t = g_t/e_t`
   from a Riccati recursion. An edge `p = 0` resets the filter. With `p`
   large inside chunks and 0 between them, the smoother is the g-weighted
   chunk mean at every position. The decay depends on the history, not on the
   current token only (0.492 against 0.865 for the same `(p, g)`).
5. **Step forms.** **Stated** (`MSSM` §0 table, §3):

   | Axes | Block | Step state |
   |---|---|---|
   | C (1-D) | Mamba-3, or the Kalman-gain option | Mamba-3 state, or `(z, e)` |
   | C+L | small-`r` dial or fixed-lag smoother | `(z, e)` plus a ring buffer of `L` positions |
   | C × O (piano roll, next-row images) | semi-causal Kalman block, tiers 1-3 | one slice per step: `Y_t` (`W · N · P`), plus `E_t` (`W × W`) in tier 2 |
   | C × C, product order | directed walk | the frontier of states, `O((H + W) · N · P)` |
   | C × O² (video) | semi-causal block with a 2D slice | one frame per step |
   | raster (lexicographic) | two-layer raster block (`MSSM` §2.21) | one row of layer S, one site of layer F, and the inputs of the current row |
   | frames, then raster (nested) | three-layer block (`MSSM` §2.21) | one frame of S1, one row of S2, one site of F, and the inputs of the current frame |
6. **One graph, one step rule.** **Stated** (`MSSM` §1.8, §2.20): the sites
   and the layer copies form a directed graph of nonnegative reads. The
   kernel is nonzero exactly where the graph has a path, so causality is a
   reachability test at build time. The solve and the step run over the
   strongly connected parts of the graph in dependency order: when a group
   of units arrives, solve every part whose inputs have all arrived. This one
   rule is the slice step, the frontier step, the raster pixel step and the
   nested pixel step. **Data** (`MSSMC` §2.20b): it equals the dense solve on
   eight configurations, and every output is ready when its unit arrives.
7. **Stacks need one step order.** **Data** (`MSSMC` §2.21d): a raster block
   after a column-major block leaks, although each block is causal on its
   own. A frame-omni layer leaks in a video model that steps one pixel at a
   time. **Stated**: the model declares one step order, and every layer,
   head, router and shell piece is checked against it (`MSSM` §2.21). This is
   the rule "give each stage one causal order" of section 5.8.

#### Relation to section 2.7

- **Directed walk.** **Stated**: for two causal axes in the product order,
  `h_ij = a_ij [π_ij h_{i−1,j} + (1 − π_ij) h_{i,j−1}] + (1 − a_ij) B_ij x_ijᵀ`
  (`MSSM` §2.5). **Data** (`MSSMC` §2.5): it equals the dense resolvent, it
  is row-stochastic and zero outside the past quadrant, and its kernel is
  `C(m+n, m) π^m (1−π)^n a^{m+n} (1−a)`.
  - **Stated**: the transitions of Mamba2D and Chimera are unnormalized
    versions of this family (`MSSM` §2.5). Its table repeats the `CHK5`
    weights at `(8, 8)`: 0.036 for Mamba2D and 9.32 for Chimera, against
    0.0036 for the convex walk at `π = ½`. **Data**: these match `CHK5`
    (0.03639 and 9.316).
  - **Stated** (`MSSM` §2.5): the directed walk normalizes the transitions
    of these rules. It restricts them; it does not generalize them. Mamba2D's
    transition maps into it with `a = ½(ā_T + ā_L)`, `π = ā_T/(ā_T + ā_L)`,
    but its write `B̄` is untied, where the walk ties it to `1 − a`. Chimera's
    `1/√2` merge gives an effective `a = √2 ā`, which exceeds 1 when
    `ā > 1/√2`; the walk excludes it on purpose. Chimera's write
    `−ln(A_ij) B_i v_i` is not tied to `1 − a` either.
- **PPMA.** **Stated**: the "separable L-path" (one convex causal scan along
  `j`, then one along `i`) is one of PPMA's two paths, made causal (`MSSM`
  §3.5).
- **Chimera's general graph.** **Stated**: on a graph axis, including H-Net
  groups, the block is elliptic on the graph Laplacian. On a DAG it is the
  directed walk with convex weights (`MSSM` §3.9).
- **SSD of burn-mamba.** **Data** (`MSSMC` §2.1): the 1-D filter is one
  causal SSD call (decay `a`, key scale `g`, read scale `1/e`) after a
  Möbius scan for `e`. The smoother is one causal and one strict anticausal
  SSD call. **Inference**: so the 1-D blocks of `MSSM` fit the one standard
  SSD scan of `ADR10`, with a new scan for `e` beside it.
- **The rank-1 input gap.** **Stated**: spatial coupling loses the rank-1
  write per token across sites, so a coupled block must hold the `N · P`
  state per site, at least per chunk. The proposed fix is a small `N` and `P`
  per site (`MSSM` §1.4). Tier 1 runs each spectral mode as a segment-sum
  matmul with materialized inputs (`MSSM` §3.4).
  - **Inference**: this agrees with section 2.7, and the gap stays. The
    tier-1 form is the `smooth`-like scan that section 2.7 proposed.
- **The rotation gap.** **Data** (`MSSMC` §2.2-2.3, §2.5): on a chain, edge
  phases are a gauge transform, which is the RoPE trick. Phases with zero
  flux are differences of a site potential. On a grid and on the directed
  walk, they are also a gauge: 2D RoPE on `B` and `C` at no cost.
  - Phases with nonzero flux are not removable. They need a complex solve,
    and they stay bounded (`|G_θ| ≤ G_0`).
  - **Stated**: a rotation on the key factor must use one angle per slice
    (`MSSM` §1.4).

#### Roles in a 2D H-Net and in the axis taxonomy

- **Axis taxonomy.** **Stated**: `MSSM` §1.1-1.2 refines section 4. It adds
  periodic, set, graph and bounded-lookahead axes. It also names three
  orders on two causal axes: product (quarter-plane), lexicographic (raster),
  and block (slices causal, sites omni).
  - **Inference**: section 3.1 mixes the product and lexicographic orders
    under "raster". A top-left Mamba2D scan or Chimera DAG is causal in the
    product order, so it is also causal in raster order. But it reads only
    the past quadrant, not the part of the rows above that lies to the right.
  - **Data** (`MSSMC` §2.21): a quadrant walk gives exactly zero weight to the
    row above, right of the target. A two-layer block gives positive weight
    to every unit of every earlier row and none to later units. Its layer S
    runs over rows (one-way between rows, two-way inside a row). Its layer F
    reads `F(i, j−1)` and `S(i−1, j)`.
  - **Data** (`MSSMC` §2.21b): in a toy layer around the raster block, a
    centred conv or a norm along the row leaks when it feeds F, and is safe
    on S's branch only. S's state must not reach the output.
- **(a) Outer encoder or decoder.**
  - **Stated**: for raster images, `MSSM` recommends the two-layer raster
    block (`MSSM` §2.21, §3.5), with Mamba-3 in Hilbert order (Design A) as
    the baseline and row-block causality as an alternative. The exact raster
    prefix of the symmetric energy stays expensive, but it is not needed
    (`MSSM` §8 item 4).
  - **Stated**: for video, `MSSM` uses the semi-causal block with a 2D slice
    and names Design D, split by axis, as the first baseline (`MSSM` §3.7).
  - **Stated**: for a piano roll, time is C, pitch is O with a fixed musical
    graph, and instruments are S. Pitch coupling starts near `1e−4` per frame,
    because diffusion along pitch removes note identity (`MSSM` §2.14, §3.4).
    The baselines include 1-D Mamba-3 on REMI or Octuple events (`MSSM` §7).
- **(b) Inner stack.** **Stated**: folding the omni axes into one vector per
  step (section 4.5) is the DC-mode limit of tier 1. The H-Net seam can run
  on the DC chain while the full field stays inside the block (`MSSM` §3.4).
  A wider seam runs the 1-D chunker on K bus tracks per frame, coupled to the
  full field (`MSSM` §3.4, a proposal). An H-Net chunk hierarchy is a tree
  axis with exact two-pass smoothing (`MSSM` §2.12, §3.9).
- **(c) Router signal.** **Stated**: `1 − p_t` of the edge field is a soft
  chunk boundary, and the smoother then pools each chunk. `MSSM` lists the
  edge field as a candidate H-Net router (`MSSM` §3.1, §8 item 6).
- **A causal soft pool (Inference).** Let the router's soft boundary
  probability `b̃_t` set the carried precision of the 1-D filter,
  `e_t = g_t + (1 − b̃_t) e_{t−1}`, with gain `K_t = g_t/e_t` (`MSSM` §2.1).
  Then the filter resets at a chunk start and averages inside a chunk. Its
  value at a chunk end is the g-weighted chunk mean, causal, with a gradient
  to every `b̃_t`. It is a ratio of two scans with the decay `1 − b̃`, so it
  is one SSD call with an all-ones channel, and it needs no Möbius scan. This
  is a candidate for option 4 of
  [`research.md` section 4.4](research.md#44-router-gradient-path-without-a-dechunk)
  (causal soft pooling, as in DTP). **Data** (`MSSMC` §2.1c):
  - A boundary keeps exactly the fraction `1 − b̃` of the past, at any chunk
    length. The gradient size varies by 3.4× over `b̃ ∈ [0.05, 0.95]`.
  - Setting the edge softly does not work. With `p_t = p_max (1 − b̃_t)` and
    `p_max = 10 m² g`, a boundary at `b̃ = 0.95` still carries 90 % to 99 %
    of the past for `m = 8` to 64. The carry halves only within about
    `1/(10m)` of `b̃ = 1`, and the gradient size varies by about 300×.
  - A hard threshold passes no gradient to the router.

## 3. What "causal" means on a grid

### 3.1 Four causal orders

A causal router at unit `t` reads only units before `t` in the order of the
step. The table lists what each order allows.

| Causal order | Step unit | What the router can read at unit `t` | Chunk shapes with a 1-D prefix sum | Chunk shapes with a group map |
|---|---|---|---|---|
| Raster | One unit | Left `t − 1`, up-left `t − W − 1`, up `t − W`, up-right `t − W + 1`, and any earlier unit | Horizontal strips. 12 % to 20 % of multi-cell chunks wrap a row end and split (`CHK4`). | Connected 2D shapes (join left or join up), or non-local groups (join any earlier group) |
| Hilbert | One unit | `t − 1` is always a 4-neighbor. The other earlier 4-neighbors sit at variable offsets. | Connected, compact 2D regions (`CHK4`: 0 % split, aspect 1.6) | Same as raster, with a neighbor table |
| Next scale (VAR) | One whole scale | All units of coarser scales, and all units of the current scale inside one step | Any shape inside one scale (bidirectional) | Any shape inside one scale |
| Time (video) | One frame | All units of earlier frames, and all units of the current frame inside one step | Temporal runs at one location (a tube in space-time) | 2D groups per frame, or space-time groups |

A Z-order is also causal. **Inference**: a Z-order run is a union of aligned
blocks and can be disconnected
([`research.md` section 2](research.md#images-in-the-posts)). Hilbert runs
have the same block alignment and stay connected, so this note prefers
Hilbert.

### 3.2 Raster order

- **Inference**: in raster order the router at unit `t` can read a causal
  stencil: `t − 1`, `t − W − 1`, `t − W` and `t − W + 1`. This is the mask of
  a PixelCNN-style masked conv. The offsets wrap at both row ends, so the
  stencil needs a column mask at both:
  - at column 0, `t − 1` is the last unit of the row above, and `t − W − 1`
    is the last unit of the row two above;
  - at column `W − 1`, `t − W + 1` is column 0 of the current row, not an
    up-right neighbor.

  These reads are earlier in raster order, so they do not leak. They are the
  wrong neighbors. Design B's mask `m_o(t)` covers all three cases.
- **Inference**: a 1-D prefix sum over raster order can only make strips. The
  router can still see 2D context, so it can place chunk ends at 2D edges.
  But a chunk cannot grow downward.
- **Inference (causal group map, not published)**: a router could output one
  of three decisions per unit. It can start a new group, join the group of
  `t − 1`, or join the group of `t − W`.
  - The kept position of a group is its first unit, as in Start mode. A unit
    then reads the smoothed output of its own group, which started at or
    before `t`. So the upsampler stays causal.
  - The label of a unit depends on the labels of the row above. So the labels
    of a `H × W` grid take `H` sequential steps of parallel ops, one per row.
    The groups are 4-connected 2D shapes.
  - A variant joins the most similar earlier group by a key match. It gives
    non-local groups, as in HiT, but causal.
  - In both variants, the inner H-Net sees only the first unit of a group.
    The Start mode of LH-Net does the same with the first byte of a chunk.
- **Inference**: an End-mode group map is not causal. The last unit of a
  group is known only when no later unit can join it, which is after the
  next row.

### 3.3 Hilbert order

- **Data**: Hilbert runs are always 4-connected and compact (`CHK4`).
  **Stated**: Hilbert intervals have optimal locality (`CHARM` §3.2).
- **Inference**: a plain 1-D H-Net in Hilbert order gives 2D chunks with no
  new op. The existing Cosine and DeltaMlp routers compare `x̂_t` with
  `x̂_{t−1}`, which is a 4-neighbor in Hilbert order. So they already compare
  spatial neighbors.
- **Inference**: the cost is the other neighbors. The unit above `t` can be
  far before `t` in Hilbert order, or after `t`. A router that reads it needs
  a per-position table of earlier-neighbor offsets and a long cache.
- **Inference**: the Hilbert order needs a `2^k × 2^k` grid, so a `28×28`
  MNIST image would need zero padding to `32×32` (240 background cells,
  23 % of the order). The generalized Hilbert curve of J. Červený (gilbert)
  avoids the padding.
- **Data** (`CHK6`): on `28×28`, `14×14` and `28×20`, gilbert visits every
  cell once, and every step moves to a 4-neighbor. Sides of mixed parity
  can need one diagonal step (`28×29` has one). Random runs on `28×28`
  gilbert are always 4-connected, with a mean box aspect of 1.65 at `N = 4`
  and 1.61 at `N = 7.29`, against 1.63 and 1.58 for Hilbert runs on
  `32×32`.

### 3.4 Next-scale and time

- **Inference (next scale)**: a VAR-style model steps one scale at a time and
  reads the current scale bidirectionally. So a router can group units of
  the current scale freely, as DC-DiT or HiT do, and still be causal across
  scales. The cost is a block step: the inner H-Net steps a variable number of
  tokens per scale.
- **Inference (time)**: video has the same block structure with frames
  instead of scales. Two chunkers fit:
  1. Per-location temporal chunks (RLT, `TRM`, VTR). Each spatial location is
     one 1-D row over time. A chunk is a temporal run, a tube of one location.
  2. Per-frame 2D chunks (DC-DiT or HiT inside a frame), causal across frames.
  Both need an inner model that is causal across frames and bidirectional
  inside a frame, as ElasticTok's block-causal mask is (`ETOK` §3.1).

## 4. Axis taxonomy: causal and omni-directional axes

This section models each modality as a set of axes. A **causal axis** is an
axis that a step runs along: step `τ` reads slices `≤ τ` only. An
**omni-directional axis** (omni axis) is an axis that the model reads in full
at each step, in both directions, with no step along it. A **slice** is the
set of units at one position of the causal axes. For video, one slice is one
frame.

Sources of this section, beyond section 2:

| Key | URL | What it holds |
|---|---|---|
| `MAGV2` | https://arxiv.org/html/2310.05737 | MAGVIT-v2: §3.2 (joint image-video tokenizer, temporally causal 3D CNN, the first frame tokenized alone). |
| `REMI` | https://arxiv.org/html/2002.00212 | Pop Music Transformer: §3 (REMI events: Note-On, Note Velocity, Note Duration, Position and Bar, Tempo, Chord). |
| `CPW` | https://arxiv.org/html/2101.02402 | Compound Word Transformer: "Individual Tokens vs Compound Words" (groups of consecutive tokens into one compound word per step). |
| `OCT` | https://arxiv.org/html/2106.05630 | MusicBERT: §3.2 (OctupleMIDI, one 8-element tuple per note). |

### 4.1 The taxonomy

| Modality | Causal axes | Omni axes | Step slice | Where a causal router can chunk |
|---|---|---|---|---|
| Image (diffusion, classification, autoencoder) | 0 | 2 (rows, columns) | The whole image | Nowhere. The router can be non-causal (DC-DiT, HiT). |
| Image, forced scan order | 1 (raster or Hilbert index) | 0 | One unit | Along the scan order (sections 3.2-3.3). |
| Image, next scale (VAR) | 1 (scale) | 2 inside a scale | One scale | Along the scale axis, or groups inside a scale. |
| Video, time-causal | 1 (time) | 2 (rows, columns of a frame) | One frame | Along time. |
| Video, spatio-temporal patches | 0 | 3 (time, rows, columns) | The whole clip | Nowhere (a 3D grouping, as ToMe merges "over multiple frames", `TOME` abstract). |
| Symbolic music, event sequence | 1 (event index) | 0 | One event or one compound word | Along the event sequence. |
| Symbolic music, piano roll | 1 (time) | 2 (pitch, track) | One time step of all pitches and tracks | Along time. |

### 4.2 Images

- **Inference**: an image has no causal axis. A 1-D H-Net on an image needs a
  forced scan order, which makes the scan index a causal axis (sections
  3.2-3.3). A diffusion or autoencoder host has no step, so its router reads
  the whole image (DC-DiT, HiT).
- **Inference**: the 1-D seam runs along the forced order. A grid-aware router
  (Design B) or the Hilbert order (Design A) adds the 2D structure. Groups
  that are not runs of the order need a separate 2D module (Designs C and E).

### 4.3 Animation and video

- **Stated**: published video tokenizers make time causal and keep space
  bidirectional. MAGVIT-v2 uses a temporally causal 3D CNN and tokenizes the
  first frame alone, so one tokenizer serves images and videos (`MAGV2` §3.2).
  ElasticTok uses a block-causal mask over blocks of 4 frames (`ETOK` §3.1).
- **Inference (per-step vectors)**: a bidirectional frame encoder can map each
  frame to one vector. The sequence of frame vectors is `[batch, T, d]`. The
  existing 1-D seam then runs along time with no change. Chunks are runs of
  frames (for example shots), and `step` takes one frame vector per row. The
  cost is the dechunk side. The stage residual `W_r x̂_t` carries only the
  frame vector, so a frame decoder must rebuild the omni axes from it.
- **Inference (per-location runs)**: the per-location temporal H-Net of
  Design D also chunks along time, but keeps one row per spatial location.
  It needs the frame-major pack and a frame step (section 5.5).
- **Inference (groups inside a frame)**: 2D groups inside each frame need a
  separate 2D module per frame (Design C or E). The inner stack must be
  causal across frames.
- **Inference (3D omni)**: with spatio-temporal patches and no step, video is
  a 3D grid. A DC-DiT or HiT stage extends to 3D coordinates in a separate
  module. The 1-D seam does not apply.

### 4.4 Symbolic music

- **Stated**: REMI writes music as one 1-D event sequence. Bar and Position
  events place notes on a beat grid. Each note is a Note Velocity, a Note-On
  (pitch) and a Note Duration event (`REMI` §3). CP groups consecutive related
  tokens into one compound word per step, which shortens the sequence
  (`CPW`, "Individual Tokens vs Compound Words"). OctupleMIDI encodes each note
  as one tuple of 8 elements (time signature, tempo, bar, position,
  instrument, pitch, duration, velocity). It is about 4× shorter than REMI and
  2× shorter than CP (`OCT` §1, §3.2).
- **Inference**: on these event sequences, the time, pitch and track axes are
  already flattened into one causal axis. So the existing 1-D H-Net applies
  with no change, as it does on bytes. CP and OctupleMIDI group the fields of
  a note by a fixed rule. A 1-D H-Net stage on REMI can learn such a
  grouping, and a second stage can learn bars or phrases.
- **Inference**: a piano roll is a grid of time × 128 pitches × tracks. Most
  cells are empty. A bidirectional encoder over pitch and track gives one
  vector per time step. The 1-D seam then runs along time, as for frame
  vectors. Grouping cells across pitch or track needs a separate N-D module,
  and the sparsity makes a dense grid a poor input for it.

### 4.5 The common pattern

**Inference**:

1. Put the step on the causal axis. The 1-D seam (`routing.rs`, `chunk.rs`,
   `smooth.rs`, `cache.rs`) runs along that axis unchanged.
2. Fold the omni axes into one vector per step with a bidirectional slice
   encoder. Restore them with a slice decoder. These are host modules, not
   H-Net modules.
3. Use a separate `Block`-only N-D module only for groups of units inside
   one slice (2D groups in a frame, pitch groups in a chord).
4. With two nested causal axes (frames, then a raster inside each frame), the
   1-D seam runs along the lexicographic order. A stage then may need a chunk
   end at each slice end (open question 25).

## 5. Map onto `src/modules/hnet/`

### 5.1 Current state

- **Stated** (code): the 1-D seam is a mask `kept_bs` of shape
  `[batch, sequence]`. `chunk::plan` turns it into `src_bk`, `upto_bs` and the
  inner padding with one prefix sum (`HNCHK:43-104`). `gather_positions` and
  `upsample` are two gathers (`HNCHK:106-121`). `smooth` is a causal EMA over
  chunks (`HNSM:1-60`). `RouterCache` holds the last `x̂` or nothing
  (`HNRT:577-591`).
- **Stated** (code): tickets 01-04 are resolved. `HNet::forward` and
  `forward_main` need only `Block`, and `step` needs `CausalBlock`
  (`HNMOD:75-77`). Stages can omit decoders, and `DownsampleGrad` offers
  `ScaleKeptSte` and `SmoothDownsampled` (`HNMOD:28-38`,
  `HNMOD:162-171`, `HNMOD:764-790`). `force_last` closes the open chunk at
  the last real position (`HNMOD:22-26`).
- **Stated** (code): every router kind reads at most `x̂_t` and `x̂_{t−1}`
  (`HNRT:59-85`). `step` takes one token of each row (`HNMOD:94-96`).

### 5.2 Design A: 1-D H-Net in Hilbert order (`mnist-class`)

- **Fits the 1-D seam.** **Inference**: the example permutes the `28×28`
  pixels into gilbert order (section 3.3, no padding) before the H-Net and
  keeps the classifier head on the last position.
- `routing.rs`, `chunk.rs`, `smooth.rs`, `cache.rs`, `shape.rs`, `mod.rs`:
  no change. Use `RoutingMode::End`, `force_last = true`, and one
  `DownsampleGrad` option on a decoder-less stage.
- **Inference**: each chunk is a connected 2D region (`CHK4`). The cosine
  router compares 4-neighbors. The test is whether chunks follow digit
  strokes and whether the class accuracy holds against raster order.

### 5.3 Design B: causal grid router in raster order (`mnist-class`)

The template is the DC-DiT predictability router (`DCD` §3.3) with a causal
stencil.

```text
  z_t  = W_z x̂_t                                   bottleneck
  ẑ_t  = Σ_{o ∈ {1, W−1, W, W+1}} m_o(t) A_o z_{t−o}  causal stencil, m_o(t) masks the grid edges
  p_t  = σ(MLP(z_t − ẑ_t))
```

- `routing.rs`: a new `RouterKind` (for example `CausalGrid`) that needs the
  grid width `W`. `RouterKind` is a fieldless `Copy` enum (`HNRT:59-85`). So
  `W` goes into `HNetStageShape` as a new field, or into a data-carrying
  variant. `forward` builds the shifted copies with pad and `narrow` along the
  sequence axis, and builds the column mask from a position index. These are
  portable ops (ADR-0001).
- `cache.rs` and `routing.rs`: a new `RouterCache` variant with a ring of the
  last `W + 1` bottleneck vectors `[batch, W + 1, d_z]` and a position
  counter `[batch]` for the column mask. Batch stays on axis 0, so
  `select_rows`, `gather_rows` and `merge_rows` work unchanged
  (`HNCAC:92-133`).
- `chunk.rs`, `smooth.rs`, `mod.rs`: no change. Chunks stay strips.
- **Inference (row ends)**: a raster chunk can run across a row end. Then
  `chunk::upsample` repeats the last kept unit of row `i` (at the right
  edge) at the start of row `i + 1` (at the left edge), until row `i + 1`
  keeps a unit, and `smooth` decays across the jump. Either force a chunk
  end at column `W − 1` (a per-row `force_last`, which changes the count of
  the ratio loss) or log the chunks that cross a row end as a confound when
  Design B is compared with Design A. This is the 2D case of open question
  25.
- `shape.rs`: the new field and its validation (the router needs `End` mode,
  as the predictor kinds do).
- **Inference**: this design tests DC-DiT's stability result (`DCD` App.
  D.10) on a causal 1-D H-Net. Log the same three statistics:
  1. the mean step-to-step change of the compression ratio,
  2. the share of steps with a sample above `10×`,
  3. the largest per-sample ratio.
- **Inference**: a Hilbert version of this router needs a table of
  earlier-neighbor offsets and a cache as long as the largest offset. Design
  A already gives Hilbert chunks with the existing routers. So this note
  keeps Design B in raster order.

### 5.4 Design C: DC-DiT local 2D stage (`mnist-ae`)

- **Needs a separate `Block`-only module.** **Inference**: the router reads a
  non-causal `3×3` stencil and the plug-back reads the nearest kept unit in
  both directions. Neither has a step. ADR-0015 already puts 2D grouping in a
  separate module.
- **Reuses the 1-D index math.** **Inference**: DC-DiT keeps units in raster
  index order (`DCDC/dc.py:149-169`). So `chunk::plan` and
  `gather_positions` build the inner sequence unchanged (`HNCHK:43-111`).
  The decoder-side residual is the existing `confident` (`HNMOD:372-376`).
- **New parts, all in portable ops:**
  1. Router: `conv2d` layers of `burn::nn` on the `[batch, d, H, W]` view, or
     the stencil of Design B with all 8 neighbors. Force `p = 1` at the first
     and last unit, as `DCDC/dc.py:80-81` does.
  2. Inner position: gather a 2D position embedding with `src_bk`.
  3. Smoothing: a dense `[batch, K, K]` Gaussian kernel on the kept
     coordinates, weighted by `p_j`, row-normalized, masked on inner padding,
     then `p_i h_i + (1 − p_i) W̃ h`. This is one batched matmul. For
     `mnist-ae`, `K ≤ 196` at patch size 2.
  4. Plug-back: the index of the nearest kept unit from a `[batch, L, K]`
     squared-distance tensor (`argmin` on the last axis, padded columns set to
     a large value). Then `chunk::upsample` with that index instead of
     `upto_bs`. This needs `upsample` to accept any index tensor, which its
     signature already does (`HNCHK:117-121`), but without the slot-0 carry.
  5. Optional tail dropping: drop the `ρ` lowest-`p` kept units. This is a
     rank-based cap, unlike `ChunkCap`, which drops a suffix (`HNMOD:173-195`).
- **Host.** **Stated** (code): `mnist-ae` cuts `28×28` images into `4×4`
  tiles, 49 tokens, with bidirectional Mamba-3 stacks
  ([`research.md` section 4.5](research.md#45-two-local-hosts-for-an-image-example)).
  **Inference**: 49 tokens give a `7×7` grid, too small for 2D chunks. Patch
  size 2 (`14×14`, 196 units) or 1 (784 units) is a better grid.
- **ADR note.** **Inference**: ADR-0015 argues from non-local grouping (dense
  `N×N` affinity, `P^T H`, soft readback). DC-DiT is local and reuses the
  1-D index math. A short addendum to ADR-0015, or a new ADR, can record that
  a local 2D stage reuses `chunk.rs` from a separate container.

### 5.5 Design D: per-location temporal H-Net (new video host)

- **Fits the 1-D seam for routing and chunking.** **Inference**: reshape
  `[batch, T, H, W, d]` to `[batch · H · W, T, d]`. Each spatial location is a
  row. `routing.rs`, `chunk.rs` and `smooth.rs` then run unchanged, in `Start`
  mode (RLT and `TRM` keep the first unit of a run). The `TRM` rule needs a
  new `RouterCache` variant that holds the last kept `x̂` per row, not the
  last `x̂`.
- **Does not fit the inner seam.** **Inference**: per-location rows give each
  inner row one location only. The inner H-Net must mix locations. So the
  stage needs a pack op. It orders the kept units of all locations of one
  video frame-major, with a 2D position embedding. The inner stack must be
  causal across frames and bidirectional inside a frame.
- **Does not fit `step`.** **Inference**: one frame is a variable number of
  kept units per video. `HNet::step` takes one token of each row
  (`HNMOD:94-96`), and ADR-0011 defines a causal block by a one-token step. A
  frame step needs a multi-token step on the inner stack.
- **Host.** **Inference**: no local video example exists. A new host could
  build short clips from moving MNIST digits. A router baseline is the `TRM`
  rule (a threshold on the distance to the last kept unit), then a learned
  VTR-style router.

### 5.6 Design E: non-local grouping (HiT, Cartesia)

**Inference**: no change from
[`research.md` section 5.5](research.md#55-implementation-footprint-and-staging-summary)
and ADR-0015. A causal non-local variant (section 3.2, join the most similar
earlier group) is not published. Keep it behind open question 14.

### 5.7 Footprint

| Design | `routing.rs` | `chunk.rs` | `smooth.rs` | `cache.rs` | `shape.rs` / `mod.rs` | New module | Step |
|---|---|---|---|---|---|---|---|
| A. Hilbert 1-D | None | None | None | None | None | gilbert permutation in the example | Full, 0 latency |
| B. Causal grid router | `CausalGrid` kind, stencil, column mask | None | None | Ring of `W + 1` vectors, position counter | Grid width field, validation | None | Full, 0 latency |
| C. DC-DiT 2D stage | None (router in new module) | Reuse `plan`, `gather_positions`, `upsample` | None (Gaussian smoothing in new module) | None | None | `Block`-only 2D stage | None |
| D. Temporal H-Net | "Last kept" cache kind | Reuse per row | Reuse per row | Last-kept tensor | Reshape and pack seam | Frame-major pack, block-causal inner stack | Needs a frame step |
| E. Non-local groups | None | None | None | None | None | `Block`-only 2D grouping (ADR-0015) | None |

### 5.8 Recommended staged plan

**Inference**:

1. **Stage 1, `mnist-class`, no library change.** Run a decoder-less 1-D
   H-Net stage in gilbert order on `28×28` pixels (section 3.3), `End` mode,
   `force_last`. Compare `DownsampleGrad::{None, ScaleKeptSte,
   SmoothDownsampled}` against raster order. Extend `CHK3` to count chunk
   parts and box aspect on the learned chunks. This tests open question 15
   and new question 17. If all three options stall, the carried-precision
   Kalman pool of section 2.8 is the next candidate (new question 31).
2. **Stage 2, `mnist-class`, `routing.rs` and `cache.rs`.** Add the causal
   grid router of Design B in raster order. Log DC-DiT's three stability
   statistics against the Cosine and MlpPredictor routers. This tests new
   question 18.
   - **Stage 2b, optional, a new causal block.** Give the encoder 2D context
     with the two-layer raster block of `MSSM` §2.21. It is exactly causal
     in raster order and reads every unit of the rows above, so the encoder
     sees what the router stencil reads at `t − W + 1`.
     - Layer S runs over rows: one-way edges between rows, two-way edges
       inside a row.
     - Layer F is one causal scan per row that reads `F(i, j−1)` and
       `S(i−1, j)`.
     - F reads the state of S, so both are row scans in the form of
       `smooth`, with materialized `N · P` states. A cheaper variant lets F
       read the projected output of S through its input. Then both are
       standard SSD calls (`MSSM` §2.21).
     - The step caches one row of S, one site of F, and the inputs of the
       current row, because S solves a row when the row is complete.
     - S's branch may read its whole row (a centred conv or a norm along the
       row). F's branch and the router may not, and only F is output
       (`MSSM` §2.21).
   - Keep the convex directed walk of `MSSM` §2.5 (heads of different `π`)
     as a comparison. It replaces the unnormalized top-left Mamba2D scan or
     Chimera DAG of section 2.7. It is causal in raster order, but it reads
     only the past quadrant.
   - Compare both with a 1-D Mamba encoder in raster and in Hilbert order
     under the same router. This tests new questions 26 and 27.
   - **Inference**: give each stage one causal order. `MSSM` §2.21 checks
     why: a raster block after a column-major block leaks, although each is
     causal on its own. In Stage 2 the router stencil, the encoder and the
     chunker are all raster-causal, so nothing leaks. But a quadrant encoder
     never sees the up-right region that the stencil reads, and the chunks
     stay raster strips that can wrap a row end (`CHK4`).
3. **Stage 3, `mnist-ae`, a new `Block`-only module.** Port DC-DiT's stage
   (Design C) at patch size 2. It reuses `chunk.rs`. Compare nearest-kept
   plug-back with and without Gaussian smoothing, as `DCD` Table 3 does. A
   four-DAG Chimera layer (dense at 196 units) or a PPMA mask is a candidate
   bidirectional encoder and decoder on the grid.
4. **Stage 4, a new video host.** Build Design D with the `TRM` rule as the
   router, then a learned router. This stage needs the frame-major pack and a
   block-causal inner stack, so it needs its own ticket and ADR. The
   semi-causal Kalman block of `MSSM` §3.7 (time C, frame O²) is a candidate
   encoder, and Design D split by axis is its first baseline. Design D steps
   one frame, so a frame-omni encoder fits it. A pixel-step video model needs
   the nested three-layer block of `MSSM` §2.21 instead.
5. **Stage 5, deferred.** Non-local grouping (HiT, Cartesia) waits on open
   question 14 and ADR-0015. A Chimera graph mixer over the groups (section
   2.7) is the candidate inner stack. It is the only mixer of this note that
   mixes irregular groups with a decay structure. This tests new question 28.

Section 2.7 gives Stage 2b and the candidates for Stages 3 and 5. Section
2.8 gives the Stage 2b mixer (the two-layer raster block of `MSSM`, with the
convex directed walk as its comparison) and the candidates for Stages 1 and
4.

## Open questions

Changes to the open questions of
[`research.md`](research.md#open-questions):

- **14 (Cartesia vision rule): still open, narrowed.** **Data**: no new
  first-party source (section 1.1). DC-DiT's nearest-kept plug-back gives
  connected chunks (`CHK4`), and Fig 15 does not (`CHK3`). So the rule is not
  a local predictability router with nearest plug-back. A non-local grouping
  (HiT, TCFormer style) stays the best fit.
- **15 (gradient path for a causal classifier): still open, more candidates.**
  Add two candidates: training-time masking with a Gumbel STE (DynamicViT,
  section 2.6) and plain `p` scaling with a pretrained router (VTR). Add
  distribution-shaping losses (MSViT, A-ViT) against collapse. Section 2.8
  adds a causal soft pool from a Kalman filter whose carried precision comes
  from the router (new question 31).
- **16 (relax `forward`, optional decoder): answered in code.** **Stated**:
  tickets 03 and 04 relaxed `HNet::forward` to `Block`, made the stage
  decoder optional and added `HNet::forward_main` and `DownsampleGrad`
  (`HNMOD:22-38`, `HNMOD:75-77`). The second part stays open. **Data**:
  `residual_proj` still has a bias (`HNSHP:418`, `zero_linear(d, d, true)`)
  and runs in the input dtype (`HNMOD:909-910`). DC-DiT keeps a bias and
  computes the residual in fp32 (`DCDC/hnet.py:172-177`).

New questions:

17. On `mnist-class`, does a 1-D H-Net in gilbert order give chunks that
    follow strokes, and does it keep the accuracy of raster order? **The
    padding part is answered (`CHK6`).** The gilbert curve covers `28×28`
    with 4-neighbor steps and chunk shapes like those of Hilbert runs, so no
    background cells enter the order.
18. Does DC-DiT's predictability residual (`DCD` App. D.10) stabilize the
    causal 1-D routers too? The 1-D TinyStories runs added several router
    kinds against collapse. A causal stencil in raster order can test this on
    `mnist-class`.
19. Is a causal group map (section 3.2: start, join left, join up) worth its
    `H` sequential row steps against Hilbert runs? No published design uses
    it.
20. For a temporal chunk at one location, which unit is the kept position?
    RLT and `TRM` keep the first unit (`Start` mode). An `End`-mode stage
    would keep the last unit and see the whole run. RLT's run-length encoding
    needs the run end, so it is not causal (section 2.5).
21. Can a rank-based cap (DC-DiT tail dropping, `DCD` §3.3) join `ChunkCap`?
    `ChunkCap` drops a suffix of kept positions (`HNMOD:173-195`). Tail
    dropping drops the lowest `p`. In a causal stage, a rank over a whole
    sequence is not causal, so it fits only a `forward` budget.
22. DC-DiT's paper gives a 5K-step warm-up before multi-budget training
    (`DCD` App. C.5, for B). The released S config starts at step 50,000
    (`DCDC/configs/DCDiT-S-N4.yaml`). Which value did the S runs use?
23. Over per-frame vectors from a bidirectional frame encoder, does a 1-D
    H-Net learn shot or scene chunks? Can a frame decoder rebuild frames when
    the stage residual carries one vector per frame (section 4.3)?
24. On REMI events, does a 1-D H-Net stage learn groups like CP compound
    words or OctupleMIDI notes, and a second stage bars or phrases? Which
    event encoding is the best input for a learned chunker (section 4.4)?
25. With nested causal axes (frames, then a raster inside each frame), should
    a stage force a chunk end at each slice end? `force_last` forces only the
    last real position of a call (`HNMOD:22-26`). **Partly answered
    (`MSSM` §2.21).** **Data**: an exactly causal mixer for this order uses
    one summary layer per level (three layers), and its step holds one frame
    of S1, one row of S2 and one site of F. Design B meets the 2D case of the
    question at every row end (section 5.3). The chunk-end question stays
    open.
26. Does a causal quarter-plane encoder (one top-left Mamba2D scan or Chimera
    DAG) help a raster router on `mnist-class` against a 1-D Mamba encoder?
    Its kernel favors the scan diagonal by `C(2k, k)` against the axes
    (`CHK5`). Does that bias the chunk ends? **Partly answered (`MSSM`
    §2.5).** **Stated**: the diagonal weight is the binomial law of transport
    along the direction `π`, and heads with different `π` cover axes and
    diagonals. A quadrant encoder never reads the rows above, right of `t`;
    the two-layer raster block of `MSSM` §2.21 does. The question of the
    router stays open.
27. Can the encoder's own edge decays (PPMA `α`, `β`, Mamba2D `Δ_T`, `Δ_L`,
    Chimera `A_ij`) serve as the router signal? Is a router that shares them
    more stable or less stable than a separate router? **Still open.**
    `MSSM` §8 item 6 asks the same question for the Kalman edge field
    `1 − p_t`.
28. For a Chimera mixer over groups, which adjacency works: shared borders
    from the plug-back map, nearest centroids, or a learned affinity? Does a
    DAG in group creation order give a causal inner stack? **Still open.**
    `MSSM` §3.9 names the same candidates and the convex directed walk for a
    DAG.
29. Chimera's `1/√k` merge lets the weight of one source grow along the
    diagonal when the decay is above `1/√2` (`CHK5`). Does a port need a
    bound on the decay, or does training keep `Δ` large enough? **Answered
    by a design (`MSSM` §2.5, `MSSMC` §2.5).** **Data**: with convex weights
    `a[π, 1 − π]` and `(1 − a)` on the input, the walk is row-stochastic, and
    the total weight at Manhattan distance `d` is `a^d (1 − a)`. A port uses
    this normalization in place of `1/√k`. Whether a trained Chimera keeps
    `Δ` large enough stays untested.
30. Mamba2D's paper (v1) states an Euler form with a full `N × N` matrix `A`.
    The released code (v2) uses `exp(Δ A)` with a diagonal `A`. Which form
    gave the results of the paper? `MSSM` does not address it.
31. Let the router's soft boundary probability `b̃_t` set the carried
    precision of the Kalman filter of `MSSM` §2.1,
    `e_t = g_t + (1 − b̃_t) e_{t−1}`. Then the filter is a causal g-weighted
    chunk mean with a gradient to every `b̃_t`, at any chunk length. Does it
    train a decoder-less router (`mnist-class`) better than the three
    `DownsampleGrad` options? It is one SSD call with an all-ones channel
    (section 2.8). Setting the edge `p_t = p_max (1 − b̃_t)` instead
    saturates: the boundary barely resets until `b̃` is close to 1
    (`MSSMC` §2.1c).
32. For raster images, `MSSM` recommends its two-layer raster block,
    with Hilbert-order Mamba-3 as the baseline and row-block causality as an
    alternative (`MSSM` §3.5). Does a row-block host (one row per step, a
    slice head per row) fit `mnist-class` better than a per-pixel step? It
    needs the multi-token step of question 25. `MSSM` §1.8 gives one step
    rule for every order: when a group of units arrives (a unit, a row or a
    slice), solve every part of the graph whose inputs have all arrived. A
    row-block host and a per-pixel host differ only in the group.
