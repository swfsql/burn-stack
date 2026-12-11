# Causal routers for an H-Net, without lookahead

## Question

No one checked the H-Net of this crate (`src/modules/hnet/`) against a trained
reference model. Cartesia published two posts on a new H-Net, with no paper and
no code. This note asks which published designs make the router causal without
lookahead. In such a design, the router decides at byte `t` that a chunk ends
at `t`.

For each design, the note answers five questions:

1. Router: what inputs it reads at byte `t`, and whether it needs a later byte.
2. Downsampler: which byte of a chunk it keeps.
3. Upsampler and smoothing: which inner output each byte receives, and why this
   is causal.
4. Ratio loss: whether its form or its target changes.
5. Step inference: what one step does, what the cache holds, at which byte the
   inner H-Net runs, and the latency in bytes.

Section 2 tags each claim. **Stated**: the authors say it. **Data**: the
extracted figure data shows it. **Inference**: our own reasoning.

The words of this note:

- A **chunk boundary** is the position where a chunk starts (`GLOSSARY.md`). A
  **chunk end** is the last position of a chunk. `GLOSSARY.md` has no term for
  it (see [Open questions](#open-questions)).
- The **decision byte** is the byte where the router sets `b_t = 1`.
- The **kept byte** of a chunk is the byte whose encoder output `x̂_t` goes to
  the inner H-Net.
- `ẑ_j` is the inner output for chunk `j`, `z̄_j` is its smoothed value, and
  `z̃_t` is the vector that byte `t` receives (`HNM:139`, `HNM:176`).
- The **inner context** of byte `t` is the set of bytes that `z̃_t` depends on.
  The decoder at byte `t` predicts byte `t+1`.

## Sources

| Key | Path | What it holds |
|---|---|---|
| `HNM` | `../papers/hnet/sections/2_method_v2.tex` | The H-Net method: router, downsampler, smoothing, upsampler, ratio loss, step inference. The key of `docs/source-terms.md`. |
| `HN/` | `../papers/hnet/` | The rest of the paper: `sections/3_experiments.tex` (ablations), `sections/4_discussion.tex`, `supplementary/supplementary.tex` (distillation), `fig_img/abl_remove_components.pdf`. |
| `DC` | `../py/goombalab/hnet/hnet/modules/dc.py` | Reference code: router, downsampler, smoothing and upsampler, with their caches and steps. |
| `HNPY` | `../py/goombalab/hnet/hnet/models/hnet.py` | Reference code: one stage, its forward and its step, the STE. |
| `TRAIN` | `../py/goombalab/hnet/hnet/utils/train.py` | Reference code: the ratio loss (`load_balancing_loss`). |
| `GEN` | `../py/goombalab/hnet/generate.py` | Reference code: the prefill and the step loop. |
| `P1`, `P2` | `../papers/hnet/cartesia/md/part-1.md`, `part-2.md` | The two Cartesia posts as markdown. |
| `CR` | `../papers/hnet/cartesia/README.md` | The encodings of the figure data, its checks and its quirks. |
| `CD/` | `../papers/hnet/cartesia/data/` | The figure data: `chunks/*.jsonl` (Figs 10a–12), `train-dynamics.json` (Fig 9), `dna-examples.json` (Fig 14a). |
| `CB/` | `../papers/hnet/cartesia/bundles/` | The page code. `chunk-viewer.DgOfYZfS.js` holds the labels of the chunk viewer. |
| `CRAW` | `../papers/hnet/cartesia/raw/from-tokens-to-bytes-part-1.html` | The saved page. Line 60 holds the server markup of Fig 1. |
| `CHK1` | `.scratch/hnet-causal-router/scripts/check_router_data.py` | Our check of the chunk-viewer data. Run it with the argument `../papers/hnet/cartesia/data/chunks`. |
| `CHK2` | `.scratch/hnet-causal-router/scripts/check_collapse.py` | Our check of Fig 9. Run it with the argument `../papers/hnet/cartesia/data/train-dynamics.json`. |
| `BOL` | https://arxiv.org/html/2512.15586 | Bolmo: §3.1 (routers, pool, depool), §3.1.1 (output boundary prediction, fusion), §3.2 (stages), §5.1 (compression). |
| `BOLC` | https://github.com/allenai/bolmo-core/blob/2d8178b16ce73cd40ee31a8973d450defa1cdfef/src/olmo_core/nn/bolmo/hf/modeling_bolmo.py | Bolmo code: routers, pool, depool, step, `generate`. |
| `DTP` | https://arxiv.org/html/2211.09761 | Dynamic Token Pooling: §3 (router, pool, upsampler, losses), §4.2 (settings). |
| `DTPC` | https://github.com/PiotrNawrot/dynamic-pooling/tree/1e6f360d13dd8179e75ac48d0fd773a3f7bbc67a | DTP code: `hourglass.py`, `shortening.py`. |
| `FXT` | https://arxiv.org/abs/2507.12720 | FLEXITOKENS. We read the abstract only: the arXiv HTML gave 404. Also in ACL Findings 2026 (https://aclanthology.org/2026.findings-acl.848/). |
| `FXTC` | https://github.com/skai-research/flexitokens/tree/aee4ab27a6c1dacde327f07231c9cbc30dafd608 | FLEXITOKENS code: `src/model/fxt.py`, `src/model/shortening.py`, `src/train/train.py`. |
| `SOM` | https://arxiv.org/html/2601.22805v1 | SOMBRERO: §3.1–3.4 (router, smoothing, CAB loss), §4.1, App. D. |
| `HAT` | https://arxiv.org/html/2501.10322 | Hierarchical Autoregressive Transformers: §2 (split, encoder, decoder), §2.2 (generation). |
| `BLT` | https://arxiv.org/html/2412.09871 | Byte Latent Transformer: §2.3–2.4 (entropy patching), §3 (encoder, decoder), §4–5. |
| `BLTC` | https://github.com/facebookresearch/blt/blob/9774ed4fcc78313f9f218295f3d7e4decdadf2ae/bytelatent/model/blt.py | BLT code: the chunk ids of the decoder and the cross-attention mask. |
| `BLTP` | https://github.com/facebookresearch/blt/blob/9774ed4fcc78313f9f218295f3d7e4decdadf2ae/bytelatent/data/patcher.py | BLT code: the entropy rule. |
| `AUN` | https://arxiv.org/html/2506.14761 | AU-Net: §2.1 (pool, upsampler, generation), §2.2 (split), §3.1. |
| `AUNC` | https://github.com/facebookresearch/lingua/tree/437d680e521873bb5971067148a69587790da853/apps/aunet | AU-Net code: `hierarchical.py`, `data/regex_cutting.py`, `generate.py`, `configs/`. |
| `SB` | https://arxiv.org/html/2404.14408 | SpaceByte: §2, Listing 1, §7, App. A. |
| `HG` | https://arxiv.org/html/2110.13711 | Hourglass: §2.1–2.3, Alg. 1. |
| `HNPP` | https://arxiv.org/html/2508.05628v1 | H-Net++ (dropped). |
| `ATDC` | https://arxiv.org/html/2605.30080 | ATDC (dropped). |
| `BFN` | https://arxiv.org/abs/2603.03583 | ByteFlow (dropped). |
| `ZON` | https://arxiv.org/abs/2601.21768 | Zonkey (dropped). |
| `MBP` | https://arxiv.org/abs/2608.15454 | Dynamic Multi-Byte Prediction (dropped). |
| `DLB` | https://arxiv.org/abs/2608.03599 | Disentangling Language Modeling and Boundaries (dropped). |
| `UBE` | https://arxiv.org/abs/2610.22071 | The Right Byte First (dropped, open question 11). |
| `CF1` | `.scratch/hnet-causal-router/downloads/cartesia-fig1/architecture-figure.T5f1ZH9u.js` | Cartesia Fig 1 (`architecture-figure`) bundle, fetched from `https://www.cartesia.ai/_astro/architecture-figure.T5f1ZH9u.js?dpl=dpl_DLycw9VPsh9nD1tb7D9Cbw75oCVb`. |
| `CF15` | `.scratch/hnet-causal-router/downloads/cartesia-fig15/vision-chunks-figure.Ceec966k.js` | Cartesia Fig 15 (`vision-chunks-figure`) bundle, fetched from `https://www.cartesia.ai/_astro/vision-chunks-figure.Ceec966k.js?dpl=dpl_DLycw9VPsh9nD1tb7D9Cbw75oCVb`. |
| `CHK3` | `.scratch/hnet-causal-router/scripts/check_vision_chunks.py` | Our five-step check of Fig 15. Run it with the path of `CF15`. |
| `HIT` | https://arxiv.org/html/2611.22962 | HiT (Hierarchical Diffusion Transformer): §2, §3.1–3.3, §4.1, §4.4–4.5, App. A.1–A.6, B.2–B.3, D.1–D.3. |
| `HITC` | https://github.com/Nicholas0228/HiT-Released/tree/9d10e8ffac696086bc087f4ae260802f89a1d48a | HiT code: `hnet/model.py`, `hnet/grouping.py`, `hnet/linkage.py`, `hnet/config.py`, `denoiser.py`. |
| `NVSQ` | https://arxiv.org/html/2607.19378 | nvSubquadratic (HyenaND): §1, §2.4, §3.2, §4, §5.3. |
| `NVSQC` | https://github.com/NVIDIA-BioNeMo/nvSubquadratic/tree/6de67fd73bdd200a3a51440d05a2523f6b928600 | nvSubquadratic code: `nvsubquadratic/modules/hyena_nd.py`, `ckconv_nd.py`, `kernels_nd.py`, `film.py`, `patch_merging.py`, `ops/fftconv.py`. |
| `MCLS` | `../burn-mamba/examples/mnist-class/` | Local sequential-MNIST classifier host: `README.md`, `main.rs`, `model.rs`, `training.rs`. |
| `MAE` | `../burn-mamba/examples/mnist-ae/` | Local MNIST patch autoencoder host: `README.md`, `main.rs`, `model.rs`, `training.rs`. |
| `HNMOD` | `src/modules/hnet/mod.rs` | Local H-Net module: header, `StepMode`, `HNet`, `HNetStage`, `HNetMain`, `forward`, `step`, `confident`. |
| `HNRT` | `src/modules/hnet/routing.rs` | Local router: `Router`, `cos_distance`, `RouterCache`, `Routing`, `fractions`, `ratio_loss`. |
| `HNCHK` | `src/modules/hnet/chunk.rs` | Local index math: `ChunkPlan`, `plan`, `gather_positions`, `upsample`. |
| `HNSM` | `src/modules/hnet/smooth.rs` | Local smoothing: `P_MIN`, `P_MAX`, `smooth`, `smooth_step`. |
| `HNCAC` | `src/modules/hnet/cache.rs` | Local H-Net caches: `HNetStageCache`, `HNetCaches`, `CacheTensors` impls, `select_rows`, `gather_rows`, `merge_rows`. |
| `HNSHP` | `src/modules/hnet/shape.rs` | Local serializable shapes: `HNetStageShape`, `HNetShape`, `HNetVocabShape`, init and `muon_plan`. |
| `HNNET` | `src/modules/hnet/network.rs` | Local vocab network: `HNetVocabNetwork`, `forward_opened`, `prime`, `step`, `start_emb`. |
| `HNTST` | `src/modules/hnet/tests.rs` | Local H-Net tests: forward/step parity, windows, right padding, zero-chunk skip, gradients, `cache_detach`. |
| `MODRS` | `src/modules/mod.rs` | Core block traits: `Block`, `CausalBlock`, `BlockConfig`. |
| `CACRS` | `src/modules/cache.rs` | Core cache traversal: `CacheTensors`, `TensorZip`, `cache_detach`, batch-on-axis-0 contract. |
| `GLOS` | `GLOSSARY.md` | Project glossary: **Chunk**, **Chunk boundary**, **Stage**, **Router**, **Inner H-Net**, **Start embedding**. |

`CHK1`, `CHK2` and `CHK3` are throwaway scripts. This note gives all their results
that it uses. Run them with `python3 -I`.

## 1. The original H-Net (LH-Net)

Cartesia calls the original model "LH-Net", where L means "lazy" or
"lookahead". The post says that it draws chunk boundaries "only after it sees
the start of the next chunk" (`P1:471`). This section checks that reading
against the paper and the code, and the reading holds. The router compares byte
`t−1` with byte `t`, and `b_t = 1` starts a chunk at `t`. So the router knows
that a chunk ends at `t−1` only at byte `t`.

This is not a leak. Each `p_t` depends only on bytes `≤ t` (`HNM:270`,
`HNM:271`). "Lookahead" names a delay of one byte: the router closes a chunk
only after it reads the first byte of the next chunk.

### Router

- Inputs at byte `t`: `x̂_{t−1}` and `x̂_t`. The paper computes
  `p_t = ½(1 − cos(q_t, k_{t−1}))`, with `q = W_q x̂` and `k = W_k x̂`, and
  `b_t = 1{p_t ≥ 0.5}` (`HNM:115`). It sets `p_1 = 1.0` "by definition"
  (`HNM:117`).
- `b_t = 1` means that byte `t` is the first byte of a new chunk (`HNM:118`,
  `HNM:124`). The previous chunk ends at `t−1`.
- The code takes `q` from `x̂_{t−1}` and `k` from `x̂_t` (`DC:86-90`). This
  swaps the roles of the paper. Both maps are learned and start at the
  identity (`DC:53-57`), so the swap does not change what the router can learn.
- The code forces `p = 1.0` at the first position of each sequence
  (`DC:94-100`) and in the first step (`DC:150-154`). Each stage has its own
  router (`HNPY:97-98`), so each stage forces its first position.
- The code sets `b_t` with an argmax over `(1−p, p)` (`DC:102-106`). At
  `p = 0.5` exactly, the argmax gives `b_t = 0`. The paper writes `≥ 0.5`. The
  two differ only at that one value.
- A later byte: the router reads no byte after `t`. But it closes the chunk that
  ends at `t−1` only when it reads byte `t`.
- Data check: the LH-Net data of the chunk viewer starts a chunk at byte 0 in
  all 96 examples that have LH-Net data (`CHK1`). This agrees with the forced
  first position.

### Downsampler

- It keeps `x̂_t` where `b_t = 1`, so it keeps the first byte of each chunk
  (`HNM:124`, `DC:175`, `DC:188-199`). The kept byte is the decision byte.
- It applies the same selection to `p`, which gives `P_j` (`HNM:125`).
- The kept vector `x̂_{s_j}` of chunk `j` depends on bytes `≤ s_j`. It holds
  all of chunk `j−1` and the first byte of chunk `j`.
- The paper treats the vector so in its distillation. It matches the vector at
  the first byte of a token with "the previous token's embedding"
  (`HN/supplementary/supplementary.tex:116`). It also says that a token start
  often needs "the next character" (`HN/supplementary/supplementary.tex:131`).

### Dechunk and smoothing

- Smoothing is an EMA over the kept positions:
  `z̄_j = P_j ẑ_j + (1−P_j) z̄_{j−1}` (`HNM:139`). The code runs it with the
  Mamba-2 scan kernel, with `dt = log(1/(1−P))`, `x = ẑ/dt`, `A = −1`, `B = P`
  and `C = 1` (`DC:277-293`). One scan step then gives `(1−P) h + P ẑ`. The
  code clamps `P` to `[1e−4, 1−1e−4]` (`DC:256`).
- The upsampler sets `z̃_t = z̄_{Σ_{k≤t} b_k}` (`HNM:176`). Byte `t` reads the
  smoothed output of the last kept byte `≤ t`, which is its own chunk. The code
  gathers at `cumsum(b) − 1` (`DC:303-308`). The forced first position keeps
  this index at 0 or more.
- The stage then adds `z̃_t · STE(c_t)` and `Linear(x̂_t)` (`HNM:46`,
  `HNM:178`). `c_t = p_t` if `b_t = 1`, else `1 − p_t` (`HNM:164`). `STE`
  gives 1 in the forward pass (`HNM:170`, `HNPY:20-31`, `HNPY:109`).
- Causality: `z̄` of the last kept byte `≤ t` depends only on bytes `≤ t`. So
  the formula is causal for each router whose `b_k` depends only on bytes
  `≤ k`, if the kept byte is the decision byte.

Timeline. The text is `nearby!` with the chunks `[near] [by] [!]`. The split
`near` `by` comes from `P1:477`.

| `t` | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| byte | `n` | `e` | `a` | `r` | `b` | `y` | `!` |
| `b_t` (chunk boundary at `t`) | 1 (forced) | 0 | 0 | 0 | 1 | 0 | 1 |
| router reads | `x̂_1` | `x̂_1, x̂_2` | `x̂_2, x̂_3` | `x̂_3, x̂_4` | `x̂_4, x̂_5` | `x̂_5, x̂_6` | `x̂_6, x̂_7` |
| kept vector | `x̂_1` | | | | `x̂_5` | | `x̂_7` |
| `z̃_t` | `z̄_1` | `z̄_1` | `z̄_1` | `z̄_1` | `z̄_2` | `z̄_2` | `z̄_3` |
| inner context | `n` | `n` | `n` | `n` | `nearb` | `nearb` | `nearby!` |
| decoder predicts | `e` | `a` | `r` | `b` | `y` | `!` | next |

- The chunk `[near]` ends at byte 4. The router knows this at byte 5, after it
  reads `b`.
- The kept vector of `[by]` is `x̂_5`. It holds `near` and the first byte `b`.
- At byte 4, the decoder predicts `b`, the first byte of the next chunk. Its
  inner context is `n` only.

### Ratio loss

- `L_ratio = N/(N−1) · ((N−1)·F·G + (1−F)·(1−G))`, with `F` the mean of `b_t`
  and `G` the mean of `p_t` (`HNM:204`, `HNM:206`). `F` has no gradient, so the
  loss acts through `G` (`HNM:207`).
- When `F = G`, the minimum is 1, at `F = G = 1/N` (`HNM:209`). The total loss
  is `L_AR + α Σ_s L_ratio^s`, with `α = 0.03` (`HNM:215`, `HNM:216`).
- The code computes the loss for each device or minibatch (`TRAIN:13-40`,
  `TRAIN:20-21`). `F` is the mean of the masked `b`, and `G` is the mean of `p`
  (`TRAIN:30-35`). The forced first position (`p = 1`, `b = 1`) counts in both.
- The target `1/N` is the count of kept bytes per byte of the stage input.

### Step inference

The cache of a stage has five parts (`HNPY:34-40`): the encoder, the router,
the inner H-Net, the smoothing and the decoder. The paper calls the router and
smoothing parts the "DC state" (`HNM:280-283`).

- Router cache: the code keeps `x̂_{t−1}` and a flag `has_seen_tokens`
  (`DC:21-32`). The paper names the key `k_{t−1}` (`HNM:282`).
- Smoothing cache: the code keeps the last `z̄` (`DC:35-44`, `DC:333-334`). The
  paper writes "the last `z̃` value" (`HNM:283`).

One step at byte `t` (`HNM:285-291`, `HNPY:302-355`):

1. The encoder step gives `x̂_t`, and `Linear(x̂_t)` gives the residual.
2. The router step computes `p_t` from the cached `x̂_{t−1}` and `x̂_t`. The
   first step forces `p = 1`. The cache then takes `x̂_t` (`DC:140-164`).
3. If `b_t = 1`, the inner H-Net runs one step on `x̂_t` (`HNPY:330-337`).
4. The smoothing step gives `P ẑ + (1−P) z̄_prev` if `b_t = 1`, else `z̄_prev`
   (`DC:315-336`).
5. The stage adds `z̄ · STE(c_t)` and the residual. The decoder step then
   predicts byte `t+1`.

- The inner H-Net runs at the first byte of each chunk. The decoder uses its
  output at the same byte, so the step adds no delay after the decision.
- The content of chunk `j−1` reaches the inner H-Net at byte `s_j`, one byte
  after the chunk end. The vector also holds that byte.
- The prefill runs the forward pass and fills each cache (`DC:111-128`,
  `DC:310-311`). It asserts a chunk boundary at the first position
  (`DC:252-254`).
- The generation script puts a BOS byte in front of the prompt (`GEN:76`,
  `../py/goombalab/hnet/hnet/utils/tokenizers.py:17`). It uses one row
  (`GEN:81-83`).
- The step runs the inner H-Net only on the rows with `b_t = 1`
  (`HNPY:330-337`). The paper names batched stepping as a difficulty
  (`HN/sections/4_discussion.tex:23`).

## 2. Cartesia's new H-Net (end marking)

What the sources give:

- **Stated**: LH-Net "aims to draw chunk boundaries only after it sees the start
  of the next chunk". This hurts next-byte prediction and the modeling of
  "multiple hierarchies" (`P1:471`). No post describes the new router.
- **Data**: the chunk viewer marks the last byte of each chunk in all 110
  examples (`CR:42-43`, `CR:77-78`). The page labels such a byte "ends here".
  It labels an open last chunk "unfinished (no boundary yet)"
  (`CB/chunk-viewer.DgOfYZfS.js:5`).
- **Data**: Fig 9 encodes chunk starts, but its chunks also end at a space. At
  the last step, each of the 234 spaces of its text ends a stage-0 chunk
  (`CHK2`).
- **Inference**: the new router decides at byte `t` that a chunk ends at `t`,
  from bytes `≤ t`. The contrast in `P1:471` implies this. No line states it.

### Router

- **Data**: in 101 of 110 examples, a byte ends a stage-0 chunk when its `p0`
  is above 0.5. The 49 other bytes have `p0 = 0.500`, a rounding (`CHK1`). So
  `p_t` is the probability that byte `t` ends a chunk.
- **Data**: in the 9 Greek, Russian and Persian examples, 748 lead bytes of
  two-byte characters have `p0 > 0.5` and no chunk end (`CHK1`,
  `CR:98-102`). In the other examples, 920 chunk ends fall inside a character.
  The data does not explain the 748 bytes.
- **Data**: `p0` at byte 0 goes from 0.0 to 1.0. It is 1.000 in 1 of 110
  examples, and byte 0 ends a chunk in 31 (`CHK1`). So the shown text has no
  forced chunk end at byte 0. A BOS byte before the text can still have one.
  The data does not show a BOS byte.
- **Data**: the stage-1 ends are a subset of the stage-0 ends in all 110
  examples. `p1 ≥ 0.5` agrees with a stage-1 end at 94,532 of 94,556 stage-0
  chunks. Of the 24 others, 9 have `p1 = 0.500`. The other 15 are the Russian
  stage-1 ends with `p1 < 0.5`, where chunk `k−1` has `p1 ≥ 0.9` (`CHK1`,
  `CR:100-102`).
- **Data**: the 96 examples with LH-Net data have 36,810 spaces before a
  non-space byte. The new H-Net ends a chunk at 35,659 of them (96.9 %). LH-Net
  starts a chunk at 23,873 of them (64.9 %), and at the byte after 15,206 of
  them (41.3 %) (`CHK1`).
- **Inference**: two router forms fit the data. Both read only bytes `≤ t`.
  - R1: the cosine router of the paper, with `b_t = 1` read as "byte `t` ends a
    chunk". At a space, the change shows at the space itself. So R1 gives
    `Ever␣`.
  - R2: a predictor on `x̂_t` alone, `p_t = f(x̂_t)`, that predicts a new unit at
    byte `t+1`. The paper's ablation "w/o cosine routing" uses this form. It was
    worse in the LH-Net design (`HN/sections/3_experiments.tex:187`,
    `HN/sections/3_experiments.tex:193`, `HN/sections/3_experiments.tex:195`).
- **Inference**: at a chunk end with no delimiter (`wonder|ed`), both forms
  must predict that byte `t+1` starts a unit. Static data cannot decide between
  them, because both give one `p_t` per byte. Code, weights or a stated
  ablation can decide.
- **Stated**: "If there is a repeating phrase, we can easily expect what would
  come next", and the H-Net then draws "very large chunks" (`P1:488`).
  **Inference**: this fits a router that uses the predictability of the next
  bytes. It does not decide between R1 and R2.

### Downsampler

- **Inference**: it keeps `x̂_t` at each chunk end. The kept byte is the
  decision byte, as in LH-Net. The kept vector holds the whole chunk and no
  byte of the next chunk.
- **Data**: Fig 1 is an illustration, not a model run. Its server markup
  colors bytes 1, 4, 8, 11 and 16 of `The_end_of_tokens` with the colors of the
  five stage-0 chunk vectors. The two stage-1 vectors have the colors of bytes 4
  and 11 (`CRAW:60`).
- **Inference**: read as chunk ends, Fig 1 gives the stage-0 chunks
  `[T] [he_] [end_] [of_] [token]` and an open `[s]`. It gives the stage-1
  chunks `[The_] [end_of_]` and an open `[tokens]`. Read as chunk boundaries,
  stage 1 has no chunk at its first position. The LH-Net code never makes that
  (`DC:94-96`, `HNPY:97-98`). So the figure fits the end reading.

### Dechunk and smoothing

- **Inference**: when the kept byte is the decision byte, the paper's formula
  `z̃_t = z̄_{Σ_{k≤t} b_k}` (`HNM:176`) stays causal with `b` read as a chunk
  end. This is variant (A). Byte `t` reads the output of the last chunk that
  ends at `t` or before.
  - A byte inside chunk `j` reads chunk `j−1`. The end byte of chunk `j` reads
    chunk `j`. This is the shift of one chunk, but the formula does not change.
  - The bytes before the first chunk end read an initial vector `z̄_0`. It can
    be a zero vector, a learned vector, or the output of a forced chunk end at a
    BOS byte. The gather at `cumsum(b) − 1` (`DC:303-308`) gives −1 there. So a port puts
    `z̄_0` in front and gathers at `cumsum(b)`.
- **Inference**: a variant (B) sets `z̃_t = z̄_{Σ_{k<t} b_k}`. Each byte reads
  the chunk before its own chunk. This gives the inner step one byte of slack
  (see [Step inference](#step-inference-1)).
- **Inference**: smoothing needs no change. `z̄_j` depends on `ẑ` and `P` of
  chunk ends `≤ e_j`. `P_j` becomes the confidence that chunk `j` ends at
  `e_j`. `STE(c_t)` needs no change.
- **Stated**: the posts say nothing about smoothing, the STE or the upsampler.

Timeline. The text and the chunks are the same as in section 1.

| `t` | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| byte | `n` | `e` | `a` | `r` | `b` | `y` | `!` |
| `b_t` (chunk end at `t`) | 0 | 0 | 0 | 1 | 0 | 1 | 1 |
| router reads | `≤ 1` | `≤ 2` | `≤ 3` | `≤ 4` | `≤ 5` | `≤ 6` | `≤ 7` |
| kept vector | | | | `x̂_4` | | `x̂_6` | `x̂_7` |
| `z̃_t`, (A) | `z̄_0` | `z̄_0` | `z̄_0` | `z̄_1` | `z̄_1` | `z̄_2` | `z̄_3` |
| inner context, (A) | none | none | none | `near` | `near` | `nearby` | `nearby!` |
| `z̃_t`, (B) | `z̄_0` | `z̄_0` | `z̄_0` | `z̄_0` | `z̄_1` | `z̄_1` | `z̄_2` |
| inner context, (B) | none | none | none | none | `near` | `near` | `nearby` |
| inner context, LH-Net | `n` | `n` | `n` | `n` | `nearb` | `nearb` | `nearby!` |
| decoder predicts | `e` | `a` | `r` | `b` | `y` | `!` | next |

- At byte 4, the decoder predicts `b`. (A) uses the whole chunk `near`. LH-Net
  uses `n` only. (B) has no inner output.
- Inside a chunk (bytes 2, 3 and 5), the inner context of LH-Net holds one
  byte more than (A).
- **Inference**: the inner context of (B) is never larger than that of LH-Net.
  Only the slack of its step can justify (B). The post says that LH-Net hurts
  next-byte prediction (`P1:471`), so (A) is the more probable design. Open
  question 1 checks the hover code of Fig 1 (`CF1`).

### Ratio loss

- **Stated**: the ladder matches the BPE ratio 4.57 "by using a strong
  auxiliary loss" (`P1:155`). The 2-stage model targets "4x and 2x" (`P1:320`)
  and ends at "~7.6×" (`P1:326`). The DNA H-Net has a "target compression ratio
  of 6×" (`P1:543`). No post gives the form or the weight of the loss.
- **Inference**: the `(F, G)` form works with no change. `F` counts the kept
  bytes, and so the inner length. The target stays `1/N`. Two small changes
  apply: no forced first position adds to `F`, and an open last chunk adds no
  kept byte.
- **Inference**: "strong" can mean a larger `α` than 0.03, or another form.
  The data cannot decide.

### Step inference

**Inference**, variant (A). One step at byte `t`:

1. The encoder step gives `x̂_t`.
2. The router step gives `p_t` and `b_t` from its cache and `x̂_t`.
3. If `b_t = 1`, the inner H-Net runs one step on `x̂_t`, and the smoothing step
   updates `z̄`.
4. The stage adds `z̄ · STE(c_t)` and `Linear(x̂_t)`. The decoder step then
   predicts byte `t+1`.

- The cache holds the encoder part, the router part, the inner H-Net part, the
  last `z̄` and the decoder part. The router part is `x̂_{t−1}` for R1, and
  nothing for R2. The last `z̄` is `z̄_0` before the first chunk end.
- The inner H-Net runs at the chunk end, and the decoder uses its output at
  that byte. The latency is 0 bytes. This is the step of LH-Net
  (`HNM:285-291`) with another router.

**Inference**, variant (B):

- The decoder at byte `t` reads the `z̄` from before step `t`. The inner step
  for a chunk end at `t` can run at any time before the decoder step of byte
  `t+1`. For example, it can run in parallel with the encoder step of `t+1`.
- The latency is 1 byte. The cache also holds `x̂_t` of a chunk end that waits
  for its inner step.

**Inference**: in streaming, the router cannot know which byte is the last. So
the last chunk stays open until its chunk end, as the page label "unfinished
(no boundary yet)" shows.

### The kept byte as an option

The user proposes an enum that selects the kept byte: the first byte of a chunk
(now) or the last byte. This subsection checks three hypotheses.

**Hypothesis 1: holds (Inference).** With the cosine router, `b_t = 1` starts
a chunk at `t`, so the chunk end at `t−1` is known at `t`. End selection keeps
`x̂_{t−1}`. Its inner output must not reach byte `t−1`, because the decision,
`P_j = p_t` and `c` depend on byte `t`. The decoder at `t−1` predicts byte `t`.
So end selection on this router needs two changes:

- a shift of one byte between the kept byte and the first byte that reads the
  output.
- a delay of one byte in the step. The inner H-Net runs at byte `t` on
  `x̂_{t−1}`. The router cache already holds `x̂_{t−1}` (`DC:28-32`).

At byte `t`, start selection sends `x̂_t`, which holds one byte more. So end
selection on this router has less inner context at the same byte. A possible
gain is a kept vector with one chunk and no byte of the next chunk. No source
tests this.

The four pairs of router meaning and kept byte:

| Router decides at `t` | Kept byte | First byte that reads the output | Delay | Inner context at that byte |
|---|---|---|---|---|
| chunk boundary at `t` (LH-Net) | `t`, the first byte | `t` | 0 | `≤ t` |
| chunk boundary at `t` | `t−1`, the last byte | `t` | 1 | `≤ t−1` |
| chunk end at `t` | `t`, the last byte | `t` | 0 | `≤ t` |
| chunk end at `t` | `t+1`, the next first byte | `t+1` | 1 | `≤ t+1` |

**Inference**: keep the decision byte. Then the paper's formula needs no shift,
and the step needs no delay. Each other kept byte costs one byte of delay. So
the side of the downsampler pairs with the meaning of `b_t`. An enum that sets
only the kept byte gives the two pairs with a delay. An enum over the router
meaning, with the kept byte equal to the decision byte, gives the two pairs
with no delay.

**Hypothesis 2: holds (Inference).** With an end-marking router, byte `t` reads
the output of the chunk that ends at `t`, with no shift of the formula. This is
variant (A). A byte inside chunk `k` reads the output of chunk `k−1`. The
timeline above shows it.

**Hypothesis 3: holds, with one correction.**

- **Inference**: at a delimiter, both routers can keep the same byte, the
  space. Then both designs compute the same values, and only the display
  differs. LH-Net shows `␣wondered`, and the new H-Net shows `Ever␣`. In both,
  the decoder at the space predicts `w` with the new inner output.
- **Data**: the new H-Net keeps the space at 96.9 % of word starts, and LH-Net
  at 64.9 % (`CHK1`). This is the correction: LH-Net does not always keep the
  space. When LH-Net keeps the first letter after the space, the decoder
  predicts that letter from an older inner output.
- **Inference**: with no delimiter (`wonder|ed`), LH-Net sets `b` at `e` after
  it reads `e`, so it reacts. The end-marking router sets `b` at `r`, so it must
  predict.
- **Inference**: with LH-Net, the byte `e` reads the new inner output first,
  and it predicts `d`. With end marking, the byte `r` reads it first, and it
  predicts `e`.
- **Inference**: so with LH-Net, the decoder predicts the first byte of each
  new chunk from the inner output of the previous kept byte. That output holds
  only the first byte of the chunk that just ended. In the timeline, this is
  byte 4.
- **Inference**: this is one mechanism that fits the stated cost (`P1:471`).
  The post names no mechanism. Inside a chunk, LH-Net holds one byte more. At
  the last byte before a chunk boundary, end marking holds up to the chunk
  length minus one byte more. That byte predicts the start of a new unit, which
  is often the least predictable byte.
- **Inference**, for "multiple hierarchies": take a 2-stage LH-Net. The byte
  before a stage-1 chunk boundary reads the main stack output from the start of
  the previous stage-1 chunk. So the stale span grows to a whole stage-1 chunk.

### The stage-1 collapse of Fig 9

The facts:

- **Data**: stage 1 has one chunk at all 30 recorded steps from 54 to 937, with
  no gap (`CHK2`). The last collapsed step is 937, at 8.75B bytes. The first
  recovered step is 987, at 9.22B bytes, with 4 stage-1 chunks. The data has no
  step between 937 and 987. Stage 1 has 37 chunks at step 1,038 and 155 at step
  1,494.
- **Data**: before the collapse, stage 1 has 98 chunks at step 0, 10 at step 36
  and 2 at step 48 (`CHK2`).
- **Data**: stage 0 also falls. It has 702 chunks at step 54 and a minimum of
  23 at step 343, about 76 bytes per chunk. It rises to 109 at step 937, before
  stage 1 recovers (`CHK2`).
- **Data**: Fig 9 encodes chunk starts, and position 0 is always a start
  (`CR:56-59`). Its starts are the chunk ends plus one, because each space ends
  a chunk. So "one chunk" means no chunk end at a character before the last
  one. A chunk end at the last character does not show.

What the posts say:

- **Stated**: the only text near Fig 9 says that it shows "how the H-Net learns
  from the beginning of training" (`P1:386`). It names no warm-up, curriculum,
  ratio weight or schedule. The bundle of Fig 9 has no such word either (a
  search of `CB/train-dynamics-figure.Cu2Q7Zce.js`).
- **Stated**: Part 3 shows "the larger hierarchical network’s learned chunks"
  (`P1:382`). That run uses the "same WSD schedule with 5B token-equivalents of
  warmup" (`P1:313`).
- **Inference**: at about 4.5 bytes per token-equivalent (`P1:326`), the
  warm-up ends near 22.5B bytes, near step 2,414 (`CHK2`). Then the whole
  collapse falls in the warm-up. At one byte per token-equivalent, the warm-up
  ends near step 546, inside the collapse. The posts do not give the unit.

The paper's ratio loss at `F ≈ 0` (derived from `HNM:204`):

- `L_ratio(F = 0) = N/(N−1) · (1 − G)`.
- `∂L_ratio/∂G = N/(N−1) · (N·F − 1)`. At `F = 0`, or at `F = 1/L` with a forced
  first position, this is about `−N/(N−1)`.
- For each position, `∂(α·L_ratio)/∂p_t ≈ −α·N / ((N−1)·L)`.
- So the loss pushes every `p_t` up by the same gradient, through `G` only. Its
  size does not change with the depth of the collapse. Through
  `p_t = ½(1 − cos)`, it lowers the cosine of each pair of adjacent vectors.
  The positions with the largest `p_t` cross 0.5 first.
- For stage 1 with `N = 2`, the value is `2·(1 − G) > 1`, because `G < 0.5`
  when no `p_t` passes 0.5. For `N > 2`, the value can fall below 1 in a full
  collapse: `N = 4` and `G = 0.45` give 0.73. So the value is not an alarm. But the
  gradient still pushes the stage away from the collapse.
- The main loss reaches `p_t` through `STE(c_t)`, and through `P` at kept
  bytes. Its sign is not fixed. It raises `p_t` where `z̃_t` hurts the
  prediction, and lowers `p_t` where `z̃_t` helps.

Reports and guards in the paper and the code:

- **Stated**: the ratio loss exists to stop "trivial solutions", and one of
  them is "compressing excessively" (`HNM:200`). Without smoothing,
  "compression ratios fluctuate severely" (`HN/sections/3_experiments.tex:191`).
  The paper reports no collapse of the full model.
- **Data**: the ablation figure of the paper plots the ratio of each stage from
  about 10B training bytes on (`HN/fig_img/abl_remove_components.pdf`, read by
  eye). The collapse of the new model ends by 9.22B bytes. So that figure
  cannot show or exclude an early collapse of LH-Net.
- The only guard in the code is the forced first position (`DC:94-96`). It
  keeps one chunk in each sequence. A search of the reference code for
  "collapse" and "warmup" finds nothing.

What a collapsed stage does (**Inference**):

- Start selection: the stage keeps only the forced byte 0. The inner H-Net runs
  on one position, and each byte reads `z̄_1`, which holds byte 0 only. So the
  inner path adds one vector per sequence to each byte. The stage acts as its
  encoder, its residual `Linear` and its decoder, plus that vector.
- End selection with an end-marking router: no chunk ends inside the text. The
  inner H-Net receives no position, and each byte reads `z̄_0`. If `z̄_0` is
  zero, the stage is its encoder, its residual `Linear` and its decoder. If
  `z̄_0` comes from a forced chunk end at a BOS byte, the case is the same as
  start selection.
- So a collapse is almost a safe skip of the stage in both designs. Under end
  marking with `z̄_0 = 0`, it is an exact skip. The outer layers alone can
  lower the early loss, so the model can tolerate the collapse.
- With `z̄_0 = 0`, `z̃_t = 0`, so the main loss gives `p_t` no gradient through
  `STE(c_t)`. Then only the ratio loss pulls the stage out of the collapse.
- In Fig 9, a stage-1 collapse means that the main stack, a 40-layer
  Transformer (`P1:319`), reads at most one position per text. From step 54 to
  step 937, the two outer stages do all the work. Stage 0 recovers first, and
  stage 1 after it. The data does not show the cause of this order.
- A forced chunk end at the last byte: in training, the code knows the last
  position, so a rule can force it. In streaming, the router cannot know the
  last byte. A forced chunk end at an EOS byte is causal, because the router
  reads the EOS byte at its own position.
- **Data**: in the chunk viewer, 103 of 110 texts have a chunk end at the last
  byte, and each of these ends has `p0 ≥ 0.5` (`CHK1`). The other 7 end with an
  open chunk. So the data needs no forced chunk end at the last byte.

### Images in the posts

- **Stated**: H-Nets are "naturally defined for one-dimensional sequential
  data". The authors have "new techniques to apply H-Nets to N-dimensional data
  such as images and videos" (`P1:632`).
- **Stated**: they replace the backbone of JiT, "a standard pixel-space
  flow-matching baseline", with "a multi-dimensional H-Net" (`P1:634`). The
  model "learns both where to chunk and how much to compress" (`P1:634`).
- **Stated**: the 2D H-Net "doesn’t enforce local grouping". It "routinely
  groups disjointed background regions into a single coherent chunk"
  (`P1:634`). The caption of Fig 15 says: "Chunks need not be spatially
  contiguous" (`P1:646`).
- **Stated**: the results are better generation quality and "unsupervised
  semantic concepts" (`P1:632`). The model moves compute across space, denoising
  step and sample (`P1:634`). Fig 15 shows noised images at `t=0.7`, and its
  example "redshank" has "177 chunks" (`P1:642-646`).
- **Stated**: nothing on the input order (raster scan or patches) or the patch
  size. Nothing on the router, the kept position of a chunk, the upsampler or
  the ratio loss. Part 2 has no line on images.
- **Data**: `CR:112-117` did not extract Fig 15 (`vision-chunks-figure`).
  Section 4.1 fetches `CF15` and runs the five-step test (`CHK3`).
- **Inference**: a flow-matching model reads the whole noised image at each
  step. So its router need not be causal, and it gives no evidence on the
  causal kept byte. A chunk that is not contiguous has no first or last
  position in a 1-D order. So its kept position needs another rule, for
  example a pooled vector. No line states the rule.

The input order and the unit:

- **Stated**: the model works in "pixel-space" (`P1:632`, `P1:634`). The post
  uses the word "patches" only for other methods: "token-merging methods that
  rely on the similarity of contiguous patches" (`P1:634`). The caption of
  Fig 15 adds "or homogeneous at the pixel level" (`P1:646`). No line gives the
  order of the positions or the unit (one pixel or one patch).
- **Inference**: in raster order, one run of the sequence is a horizontal
  strip of positions, which can wrap to the next row. It is not a free 2D
  shape. The user sees free 2D shapes in the figure of the page. The
  stated chunk of "disjointed background regions" is not even connected.

Three hypotheses can give 2D chunks:

| Hypothesis | What it predicts | Evidence that decides |
|---|---|---|
| (a) A space-filling order (Hilbert, Z-order, snake), so that one run of the sequence is a compact 2D region. | Each chunk is one run in that order. A Hilbert or snake run is always connected. A Z-order run is a union of aligned square blocks. | Each chunk is one interval of the order. **Inference**: the "disjointed" chunk of `P1:634` goes against (a). One run cannot span regions on both sides of a foreground object, except a Z-order run inside one aligned block. |
| (b) Chunks that are not runs of the sequence: a merge or a cluster of positions. | A chunk can hold positions far apart in each 1-D order. This is another mechanism than H-Net chunking. | Chunks that are many runs in each candidate order, and chunks with more than one connected part. **Inference**: `P1:634` and `P1:646` fit (b). |
| (c) A 2D router or a 2D downsampler: decisions on 2D neighbors, and chunks that grow in 2D. | Chunks are connected 2D regions of any shape, if the growth is local. | Connected chunks that are not one run in any fixed order. **Inference**: a chunk with disjoint parts goes against a local (c). A non-local (c) is the same as (b). |

The test for batch 2 on the data of Fig 15:

1. Find the unit. Find the grid of the chunk labels. If the labels are the same
   on each aligned `k×k` block, the unit is a `k×k` patch.
2. For each candidate order (raster by rows, raster by columns, snake, Hilbert,
   Z-order), flatten the grid of units in that order. Count the chunks that are
   one interval of that order. An order with all chunks as one interval
   supports (a) with that order. Raster gives the case of plain 1-D H-Net
   chunking.
3. For each chunk, count its 4-connected parts on the grid. Chunks with more
   than one part support (b). Connected chunks that fail step 2 for each order
   support a local (c).
4. Count the chunks and the units of each image ("redshank" has "177 chunks",
   `P1:644`). This gives the compression ratio.
5. The data can have a router probability for each unit. Then take the order
   of step 2. In each run of that order, find the unit with the high value: the
   first unit or the last unit.

### Comparison

| Question | LH-Net (paper, code) | New H-Net (end marking) |
|---|---|---|
| Router | `p_t` from `x̂_{t−1}` and `x̂_t` (cosine). `b_t = 1` starts a chunk at `t`. The router closes the chunk that ends at `t−1` only after it reads byte `t`. | **Data**: `b_t = 1` at a chunk end, from `p_t` at that byte. **Inference**: it reads bytes `≤ t`. The form is not known: R1 (cosine) or R2 (predictor). |
| Downsampler | It keeps the first byte of a chunk. The kept vector holds the previous chunk and one byte. | **Inference**: it keeps the last byte. The kept vector holds only the chunk. **Data**: the colors of Fig 1 fit this. |
| Upsampler and smoothing | Byte `t` reads the last kept byte `≤ t`, which is its own chunk. EMA over the kept bytes. | **Inference**: (A) the same formula. A byte inside chunk `k` reads chunk `k−1`, and the end byte reads chunk `k`. (B) each byte reads the previous chunk. The EMA does not change. `z̄_0` before the first chunk end. |
| Ratio loss | `(F, G)` form, target `1/N`, `α = 0.03`. The forced first position counts. | **Stated**: "a strong auxiliary loss" toward a target. **Inference**: the `(F, G)` form and its target work with no change. |
| Step inference | The inner H-Net runs at the first byte of a chunk, and the decoder uses its output at that byte. The content of a chunk arrives one byte after its end. | **Inference**: (A) the inner H-Net runs at the chunk end, and the latency is 0. (B) the decoder uses the output at the next byte. The latency is 1, and the inner step can run in parallel. |

## 3. Other published designs

This section answers the five questions for nine published designs. It adds a
sixth item: **the gradient path to the router**, that is, whether the task loss
reaches the boundary decision. The order follows the fit to the question. First
come the learned routers that mark a chunk end or predict the next boundary
(3.1–3.5). Then come a separate model (3.6), a rule (3.7), a heuristic (3.8)
and a fixed shift (3.9).

The words of this section:

- **Stated**: the paper or the code says it. **Inference**: our own reasoning.
- A code citation gives the key and the lines at the pinned commit (for
  example `BOLC:856`, `DTPC/shortening.py:22-48`).
- The **inner model** is the network on the chunk sequence: the `global model`
  of Bolmo and BLT, the `backbone` of HAT, the `shortened` layers of DTP.

**Inference**, over all designs: six designs use variant (A) of section 2.
These are Bolmo, DTP, FLEXITOKENS, BLT, AU-Net and Hourglass. The byte at a
chunk end reads the inner output of its own chunk. A byte inside chunk `k`
reads chunk `k−1`. HAT gives each prediction the same inner context with one
more decoder step. No design uses variant (B).

Dropped leads:

- H-Net++ (`HNPP`, §3.2): each router level reads "a bidirectional GRU", so the
  router reads later bytes.
- ATDC (`ATDC`, Sec. IV): it keeps the router of H-Net and changes only the
  schedule of the target `N` (Eq. 7–8).
- ByteFlow (`BFN`): it selects chunks by a "coding rate" with "Top-K"
  (abstract). **Inference**: a top-K over a sequence reads all its bytes. We did
  not read its method.
- Zonkey (`ZON`): a diffusion model, not an autoregressive model (title).
- Multi-byte prediction (`MBP`): it makes the decoder faster and adds no router
  (abstract).
- "Disentangling Language Modeling and Boundaries" (`DLB`): a position paper on
  the byte and boundary outputs of Bolmo-like models (abstract).
- "The Right Byte First" (`UBE`): small causal predictors of grapheme
  boundaries, with no hierarchy (abstract). See open question 11.

### 3.1 Bolmo: next-boundary prediction in the output head

Bolmo converts OLMo into a byte model (`BOL`, abstract). The OLMo Transformer
is the inner model. One mLSTM layer is the encoder, and four mLSTM layers are
the decoder (`BOL`, §3.1).

1. **Router.** Bolmo has two routers.
   - Prefill. **Stated**: `p_t = ½(1 − cos(W_q ê_{t+1}, W_k ê_t))` (§3.1.1). It
     "has access to one byte of future context" and runs only during prefill
     (§3.1). **Stated** (code): `b_t = 1` makes byte `t` the last byte
     of a chunk, and byte 0 is always a chunk end (`BOLC:384-401`).
   - Decode. **Stated**: Boundary Symbol Fusion doubles the byte vocabulary to
     512. The decoder predicts "the current byte and whether it is followed by
     a boundary" (§3.1.1). **Stated** (code): the symbol that the decoder
     samples at byte `t−1` gives byte `t` and the flag "a chunk ends at `t`"
     (`BOLC:1442-1446`).
   - **Inference**: the decode router is a learned next-boundary prediction. It
     reads bytes `≤ t−1` and samples the flag together with byte `t`.
   - **Stated**: an end-to-end router "is not immediately possible using our
     non-causal formulation" (§3.1.1).
2. **Downsampler.** **Stated**: it keeps "the representation of the last byte
   in every patch" (§3.1). So the kept byte is the chunk end.
3. **Upsampler and smoothing.** **Stated**: each byte adds "the latest available
   patch representation" to a projection of its own byte vector (§3.1). There
   is no smoothing. **Stated** (code): byte `t` reads chunk `cumsum(b)_t − 1`
   (`BOLC:856`). **Inference**: this is the last chunk that ends at or before
   `t`, that is, variant (A).
4. **Ratio loss.** **Stated**: a BCE loss with weight 4 trains the prefill
   router "to emulate the boundaries placed by subword tokenization" (§3.2.1).
   Stage 2 keeps this loss (§3.2.2). For longer chunks, the authors merge
   subword chunks up to a target ratio. The model does not reach that target
   (§5.1).
   - **Inference**: at decode, no loss or threshold sets the count. The sampled
     flag sets it.
5. **Step inference.** **Stated** (code), one step at byte `t` with one row:
   1. The encoder steps on byte `t` (`BOLC:709-727`).
   2. If the flag of `t` is set, the pool keeps `ê_t`, and the inner model
      steps once (`BOLC:670-677`).
   3. The decoder adds the new inner output, or the cached `last_value`. It
      outputs the 512-way symbol of byte `t+1` (`BOLC:824-845`).
   - The cache holds the encoder and decoder states, the inner KV cache,
     `last_h` and `last_value` (`BOLC:638-645`, `BOLC:799-805`). The inner
     model runs at the chunk end. The latency is 0.
   - **Stated** (code): the prefill router cannot decide the last prompt byte.
     So `generate` removes that byte from the prefill. Then it forces the
     decoder to emit that byte, and the decoder chooses the flag
     (`BOLC:1293-1298`, `BOLC:1383-1397`).
   - **Inference** (code): in a batch, the inner model steps only when each row
     is at a chunk end. A row at a chunk end waits for the other rows
     (`BOLC:670-677`, `BOLC:1408-1425`).
6. **Gradient to the router.** **Stated**: none through the boundaries: the
   authors do not backpropagate "through the discrete boundary predictions"
   (§5.1). The prefill router learns from the BCE loss only.
   **Inference**: the flag in the output head learns from the cross-entropy
   loss of the decoder, as the byte does.

**Inference**, a decode timeline. The decoder at byte `t−1` samples (`␣`,
end). At byte `t`, the encoder reads `␣`, and the inner model steps on `ê_t`.
The decoder at `t` reads this new output and predicts byte `t+1`.

### 3.2 Dynamic Token Pooling: a learned end-marking router

DTP (`DTP`) works on characters (§4.1). Its code is `DTPC`.

1. **Router.** **Stated**: `b̂_t = sigmoid(MLP(h_t))`, with `h_t` the output of
   the first Transformer block (Eq. 3). `b_t = 1` sets "a segment boundary
   between elements" `x_t` and `x_{t+1}` (§3.1). **Inference**: the block is
   causal, so the router reads only `≤ t`, and `b_t = 1` ends a chunk at `t`.
   Four variants set `b` (§3.1, §3.3):
   - Gumbel: learned end to end.
   - Entropy: a BCE loss toward the spikes of the model's own entropy. A spike
     at `t` is an entropy larger than at the `k` positions before it (Eq. 6,
     `DTPC/hourglass.py:400-407`). **Inference**: the entropy at `t` is the
     uncertainty about `x_{t+1}`. So the target puts a chunk end before a hard
     character.
   - Unigram: a BCE loss toward the boundaries of a Unigram tokenizer.
   - Whitespace: no router. "predicting a whitespace character is a signal to
     close the group in the next iteration" (§3.1.4).
2. **Downsampler.** **Stated**: it pools a chunk "by averaging" (§3.2). The code
   puts a learned null group first and drops the open last chunk
   (`DTPC/shortening.py:51-79`).
3. **Upsampler and smoothing.** **Stated**: `u_t = s'_m` with
   `m = Σ_{i≤t} b_i` (§3.2). Index 0 is the null group. `u_t` adds to the
   residual `h_t`. There is no smoothing.
   - **Inference** (`DTPC/shortening.py:22-48, 82-100`): the byte at a chunk end
     reads its own chunk, and a byte inside chunk `k` reads chunk `k−1`. This is
     variant (A).
4. **Ratio loss.** **Stated**: for Gumbel, a Binomial prior on the boundary
   count, `−log Binomial(Σ_t b_t; T, α) / T` (Eq. 7,
   `DTPC/hourglass.py:262-277`). The target rate `α` is 0.2, and 0.37 for
   Finnish (§4.2). The BCE variants set the rate by the window `k` or the
   Unigram vocabulary.
5. **Step inference.** **Stated**: the paper gives no step loop.
   - **Inference**: at byte `t`, the first block steps, and the router sets
     `b_t`. The cache adds `h_t` to the sum of the open chunk. If `b_t = 1`, the
     inner model steps once on the mean, and byte `t` reads the new output.
   - **Inference**: the cache holds the sum and length of the open chunk, the
     inner cache and the last inner output. The latency is 0.
6. **Gradient to the router.** **Stated** (code): for Gumbel, a
   `RelaxedBernoulli` sample with `τ = 0.5`, a hard threshold and an STE
   (`DTPC/hourglass.py:244-255`, §4.2). **Inference** (code): the hard `b`
   enters the weights of the pool and of the upsampler through `cumsum(b)`. So
   the task loss reaches the router (`DTPC/shortening.py:4-48`). The entropy and
   Unigram variants use a threshold with no STE. So only the BCE loss reaches
   their router (`DTPC/hourglass.py:256-258`).

### 3.3 FLEXITOKENS: DTP with a band on the rate

FLEXITOKENS (`FXT`) uses the shortening code of DTP (`FXTC/src/model/shortening.py`).
So its router, downsampler, upsampler, step and gradient are those of DTP with
Gumbel. Only the ratio loss changes.

1. **Router.** **Stated** (code): `sigmoid(MLP(h_t))` on the output of the first
   causal layers, with a Gumbel sample (`FXTC/src/model/fxt.py:242-269`). The
   layers use a causal mask (`fxt.py:475`).
2. **Downsampler.** The mean, as in DTP.
3. **Upsampler and smoothing.** Variant (A), as in DTP.
4. **Ratio loss.** **Stated**: the loss defines a range of rates, not one fixed
   rate (`FXT`, abstract). **Stated** (code): for each sequence, with
   `r = Σ_t b_t / T`, the loss is `max(0, r − p) + max(0, p − sσ − r)`
   (`fxt.py:306-318`).
   - **Stated** (code): `p` and `σ` are a rate and its standard deviation for
     each script. They are training arguments
     (`FXTC/src/train/train.py:175-178, 404-406`). The default is `s = 3`
     (`fxt.py:363`).
   - **Inference**: the loss is 0 inside the band `[p − sσ, p]`.
5. **Step inference.** As in DTP.
6. **Gradient to the router.** As in DTP with Gumbel: a sample, a threshold and
   an STE (`fxt.py:252-262`).

### 3.4 SOMBRERO: a causal router trained toward next-byte surprisal

SOMBRERO (`SOM`) is an H-Net with another router, another smoothing and one
more loss.

1. **Router.** **Stated**: "a linear projection with sigmoid probabilities" on
   the encoder output at each byte (§3.2). The encoder is a Mamba-2 block.
   **Inference**: so `p_t` reads only bytes `≤ t`.
   - **Stated**: the CAB loss is `(1 − sg[P_{t+1}] − p_t)²`, with
     `P_{t+1} = p_θ(x_{t+1} | x_{1:t})` (§3.4).
   - **Inference**: the target of `p_t` is the surprisal of the next byte. So
     the router learns to set `b_t = 1` at the byte before a hard byte. This is
     a learned next-boundary prediction.
2. **Downsampler.** **Stated**: for `b_i = 1`, the chunk output "is derived
   solely from" `x^E_{1:i}` (§3.1). **Inference**: the kept byte is the
   boundary byte, as in LH-Net. The paper does not give the aggregator.
3. **Upsampler and smoothing.** **Stated**: a smoothing at the byte level. Each
   chunk output repeats over its span, then
   `x^b_i = c_i x^k_i + (1 − c_i) x^b_{i−1}` (§3.3). "a chunk starting on a
   character indicates that the prediction of this character was still part of
   the last chunk" (App. D).
   - **Inference**: byte `t` with `b_t = 1` reads its own kept vector and
     predicts byte `t+1` with it.
   - **Inference**: with CAB, this is the timing of BLT. The inner output at `t`
     holds bytes `≤ t` and serves the hard byte `t+1`. The kept byte is the
     decision byte, so the start and the end readings compute the same values
     (section 2, hypothesis 3).
4. **Ratio loss.** **Stated**: the ratio loss of H-Net, with weight 1.0, not
   0.03, toward a compression of 5.0 (§4.1). The CAB weight is 0.01 (Table 1).
5. **Step inference.** **Stated**: the paper does not describe it. It names
   inference as future work (§5). **Inference**: the same step as LH-Net. The
   inner model runs at the boundary byte, and the latency is 0.
6. **Gradient to the router.** **Stated**: the task loss reaches the router
   through the confidences `c_i` of the smoothing (Fig. 1, §3.4). The CAB loss
   and the ratio loss also act on `p_t`.

### 3.5 HAT: next-boundary prediction with an end-of-word symbol

HAT (`HAT`) splits at whitespace in training. Its decoder predicts the end of a
word at inference.

1. **Router.** **Stated**: training splits "at Unicode whitespace characters,
   which are appended to the previous word" (§2). At inference, the decoder
   emits `[W]`, and `[W]` ends the word (§2.2). **Inference**: the decoder at
   the last byte `t` of a word predicts `[W]` from bytes `≤ t`. This is end
   marking by a learned prediction, with whitespace labels.
2. **Downsampler.** **Stated**: a bidirectional encoder reads `[W]` and the
   bytes of one word. Its output at `[W]` stands for the word (Eq. 1–2).
   **Inference**: the encoder reads only complete words, so it reads no byte
   after the chunk end. It is a learned pool, not a kept byte.
3. **Upsampler and smoothing.** **Stated**: the inner output `p^i` of word `i`
   goes with the byte embeddings of word `i+1` into the decoder, which predicts
   word `i+1` (Eq. 3–4). There is no smoothing.
   - **Inference**: each byte of word `i+1` reads `p^i`. The first byte of word
     `i+1` comes from `p^i` alone. Each prediction receives the inner context of
     variant (A).
4. **Ratio loss.** **Stated**: none. The splitter sets the count (§2).
5. **Step inference.** **Stated**: a nested loop. The decoder runs once for each
   byte. After `[W]`, the encoder reads the word, and the inner model runs once
   (§2.2).
   - **Inference**: the cache holds the inner KV cache and the decoder state of
     the current word. The latency is 0 bytes, but each word costs one more
     decoder step for `[W]`. The fusion of Bolmo removes this step.
6. **Gradient to the router.** **Stated**: no learned router. The split is fixed
   (§2.1). **Inference**: the `[W]` prediction learns from the cross-entropy
   loss of the decoder.

### 3.6 BLT: a separate entropy model

1. **Router.** **Stated**: a separate small byte LM gives the entropy `H(x_i)`
   of the next byte from `x_{<i}` (§2.3, Eq. 1). A new patch starts at `i` when
   `H(x_i)` is above a global threshold, or by a rule on
   `H(x_i) − H(x_{i−1})` (§2.3, Fig. 4). Patching "cannot assume access to
   future bytes" (§2.4).
   - **Inference** (`BLTP:339-389`): the entropy at byte `t` is the uncertainty
     about byte `t+1`. So the router decides at `t`, from bytes `≤ t`, that the
     chunk ends at `t`. This is end marking by a separate model.
2. **Downsampler.** **Stated**: cross-attention from each chunk query to the
   bytes of its chunk only. The query starts from a pool of these bytes
   (§3.2.2), a max pool (§4.8). The kept vector holds all bytes of the chunk.
3. **Upsampler and smoothing.** **Stated**: the decoder uses the bytes as queries
   and the inner outputs as keys and values (§3.3.1). **Stated** (code): the
   decoder drops the first chunk from the chunk ids, and byte `t` attends to
   one inner output only (`BLTC:119-139`, `BLTC:236`, `BLTC:1014-1039`).
   **Inference**: byte `t` reads the last chunk that ends at or before `t`.
   This is variant (A). There is no smoothing.
4. **Ratio loss.** **Stated**: none. The threshold gives "a desired average
   patch size" (§4.3). A lower threshold at inference gives better task scores
   "at the cost of more inference steps" (§5.2).
5. **Step inference.** **Stated**: at each step, BLT "needs to decide whether
   the current step in the byte sequence is at a patch boundary" (§2.4). This
   decision sets whether the inner model runs.
   - **Inference**: at byte `t`, the entropy model and the encoder step. If the
     entropy is above the threshold, the inner model steps on the chunk that
     ends at `t`. The decoder at `t` reads the new output.
   - **Inference**: the cache holds the cache of the entropy model, the encoder
     outputs of the open chunk and the inner cache. The latency is 0.
6. **Gradient to the router.** **Stated**: none. BLT "uses a separately trained
   entropy model" (§9).

### 3.7 AU-Net: a regex that keeps the last byte

1. **Router.** **Stated**: a fixed regex "splits on spaces", with more words in
   a chunk at each deeper stage (§2.2). The split must be "stable to rightward
   insertion" (§2.2).
   - **Stated** (code): the configs use the `word` strategy
     (`AUNC/configs/2B_2level.yaml:52-55`). Its pattern `(\S+?\s){gs}` marks
     the trailing whitespace of each group of `gs` words. The pattern also
     marks the first byte of each number or punctuation run
     (`AUNC/data/regex_cutting.py:77, 111-117`).
   - **Stated** (code): at generation, the regex runs on the byte buffer and
     returns the mark of the new byte (`regex_cutting.py:163-170`).
   - **Inference**: the router decides at the space, from bytes `≤ t`, that the
     chunk ends there.
2. **Downsampler.** **Stated**: pooling "simply selects the vectors at the
   positions specified by the splitting function" (§2.1.1). **Inference**
   (code): the kept byte is the trailing space, that is, the chunk end.
3. **Upsampler and smoothing.** **Stated**: "we duplicate each coarse vector to
   match the length of the following segment", with one linear map for each
   position in the segment (§2.1.1). In Fig. 2, the vector of `SAT␣` helps to
   predict `ON␣`. There is no smoothing.
   - **Stated** (code): byte `t` reads coarse vector `cumsum(mask)_t − 1`. Its
     linear map uses the offset of `t` from the kept byte, modulo 16
     (`AUNC/hierarchical.py:308, 368-378`).
   - **Inference**: this is variant (A).
4. **Ratio loss.** **Stated**: none. The regex sets the count. Each stage has a
   maximum length, and longer sequences are cut (§3.1).
5. **Step inference.** **Stated**: "the byte-level stage is active at every
   step, while deeper stages activate less frequently". Each stage caches "the
   latest vector at the output of each stage" (§2.1.2). **Inference**: the inner
   stage runs at the space, and the latency is 0.
6. **Gradient to the router.** **Stated**: none. A learned split is future work
   (§2.2). **Stated** (code): the option `lambda_level` adds a head that
   predicts the mark of the next byte, and generation can use it in place of
   the regex. Its default is 0 (`hierarchical.py:48, 573-579`,
   `AUNC/generate.py:211-217`).

### 3.8 SpaceByte: a heuristic that keeps the decision byte

1. **Router.** **Stated**: a byte is "spacelike" if it is not a letter, a number
   or a UTF-8 continuation byte (§2). The inner blocks run on a spacelike byte
   that does not follow another spacelike byte, and on BOS (Listing 1).
   **Inference**: the rule reads bytes `t−1` and `t` only.
2. **Downsampler.** **Stated**: the inner blocks receive the activation of that
   byte, with no pool (Listing 1).
3. **Upsampler and smoothing.** **Stated**: the inner output adds to the
   activation of the same byte, with no shift (Listing 1). **Inference**: the
   later bytes read it only through the attention of the last local blocks. So
   a byte does not read one fixed inner output. It reads the kept bytes in its
   local window.
4. **Ratio loss.** **Stated**: none. A context has at most `T_global` inner
   positions. In training, the targets in the extra chunks do not count
   (App. A).
5. **Step inference.** **Stated**: the paper gives no step loop. Generation
   stops at the maximum count of bytes or of chunks (App. A). The variable
   spacing "makes it more challenging" to batch the sampling (§7).
   **Inference**: the inner blocks run at the spacelike byte, and the latency is
   0.
6. **Gradient to the router.** **Stated**: none. The rule is fixed (§2).

### 3.9 Hourglass: a fixed shift

1. **Router.** **Stated**: none. A fixed factor `k` sets the chunks (§2.1).
2. **Downsampler.** **Stated**: the mean or a linear map over `k` positions, or
   attention pooling (§2.1).
3. **Upsampler and smoothing.** **Stated**: the model applies "another shift
   right by k−1 tokens, directly before any shortening" (§2.2, Alg. 1). The
   upsampler repeats each vector `k` times, or uses a linear map (§2.3).
   **Inference**, with `k = 3` and the inputs after the shift of the LM: group
   `j` holds positions `3j−2 … 3j`, and position `t` reads group `⌊t/3⌋`.

   | Position `t` | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
   |---|---|---|---|---|---|---|---|
   | Group read | 0 = (pad, pad, 0) | 0 | 0 | 1 = (1, 2, 3) | 1 | 1 | 2 = (4, 5, 6) |

   So the chunk ends are the multiples of `k`, and each end reads its own chunk.
   This is variant (A) with a fixed rule.
4. **Ratio loss.** **Stated**: none. `k` is fixed.
5. **Step inference.** **Stated**: the paper does not describe it.
   **Inference**: the shortened layers run at each multiple of `k`, and the
   latency is 0.
6. **Gradient to the router.** None: there is no router.

### Comparison of all designs

| Design | Router at byte `t` | Downsampler | Upsampler and smoothing | Ratio loss | Step inference | Gradient to the router |
|---|---|---|---|---|---|---|
| LH-Net | Learned cosine on `x̂_{t−1}`, `x̂_t`. `b_t = 1` starts a chunk. | First byte. | Last kept byte `≤ t`. EMA. | `(F, G)` form, target `1/N`. | Inner H-Net at the first byte. Latency 0. | `STE(c_t)` scales `z̃_t`, and `P_t` sets the EMA (`HNM:139`, `HNM:169-178`). |
| New H-Net | `b_t = 1` at a chunk end. Form not known. | Last byte (Inference). | (A) or (B). EMA. | "a strong auxiliary loss". | (A): latency 0. (B): latency 1. | Not stated. |
| Bolmo | Prefill: cosine on `ê_t`, `ê_{t+1}` (lookahead). Decode: a flag in the 512-way output at `t−1`. | Last byte. | (A). No smoothing. | BCE toward subword chunk ends. | Inner model at the chunk end. Latency 0. A batch waits for each row. | None. BCE on the prefill router, CE on the flag. |
| DTP | Learned MLP on `h_t`. `b_t = 1` ends a chunk. | Mean. | (A), with a null group. | Binomial prior, `α = 0.2`. BCE in other variants. | Inference: inner model at the chunk end. Latency 0. | Gumbel and STE through the pool weights. |
| FLEXITOKENS | As DTP. | Mean. | (A). | Band `[p − sσ, p]` on the rate. | As DTP. | As DTP. |
| SOMBRERO | Linear on `x^E_t`. CAB toward the surprisal of `x_{t+1}`. | Boundary byte. | Own chunk. EMA at the byte level. | H-Net form, weight 1.0, and CAB. | Inference: as LH-Net. Latency 0. | CE through `c_i`, CAB, ratio loss. |
| HAT | Whitespace in training. `[W]` output at decode. | `[W]` output of a word encoder. | `p^i` for the bytes of word `i+1`. | None. | Inner model after `[W]`. One more decoder step for each word. | None. CE on `[W]`. |
| BLT | Separate entropy LM: entropy of `x_{t+1}` above a threshold. | Cross-attention over the chunk. | (A). No smoothing. | Threshold for a mean chunk size. | Entropy model at each byte. Inner model at the chunk end. Latency 0. | None. |
| AU-Net | Regex: trailing space. | Last byte (the space). | (A), a linear map for each offset. | None. Cut at a maximum length. | Inner stage at the space. Latency 0. | None. Optional mark head. |
| SpaceByte | Rule on bytes `t−1`, `t`. | The spacelike byte. | Same byte, then local attention. | Cap `T_global`. | Inner blocks at that byte. Latency 0. | None. |
| Hourglass | Fixed `k`. | Mean, linear map or attention over `k`. | Shift `k−1`, (A) at multiples of `k`. | Fixed. | At multiples of `k`. Latency 0. | None. |

## 4. Images

Images sit on a 2D grid, not a 1-D byte stream. Diffusion models and
autoencoders read the whole image at once, so their routers need not be causal.
A causal pixel classifier reads pixels in 1-D order and has no decoder. This
section runs the five-step test on Cartesia Fig 15 (`CF15`) and reviews HiT
(`HIT`) and nvSubquadratic (`NVSQ`). It also analyzes the router gradient path
without a dechunk and inspects two local MNIST hosts (`MCLS`, `MAE`).

### 4.1 Cartesia Fig 15: the five-step test

`CF15` holds all data for `vision-chunks-figure` inline in its bundle, with no
dynamic data import. `CHK3` reads `CF15` as text and runs the five-step test of
section 2 across all 9 held-out images.

**Data (bundle format).** `CF15` lists 9 WebP images of size `256×256`
(`redshank`, `space shuttle`, `Rottweiler`, `hummingbird`, `rock python`,
`tree frog`, `marmot`, `jeep`, `maraca`). Each entry in array `y` has only three
fields: `l` (base64 little-endian `uint16[1024]`), `c` (a string of length `n`
with digits `0`–`3` for a 4-color SVG fill), and `n` (the chunk count).

1. **Unit and grid (step 1).** **Data**: `CF15` sets `S = 32`, giving a
   `32×32` grid of 1,024 cells (`CHK3`). Each cell covers one `8×8` pixel block
   of the `256×256` image. No image has constant labels on aligned `2×2` or
   `4×4` sub-blocks of the `32×32` grid. On all 9 images, chunk labels run from
   `0` to `n−1` in order of first appearance in row-major raster order (`CHK3`).
2. **1-D order contiguity (step 2).** **Data**: across all 9 images, there are
   1,264 chunks: 854 single-cell chunks (trivially 1 interval in every order)
   and 410 multi-cell chunks (`CHK3`). Every tested 1-D order splits most
   multi-cell chunks into multiple intervals.

   | Candidate 1-D order | 1-run all chunks | 1-run multi-cell | Total runs | Mean runs | Max runs |
   |---|---:|---:|---:|---:|---:|
   | `snake_row` | 936 / 1,264 (74.1 %) | 82 / 410 (20.0 %) | 3,267 | 2.58 | 45 |
   | `raster_row` | 935 / 1,264 (74.0 %) | 81 / 410 (19.8 %) | 3,409 | 2.70 | 49 |
   | `hilbert_yx` | 927 / 1,264 (73.3 %) | 73 / 410 (17.8 %) | 3,386 | 2.68 | 49 |
   | `raster_col` | 916 / 1,264 (72.5 %) | 62 / 410 (15.1 %) | 3,747 | 2.96 | 68 |
   | `snake_col` | 916 / 1,264 (72.5 %) | 62 / 410 (15.1 %) | 3,543 | 2.80 | 52 |
   | `hilbert_xy` | 910 / 1,264 (72.0 %) | 56 / 410 (13.7 %) | 3,455 | 2.73 | 52 |
   | `zorder_row` | 895 / 1,264 (70.8 %) | 41 / 410 (10.0 %) | 3,850 | 3.05 | 57 |
   | `zorder_col` | 888 / 1,264 (70.3 %) | 34 / 410 (8.3 %) | 4,015 | 3.18 | 69 |

   **Inference**: these counts refute hypothesis (a) for every tested 1-D order,
   including plain raster 1-D H-Net chunking.
3. **Connected parts on the grid (step 3).** **Data**: on the `32×32` grid, 215
   of 1,264 chunks (52.4 % of the 410 multi-cell chunks) have more than one
   4-connected part (`CHK3`, 1,883 parts total). Under 8-connectivity (allowing
   diagonal neighbors), 166 of 1,264 chunks (40.5 % of multi-cell chunks) still
   split into 1,645 parts total. Every image contains split chunks (7 in `jeep`
   to 49 in `Rottweiler`), with up to 16 four-connected parts in one chunk
   (`tree frog` chunk 2 and `jeep` chunk 12). Even among the 195 multi-cell
   chunks that stay 4-connected, 49 fail all 8 candidate 1-D orders (`CHK3`).
   - **Inference**: disconnected chunks refute a local-only hypothesis (c) and
     support **hypothesis (b)**. A chunk in Fig 15 is a non-local group of grid
     cells, not a 1-D interval or a single local 2D region.
4. **Counts, compression and variation (step 4).** **Data** (`CHK3`): `redshank`
   has 177 chunks, which matches `P1:644`. Across the 9 images (9,216 cells
   total), the model makes 1,264 chunks, for a mean compression of 7.29×.

   | Image | Chunks `n` | Ratio | 1-cell | Multi-cell | Largest chunk | 4-conn `> 1` part | 8-conn `> 1` part |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `redshank` | 177 | 5.79× | 135 | 42 | 210 (20.5 %) | 16 (max 12) | 9 (max 8) |
   | `space shuttle` | 361 | 2.84× | 296 | 65 | 289 (28.2 %) | 25 (max 12) | 20 (max 6) |
   | `Rottweiler` | 154 | 6.65× | 64 | 90 | 75 (7.3 %) | 49 (max 6) | 43 (max 6) |
   | `hummingbird` | 105 | 9.75× | 50 | 55 | 265 (25.9 %) | 41 (max 9) | 22 (max 6) |
   | `rock python` | 137 | 7.47× | 92 | 45 | 291 (28.4 %) | 15 (max 14) | 10 (max 11) |
   | `tree frog` | 87 | 11.77× | 44 | 43 | 310 (30.3 %) | 29 (max 16) | 26 (max 11) |
   | `marmot` | 34 | 30.12× | 10 | 24 | 484 (47.3 %) | 20 (max 9) | 18 (max 6) |
   | `jeep` | 61 | 16.79× | 47 | 14 | 312 (30.5 %) | 7 (max 16) | 7 (max 11) |
   | `maraca` | 148 | 6.92× | 116 | 32 | 271 (26.5 %) | 13 (max 13) | 11 (max 9) |

   Chunk count varies by 10.6× across the 9 samples (34 for `marmot` versus 361
   for `space shuttle`). `CF15` stores one snapshot per image (the caption gives
   `t = 0.7`, `P1:646`), with no denoising-step series.
5. **Router probabilities (step 5).** **Data**: `CF15` stores no router
   probabilities, no weights and no kept-cell index. It stores only the hard
   chunk map `l`, the 4-coloring `c` and the count `n`.

### 4.2 HiT: Hierarchical Diffusion Transformer

HiT (`HIT`, code `HITC`) applies a two-stage H-Net hierarchy to pixel-space
diffusion on top of JiT (`HIT` §3.1, §4.1, `HITC/hnet/model.py:18-50`). Because
the denoiser reads the whole noisy image at once, its router is bidirectional
and non-causal.

1. **Router.** **Stated**: a linear `Conv2d` patch embedder maps a `256×256`
   image with `patch_size = 16` into `N = 256` tokens (`HIT` §4.1,
   `HITC/hnet/config.py:10-11`, `HITC/hnet/model.py:27, 193`). At each grouping
   stage, two learned projections `q_proj` and `k_proj` produce unit-normalized
   vectors `q_i, k_i` and the symmetric pairwise affinity
   `S_ij = ½(q_i^T k_j + q_j^T k_i)` (`HIT` §3.2 Eq. 2,
   `HITC/hnet/grouping.py:260-261, 333-336`). Exact agglomerative average
   linkage merges the pair of groups with highest mean affinity repeatedly and
   retains merges with affinity `≥ τ` (`HIT` §3.2,
   `HITC/hnet/linkage.py:13-73`, `HITC/hnet/grouping.py:24-48`).
   - **Stated**: linkage imposes no spatial locality constraint, so spatially
     disconnected patches can share one group (`HIT` §2, §3.2, §4.4). Two stages
     reduce `N → K_1 → K_2` (`HIT` Eq. 1), and stage 2 runs variable-length
     linkage over each image's actual `K_1` groups
     (`HITC/hnet/grouping.py:390-464`). Group IDs follow first-leaf order
     (`HITC/hnet/grouping.py:39-47`).
2. **Downsampler.** **Stated**: HiT uses soft weighted pooling over all input
   tokens, not single-token selection. For each token `i` and hard group `G_g`,
   HiT computes the mean affinity `e_ig` to members of `G_g`. A softmax over
   groups with temperature `T_r` (default 0.05) then gives `A ∈ R^{N×K}`
   (`HIT` §A.1, `HITC/hnet/config.py:22`, `HITC/hnet/grouping.py:341-350`).
   Column normalization gives `P_ig = A_ig / Σ_j A_jg`, and compact tokens are
   `Z = P^T H` (`HIT` §3.2, `HITC/hnet/grouping.py:351-353`).

   - **Stated**: Table 3 (`HIT` §4.5) compares global soft pooling against
     pooling inside hard groups only. Hard-group pooling worsens FID from 6.61
     to 10.16–10.32.
3. **Upsampler and smoothing.** **Stated**: ungrouping reuses `A` as a soft
   readback, `R = A M(Z)`, then adds a learned skip projection `H W_ℓ^T`
   initialized to the identity (`HIT` §3.2 Eq. 3, App. B.2,
   `HITC/hnet/model.py:44-49, 170-176`, `HITC/hnet/grouping.py:385-387`). There
   is no EMA smoothing and no STE gate.
   - **Stated**: replacing soft readback with hard lookup `r_i = z̃_{g(i)}`
     worsens FID from 6.61 to 7.97 (`HIT` §4.5 Table 3).
4. **Ratio loss.** **Stated**: HiT uses the H-Net `(F, G)` ratio loss summed
   over both stages, with default targets `(2×, 2×)` and weight `λ = 0.01`
   (`HIT` §3.3, §A.2, `HITC/hnet/config.py:21, 24`, `HITC/denoiser.py:38-50`).
   The detached hard retained fraction `f_h = Σ_b K_b / Σ_b N_b` sums across
   the global batch and all devices. The soft retained fraction `f_s` replaces
   each threshold check in the fixed linkage tree with a sigmoid
   `σ((s_{b,m} − τ) / T_b)` (`T_b = 0.1`), giving
   `K̃_b = N_b − Σ_{m=1}^{N_b−1} σ((s_{b,m} − τ) / T_b)` (`HIT` §A.2,
   `HITC/hnet/grouping.py:174-213, 355-359`).

   - **Stated**: before training, HiT calibrates each stage threshold `τ` on
     noisy training samples to match the target ratios. Those baseline
     thresholds stay fixed during training (`HIT` §A.3).
5. **Inference and denoising steps.** **Stated**: HiT samples with a 50-step
   Heun ODE solver (`HITC/denoiser.py:96-136`). With fixed thresholds, group
   memberships and counts vary across samples and across denoising steps `t`
   (`HIT` §3.2, App. D.3).

   - **Stated**: *group guidance* runs the conditional branch with finer
     thresholds and the unconditional branch with coarser thresholds. A
     timestep schedule sets both (`HIT` App. A.6,
     `HITC/denoiser.py:56-83, 120-126`).
6. **Gradient to the router.** **Stated**: the linkage tree and hard partition
   have no gradients (`HITC/hnet/grouping.py:259-261`). Gradients reach `q_proj`
   and `k_proj` through two smooth paths. First, the diffusion loss flows
   through soft pooling `P` and soft readback `A`, both built from live `q, k`
   and group means (`HIT` §3.2, `HITC/hnet/grouping.py:344-353, 385-387`).
   Second, the ratio loss flows through replayed subtree merge scores `s_{b,m}`,
   computed by live prefix sums over the detached DFS leaf order (`HIT` App.
   A.2, `HITC/hnet/grouping.py:156-171, 355-359`).

**Comparison with Cartesia Fig 15.** **Stated**: HiT cites Cartesia's post
(`HIT` §2) and starts from the same JiT pixel-space diffusion baseline (`HIT`
§3.1, `P1:634`). **Data and Inference**: HiT's non-local linkage grouping
matches the patterns that `CHK3` finds in `CF15`. Both show free 2D shapes,
disjoint background regions in one group, first-leaf ID numbering
(`HITC/hnet/grouping.py:39-47`) and wide per-sample compression variation.

Two details differ. HiT uses `16×16` patches (`16×16` grid, 256 tokens on
`256×256` images) with a `4×` two-stage target. `CF15` uses a `32×32` grid
(`8×8` pixel cells, 1,024 units) with a 7.29× mean ratio across its 9 images.
Cartesia does not state whether its vision router uses average linkage, soft
pooling, or another non-local grouping rule (see open question 14).

### 4.3 nvSubquadratic (HyenaND): a native 2D operator

nvSubquadratic (`NVSQ`, code `NVSQC`) is a side source for native 2D
subquadratic operators (hypothesis (c) of section 2).

- **Native N-D operation.** **Stated**: HyenaND replaces 1-D raster scans and
  attention with gated N-D long convolutions (`NVSQ` §1, §3.2 Eq. 3,
  `NVSQC/nvsubquadratic/modules/hyena_nd.py:432-583`):
  `y = RMSNorm(Sigmoid(v) ⊙ (K * RMSNorm(ℓ_2(q) ⊙ SiLU(k))))`. A joint N-D
  SIREN MLP (`f_θ : R^N → R^H`, not a separable axis product) evaluates the
  continuous kernel `K` on the N-D coordinate grid (`NVSQ` §3.2.1 Eq. 4,
  `NVSQC/nvsubquadratic/modules/kernels_nd.py:48-53`).
- **Sample-level input dependence via registers and FiLM.** **Stated**:
  per-token input dependence breaks the FFT path (`NVSQ` §1, §3.2.2). Instead,
  HyenaND prepends `R` learnable register tokens as extra rows above the 2D
  grid. A learnable softmax average `z(x)` over those registers drives a 2-layer
  FiLM MLP that modulates each SIREN hidden layer once per sample (`NVSQ` §3.2.2
  Eq. 5, `NVSQC/nvsubquadratic/modules/film.py:75-160, 264-294`). One N-D FFT
  (`torch.fft.rfft2` / `irfft2` or fused `nSubQ` CUDA kernels) then convolves
  each sample with its own kernel in `O(L log L)` (`NVSQ` §3.2.2, §4,
  `NVSQC/nvsubquadratic/ops/fftconv.py:662-733`).
- **No dynamic chunking or routing.** **Stated**: neither `NVSQ` nor `NVSQC`
  includes a learned router or dynamic chunking. The hierarchical ImageNet
  network uses fixed Swin-style `2×2` patch merging
  (`NVSQC/nvsubquadratic/modules/patch_merging.py:17-62`). The main ImageNet-1K
  table uses no patch merging (`NVSQ` §5.3 Table 3). Pure HyenaND-S reaches
  81.5 % top-1 against ViT-5-Small at 81.8 % on `16×16` patches, saving 51 %
  FLOPs at `4×4` and 82 % at `2×2`. Causal mode supports 1-D inputs only
  (`NVSQC/nvsubquadratic/modules/ckconv_nd.py:741-742`).
- **Relation to hypothesis (c) and 2D H-Nets.** **Inference**: HyenaND is a
  grid-native spatial mixer, not a dynamic chunker. Section 4.1 already refutes
  a local-only hypothesis (c) for Fig 15 because chunks split into disjoint
  parts. A 2D H-Net can still use HyenaND in its outer encoder and decoder on
  the regular 2D grid, avoiding 1-D rasterization before a non-local router.
  Inside the compact stage, dynamic chunks leave the regular 2D grid, so an N-D
  FFT convolution cannot run there without a grid mapping.

### 4.4 Router gradient path without a dechunk

In a full H-Net stage (`HNM:124, 139, 164-179`, `DC:175, 193-199, 256-308`,
`HNPY:109, 264-288`), `ChunkLayer` selects kept positions `{t : b_t = 1}` by
discrete indexing. That gather passes gradients to the selected encoder vectors
`x̂_t`, not to `p_t`. The task loss reaches `p_t` through two paths in the
dechunk and residual merge:

1. `z̃_t · STE(c_t)` (`HNM:164-179`, `HNPY:109, 286-288`), where `c_t = p_t` at
   kept bytes (`b_t = 1`) and `c_t = 1 − p_t` at dropped bytes (`b_t = 0`). This
   path reaches **every** position `t`.
2. The smoothing EMA `z̄_j = P_j ẑ_j + (1 − P_j) z̄_{j−1}` (`HNM:139`,
   `DC:256-294`), where `P_j` gathers `p_t` at kept bytes (`b_t = 1`) only.

**Inference (problem without a dechunk).** When a stage has no dechunk and no
decoder (for example, a classifier that reads the final inner state), both
dechunk paths disappear. Only `L_ratio` differentiates `G = (1/L) Σ p_t`
(`HNM:204`). So the task loss sends zero gradient to `p_t`, and the router has
no task signal telling it which positions to keep.

Four options restore a gradient path to `p_t` without a full decoder at
inference:

| Option | Causal? | Gradient to `b_t = 1` | Gradient to `b_t = 0` | Main trade-off |
|---|---|---|---|---|
| 1. Kept-vector scaling (`x̂_kept · STE(P_j)` or `· P_j`) | Yes | Task loss | Zero from task loss | Dropped bytes receive only `L_ratio` gradient. |
| 2. Downsampled-side EMA (`z̄_j = P_j v_j + (1−P_j) z̄_{j−1}`) | Yes | Task loss (`v_j − z̄_{j−1}`) | Zero from task loss | Same gap on `b_t = 0`, directional contrast on `b_t = 1`. |
| 3. Training-only auxiliary decoder (dechunk + `STE(c_t)` + aux head) | Yes | Aux loss | Aux loss | Full coverage, but aux boundaries may differ from class boundaries. |
| 4. Differentiable soft pooling (DTP/FLEXITOKENS or HiT) | DTP: yes. HiT: no. | Task loss | Task loss | Replaces hard single-byte selection with weighted pooling. |

1. **Scale each kept vector by its probability.** **Inference**: multiplying
   kept vectors by `STE(P_j)` (or plain `P_j`) routes task gradients only to
   kept positions (`b_t = 1`). Every dropped position (`b_t = 0`) is absent from
   the downsampled sequence and receives zero task gradient. The task loss can lower
   a kept byte's `p_t` until it drops below 0.5, but it cannot directly raise a
   dropped byte's `p_t`. New boundaries must come from `L_ratio` pushing `G`
   upward and from shared router weights generalizing across positions. Using
   `STE(P_j)` keeps the forward magnitude at 1.0 (`HNM:189-190`), whereas plain
   `P_j` attenuates low-confidence kept vectors.
2. **Smoothing on the downsampled side.** **Inference**: running the H-Net EMA
   `z̄_j = P_j v_j + (1 − P_j) z̄_{j−1}` (`HNM:139`) on kept encoder outputs
   `v_j = x̂_kept` or inner outputs `v_j = ẑ_j` has the same coverage gap on
   `b_t = 0`, because `P_j` gathers only kept positions (`DC:259, 271-273`).
   Unlike multiplicative scaling, the EMA gives a directional derivative
   `∂z̄_j / ∂P_j = v_j − z̄_{j−1}`, raising `P_j` when chunk `j` improves the
   readout over the carried state and lowering it otherwise. SOMBRERO's
   byte-level EMA (`SOM` §3.3) requires a full-length sequence and cannot run
   without a dechunk.
3. **Small auxiliary decoder.** **Inference**: keep `DeChunkLayer`, `STE(c_t)`
   and a small auxiliary head (for example, next-pixel prediction or
   reconstruction) during training, and drop them at inference. Because
   `STE(c_t)` scales every byte `t` (`HNM:164-179`, `HNPY:109`), both `b_t = 1`
   and `b_t = 0` receive direct gradients. The cost is extra training compute
   and an auxiliary loss whose boundaries (pixel transitions) may not align with
   discriminative features. Surprisal targets (`SOM` §3.4 CAB) or entropy spikes
   (`DTP` §3.1) give a similar training-only signal at all `t` without a full
   decoder.
4. **Soft pooling in the downsampler.** **Stated and Inference**: two published
   designs pass task gradients to **all** positions `t` through the downsampler
   alone, even without a dechunk. In DTP and FLEXITOKENS (`DTP` §3.2,
   `DTPC/shortening.py:4-48`, `DTPC/hourglass.py:244-255`), Gumbel-STE
   boundaries `b` build the chunk-mean weights through `cumsum(b)`, staying
   causal while differentiating both `b_t = 1` and `b_t = 0`. In HiT (`HIT` §3.2
   Eq. 3, `HITC/hnet/grouping.py:348-353`), soft pooling `Z = P^T H` uses live
   `q_i, k_i` for every token, giving all-token task gradients without
   `reconstruct`, though HiT's grouping is non-causal.

### 4.5 Two local hosts for an image example

Implementing an image example is a separate ticket after this note. The repo
already has two MNIST hosts with complementary shapes:

- **`../burn-mamba/examples/mnist-class/` (`MCLS`).** **Stated** (code): a
  causal classifier over `28×28 = 784` z-scored pixels in row-major raster order
  (`MCLS/README.md:3-4`, `MCLS/training.rs:264-270`). It predicts 10 class
  logits from the last position, pixel 783 (`MCLS/model.rs:107-113`,
  `MCLS/training.rs:274-286`). The tuned baseline uses 1 real Mamba-3 layer as 4
  virtual layers (`d_model = 6`, `state_rank = 8`, `Quaternion4D`, Multi-Gate
  residuals, 954 parameters). It reaches about 90 % validation accuracy in 4
  epochs at batch 16 (`MCLS/README.md:17-26`, `MCLS/model.rs:38-118`,
  `MCLS/main.rs:67-93`).
  - **Inference (H-Net mapping)**: `mnist-class` is causal and has **no
    decoder**. Adding an H-Net stage tests causal end selection and a forced
    chunk end at pixel 783 (or a readout on the last kept chunk). It also tests
    a no-dechunk gradient path from section 4.4. Because pixels enter in 1-D
    raster order, chunks are 1-D horizontal runs, not 2D shapes.
- **`../burn-mamba/examples/mnist-ae/` (`MAE`).** **Stated** (code): a
  bidirectional ViT/MAE-style patch autoencoder, not tuned yet (placeholder
  hyperparameters, `MAE/README.md:3-13`, `MAE/model.rs:12-13`,
  `MAE/main.rs:75-77`). Default `model_config` cuts the `28×28` image into `4×4`
  tiles, giving 49 row-major patch tokens of 16 pixels (`AeConfig` defaults to
  `patch = 7`, 16 tokens, `MAE/model.rs:66-87, 197-198, 350-352`). Each half
  runs 1 real bidirectional Mamba-3 layer as 2 virtual layers (`d_model = 6`,
  `Quaternion4D`, `CatLinear` merge). The encoder mean-pools patches to a
  16-wide latent `z` (`--latents`), the decoder FiLM-modulates learned
  positional queries from `z`, and training minimizes pixel BCE loss
  (`MAE/README.md:14-37`, `MAE/model.rs:129-189, 322-353`,
  `MAE/training.rs:380-391`).
  - **Inference (H-Net mapping)**: `mnist-ae` has both an encoder and a decoder.
    So it provides the full H-Net stage shape with dechunk and standard
    `STE(c_t)` plus EMA router gradients. Because both stacks are bidirectional,
    it can host either a 1-D patch-order router or a non-local grouping router
    like HiT (section 4.2). Placing the H-Net stage around the latent bottleneck
    keeps reconstruction end to end while exposing the dechunk path directly.

## 5. Map onto `src/modules/hnet/`

This section audits the current H-Net in `src/modules/hnet/` and maps each
design from sections 1 to 4 onto its files. Every claim tags itself as
**Stated** (from the local Rust code or glossary) or **Inference** (design
reasoning for a port).

### 5.1 Current implementation baseline

The crate implements LH-Net (section 1) in portable Burn tensor ops over two
generic `CausalBlock` families, `E` for encoders and decoders and `M` for the
main stack (`HNMOD:44-51, 254-257`).

- **`src/modules/hnet/routing.rs` (`HNRT`).** **Stated**: `Router` holds two
  bias-free `d_model × d_model` linear maps (`q_proj`, `k_proj`) that start as
  identity matrices (`HNRT:26-49`). `q_proj` maps `x̂_{t−1}` and `k_proj` maps
  `x̂_t`, matching `DC` rather than the swapped `q`/`k` notation of `HNM`
  (`HNRT:11-16, 57-62, 76-79`). `cos_distance` upcasts f16/bf16 to f32, clamps
  `‖v‖²` to `eps²` before `sqrt` (avoiding `0·∞` NaN gradients on zero vectors),
  and clamps `½·(1 − cos)` to `[0, 1]` (`HNRT:86-102`).
- **Forced start and threshold (`HNRT`, `HNMOD`).** **Stated**: `RouterCache`
  holds `last_bd` (the raw encoder output `x̂`, not a key) and `seen_b` (float
  `0` or `1`, so a captured step can assign it in place, `HNRT:105-113`). On a
  fresh row (`seen_b < 0.5`), `probs` forces `p_0 = 1.0` at column 0 and
  `step_prob` forces `p = 1.0` (`HNRT:63-71, 81-82`). A call from a warm cache
  forces no chunk boundary (`HNTST:152-167`). Both `forward` and `step` use the
  strict threshold `p > 0.5`, and `forward` clears `b` to `false` on right
  padding (`HNRT:15-16`, `HNMOD:366-370, 431`).
- **Ratio loss (`HNRT`).** **Stated**: `Routing::fractions` computes `(F, G)`
  over real (non-padded) positions only and clamps the count to at least `1.0`
  (`HNRT:179-191`). `Routing::ratio_loss(target)` computes the paper formula for
  `target > 1.0` (`HNRT:203-209`). `Routing::absent` marks unreachable inner
  stages as all-padded (`HNRT:168-174`).
- **`src/modules/hnet/chunk.rs` (`HNCHK`).** **Stated**: `plan` computes
  `upto_bs = prefix_sum(b_bs, 1)`, copies the per-row counts to the host once
  per stage, and rounds the maximum count `K` up to a multiple of
  `chunk_multiple` (`HNCHK:44-53`). If `K = 0`, `forward_from` skips the inner
  H-Net, keeps `carry_bd` as the only column of `z_all_bkd`, and marks deeper
  stages absent (`HNCHK:54-58`, `HNMOD:376-380`). Otherwise `plan` scatters
  boundary indices into `src_bk` (`[batch, K]`) and builds a right-padding mask
  `pad_bk` when rows differ in chunk count (`HNCHK:60-78`). `gather_positions`
  gathers `x̂` at `src_bk`, and `upsample` gathers `z_all = [carry, z̄_0, …]` at
  `upto_bs` (`HNCHK:81-96`).
- **`src/modules/hnet/smooth.rs` (`HNSM`).** **Stated**: `smooth` runs the EMA
  `z̄_k = P_k · ẑ_k + (1 − P_k) · z̄_{k−1}` from `carry_bd` as a chunked scan of
  size `scan_block` (default 64, `HNSHP:48-49`) using `segsum`, `exp`, and
  `matmul` in f32 (`HNSM:13-35, 53-125`). It clamps `P` to `[1e-4, 1 − 1e-4]`
  in f32 and sets padded inner chunks to `x = 0, P = 0` so they hold the state
  (`HNSM:41-44, 64-72`). Thus column `K` of `z_all` always equals the last real
  chunk of each row, or `carry_bd` for a row with zero chunks (`HNMOD:389-391`).
  `smooth_step` runs the same clamped f32 update on active rows and keeps
  `carry_bd` bit-exact on inactive rows (`HNSM:127-140`).
- **`src/modules/hnet/mod.rs`, `shape.rs`, `network.rs` (`HNMOD`, `HNSHP`,
  `HNNET`).** **Stated**: `HNetStage` holds optional `pad_dimension`,
  `encoder`, `encoder_norm`, `router`, `residual_proj`, `decoder`, and
  `decoder_norm` (`HNMOD:124-141`). `confident` computes `STE(c) · up + residual`
  (`HNMOD:196-202`). `HNetShape` rejects `class_latents`, `HNet` rejects packed
  rows, and `muon_plan` leaves the router, `residual_proj`, and `pad_dimension`
  on the fallback optimizer (`HNMOD:74-78`, `HNSHP:66-69, 148-167`).
  `HNetVocabNetwork` wraps `HNet` with token embeddings, a 1-bit `flag_embedding`
  and `flag_head`, an optional `lm_head`, and optional learnable `start_emb`
  prepended by `forward_opened` or stepped by `prime` (`HNNET:20-44, 75-130`).

**Differences and subtleties vs `HNM`, `DC`, and `HNPY` (Stated):**

1. **Right-padded batching instead of packed `cu_seqlens`.** `DC` and `HNPY`
   pack variable-length chunks across rows into one flat sequence for CUDA
   kernels. `burn-stack` right-pads the inner sequence to `[batch, K, d]` under
   `Block::block_forward`'s padding contract (`HNMOD:55-60`, `MODRS:125-131`).
   This keeps every op portable in Burn, adds one host sync per stage in
   `forward` (so `forward` cannot run in a `CapturedStep`), and pads inner
   compute to `K`.
2. **Built-in `z̄_0` slot.** `z_all` prepends `carry_bd` (zero at init,
   `HNMOD:319, 355`) before `z̄_0`, so positions with `upto[t] = 0` already read
   slot 0 (`HNCHK:11-14, 88-96`). On a fresh LH-Net sequence, forced `p_0 = 1`
   clamps to `P_MAX = 1 − 1e-4`, so `z̄_0 = (1 − 1e-4)ẑ_0 + 1e-4 · 0` and no
   position reads slot 0 directly. On a continuation window or an end-marking
   sequence with no forced start, `upto[t] = 0` reads `carry_bd` directly.
3. **`residual_proj` bias and dtype.** `HNSHP:118-121` zeros
   `residual_proj.weight` on Burn's default `LinearConfig` (which includes a
   bias, unlike `Router::init` on `HNRT:41` and `lm_head` on `HNSHP:214`). Also
   `HNMOD:362, 427` runs `residual_proj` in the tensor's current dtype rather
   than upcasting to f32, though `HNMOD:24-25` notes the reference uses f32.
4. **`forward` requires `CausalBlock`.** `HNMOD:254` places `forward` and
   `step` in one `impl<E: CausalBlock, M: CausalBlock>` block, unlike `Layers`
   and `LatentNetwork` (`MODRS:8-13`). That bound blocks `BidiBlock<M>` (which
   implements `Block`, not `CausalBlock`) from calling `HNet::forward`.

### 5.2 Per-row subset stepping (answer to Open Question 10)

**Stated**: **Yes.** `HNet::step` already runs the inner H-Net on a subset of
rows in a batch (`batch > 1`) without stalling any row (`HNMOD:61-66, 107-119,
440-483`).

Every `Block::Cache` implements `CacheTensors::zip_tensors`, and `CACRS:185-190`
requires axis 0 of every cache tensor to hold the batch axis with no
batch-shared tensors. `HNetStageCache` and `HNetCaches` implement `CacheTensors`
over `encoder`, `router.last_bd`, `router.seen_b`, `smooth_bd`, `decoder`, and
`main` (`HNCAC:48-75`). From that traversal, `src/modules/hnet/cache.rs` builds
three block-agnostic row ops (`HNCAC:85-120`):

- `select_rows(old, new, take_b)`: per-row `mask_where` across every cache
  tensor.
- `gather_rows(cache, idx_r)`: `select(0, idx_r)` across every cache tensor,
  forming a sub-batch of `r` active rows.
- `merge_rows(old, sub, map_b)`: `cat([old, sub], 0).select(0, map_b)` across
  every cache tensor, restoring inactive rows bit-exact.

`HNet::step_from` offers two modes (`HNMOD:107-119, 442-483`):

1. **`StepMode::Masked` (default).** Runs `step_from(s + 1, …)` on all `batch`
   rows and calls `select_rows(rest, new, &b_b)` to discard cache updates on
   inactive rows (`HNMOD:443-446`). Shapes stay fixed with no host sync, so a
   `CapturedStep` replays it, at the cost of running inner compute on inactive
   rows.
2. **`StepMode::Gathered`.** Reads `b_b` to the host and builds active indices
   `idx_r` (`HNMOD:447-449`). If `idx.is_empty()`, it skips the inner H-Net and
   marks deeper stages absent (`HNMOD:450-452`). Otherwise it gathers `x_sub_rd`
   and `rest_sub`, steps only those `r` rows, and merges inner outputs, caches
   (`merge_rows`), and inner routing (`Routing::merged`, `HNMOD:453-476,
   505-519`). This saves inner compute, but the host sync and dynamic `r` prevent
   capture.

`HNTST:177-195, 260-276, 283-308` verifies exact output, cache, decision, and
gradient parity between `forward` and unrolled `step` for `batch = 3` across 1
and 2 stages in both modes. **Inference**: unlike Bolmo (`BOLC:1408-1425`),
which stalls rows at chunk ends until every row reaches one, `burn-stack`
advances every row by 1 outer token per `step`. Any new causal router inherits
this subset stepping automatically if every new cache tensor puts batch on axis
0 and joins `HNetStageCache::zip_tensors`.

### 5.3 Enum design: paired routing mode ("The kept byte as an option")

Section 2 ("The kept byte as an option") shows that the kept side pairs with the
meaning of `b_t = 1`. An enum that selects only the kept byte (`First` vs
`Last`) produces the two 1-byte-delay pairs when paired with the wrong router
meaning. **Inference**: `src/modules/hnet/` should place a serializable enum
(for example, `RoutingMode` in `routing.rs` and `HNetStageShape` / `HNetShape`)
over the **paired contract**, keeping the decision byte `t` in both primary
variants:

- **`Start` (current LH-Net, default).** `b_t = 1` marks a chunk boundary
  (start), the downsampler keeps `t`, and a fresh row forces `p_0 = 1.0`. Delay
  is 0 bytes.
- **`End` (new H-Net variant A).** `b_t = 1` marks a chunk end, the downsampler
  keeps `t`, and a fresh row forces no `p_0 = 1.0`. Positions before the first
  chunk end read `z̄_0`. Delay is 0 bytes.
- **Optional separate knobs.** Keep a separate flag for forced end at the last
  real position of a finite `forward` (`mnist-class`, section 4.5). If an
  ablation tests a 1-byte delay, add explicit variants (`EndDelayed` for
  variant B, or `StartKeepPrev` for end selection on LH-Net's router). Do not
  split the choice into two independent enums whose cross-product invites
  accidental delay.

**Header and glossary impact (Stated).** `HNMOD:5-7, 12-13, 61-66` and
`HNRT:1, 7-9, 155-157` state that the router decides where a chunk **starts**
and name the mask `Routing::chunk_boundary_bs`. Adding `End` requires updating
those headers and documenting (or renaming) `chunk_boundary_bs` as the decision
mask. `GLOS:34-36, 370-371` defines only **Chunk boundary** ("The position where
a chunk starts") and defines **Router** in terms of it. `GLOSSARY.md` has no
term for "chunk end" or "kept byte". Add both terms later through
`/mattpocock-skills:domain-modeling` rather than editing `GLOSSARY.md` here.

### 5.4 Per-design change map

Each subsection lists the concrete changes in `routing.rs`, `chunk.rs`,
`smooth.rs`, `cache.rs`, and the `mod.rs` header (plus `shape.rs` and
`network.rs` where touched).

#### New H-Net end-marking, variant (A) (R1 cosine or R2 predictor)

**Inference**: this design has the smallest change footprint in
`src/modules/hnet/`.

- **`routing.rs`**:
  - Under **R1** (cosine on `x̂_{t−1}, x̂_t`), keep `q_proj`, `k_proj`,
    `cos_distance`, and `RouterCache`. Drop the fresh-row `p_0 = 1.0` fill
    (`HNRT:65-71, 81-82`). At `t = 0` on a fresh row, `last_bd` is zero, so
    `cos_distance` gives `p_0 = 0.5` with finite gradient (`HNRT:90-97`) and
    `b_0 = false` (`p_0 > 0.5`).
  - Under **R2** (predictor on `x̂_t`), replace `q_proj` and `k_proj` with a
    per-position linear or 2-layer MLP + sigmoid head. `RouterCache` becomes
    empty.
  - Add an optional `force_last` rule for finite classifiers (`mnist-class`) and
    an optional forced end at a BOS `start_emb` (`HNNET:43`, Open Question 3).
  - `Routing::fractions` and `Routing::ratio_loss` (`HNRT:179-209`) need no code
    change. Removing forced `p_0 = 1` drops the `1/L` floor on `F` and `G`, so
    the training loop supplies the stronger auxiliary weight or warm-up
    (`P1:510-516`).
- **`chunk.rs`**: **no algorithm change.** `upto_bs = prefix_sum(b_bs, 1)`
  counts chunk ends at or before `t`, `src_bk` gathers chunk ends, and
  `upsample` reads `z_all[upto[t]]`. Bytes before the first chunk end have
  `upto[t] = 0` and read slot 0 (`z̄_0`). Each chunk end `t` reads its own chunk
  output (variant A). A zero-chunk row or collapsed stage (`plan.len == 0`)
  already skips the inner H-Net safely (`HNCHK:54-58`, `HNMOD:376-380`). Update
  only the doc comments (`HNCHK:1-15`).
- **`smooth.rs`**: **no algorithm change** to `smooth` or `smooth_step`
  (`HNSM:53-140`). For `z̄_0`, keep zero `carry_bd` or add a learnable
  `init_smooth: Option<Param<Tensor<1>>>` (`[d]`) on `HNetStage` (expanded in
  `zero_caches` and fresh `forward_from`, matching `pad_dimension` at
  `HNMOD:127`).
- **`cache.rs`**: unchanged for R1. For R2, remove `last_bd` and `seen_b` from
  `RouterCache` and `HNetStageCache::zip_tensors` (`HNCAC:52-55`). `step_from`
  runs unchanged at 0-byte latency.
- **`mod.rs` header and `shape.rs`**: update `HNMOD:1-79` for `End` mode, `z̄_0`,
  and open last chunks. Add the routing-mode enum, R1/R2 choice, and optional
  `init_smooth` to `HNetStageShape` (`HNSHP:28-35`), leaving `init_smooth` on
  the fallback optimizer in `muon_plan` (`HNSHP:150-167`).

#### New H-Net end-marking, variant (B) (1-byte slack)

**Inference**: variant (B) adds a 1-position upsample shift to variant (A).

- **`routing.rs`**: same as variant (A).
- **`chunk.rs`**: `src_bk` stays unchanged, but `upsample` indexes with the
  exclusive count `upto_excl_bs = upto_bs - b_bs.int()` (`Σ_{j < t} b[j]`). A
  chunk end at `t` then reads the previous chunk, and byte `t + 1` reads the
  new chunk first.
- **`smooth.rs`**: `smooth` stays unchanged (`z_all.narrow(1, plan.len, 1)`
  still carries the final chunk into the next window). In `step_from`, run
  `confident` and `decoder.step` on the incoming `carry_bd` **before** updating
  `zbar_bd = smooth_step(z_bd, …)` for the next step.
- **`cache.rs`**: **no extra field** if `step_from` runs the inner H-Net at step
  `t` after computing `z_bd` (or alongside the decoder), which preserves exact
  `forward == step` cache parity across window boundaries. If `step_from`
  defers the inner step to step `t + 1` to overlap with the next encoder,
  `HNetStageCache` must add `pending_x_bd`, `pending_p_b`, and `pending_b_b`
  (batch on axis 0 in `CacheTensors`). `forward` must then hold a trailing
  `b_{S−1} = 1` chunk in that pending slot to preserve parity.
- **`mod.rs` header**: change `z̄_{upto(t)}` to `z̄_{upto_excl(t)}` and document
  1-byte latency and step order.

#### End selection on LH-Net cosine router (1-byte delay pair)

**Inference**: keeping `x̂_{t−1}` when `b_t = 1` starts a chunk at `t` (section
2, Hypothesis 1) needs more code change than variant (A) for less inner context.

- **`routing.rs`**: keep LH-Net's cosine router, but do not emit a chunk on a
  fresh row at `t = 0` (`x̂_{−1}` does not exist).
- **`chunk.rs`**: build `prev_bsd = cat([last_bd, xh[:, ..S−1]], 1)` (as
  `HNRT:57-61` does) and gather `src_bk` from `prev_bsd` rather than `xh_bsd`.
  Keep inclusive `upto_bs` so byte `t` (not `t − 1`) reads the closed chunk.
- **`smooth.rs`**: unchanged (`P_k` stays `p_t`).
- **`cache.rs`**: unchanged (`RouterCache::last_bd` already stores `x̂_{t−1}`,
  `HNRT:109`). In `step_from`, pass `head.router.last_bd` to the inner H-Net
  when `b_b` triggers on a non-fresh row (`seen_b > 0.5`).
- **`mod.rs` header**: document the 1-byte delay and inner context `≤ t − 1`.

#### Bolmo (section 3.1)

**Inference**: Bolmo breaks `HNet`'s token-agnostic seam because decode routing
lives in the LM head.

- **`routing.rs`**: prefill and training need a lookahead cosine router over
  `ê_t` and `ê_{t+1}` (`BOL` §3.1), which breaks causal window streaming.
  Replace `Routing::ratio_loss` with BCE against subword chunk ends.
- **`network.rs` and `shape.rs`**: decode uses a joint 512-way head (`vocab × 2`
  for byte and end-flag, `BOL` §3.1.1) and passes the sampled flag into
  `HNet::step` as an external `b_b` mask. `HNetVocabNetwork` already carries a
  1-bit `flag_head` and `flag_embedding` (`HNNET:11-14, 32-41`), but that head
  factorizes byte and flag as independent logits rather than a joint 512-way
  distribution.
- **`chunk.rs`**: same `plan`, `gather_positions`, and `upsample` as variant
  (A) (`b_t = 1` at chunk ends).
- **`smooth.rs`**: drop EMA smoothing and `STE(c_t)` (`HNMOD:198-202`). Build
  `z_all = cat([carry_bd, z_inner_bkd], 1)` directly, and update `smooth_bd` in
  `step_from` with `carry_bd.mask_where(take_bd, z_bd)`.
- **`cache.rs`**: drop `RouterCache` during decode (external `b_b` drives step).
  `StepMode::Masked` and `StepMode::Gathered` already avoid Bolmo's batch stall
  (`BOLC:1408-1425`).
- **`mod.rs` header**: document external boundary inputs, lookahead prefill, and
  no smoothing.

#### DTP and FLEXITOKENS (sections 3.2 and 3.3)

**Inference**: both stay block-agnostic inside `src/modules/hnet/` and solve
no-dechunk router gradients, but they replace hard indexing in `chunk.rs`.

- **`routing.rs`**: replace the cosine router with a per-position MLP on `x̂_t`
  plus Gumbel-sigmoid / Bernoulli STE sampling in training (`DTPC/shortening.py`,
  `FXTC/src/model/shortening.py`). Replace `Routing::ratio_loss` with DTP's
  Binomial prior loss (`α = 0.2`) or FLEXITOKENS' rate band loss `[p − sσ, p]`.
- **`chunk.rs`**: replace `gather_positions` (`HNCHK:82-86`) with differentiable
  chunk-mean pooling built from `b_ste` and `cumsum`, so task gradients reach
  both `b_t = 1` and `b_t = 0`. Keep variant (A) `upsample` with null group
  `z̄_0` at slot 0.
- **`smooth.rs`**: bypass EMA smoothing and `STE(c_t)`.
- **`cache.rs`**: `RouterCache` becomes empty. `HNetStageCache` adds open-chunk
  pooling tensors `chunk_sum_bd: Tensor<2>` (`[batch, d]`) and
  `chunk_count_b: Tensor<1>` (`[batch]`, float for captured steps), both on axis
  0 in `CacheTensors::zip_tensors`. Each `step` adds `x̂_t` and `1.0`, emits
  `chunk_sum_bd / chunk_count_b` on rows with `b_t = 1`, and resets those rows
  to zero. Windowed `forward` must also carry both tensors into the first chunk
  of the next window to keep `forward == step` parity.
- **`mod.rs` header and `shape.rs`**: update downsampler formula to chunk mean,
  drop EMA and STE, and add MLP and loss settings to `HNetStageShape`.

#### SOMBRERO (section 3.4)

**Inference**: SOMBRERO couples its CAB loss to LM logits in `network.rs` and
moves EMA smoothing from chunks to bytes.

- **`routing.rs` and `network.rs`**: replace the cosine router with a linear +
  sigmoid head on `x̂_t` (`SOM` §3.1). Keep `Routing::ratio_loss` (weight 1.0).
  Compute the CAB surprisal loss (`−log P(x_{t+1} | x_{≤ t})`) in the training
  loop over `HNetVocabNetwork` logits, because `HNet` sees neither token ids nor
  LM logits.
- **`chunk.rs`**: keep hard boundary gathering (`plan`, `gather_positions`,
  `upsample`), but run `upsample` **before** `smooth`.
- **`smooth.rs`**: run `smooth` on the full `[batch, sequence, d]` upsampled
  sequence with per-byte `p_t` (`SOM` §3.3). Scan length grows by about `N×`.
  `smooth_step` runs on every byte (even when `b_t = 0`), mixing the held inner
  vector with `carry_bd` using `p_t`.
- **`cache.rs`**: drop `last_bd` and `seen_b` from `RouterCache`. Add
  `last_inner_bd: Tensor<2>` (`[batch, d]`, batch on axis 0) to
  `HNetStageCache` so `b_t = 0` steps can feed the held `ẑ` into byte-level
  `smooth_step`.
- **`mod.rs` header**: note `upsample` before byte-level `smooth`,
  `last_inner_bd` in the cache, and CAB loss in the training loop.

#### HAT, BLT, AU-Net, SpaceByte, and Hourglass (sections 3.5 to 3.9)

**Inference**: these five designs either need components outside
`src/modules/hnet/` or replace dynamic chunking with a fixed rule.

- **HAT (section 3.5).** Does not fit `src/modules/hnet/`. Training splits on
  whitespace, decode emits `[W]` from the LM head (`network.rs`), and the word
  encoder is bidirectional (incompatible with `CausalBlock::block_step` without
  buffering a whole word). Build it as a separate wrapper around `network.rs`.
- **BLT (section 3.6).** Needs a separate byte entropy LM outside `routing.rs`
  (`BLTP`) and cross-attention pooling/depooling in place of `chunk.rs` and
  `smooth.rs` (`BLTC`). Only `StepMode` cache stepping transfers.
- **AU-Net (section 3.7).** Rule router reads raw bytes in `network.rs` (passing
  an external `b_bs` mask and a max-length cut into `HNet`). `chunk.rs` keeps
  last bytes unchanged. Replace `smooth.rs` with offset-indexed linear maps and
  add a float `offset_b` counter to `HNetStageCache`.
- **SpaceByte (section 3.8).** Rule router reads raw bytes `t − 1, t` in
  `network.rs` (external `b_bs` mask with `T_global` cap). `chunk.rs` keeps the
  spacelike byte, drops `smooth.rs`, and scatters inner outputs onto kept bytes
  only (zero elsewhere), relying on local-attention decoder blocks (`E`).
- **Hourglass (section 3.9).** Fixed stride `k` drops `routing.rs`, `smooth.rs`,
  and `chunk::plan`'s host sync. Static `reshape([batch, S/k, k, d])` plus
  mean/linear/attention pooling makes `forward` capturable (`CapturedStep`).
  `cache.rs` holds a `k`-step ring buffer or counter (`pos_b % k`).

#### Images: no-dechunk classifier (`mnist-class`) and 2D grouping (`HiT`)

- **No-dechunk stage (`mnist-class`, sections 4.4 and 4.5).** **Inference**:
  `HNetStage` and `HNetStageShape` require `residual_proj`, `decoder`,
  and `decoder_norm` (`HNMOD:136-140`, `HNSHP:30-35`), and `HNet::forward`
  returns `[batch, sequence, d_0]` (`HNMOD:259`). Supporting an encoder-only
  classifier needs an optional decoder (`Option<DecoderPart<E>>`) or an
  `HNetEncoder` path returning `(z_main, pad_main)`. It also needs `force_last`
  in `routing.rs` so pixel 783 always closes a chunk. The four gradient paths of
  section 4.4 map as follows:
  1. *Kept-vector scaling (`x̂_kept · STE(P_j)`)*: add three lines after
     `gather_positions` (`HNMOD:382`) using `p_bk` (`HNMOD:385`). No change to
     `chunk.rs` or `smooth.rs`. Dropped bytes (`b_t = 0`) receive zero task
     gradient.
  2. *Downsampled-side EMA*: call existing `smooth::smooth` (`HNSM:53`) on
     `x_inner_bkd` or `z_inner_bkd`. Zero new ops, same `b_t = 0` gap.
  3. *Training-only auxiliary decoder*: keep `HNetStage` unchanged in training
     and skip dechunk and decoder at inference. Full gradient coverage.
  4. *DTP / FLEXITOKENS soft pooling*: swap `routing.rs` and `chunk.rs` as above
     for causal all-position task gradients without a decoder.
- **Bidirectional 1-D autoencoder (`mnist-ae`, section 4.5).** **Inference**:
  splitting `HNet::forward` into `impl<E: Block, M: Block>` (keeping `step` on
  `CausalBlock`) lets `BidiBlock<M>` (`MODRS:11-13`) run inside `HNet::forward`
  with no change to `chunk.rs` or `smooth.rs`.
- **2D non-local grouping (`HiT`, section 4.2).** **Inference**: HiT's
  average-linkage clustering groups non-contiguous 2D pixels, pools via dense
  `Z = P^T H` (`HITC/hnet/grouping.py:348-353`), and reads back via soft
  attention `A M(Z)` with no EMA and no `step`. That mechanism does not fit
  1-D `prefix_sum` in `chunk.rs` or causal EMA in `smooth.rs`. Keep it as a
  separate `Block`-only 2D grouping module. If both 1-D and 2D U-Nets must share
  `HNet`, place a pluggable chunk/dechunk seam at the stage level.

### 5.5 Implementation footprint and staging summary

The table summarizes the change footprint of each design across
`src/modules/hnet/` and `network.rs` (**Inference**):

| Design | `routing.rs` | `chunk.rs` | `smooth.rs` | `cache.rs` | `shape.rs` / `mod.rs` | `network.rs` / external | `CausalBlock` + `StepMode` |
|---|---|---|---|---|---|---|---|
| New H-Net (A), R1 | Drop forced `p_0 = 1`, optional `force_last` | Doc only | Optional `z̄_0` param | None | `RoutingMode` enum, header | Optional BOS end on `start_emb` | Full (0-byte latency) |
| New H-Net (A), R2 | Per-position MLP/linear + sigmoid | Doc only | Optional `z̄_0` param | Empty `RouterCache` | `RoutingMode` + router kind | Optional BOS end on `start_emb` | Full (0-byte latency) |
| New H-Net (B) | Same as (A) | `upto_excl = upto − b` | Run `smooth_step` after decoder | None (or pending slot if deferred) | Header, step order | Same as (A) | Full (1-byte latency) |
| LH-Net keep `t − 1` | Skip chunk at fresh `t = 0` | Gather `prev_bsd` | None | Step uses `last_bd` | Delayed mode, header | None | Full (1-byte latency) |
| No-dechunk (`mnist-class`) | Add `force_last` | None (or DTP pool) | Skip (or downsampled EMA) | None | Optional decoder / encoder path | Classifier head | Full |
| DTP / FLEXITOKENS | MLP + Gumbel-STE + prior/band loss | Differentiable chunk-mean pool | Bypass EMA & STE | Add `chunk_sum_bd`, `chunk_count_b` | Pool & loss config, header | None | Full (0-byte latency) |
| SOMBRERO | Linear + sigmoid, keep ratio loss | `upsample` before `smooth` | Byte-level EMA (~`N×` longer scan) | Add `last_inner_bd`, drop router cache | Header, EMA order | CAB surprisal from LM logits | Full (0-byte latency) |
| Bolmo | Lookahead prefill cosine + BCE | Same as (A) | Drop EMA & STE | Drop router cache at decode | External `b` path, header | Joint 512-way head at decode | Decode only (prefill non-causal) |
| AU-Net / SpaceByte | External `b` mask | Same as (A) (SpaceByte: scatter) | AU-Net: offset linears. SpaceByte: none | AU-Net: add `offset_b` | External `b` path | Raw byte regex / rule | Full |
| Hourglass | Drop router | Static stride-`k` reshape + pool | Drop EMA & STE | Add `k`-step ring / counter | Stride `k` config | None | Full (`forward` capturable) |
| BLT / HAT | External entropy LM / `[W]` | Cross-attn / bidi word encoder | Drop EMA & STE | Separate wrapper | Does not fit `HNetStage` | External LM / word encoder | Partial (BLT) / No (HAT) |
| HiT (2D images) | 2D linkage + similarity | Dense `P^T H` soft pool | Soft attention `A M(Z)` | None (no `step`) | Separate `Block`-only 2D module | None | No (non-causal) |

**Recommended staging for `burn-stack` (Inference):**

1. **First (smallest invasive step):** add the paired `RoutingMode` enum
   (`Start` / `End`) for **new H-Net variant (A)** with R1 cosine and R2
   predictor, optional learnable `z̄_0`, and optional `force_last`. `chunk.rs`,
   `smooth.rs`, `cache.rs`, and both `StepMode` paths keep working unchanged in
   portable Burn ops.
2. **Second (image hosts):** split `HNet::forward` onto `Block` to unlock
   `BidiBlock` for `mnist-ae`. Add an optional-decoder or encoder-only path for
   `mnist-class` to test section 4.4's gradient options (kept-vector scaling,
   downsampled EMA, or a training-only auxiliary decoder).
3. **Third (if no-dechunk or hard-gather gradients stall):** add **DTP /
   FLEXITOKENS** chunk-mean pooling in `chunk.rs` with `(chunk_sum_bd,
   chunk_count_b)` in `HNetStageCache`. Keep LM-coupled designs (Bolmo,
   SOMBRERO CAB, HAT, BLT) and non-causal 2D grouping (HiT) outside the core
   1-D `HNet` seam.

## Open questions

1. Variant (A) or (B)? **Partially answered (`CF1`).** **Data**: in `CF1`, input
   `c = "The_end_of_tokens"` aligns column by column with shifted output
   `l = "he_end_of_tokens!"`. Kept bytes `u = {0: 0, 3: 1, 7: 2, 10: 3, 15: 4}`
   (`T`, `_`, `_`, `_`, `n`) trace through `E`, `chunk`, `ci{n}`, inner H-Net,
   `co{n}`, `dechunk`, and `D` to the **same** output column `e`. Non-kept bytes
   mark only `E`, `res`, and `D` and dim `dechunk` and every `co*`.

   - **Inference**: the kept-byte trace matches **variant (A)** (0-byte latency,
     where a chunk end reads its own chunk output at `e`). Variant (B) would
     route `co{n}` to column `e+1`. Because Fig 1 is an illustration that omits
     dechunk reads on non-kept bytes, only code or weights can settle the full
     rule.
2. Router R1 or R2? Only code, weights or a stated ablation can decide.
3. What is `z̄_0`? Does a forced chunk end fall on a BOS byte?
4. What explains the 748 lead bytes with `p0 > 0.5` and no chunk end in the
   two-byte scripts, and the 15 Russian stage-1 ends with `p1 < 0.5`? A rule
   of the model or a step of the page can explain them.
5. The DNA data marks the first letter of a chunk, with `pb > 0.5` at those
   letters (`CR:83-85`). Does the DNA model mark chunk boundaries, or does the
   page move the marks and `pb` by one letter?
6. What are the form and the weight of the "strong auxiliary loss"? How many
   bytes is one "token-equivalent" of the warm-up?
7. Does LH-Net also collapse early in training? The plots of the paper start
   near 10B bytes.
8. A port of end marking needs a term for the last position of a chunk.
   `GLOSSARY.md` defines only **Chunk boundary**, the position where a chunk
   starts. This note uses "chunk end" and "kept byte" without a glossary entry.
9. In stage 2, which chunk ends go to the inner model and to the 512-way
   targets of Bolmo? Those of the prefill router, or the subword ones? The code
   can replace the router output with `true_boundary_mask`
   (`BOLC:758-759`). How often do the prefill chunks and the decoded chunks of
   the same text differ?
10. In a Bolmo batch, a row at a chunk end waits until each row is at a chunk
    end (Inference, `BOLC:1408-1425`). Can the step of `src/modules/hnet/` run
    the inner H-Net on a subset of the rows? **Answered (`HNMOD`, `HNCAC`,
    `CACRS`).**

    - **Stated**: yes. Every cache puts batch on axis 0 (`CACRS:185-190`), and
      `HNet::step` supports two modes without stalling any row (`HNMOD:107-119,
      442-483`). `StepMode::Masked` steps all rows and restores inactive caches
      with `select_rows`. `StepMode::Gathered` gathers active rows with
      `gather_rows`, skips the inner H-Net when none trigger, and restores
      caches with `merge_rows` (`HNCAC:85-120`). See section 5.2.
11. `UBE` reports a grapheme-boundary error of 8.76 % for causal UTF-8
    predictors with one symbol of lookahead (abstract). An end-marking router at
    byte `t` cannot see whether byte `t+1` is a combining mark. How often does
    the new H-Net end a chunk inside a grapheme? An extension of `CHK1` can
    count this.
12. Which gradient path does the new H-Net use? The posts do not state one.
    DTP and FLEXITOKENS train an end-marking router with Gumbel and an STE
    through the pool weights (3.2, 3.3). SOMBRERO trains a causal router
    through the confidences of its smoothing (3.4).
13. BLT, the entropy variant of DTP and the CAB loss of SOMBRERO put a chunk end
    at `t` when byte `t+1` is hard. Does the new H-Net learn the same
    placement? A small byte LM over the texts of `CD/chunks` can test this.
14. Does Cartesia's multi-dimensional vision H-Net (`P1:632-648`, `CF15`) use
    HiT-style average-linkage clustering with soft pooling (`HIT` §3.2), or
    another non-local grouping rule? `CF15` stores only hard labels `l` on a
    `32×32` grid, with no probabilities or pooling weights.
15. On a causal image classifier with no decoder (`MCLS`), which option of
    section 4.4 trains the router without collapse? Candidates are DTP-style
    causal soft pooling, kept-vector scaling or EMA, and a training-only
    auxiliary decoder.
16. For `mnist-class` and `mnist-ae` (section 5.4), should `HNet` relax
    `forward` to `E: Block, M: Block` and make `decoder` optional on
    `HNetStage`, or add a separate encoder-only container? Also, should
    `HNetStage::residual_proj` drop its default bias and upcast to f32 to match
    `HNMOD:24-25`?
