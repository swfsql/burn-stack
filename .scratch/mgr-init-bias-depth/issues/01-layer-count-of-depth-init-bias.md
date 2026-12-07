# 01: The layer count of `depth_init_bias`

Status: resolved

Priority: low

Blocked by: None (can start immediately)

**What to build:** A decision on the layer count that
`MultiGateResidualConfig::depth_init_bias` takes. Then the code or its doc follows
that decision. This can be a bug or only a doc gap. Nobody has decided yet.

## The mismatch

The formula is `−ln( √(L/21)·(e³+1) − n )`.

- **The source counts `L` in source layers.** `L=21` is the "actual lerping depth"
  at a block depth of 12 and `n=4` (`MGR:266`, `MGR:268`). Each Transformer block
  has two source layers. The "block" entry of `docs/source-terms.md` gives the
  count.
- **Our `L` counts our layers.** One `MultiGateResidual` runs for each layer of
  ours. `n_mixing_layers` is the stack depth minus `n−1` (the doc of
  `depth_init_bias`).
- **`L_BASE = 21` stays in source layers.** The code compares a count of our layers
  to it.

So a stack of 12 of our layers at `n=4` does not get the bias of a source model
with 12 Transformer blocks:

| `L` | Why this value | Bias |
|---|---|---|
| 9 | our count: 12 layers minus `n−1` | −2.28 |
| 12 | a port reads "12 layers" as `L` | −2.48 |
| 21 | the value of the source model | −2.84 |

## The two readings

1. **The code is correct.** `L` is the count of layers that lerp. Our stack has 9
   lerps, and the source model has 21. The law `σ(b) ∝ 1/√L` then gives our stack
   a larger bias. In this reading, only the doc needs a line. The author of this
   ticket prefers this reading, but no test or training run supports it.
2. **The code needs a change.** The reference value comes from "preliminary
   experiments" on the source model (`MGR:268`), which lerps at both parts of a
   block. That reference does not need to apply to a stack that lerps once for each
   layer. In this reading, the crate needs another reference, or the caller sets
   `init_bias` directly.

## Why the priority is low

- No caller exists in `src/` of this crate, or in `src/`, `examples/` and `tests/`
  of burn-mamba. The check is from the date of this ticket, so run it again first.
  Another session can change burn-mamba.
- `init_bias` is an input. A caller can set any value, and the default is `0`.

## Acceptance criteria

- [ ] `## Comments` gives the decision and the reason for it: reading 1, reading 2
      or another reading.
- [ ] The doc of `depth_init_bias` says which layers `L` counts, and how `L_BASE`
      relates to the source.
- [ ] A test pins the value of the formula at the chosen reference. No test of this
      function exists now.
- [ ] If the code changes, `docs/source-terms.md` still matches it (the "layer"
      entry and the "carry behavior" entry).

## Comments

### Triage notes

**Decisions of the maintainer:**

- Reading 1 holds. `L` is the count of the residual joins of the stack that lerp.
  These are the joins of the mixing phase. Each virtual layer is one join.
- The formula uses `−1`, not the `−n` of the source. The crate keeps only the
  sigmoid form of the β gate. A later ticket can add the softmax form (the
  "competitive" gate of the source). This ticket keeps a seam for it, and no more.
- The caller computes `L`. No helper on `LayersConfig` counts it.
- The work has two tickets with the slug `mgr-init-bias-depth`:
  - This ticket changes only burn-stack.
  - The burn-mamba ticket `.scratch/mgr-init-bias-depth/issues/01-mnist-class-depth-bias.md`
    (in `../burn-mamba`) runs an A/B on the `mnist-class` example and moves the pin.
    This ticket blocks it.
  - No `spec.md`. The two briefs are the spec.
- No term goes to `GLOSSARY.md`.

**Corrections to the text above:**

- The `−n` of the formula is exact only for the softmax form of the gate. In the
  listing of the source, that form gives each stream `βᵢ = 1/(e^{b₀} + n)` at init
  (`MGR:586`, `MGR:587`, `MGR:599`, `MGR:600`). With `b₀ = b_init`, the `n`
  cancels, and `βᵢ = σ(−3)·√(21/L)`. For the sigmoid form, the `n` does not
  cancel. At the reference of the source (`L=21`, `n=4`), the code gives `−2.84`,
  not the `−3` of `MGR:268`. The table of "The mismatch" uses the `−n` form.
- At `L=1` and `n=4` (the `mnist-class` example), the `−n` form gives `+0.51`. That
  is a bias towards update, not towards carry. At `L=1` and `n=5`, it panics.
- `L_BASE = 21` is the count of the joins that lerp in the reference model of the
  source. That model has 12 Transformer blocks with two joins in each block: one
  after the attention part and one after the feed-forward part. The first `n−1 = 3`
  joins append streams, so `2·12 − 3 = 21`. No line of the source states this
  count. The "block" entry of `docs/source-terms.md` gives the evidence.

### Agent brief

**Category:** bug

**Summary:** `MultiGateResidualConfig::depth_init_bias` uses `−1`, not `−n`, so
that the sigmoid β gate gets the bias of the derivation of the source. Its doc
says which joins `L` counts. Tests pin the formula at the reference of the source.

**Context:** This ticket is the first of two. The burn-mamba ticket
`.scratch/mgr-init-bias-depth/issues/01-mnist-class-depth-bias.md` (in
`../burn-mamba`) starts after this ticket. It calls the new signature
`depth_init_bias(n_mixing_layers: usize) -> f64`, and it moves its pin to burn-stack
0.50.0.

**Current behavior:**

- `depth_init_bias(n_mixing_layers, n_stream)` returns
  `−ln( √(L/21)·(e³+1) − n )`, with `L = n_mixing_layers` and `n = n_stream`.
- It panics when `√(L/21)·(e³+1) ≤ n`.
- Its doc says that `L` is the stack depth minus the `n−1` layers that append. The
  doc does not say how `L_BASE = 21` relates to the source.
- No test calls it. No code in burn-stack or burn-mamba calls it.

**Desired behavior:**

- The signature is `depth_init_bias(n_mixing_layers: usize) -> f64`.
- One private helper gives the initial gate value `β₀(L) = σ(−3)·√(21/L)`. The
  name of the helper is free. `depth_init_bias` returns the logit of `β₀(L)`:
  `−ln( √(L/21)·(e³+1) − 1 )`. A later softmax form would get its forget bias
  `ln(1/β₀ − n)` from the same helper. Do not write that form, and do not name it
  in the code docs.
- At `L = 0`, the function panics. The message says that a stack with no join in
  the mixing phase has no β gate to initialise. The old assert goes.
- The doc of `depth_init_bias` says:
  - `L` counts the residual joins of the stack that lerp. Each virtual layer is
    one join.
  - Normally the first `n_stream − 1` joins append streams. So `L` is the virtual
    depth minus `n_stream − 1`.
  - A suppressed first skip restarts the streams from `F_0`, so one more join
    appends. A suppressed last skip does not change the streams, so one join less
    lerps. The module header of `residuals` gives these two rules. Check them
    against the code of the residual join before you write them.
  - An example: one real layer applied as 4 virtual layers, at `n_stream = 4`,
    gives `L = 1`.
  - `L_BASE = 21` is the same count in the reference model of the source: 12
    Transformer blocks with two joins each, minus the 3 joins that append.
  - A layer with an `mlp` adds the deltas of two sub-blocks before its one join.
    The constant of the source comes from one model. No run of this crate tunes
    it for a layer with an `mlp`.
- The "Gate-bias initialisation" paragraph of the module header of `multi_gate`
  derives the formula from `β₀(L)`. It says that the formula of the source, with
  `−n`, is exact for the softmax form of the gate. It also says that this crate has
  only the sigmoid form.
- A new ADR-0013 records the decision: the depth init of the β gate follows the
  derivation of the source, not its formula. Its considered options are the
  **Rejected options** below. Its consequences say how a softmax form can reuse
  `β₀(L)`.
- The "carry behavior" entry of `docs/source-terms.md` gets a wrong port: a port
  can copy the `−n` of `MGR:275` into the sigmoid gate. The entry adds the
  citations `MGR:586`, `MGR:587`, `MGR:599` and `MGR:600`. The "layer" entry
  changes only if the new doc of `depth_init_bias` makes it wrong.
- `Cargo.toml` goes from 0.49.0 to 0.50.0 in the first commit that changes the
  signature (a break of the public API).

**Key interfaces:**

- `MultiGateResidualConfig::depth_init_bias(n_mixing_layers: usize) -> f64`: the
  argument `n_stream` goes, because the `−1` form does not use it.

**Tests:** the seam is "One module alone" (`docs/agents/testing.md`): the sibling
tests of `multi_gate`. Each test uses only `f64` math: no device and no
`dtype_tol`.

- `depth_init_bias(21)` is `−3`, within `1e-12`.
- `depth_init_bias(84)` gives `σ(b) = σ(−3)/2`, within `1e-12`. This pins the
  `1/√L` law. The values are `b = −3.7177359186667025` and
  `σ(b) = 0.02371293658878339`.
- `depth_init_bias(0)` panics. The test uses `#[should_panic(expected = …)]` with a
  part of the message.
- The tests need the new signature to compile, so they can pass at their first
  run. Follow "A test that cannot fail first" of `docs/agents/testing.md`. Break the
  new code once for each test (for example `−2` for `−1`, `L_BASE = 20`, no
  assert). Run the test, see it fail, and undo the break.

**Rejected options:** the ADR gives them as its considered options.

- **The formula as the source writes it (`−n`).** For the sigmoid form, it does
  not give the `−3` of its own reference: it gives `−2.84` at `L=21` and `n=4`. At
  `L=1` and `n=4`, it gives a bias towards update (`+0.51`). It panics on a
  shallow stack with many streams.
- **`L` in the layers of the source (reading 2 of the ticket).** The variance law
  of the source (`MGR:236` to `MGR:262`) counts the increments that a stream
  adds, that is the lerps. A layer of ours lerps once. No run supports another
  reference.
- **Add the softmax form now.** The source shows the two forms within 0.003 of
  validation loss (`MGR:308` to `MGR:312`). The softmax form is a separate
  feature. This option waits for a later ticket, and `β₀(L)` is its seam.
- **A helper on `LayersConfig` that counts `L`.** No caller exists. An error of
  one join moves the bias by `½·ln((L+1)/L)`. A later ticket can add the helper
  when a caller needs it.

**Acceptance criteria:**

- [ ] `depth_init_bias` takes only `n_mixing_layers`. `rg -n 'depth_init_bias'`
      over `src` and `docs` finds no call and no doc with two arguments.
- [ ] The three tests pass, with the tolerance `1e-12`:
      `cargo test --lib --features examples-common -- --test-threads=1`.
- [ ] `## Comments` has a **Mutation result**: each break and each test that it
      failed.
- [ ] The doc of `depth_init_bias`, the module header of `multi_gate`, ADR-0013 and
      the "carry behavior" entry of `docs/source-terms.md` describe the code as it
      is.
- [ ] `Cargo.toml` has the version 0.50.0 from the first commit that changes the
      signature.
- [ ] `cargo check`, `cargo check --all-targets`,
      `cargo check --features examples-common` and `cargo doc --no-deps` give no
      warning.
- [ ] `./scripts/check.sh` passes.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The softmax form of the β gate.
- A helper that counts `L`.
- The defaults of `init_bias` (`0`) and `init_bias_offset` (`0`).
- Each change in burn-mamba: the burn-mamba ticket makes it.

**References:**

- The module headers of `multi_gate` (the β gate, the phases, the gate-bias init)
  and of `residuals` (the residual join and the suppressed skips).
- The test `init_bias_offset_ramps_the_gates` in the tests of `multi_gate`: a test
  of `MultiGateResidualConfig` to copy the style from.
- The ADRs of `docs/adr/` for the format, for example ADR-0006.
- The source. Read the entries "block", "layer", "carry behavior" and
  "independent"/"competitive" of `docs/source-terms.md` first. Then:
  - `MGR:236` to `MGR:262`: the variance law and `σ(b) ∝ 1/√L`.
  - `MGR:264` to `MGR:275`: the init, the reference and the formula.
  - `MGR:571` to `MGR:614`: the listing with the two forms of the gate.
  - `MGR:281`: the scale S has 12 layers.
  - `MGR:467`: the streams merge from the attention parts and from the
    feed-forward parts.

### Implementation notes

The decision is reading 1, as the triage notes give it. `L` counts the residual joins
of the stack that lerp. The variance law of the source counts the increments that a
stream adds, and a layer of ours lerps once. The `−1` gives the sigmoid gate the
initial gate `β₀(L) = σ(−3)·√(21/L)` of the derivation of the source. ADR-0013 records
the decision.

One commit, `38f4e13`, holds the code, the docs and the version 0.50.0.

- `depth_init_bias(n_mixing_layers)` returns `−ln(1/β₀ − 1)`. The private helper
  `initial_gate` gives `β₀(L)` and holds the assert, so a later softmax form gets the
  same panic.
- The panic message says "no residual join that lerps", not "no join in the mixing
  phase". A layer with a suppressed last skip runs at the full stream count, but it
  does not lerp. So at `n_stream = 4`, 4 virtual layers with a suppressed last skip give
  `L = 0` with a join in the mixing phase. The test name, the message and the ADR use
  the same phrase.
- The brief says that a suppressed first skip makes "one more join append". In
  `Residuals::join`, that join restarts the streams from `F_0` with no append and no
  lerp. The next `n_stream − 1` joins append. So the doc says "one join less lerps".
- The "layer" entry of `docs/source-terms.md` said that `n_mixing_layers` "is the stack
  depth minus `n_stream−1`". That is wrong for a stack with virtual layers or a
  suppressed skip. It now says that `n_mixing_layers` counts our joins that lerp,
  "normally the virtual layers minus `n_stream−1`".
- The "carry behavior" entry also cites `MGR:270` (the formula) and `MGR:275` (the
  sign of each form), because its wrong port names them.
- No caller exists. `rg -n depth_init_bias` finds none in burn-stack `src` and `docs`,
  and none in burn-mamba `src` and `examples`.

### Mutation result

Tests 1 and 2 need the new signature to compile, so they passed at their first run.
Test 3 failed at its first run: with no assert, `depth_init_bias(0)` returns NaN. Each
run is `cargo test --lib --features examples-common -- --test-threads=1
depth_init_bias`. The logs are `tmp/mgr-init-bias-depth/mutation-m<N>.log` and
`slice3-red.log`. Each mutation is undone, and `rg MUTATION src` finds nothing.

| break | the tests that fail |
|---|---|
| M1. `−2` in place of `−1` | test 1, test 2 |
| M2. `L_BASE = 20` | test 1, test 2 |
| M3. No `sqrt`, so `β₀ ∝ 1/L` | test 2 |
| M4. No assert (also the red run of test 3) | test 3 |

M3 keeps `L = 21` exact, so only test 2 sees the `1/√L` law.

### Review

`/mattpocock-skills:code-review` ran on `git diff 8e8a4e2`, with one Standards agent
and then one Spec agent. The reports are `tmp/mgr-init-bias-depth/review-standards.md`
and `tmp/mgr-init-bias-depth/review-spec.md`. The Spec agent found no wrong
implementation, and it checked the math with `python3`.

Fixed:

- The doc of `depth_init_bias` said "two joins in each block" for a source Transformer
  block. It now says "12 Transformer blocks, so 24 source layers, with a join after each
  source layer".
- The module header and the ADR said that the paper counts `L` in our joins. They now
  quote the "lerping depth" of the paper, and the module header says that our `L`
  counts joins (ADR-0013).
- The panic message said "no residual join in the mixing phase". It now says "no
  residual join that lerps" (see the implementation notes).
- "its two sub-blocks" is now "its block and its feed-forward".
- The doc names the constant as "the reference count 21 (`L_BASE`)".
- The first rule of the doc starts with "Normally", because the next rule changes it.
- `tmp/mgr-init-bias-depth.discard` tags the ticket directory.

Not changed:

- The name `n_mixing_layers`: the brief gives the signature.
- "lerp" with no glossary entry: the triage notes say that no term goes to
  `GLOSSARY.md`. The old docs also used the word.
- The literal test values `−3.7177359186667025` and `0.02371293658878339`: the brief
  gives them, and a literal does not repeat the formula of the code.
- The panic string is about 112 columns wide. Other messages of the crate are as wide,
  and the repo has no `rustfmt` config.

### Test results

- `./scripts/check.sh` passes after the fixes of the review. The log is
  `tmp/mgr-init-bias-depth/check-final.log`.
- `cargo test --lib --features examples-common -- --test-threads=1`: 280 passed, 0
  failed, 4 ignored.
- `cargo check`, `cargo check --all-targets`, `cargo check --features examples-common`
  and `cargo doc --no-deps` give no warning.
- The ticket has no coverage gate. The coverage step gives 5192 of 6819 lines, 399 of
  672 branches and 160 of 336 conditions.
