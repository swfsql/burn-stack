# The depth init of the β gate follows the derivation of the source

The Multi-Gate Residuals paper derives the initial β gate from a variance law.
The total increment of `L` lerps stays `O(1)` when the initial gate is
`β₀ ∝ 1/√L` (`MGR:236` to `MGR:262`). Its reference is the bias `−3` at an
"actual lerping depth" `L = 21` (`MGR:266`, `MGR:268`). So the initial gate is
`β₀(L) = σ(−3)·√(21/L)`.

The formula of the paper, `ln( √(L/21)·(e³+1) − n )` (`MGR:270`, `MGR:275`),
gives `β₀(L)` only for the softmax form of the gate. In that form, the forget
logit and the `n` streams share one softmax, so the `n` cancels (`MGR:586`,
`MGR:587`, `MGR:599`, `MGR:600`). Our β gate has only the sigmoid form. So
`MultiGateResidualConfig::depth_init_bias` returns the logit of `β₀(L)`:
`−ln( √(L/21)·(e³+1) − 1 )`. `L` counts the residual joins of our stack that
lerp, and each virtual layer is one join.

## Considered Options

- **The formula as the source writes it (`−n`).** For the sigmoid form, it does
  not give the `−3` of its own reference: it gives `−2.84` at `L = 21` and
  `n = 4`. At `L = 1` and `n = 4`, it gives `+0.51`, a bias towards update. It
  panics on a shallow stack with many streams.
- **`L` in the layers of the source.** The variance law counts the increments
  that a stream adds, that is the lerps. A layer of ours lerps once. No run
  supports another reference.
- **The softmax form of the gate now.** The source shows the two forms within
  0.003 of validation loss (`MGR:308` to `MGR:312`). The softmax form is a
  separate feature.
- **A helper on `LayersConfig` that counts `L`.** No caller exists. An error of
  one join moves the bias by about `½·ln((L+1)/L)`.

## Consequences

- The bias does not depend on `n_stream`, so `depth_init_bias` takes only `L`.
  At `L = 21`, it gives `−3` for each stream count.
- `L = 0` panics: a stack with no residual join that lerps has no β gate to
  initialise.
- The caller counts `L`. The doc of `depth_init_bias` gives the rules, with the
  suppressed skips.
- A softmax form of the gate can use the same `β₀(L)`. Its forget bias is
  `ln(1/β₀ − n)`, and the bias of each stream is zero. That forget bias is the
  formula of the source.
- The reference comes from one model of the source, with a join after each of
  the two source layers of a Transformer block. A layer of ours with a
  feed-forward has one join for its block and its feed-forward. No run of this
  crate tunes the reference for such a layer.
