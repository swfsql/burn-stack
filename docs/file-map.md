# File map

One line for each directory and each file whose name does not state what it
holds. Update this map in the same change that adds, deletes or renames a listed
file or directory. The tests of a module live in a sibling `tests.rs`.

```text
src/
├─ reference.rs        RefBlock, the test block (ADR-0005). Its tests/: the container tests, one file for each mechanism
├─ block_contract.rs   the block contracts: a public test function for each (feature `test-helpers`)
├─ modules/            the containers + shared NN modules. mod.rs: Block, CausalBlock, BlockConfig
│  ├─ layers.rs        Layers<M>: the layer stack (gradient horizon, its backend hop, packed rows)
│  ├─ residuals.rs     Residuals: the residual join of each scheme, its straight-through carry
│  ├─ shape.rs         NetworkShape, …: the block-free half of a config (ADR-0007)
│  ├─ cache.rs         CacheTensors (also of a Vec of caches), the hop and the detach derived from it, lift
│  ├─ hnet/            H-Net. mod.rs header = the math. One file for each part
│  ├─ activation/      bias (ActivationBias), silu, relu, gelu, sigmoid, tanh, softplus, log_sigmoid
│  ├─ norm/            rms_norm, rms_norm_gated, rms_score
│  ├─ loss/            bce, cross_entropy, mse, l2warp
│  └─ misc/            gqa, segsum, split, sanity, prefix_sum
├─ optim/              the Muon plan (feature `optim`). mod.rs: MuonPlan
│  ├─ spec.rs          ProjSpec: the sub-projections of a fused projection
│  ├─ segmented.rs     Segmented: one optimizer for each sub-projection
│  ├─ sgd.rs           SgdConfig: the plain SGD that a captured step can replay
│  └─ report.rs        MuonPlan::describe: the optimizer of each parameter
├─ utils/              plumbing. mod.rs: div_eps, upcast/downcast
│  ├─ class/           class markers: ClassToken, ClassLatent, ClassCursors
│  ├─ schedule/        layer schedules, Applications, GradHorizon
│  ├─ scheduler/       LR schedules (Lr)
│  ├─ capture.rs       CapturedStep. capture/weights.rs: Weights (the training step)
│  ├─ fprim.rs         F<B,D>: the primitive wrapper of a custom backward
│  ├─ f_einsum.rs      f_einsum!: einsum on F, planned once for each call site
│  ├─ recompute_node.rs one autodiff node for a custom backward with two outputs
│  └─ init.rs          InitPolicy: the reference LM init
└─ examples/           example scaffolding of the consumers (feature `examples-common`)
   ├─ cli.rs           AppArgs: the shared flags, the artifact I/O
   ├─ session.rs       Session: TrainingProgress, Cadence, MetricsLog
   ├─ training.rs      TrainingConfig, OptimizerConfig, Budget
   ├─ device.rs        the dtype setup, loader_device, batch_float/batch_int
   ├─ prof.rs          the phase timers of a training step
   ├─ mnist/           dataset, classify (the epoch loops), render
   └─ tiny_stories/    dataset (packing, buckets), lm (the LM loop, LmExample), sample
scripts/setup-box.sh   creates the box directories of each `docs/box.tsv`
scripts/check.sh       the check of this repo, also run by CI
scripts/coverage.py    the coverage of `src/` by the lib tests, and its compare with a base (a gate)
```
