# 15: The LM loop owns the sequence of a training step

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of burn-stack
commit `b198fa5` and burn-mamba commit `7807d31b`. The review compiled nothing.

**Files:** `src/examples/tiny_stories/lm.rs:456-527` (`LmModel`), `:707-960` (the
loops), `../burn-mamba/examples/tiny-stories/training.rs:190-300`,
`../burn-mamba/examples/hnet-stories/training.rs:236-320`.

**Problem:** `LmModel` has 7 methods and 2 associated types. Its two impls differ in
three things:

- the forward of a window (the H-Net adds a ratio loss),
- the learning-rate groups of the optimizer update (the H-Net has one for each stage),
- `generate`.

They repeat the rest: the VRAM cleanup, the timer marks, the backward into
`GradientsParams`, the VRAM check, the timers of the optimizer, `save_model` and
`caches.detach()`. The doc of `detach_caches` tells the implementer which function to
call, so a rule of the loop is in the interface.

**Direction:** The loop does the common sequence. The model gives the three things
that differ. The contrast of `tiny-stories` (a second backward, with a sum of the
gradients) is one optional hook after the backward. A test can then run the loop with
no real model.

**Related:** Ticket 03 (the tests of `Session`) and ticket 04 (the captured-step
rules). This ticket is about `LmModel` only.

Split this ticket by repo at triage.

## Comments

### Names after ticket 12

The maintainer accepted ticket 12 (`12-one-cache-stack.md`). It lands before this
ticket. After it, these parts of this ticket change:

- `CacheStack` and its method `detach` go. `HNetCaches::detach` also goes.
- The one detach is the free function `cache_detach`. One call detaches each cache
  value: the caches of a layer stack (`Vec<M::Cache>`), an `HNetCaches` or a tuple.
- So the two impls of `detach_caches` in burn-mamba are each one call of
  `cache_detach(caches)`. With the bound `Self::Caches: CacheTensors`, the loop can
  make that call itself.
- `LmModel` keeps its associated type `Caches`. tiny-stories sets it to
  `Vec<MambaCache>`, and hnet-stories sets it to an `HNetCaches`.

### Triage

## Agent Brief

**Category:** enhancement

**Summary:** The shared LM loop runs each training step and the epoch loop. An example
gives only what differs: the forward of a window, its learning rates, an extra pass
and the sampler.

**Context:** The triage split this ticket by repo. The order:

1. burn-mamba `.scratch/arch-review-backlog/issues/25-contrast-lm-positions.md`: a
   bug fix of the contrast of tiny-stories. It does not touch burn-stack.
2. This ticket: the new loop in burn-stack. It does not touch burn-mamba, which
   builds against its pin. Push the commits when the ticket is complete and reviewed.
3. burn-mamba `.scratch/arch-review-backlog/issues/26-lm-loop.md`: the two examples
   move to the new loop, and the pin moves to the pushed commit of this ticket.

The line numbers above are stale. At burn-stack `2f1fc06`, the trait is at
`lm.rs:457-531`, and `epoch_train` and `epoch_valid` are at `lm.rs:702-931`.

**Current behavior:**

- `LmModel` (module `examples::tiny_stories::lm`) has 7 methods and 2 associated
  types: `valid`, `train_window`, `detach_caches`, `valid_window`,
  `optimizer_update`, `save`, `generate`, `type Valid` and `type Caches`.
- The two impls (burn-mamba tiny-stories and hnet-stories) wrap the network and the
  settings of the example in a `Wrap(net, Run)`. Each impl repeats the same training
  step around its forward, in this order:
  1. With `--max-vram`: `vram::cleanup` before the window, from a process static
     `TRAIN_WINDOWS` that counts the training windows from 0.
  2. `prof::window_start`, the forward, `prof::mark`, the backward into
     `GradientsParams`, `prof::mark`.
  3. With `--max-vram`: `vram::check`.
  4. `prof::window_end`.
  5. In `optimizer_update`: `prof::opt_start`, `optim.step`, `prof::opt_end`.
- Each impl of `detach_caches` is one call of `cache_detach`, and each `save` is one
  call of `save_model`. In both impls, `type Valid` is `Wrap`, and `valid_window` is
  the forward without the training parts.
- The parts that differ:
  - The H-Net adds its ratio loss to the loss of the backward. The metrics report the
    LM loss alone. Its `--chunk-log` print reads the same `TRAIN_WINDOWS` count.
  - The H-Net gives each stage its own learning rate (a `ModuleLrScheduler` with one
    `ParamGroup` for each stage).
  - tiny-stories runs the contrast after the backward: a forward and a backward on a
    batch of its own. `prof::mark` and `prof::extra` time them, and
    `GradientsAccumulator` sums both gradients. After `prof::window_end`, it calls
    `Feed::end_training_step`.
  - Each `generate` calls the sampler of its example.
- `epoch_train` and `epoch_valid` are public. The `train()` of each example repeats
  the same epoch loop around them (see **Desired behavior**).
- burn-mamba tiny-stories also implements Burn's `TrainStep` and `InferenceStep` on
  `Wrap`. Nothing calls them.

**Desired behavior:**

- `LmModel` is renamed `LmExample`, and the settings type of an example implements
  it. The loop holds the network. The trait has the members of **Key interfaces**
  only.
- The loop runs each training step in the order of **Key interfaces**, with the ops
  of today. So a run of an example gives the same values as before. burn-mamba
  ticket 26 checks this with an exact-match gate on flex.
- A public `train_epochs` holds the epoch loop of the two `train()` functions, with
  the `Session` calls in their current order:
  1. Open the `Session` (`AppArgs::session` with `CADENCE`) and the `Frontier`.
  2. Print "running small initial validation...". Run a validation capped at
     `valid_batches`, at epoch 0.
  3. Print "Starting training...". Then, for each epoch of `Session::epochs`:
     - train the epoch,
     - save the model, and the optimizer with the progress,
     - print "running full validation...", and run a full validation,
     - stop when the budget is exhausted (`print_budget_reached`).
  4. Print "Training finished.".
- `epoch_train` and `epoch_valid` become private. Only `train_epochs` calls them.
- The loop counts the training windows of one `train_epochs` call from 0. It gives
  the count to the VRAM cleanup and to the forward. This is the count of the
  `TRAIN_WINDOWS` static of today, because a process trains once.
- A pair `LmModel<E>` (the network and the settings) implements Burn's `TrainStep`
  and `InferenceStep`. A reader that knows Burn finds them there. A test checks them.
- Model-free tests run the loop with a fake example.

**Key interfaces:**

The trait (the exact names of the arguments can change):

```rust
pub trait LmExample {
    type Network: Module;
    type Caches: CacheTensors;
    /// The forward of one window from `caches` (`None`: a zero state).
    /// `window`: the index of this training window in the run of `train_epochs`,
    /// from 0. `None` outside the training loop: a validation, or a call
    /// through Burn's traits.
    fn forward_window(&self, net: &Self::Network, batch: TinyStoriesBatch,
        caches: Option<Self::Caches>, class: &mut ClassCursors,
        window: Option<u64>) -> LmWindow<Self::Caches>;
    /// The learning rates of one optimizer update. Default: `lr` for each
    /// parameter.
    fn learning_rates(&self, lr: f64) -> ModuleLearningRate { lr.into() }
    /// The loss of an extra pass, or `None`. `positions`: the positions of
    /// the window (batch size · window length). Default: `None`.
    fn extra_pass(&self, net: &Self::Network, device: &Device, positions: usize)
        -> Option<Tensor<1>> { None }
    /// The end of a training step, after the window. Default: nothing.
    fn end_training_step(&self) {}
    fn generate(&self, net: &Self::Network, device: &Device, prompt: Option<&str>,
        n_chars: usize, temperature: f64, seed: u64) -> String;
}

pub struct LmWindow<C> {
    /// What the metrics read: the LM loss, the logits and the targets.
    pub output: ClassificationOutput,
    /// The extra loss: the backward adds it, the metrics do not report it.
    pub extra_loss: Option<Tensor<1>>,
    /// The final state of the window.
    pub caches: C,
}

pub struct LmModel<E: LmExample> {
    pub net: E::Network,
    pub example: E,
}
```

`ModuleLearningRate` is `burn::lr_scheduler::module_lr_scheduler::ModuleLearningRate`.
`ModuleOptimizer::step` takes `impl Into<ModuleLearningRate>`.

**The training step of one window**, in this order (the order of today):

1. `Session::begin_training_step` gives the learning rate `lr`.
2. With a VRAM cap: `vram::cleanup(device, count, every)`.
3. `t0 = prof::window_start()`.
4. `forward_window(&net, window, caches, &mut class, Some(count))`. Read the
   positions (`batch_size · seq_len` of the window inputs) before the call.
5. The loss of the backward is `output.loss`, plus `extra_loss` when it is `Some`.
6. `t1 = prof::mark`, one backward into `GradientsParams`, `t2 = prof::mark`.
7. When `extra_pass(&net, device, positions)` gives a loss: `t3 = prof::mark`, its
   backward into `GradientsParams`, `t4 = prof::mark`. Sum the gradients of the
   window and of the extra pass with `GradientsAccumulator`, in that order. Then
   `prof::extra(t2, t3, t4)`.
8. With a VRAM cap: `vram::check(device, max_mib)`.
9. `prof::window_end(device, t0, t1, t2)`.
10. `example.end_training_step()`.
11. The metric updates of the loop.
12. `prof::opt_start`, `optim.step(example.learning_rates(lr), net, grads)`,
    `prof::opt_end`.
13. The log line, the frontier gate, and then `cache_detach` of the final caches when
    the run continues. The count adds one for each training window.

**The validation** calls `forward_window` on `net.valid()`, with `window = None`, and
ignores `extra_loss`. The sample of a validation point calls `generate` with the same
`net.valid()`.

**`TrainStep::step(batch)`** (`Input = TinyStoriesBatch`,
`Output = ClassificationOutput`) runs steps 3 to 10 on one window from a zero state:
`caches = None`, a new `ClassCursors::stream()`, `window = None`. It has no VRAM
cleanup or check, because `--max-vram` is a flag of the loop. It has no optimizer
update, because Burn's `Learner` does the update. It returns the gradients and the
output. **`InferenceStep::step(batch)`** gives the `output` of `forward_window` from a
zero state, with `window = None`.

**`train_epochs`** takes the pair `LmModel<E>`, the `TinyStoriesConfig`, the
`ModuleOptimizer`, the `TrainingProgress`, the two dataloaders, the `AppArgs`, the
training device and the VRAM cap with its cleanup period. `TrainingStepFlags` holds
the cap (`max_vram_mib`, `vram_cleanup_every`). It returns the trained pair.

**Names that stay:**

| Name | What it is |
|---|---|
| `examples::mnist::classify::{epoch_train, epoch_valid}`, `MnistModel` | The MNIST loop. Public, no change. |
| `Trainer`, `LossFn` | The training step of the other examples. No change. |
| `cache_detach` | The one detach of a cache. The loop calls it. |
| `Frontier`, `FrontierGate`, `CADENCE`, `dataloaders`, `dataloaders_for`, `lm_output`, `lm_output_packed`, `case_nll`, `PAD_TARGET` | Public, no change. |
| `prof::extra`, `vram::cleanup`, `vram::check` | The loop calls them. |
| `LmModel` | The name moves from the trait to the new pair struct. |

These go: the methods `valid`, `train_window`, `detach_caches`, `valid_window`,
`optimizer_update` and `save` of the trait, and its `type Valid`. `epoch_train` and
`epoch_valid` of `tiny_stories::lm` become private.

**References:**

- The module headers:
  - `src/examples/tiny_stories/lm.rs`: runs, carried state, the frontier.
  - `src/examples/prof.rs`: the order of the timer calls.
  - `src/examples/vram.rs`: the cleanup schedule, "counted from 0 in this process".
  - `src/examples/session.rs`.
  - `src/examples/trainer.rs`: with `LossFn`, one function defines the training
    step, and the trainer does the rest.
- `TinyStoriesBatch::window`, `TinyStoriesBatcher` and `TinyStoriesItem` in
  `src/examples/tiny_stories/dataset.rs`: a test builds a `Dataloader` from an
  `InMemDataset<TinyStoriesItem>` with no download.
- The two impls of today: `../burn-mamba/examples/tiny-stories/training.rs` and
  `../burn-mamba/examples/hnet-stories/training.rs`. Read them for the exact order
  of each training step.
- Test harnesses to copy: `src/examples/session/tests.rs` (a `Session` with its
  `MetricsLog` in a temp dir), `src/examples/cli/tests.rs` (`parse`: an `AppArgs`
  on a temp artifacts dir), and `src/utils/test_helpers.rs` (`test_device`,
  `dtype_tol`, `max_rel_diff`).
- The seam: "One module alone" of `docs/agents/testing.md`. The new tests go in
  `src/examples/tiny_stories/lm/tests.rs`, with the feature `examples-common`.
- `GLOSSARY.md`: **Window**, **Training step**, **Extra loss** and **Extra pass**.
  The triage added the last two.

**Burn autodiff rules** (`docs/burn/autodiff-semantics.md`):

- §1 rule 7 and §5.2: one backward for each graph. The extra loss joins the main loss
  before the one backward of the window. The extra pass has a forward of its own, so
  its backward reaches no consumed step.
- §1 rule 4: `detach` keeps the tensor on autodiff and starts a new lineage. After
  the backward of the window, the loop detaches the carried caches with
  `cache_detach`. So the backward of the next window stops at its own first token.
- §1 rule 8, §10 "Evaluation during training" and §11 trap 13: the validation and the
  samples run on `net.valid()`, never on the training network.
- §11 trap 11: a cache that the first backward used, then fed to a second pass,
  panics. The extra pass does not read the caches of the window.
- The fake network of the tests holds `Param`s on `test_device().autodiff()`. Its
  gradients come from `GradientsParams::from_grads`.

**Acceptance criteria:**

- [ ] `LmExample`, `LmWindow` and `LmModel<E>` have the shapes of **Key interfaces**,
      with a doc for each public item. The trait has no other member.
- [ ] `train_epochs` is public, and it runs the epoch loop of **Desired behavior**.
      `epoch_train` and `epoch_valid` of `tiny_stories::lm` are private.
- [ ] The loop runs the training step in the order of **Key interfaces**.
- [ ] `LmModel<E>` implements `TrainStep` and `InferenceStep` as **Key interfaces**
      says. Their docs say why `TrainStep::step` has no VRAM step and no update.
- [ ] A fake example in `src/examples/tiny_stories/lm/tests.rs`:
      - Its `Network` holds two `Param<Tensor<1>>` of `VOCAB_SIZE + 1` logits,
        broadcast over the positions. The second one is the parameter of a learning
        rate group of its own.
      - Its `Caches` is a `Tensor<2>`. The cache of a window is the cache that it got
        plus a function of the parameters, so a missing detach shows in the
        gradients.
      - It records each call of its methods.
      - The tests use stories in memory, plain SGD (`OptimizerKind::Sgd`, so an
        update is `p − lr·g`), a temp artifacts dir and flex.
- [ ] The tests assert these points. Each check of a value is within
      `dtype_tol(1e-5)` with `max_rel_diff`, except where it says "equal".
      1. **Carried caches**: window 0 of a story gets `None`. Window `w > 0` gets the
         caches of window `w − 1`, with equal values. The gradient of window `w`
         does not reach window `w − 1`: the update matches the closed form of one
         window. Each new story starts from `None`.
      2. **The count**: the training forwards get `Some(0), Some(1), …`, across all
         epochs of one `train_epochs` call. The validation forwards get `None`.
      3. **Extra loss**: the update includes its gradient. The `loss` of each `train`
         line of `metrics.jsonl` is the main loss alone.
      4. **Extra pass**: it gets the positions `batch_size · seq_len` of the window.
         Its gradient adds to the update. `end_training_step` runs once for each
         training step, after the forward and the extra pass of the window.
      5. **Learning rates**: each group updates at its own rate, from the LR of the
         LR schedule at that training step.
      6. **The epoch loop**: with a `max_batches` budget that stops inside the second
         epoch, `metrics.jsonl` holds in order:
         - the `start` line,
         - a capped `valid` line at training step 0,
         - the `train` lines, and the `valid` lines that `valid_every` makes due,
         - a full `valid` line at the end of each epoch, the last one included.

         After the run, the saved model equals the returned network, and the saved
         progress holds the count of the last training step.
      7. **Burn's traits**: `TrainStep::step` gives the output of `forward_window`
         from a zero state (equal). Its gradients include the extra loss and the
         extra pass (the closed form of the fake). It calls `end_training_step` once,
         and `forward_window` gets `window = None`. `InferenceStep::step` gives the
         output of `forward_window` from a zero state (equal).
- [ ] The test module opens with a header that lists what its tests assert, as the
      other test modules of the crate do.
- [ ] A test that passes at its first run gets the check of "A test that cannot fail
      first" (`docs/agents/testing.md`). The **Mutation result** under `## Comments`
      gives each break and the tests that it failed.
- [ ] The docs describe the code of this ticket:
      - The header of `lm.rs` names `LmExample`, `LmModel` and `train_epochs`. It
        describes the training step of the loop, and it names no wrapper and no
        `detach_caches`.
      - Each doc link to `epoch_train` or `epoch_valid` (in `lm.rs` and `dataset.rs`)
        names `train_epochs`. rustdoc warns on a link to a private item.
      - The doc of `prof::extra` says "an extra pass" and does not say "auxiliary
        loss". The glossary avoids that word.
      - The row "One module alone" of `docs/agents/testing.md` names the loop tests,
        as it names the `Session` tests.
- [ ] `Cargo.toml` has version 0.47.0, from the first commit that breaks the public
      API. If another ticket took 0.47.0 first, take the next minor version.
- [ ] `cargo test --lib --features examples-common -- --test-threads=1` passes.
- [ ] `./scripts/check.sh` passes. `cargo check --all-targets --features
      examples-common` and `cargo doc --no-deps --features examples-common` give no
      warnings.
- [ ] The coverage gate of `docs/agents/testing.md`, with `BASE` the last commit
      before this ticket. Save the base report at the start, in the background. The
      compare shows no lost item, or the **Coverage result** under `## Comments`
      names each lost item with its reason.

**Out of scope:**

- `Session` and the order of its calls. The triage of ticket 03 kept them ("The
  redesign waits").
- The MNIST loop, `Trainer` and the reset loops of burn-mamba.
- burn-mamba: ticket 26 moves the examples, and ticket 25 fixes the positions of the
  contrast. burn-deltanet is outdated, and a change does not need to update it.
- A change of a value or of the order of an op. The values of burn-mamba ticket 26
  must match its base exactly.
- Captured steps (ticket 04).

### Triage notes

**Checks against the code** (burn-stack `2f1fc06`, the pin of burn-mamba `10392af0`):

- The claim of the ticket holds: 7 methods, 2 types, and the repeated sequence. After
  ticket 12, each `detach_caches` is one call of `cache_detach`.
- The ticket missed these parts: `valid` and `valid_window` are also the same in both
  impls. The H-Net chunk log reads the VRAM count. The contrast also calls
  `prof::extra` and `Feed::end_training_step`. The two `train()` functions repeat
  their epoch loop. Nothing calls the `TrainStep` and `InferenceStep` impls of
  tiny-stories.
- The contrast divides its LM term by `2 · batch_size · seq_len`, not by
  `batch_size · seq_len`. burn-mamba ticket 25 fixes it before ticket 26.
- The runs of both examples repeat exactly on flex with one dataloader worker. At
  `10392af0`, each example ran twice (30 training steps, tiny models). The two runs
  gave:
  - equal `metrics.jsonl` lines without the clock fields,
  - equal samples and contrast logs,
  - `model.bpk` files that differ only in the random parameter ids.

  The scripts and the runs are in the burn-mamba `tmp/t15/` and
  `examples/{tiny-stories,hnet-stories}/tmp/t15/`.

**Decisions of the maintainer, with the rejected options:**

- The loop holds the network, and the settings type implements the trait.
  - Rejected: accessors on `Wrap` (`network()`, `into_parts()`).
  - Rejected: `#[derive(Module)]` on `Wrap`. It changes the paths of the records of
    the checkpoints, and the H-Net learning rate groups match on the path prefix
    `hnet.main.`.
- The hook is an extra pass whose loss the loop handles, so each timer is in the
  loop.
  - Rejected: `after_backward(grads) -> grads`. Its timers would stay in the example.
- Burn's traits stay, on the pair `LmModel<E>`, in burn-stack. A reader that knows
  Burn expects them.
  - Rejected: a delete.
  - Rejected: one copy in each example.
  - Rejected: a loop that calls them. `TrainStep::step` returns the gradients, so the
    backward is inside it. The carried caches and the class cursor do not fit its
    `Input`, and its `Output` must be `ItemLazy`.
- The count of the training windows is a local of `train_epochs`.
  - Rejected: a static. The tests of one process would share it.
  - Rejected: the count of the `Session`. It continues from a resume and counts the
    skipped windows, so the cleanup schedule and the chunk log would change.
- `TrainStep::step` has no VRAM step.
  - Rejected: the pair holds the cap and a count. The count would need interior
    mutability, for a path that nothing calls.
- One forward serves the training and the validation. The H-Net computes its ratio
  loss in a validation too, and the loop ignores it.
- The epoch loop of `train()` joins this ticket (`train_epochs`).

### Mutation result

The new tests need the new trait to compile, so each test passed at its first run. Each
break below went into `src/examples/tiny_stories/lm.rs`. Then the run of the test of its
row, with `cargo test --lib --features examples-common -- --test-threads=1`, and the
undo. Each break failed its test.

| Break | Failed test, and its message |
|---|---|
| The loop carries the final caches with no `cache_detach` | `a_window_starts_from_the_final_caches_of_the_window_before_it`: Burn panics, "graph tape has already been consumed" |
| The loop gives `None` caches to each window | `a_window_starts_from_the_final_caches_of_the_window_before_it`: "training forward 1" |
| A training forward gets the index of its window in the run, not the count of the call | `the_training_forwards_count_the_windows_of_the_call` |
| A validation forward gets `Some(0)` | `the_training_forwards_count_the_windows_of_the_call`: "a validation forward has no window index" |
| The backward adds `0 · extra_loss` | `the_extra_loss_trains_and_the_metrics_report_the_lm_loss`: the update of `first` |
| The output of a training step holds the LM loss plus the extra loss | `the_extra_loss_trains_and_the_metrics_report_the_lm_loss`: "train line 0" |
| The extra pass gets the batch size as its positions | `the_extra_pass_gets_the_positions_and_adds_its_gradients`: the update of `second` |
| The loop drops the gradients of the extra pass | `the_extra_pass_gets_the_positions_and_adds_its_gradients`: the update of `second` |
| `end_training_step` runs before the extra pass | `the_extra_pass_gets_the_positions_and_adds_its_gradients`: the call order |
| The update takes the base LR of the rates of the example | `each_group_trains_at_its_own_rate_from_the_lr_schedule`: the update of `second` |
| `learning_rates` gets the LR of the training step before | `each_group_trains_at_its_own_rate_from_the_lr_schedule`: the rates |
| The initial validation reads the whole split | `the_epoch_loop_validates_at_its_cadence_and_stops_at_the_budget`: the log lines |
| `train_epochs` saves the model before the epoch, not after it | `the_epoch_loop_validates_at_its_cadence_and_stops_at_the_budget`: "the saved model is the returned network" |
| `train_epochs` does not stop at the budget | `the_epoch_loop_validates_at_its_cadence_and_stops_at_the_budget`: the log lines |
| `TrainStep::step` gives the forward `Some(0)` | `burns_traits_run_one_window_from_a_zero_state`: "the forward has no window index" |
| `InferenceStep::step` runs a second forward from the caches of the first | `burns_traits_run_one_window_from_a_zero_state`: "one forward" |

The first run of the budget break passed. The budget stopped inside epoch 2, which was
the last epoch, so the loop had no epoch to skip. The test now runs 3 epochs, and the
break fails it.

Each break is undone. A search of `git diff` for the break expressions finds none.

### Coverage result

`BASE` is `941d151`, the last commit before this ticket. Its report is
`tmp/t15/coverage-base.json`. `./scripts/check.sh --coverage-base
tmp/t15/coverage-base.json` passed, and its compare shows no lost item:

| measure | base | working tree |
|---|---|---|
| lines | 4779 of 6794 (70.3%) | 5233 of 6889 (76.0%) |
| branches | 383 of 676 (56.7%) | 407 of 684 (59.5%) |
| conditions | 156 of 338 (46.2%) | 162 of 342 (47.4%) |

### Review

`/mattpocock-skills:code-review` ran on `git diff 941d151`, with one Standards agent,
then one Spec agent. Their reports are `tmp/t15/review-standards.md` and
`tmp/t15/review-spec.md`.

**The test optimizer.** The criteria ask for `OptimizerKind::Sgd`. Its default config
`sgd_config()` clips each gradient value at 1.0, so an update is not always `p − lr·g`.
The tests use `OptimizerConfig::new(SgdConfig::new().into())` and `SgdConfig::new().init()`:
the same kind (`OptimizerKind::Sgd`), with no clipping.

Fixed:

- The comment on the frontier said that its statistics accumulate over the run. The
  loop clears them at each epoch, so the comment now says that.
- `learning_rates` runs between `prof::opt_start` and `prof::opt_end`, as step 12 says.
  No value changes, only the split of the `gap` and `opt` phases.
- "Training step" names the forward, the backward and the update. The docs of
  `TrainStep::step` and of the private function `window_gradients` (named
  `train_window` before the review) call them a part of the training step.
- The loss of the extra pass is `pass_loss`, not `extra_loss` (a glossary term).
- `LmLoop` keeps a reference to `TrainingStepFlags`, not two of its fields. Its count
  is `trained_windows`.
- `vram::cleanup` counts the windows of the training loop, not of the process. The doc
  of `prof::extra` says "on a batch of its own".
- In the tests: one `impl Call` in place of five filters, a `stories` helper, the
  coefficients `EXTRA_LOSS_SCALE` and `EXTRA_PASS_SCALE`, `update_lrs`, and no shape
  suffix outside the notation table.

Kept: the parser of the metrics lines in the tests (`field`). The `Session` tests
compare whole lines without the clock. These tests read single fields.
