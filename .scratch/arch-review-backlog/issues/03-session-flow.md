# 03: Tests of `Session` with no model, and a check that runs the tests of `examples`

Status: resolved

Blocked by: None

From the architecture review of 2026-11-03. Line numbers are those of commit
`ec7c913`.

**Files:** `src/examples/session.rs`, `src/examples/cli/tests.rs` (the test style),
`src/examples/mnist/classify.rs:107-177` and `src/examples/tiny_stories/lm.rs:728-845`
(the two loop shapes), `scripts/check.sh`, `scripts/coverage.py`.

**Problem:** `Session` has no test. Ten epoch loops call its methods by hand, in one
order. No doc gives that order in full, and the compiler does not check it. The due
checks, the budget stop, the epoch end and the resume have subtle rules.

Also, `scripts/check.sh` does not run the tests of `examples`. It runs
`cargo test --lib` with the default features, and `examples-common` is not a
default feature. So the five test modules under `src/examples/` do not run, and
`scripts/coverage.py` does not count the code of `examples`. New `Session` tests
would have the same gap.

Also, the doc of `Cadence::valid_batches` and the flag line of `--valid-batches` say
"a periodic validation". The examples apply the cap to their other validations too,
except a full validation.

**Direction:** Model-free tests drive `Session` in the order of the epoch loops. They
lock in the current behavior, so a later change to `Session` has a test. The check
runs them, with the other tests of `examples`, and the coverage counts `examples`.
The doc of `valid_batches` states the rule that the code follows.

## Comments

## Agent Brief

**Category:** enhancement
**Summary:** Add model-free tests of `Session`. Make the check run the tests of
`examples` and count the coverage of `examples`. Correct the doc of
`valid_batches`.

**Current behavior:**
`Session` (module `examples::session`, feature `examples-common`) holds the control
state of a training run: `TrainingProgress`, `Budget`, `Cadence`, the LR schedule and
`MetricsLog`. No test calls it. The epoch loops of the examples call it in this
order:

1. `epochs(num_epochs)` gives the epochs left.
2. In each epoch, the loop takes at most `batch_limit(batches_per_epoch)` dataloader
   items.
3. For each item, the loop calls `begin_batch()`, then `begin_training_step(items)`
   once for each training step. Most examples take one training step for each item.
   The character LM takes one training step for each window. It stops the item early
   when its gate drops a window or when the budget is exhausted. Then it calls
   `skip_training_steps(n)` for the windows that it did not train.
4. After each item, the loop calls `checkpoint_due()` (true: save the model and the
   optimizer), then `valid_due()` (true: run a validation). Then it stops the epoch
   if `is_exhausted()`.
5. After the epoch, the loop calls `end_epoch(batches_per_epoch)`. Then it saves the
   `progress()` with the optimizer, and it stops if `is_exhausted()`.

The check script of the repo runs the lib tests with the default features only. The
module `examples` exists only with the feature `examples-common`, so the check does
not compile or run its tests. The coverage script runs the lib tests with no
feature option, so its report does not count `examples`. The check script of
burn-mamba runs the same coverage script on burn-mamba, which has no
`examples-common` feature.

Three texts describe `Cadence::valid_batches`. They are its field doc, the flag
line of `--valid-batches` in the `HELP` text of the CLI module, and the
`BEHAVIOR OVERVIEW` list of `HELP`. The field doc and the flag line say "the
batches that a periodic validation reads". The list says "--valid-batches caps
the batches that a validation reads".

The code follows the list: each example caps its initial and periodic
validations. The reset and tally ladders also cap their final validation. The
other examples run a full validation at each epoch end, with no cap.

**Desired behavior:**
A test module of `Session` drives the loop order above with no model, no tensor and
no device. Its tests assert the behavior in the criteria below. The module changes
no code outside the tests.

The check of the repo runs every lib test, the tests of `examples` included. The
coverage report of the check counts the code of `examples`. The coverage of a crate
that does not ask for a feature stays as it is.

The three texts of `valid_batches` state one rule: the cap applies to each
validation, except a full validation.

**Key interfaces:**

- `Session::new(progress, budget, cadence, lr_schedule, items_total, log)`: the seam.
  The `MetricsLog` opens in a temporary directory, through the `temp_dir` crate (as
  the `cli` tests do).
- `TrainingProgress` (it is `Clone`): a resume builds a new `Session` from a copy of
  the `progress()` of the old one.
- `Budget::new(max_batches, max_time)`: `max_batches` stops a run after a known count
  of training steps.
- `Cadence { checkpoint_every, valid_every, valid_batches }`.
- `Lr`: an LR schedule whose LR changes with the count (for example, `LinearLr`)
  shows that a resume continues the LR schedule.
- `scripts/check.sh`: the check of the repo. CI runs it.
- `scripts/coverage.py [CRATE] [--files] [--save FILE] [--base BASE]`: the coverage
  of the `src/` of a crate by its lib tests. burn-mamba runs it too. A saved report
  names its crate, and a compare warns when two reports name different crates.
- `Cadence::valid_batches` and the `HELP` text of the CLI module (`AppArgs` prints
  it for `--help`): the three texts of the cap.

**Acceptance criteria:**

- [ ] A test helper drives the loop order above. It takes the epochs, the batches per
      epoch and the training steps for each item. It records the count, the LR, the
      epoch and the batch of each training step. It records the result of
      `checkpoint_due` and `valid_due` after each item.
- [ ] Resume, with one training step for each item: a `max_batches` budget stops a
      run, and a second run resumes from its `progress()`. The two runs together
      record the same sequence as one run with no budget. One test stops inside an
      epoch. One test stops at the last batch of an epoch.
- [ ] Epoch end: when the budget stops an epoch before its last batch, `end_epoch`
      keeps the epoch and the batch. When the epoch is complete, `end_epoch` moves to
      the next epoch at batch 0. This is also true when the budget is exhausted at
      the last batch.
- [ ] `batch_limit` gives the batches left in the epoch, capped by the training steps
      left in the budget.
- [ ] After the last epoch is complete, `epochs` of a resumed session is empty.
- [ ] Cadence: `checkpoint_due` and `valid_due` are true at the first poll after the
      count passes a multiple of the interval. A second poll at the same count is
      false. One poll is true only once, also when the count passed several
      multiples since the last poll. A poll before any training step is false. With
      `None`, they are never true.
- [ ] A resumed session is next due at the first multiple above the count that it
      resumed from.
- [ ] `skip_training_steps(n)` adds `n` to the count, and the due checks include the
      skipped training steps. It does not charge the budget.
- [ ] `validated_now` is true for a new session and for a resumed one, because the
      caller runs an initial validation. It is false after a training step. It is
      true again after `valid_due` returns true.
- [ ] `meta()` gives the count and the LR of the last training step, and the items
      that this session processed.
- [ ] `MetricsLog`: the test reads `metrics.jsonl` back. Each session writes one
      `start` line first. Each line has the `training_step`, `epoch` and `batch` of
      the progress. A `train` line has `lr` and the given fields, and a `valid` line
      has `split`. A non-finite value is `null`. A second session adds its lines to
      the same file.
- [ ] The test module starts with a header that lists what its tests assert, as the
      other test modules of the crate do.
- [ ] The check script runs the lib tests with `examples-common` on. One run is
      enough while only the `examples` module depends on that feature. The
      `cargo check --all-targets` of the default features stays.
- [ ] The check script compiles and runs the tests of `examples`, the new `Session`
      tests included. A failing test of `examples` makes the check fail.
- [ ] The coverage script takes an option that gives the cargo features of its run
      (for example, `--features examples-common`). The check script gives that
      option, so the report counts the code of `examples`.
- [ ] Without that option, the coverage script runs as it does now. The coverage
      step of the burn-mamba check does not change.
- [ ] With `--base` and a revision, the base run uses the same features as the run
      of the working tree. A report records its features. A compare warns when the
      two reports have different features, as it does for two crates. A report that
      `--save` wrote before this change still loads.
- [ ] `scripts/coverage.py --selftest` passes, and it tests the new option.
- [ ] Each doc that gives the lib test command or tells what the coverage counts
      agrees with the change. These docs are the burn-stack `CLAUDE.md`,
      `docs/agents/testing.md` and the header of the coverage script.
- [ ] The field doc of `Cadence::valid_batches` is this text (the maintainer
      approved it):

      ```rust
      /// The batches that a validation reads. `None` ⇒ the whole split. A full
      /// validation does not use this cap. Some examples run one at each epoch end.
      ```

- [ ] The flag line of `HELP` is
      `--valid-batches <N>     The batches that a validation reads (not a full validation)`,
      in the column layout of the other flag lines.
- [ ] The `BEHAVIOR OVERVIEW` list of `HELP` has a new sentence after the
      `--valid-batches` sentence. The new sentence is "Some examples also run a full
      validation at each epoch end, which reads the whole split."
- [ ] No other text of the repo describes `valid_batches` as the cap of a periodic
      validation only.
- [ ] `./scripts/check.sh` passes. `cargo check --all-targets --features
      examples-common` and `cargo doc --no-deps` give no warnings.

**Out of scope:**

- A change to the behavior of `Session` or of an epoch loop. If a test shows a
  behavior that looks wrong, the test locks in the current behavior, and a note
  below this brief names it.
- A change to the validations that `valid_batches` caps. With `--valid-batches N`,
  the final validation of reset and tally stays capped.
- The copy of the help in `../burn-mamba/examples/README.md`. The burn-mamba ticket
  `.scratch/arch-review-backlog/issues/17-valid-batches-help-copy.md` updates it
  after the pin moves.
- Any other change in burn-mamba. This ticket does not move the pin and does not
  change the version.

### Triage check

At commit `ec7c913`, `cargo test --lib --features examples-common -- --test-threads=1`
passes on flex: 237 tests pass, none fail, and 4 are ignored. The 25 tests of
`examples` pass, and none of them is ignored. So the change to the check script
does not need a fix of an existing test. The first build with the feature took
about 9 minutes.

### The redesign waits

The review proposed that `Session` takes the decision after each training step: what
to save, when to run a validation and when to stop. Triage keeps only the tests,
because:

- All ten loops call `Session` in the same order. Neither repo has a fix for an
  order bug.
- One of the order rules of the review was wrong. `validated_now` stays correct when a
  loop polls `valid_due` less often than once for each training step. The two
  hidden facts are different: `Session::new` counts the start as a validation, and a
  validation outside `valid_due` does not count.
- The redesign changes the public API of burn-stack. burn-mamba then moves its pin.
  Each repo changes its minor version.
- The decision must come after each dataloader item, not after each training step.
  The character LM cannot save in the middle of its windows, because the cache of
  the item would be lost.
- A callback that runs a validation needs `&mut Session` while `Session` calls it. A
  returned value (for example, a struct of due flags) does not have this problem.
- burn-mamba `.scratch/arch-review-backlog/issues/09-reset-loop.md` merges the six
  reset copies of the loop. Then five loops keep the order.

Open the redesign again if an order bug occurs, or if a new loop shape does not fit
the current calls.

### The decision on `valid_batches`

The maintainer kept the code and corrected the doc. This table gives how each
validation reads the split:

| Validation | mnist-class, mnist-ae, tiny-stories, hnet-stories | reset (6 rungs), tally |
|---|---|---|
| Initial | capped | capped |
| Periodic (`--valid-every`) | capped | capped |
| Full, at each epoch end | the whole split | none |
| Final, when the last training step has no validation | none | capped |

The default of reset and tally is `None` (the whole split). So only a run with
`--valid-batches N` gives a capped final accuracy. A change that makes that final
validation full touches seven burn-mamba files. It waits for burn-mamba ticket
`09-reset-loop`, which can merge those loops first.

### Implementation notes

BASE is `9286932`. No code outside the tests changes.

- `src/examples/session/tests.rs` has 16 tests. The function `drive` calls `Session` in
  the order of the brief, with `windows` training steps for each item. An item stops
  when the budget is exhausted, and the loop skips its other windows, as the character
  LM does. `drive` has no gate. The LR schedule is a ramp whose LR at the count `n` is
  `n`, so a resume that restarts the LR schedule gives a different LR.
- `scripts/coverage.py` has the option `--features`. It goes to `cargo llvm-cov`, to the
  run of a base revision and to the report (`"features"`). A report with no
  `"features"` loads as a run with no `--features`, so the format stays 1. A compare
  warns when the features differ. The heading names the features. `main` takes
  `argv`, so a selftest can run it with stubs of `measure` and `measure_revision`.
- By default, `cargo llvm-cov report` drops each file in a directory `tests`,
  `examples` or `benches`, at any depth. So with `--features examples-common` alone,
  the report still had no file of `src/examples/`: the first `./scripts/check.sh` gave
  4030 of 4533 lines, as with no feature. The report calls of the script now give
  `--no-default-ignore-filename-regex`, and `counted_path` selects the files, as
  before. (cargo-llvm-cov 0.9.2 also takes the old name
  `--disable-default-ignore-filename-regex`, with a warning.)
- On the counts of that run, `tmp/t03/filter_diff.py` reads the items with and
  without the filter. burn-stack: 13 files of `src/examples/` join (6794 lines), and
  each other file keeps the same items. burn-mamba (its last coverage run): the same
  59 files with the same items. So the coverage of burn-mamba does not change.
- The flag is on each run, also with no `--features`. So the arguments of `cargo
  llvm-cov report` change for every crate, but the report items do not. The exports are
  larger, because they keep the files that the filter dropped, and `counted_path` then
  drops them. On burn-stack, the JSON export goes from 0.34 MB to 1.0 MB. Each report
  call takes less than one second, with or without the filter.
- `scripts/check.sh` runs `cargo test --lib --features examples-common` and the coverage
  with the same feature. `cargo check --all-targets` and `cargo check --features
  examples-common` stay.
- `docs/agents/testing.md`: the coverage section, the command that saves a base report
  (it now gives `--features examples-common`) and the row "One module alone".

### Subtle behavior that the tests assert

None of these looks like a bug. Each one is subtle, so a test names it.

- When the budget stops an item of several windows, the loop skips the windows that it
  did not train. So the count passes the training steps: with `--max-batches 4` and 3
  windows for each item, the count is 6. A resume starts at count 7.
  (`the_budget_stops_an_item_and_skips_the_rest_of_its_windows`)
- After a skip, `meta().iteration` includes the skipped training steps, and
  `meta().lr` stays the LR of the last training step taken. A session resumed at that
  count starts with the LR of the count. So the two sessions give a different
  `meta().lr` at the same count. The burn metrics read it, the training does not.
  (`the_metadata_gives_the_last_training_step_and_the_items_of_this_session`)
- A due check stays on the multiples of its interval. After a true poll at count 5
  with an interval of 4, the next true poll is at count 8, not 9.
  (`a_checkpoint_is_due_once_after_each_multiple`)

### Mutation result

The tests pass at their first run, because they assert the current behavior. So each
break below goes into the code, then the run of
`cargo test --lib --features examples-common -- --test-threads=1 examples::session`
(`tmp/t03/mutant.sh`), then the undo. Each test fails under one break or more.

| Break in `src/examples/session.rs` | Failed tests |
|---|---|
| R1: `end_epoch` keeps an epoch that the budget stops at its last batch | `the_epoch_end_goes_to_the_next_epoch_when_the_budget_stops_at_the_last_batch`, `a_session_resumed_after_the_last_epoch_has_no_epoch_left` |
| R2: `end_epoch` always moves to the next epoch | `the_epoch_end_keeps_an_epoch_that_the_budget_stops`, `a_resume_inside_an_epoch_continues_one_run`, `the_budget_stops_an_item_and_skips_the_rest_of_its_windows` |
| R3: `batch_limit` ignores the budget | `the_batch_limit_is_the_rest_of_the_epoch_capped_by_the_budget`, `skipped_training_steps_count_for_the_due_checks_and_not_for_the_budget` |
| R4: a true due check does not record its count | `a_checkpoint_is_due_once_after_each_multiple`, `a_validation_is_due_once_after_each_multiple`, `a_run_with_no_budget_trains_each_batch_once`, the two resume tests, `validated_now_holds_at_the_start_and_after_a_due_validation` |
| R5: `Session::new` counts the due checks from 0 | the two resume tests, `a_resumed_session_is_next_due_at_the_first_multiple_above_its_count`, `validated_now_holds_at_the_start_and_after_a_due_validation` |
| R6: a skip does not add to the count | `skipped_training_steps_count_for_the_due_checks_and_not_for_the_budget`, `the_budget_stops_an_item_and_skips_the_rest_of_its_windows`, `the_metadata_gives_the_last_training_step_and_the_items_of_this_session`, `validated_now_holds_at_the_start_and_after_a_due_validation` |
| R7: a skip charges the budget | `skipped_training_steps_count_for_the_due_checks_and_not_for_the_budget` |
| R8: the LR of a training step is the LR of the count before it | `a_run_with_no_budget_trains_each_batch_once`, `the_budget_stops_an_item_and_skips_the_rest_of_its_windows`, the metadata test, the metrics log test |
| R9: the LR schedule restarts at each session | the two resume tests, the metadata test, the metrics log test |
| R10: `meta()` does not count the items | the metadata test |
| R11: the log writes a non-finite value as is | the metrics log test |
| R12: `epochs` starts at epoch 1 | the two resume tests, the two epoch end tests, `a_session_resumed_after_the_last_epoch_has_no_epoch_left` |
| R13: with no interval, a due check is always true | `nothing_is_due_with_no_interval`, `the_budget_stops_an_item_and_skips_the_rest_of_its_windows` |
| R14: a resumed session writes no `start` line | the metrics log test |
| R15: `Session::new` gives `meta()` the LR of count 0 | the metadata test |

R1 does not fail `a_resume_after_the_last_batch_of_an_epoch_continues_one_run`: the
resumed loop finds no batch left in epoch 2, closes it, and trains epoch 3. R8 does not
fail the resume tests, because the two runs have the same shift.

The new selftests of `scripts/coverage.py` had the same check. Each break failed one
selftest, and each new selftest failed:

| Break in `scripts/coverage.py` | Failed selftest |
|---|---|
| `lib_test_args` ignores the features | `the_features_reach_the_test_run` |
| `report_args` keeps the default file filter of `cargo llvm-cov` | `a_report_keeps_the_files_of_an_examples_directory` |
| `main` gives no features to the run of `--base REV` | `a_base_revision_runs_with_the_features_of_the_working_tree` |
| `from_json` has no default for `features` | `a_saved_report_keeps_its_features` |
| `compare` gives no warning for the features | `the_compare_warns_when_the_features_differ` |
| `label` does not name the features | `a_base_revision_runs_with_the_features_of_the_working_tree` (the heading) |

Each break is undone. `git diff` of `src/examples/session.rs` holds only the `mod tests`
line and the doc of `valid_batches`. The renames of the review came after these runs.
They change no behavior, and the tables give the names after the renames.

### Review

`/mattpocock-skills:code-review` ran on `git diff 9286932`, with one Standards agent and
then one Spec agent. The reports are `tmp/t03/review-standards.md` and
`tmp/t03/review-spec.md`. The Spec agent found each acceptance criterion met, or
waiting for the last check run.

Fixed (Standards):

- The selftest table had no row for the `report_args` break. The row is there.
- The type `Step` named one training step, and the glossary avoids "step" alone for
  that. The type is `TrainingStep`, with the field `count`. The fields of the records
  are `Run::training_steps` and `Poll::count`.
- Two comments of `coverage.py` told of an earlier script. They give the report format.
- A new paragraph of `CLAUDE.md` repeated the comment of the test command. It is gone.
- Two phrasal verbs: a test name ("moves on") and a heading of these notes ("lock in").
- Smells: `depth` is `trained`, and `test_args` is `lib_test_args`. `check_a_due_check`
  builds its cadence from `EVERY_4`, which two other tests also use. The new selftests
  share `small_report`.

Fixed (Spec):

- These notes state that the report arguments change for each run, and that the report
  items do not.
- The header of `coverage.py` gives the lib test command with `[--features FEATURES]`.
- The test header says that the log adds a line for each call of `log_train` and of
  `log_valid`.

Not changed: the tuple `(count, epoch, batch)` of the tests stays a tuple. The Standards
agent called it a possible data clump. The older selftests keep their own
`make_report` calls.

The last check run showed that cargo-llvm-cov 0.9.2 renamed the flag of `report_args`.
The script gives the new name, `--no-default-ignore-filename-regex`.

### Test results

After the fixes of the review:

- `./scripts/check.sh` passes, with no warning. The lib tests with `examples-common`:
  254 passed, 0 failed, 4 ignored. The 16 `Session` tests are part of them.
- `scripts/coverage.py --selftest`: 11 of 11 pass.
- The coverage of the check, with `--features examples-common`: lines 4779 of 6794
  (70.3%), branches 383 of 676 (56.7%), conditions 156 of 338 (46.2%). The report
  counts the 13 files of `src/examples/` that are not test files.
- `cargo check --all-targets --features examples-common`, `cargo check --all-targets`
  and `cargo doc --no-deps` (with and without `examples-common`) give no warning.
