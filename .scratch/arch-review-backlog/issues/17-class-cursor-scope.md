# 17: One method for the `enter` and `leave` of the class cursors

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of commit
`b198fa5`.

**Files:** `src/modules/network.rs:108-112,213-215,236-238`, `src/utils/class/`
(`ClassCursors::enter`, `ClassCursors::leave`).

**Problem:** A network calls `class.enter(&self.class_tokens)` before it runs its
stack, and `class.leave(saved)` after it. The pair is at three sites of `network.rs`.
Each site keeps `saved` by hand. A site with no `leave` compiles, and the cursors of
the next call are then wrong.

**Direction:** One method of `ClassCursors` takes the class tokens and a closure. It
calls `enter`, runs the closure and calls `leave`. `enter` and `leave` become private
to the class module.

**Callers:** A grep of the non-test code of burn-stack and of burn-mamba (`src/` and
`examples/`) finds no other call of `enter` or `leave`. The tests were not read.

## Comments

## Agent Brief

**Category:** enhancement
**Summary:** One method of `ClassCursors` runs a closure at the inner marker level
and then restores the length hint. `enter` and `leave` go.

**Current behavior:**
`ClassCursors` holds the length hint (`full_len`) and one cursor for each marker
level. `LatentNetwork` is the only container with two marker levels: its class
tokens, and the class latents of its stack. Before it runs the stack, it makes the
hint longer by the number of its class tokens that land. After the stack, it
restores the hint.

Three methods do this by hand: `forward`, `prime` and the private `step_one`. Each
one calls `let saved = class.enter(&self.class_tokens)`, runs the stack, and then
calls `class.leave(saved)`. `enter` and `leave` are `pub(crate)` methods of
`ClassCursors`. A method with no `leave` compiles. Then the hint of the next call is
too long, and a `Middle`, `End` or `Custom` class token lands at the wrong position.

All three sites pair the two calls correctly. This ticket makes the hazard
impossible. It does not fix a bug.

**Desired behavior:**

- One `pub(crate)` method of `ClassCursors` takes the markers of the outer level and
  a closure. The method:
  1. saves the hint,
  2. makes the hint longer by `landing_count(markers, hint)`,
  3. calls the closure with `&mut ClassCursors`,
  4. restores the saved hint,
  5. returns the value of the closure.
- The method restores only the hint. The cursors that the closure writes
  (`network`, `stack`) keep their new values.
- An open-ended stream (`full_len == None`) keeps `None` in the closure and after it.
- The three sites of `LatentNetwork` call this method. No site keeps a saved hint.
- The diff deletes `enter` and `leave`. The maintainer chose this over two private
  helpers, because the new method is their only caller.
- Each call of `LatentNetwork` gives the same output as before.
- The implementer picks the name of the method. Use the glossary terms "marker level"
  and "length hint" (`GLOSSARY.md`, section "Class markers") in the name or in its
  doc.

**Key interfaces:**

- `ClassCursors` (the class module of `utils`): the new method has this shape:
  `fn <name><M: ClassMarker, R>(&mut self, markers: &[M], f: impl FnOnce(&mut Self) -> R) -> R`.
  It is `pub(crate)`, as `enter` and `leave` are.
- `LatentNetwork::forward`, `LatentNetwork::prime` and `LatentNetwork::step_one`: each
  one calls the new method around its call of the stack. Their signatures do not
  change.
- Each doc that names `enter` or `leave` of `ClassCursors` names the new method.

**Names that stay:**

The diff deletes `ClassCursors::enter`, `ClassCursors::leave`, their six calls in
`LatentNetwork` and the three `saved` bindings. Keep these look-alike names:

| Name | What it is |
|---|---|
| `enter_module` | A method of the `ModuleVisitor` trait of Burn. The reference tests, `optim::report`, `utils::init` and the H-Net tests implement it. |
| `landing_count` | The count of the markers that land in a sequence. The new method calls it. |
| `ClassCursor` | The cursor of one marker level, with its own copy of the hint. The insert and plan functions read it. |
| "leave" in prose | Many docs use the verb, for example "leaves the state". |

**References:**

- The module header of the class module, section "Streamed placement", and the doc
  of `ClassCursors`: the length hint, the cursors and the nesting of the levels.
- The doc of `landing_count`: why a `Custom` at or past the end does not land.
- Test seam: the row "One module alone" of `docs/agents/testing.md`. Put the new test
  in the sibling `tests.rs` of the class module. Copy the style of
  `class_window_plan_splits_a_sequence`. Use `ClassToken` markers, because the
  network level uses them.
- The section "A test that cannot fail first" of `docs/agents/testing.md`: the new
  test needs the new method to compile, so it passes at its first run.
- The tests that guard each site. Triage found them by reading, not by a run:
  - `forward`: `class_tokens_split_forward_matches_single_forward` (the reference
    class tests). Its `Start` and `End` tokens read the hint.
  - `step_one`: `class_tokens_step_matches_forward_with_full_len`.
  - `prime`: probably no test. The only test of `LatentNetwork::prime`,
    `latent_network_multi_gate_class_markers_prime_step_matches_forward`, uses only
    `Start` markers. A `Start` marker does not read the hint.

**Acceptance criteria:**

- [ ] In burn-stack, `rg -n '\.(enter|leave)\(' src` finds nothing.
- [ ] `ClassCursors` has no method `enter` or `leave`.
- [ ] A new unit test of the class module checks each item below with exact
      equality. The hint is a `usize`, so no tolerance applies. Command:
      `cargo test --lib -- --test-threads=1 <test name>`.
  1. In the closure, the hint equals the outer hint plus `landing_count`. The
     markers include a `Custom` at or past the end, so this count is less than
     `markers.len()`.
  2. After the call, the hint equals the outer hint.
  3. With `ClassCursors::stream()`, the hint is `None` in the closure and after it.
  4. The method returns the value of the closure.
  5. A cursor that the closure writes keeps its new value after the call.
- [ ] A **Mutation result** below this brief lists each break of the new method and
      the check of the new test that fails. Break the method once for each check. For
      example, skip the restore, skip the lengthening, or restore the whole struct.
      Run the test, see it fail, then undo the break.
- [ ] `cargo test --lib -- --test-threads=1` passes on flex. The class marker tests and
      the Multi-Gate tests of the reference containers pass with no change and with
      their own tolerances.
- [ ] `cargo check --all-targets`, `cargo check --features examples-common` and
      `cargo doc --no-deps` give no warnings.
- [ ] `./scripts/check.sh` passes.

**Out of scope:**

- A new test of `LatentNetwork::prime` with a class token that reads the hint. After
  this ticket, no site can skip the restore.
- A guard that restores the hint when the closure panics.
- A change to `VocabNetwork`, `Layers` or `BidiLayers`. Each one has one marker level
  and does not change the hint.
- A change to the public API. This ticket does not change the version, does not
  change burn-mamba and does not move the pin.

### Triage notes

- At commit `a8c38de`, a search for `.enter(` and `.leave(` finds only the six lines
  in `LatentNetwork`. The search covered `src`, `examples`, `benches` and the tests
  of burn-stack and burn-mamba. The tests do not call `enter` or `leave`.
- The body of this issue says that `enter` and `leave` "become private". They are
  `pub(crate)`, not public. The maintainer chose deletion over private helpers.
- The maintainer left the name of the method to the implementer.
- Triage did not run a mutation check of the three sites. The list of guard tests in
  **References** comes from reading the tests.
- Neither repo has a `.out-of-scope/` directory, so no prior rejection applies.

### Implementation notes

- The name is `ClassCursors::with_inner_level`. It is `pub(crate)`.
- The three sites of `LatentNetwork` pass `Some(class)` from the closure, in place of
  the reborrow `Some(&mut *class)`. Their comments do not change.
- The new test is `with_inner_level_lengthens_the_length_hint_then_restores_it`, in
  the tests of the class module. Its markers are `Start`, `End` and `Custom(5)` with a hint
  of 5, so the inner hint is 7 and `markers.len()` gives 8. Its closure writes
  `network` and `stack`. The second part runs an open-ended stream.

### Mutation result

Each break below fails the new test. Each run is
`cargo test --lib -- --test-threads=1 with_inner_level_lengthens_the_length_hint_then_restores_it`
on flex. Each break is undone.

| Break of `with_inner_level` | Failed check | Values |
|---|---|---|
| No restore of the hint after `f` | The cursors after the call | `full_len` is `Some(7)`, not `Some(5)` |
| No lengthening of the hint | The hint in the closure | `Some(5)`, not `Some(7)` |
| A restore of the whole struct | The cursors after the call | `network` and `stack` are 0, not 2 and 3 |
| `markers.len()` in place of `landing_count` | The hint in the closure | `Some(8)`, not `Some(7)` |
| A stream gets a hint: `Some(outer.unwrap_or(0) + …)` | The hint of the stream in the closure | `Some(0)`, not `None` |

The check of the returned value has no break that compiles. `R` is generic and `f` is
`FnOnce`, so the only value of type `R` is the one that `f` returns.

### Review

The standards review found no hard violation. It gave three changes, and each one is
in the diff:

- The doc of the new test said "one marker level down". The current docs put the
  network below the stack, so the doc says "at the inner marker level".
- The doc of `with_inner_level` said "this level". It says "the outer level".
- The name of the new test starts with the name of the method, as the names of the
  other tests of the module do.

The spec review found the diff in line with the brief. It asked for the stream break
and the note on the returned value above.

### Test results

- Red: before the method existed, `cargo check --all-targets` failed with E0599
  (no method `with_inner_level`) at the two calls of the new test.
- Green: the new test passes. `cargo test --lib -- --test-threads=1
  reference::tests::class reference::tests::multi_gate` passes 24 tests, with
  `class_tokens_split_forward_matches_single_forward`,
  `class_tokens_step_matches_forward_with_full_len` and
  `latent_network_multi_gate_class_markers_prime_step_matches_forward`.
- `./scripts/check.sh` passes on flex: 213 tests pass, 4 are ignored, and none
  fail. The log has no warning. The coverage of `src/` is 4005 of 4533 lines,
  298 of 412 branches and 124 of 206 conditions.
