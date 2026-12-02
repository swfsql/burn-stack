# 13: One tiling of the untied parameters, from `untied_params`

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of burn-stack
commit `b198fa5` and burn-mamba commit `7807d31b`. The review compiled nothing.

**Files:** `src/utils/untied.rs`, `src/modules/mod.rs` (`BlockConfig::init_block`),
`src/modules/layer.rs:76-105`, `src/modules/layers.rs:932-945`,
`src/modules/bidi.rs:417-430`, `src/reference.rs:217-300`,
`../burn-mamba/src/mamba3/mamba3.rs:735-771,1255-1500`,
`../burn-mamba/src/mamba2/mamba2.rs`, `../burn-mamba/src/mamba1/mamba1.rs`,
`../burn-mamba/src/family/adapters.rs`.

**Problem:** Each untied parameter has its axis in two lists. `untied_params` gives it
in `UntiedParam::new(&param, axis)`, and `view` and `retie` read that list. The init
does not read it: `init_applications` calls `untied::tile(param, axis, copies(…))` for
each parameter by hand. The two lists have about 55 call sites: Mamba-3 20, Mamba-2
17, Mamba-1 11, `Layer` 3, `RefBlock` 4. `copy_len` catches a wrong axis only when
the length of that axis is not a multiple of the count. So `init_block` takes
`n_applications`, and each family passes the count to each parameter.

**Direction:** `Layer::init` tiles the layer and its block in one pass over
`untied_params()`. The mapper of `untied::retie` already does this by `ParamId`: it
narrows to the first copy and repeats it along the axis. `init_block` loses
`n_applications`, a family builds the tied block, and the three `init_applications`
go. A new untied parameter then needs one line.

**To check at triage:**

- The order of the random draws stays, so an untied stack still starts equal to the
  tied stack.
- `in_proj_tail` of Mamba-3 and Mamba-2: its weight has the copies along axis 1, and
  its bias along axis 0. Its width at the build is that of one application.
- `require_grad` of the tiled leaf (see the comment in the `Retie` mapper).

**ADR:** ADR-0008 stays. The copies stay side by side on an existing axis.

**Related:** `.scratch/untied-application-axis/issues/01-application-axis.md` changes
the layout of the copies. This ticket makes that change smaller, because the layout
then has one writer.
`../burn-mamba/.scratch/untied-kalman-tropical/issues/01-untied-kalman-and-tropical-tensors.md`
adds untied tensors to the block contracts.

Split this ticket by repo at triage.

## Triage notes

**Checks against the code** (burn-stack at `507084b`, burn-mamba at `0a5fb099`):

- The problem is real. Each family tiles each parameter by hand, and it writes the
  axis again in `untied_params`. The count of `tile` calls and of `UntiedParam` sites:

  | File | `tile` | `UntiedParam` |
  |---|---|---|
  | Mamba-3 | 16 | 18 |
  | Mamba-2 | 9 | 8 |
  | Mamba-1 | 7 | 7 |
  | `Layer` | 1 | 2 |
  | `RefBlock` | 2 | 2 |

- Only two builders call `Layer::init`: `LayersBuilder::init` and
  `BidiLayersBuilder::init`. Each one gives it `init_block(n_applications, …)`. So one
  pass in `Layer::init` covers both stacks.
- `in_proj_tail`: the check holds. The family builds the tail with the width of one
  application. `untied_params` names its weight with axis 1 and its bias with axis 0.
  The split of `in_proj` stays in the family init. Only the repeat moves.
- `require_grad`: the check holds. The `Retie` mapper sets the flag again after the
  `detach`. `Param::map` of Burn 0.22.1 keeps `is_active`. On a plain device, a lazy
  parameter stays plain. `untied_copies_stay_plain_on_a_plain_device` covers this.
- The order of the random draws: the check holds only in part.
  - The copies still start tied, because each untied parameter repeats one draw. So
    the consequence of ADR-0008 stays true.
  - Burn draws a `Linear` and a `Conv1d` lazily (`Initializer::init_with` gives
    `Param::uninitialized`). Today `tile` reads the parameter at its line of the
    family init, so the draw occurs there.
  - A pass after the build draws it after the eager draws of the block
    (`Tensor::random` of `dt_h` and `a_h`). So the same seed gives other start values
    for some real layers with more than one application. These layers untie Mamba-2
    `InProjTail` or `Conv1d`, or Mamba-3 `InProjTail`.
  - Mamba-1, `RefBlock`, the pre-norms of the layer and each tied stack keep their
    start values. `../burn-mamba/examples/mnist-class` unties `InProjTail` of Mamba-3
    over virtual layers, so its start values change.
- A guard goes. Today `untied_params_name_each_tiled_tensor` finds a tensor that grows
  with the count of applications and that `untied_params` does not name. After the
  change, the init tiles only the tensors that `untied_params` names. So a missing
  tensor stays tied with no error. The block contract cannot read the untie list of a
  config.
- A wrong axis gives consistent views after the change. But `ProjSpec::tiled` of Muon
  expects the copies on the output axis. The Muon contract checks the width of a spec,
  not the axis of its copies.
- The change breaks the public API of both crates. `BlockConfig::init_block` and
  `untied::tile` change. `RefBlockConfig::init_applications` goes. The three
  `init_applications` of burn-mamba go. burn-deltanet implements `BlockConfig` and
  unties parameters, so it breaks at its next move of the pin. It is outside the access allowlist.
- No `.out-of-scope/` directory exists in either repo.

**Decisions of the maintainer** (a grilling session):

1. Accept the new start values at a fixed seed. Add no lazy tiling and no test of a
   seed.
2. Each family of burn-mamba gets one table test. It checks the paths and the axes of
   the tensors that each untie choice names. This test replaces the guard that goes.
   `RefBlock` needs no table: `untied_copies_start_tied_and_split_the_tied_gradient`
   fails when its `untied_params` misses `Decay` or `GateProj`.
3. One public mapper over a module replaces the `tile` of one parameter:
   `tile(module, params, n_applications)`. `retie` uses the same mapper.
4. `untied_params_name_each_tiled_tensor` goes, with its `Breach` and its test. The
   untied contract returns early when the tied block names no untied parameter.
5. `retie` stays after `InitPolicy`. A move of the policy before the tiling is out of
   scope.
6. No new ADR and no new glossary term. ADR-0008 does not change. The module header
   of `untied` records the mechanism.
7. This ticket records the break of burn-deltanet. No work goes into burn-deltanet.
8. The burn-mamba half is the new burn-mamba ticket 24, blocked by this ticket.

## Agent brief

**Category:** enhancement

**Summary:** The layer tiles each untied parameter from `untied_params`, in one pass.
A block config builds the block for one application.

**Current behaviour:**

- `BlockConfig::init_block(&self, n_applications, device)` builds a block with the
  copies of each untied parameter. Each family tiles each parameter by hand with
  `untied::tile(param, axis, n_applications)`, and it gives the axis again in
  `Block::untied_params`.
- `Layer::init` tiles the pre-norms that `LayerUntied` names in the same way.
- `RefBlockConfig::init_applications(n_applications, device)` tiles `gate_proj` and
  `decay_raw`. `RefBlockConfig::init` calls it with 1.
- The contract `untied_stack_equals_the_stack_of_its_application_views` first runs
  `untied_params_name_each_tiled_tensor`. It compares `init_block(1)` with
  `init_block(3)`.

**Desired behaviour:**

- A block config builds the block for one application. The init of a family calls no
  `tile`.
- `Layer::init` builds the layer with its tied block and its tied pre-norms. Then it
  tiles each parameter of `Layer::untied_params` once, along its axis.
- Each application of an untied parameter starts from the same draw, as before.
- A real layer with one application keeps its stock shape. Its lazy parameters stay
  lazy.
- At a fixed seed, a `RefBlock` stack gives the same values as before.

**Key interfaces:**

- **`BlockConfig::init_block(&self, device: &Device) -> Self::Block`**: it has no count
  of applications. Its doc says that the block holds one copy of each parameter, and
  that the layer tiles the untied parameters.
- **`untied::tile<M: Module>(module: M, params: &[UntiedParam], n_applications: usize) -> M`**:
  - It repeats each parameter of `params` `n_applications` times along its axis.
  - With `n_applications == 1`, it returns `module` unchanged.
  - It keeps the `ParamId`, the `require_grad` flag and `is_active` of each parameter.
  - The `tile` of one parameter goes.
- **`untied::retie`** keeps its signature. `retie` and `tile` share one private mapper.
  The mapper takes copy 0 of the stored tensor and repeats it. For `tile`, the
  stored tensor is copy 0.
- **`Layer::init`** takes the tied block and the count. It calls
  `tile(layer, &layer.untied_params(), n_applications)` once.
- **`LayersBuilder::init`** and **`BidiLayersBuilder::init`** call
  `init_block(device)`.
- **`RefBlockConfig`**: `init_applications` goes. `init(device)` builds the tied block,
  and `BlockConfig::init_block` calls it.
- **The untied contract**:
  - `untied_params_name_each_tiled_tensor` goes, with its check of the count of
    parameters.
  - `untied_stack_equals_the_stack_of_its_application_views` returns early when
    `config.init_block(device).untied_params()` is empty.
  - The other checks of the contract do not change. Its doc loses the first part of
    its list.
- **The contract tests**:
  - `a_tiled_parameter_that_untied_params_omits_breaks_untied_stack_equals_the_stack_of_its_application_views`
    goes, with `Breach::UntiedList` and its branch in the `untied_params` of
    `BrokenBlock`.
  - `BrokenBlockConfig::init_block` loses the count. `untied_broken` stays if another
    test calls it.
- **The docs**:
  - The header of `utils::untied`: a family names its untied parameters
    (`Block::untied_params`), and the layer tiles them when it is built for several
    applications. Its first rule names the new `tile`.
  - The doc of `Block::untied_params`: the config decides which parameters are
    untied. The layer tiles them.
  - The doc of `Layer::retie`: the build starts from copies of the first application.
  - The example of `BlockConfig` in `README.md`.
  - ADR-0008, `GLOSSARY.md` and `docs/burn/autodiff-semantics.md` do not change.

**Constraints:**

- Do not change a value, an expected value or a tolerance. A test changes only when
  it names a removed item or passes a count to `init_block`.
- Add no test.
- The `Cargo.toml` version goes to 0.45.0 in the first commit that breaks the public
  API. The commit message states the breaks. It also states that the start values of
  some untied stacks of burn-mamba change at a fixed seed.
- Do not change burn-mamba. Its ticket 24 changes it, and it needs the pushed commits
  of this ticket. The burn-mamba build uses its pin, so it does not break in the
  meantime.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [ ] This command finds nothing:
      `rg -w 'init_applications|untied_params_name_each_tiled_tensor|UntiedList|a_tiled_parameter_that_untied_params_omits_breaks_untied_stack_equals_the_stack_of_its_application_views' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [ ] This command finds nothing:
      `rg -n 'init_block\([^)]*n_applications|init_block\(1,|init_block\(UNTIED' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [ ] `rg -n 'untied::tile\(' src` finds one line, in `Layer::init`.
- [ ] `cargo test --lib -- --list` lists 1 test fewer than BASE.
- [ ] `cargo test --lib -- --test-threads=1` passes. It has 1 passed test fewer than
      BASE, and the same count of ignored tests.
- [ ] A mutation check: `Layer::init` tiles only the pre-norms of the layer, and not
      the parameters of its block. Then
      `ref_block_keeps_untied_stack_equals_the_stack_of_its_application_views` and
      `untied_copies_start_tied_and_split_the_tied_gradient` fail. Undo the change.
      Write the result under `## Comments`.
- [ ] `./scripts/check.sh` passes.
- [ ] `python3 scripts/coverage.py --base BASE` shows no lost condition. The base build
      takes some minutes, so run it in the background. Copy its lost items into a
      **Coverage result** under `## Comments`.
- [ ] `Cargo.toml` has version 0.45.0.

BASE is the last commit before the first commit of this ticket.

**Benches:** none in this repo. No tensor op of a forward changes.

**Out of scope:**

- burn-mamba: its ticket 24.
- A new application axis: `.scratch/untied-application-axis/issues/01-application-axis.md`.
- A move of `InitPolicy` before the tiling, and a build with no `retie`.
- A lazy tiled parameter, or a test of the start values at a fixed seed.
- The learnable initial state, and a zero cache built from the application of each
  slot: burn-mamba ticket 19.
- burn-deltanet.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Implementation notes

BASE is `12d885f`. Its lib tests: 210 listed, 206 passed, 4 ignored. After the change:
209 listed, 205 passed, 4 ignored.

Three choices that **Key interfaces** does not name:

- `tile` also returns `module` unchanged when `params` is empty, as `retie` does.
- The shared mapper is `Repeat`. Its field `stored_copies` is the count of copies
  that the stored tensor holds: 1 for `tile`, and `n_applications` for `retie`.
- The tile visits the fields of `Layer` in their order (`norm`, `block`, `norm2`), not
  in the order of `untied_params`. The pre-norm gains are ones, so this order changes
  no draw.

The removed guard read each parameter of two blocks before the contract built its
stack. So the stack of `untied_stack_equals_the_stack_of_its_application_views` and
its input get other random values than at BASE. No expected value or tolerance
changes, and the contract passes.

`scripts/check.sh` of burn-stack has no prose check (the one in **Constraints** is in
burn-mamba). A hand run of the same compare, with `ste-lint.py --enable history`
against `origin/main`, found no new hard violation in a changed file.

### Mutation result

`Layer::init` removed the untied parameters of the block from its list before the
tile, so it tiled only the pre-norms. Then both tests failed with
`an untied parameter of shape [8, 8] does not hold 3 copies along axis 1`:

- `ref_block_keeps_untied_stack_equals_the_stack_of_its_application_views`
- `untied_copies_start_tied_and_split_the_tied_gradient`

The change is undone.

### Coverage result

`python3 scripts/coverage.py --base tmp/coverage-base-12d885f.json`. The report is the
`--save` report of BASE `12d885f` from its git worktree.

| measure | base | working tree |
|---|---|---|
| lines | 4027 of 4560 (88.3%) | 3975 of 4508 (88.2%) |
| branches | 299 of 418 (71.5%) | 295 of 412 (71.6%) |
| conditions | 122 of 209 (58.4%) | 121 of 206 (58.7%) |

Lost items: 0 lines, 0 branches, 0 conditions. The counts drop because the change
removes covered code (the guard, `init_applications`, the `tile` of one parameter).

### Review

`/code-review` ran on `git diff 12d885f`, with one Standards agent and then one Spec
agent. The reports are `tmp/review-t13-standards.md` and `tmp/review-t13-spec.md`.
The Spec agent found no missing requirement.

Fixed:

- The doc of `Layer::init` said "the pre-norms …, then the untied parameters of the
  block", which reads as the order of the tile. It now says "and". It also says that
  `block` must hold one copy of each parameter.
- The paragraph of the `untied` header had 8 sentences on 4 topics. The mapper and
  the lazy draw are now a paragraph of their own. The header now says "the copy of
  the first application", the words of `retie`, in place of "copy 0". It also says
  "a lazy untied parameter in `tile`" in place of "a lazy one at the tile".
- The doc of `Block::untied_params` said that the block stores the parameters once
  per application, but `init_block` builds one copy. It now says that the layer holds
  them once per application. It has 6 sentences again.
- The field `stored` of `Repeat` is `stored_copies`.
- Two doc paragraphs had ragged line wraps.

Not fixed:

- `tile` and `retie` have the same guard and the same call of the mapper. The two
  functions are four lines each, and the ticket asks for one shared mapper, which
  they have.
- `retie` has no `n_applications >= 1` assert, so a count of 0 divides by zero in
  `copy_len`. BASE has the same behaviour, and only `Layer::retie` calls it, with the
  count of a built layer.
- `untied_broken` keeps its `breach` argument, which now always gets `None`. The
  ticket keeps the function and changes a test only when it names a removed item.
- `RefBlockConfig::init_block` only calls `init`. The ticket asks for this.
- `docs/burn/autodiff-semantics.md` §10 builds "a tiled copy" with `Param::from_tensor`,
  which gives a new id. `tile` now keeps the id through `Param::map`. The recipe is
  still correct for Burn, and the ticket keeps that file.
