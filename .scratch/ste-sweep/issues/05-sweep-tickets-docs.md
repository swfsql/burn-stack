# 05: Sweep: the tickets, the docs and the root files

Status: resolved

Blocked by: 01, 02, 03, 04, 06, `../burn-mamba/.scratch/ste-lint-misses/` 01 and 02 (the linter)

Spec: `../burn-mamba/.scratch/ste-sweep/spec.md`. Follow its method, its text
that does not change and its kept findings.

**Context:** ticket 01 extends the prose step of `scripts/check.sh` to
`.scratch/`. Tickets 02–04 sweep `src/` and write their records under
`## Comments` here. This ticket goes last, so it also reads those records.
burn-mamba ticket 08 records each changed copy of a shared `CLAUDE.md` rule
under `## Comments` here.

**What to build:** the prose of the tickets, the docs and the root files
follows the `asd-ste100` skill.

- Scope: all of `.scratch/` (resolved tickets and the tickets of this sweep
  included), `docs/`, `CLAUDE.md`, `README.md` and `GLOSSARY.md`, 64 files
  before this sweep.
- At the start: 66 hard findings and 91 advisory findings. The tickets of
  this sweep add their own findings, if any.
- `## Comments` and `## Answer` are records. A history phrase there stays only
  as a "Ticket record" (spec, "Kept findings").
- Keep the state of each checkbox, each `Status:` line and each `Blocked by:`
  line. The title of a ticket is a heading.
- `docs/burn/autodiff-semantics.md` keeps each rule and each trap.
- An ADR keeps each decision, each option and each reason.
- `GLOSSARY.md` keeps its terms, their meanings and its _Avoid_ entries.
- Each rule of `CLAUDE.md` keeps its exact meaning. Read
  `/mattpocock-skills:writing-for-agents` before you change `CLAUDE.md`.
- Apply each shared `CLAUDE.md` rule that burn-mamba ticket 08 changed, so
  that the two copies stay equal.

**References:**

- The spec sections "The method of a batch", "Text that does not change" and
  "Kept findings".
- The terms: `GLOSSARY.md` and `../burn-mamba/GLOSSARY.md`. In burn-stack,
  ADR-0009 permits a quoted source word.
- `docs/agents/issue-tracker.md`: the shape of a ticket.
- Prior art: `.scratch/glossary-followups/issues/02-prose-sweep.md`.

- [x] `## Comments` gives the count of hard findings before and after.
- [x] The linter finds zero hard findings in the scope, except the kept
      findings that `## Comments` lists.
- [x] `## Comments` lists the false positives of tickets 02–04 in one place.
- [x] `## Comments` lists each doc that disagrees with the code, with its
      evidence. The user decides each one.
- [x] `./scripts/check.sh` passes. Run it in the background.

## Comments

### The push

At the end of this ticket, push `main` to `origin`. The push also takes the
commits of tickets 01–04 and the two commits before them (`e3a6c7b` and
`dcbaf82`). This is the answer of the maintainer on ticket 01.

At the start of this ticket, `origin/main` is already at `536f75f`, the commit
that resolves ticket 04. So the push takes only the commits of this ticket.

### The counts

The linter runs with `--enable history --parts docs,comments,messages` on the
73 tracked `.md` files of the scope. The scope has no `.rs` file, so it has no
message string. The estimate counts 64 files at `e3a6c7b`. Nine files are new
after it: the six tickets of this sweep, the tickets of `.scratch/rms-guard/`
and `.scratch/eps-guard/`, and ADR-0010.

| Findings | Before | After |
|---|---|---|
| Hard | 68 | 0 |
| Advisory | 102 | 84 |

The ticket gives 66 hard and 91 advisory findings at the start. A probe lints
the 64 files at `e3a6c7b` on the installed linter: 68 hard and 94 advisory
findings. So the two linter tickets of
`../burn-mamba/.scratch/ste-lint-misses/` add the 2 hard findings and 3
advisory findings. The nine new files add 8 advisory findings and no hard
finding.

The scope has no kept finding (see
[The decisions of the user](#the-decisions-of-the-user)).

Of the 84 advisory findings that stay, 35 are the AI marker line of the
triage skill and its variants. The other 49 are of these kinds:

- a quote of old text or of a Burn panic, for example `is parameterised`
  and `been consumed`, and a technical phrasal verb in a quote of an old doc,
- an adjective after `is` or `are`, for example `is untracked`,
- the words of `cargo test` (`are ignored`),
- a passive whose actor the text does not name, for example `are pushed`
  and `are permitted`, and the heading of ADR-0005,
- a compound tense that gives current relevance (`has decided`,
  `has examined`),
- the two false positives `carry on` and `had ragged` (see
  [The false positives of the linter](#the-false-positives-of-the-linter)),
- the em dashes of the link list of `README.md`.

### The false positives of the linter

The tickets of this sweep give these misreads of the linter.

Hard findings:

- In `src/modules/loss/bce.rs`, the linter reads a formula comment and the
  next sentence as one sentence (ticket 02).
- Synonym rotation on two actions. Each item gives the two words.
  - Ticket 04: in `src/utils/detach.rs`, `gets` ("receives") and the old verb
    of `:28`.
  - This ticket: in arch-review ticket 03, the old verb of a validation run
    and the word `check` of the check script.
  - This ticket: in glossary ticket 06, the old verb that ends the autodiff
    of a field, and the verb that ends a text.

Advisory findings:

- An adjective after `is` or `are` reads as a passive: `is untracked`,
  `are untracked` and `are tracked` (tickets 02 and 04), `are unshared`,
  `is unspecified`, `is untouched`, `is untied`, `is undefined` (ticket 04),
  `is exhausted` and `are closed` (this ticket).
- In `src/utils/untied.rs:66`, the linter reads `is` and `unchanged` across
  the code span `` `module` `` (ticket 04).
- `carry on` in "takes the straight-through carry on the autodiff side"
  (`.scratch/arch-review-backlog/issues/02-residuals-transition.md:180`):
  "carry" is a noun.
- `had ragged` reads as a compound tense
  (`.scratch/arch-review-backlog/issues/13-untied-tiling.md:321`).

Tickets 02 and 03 also give three misses: two phrasal verbs and a passive on
two lines of a comment. The two tickets of
`../burn-mamba/.scratch/ste-lint-misses/` fix them. On the installed linter, a
probe of the three texts gives each finding. The git history of tickets 02
and 03 gives the texts.

The git history of this ticket gives each old verb of this section.

### Choices of the sweep

- **Ticket bodies and records.** A history phrase in a record changes to the
  past state and the current state. For example, a record of container-tests
  ticket 04 says that a module header "contradicted its own checks. The fixed
  header … does not contradict them". No record loses a fact.
- **Quotes of old text.** A record that quotes old text with a hard finding
  loses the quote. A short hint points to the git history of the ticket,
  which keeps the quote. This applies to the records of eight tickets and of
  this ticket. It also applies to the three quotes that tickets 02 and 06 put
  in code spans. A quote of code stays, for example a command or the current
  help text.
- **Row IDs.** The two lists of row IDs of `third-party-terms` ticket 02 had
  28 words each. One list gives `R1–R7` and `R19–R21` as ranges. The other
  list moves to a sentence of its own.
- **Return, drop, increase.** The phrasal verbs of motion become `returns`,
  `reappears`, `drops`, `increases`, "the ticket removes" or a `lift`, the
  verb of `cache_from_inner`.
- **Remove.** The ticket on the per-layer class latents used two verbs for
  one action. It uses `remove`, the word of its title.
- **Validation.** Arch-review ticket 03 says "run a validation" and "counts
  the start as a validation". So `check` names only the check script and the
  due checks.
- **Strips.** In glossary ticket 06, a derived `valid()` "strips its
  autodiff". So the end of the autodiff of a field and the end of a text have
  two different verbs.
- **Lists.** Eight long sentences become lists. Examples are the parts of
  the stack loop (arch-review ticket 14) and the messages of glossary ticket
  04.
- **Paragraphs.** Fourteen long paragraphs split by topic: ten in the
  tickets, three in the ADRs and one in `docs/agents/testing.md`. In a
  checkbox, a paragraph after a blank line can render as code. So the long
  checkbox of `MetricsLog` (arch-review ticket 03) joins two short sentences
  in place of a split.
- **Checkboxes.** A passive on the list of `## Comments` changes to
  "`## Comments` lists". Each checkbox keeps its state.
- **ADR-0003.** The option on a bare `Tensor::from_inner` had a phrasal verb.
  It is "A bare `Tensor::from_inner` to return to autodiff". No link points
  to the text of an option.
- **`autodiff-semantics.md`.** A backward frees "the branches … that no live
  tensor needs" and "the orphaned entries … that do not look useful". In
  §9.2, the row of `no_grad()` says "`train()` does not enable them", and
  `LearningResult::model` "is in validation mode". Each rule and each trap
  stays.
- **`CLAUDE.md`.** The rule on changelog prose says "an old state next to the
  current one" in place of a quote of a banned phrase. The rule keeps its
  meaning.
- **`GLOSSARY.md`.** The definition of **Straight-through carry** is two
  sentences. The term, its meaning and its _Avoid_ entry stay.
- No term of the two glossaries changes.

The git history of this ticket gives each old phrase of this section.

### The copies

- `CLAUDE.md` and `../burn-mamba/CLAUDE.md` give the **Waiting** rule in
  different words. This ticket gives the burn-stack rule the words of the
  burn-mamba rule. The rule keeps its meaning, and its paragraph has 5
  sentences in place of 7.
- One word of the two copies differs. The burn-mamba rule says "one step of a
  chain", and the burn-stack rule says "one part of a chain", the word of its
  old text. `../burn-mamba/GLOSSARY.md` has no **Step** entry, and burn-mamba
  uses the container terms of this glossary.
- **Step** is a term of `GLOSSARY.md`: the recurrent call. Its _Avoid_ entry
  is "step (alone, for one recurrence step or for one training step)". The
  term map of `.scratch/glossary-followups/issues/02-prose-sweep.md` gives
  the uses of "step" in prose: the step call, a captured step or a training
  step, and two listed exceptions. A step of a chain of runs is none of these.
- `../burn-mamba/CLAUDE.md` gives the rule on changelog prose in other words,
  with the same quote of a banned phrase. Ticket 08 of burn-mamba can use the
  new words of the burn-stack rule.
- This ticket records the two rules under `## Comments` of
  `../burn-mamba/.scratch/ste-sweep/issues/08-sweep-notes-root-docs.md`.
- Ticket 08 of burn-mamba has not run, so no other shared rule changes. Its
  body asks it to record each changed copy under `## Comments` here. This
  ticket closes before ticket 08 runs (see
  [Open for the user](#open-for-the-user)).
- No other changed paragraph has a copy in either repo.
  `../burn-mamba/docs/agents/testing.md` has a near-copy of the coverage
  paragraph of `docs/agents/testing.md`. This ticket splits that paragraph
  and does not change its words.

### Docs that disagree with the code

The sweep finds no doc that disagrees with the code. In `docs/`, the sweep
checks the paths and the scripts that the changed paragraphs name.

### The review

The Standards review (`tmp/ste-sweep-05/review-standards.md`) finds four
hard problems, and the sweep fixes each one:

- A split checkbox paragraph rendered as a code block (arch-review ticket 03).
- A record of container-tests ticket 04 made a stronger claim than its old
  words. The record says "does not contradict them".
- Two line numbers of this record were wrong.
- The list of the advisory findings that stay left out four kinds.

Of its judgement calls, these change:

- A rewrite named an actor that the source did not name. In glossary tickets
  07–09, the passive stays. In arch-review ticket 11, `close_span` "loses its
  `None` arm".
- "For the same reason" keeps the link of cause in arch-review ticket 02.
- Two ragged wraps.
- The Waiting rule says "part" (see [The copies](#the-copies)).

The Spec review (`tmp/ste-sweep-05/review-spec.md`) finds no file of the
scope left out. These of its findings change:

- The quotes of old text leave their code spans. Then the user selects zero
  hard findings (see [The decisions of the user](#the-decisions-of-the-user)).
- The row IDs use ranges, so that sentence has no finding.
- The counts give the cause of 66 → 68.
- The false positives also name `are untracked` and `are tracked`.
- The reason for "part" quotes the _Avoid_ entry of **Step** in full.
- The `## Comments` of burn-mamba ticket 08 hold the record of the Waiting
  rule, and the order of the two tickets is open for the user.

### The decisions of the user

1. The scope has zero hard findings and no kept finding. No code span hides a
   phrase from the linter. A record can remove a historical phrase, with a
   hint that the git history keeps it.

### Open for the user

1. This ticket closes before burn-mamba ticket 08 runs. So the record in
   ticket 08 asks it to write a new burn-stack ticket in
   `.scratch/ste-sweep/issues/` for each shared rule that it changes. The
   user can select another way, for example to keep this ticket open until
   ticket 08 runs.

### Work files

`tmp/ste-sweep-05/` holds these files:

- the file list of the scope, and the lint reports before and after,
- the lint, width and code-span scripts,
- the files of `e3a6c7b` for the probe,
- the logs of `./scripts/check.sh` and the review reports.
