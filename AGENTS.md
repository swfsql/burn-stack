# AGENTS.md

burn-stack holds the block-agnostic containers of [Burn](https://github.com/tracel-ai/burn/)
models: layers, layer stacks, networks, caches and their training helpers. A
family connects through `Block`, `CausalBlock`, `BlockConfig` and
`CacheTensors`. `../burn-mamba` is its active consumer. `burn-deltanet` is
deprecated and needs no updates.

## Build and test

```bash
cargo check                              # type-check the lib surface
cargo check --all-targets                # + tests
cargo check --features examples-common   # + the example scaffolding
cargo test --lib --features examples-common -- --test-threads=1
                                         # run the tests, examples included (flex = CPU default)
cargo doc --no-deps                      # build the docs
./scripts/check.sh                       # all checks + host paths + prose + coverage
```

Feature flags (`Cargo.toml` holds the full list):

- `backend-*` enables `burn/<backend>` (`backend-flex` is default, and
  `BURN_DEVICE` selects when several backends compile in).
- `autodiff` and `optim` (Muon plan and SGD) are default. `cubecl` and `fusion`
  gate custom-backward `BackendExt` impls. `check-nan`/`check-inf` enable
  `DENY_NAN`/`DENY_INF`. `dev-f16`/`dev-simd`/`dev-autotune` serve tests and
  examples.
- `test-helpers` exposes `utils::test_helpers`, `reference` and
  `block_contract`. `examples-common` exposes `examples`. Every consumer
  forwards every feature (ADR-0002).

## Where to look

- `CODING_STANDARDS.md`: code, test-device, doc and prose standards (read before
  writing or reviewing code).
- `GLOSSARY.md`: domain terms. `docs/adr/`: architectural decisions.
- `docs/source-terms.md`: H-Net and Multi-Gate Residuals paper terms mapped to
  ours. Read it before porting from `../papers/hnet/`, `../py/goombalab/hnet/`
  or `../papers/multi-gate-res/tex/`.
- [`docs/burn/autodiff-semantics.md`](docs/burn/autodiff-semantics.md): Burn
  0.22.1 device, autodiff, gradient and checkpointing rules and traps.
- [`docs/burn/config-semantics.md`](docs/burn/config-semantics.md): Burn
  0.22.1 `#[derive(Config)]` defaults, JSON serialization rules and traps.
- `docs/notation.md`: tensor shape-suffix table. `docs/file-map.md`: directory
  and module map. `src/lib.rs` header: composition hierarchy and plug-in
  surface.
- `docs/agents/`: skill wiring: `issue-tracker.md` (`.scratch/<feature>/` and
  two-repo rules), `triage-labels.md`, `domain.md`, `testing.md` (seams and
  coverage gate) and `../burn-mamba/docs/agents/agent-brief.md` (cold-start
  brief sections).
- `docs/box.tsv`: sibling directories on this box (`scripts/setup-box.sh`
  creates missing ones).

## Workspace rules

- **Access allowlist** (applies to every agent and command):
  - Read and write: this repo, `../{burn-mamba,burn,cubecl,cubek}/`.
  - Read: `../papers/`, `../py/`, the cargo registry.
  - `/tmp`: read tool output, and move discarded work into it.
  - Reach allowed siblings by exact path, not by listing the parent directory.
    Ask the user before touching any other path.
- **File edits:** always use Edit/Write tools (no `sed -i`, heredoc writes or
  Python writes). Use the shell to read, inspect (`rg`, `cat`), move or copy
  whole files (`mv`, `cp`), and write throwaway scripts in `tmp/`. Never run
  `cargo fmt`.
- **Dangerous-command guard (`dcg`):** blocks `git add -A` and `>` redirects
  with variable paths. Use explicit paths or a script file.
- **Background work:** run commands longer than ~1 min in the background and
  return the turn rather than polling with foreground loops or `sleep`.
- **Agents:** on Claude, run one agent at a time to avoid cold prompt caches.
  Keep each agent batch around 2–3k lines of reads and state the batches first.
- **Temporary work:** store in `tmp/<ticket>/` (with a sibling `<name>.discard`
  tag), because a restart clears `/tmp`. Move expired tagged items to `/tmp`
  when a ticket or session ends.
- **Memory:** ask the user before writing to auto-memory.
- **Commits and pushes:** commit to the current branch when asked, with a title,
  short body and `Co-Authored-By:` trailer. Bump the minor version on the first
  breaking API commit of a ticket. A skill that changes `.scratch/` ticket files
  commits only those files automatically. Push when a ticket finishes review or
  the user asks. Ask before force-pushes or tags.
