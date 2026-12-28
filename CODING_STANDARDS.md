# Coding standards

Review standards for `burn-stack`. Mechanical checks (warnings, doc links, host
paths, banned test patterns and STE-100 lint) run in `scripts/check.sh`.

## Code

- Keep the code block-agnostic, with no family name and no shape assumption of
  one family (ADR-0002). A rare exception takes the name of its mechanism. Docs
  can cite a family.
- Burn 0.22 fixes high-level `Tensor` and every `Module` to its global
  `Dispatch` backend. Keep crate types free of a backend generic. Only
  custom-backward plumbing (`F<B,D>`, `Backward<B,_>`, `Autodiff<B>` ext impls)
  stays generic over `B`.
- `#![warn(missing_docs)]` is on. Document every new public item. Keep
  `cargo check` and `cargo doc --no-deps` free of warnings.
- Write a contraction, outer product, multi-axis reduction, axis reorder or
  broadcast scale (one that needs an `unsqueeze` or an `expand`) as one
  `burn::tensor::einsum!` call (the literal macro, never `Tensor::einsum`). On
  `F<B, D>`, use `f_einsum!`, with the same rules. Its
  subscripts are the shape-suffix letters of the operands
  (`einsum!("bsd,vd->bsv", x_bsd, weight_vd)`). A suffix that repeats a letter
  for two axes takes distinct subscripts, as `../burn-mamba/docs/notation.md`
  gives them. The doc comment of the function names each subscript that
  `../burn-mamba/docs/notation.md` does not give, or gives with another
  meaning. Exceptions: a test oracle of code that uses `einsum!` for the same
  contraction, and the SISO twins of burn-mamba.
- Test every container against `RefBlock`, not a real family (ADR-0005). Extend
  `RefBlock` when the container surface grows.
- Do not run `cargo fmt`. Edit files with Edit and Write tools only.

## Test devices and assertions

- Take every test device from `utils::test_helpers::test_device()` (fp16 under
  `dev-f16`), never from `Device::default()`. Dtype defaults are global, and the
  first tensor sets them for the process.
- Pass every float tolerance through `dtype_tol` (the fp32 value stays exact).
- Compare values that can grow large with `max_rel_diff`.
- Read tensors back to the host with `try_into_vec_as`, not `try_to_vec`.

## Docs and prose

- Load the `asd-ste100` skill before writing code comments, rustdoc or Markdown
  docs, and write in its style.
- Write every local path in a repo file relative to the repo.
- Describe the code as it works now. Delete changelog prose where you find it:
  migrations, old states beside the current state, "verified by", dates and PR
  history.
- Use the terms of `GLOSSARY.md`. `_Avoid_` applies to our own words. A doc can
  use a source word in quotes or backticks when it cites that source.
- Put each mechanism and its math in the module header (`//!`) of its file.
- Update `docs/file-map.md` in any change that adds, deletes or renames a listed
  file or directory, or adds a file whose name does not state its contents.
- Add new domain terms to `GLOSSARY.md` through
  `/mattpocock-skills:domain-modeling`. Record architectural trade-offs in
  `docs/adr/`.
