# Burn: `#[derive(Config)]` and JSON serialization

A reference for the semantics of Burn's `#[derive(Config)]` macro and
`Config` trait. It covers generated methods, field defaults, JSON
serialization and common traps.

- **Version.** Burn 0.22.1 from crates.io (see `Cargo.toml`).
- **Sources.** Each claim comes from Burn 0.22.1 (`crates/burn-derive/src/config/`
  and `crates/burn-core/src/config.rs`).

## Contents

1. [Rules to remember](#1-rules-to-remember)
2. [What `#[derive(Config)]` generates](#2-what-deriveconfig-generates)
3. [Struct field classification](#3-struct-field-classification)
4. [Serialization and backward compatibility](#4-serialization-and-backward-compatibility)
5. [Round-trip I/O and tests](#5-round-trip-io-and-tests)
6. [Traps](#6-traps)

## 1. Rules to remember

1. **`#[config(default = ...)]` sets the Rust constructor default only.** It
   does not set a serde default for missing JSON fields.
2. **Do not add `#[serde(...)]` on a `#[derive(Config)]` item.** The macro
   builds a private `<Name>Serde` helper type and strips field attributes, so
   outer `#[serde(...)]` attributes fail to compile.
3. **Only `Option<T>` fields load when omitted from JSON.** Serde's `Option`
   deserializer supplies `None` for an absent field. Every non-`Option` field
   must appear in the JSON.
4. **Do not derive `Clone`, `Serialize` or `Deserialize` beside `Config`.**
   `#[derive(Config)]` generates all three. Keep `Debug` in `#[derive(...)]`.
5. **Test config round-trips with `burn::config::config_to_json` and
   `Config::load_binary`.** `burn-stack` has no direct `serde_json` dependency.

## 2. What `#[derive(Config)]` generates

`crates/burn-derive/src/config/base.rs`, `analyzer_struct.rs`,
`analyzer_enum.rs`.

| Target | Generated impls and methods |
|---|---|
| Struct | `Config`, `Serialize`, `Deserialize`, `Clone`, `Display` (pretty JSON), `pub fn new(...)`, and `pub fn with_<field>(mut self, ...) -> Self` for `Option` and `#[config(default = ...)]` fields. |
| Enum | `Config`, `Serialize`, `Deserialize`, `Clone` and `Display` (pretty JSON). No `new` or `with_*` builders. |

The macro emits `impl #name` with no generic parameters. So a `#[derive(Config)]`
type cannot take type generics (such as a block generic `M`). That is why
`burn-stack` separates block-free serializable shapes (`NetworkShape`,
`HNetShape`) from block configs (ADR-0007).

## 3. Struct field classification

`crates/burn-derive/src/config/analyzer.rs`, `analyzer_struct.rs`.

The macro inspects each struct field in this order:

1. **Field with `#[config(default = ...)]`**: omitted from `new(...)`, set to
   the default expression in `new(...)`, and given a `with_<field>` builder.
   This takes precedence over `Option<T>`. A string literal
   (`"RoutingMode::Start"`, `"None"`, `"Vec::new()"`) parses as Rust tokens.
   Any other literal (`false`, `1`, `0.02`) pastes verbatim.
2. **`Option<T>` field without `#[config(...)]`**: omitted from `new(...)`, set
   to `None` in `new(...)`, and given `with_<field>(mut self, field: Option<T>)`.
3. **Every other field**: required argument of `new(...)`, with no
   `with_<field>` builder.

## 4. Serialization and backward compatibility

`crates/burn-derive/src/config/analyzer_struct.rs`.

For a struct `Foo`, `Serialize` and `Deserialize` define a local shadow struct
`FooSerde` that copies only `#name: #ty` for each field:

- `FooSerde` carries no `#[serde(default)]` attribute and no field attributes.
- Adding a new non-`Option` field with `#[config(default = ...)]` preserves
  Rust callers of `Foo::new(...)`, but breaks loading older JSON files that
  omit that field (`ConfigError::InvalidFormat("missing field ...")`).
- Adding a new `Option<T>` field keeps older JSON files loadable because
  serde deserializes a missing `Option<T>` field as `None`.

When a config struct needs backward-compatible JSON loading for a new
non-`Option` field, pick one of two designs:

- Store the field as `Option<T>` and treat `None` as the default in `init`.
- Replace `#[derive(Config)]` with `#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]`,
  add `#[serde(default)]` on the field, and implement `burn::config::Config`
  and `Display` manually.

For an enum `Bar`, `ConfigEnumAnalyzer` copies the enum variants into
`BarSerde` inside `Serialize` and `Deserialize`. Outer `#[serde(...)]`
attributes still fail to compile on `Bar`.

## 5. Round-trip I/O and tests

`crates/burn-core/src/config.rs`.

| Function or method | Behavior |
|---|---|
| `burn::config::config_to_json(&cfg)` | Serializes `cfg` to pretty-printed JSON. Panics on serialization error. |
| `C::load_binary(bytes)` | Parses UTF-8 JSON bytes into `C`, returning `Result<C, ConfigError>`. |
| `cfg.save(path)` / `C::load(path)` | Writes or reads pretty JSON on disk (`std` feature). |
| `cfg.to_string()` | Calls `config_to_json` through the generated `Display` impl. |

In `burn-stack` tests, round-trip a config through `config_to_json` and
`load_binary` instead of importing `serde_json`.

## 6. Traps

1. **Deserializing an older JSON config fails with `missing field` despite
   `#[config(default = ...)]`.** `#[config(default = ...)]` only populates
   `new(...)`, not `<Name>Serde`. Fix: keep the field as `Option<T>`, or
   implement `Config` manually with `#[derive(serde::Deserialize)]` and
   `#[serde(default)]`.
2. **`error: cannot find attribute 'serde' in this scope` on a `#[derive(Config)]`
   struct.** `Serialize` and `Deserialize` live on the generated inner
   `<Name>Serde`, not on the outer item. Fix: remove `#[serde(...)]`, or drop
   `#[derive(Config)]` and derive serde directly.
3. **`conflicting implementations of trait Clone` (or `Serialize` / `Deserialize`).**
   `#[derive(Config)]` already implements `Clone`, `Serialize`, `Deserialize`
   and `Display`. Fix: derive only `Config` and `Debug` (plus `PartialEq`/`Eq`
   when needed).
4. **`cannot find module or crate serde_json` in a `burn-stack` test.**
   `burn-stack` does not depend on `serde_json` directly. Fix: use
   `burn::config::config_to_json(&cfg)` and `C::load_binary(json.as_bytes())`.
