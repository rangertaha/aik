# Development

## Layout

```text
aik/
├── Cargo.toml            workspace + `aik` binary package
├── src/main.rs           CLI
├── tests/
│   ├── cli.rs            end-to-end tests of the binary
│   ├── docs.rs           executes the CLI reference
│   └── e2e.rs            cross-crate scenarios
├── crates/
│   ├── aik-tensor/
│   ├── aik-mem/
│   ├── aik-sched/
│   ├── aik-hal/
│   └── aik-neusym/
├── docs/                 this book (Sphinx + MyST)
├── deny.toml             cargo-deny policy
├── rust-toolchain.toml   pinned stable toolchain
└── .github/              CI and Dependabot
```

## Checks

Run these before pushing. CI runs the same commands:

```console
$ cargo fmt --all --check
$ cargo clippy --workspace --all-targets --all-features -- -D warnings
$ cargo test --workspace
$ RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
$ cargo deny check
```

## Testing

Tests are layered from smallest to largest scope. Each layer catches bugs the
others miss.

| Layer | Where | What it proves |
|-------|-------|----------------|
| Unit | `#[cfg(test)] mod tests` in each source file | individual functions, including private helpers |
| Property | `crates/*/tests/properties.rs` (`proptest`) | laws over hundreds of random inputs: parallel matmul equals naive matmul, checked arithmetic equals exact `i128` arithmetic, the pool behaves like a model set, leases conserve units, category laws, strongest-path consistency, the parser never panics |
| Model-based | `crates/aik-mem/tests/properties.rs` | random allocate/free/write sequences checked against a reference model after every step |
| Cross-crate e2e | `tests/e2e.rs` | full scenarios through the public APIs: scheduled inference vs direct computation, 16-thread contention without leaks, intent scripts rendering a frame, learning loops, a network built from morphisms, throttling fairness |
| CLI e2e | `tests/cli.rs` (`assert_cmd`) | every subcommand, exact stdout and stderr, exit codes `0`/`1`/`2`, boundary values such as `i64::MAX` |
| Docs | `tests/docs.rs` | every `$ aik ...` example in {doc}`cli` runs and matches its documented output exactly |

Property-test failures are shrunk to a minimal case, and `proptest` saves the
seed under `proptest-regressions/`. Commit those files so the case is
replayed on every later run.

The e2e suites have already caught two real bugs: a scheduler panic when
the normal queue was empty, and a hash collision that made `"make coffee"`
parse as a clear-screen intent.

### Coverage

```console
$ cargo install cargo-llvm-cov
$ cargo llvm-cov --workspace --summary-only
$ cargo llvm-cov --workspace --html --open
```

The workspace is at about 96% line coverage. CI fails below 90%.

## Lint policy

Workspace-wide (`[workspace.lints]` in `Cargo.toml`):

- `unsafe_code = "forbid"`
- `missing_docs`, `unreachable_pub`, `rust_2018_idioms`
- `clippy::all` and `clippy::pedantic`
- `clippy::unwrap_used`, `expect_used`, `dbg_macro`, `todo` (tests may unwrap,
  see `clippy.toml`)

Any lint exception uses `#[expect(lint, reason = "...")]`, so it fails the
build once it is no longer needed.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and every pull
request:

| Job | What |
|-----|------|
| fmt | `cargo fmt --check` |
| clippy | all targets and features, warnings are errors |
| test | Linux, macOS and Windows |
| msrv | `cargo check` on Rust 1.85 |
| docs | rustdoc with warnings as errors |
| coverage | `cargo llvm-cov`, fails under 90% lines, uploads `lcov.info` |
| book | this Sphinx book with `-W`, uploaded as an artifact |
| deny | advisories, licences, bans, sources |

Dependabot opens weekly grouped updates for Cargo and GitHub Actions, and
monthly updates for the book's Python requirements.

## Building this book

```console
$ python3 -m venv .venv
$ .venv/bin/pip install -r docs/requirements.txt
$ .venv/bin/sphinx-build -W -b html docs docs/_build/html
$ xdg-open docs/_build/html/index.html
```

## Releases

Versions follow SemVer and are set once in `[workspace.package]`. Record
changes in `CHANGELOG.md`, bump the version, tag `vX.Y.Z`.
