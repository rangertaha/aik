# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Workspace with `aik-tensor`, `aik-mem`, `aik-sched`, `aik-hal` and
  `aik-neusym` crates, and the `aik` CLI (`compute`, `matmul`, `intent`,
  `learn`, `pipeline`).
- Unit, property, model-based, cross-crate e2e, CLI and docs-execution tests.
- Sphinx book: architecture, component reference, paper mapping, learning path.
- CI: fmt, clippy, tests on Linux/macOS/Windows, MSRV, rustdoc, coverage gate,
  book build, cargo-deny. Dependabot.
