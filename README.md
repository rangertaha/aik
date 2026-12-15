# aik

A composable runtime for AI workloads, written in Rust. It implements the
architecture from *Composable OS Kernel Architectures for Autonomous
Intelligence* ([arXiv:2508.00604](https://arxiv.org/abs/2508.00604)) in
safe user space:

| Crate | What it does |
|-------|--------------|
| `aik-tensor` | `f32` tensors, cache-blocked multi-threaded matmul, checked scalar ops with errno codes |
| `aik-mem` | pre-allocated block memory pool, bitmap tracking, zero-on-free RAII blocks |
| `aik-sched` | real-time, ML and normal task classes, batched ML, budget throttling |
| `aik-hal` | `ComputeBackend` trait, multi-threaded `CpuBackend`, framebuffer |
| `aik-neusym` | RaBAB engine: morphisms, linear resources, Bayesian predicates, knowledge graph, embeddings, intents |
| `aik` | CLI tying it together |

No `unsafe` anywhere (`forbid(unsafe_code)` across the workspace).

## Quick start

```sh
cargo build --release
./target/release/aik intent "draw a red pixel at (100, 50)"
./target/release/aik learn
./target/release/aik matmul --size 512
./target/release/aik pipeline
```

Requires Rust 1.85+.

## Documentation

The book in `docs/` (Sphinx + `sphinx-book-theme`) covers the architecture,
each component in depth, how the code maps to the paper, and a learning path
with theory, Rust patterns and exercises.

```sh
make docs         # or: make docs-serve
```

API reference: `make api-docs`.

## Development

```sh
make              # list all targets
make check        # fmt-check, lint, all tests
make e2e          # cross-crate, CLI and docs-example tests
make props        # property-based tests
make coverage     # fails under 90% lines, like CI
make docs         # build the Sphinx book (creates .venv on first run)
make ci           # everything CI runs
```

## License

Proprietary. All rights reserved.
