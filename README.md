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
python3 -m venv .venv && .venv/bin/pip install -r docs/requirements.txt
.venv/bin/sphinx-build -W -b html docs docs/_build/html
```

API reference: `cargo doc --workspace --no-deps --open`.

## Development

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace            # unit, property, e2e, CLI and docs tests
cargo llvm-cov --workspace        # coverage (CI requires >= 90% lines)
cargo deny check
```

## License

Proprietary. All rights reserved.
