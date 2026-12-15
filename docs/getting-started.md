# Getting started

## Requirements

- Rust **1.85** or newer (the workspace uses edition 2024). The stable
  toolchain is pinned in `rust-toolchain.toml`, so `rustup` installs it on
  first use.
- Python 3.11+ only to build this book.

## Build

```console
$ git clone git@github.com:rangertaha/aik.git
$ cd aik
$ cargo build --release
$ ./target/release/aik --help
```

The release profile uses thin LTO, a single codegen unit, stripped symbols
and `panic = "abort"`.

## First commands

```console
$ aik compute add 2 -5
-3

$ aik intent "draw a red pixel at (100, 50)"
intent: DrawPixel(100, 50, red)
framebuffer 320x200: 1 lit pixel(s)

$ aik learn
...
final: generation 1, confidence 0.981 over 50 observations

$ aik matmul --size 512
matmul 512x512
  1 thread:   88.07ms
  4 threads: 55.25ms (1.59x)
  max |diff|: 0

$ aik pipeline
ran 21 tasks (16 ML, total ML time 275.99ms)
pool after run: PoolStats { block_size: 36864, total_blocks: 4, in_use: 0 }
resources free: 8/8
knowledge: input -> positive (0.986)
```

Timings depend on the machine. {doc}`cli` documents every command.

## Using the crates

Each component is a separate library crate in `crates/`, so you can depend on
only the parts you need:

```toml
[dependencies]
aik-tensor = { git = "ssh://git@github.com/rangertaha/aik.git" }
aik-neusym = { git = "ssh://git@github.com/rangertaha/aik.git" }
```

```rust
use aik_tensor::Tensor;

let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
let b = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])?;
assert_eq!(a.matmul(&b)?, a);
```

## API reference

The rustdoc reference covers every public item:

```console
$ cargo doc --workspace --no-deps --open
```
