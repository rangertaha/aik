# Learning path

`aik` is small enough to read in full (about 2,000 lines of Rust including
tests). Each crate teaches a distinct set of ideas. Follow this order: every
step builds on the one before.

| Step | Read | You will learn | Then try |
|------|------|----------------|----------|
| 1 | `crates/aik-tensor/src/scalar.rs` | enums, `FromStr`, `Display`, checked arithmetic, typed errors | {ref}`ex-scalar` |
| 2 | `crates/aik-tensor/src/lib.rs` | invariants via private fields, slices, cache blocking, scoped threads | {ref}`ex-tensor` |
| 3 | `crates/aik-mem/src/lib.rs` | RAII, `Drop`, `Arc<Mutex<_>>`, `Deref`, bitmaps | {ref}`ex-mem` |
| 4 | `crates/aik-sched/src/lib.rs` | trait objects (`Box<dyn FnOnce()>`), queues, scheduling policy | {ref}`ex-sched` |
| 5 | `crates/aik-hal/src/lib.rs` | traits as hardware seams, `const fn`, newtypes | {ref}`ex-hal` |
| 6 | `crates/aik-neusym/src/linear.rs` | move semantics as a resource discipline, atomics | {ref}`ex-linear` |
| 7 | `crates/aik-neusym/src/category.rs` | generics, closures, composition laws | {ref}`ex-category` |
| 8 | `predicate.rs`, `graph.rs` | Bayesian updating, Dijkstra, deterministic maps | {ref}`ex-reason` |
| 9 | `embedding.rs`, `intent.rs` | feature hashing, cosine similarity, neural + symbolic parsing | {ref}`ex-intent` |
| 10 | `src/main.rs`, `tests/cli.rs` | `clap` derive, `anyhow` at the edge, end-to-end tests | build your own subcommand |

## How to study a crate

1. Read the crate's page in **Components** for the *what* and *why*.
2. Read the theory section in {doc}`concepts` it links to.
3. Read the source top to bottom. Every public item has a doc comment.
4. Read the `#[cfg(test)] mod tests` at the bottom: the tests are the
   executable specification.
5. Run `cargo test -p <crate>`, break something on purpose, and watch which
   test catches it.
6. Do the exercises.

```{toctree}
:maxdepth: 1

concepts
rust-patterns
exercises
glossary
```
