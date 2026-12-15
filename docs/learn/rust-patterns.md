# Rust patterns used in aik

Each pattern below appears in the code. Find it, read it, and you will
recognise it in other Rust projects.

## Invariants through private fields

```rust
pub struct Tensor { shape: Vec<usize>, data: Vec<f32> }
```

The fields are private, so the only ways to make a `Tensor` are the
constructors, and they all check `data.len() == product(shape)`. Every method
can then rely on that invariant without re-checking. This is *parse, don't
validate*: check once at the boundary, then encode the result in the type.

*Where:* `aik-tensor` `Tensor`, `aik-hal` `Framebuffer`, `aik-mem`
`MemoryPool`.

## Typed errors in libraries, `anyhow` in the binary

Libraries return enums made with `thiserror`, so callers can `match` on the
exact failure:

```rust
#[derive(Debug, Error)]
pub enum PoolError {
    #[error("pool exhausted: all {0} blocks are in use")]
    Exhausted(usize),
    // ...
}
```

The binary only reports errors, so it uses `anyhow::Result` and `?` to bubble
any of them up with context. `#[from]` (see `HalError::Tensor`) converts
between layers automatically.

## RAII: resources released by `Drop`

```rust
impl Drop for Block {
    fn drop(&mut self) { /* zero, return slot, clear bit */ }
}
```

Release happens on every path out of a scope: normal return, `?` early
return or a panic. No `free()` call can be forgotten.

*Where:* `aik_mem::Block`, `aik_neusym::linear::LinearResource`.

## Moving ownership instead of sharing it

`MemoryPool` stores `Option<Box<[u8]>>` per slot. Allocation `take()`s the box
out, and drop puts it back. Each buffer has one owner at a time, so no
`unsafe` pointer arithmetic is needed to hand out disjoint memory.

## Consuming `self` to enforce protocols

```rust
pub fn split(mut self, units: u64) -> Result<(Self, Self), Self>
```

Taking `self` by value means the old lease is gone after the call. On failure
we *return it* in `Err`, so the caller does not lose it. Methods like this
turn a usage protocol into a type-checked rule.

## Scoped threads

```rust
thread::scope(|s| {
    for chunk in out.chunks_mut(band) {
        s.spawn(move || matmul_rows(a, b, chunk, ...));
    }
}); // all threads joined here
```

`thread::scope` lets threads borrow stack data because it guarantees they
finish before the scope returns. Without it you would need `Arc` and copies.

## Shared state: `Arc<Mutex<_>>` and atomics

- `MemoryPool` clones share `Arc<Shared>`, with the bitmap behind a `Mutex`.
- `ResourceManager` needs only a counter, so it uses `AtomicU64` and
  `fetch_update`, a lock-free compare-and-swap loop.

Use the simplest primitive that protects the whole invariant: an atomic for
one number, a mutex when several fields must change together.

## Trait objects for open sets of behaviour

```rust
job: Box<dyn FnOnce()>               // any task
rule: Box<dyn Fn(&T) -> bool + Send + Sync>  // any predicate
&dyn ComputeBackend                  // any device
```

Generics are resolved at compile time; `dyn` is resolved at run time. Queues
of different closures need `dyn`, because every closure has its own type.

## Newtypes

`TaskId(u64)` and `Color(u32)` wrap a primitive so it cannot be mixed up with
another number. They cost nothing at run time.

## Exhaustive `match` and slice patterns

```rust
match (self.shape.as_slice(), other.shape.as_slice()) {
    (&[rows, inner], &[inner_b, cols]) if inner == inner_b => ...,
    _ => return Err(...),
}
```

Slice patterns check rank and destructure in one step.

## `#[must_use]` and `#[expect]`

- `#[must_use]` on getters and on `LinearResource` warns when a result is
  silently ignored.
- `#[expect(lint, reason = "...")]` silences a lint *and* fails once the lint
  no longer fires, so exceptions do not outlive their reason.

## Tests as specification

- **Unit tests** sit beside the code (`#[cfg(test)] mod tests`) and can see
  private items.
- **Property tests** (`proptest`) check a law for hundreds of random inputs,
  for example "parallel matmul equals naive matmul for every shape".
- **Integration tests** (`tests/`) use only the public API, like a real user.
- **End-to-end tests** run the compiled binary (`CARGO_BIN_EXE_aik`) and
  check its output and exit code.
- **Doc tests**: the CLI reference in this book is executed by
  `tests/docs.rs`, so the documentation cannot drift from the program.
