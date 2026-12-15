# Exercises

Exercises are graded ★ (warm-up) to ★★★ (project). For each one: write a
failing test first, make it pass, then run the full check suite from
{doc}`../development`.

(ex-scalar)=
## Scalar ops — `aik-tensor/src/scalar.rs`

1. ★ Add `Op::Rem` (remainder). What errno should `x % 0` return? Add it to
   the CLI parser too (`rem`, `%`).
2. ★ Add `Op::Pow` using `checked_pow`. `b` must fit in `u32`. What should a
   negative exponent return?
3. ★★ Make `compute` generic over `i32` and `i64` with a small trait. Is the
   added complexity worth it?

(ex-tensor)=
## Tensors — `aik-tensor/src/lib.rs`

1. ★ Add `Tensor::transpose` for rank-2 tensors, with a property test:
   `transpose(transpose(t)) == t`.
2. ★ Add `Tensor::relu` and `Tensor::scale(f32)`.
3. ★★ Benchmark `BLOCK` = 16, 32, 64, 128 with `aik matmul --size 1024` in
   release mode. Explain the result using your CPU's L1/L2 sizes
   (`lscpu`).
4. ★★ Write the naive `i, j, p` loop order and measure it against the blocked
   kernel. How large is the difference, and why? ({ref}`concept-cache`)
5. ★★★ Pack each `B` tile into a contiguous scratch buffer before the inner
   loops, then measure. Should the scratch buffer come from `aik-mem`?

(ex-mem)=
## Memory pool — `aik-mem`

1. ★ Add `MemoryPool::try_allocate_zeroed_len(len)`, which fails if
   `len > block_size`.
2. ★★ Add `allocate_contiguous(n)` returning `n` adjacent blocks. You will need
   to search the bitmap for a run of zero bits.
3. ★★ Replace the `Mutex` with one `AtomicU64` per bitmap word and lock-free
   compare-and-swap. What happens to the `slots` vector? Is it still possible
   without `unsafe`?

(ex-sched)=
## Scheduler — `aik-sched`

1. ★ Add `Scheduler::cancel(TaskId) -> bool`.
2. ★★ Add task deadlines: a real-time task submitted with a deadline that has
   already passed is reported as missed.
3. ★★ Replace the wall-clock budget with a per-task cost estimate (moving
   average of past `elapsed` per task name). Is it more stable?
4. ★★★ Make the scheduler multi-threaded with a worker pool. Which guarantees
   from {doc}`../components/scheduler` still hold?

(ex-hal)=
## HAL — `aik-hal`

1. ★ Add `Framebuffer::draw_line` (Bresenham) and a `DrawLine` intent.
2. ★★ Write `Framebuffer::to_ppm()` that produces a PPM image, and add
   `--out file.ppm` to `aik intent`.
3. ★★★ Implement a `ComputeBackend` using `wgpu` compute shaders in a new crate.
   Compare its results with `CpuBackend` using a property test.

(ex-linear)=
## Linear resources — `aik-neusym/src/linear.rs`

1. ★ Write a property test: after any random sequence of acquire, split,
   merge and drop, leased units plus available units equal the capacity.
   (A version exists in the tests. Extend it to multiple threads.)
2. ★★ Make `LinearResource` *strictly* linear in debug builds: panic in `Drop`
   unless `consume()` was called. What does that do to ergonomics?

(ex-category)=
## Morphisms — `aik-neusym/src/category.rs`

1. ★ Add `Morphism::map_output(f)`, `f` applied after. How does it relate to
   `then`?
2. ★★ Add `Morphism::fanout(f, g): A -> (B, C)` (the categorical *product*
   pairing ⟨f, g⟩). Which `A` bound do you need, and why?
3. ★★★ Build a two-layer neural network forward pass entirely from
   `Morphism`s over `Tensor`, using `CpuBackend`.

(ex-reason)=
## Predicates and graph — `predicate.rs`, `graph.rs`

1. ★ Add `PredicateRegistry::remove`.
2. ★ Add `Belief::credible_interval(0.95)` (hint: approximate the Beta with a
   normal when $s + f$ is large).
3. ★★ Re-implement `strongest_path` with `BinaryHeap`, keeping the existing
   tests green. At what graph size does it beat the $O(V^2)$ version?
4. ★★ Add decay: every call to `KnowledgeGraph::tick()` moves every weight a
   little towards `PRIOR_STRENGTH`.
5. ★★★ Let the EvenNumberDetector *search* for its replacement among
   candidate rules `x % k == r` for small `k`, `r`, picking the one with the
   best score on recent history.

(ex-intent)=
## Embeddings and intents — `embedding.rs`, `intent.rs`

1. ★ Add a `FillRect` intent: "fill a blue rectangle from (1, 2) to (10, 20)".
2. ★★ Measure how often hashed embeddings collide for the prototype
   vocabulary at `DIM` = 16, 32, 64, 128.
3. ★★★ Replace hashed embeddings with a small learned model: train word
   vectors offline, ship them as a `const` table and keep the same interface.
