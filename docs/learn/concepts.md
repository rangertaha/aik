# Concepts and theory

This chapter covers the computer-science and maths background behind each
component, at the depth you need to read and change the code.

(concept-kernel)=
## Kernel space vs user space

A CPU runs code at different privilege levels. The **kernel** runs privileged:
it can touch any memory and any device. **User-space** programs run
unprivileged, and ask the kernel for services through **system calls**. A
system call switches privilege level and costs about 0.1–1 µs.

The paper proposes moving AI work *into* the kernel (as loadable kernel
modules) to avoid those switches. The trade-off:

| | Kernel module | User-space process |
|-|---------------|--------------------|
| Call overhead | none | ~µs per syscall |
| A bug causes | system crash or privilege escalation | process crash |
| Floating point / SIMD | only inside `kernel_fpu_begin/end`, pre-emption off | free |
| Memory | `kmalloc` (small, contiguous), `vmalloc` | full virtual memory |
| Libraries | none (no libc, no CUDA, no BLAS) | everything |
| Debugging | `printk`, `dmesg`, kgdb | debuggers, sanitizers, profilers |

When one operation takes milliseconds of maths, a microsecond of syscall
overhead is noise. That is why `aik` stays in user space and puts its effort
into avoiding copies and scheduling batches well ({doc}`../paper`).

(concept-cache)=
## Caches and blocked matrix multiplication

$C = AB$ with $A \in \mathbb{R}^{m\times k}$, $B \in \mathbb{R}^{k\times n}$
takes $2mkn$ floating-point operations. The naive triple loop is slow because
of **memory**, not arithmetic. Memory is a hierarchy:

| Level | Typical size | Latency |
|-------|-------------|---------|
| registers | ~1 KB | 0 cycles |
| L1 cache | 32–48 KB | ~4 cycles |
| L2 cache | 0.5–2 MB | ~12 cycles |
| L3 cache | 8–64 MB | ~40 cycles |
| DRAM | GBs | ~200+ cycles |

Data moves in 64-byte **cache lines**. In row-major storage, walking along a
row is sequential and cheap; walking down a column jumps `n × 4` bytes each
step and touches a new cache line every time.

Two techniques fix this:

1. **Loop order `i, p, j`** (instead of `i, j, p`). The innermost loop reads a
   *row* of `B` and writes a *row* of `C`, both contiguous. Contiguous loops
   are also what the compiler can **auto-vectorise** into SIMD instructions
   that handle 4–16 floats at once.
2. **Tiling (blocking).** Process `B` in `64×64` tiles. A tile is
   $64 \times 64 \times 4 = 16$ KiB, which fits in L1, so every element
   loaded is reused 64 times before it is evicted.

Read `matmul_rows` in `aik-tensor` with this in mind: the outer two loops pick
a tile, and the inner loops are the `i, p, j` order over that tile.

**Arithmetic intensity** is FLOPs per byte moved. Blocking raises it, which
moves matmul from *memory-bound* towards *compute-bound*. That is also why
adding threads gives a sub-linear speed-up once all cores share memory
bandwidth.

(concept-parallel)=
## Data parallelism without locks

Each output row of $C$ depends only on one row of $A$ and all of $B$. So
splitting $C$ into disjoint row bands gives independent work: no two threads
write the same memory, and everything they read is immutable. In Rust,
`chunks_mut` hands out non-overlapping `&mut` slices and `thread::scope`
proves to the compiler that the threads finish before the borrows end. The
borrow checker verifies the absence of data races at compile time.

Floating-point addition is **not associative**: `(a + b) + c` can differ from
`a + (b + c)`. Since each output element is summed by one thread in a fixed
order, results are bit-identical for any thread count. Splitting the
*reduction* dimension across threads would break that.

(concept-pool)=
## Memory pools and bitmaps

A general-purpose allocator handles any size, which costs bookkeeping and can
fragment memory. A **pool** (or slab) allocator pre-allocates $N$ blocks of one
size, so allocation reduces to "find a free index".

A **bitmap** stores one bit per block. Finding a free block means scanning for
a word that is not all ones (`!= u64::MAX`) and then the first zero bit in it.
That checks 64 blocks per comparison. Freeing a block clears one bit:

```text
set:   word |=  1 << bit
clear: word &= !(1 << bit)
test:  word &   (1 << bit) != 0
index = word_index * 64 + bit
```

(concept-scheduling)=
## Scheduling

A scheduler decides *which* ready task runs *next*. Classic policies:

- **FIFO**: simple, but a long task delays everything.
- **Priority classes**: high-priority work first. Risk: **starvation**, where
  low-priority work never runs.
- **Batching**: run similar tasks back to back to amortise set-up cost (warm
  caches, one GPU launch for many inputs).
- **Budgets and throttling**: cap how much time one class may take, then yield.

`aik-sched` combines all four. It guarantees progress for every class, and you
can show it by checking that each round makes progress on some non-empty queue
(see {doc}`../components/scheduler`).

(concept-category)=
## Category theory in five minutes

A **category** has *objects* and *arrows* (morphisms) between them, with:

- an **identity** arrow $\mathrm{id}_A : A \to A$ for each object,
- **composition**: from $f : A \to B$ and $g : B \to C$, an arrow
  $g \circ f : A \to C$,

such that

$$
\mathrm{id}_B \circ f = f = f \circ \mathrm{id}_A
\qquad
h \circ (g \circ f) = (h \circ g) \circ f
$$

Types and functions form a category: objects are types, arrows are
functions. The laws say pipelines can be regrouped freely, so a big pipeline
can be built from tested pieces in any grouping.

A **monoidal product** $\otimes$ runs two arrows side by side:
$(f \otimes g)(a, c) = (f(a), g(c))$. That is parallel composition, and it is
what `Morphism::tensor` implements.

**Homotopy Type Theory** (HoTT) treats proofs that two things are equal as
paths, and equal paths can be swapped for one another. Without a proof
assistant, the practical approximation is *testing* equality on many inputs,
which is what `agree_on` does.

(concept-linear)=
## Linear and affine types

In **linear logic**, every hypothesis must be used **exactly once**. It cannot
be copied (no *contraction*) or thrown away (no *weakening*). That matches
physical resources: a GPU buffer should not be shared by accident or leaked.

Type systems derived from it:

| System | Copy? | Discard? | Example |
|--------|-------|----------|---------|
| unrestricted | yes | yes | `i32` in Rust |
| **affine** | no | yes | Rust non-`Copy` types |
| **linear** | no | no | Linear Haskell, ATS |

Rust is affine: moving a value consumes it, so double use is a compile error,
but you can let a value go out of scope. Making `Drop` *release* the resource
turns "discard" into "give back", which gives you linear behaviour where it
matters.

(concept-bayes)=
## Bayesian confidence: the Beta–Bernoulli model

Treat "this rule is correct on the next input" as a coin with unknown bias
$p$. The **Beta distribution** $\mathrm{Beta}(\alpha, \beta)$ describes
belief about $p$. It is *conjugate* to coin flips: after observing $s$
successes and $f$ failures,

$$\mathrm{Beta}(\alpha, \beta) \;\to\; \mathrm{Beta}(\alpha + s,\; \beta + f)$$

With the uniform prior $\alpha = \beta = 1$ the posterior mean is

$$\mathbb{E}[p] = \frac{s + 1}{s + f + 2}$$

Properties worth noticing:

- With no data, confidence is $\tfrac12$: no opinion.
- Early observations move it a lot; later ones a little.
- It never reaches exactly 0 or 1, so one surprise never breaks the arithmetic.

For example, a rule that is right 75% of the time converges to about 0.75.
The EvenNumberDetector's `x % 4 == 0` rule is right on 3 of every 4
integers, but on the first 10 it scores 7 hits, which gives
$(7+1)/(10+2) = 0.667$. That dips under the 0.70 threshold, so the rule is
replaced. With a threshold of 0.60 it would survive. Try it and explain why.

(concept-ema)=
## Reinforcement as a moving average

`KnowledgeGraph::reinforce` uses

$$w \leftarrow w + \eta\,(t - w), \qquad t \in \{0, 1\},\; \eta \in [0, 1]$$

This is an **exponential moving average** of outcomes. After $n$ confirmations
$w_n = 1 - (1 - w_0)(1 - \eta)^n$, which approaches 1 geometrically. A large
$\eta$ learns fast and forgets fast; a small one is stable but slow. It is the
same update rule as TD(0) learning and as gradient descent on squared error.

(concept-dijkstra)=
## Strongest path with Dijkstra

We want the chain of relations whose strengths multiply to the largest
value. Logs turn products into sums, and $-\ln$ turns maximisation into
minimisation:

$$\arg\max \prod_i w_i = \arg\min \sum_i -\ln w_i$$

For $w \in (0, 1]$, $-\ln w \ge 0$, and with non-negative edge costs
**Dijkstra's algorithm** is exact: repeatedly finalise the unvisited node with
the lowest known cost and relax its outgoing edges. `strongest_path` uses
the $O(V^2)$ array form, which is the simplest and fast enough for small
graphs. For large graphs, use a binary heap ({ref}`exercise <ex-reason>`).

(concept-embeddings)=
## Embeddings, hashing and cosine similarity

An **embedding** maps an object (word, sentence, image) to a vector so that
similar objects get nearby vectors. **Cosine similarity**

$$\cos\theta = \frac{u \cdot v}{\lVert u\rVert\,\lVert v\rVert}$$

compares direction and ignores length: 1 means the same direction, 0
orthogonal, −1 opposite.

The **hashing trick** builds a cheap embedding without a vocabulary. Hash
every token into one of $d$ buckets and count. Different words can collide
in a bucket, but with $d \gg$ vocabulary size collisions are rare, and the
result is deterministic and needs no training. Learned embeddings
(word2vec, sentence transformers) put *meaning* in the geometry. Hashed
ones capture only *shared words*. `aik`'s intent parser needs only the
latter.

(concept-neurosymbolic)=
## Neurosymbolic reasoning

**Neural** methods are good at fuzzy matching and learning from data, but are
opaque and imprecise. **Symbolic** methods (rules, logic, graphs) are exact
and explainable, but brittle on messy input. Neurosymbolic systems use each
where it is strong.

`Intent::parse` is a small instance. A similarity model decides *what kind* of
request this is, tolerating wording it has not seen. Exact rules then extract
*arguments*, which must be precise because they become hardware writes.
