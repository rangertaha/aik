# Neurosymbolic engine — `aik-neusym`

`aik-neusym` implements the RaBAB-NeuSym reasoning engine (§4). The paper
describes it in terms of Category Theory, Linear Logic, Homotopy Type Theory
and Bayesian inference. This page shows what each idea becomes in working
Rust, and is explicit about where the code is a practical approximation
rather than the full theory.

```mermaid
flowchart LR
    Text["&quot;draw a red pixel at (100, 50)&quot;"] --> Emb["embedding<br/>(neural: classify)"]
    Emb --> Sym["token rules<br/>(symbolic: extract args)"]
    Sym --> Intent["Intent::DrawPixel"]
    Intent --> HAL["Framebuffer"]
    Obs["feedback"] --> Pred["PredicateRegistry<br/>Bayesian belief"]
    Obs --> KG["KnowledgeGraph<br/>reinforce"]
    Lin["ResourceManager<br/>LinearResource"] -.gates.-> Intent
```

---

## `category` — composable morphisms

The paper models computational resources as *objects* and transformations as
*morphisms* (§4.1–4.2), so pipelines can be assembled compositionally.

```rust
pub struct Morphism<A, B> { /* Box<dyn Fn(A) -> B + Send + Sync> */ }
```

| Operation | Category theory | Meaning |
|-----------|-----------------|---------|
| `Morphism::identity()` | $\mathrm{id}_A$ | returns its input |
| `f.then(g)` | $g \circ f$ | run `f`, feed its output to `g` |
| `f.tensor(g)` | $f \otimes g$ | act on a pair `(a, c)` component-wise, giving `(f(a), g(c))` |
| `f.apply(a)` | — | evaluate |

```rust
let normalise = Morphism::new(|x: f32| x / 255.0);
let activate  = Morphism::new(|x: f32| x.max(0.0));
let layer     = normalise.then(activate);
let both      = layer.tensor(Morphism::new(|s: String| s.len()));
assert_eq!(both.apply((510.0, "hi".into())), (2.0, 2));
```

The tests check the category laws (left and right identity, associativity)
over sample inputs.

### Path equivalence — `agree_on`

The paper uses HoTT to detect that two computational paths give the same
result, then removes the redundant one (§4.2–4.3). Deciding equality of
arbitrary functions is undecidable, and Rust has no dependent types, so `aik`
provides the practical form:

```rust
pub fn agree_on<A, B, I>(f: &Morphism<A, B>, g: &Morphism<A, B>, samples: I) -> bool;
```

It checks extensional equality on a finite sample. The result is evidence of
equivalence, not a proof. Use it to pick candidate rewrites, then keep the
cheaper path only after a test or review.

---

## `linear` — linear resource tokens

RaBAB manages compute and memory as `LinearResource` tokens that must be used
exactly once (§4.4). In Rust, a non-`Clone`, non-`Copy` type that is consumed
by value already behaves this way. The compiler rejects using a token twice.

```rust
let gpu = ResourceManager::new(8);             // 8 units
let lease = gpu.acquire(6)?;                   // 2 left
let (a, b) = lease.split(2).map_err(|_| "bad split")?; // consumes lease
let lease = a.merge(b).map_err(|_| "foreign")?;        // consumes a and b
drop(lease);                                   // 8 left again
```

| Item | Behaviour |
|------|-----------|
| `ResourceManager::new(capacity)` | Cheap to clone; clones share the counter. |
| `acquire(units)` | Lock-free (`AtomicU64::fetch_update`). `Empty` for 0, `Insufficient { requested, available }` if short. |
| `LinearResource::split(self, n)` | Consumes the lease, returns two. Returns the original as `Err` unless `0 < n < units`. |
| `LinearResource::merge(self, other)` | Consumes both. Returns both as `Err` if they come from different managers. |
| `Drop` | Returns the units. |

Units are conserved: after any sequence of split and merge, the units held by
leases plus the units available equal the capacity.

:::{admonition} Affine, not strictly linear
:class: note
Rust types are *affine*: a value can be dropped without being used. `aik`
treats dropping a lease as releasing it, so units cannot leak, but
"exactly once" is enforced only as "at most once, then returned".
`#[must_use]` warns when a lease is dropped straight after acquisition.
:::

---

## `predicate` — Bayesian predicates

The predicate registry stores named rules whose reliability is learned from
feedback and which can be rewritten while running (`evolvePredicate`, §4.4).

### `Belief`

A Beta–Bernoulli posterior with a uniform `Beta(1, 1)` prior. After $s$
correct and $f$ incorrect outcomes:

$$\text{confidence} = \mathbb{E}[p] = \frac{s + 1}{s + f + 2}$$

This is Laplace's rule of succession. It starts at 0.5, moves quickly with
the first observations and settles as evidence accumulates.

### `PredicateRegistry<T>`

| Method | Behaviour |
|--------|-----------|
| `register(name, rule)` | Adds a `Fn(&T) -> bool`; `Duplicate` if the name exists |
| `evaluate(name, &input)` | `Some(verdict)` or `None` if unknown |
| `feedback(name, correct)` | Updates the belief |
| `evolve(name, rule)` | Replaces the rule, resets the belief, increments `generation` |
| `get(name)` | `Predicate` with `belief()` and `generation()` |
| `names()` | Sorted names |

### The EvenNumberDetector

`aik learn` replays the paper's example. The detector starts with the wrong
rule `x % 4 == 0`, which is right on odd numbers and multiples of 4 but wrong
on `2, 6, 10, …`, so 75% correct in the long run. Over the first 10 integers
it is right 7 times, so its confidence is $8/12 = 0.667$. That is below the
0.70 threshold, so at `x = 10` it evolves to `x % 2 == 0`, and confidence
then rises to $51/52 = 0.981$ after 50 more samples.

Here the replacement rule is supplied by the caller. Generating candidate
rules automatically (program synthesis, rule mining) is a natural extension.

---

## `graph` — knowledge graph

The paper's knowledge graph holds weighted `[String, Double]` relations
updated by inference outcomes (§4.4).

| Method | Behaviour |
|--------|-----------|
| `relate(from, to, w)` | Sets edge strength; `w` must be finite and in $[0,1]$ |
| `weight(from, to)` | `Option<f64>` |
| `reinforce(from, to, confirmed, rate)` | $w \leftarrow w + \text{rate}\,(t - w)$ with $t \in \{0,1\}$; creates the edge at `PRIOR_STRENGTH = 0.5` |
| `neighbors(from)` | Outgoing edges, strongest first (ties by name) |
| `strongest_path(from, to)` | Path with maximal product of strengths |
| `node_count()`, `edge_count()` | Sizes |

`reinforce` is an exponential moving average towards the observed outcome.
Strengths stay in $[0,1]$ for any rate in $[0,1]$.

**Strongest path.** Treating strengths as independent probabilities, the
most credible chain of facts maximises $\prod w_i$. Taking
$-\ln$ turns this into a shortest-path problem with non-negative costs
$-\ln w_i$, which Dijkstra solves exactly. Zero-strength edges have infinite
cost and are skipped.

```rust
g.relate("person", "help", 0.4)?;      // weak direct link
g.relate("person", "speaking", 0.9)?;
g.relate("speaking", "help", 0.8)?;    // 0.9 × 0.8 = 0.72 > 0.4
let (path, p) = g.strongest_path("person", "help").unwrap();
// path = ["person", "speaking", "help"], p ≈ 0.72
```

Maps are `BTreeMap`, so iteration and output are deterministic.

---

## `embedding` — neural embeddings

| Item | Behaviour |
|------|-----------|
| `Embedding::new(Vec<f32>)` | Wraps a vector |
| `Embedding::hashed_bag_of_words(text, dim)` | Feature hashing of lower-cased alphanumeric tokens with FNV-1a |
| `cosine_similarity(&other)` | In $[-1, 1]$; `None` if dimensions differ or a vector is zero |
| `nearest(&query, &[(label, emb)])` | Best label and its similarity |

Hashed bag-of-words is a dependency-free, deterministic stand-in for a
learned text encoder. Any model that produces a `Vec<f32>`, such as a
sentence-transformer running on a `ComputeBackend`, can be wrapped in
`Embedding` and used with the same `cosine_similarity` and `nearest` calls.

---

## `intent` — from language to hardware

`Intent::parse` follows the paper's description of the reasoning engine as a
mediator that interprets high-level intents and optimises hardware operations
(§4.1), in three stages:

1. **Neural classification.** The text is embedded and compared with
   prototype embeddings for each intent kind:

   | Kind | Prototype vocabulary |
   |------|----------------------|
   | draw | draw plot paint set put pixel point dot at |
   | clear | clear wipe erase reset blank fill screen display |

   The nearest prototype wins if its cosine similarity is at least `0.2`;
   otherwise the text is `Unrecognized`.

2. **Symbolic confirmation.** Hashed embeddings can collide: two unrelated
   words may land in the same bucket. (`"make coffee"` once matched *clear*
   this way, and the end-to-end tests caught it.) The match is accepted only
   if the text contains at least one real keyword from the winning
   prototype's vocabulary.

3. **Symbolic extraction.** Exact token rules pull out arguments: the first
   recognised colour name, and for draws the first two unsigned integers as
   `(x, y)`. A signed or fractional number such as `-5` or `1.5` is not one.

| Input | Result |
|-------|--------|
| `Draw a red pixel at (100, 50)` | `DrawPixel { x: 100, y: 50, color: RED }` |
| `plot point 3 4` | `DrawPixel { x: 3, y: 4, color: WHITE }` |
| `wipe the screen blue` | `Clear { color: BLUE }` |
| `draw a pixel` | `MissingCoordinates` |
| `draw a pixel at (-5, 3)` | `MissingCoordinates` |
| `make me a sandwich` | `Unrecognized` |

`Intent::execute(&mut Framebuffer)` lowers the intent to HAL calls, and
out-of-range coordinates surface as `HalError::OutOfBounds`.

To add an intent, add a `Kind`, a prototype row, an `Intent` variant, its
argument rules and its `execute` arm. The tests show the pattern.
