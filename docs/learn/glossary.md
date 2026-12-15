# Glossary

Affine type
: A value that can be used at most once. Rust's non-`Copy` types are affine. See {ref}`concept-linear`.

Arithmetic intensity
: FLOPs performed per byte moved from memory. High intensity means compute-bound. See {ref}`concept-cache`.

Batching
: Running several similar tasks back to back to share set-up cost.

Beta distribution
: A distribution over probabilities $p \in [0,1]$; the conjugate prior of a coin flip. See {ref}`concept-bayes`.

Bitmap
: An array of bits, one per item, marking state such as in use or free. See {ref}`concept-pool`.

Cache line
: The unit of transfer between memory and CPU caches, usually 64 bytes.

Category
: Objects plus composable arrows with identities, obeying identity and associativity laws. See {ref}`concept-category`.

Cosine similarity
: Normalised dot product of two vectors; compares direction only. See {ref}`concept-embeddings`.

Dijkstra's algorithm
: Shortest paths in graphs with non-negative edge costs. See {ref}`concept-dijkstra`.

errno
: Numeric error code returned by Unix system calls (`EINVAL` = 22, `ERANGE` = 34).

HAL
: Hardware abstraction layer: the interface that hides device details from the code above it.

Hashing trick
: Building a fixed-size feature vector by hashing tokens into buckets.

HoTT
: Homotopy Type Theory: a foundation of mathematics in which equality proofs are paths.

Intent
: A structured command derived from natural-language input.

LKM
: Loadable kernel module: code inserted into a running Linux kernel with `insmod`.

Linear logic
: A logic in which each hypothesis is used exactly once; models consumable resources.

Morphism
: An arrow in a category; in `aik`, a composable function `A → B`.

Neurosymbolic
: Combining learned (neural) and rule-based (symbolic) methods.

Property-based test
: A test that checks a law over many randomly generated inputs (`proptest`).

RAII
: *Resource acquisition is initialisation*: tie a resource to a value's lifetime and release it in `Drop`.

Starvation
: A task that is ready but never scheduled.

Tiling / blocking
: Splitting a loop nest into blocks that fit in cache. See {ref}`concept-cache`.

User space
: Unprivileged execution mode for applications. See {ref}`concept-kernel`.
