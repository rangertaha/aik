# Architecture

`aik` follows the layered model the paper uses for both KernelAGI (§3.4) and
RaBAB (§4.4). There is an application layer, then a subsystem layer
(compute, memory, scheduling, reasoning), then a hardware abstraction layer.

```mermaid
flowchart TB
    subgraph App["Application layer"]
        CLI["aik CLI"]
        Lib["your program"]
    end
    subgraph Reason["Reasoning engine (aik-neusym)"]
        Intent["intent"]
        Pred["predicate registry"]
        KG["knowledge graph"]
        Emb["embeddings"]
        Lin["linear resources"]
        Cat["morphisms"]
    end
    subgraph Sub["AI subsystem"]
        Sched["aik-sched<br/>ML-aware scheduler"]
        Mem["aik-mem<br/>block memory pool"]
        Tensor["aik-tensor<br/>tensors &amp; matmul"]
    end
    subgraph HAL["Hardware abstraction (aik-hal)"]
        Backend["ComputeBackend<br/>(CpuBackend)"]
        FB["Framebuffer"]
    end
    CLI --> Reason
    CLI --> Sub
    Lib --> Reason
    Lib --> Sub
    Intent --> Emb
    Intent --> FB
    Sched --> Backend
    Backend --> Tensor
    Mem -.scratch buffers.-> Backend
    Lin -.admission control.-> Sched
```

## Crates

| Crate | Paper section | Responsibility |
|-------|---------------|----------------|
| `aik-tensor` | §2.2, §2.3, §3.2 (FP engine) | Dense `f32` tensors, cache-blocked and multi-threaded matmul, checked scalar ops with errno codes |
| `aik-mem` | §3.2 (memory manager) | Pre-allocated fixed-size block pool with bitmap tracking, zero-on-free RAII blocks |
| `aik-sched` | §3.2 (ML-aware scheduler) | Real-time, ML and normal task classes, batched ML execution, budget-based throttling |
| `aik-hal` | §3.1, §4.4 (HAL) | `ComputeBackend` trait, `CpuBackend`, colours, framebuffer |
| `aik-neusym` | §4 (RaBAB) | Morphisms, linear leases, Bayesian predicates, knowledge graph, embeddings, intents |
| `aik` | — | CLI that wires the components together |

The dependency graph has no cycles and goes in one direction:

```mermaid
flowchart LR
    aik --> aik-neusym --> aik-hal --> aik-tensor
    aik --> aik-sched
    aik --> aik-mem
    aik --> aik-hal
    aik --> aik-tensor
```

`aik-sched` and `aik-mem` have no dependency on the other crates, so they can
be reused alone.

## Design principles

No `unsafe`
: Every crate inherits `unsafe_code = "forbid"` from the workspace lints.
  Paths the paper implements with raw kernel primitives (`kmalloc`,
  `remap_pfn_range`, `get_user_pages`) are expressed here with safe
  ownership: scoped threads split one output buffer, and pool blocks are
  moved out of and back into their slots.

Errors are values
: Every fallible operation returns a typed `thiserror` enum. Nothing in the
  libraries panics on bad input; `unwrap`/`expect` are linted against
  outside tests.

Resources are released by ownership
: Memory blocks (`aik_mem::Block`) and resource leases
  (`aik_neusym::linear::LinearResource`) give back what they hold when
  dropped. Leaks and double frees can't be expressed in the API.

Determinism where it matters
: Matmul gives bit-identical results for any thread count, because each
  output row is owned by exactly one worker and accumulates in the same order.
  Text embeddings use FNV-1a, so they are stable across runs and platforms.

Small, swappable seams
: Hardware access goes through `ComputeBackend`, so a GPU or accelerator
  backend can be added without touching the scheduler or reasoning engine.

## Data flow of `aik pipeline`

The `pipeline` command exercises every subsystem in one run:

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant R as ResourceManager
    participant P as MemoryPool
    participant B as CpuBackend
    participant G as KnowledgeGraph
    S->>S: run real-time task (sensor-poll)
    loop each ML task in the batch
        S->>R: acquire(2) → LinearResource
        S->>P: allocate() → Block
        S->>B: matmul(input, weights)
        B-->>S: Tensor
        S->>G: reinforce("input", label)
        Note over R,P: lease and block dropped → units and memory returned
    end
    S->>S: run normal task (log-N)
```

At the end the pool reports `in_use: 0` and the resource manager reports every
unit free. Both checks are asserted in the integration tests.
