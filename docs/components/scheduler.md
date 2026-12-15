# ML-aware scheduler — `aik-sched`

The paper adds a scheduling class for ML work (§3.2, `kernel/ml_scheduler.c`)
that batches inference tasks and backs off when they consume too many CPU
cycles. `aik-sched` puts that policy in a small cooperative scheduler that a
runtime can drive.

## Task classes

| Class | Policy |
|-------|--------|
| `TaskClass::Realtime` | Every queued real-time task runs at the start of every round. |
| `TaskClass::Ml` | Up to `ml_batch` tasks per round, subject to the time budget. |
| `TaskClass::Normal` | At least one per round while ML work is pending; all of them when ML is throttled or idle. |

Within a class, tasks run FIFO.

## Configuration

```rust
pub struct SchedulerConfig {
    pub ml_batch: NonZeroUsize, // default 8
    pub ml_budget: Duration,    // default 10 ms
}
```

## A round

```mermaid
flowchart TD
    A([run_round]) --> B[run all real-time tasks]
    B --> C{last round's ML time > budget<br/>and normal work waiting?}
    C -- no --> D[run up to ml_batch ML tasks<br/>sum their wall time]
    C -- yes: throttled --> E[skip ML this round]
    D --> F{throttled or ML queue empty?}
    E --> F
    F -- yes --> G[run all normal tasks]
    F -- no --> H[run one normal task]
    G --> I[record this round's ML time]
    H --> I
```

**Throttling.** The paper reads hardware cycle counters and deprioritises ML
tasks above a threshold (`cpu_cycles > 1e9`). `aik-sched` measures wall-clock
time per task with `Instant`, which needs no privileges and is portable.
If a round's ML batch takes longer than `ml_budget`, the next round skips ML
entirely and drains the normal queue. The round after that runs ML again.

**Starvation guarantees.**

- Normal tasks progress at least one per round, so a stream of ML work cannot
  starve them.
- ML tasks are never blocked forever. If ML is throttled but no normal work
  is waiting, ML runs anyway, so an ML-only queue always finishes. The test
  `throttling_does_not_stall_ml_only_queue` covers this.
- Real-time tasks are never delayed by more than the round in progress.

## API

```rust
let mut sched = Scheduler::new(SchedulerConfig::default());
let id = sched.submit(TaskClass::Ml, "infer-0", move || run_inference());
sched.submit(TaskClass::Realtime, "sensor", || poll_sensor());

let completed: Vec<Completed> = sched.run_round();      // one round
let rest = sched.run_to_completion();                   // until idle
```

| Item | Description |
|------|-------------|
| `submit(class, name, job) -> TaskId` | Queues a `FnOnce()`; ids increase monotonically. |
| `run_round() -> Vec<Completed>` | Runs one round, returns completions in execution order. |
| `run_to_completion()` | Rounds until idle. |
| `pending()`, `is_idle()` | Queue size. |
| `is_ml_throttled()` | Whether the last ML batch overran its budget. |
| `Completed { id, class, name, elapsed }` | Per-task record. |

## Scope

The scheduler is single-threaded and cooperative: a task runs to completion
and is not pre-empted. Parallelism belongs inside a task, for example a
multi-threaded matmul on the `CpuBackend`. That keeps the policy
deterministic and easy to test. Tasks are not `Send`, so they can capture
`Rc` state, as `aik pipeline` does.
