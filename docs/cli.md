# Command-line reference

```console
$ aik --help
Composable AI kernel runtime: tensor compute, ML-aware scheduling and neurosymbolic reasoning

Usage: aik <COMMAND>

Commands:
  compute   Checked integer arithmetic (errno-style errors)
  matmul    Benchmark blocked matmul, single- vs multi-threaded
  intent    Parse a natural-language command and run it on a framebuffer
  learn     Evolve a predicate from feedback (the paper's even-number detector)
  pipeline  Run inference tasks through the scheduler, memory pool and resource manager
  help      Print this message or the help of the given subcommand(s)

Options:
  -h, --help     Print help
  -V, --version  Print version
```

Exit status:

| Code | Meaning |
|------|---------|
| `0` | success |
| `1` | the command ran and failed; `error: <message>` is printed to stderr |
| `2` | invalid usage (unknown command, bad or missing argument); clap prints usage to stderr |

:::{tip}
Every `$ aik ...` example on this page is executed by `tests/docs.rs` during
`cargo test`, and its output must match what is shown here character for
character.
:::

## `aik compute`

```text
aik compute <OP> <A> <B>
```

Applies `add`, `sub`, `mul` or `div` (also `+`, `-`, `*`/`x`, `/`) to two
`i64` values. This is the paper's `sys_simple_compute` example (§2.2) as
a library call. Overflow and division by zero are reported with the errno a
syscall would return:

| Condition | Error | errno |
|-----------|-------|-------|
| `div` with `B = 0` | `division by zero` | `EINVAL` (22) |
| result outside `i64` (including `i64::MIN / -1`) | `arithmetic overflow` | `ERANGE` (34) |

```console
$ aik compute mul -4 3
-12
$ aik compute div 1 0
error: div 1 0: division by zero (errno 22)
$ aik compute add 9223372036854775807 1
error: add 9223372036854775807 1: arithmetic overflow (errno 34)
```

## `aik matmul`

```text
aik matmul [--size N] [--threads T]
```

Multiplies two deterministic `N×N` matrices (default `256`) once on one thread
and once on `T` threads (default: available parallelism). Prints both timings,
the speed-up and the largest element difference. The difference is always `0`;
see {doc}`components/tensor` for why. Use a release build for meaningful
numbers.

## `aik intent`

```text
aik intent <TEXT> [--width W] [--height H]
```

Parses a short English command into an {doc}`intent <components/neusym>` and
runs it on a `W×H` framebuffer (default `320×200`).

```console
$ aik intent "plot a blue point at 10, 20"
intent: DrawPixel(10, 20, blue)
framebuffer 320x200: 1 lit pixel(s)
$ aik intent "wipe the screen yellow"
intent: Clear(yellow)
framebuffer 320x200: 64000 lit pixel(s)
$ aik intent "draw pixel at (999, 0)"
error: pixel (999, 0) is outside the 320x200 framebuffer
```

## `aik learn`

```text
aik learn [--samples N]
```

Reproduces the paper's *EvenNumberDetector* (§4.3). The predicate starts with
the plausible but wrong rule `x % 4 == 0` and is checked against ground truth
(`x % 2 == 0`) for `x = 1..=N` (default `60`). Once it has at least 10
observations and its Bayesian confidence drops below `0.70`, the rule is
evolved to `x % 2 == 0`. Confidence then climbs towards 1. The run is
deterministic:

```console
$ aik learn
x= 10: confidence 0.667 below 0.70, evolving rule to x % 2 == 0
x= 20: confidence 0.917
x= 30: confidence 0.955
x= 40: confidence 0.969
x= 50: confidence 0.976
x= 60: confidence 0.981
final: generation 1, confidence 0.981 over 50 observations
```

The wrong rule is right on 7 of the first 10 integers (the five odd ones, plus
4 and 8), so its confidence is $(7+1)/(10+2) = 0.667$ and it is replaced at
`x = 10`. The new rule then sees 50 more samples, all correct, giving
$51/52 = 0.981$.

## `aik pipeline`

```text
aik pipeline [--tasks N] [--size S]
```

Submits one real-time task, `N` ML inference tasks (default `16`) and a
normal logging task for every fourth ML task. Each inference task:

1. leases 2 of 8 units from a `ResourceManager`,
2. takes a scratch block from a 4-block `MemoryPool`,
3. multiplies an `S×S` input (default `96`) by a shared weight matrix on the
   `CpuBackend`,
4. reinforces `input → positive|negative` in a `KnowledgeGraph`.

The command fails if any task fails. On success it prints the pool and
resource counters, which must be back to zero in use.
