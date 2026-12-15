# Tensor engine — `aik-tensor`

The tensor crate is the floating-point engine from the paper (§2.2, §3.2).
It provides a dense tensor type, the element-wise and matrix operations
inference needs, and the checked integer operations from the paper's first
kernel-module example.

## `Tensor`

```rust
pub struct Tensor { shape: Vec<usize>, data: Vec<f32> }
```

A tensor is a shape plus a **row-major** `f32` buffer. The fields are private,
so every tensor upholds one invariant: `data.len()` equals the product of
`shape`.

| Constructor | Behaviour |
|-------------|-----------|
| `Tensor::new(shape, data)` | Validates `data.len()`; `DataLength` error otherwise |
| `Tensor::zeros(shape)` | Zero-filled |
| `Tensor::from_fn(shape, f)` | Element `i` (flat index) is `f(i)` |

The element count is computed with `checked_mul`. A shape such as
`[usize::MAX, 2]` returns `TensorError::TooLarge` instead of overflowing and
under-allocating. This is the class of bug the paper warns about for kernel
modules (§2.5, "buffer overflows ... due to unvalidated inputs").

Accessors: `shape()`, `data()`, `into_data()`, and `max_abs_diff(&other)`,
which returns `None` when shapes differ.

## Operations

### Element-wise sum — `add`

`OP_SUM` in the paper. Both operands must have identical shapes, otherwise
`ShapeMismatch` is returned.

### Matrix multiplication — `matmul`, `matmul_parallel`

`OP_MATRIX_MULT` in the paper. Both operands must be rank 2 with
`left.cols == right.rows`; anything else (including rank-1 inputs) is
`MatmulShape`. Empty dimensions are allowed: `[0, k] × [k, n]` gives a
`[0, n]` tensor, and `k = 0` gives an all-zero result.

**Cache blocking.** The kernel walks the reduction dimension and the output
columns in `64×64` tiles (`BLOCK = 64`), so a tile of `B` and a strip of the
output stay hot in L1/L2 while every row of `A` streams past:

```text
for kk in tiles of inner:            # reduction
  for jj in tiles of cols:           # output columns
    for each output row i:
      for p in kk..k_end:
        out[i, jj..j_end] += A[i, p] * B[p, jj..j_end]
```

The innermost loop is a contiguous `zip` over two slices, which LLVM
auto-vectorises (SSE/AVX/NEON, depending on the target). There are no
hand-written intrinsics. The paper's `matrix_mul_avx` uses `_mm256_*`
intrinsics, which are AVX2 rather than the AVX-512 its text describes, and
they would also tie the code to x86.

**Parallelism.** `matmul_parallel(other, threads)` splits the output into
contiguous row bands with `chunks_mut`, one per worker, and runs them inside
`std::thread::scope`. Each worker owns its band exclusively and reads `A` and
`B` through shared references, so:

- there is no locking and no copying. This is the safe counterpart of the
  paper's `kthread_run` + `struct completion` design (§2.3),
- the thread count is clamped to the row count,
- results are **bit-identical** for every thread count, because each output
  element is accumulated by one thread in the same order. The tests assert
  `max_abs_diff == 0` for 1, 2, 3 and 8 threads on shapes that straddle tile
  edges (`63×65×64`, `130×70×129`).

`matmul` is `matmul_parallel` with one thread.

## Scalar operations — `aik_tensor::scalar`

The paper starts with a kernel module that exposes add/sub/mul/div through a
custom syscall and returns `EINVAL` on division by zero (§2.2). `scalar`
provides the same operations as a plain function:

```rust
pub fn compute(op: Op, a: i64, b: i64) -> Result<i64, ComputeError>;
```

- `Op` parses from `add|sub|mul|div` and `+ - * x /`, case-insensitively.
- All arithmetic is checked. `ComputeError::DivisionByZero` maps to
  `EINVAL` (22) and `ComputeError::Overflow` to `ERANGE` (34) via
  `ComputeError::errno()`. `i64::MIN / -1`, which traps in C, is reported as
  overflow.

## Errors

| Variant | When |
|---------|------|
| `DataLength { shape, expected, actual }` | buffer length ≠ shape product |
| `ShapeMismatch { left, right }` | `add` on different shapes |
| `MatmulShape { left, right }` | non-matrix or mismatched inner dimension |
| `TooLarge(shape)` | element count overflows `usize` |

## Performance notes

- Use release builds; debug builds are 10–30× slower.
- On a 4-core machine a `512×512` product takes about 88 ms on one thread and
  55 ms on four. Matmul at this size is memory-bound, so the speed-up is
  sub-linear.
- Possible future work: packing `B` tiles into a contiguous buffer, register
  micro-kernels, `f16`/`bf16` storage.
