# Mapping to the paper

*Composable OS Kernel Architectures for Autonomous Intelligence*
(R. Singh, V. Kothari, arXiv:2508.00604, August 2025) makes three proposals:

1. loadable kernel modules (LKMs) as AI compute units (§2),
2. a kernel ML subsystem with FP engine, GPU driver, memory pool and
   ML-aware scheduler (§3),
3. the RaBAB neurosymbolic kernel (§4).

`aik` implements the architecture in **user space**. This page records each
mapping and the reasons for the departures.

## Why user space

The paper's own challenge sections (§2.5, §3.5, §4.5) list the obstacles, and
several of its proposed mechanisms cannot work as written:

| Paper mechanism | Problem |
|-----------------|---------|
| `cudaMemcpy` / CUDA kernels launched from `drivers/gpu/gpu_driver.c` | The CUDA runtime is a user-space library and cannot be called from the kernel. |
| 512 MB pool via `kmalloc(GFP_KERNEL \| GFP_ZERO)` | `kmalloc` serves physically contiguous memory, limited to a few MB at most. A 512 MB request fails. |
| AVX matmul in kernel code with `save_fp_context` hooks in `__schedule` | Kernel code may use the FPU only between `kernel_fpu_begin()`/`kernel_fpu_end()`, with pre-emption disabled. Long inference in that window stalls the CPU. |
| `_mm256_loadu_ps` described as AVX-512 | `_mm256_*` intrinsics are AVX/AVX2; AVX-512 uses `_mm512_*`. |
| Inference in LKMs at full privilege | Any bug in model parsing or tensor code is a kernel exploit (§2.5 notes this). |

Running in user space keeps the latency benefits that matter (no per-call
copies, data stays in place, batching, an explicit scheduler policy) while
giving memory safety, normal debugging tools and portable code. The context
switch the paper wants to avoid costs microseconds. The matrix work it
surrounds costs milliseconds.

## Section-by-section

### §2 Deep in the Linux kernel

| Paper | aik |
|-------|-----|
| `sys_simple_compute` add/sub/mul/div, `EINVAL` on ÷0 | `aik_tensor::scalar::compute`, `ComputeError::errno()` → `EINVAL`/`ERANGE` (`aik compute`) |
| Tensor LKM: `OP_SUM`, `OP_MATRIX_MULT`, dimension checks | `Tensor::add`, `Tensor::matmul` with typed shape errors |
| Blocked matmul for cache use | 64×64 tiling in `matmul_rows` |
| `kthread_run` × 8 + `struct completion` | `std::thread::scope` over disjoint `chunks_mut` row bands |
| Zero-copy via `get_user_pages`, `remap_pfn_range`, `/dev/shared_mem` | Shared `&[f32]` borrows across threads; no copies exist to remove |
| Multi-modal LKMs + kernel orchestrator | Not implemented. Modality pipelines can be built from `Morphism`s and scheduler tasks. |
| Distributed fault tolerance, RDMA | Out of scope |

### §3 AI subsystem

| Paper | aik |
|-------|-----|
| FP arithmetic engine (`fp_math.c`) | `aik-tensor`, auto-vectorised by LLVM |
| GPU driver framework | `ComputeBackend` trait; GPU backends plug in here |
| ML memory pool, 4 KB blocks, bitmap | `aik-mem::MemoryPool` with configurable block size, bitmap, RAII blocks |
| Large pages | Left to the OS (transparent huge pages) |
| ML scheduling class, batch queue | `aik-sched`, `TaskClass::Ml`, `ml_batch` |
| Perf-counter driven deprioritisation | Wall-time budget `ml_budget` with throttling |
| Security layer, memory isolation | Rust memory safety, `forbid(unsafe_code)`, zero-on-free blocks |
| HAL | `aik-hal` |

### §4 RaBAB-NeuSym

| Paper | aik |
|-------|-----|
| Objects and morphisms (Category Theory) | `category::Morphism` with `identity`, `then`, `tensor` |
| Flow equivalence (HoTT) | `category::agree_on`: sampled extensional equality |
| `LinearResource` tokens (Linear Logic) | `linear::LinearResource`: move-only, split/merge, return on drop |
| Dependent-type checks in the declarative scheduler | Rust's type system plus typed errors (Rust has no dependent types) |
| `NeurosymbolicPredicate`, `evolvePredicate` | `predicate::PredicateRegistry::{register, evolve}` |
| Bayesian confidence | `predicate::Belief` (Beta–Bernoulli) |
| EvenNumberDetector | `aik learn` |
| Knowledge graph `[String, Double]`, `evolveKernelState` | `graph::KnowledgeGraph` with `reinforce` and `strongest_path` |
| `NeuralEmbedding`, `cosineSimilarity` | `embedding::Embedding::cosine_similarity` |
| Intent "Draw a red pixel at (100, 50)" → `DrawPixel` | `intent::Intent` → `Framebuffer::set_pixel` (`aik intent`) |
| Meta-kernel, custom accelerators | Future work |

## Claims not reproduced

The paper reports improvements ("significant improvements in performance
metrics", "lowering latency compared to more conventional schedulers")
without publishing numbers or a methodology. `aik` makes no comparative
performance claims. The `aik matmul` benchmark is there for you to measure
on your own hardware.
