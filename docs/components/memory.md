# Memory pool — `aik-mem`

The memory manager in the paper (§3.2, `mm/ml_memory_pool.c`) pre-allocates
a pool of fixed 4 KB blocks, tracks free blocks with a bitmap and zeroes
memory on allocation (`GFP_ZERO`). `aik-mem` has the same design, with
ownership handling the error-prone parts.

## Why a pool

Inference allocates many same-sized scratch buffers in a hot loop. A pool:

- pays allocation cost once, at start-up,
- bounds memory use; exhaustion is an explicit error rather than an OOM kill,
- makes "how much is in use" a cheap counter.

## API

```rust
let pool = MemoryPool::new(4096, 1024)?;   // 1024 × 4 KiB = 4 MiB
let mut block = pool.allocate()?;          // Block: Deref<Target = [u8]>
block[..4].copy_from_slice(b"aik!");
println!("{:?}", pool.stats());            // PoolStats { block_size: 4096, total_blocks: 1024, in_use: 1 }
drop(block);                               // zeroed and returned
```

| Item | Description |
|------|-------------|
| `MemoryPool::new(block_size, block_count)` | Allocates every block up front, zero-filled. `InvalidConfig` if either is zero or the total overflows. |
| `MemoryPool::allocate()` | Returns the lowest-index free `Block`, or `Exhausted(total)`. |
| `MemoryPool::stats()` | `PoolStats { block_size, total_blocks, in_use }`. |
| `MemoryPool: Clone` | Cheap; clones share the same blocks (`Arc`). |
| `Block::index()` | Slot index, stable for the block's lifetime. |
| `Block: Deref/DerefMut<[u8]>` | Use it like a byte slice. |
| `Block: Drop` | Zeroes the bytes and returns the slot. |

## Internals

```text
Shared (Arc)
├── block_size, total
└── Mutex<State>
    ├── bitmap: Vec<u64>      one bit per block, 1 = in use
    ├── slots:  Vec<Option<Box<[u8]>>>
    └── in_use: usize
```

**Bitmap.** Blocks are tracked 64 per `u64` word. At construction the unused
high bits of the last word are set to 1, so the search never has to
bounds-check against `total`. Allocation finds the first word that is not
`u64::MAX`, then the first clear bit in it.

**Ownership hand-off.** Each slot holds an `Option<Box<[u8]>>`. Allocating
*moves* the buffer out of its slot into the `Block`, and dropping the block
moves it back. At any moment a buffer is owned by exactly one of the pool or
one block. The type system therefore rules out two users of the same memory,
use-after-free and double free, with no `unsafe`.

**Zero on free.** The paper zeroes on allocation. `aik-mem` zeroes on
*release*, before the buffer is visible to the pool again. Freshly allocated
blocks are still always zero, and one task's data never sits readable in a
free slot. That gives the isolation the paper's security layer asks for
(§3.4).

**Locking.** One mutex guards the bitmap and slots. Every critical section
leaves the state consistent, so a poisoned mutex is recovered with
`PoisonError::into_inner` and does not cascade into more panics. A test
hammers the pool from 8 threads and checks that `in_use` returns to 0.

## Differences from the paper

| Paper | aik | Reason |
|-------|-----|--------|
| 512 MB pool via `kmalloc` | any size, via the global allocator | `kmalloc` cannot return 512 MB of contiguous memory |
| 2 MB / 1 GB huge pages | not done explicitly | Linux transparent huge pages already back large user allocations; explicit `madvise`/`mmap` needs `unsafe` |
| caller frees by index | RAII `Block` | no leaks or double frees |
