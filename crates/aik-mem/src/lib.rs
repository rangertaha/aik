//! Fixed-size block memory pool.
//!
//! All blocks are allocated up front. Free blocks are tracked in a bitmap,
//! and each allocation is an RAII [`Block`] that is zeroed and returned to
//! the pool when dropped, so blocks cannot leak or be freed twice.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use thiserror::Error;

const WORD_BITS: usize = 64;

/// Errors produced by [`MemoryPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PoolError {
    /// Block size or block count was zero, or their product overflows.
    #[error("block size and block count must be non-zero and fit in memory")]
    InvalidConfig,
    /// Every block is in use.
    #[error("pool exhausted: all {0} blocks are in use")]
    Exhausted(usize),
}

/// A point-in-time view of pool usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    /// Size of each block in bytes.
    pub block_size: usize,
    /// Number of blocks the pool owns.
    pub total_blocks: usize,
    /// Number of blocks currently handed out.
    pub in_use: usize,
}

/// A thread-safe pool of equally sized, zero-initialised byte blocks.
///
/// Cloning the pool is cheap and yields a handle to the same blocks.
#[derive(Debug, Clone)]
pub struct MemoryPool {
    shared: Arc<Shared>,
}

#[derive(Debug)]
struct Shared {
    block_size: usize,
    total: usize,
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    /// One bit per block, set when in use. Padding bits in the last word are set.
    bitmap: Vec<u64>,
    slots: Vec<Option<Box<[u8]>>>,
    in_use: usize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // Every critical section leaves the state consistent, so a poisoned
        // lock (a panic elsewhere while holding it) is safe to recover.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl MemoryPool {
    /// Creates a pool of `block_count` blocks of `block_size` bytes each.
    ///
    /// # Errors
    ///
    /// Returns [`PoolError::InvalidConfig`] when either argument is zero or
    /// the total size overflows `usize`.
    pub fn new(block_size: usize, block_count: usize) -> Result<Self, PoolError> {
        if block_size == 0 || block_count == 0 || block_size.checked_mul(block_count).is_none() {
            return Err(PoolError::InvalidConfig);
        }
        let mut bitmap = vec![0u64; block_count.div_ceil(WORD_BITS)];
        let tail = block_count % WORD_BITS;
        if let (true, Some(last)) = (tail != 0, bitmap.last_mut()) {
            *last = !0u64 << tail;
        }
        let slots = (0..block_count)
            .map(|_| Some(vec![0u8; block_size].into_boxed_slice()))
            .collect();
        Ok(Self {
            shared: Arc::new(Shared {
                block_size,
                total: block_count,
                state: Mutex::new(State {
                    bitmap,
                    slots,
                    in_use: 0,
                }),
            }),
        })
    }

    /// Takes a free, zeroed block from the pool.
    ///
    /// # Errors
    ///
    /// Returns [`PoolError::Exhausted`] when every block is in use.
    pub fn allocate(&self) -> Result<Block, PoolError> {
        let mut state = self.shared.lock();
        let found = state
            .bitmap
            .iter()
            .enumerate()
            .find(|(_, w)| **w != u64::MAX);
        let Some((word_idx, word)) = found.map(|(i, w)| (i, *w)) else {
            return Err(PoolError::Exhausted(self.shared.total));
        };
        let bit = (0..WORD_BITS).find(|b| word & (1 << b) == 0).unwrap_or(0);
        let index = word_idx * WORD_BITS + bit;
        state.bitmap[word_idx] |= 1 << bit;
        state.in_use += 1;
        let buf = state.slots[index].take();
        Ok(Block {
            index,
            buf,
            pool: Arc::clone(&self.shared),
        })
    }

    /// Current usage.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        PoolStats {
            block_size: self.shared.block_size,
            total_blocks: self.shared.total,
            in_use: self.shared.lock().in_use,
        }
    }
}

/// A block borrowed from a [`MemoryPool`]; returned zeroed on drop.
pub struct Block {
    index: usize,
    buf: Option<Box<[u8]>>,
    pool: Arc<Shared>,
}

impl Block {
    /// The block's slot index within its pool.
    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }
}

impl fmt::Debug for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Block")
            .field("index", &self.index)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl Deref for Block {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.buf.as_deref().unwrap_or_default()
    }
}

impl DerefMut for Block {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.buf.as_deref_mut().unwrap_or_default()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Some(mut buf) = self.buf.take() {
            buf.fill(0);
            let mut state = self.pool.lock();
            state.slots[self.index] = Some(buf);
            state.bitmap[self.index / WORD_BITS] &= !(1 << (self.index % WORD_BITS));
            state.in_use -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_config() {
        assert_eq!(MemoryPool::new(0, 4).unwrap_err(), PoolError::InvalidConfig);
        assert_eq!(MemoryPool::new(4, 0).unwrap_err(), PoolError::InvalidConfig);
        assert_eq!(
            MemoryPool::new(usize::MAX, 2).unwrap_err(),
            PoolError::InvalidConfig
        );
    }

    #[test]
    fn exhausts_and_recycles() {
        let pool = MemoryPool::new(16, 3).unwrap();
        let a = pool.allocate().unwrap();
        let b = pool.allocate().unwrap();
        let c = pool.allocate().unwrap();
        assert_eq!(pool.allocate().unwrap_err(), PoolError::Exhausted(3));
        assert_eq!(pool.stats().in_use, 3);
        let freed = b.index();
        drop(b);
        assert_eq!(pool.allocate().unwrap().index(), freed);
        drop((a, c));
        assert_eq!(pool.stats().in_use, 0);
    }

    #[test]
    fn blocks_are_zeroed_on_return() {
        let pool = MemoryPool::new(8, 1).unwrap();
        let mut block = pool.allocate().unwrap();
        block.copy_from_slice(&[0xAB; 8]);
        drop(block);
        assert!(pool.allocate().unwrap().iter().all(|&b| b == 0));
    }

    #[test]
    fn spans_multiple_bitmap_words() {
        let pool = MemoryPool::new(1, 130).unwrap();
        let blocks: Vec<_> = (0..130).map(|_| pool.allocate().unwrap()).collect();
        let mut indices: Vec<_> = blocks.iter().map(Block::index).collect();
        indices.dedup();
        assert_eq!(indices.len(), 130);
        assert!(pool.allocate().is_err());
    }

    #[test]
    fn concurrent_allocation() {
        let pool = MemoryPool::new(4, 64).unwrap();
        std::thread::scope(|s| {
            for _ in 0..8 {
                let pool = pool.clone();
                s.spawn(move || {
                    for _ in 0..100 {
                        let _blocks: Vec<_> = (0..8).map(|_| pool.allocate().unwrap()).collect();
                    }
                });
            }
        });
        assert_eq!(pool.stats().in_use, 0);
    }
}
