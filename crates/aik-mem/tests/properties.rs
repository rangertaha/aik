//! Model-based property test: the pool behaves like a simple set of free indices.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use std::collections::{BTreeSet, HashMap};

use aik_mem::{Block, MemoryPool, PoolError};
use proptest::prelude::*;

#[derive(Debug, Clone)]
enum Action {
    Allocate,
    /// Free the n-th live block (modulo the number of live blocks).
    Free(usize),
    /// Write a byte pattern into the n-th live block.
    Write(usize, u8),
}

fn action() -> impl Strategy<Value = Action> {
    prop_oneof![
        3 => Just(Action::Allocate),
        2 => any::<usize>().prop_map(Action::Free),
        1 => (any::<usize>(), 1u8..).prop_map(|(i, b)| Action::Write(i, b)),
    ]
}

proptest! {
    #[test]
    fn pool_matches_model(
        block_size in 1usize..64,
        count in 1usize..150,
        actions in prop::collection::vec(action(), 0..300),
    ) {
        let pool = MemoryPool::new(block_size, count).unwrap();
        let mut live: Vec<Block> = Vec::new();
        let mut written: HashMap<usize, u8> = HashMap::new();

        for act in actions {
            match act {
                Action::Allocate => match pool.allocate() {
                    Ok(block) => {
                        prop_assert!(block.index() < count);
                        prop_assert_eq!(block.len(), block_size);
                        prop_assert!(block.iter().all(|&b| b == 0), "fresh block not zeroed");
                        live.push(block);
                    }
                    Err(PoolError::Exhausted(n)) => {
                        prop_assert_eq!(n, count);
                        prop_assert_eq!(live.len(), count);
                    }
                    Err(e) => prop_assert!(false, "unexpected {e}"),
                },
                Action::Free(i) if !live.is_empty() => {
                    let block = live.swap_remove(i % live.len());
                    written.remove(&block.index());
                }
                Action::Write(i, byte) if !live.is_empty() => {
                    let n = live.len();
                    let block = &mut live[i % n];
                    block.fill(byte);
                    written.insert(block.index(), byte);
                }
                Action::Free(_) | Action::Write(..) => {}
            }

            // Invariants after every step.
            let indices: BTreeSet<_> = live.iter().map(Block::index).collect();
            prop_assert_eq!(indices.len(), live.len(), "two live blocks share a slot");
            prop_assert_eq!(pool.stats().in_use, live.len());
            for block in &live {
                let expected = written.get(&block.index()).copied().unwrap_or(0);
                prop_assert!(block.iter().all(|&b| b == expected), "block contents changed");
            }
        }

        drop(live);
        prop_assert_eq!(pool.stats().in_use, 0);
    }
}
