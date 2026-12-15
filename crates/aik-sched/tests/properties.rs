//! Property tests for scheduler ordering and progress guarantees.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::time::Duration;

use aik_sched::{Scheduler, SchedulerConfig, TaskClass};
use proptest::prelude::*;

fn class() -> impl Strategy<Value = TaskClass> {
    prop_oneof![
        Just(TaskClass::Realtime),
        Just(TaskClass::Ml),
        Just(TaskClass::Normal)
    ]
}

proptest! {
    #[test]
    fn every_task_runs_once_in_class_fifo_order(
        classes in prop::collection::vec(class(), 0..200),
        batch in 1usize..10,
        zero_budget in any::<bool>(),
    ) {
        let budget = if zero_budget { Duration::ZERO } else { Duration::from_secs(60) };
        let mut sched = Scheduler::new(SchedulerConfig {
            ml_batch: NonZeroUsize::new(batch).unwrap(),
            ml_budget: budget,
        });
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut ids = Vec::new();
        for (i, &c) in classes.iter().enumerate() {
            let log = Rc::clone(&log);
            ids.push(sched.submit(c, format!("t{i}"), move || log.borrow_mut().push(i)));
        }
        prop_assert_eq!(sched.pending(), classes.len());

        let mut rounds = 0;
        let mut done = Vec::new();
        while !sched.is_idle() {
            let before = sched.pending();
            let round = sched.run_round();
            prop_assert!(!round.is_empty(), "round made no progress");
            prop_assert_eq!(sched.pending(), before - round.len());
            done.extend(round);
            rounds += 1;
            prop_assert!(rounds <= classes.len() + 1, "too many rounds");
        }

        // Each task ran exactly once.
        let mut ran = log.borrow().clone();
        prop_assert_eq!(ran.len(), classes.len());
        ran.sort_unstable();
        prop_assert_eq!(ran, (0..classes.len()).collect::<Vec<_>>());

        // Within a class, submission order is preserved.
        for c in [TaskClass::Realtime, TaskClass::Ml, TaskClass::Normal] {
            let order: Vec<_> = done.iter().filter(|d| d.class == c).map(|d| d.id).collect();
            let mut sorted = order.clone();
            sorted.sort();
            prop_assert_eq!(order, sorted);
        }

        // Completion records match what was submitted.
        let mut done_ids: Vec<_> = done.iter().map(|d| d.id).collect();
        done_ids.sort();
        prop_assert_eq!(done_ids, ids);
    }

    #[test]
    fn realtime_tasks_run_in_first_round(rt in 1usize..20, ml in 0usize..20, normal in 0usize..20) {
        let mut sched = Scheduler::default();
        for _ in 0..ml { sched.submit(TaskClass::Ml, "m", || {}); }
        for _ in 0..normal { sched.submit(TaskClass::Normal, "n", || {}); }
        for _ in 0..rt { sched.submit(TaskClass::Realtime, "r", || {}); }
        let round = sched.run_round();
        prop_assert!(round.iter().take(rt).all(|c| c.class == TaskClass::Realtime));
        prop_assert!(round.iter().skip(rt).all(|c| c.class != TaskClass::Realtime));
    }
}
