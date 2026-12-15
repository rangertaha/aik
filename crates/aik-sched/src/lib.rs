//! ML-aware batch scheduler.
//!
//! Tasks belong to one of three classes. Each round runs every real-time
//! task, then a batch of ML tasks, then normal tasks. When the ML batch of
//! the previous round overran its time budget, the next round skips ML
//! work and drains normal tasks instead, so inference cannot starve the
//! rest of the system.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

/// Scheduling class of a task, highest priority first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskClass {
    /// Latency-critical work, always run first.
    Realtime,
    /// Inference or training work, run in budgeted batches.
    Ml,
    /// Everything else.
    Normal,
}

/// Identifier assigned to a submitted task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TaskId(u64);

/// Scheduler tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum ML tasks run per round.
    pub ml_batch: NonZeroUsize,
    /// ML time per round above which the next round is throttled.
    pub ml_budget: Duration,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            ml_batch: NonZeroUsize::new(8).unwrap_or(NonZeroUsize::MIN),
            ml_budget: Duration::from_millis(10),
        }
    }
}

/// Record of a finished task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completed {
    /// The task's identifier.
    pub id: TaskId,
    /// The task's class.
    pub class: TaskClass,
    /// The task's name.
    pub name: String,
    /// Wall-clock time the task ran for.
    pub elapsed: Duration,
}

struct Task {
    id: TaskId,
    class: TaskClass,
    name: String,
    job: Box<dyn FnOnce()>,
}

impl Task {
    fn run(self) -> Completed {
        let start = Instant::now();
        (self.job)();
        Completed {
            id: self.id,
            class: self.class,
            name: self.name,
            elapsed: start.elapsed(),
        }
    }
}

/// A cooperative, single-threaded scheduler with an ML task class.
pub struct Scheduler {
    config: SchedulerConfig,
    realtime: VecDeque<Task>,
    ml: VecDeque<Task>,
    normal: VecDeque<Task>,
    next_id: u64,
    last_ml_time: Duration,
}

impl fmt::Debug for Scheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scheduler")
            .field("config", &self.config)
            .field("realtime", &self.realtime.len())
            .field("ml", &self.ml.len())
            .field("normal", &self.normal.len())
            .field("last_ml_time", &self.last_ml_time)
            .finish_non_exhaustive()
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl Scheduler {
    /// Creates an empty scheduler.
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            realtime: VecDeque::new(),
            ml: VecDeque::new(),
            normal: VecDeque::new(),
            next_id: 0,
            last_ml_time: Duration::ZERO,
        }
    }

    /// Queues a task and returns its identifier.
    pub fn submit(
        &mut self,
        class: TaskClass,
        name: impl Into<String>,
        job: impl FnOnce() + 'static,
    ) -> TaskId {
        let id = TaskId(self.next_id);
        self.next_id += 1;
        let task = Task {
            id,
            class,
            name: name.into(),
            job: Box::new(job),
        };
        match class {
            TaskClass::Realtime => self.realtime.push_back(task),
            TaskClass::Ml => self.ml.push_back(task),
            TaskClass::Normal => self.normal.push_back(task),
        }
        id
    }

    /// Number of queued tasks.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.realtime.len() + self.ml.len() + self.normal.len()
    }

    /// Whether no tasks are queued.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.pending() == 0
    }

    /// Whether the next round will skip ML work (when normal work is waiting).
    #[must_use]
    pub fn is_ml_throttled(&self) -> bool {
        self.last_ml_time > self.config.ml_budget
    }

    /// Runs one scheduling round and returns the tasks it completed, in order.
    pub fn run_round(&mut self) -> Vec<Completed> {
        let throttled = self.is_ml_throttled();
        let mut done: Vec<Completed> = self.realtime.drain(..).map(Task::run).collect();

        let mut ml_time = Duration::ZERO;
        if !throttled || self.normal.is_empty() {
            for _ in 0..self.config.ml_batch.get() {
                let Some(task) = self.ml.pop_front() else {
                    break;
                };
                let completed = task.run();
                ml_time += completed.elapsed;
                done.push(completed);
            }
        }

        let normal_quota = if throttled || self.ml.is_empty() {
            self.normal.len()
        } else {
            1
        };
        done.extend(
            self.normal
                .drain(..normal_quota.min(self.normal.len()))
                .map(Task::run),
        );

        self.last_ml_time = ml_time;
        done
    }

    /// Runs rounds until the queues are empty.
    pub fn run_to_completion(&mut self) -> Vec<Completed> {
        let mut done = Vec::new();
        while !self.is_idle() {
            done.extend(self.run_round());
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::thread;

    use super::*;

    type Log = Rc<RefCell<Vec<&'static str>>>;

    fn recorder() -> (Log, impl Fn(&'static str) -> Box<dyn FnOnce()>) {
        let log = Rc::new(RefCell::new(Vec::new()));
        let l = Rc::clone(&log);
        (log, move |name| {
            let l = Rc::clone(&l);
            Box::new(move || l.borrow_mut().push(name))
        })
    }

    #[test]
    fn realtime_runs_first_and_ml_is_batched() {
        let (log, job) = recorder();
        let config = SchedulerConfig {
            ml_batch: NonZeroUsize::new(2).unwrap(),
            ml_budget: Duration::from_secs(10),
        };
        let mut s = Scheduler::new(config);
        s.submit(TaskClass::Normal, "n1", job("n1"));
        s.submit(TaskClass::Ml, "m1", job("m1"));
        s.submit(TaskClass::Ml, "m2", job("m2"));
        s.submit(TaskClass::Ml, "m3", job("m3"));
        s.submit(TaskClass::Realtime, "r1", job("r1"));
        assert_eq!(s.pending(), 5);

        let round = s.run_round();
        assert_eq!(round.len(), 4);
        assert_eq!(*log.borrow(), ["r1", "m1", "m2", "n1"]);
        s.run_to_completion();
        assert_eq!(*log.borrow(), ["r1", "m1", "m2", "n1", "m3"]);
        assert!(s.is_idle());
    }

    #[test]
    fn overrunning_ml_is_throttled() {
        let (log, job) = recorder();
        let config = SchedulerConfig {
            ml_batch: NonZeroUsize::MIN,
            ml_budget: Duration::ZERO,
        };
        let mut s = Scheduler::new(config);
        s.submit(TaskClass::Ml, "slow", || {
            thread::sleep(Duration::from_millis(1));
        });
        s.submit(TaskClass::Ml, "m2", job("m2"));
        s.submit(TaskClass::Normal, "n1", job("n1"));
        s.submit(TaskClass::Normal, "n2", job("n2"));

        s.run_round(); // slow + n1
        assert!(s.is_ml_throttled());
        s.run_round(); // throttled: n2 only
        assert_eq!(*log.borrow(), ["n1", "n2"]);
        s.run_round(); // normal queue empty: ML resumes
        assert_eq!(*log.borrow(), ["n1", "n2", "m2"]);
        assert!(s.is_idle());
    }

    #[test]
    fn throttling_does_not_stall_ml_only_queue() {
        let config = SchedulerConfig {
            ml_batch: NonZeroUsize::MIN,
            ml_budget: Duration::ZERO,
        };
        let mut s = Scheduler::new(config);
        for _ in 0..3 {
            s.submit(TaskClass::Ml, "slow", || {
                thread::sleep(Duration::from_millis(1));
            });
        }
        assert_eq!(s.run_to_completion().len(), 3);
    }

    #[test]
    fn ids_are_unique() {
        let mut s = Scheduler::default();
        let a = s.submit(TaskClass::Normal, "a", || {});
        let b = s.submit(TaskClass::Ml, "b", || {});
        assert_ne!(a, b);
    }
}
