//! End-to-end scenarios across all crates, through their public APIs only.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::Arc;
use std::thread;

use aik_hal::{Color, ComputeBackend, CpuBackend, Framebuffer, HalError};
use aik_mem::{MemoryPool, PoolError};
use aik_neusym::category::Morphism;
use aik_neusym::graph::KnowledgeGraph;
use aik_neusym::intent::{Intent, IntentError};
use aik_neusym::linear::{ResourceError, ResourceManager};
use aik_neusym::predicate::PredicateRegistry;
use aik_sched::{Scheduler, SchedulerConfig, TaskClass};
use aik_tensor::Tensor;

fn matrix(rows: usize, cols: usize, seed: usize) -> Tensor {
    Tensor::from_fn(vec![rows, cols], |i| {
        f32::from(u8::try_from((i * 7 + seed) % 13).unwrap()) - 6.0
    })
    .unwrap()
}

/// Inference tasks run through the scheduler, each holding a resource lease
/// and a pool block while it computes. Results must equal a direct
/// computation, and every resource must come back.
#[test]
fn scheduled_inference_matches_direct_and_releases_resources() {
    let backend = CpuBackend::new(NonZeroUsize::new(3).unwrap());
    let pool = MemoryPool::new(64 * 64 * 4, 2).unwrap();
    let resources = ResourceManager::new(4);
    let weights = Rc::new(matrix(64, 32, 1));
    let outputs = Rc::new(RefCell::new(Vec::new()));
    let mut sched = Scheduler::new(SchedulerConfig::default());

    for i in 0..12 {
        let (pool, resources, weights, outputs) = (
            pool.clone(),
            resources.clone(),
            Rc::clone(&weights),
            Rc::clone(&outputs),
        );
        sched.submit(TaskClass::Ml, format!("infer-{i}"), move || {
            let lease = resources.acquire(2).unwrap();
            let mut scratch = pool.allocate().unwrap();
            let input = matrix(64, 64, i);
            let out = backend.matmul(&input, &weights).unwrap();
            // Stage the result in pool memory, as a device buffer would be.
            for (dst, v) in scratch.chunks_exact_mut(4).zip(out.data()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            outputs.borrow_mut().push((i, out));
            drop((lease, scratch));
        });
    }
    sched.submit(TaskClass::Realtime, "watchdog", || {});

    let done = sched.run_to_completion();
    assert_eq!(done.len(), 13);
    assert_eq!(done[0].class, TaskClass::Realtime);
    assert_eq!(pool.stats().in_use, 0);
    assert_eq!(resources.available(), 4);

    for (i, out) in outputs.borrow().iter() {
        let direct = matrix(64, 64, *i).matmul(&weights).unwrap();
        assert_eq!(out, &direct, "task {i}");
    }
}

/// Many threads contend for a small pool and a small resource budget.
/// Failures must be clean errors, and nothing may leak.
#[test]
fn concurrent_contention_is_safe() {
    let pool = MemoryPool::new(16, 3).unwrap();
    let resources = ResourceManager::new(5);
    let backend = Arc::new(CpuBackend::new(NonZeroUsize::MIN));
    let a = Arc::new(matrix(8, 8, 3));

    let (ok, busy) = thread::scope(|s| {
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let (pool, resources, backend, a) = (
                    pool.clone(),
                    resources.clone(),
                    Arc::clone(&backend),
                    Arc::clone(&a),
                );
                s.spawn(move || {
                    let mut ok = 0;
                    let mut busy = 0;
                    for _ in 0..200 {
                        match (resources.acquire(2), pool.allocate()) {
                            (Ok(_lease), Ok(_block)) => {
                                backend.matmul(&a, &a).unwrap();
                                ok += 1;
                            }
                            (Err(ResourceError::Insufficient { .. }), _)
                            | (_, Err(PoolError::Exhausted(3))) => busy += 1,
                            (Err(e), _) => panic!("unexpected {e}"),
                            (_, Err(e)) => panic!("unexpected {e}"),
                        }
                    }
                    (ok, busy)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    });

    assert_eq!(ok + busy, 16 * 200);
    assert!(ok > 0);
    assert_eq!(pool.stats().in_use, 0);
    assert_eq!(resources.available(), 5);
}

/// A script of natural-language commands drives the framebuffer.
#[test]
fn intent_script_renders_expected_frame() {
    let mut fb = Framebuffer::new(16, 8).unwrap();
    let script = [
        "wipe the screen blue",
        "draw a red pixel at (0, 0)",
        "plot a green point at 15, 7",
        "put a yellow dot at (8 4)",
        "draw pixel at 3 3",
    ];
    for line in script {
        Intent::parse(line).unwrap().execute(&mut fb).unwrap();
    }
    assert_eq!(fb.pixel(0, 0), Some(Color::RED));
    assert_eq!(fb.pixel(15, 7), Some(Color::GREEN));
    assert_eq!(fb.pixel(8, 4), Some(Color::YELLOW));
    assert_eq!(fb.pixel(3, 3), Some(Color::WHITE));
    assert_eq!(fb.pixel(1, 1), Some(Color::BLUE));
    assert_eq!(fb.lit_pixels(), 16 * 8);

    let before = fb.clone();
    let err = Intent::parse("draw a pixel at (16, 0)")
        .unwrap()
        .execute(&mut fb)
        .unwrap_err();
    assert!(matches!(err, HalError::OutOfBounds { x: 16, y: 0, .. }));
    assert_eq!(fb, before, "a failed intent must not change the frame");
    assert_eq!(
        Intent::parse("order pizza"),
        Err(IntentError::Unrecognized("order pizza".into()))
    );
}

/// Predicates learn from feedback and their verdicts feed the knowledge
/// graph, which then answers multi-hop queries.
#[test]
fn learning_loop_updates_predicates_and_graph() {
    let mut reg = PredicateRegistry::<i64>::new();
    reg.register("even", |x| x % 4 == 0).unwrap();
    let mut graph = KnowledgeGraph::new();

    for x in 1..=200 {
        let verdict = reg.evaluate("even", &x).unwrap();
        let correct = verdict == (x % 2 == 0);
        reg.feedback("even", correct).unwrap();
        graph
            .reinforce("detector", "reliable", correct, 0.05)
            .unwrap();
        let belief = reg.get("even").unwrap().belief();
        if belief.observations() >= 10 && belief.confidence() < 0.7 {
            reg.evolve("even", |x| x % 2 == 0).unwrap();
        }
    }

    let p = reg.get("even").unwrap();
    assert_eq!(p.generation(), 1);
    assert!(p.belief().confidence() > 0.99);
    assert!(graph.weight("detector", "reliable").unwrap() > 0.99);

    graph.relate("reliable", "deploy", 0.9).unwrap();
    graph.relate("detector", "deploy", 0.5).unwrap();
    let (path, strength) = graph.strongest_path("detector", "deploy").unwrap();
    assert_eq!(path, ["detector", "reliable", "deploy"]);
    assert!(strength > 0.89);
}

/// A two-layer network forward pass assembled from morphisms over tensors.
#[test]
fn morphism_pipeline_runs_a_network() {
    let backend = Arc::new(CpuBackend::new(NonZeroUsize::new(2).unwrap()));
    let w1 = matrix(6, 5, 1);
    let w2 = matrix(5, 3, 2);
    let relu = |t: Tensor| {
        let shape = t.shape().to_vec();
        Tensor::new(
            shape,
            t.into_data().into_iter().map(|v| v.max(0.0)).collect(),
        )
        .unwrap()
    };
    let layer =
        |w: Tensor, b: Arc<CpuBackend>| Morphism::new(move |x: Tensor| b.matmul(&x, &w).unwrap());

    let net = layer(w1.clone(), Arc::clone(&backend))
        .then(Morphism::new(relu))
        .then(layer(w2.clone(), Arc::clone(&backend)));

    let x = matrix(4, 6, 9);
    let expected = relu(x.matmul(&w1).unwrap()).matmul(&w2).unwrap();
    assert_eq!(net.apply(x), expected);

    // Parallel composition: two inputs through two networks at once.
    let pair = Morphism::new(relu).tensor(Morphism::new(|t: Tensor| t.shape().to_vec()));
    let (r, shape) = pair.apply((matrix(2, 2, 0), matrix(3, 7, 0)));
    assert!(r.data().iter().all(|&v| v >= 0.0));
    assert_eq!(shape, [3, 7]);
}

/// Throttling interleaves normal work with slow ML work.
#[test]
fn slow_ml_does_not_starve_normal_work() {
    let mut sched = Scheduler::new(SchedulerConfig {
        ml_batch: NonZeroUsize::new(4).unwrap(),
        ml_budget: std::time::Duration::from_micros(500),
    });
    for i in 0..8 {
        sched.submit(TaskClass::Ml, format!("ml-{i}"), || {
            thread::sleep(std::time::Duration::from_millis(1));
        });
    }
    for i in 0..8 {
        sched.submit(TaskClass::Normal, format!("n-{i}"), || {});
    }
    let done = sched.run_to_completion();
    // All normal work finishes before the ML queue drains.
    let last_normal = done
        .iter()
        .rposition(|c| c.class == TaskClass::Normal)
        .unwrap();
    let last_ml = done.iter().rposition(|c| c.class == TaskClass::Ml).unwrap();
    assert!(
        last_normal < last_ml,
        "{:?}",
        done.iter().map(|c| &c.name).collect::<Vec<_>>()
    );
}
