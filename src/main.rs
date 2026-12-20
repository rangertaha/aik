//! `aik` command-line interface.

use std::num::NonZeroUsize;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use aik_hal::{ComputeBackend, CpuBackend, Framebuffer};
use aik_mem::{MemoryPool, PoolError};
use aik_neusym::graph::KnowledgeGraph;
use aik_neusym::intent::Intent;
use aik_neusym::linear::ResourceManager;
use aik_neusym::predicate::PredicateRegistry;
use aik_sched::{Scheduler, SchedulerConfig, TaskClass};
use aik_tensor::Tensor;
use aik_tensor::scalar::{self, Op};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

/// Composable AI kernel runtime.
#[derive(Debug, Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Checked integer arithmetic (errno-style errors).
    Compute {
        /// add, sub, mul or div.
        op: Op,
        /// Left operand.
        #[arg(allow_hyphen_values = true)]
        a: i64,
        /// Right operand.
        #[arg(allow_hyphen_values = true)]
        b: i64,
    },
    /// Benchmark blocked matmul, single- vs multi-threaded.
    Matmul {
        /// Square matrix size.
        #[arg(long, default_value_t = 256)]
        size: usize,
        /// Worker threads (default: available parallelism).
        #[arg(long)]
        threads: Option<NonZeroUsize>,
    },
    /// Parse a natural-language command and run it on a framebuffer.
    Intent {
        /// e.g. "draw a red pixel at (100, 50)".
        text: String,
        /// Framebuffer width.
        #[arg(long, default_value_t = 320)]
        width: usize,
        /// Framebuffer height.
        #[arg(long, default_value_t = 200)]
        height: usize,
    },
    /// Evolve a predicate from feedback (the paper's even-number detector).
    Learn {
        /// Number of training samples.
        #[arg(long, default_value_t = 60)]
        samples: i64,
    },
    /// Run inference tasks through the scheduler, memory pool and resource manager.
    Pipeline {
        /// Number of inference tasks.
        #[arg(long, default_value_t = 16)]
        tasks: usize,
        /// Square matrix size per task.
        #[arg(long, default_value_t = 96)]
        size: usize,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Compute { op, a, b } => compute(op, a, b),
        Command::Matmul { size, threads } => matmul(size, threads),
        Command::Intent {
            text,
            width,
            height,
        } => intent(&text, width, height),
        Command::Learn { samples } => learn(samples),
        Command::Pipeline { tasks, size } => pipeline(tasks, size),
    }
}

fn compute(op: Op, a: i64, b: i64) -> Result<()> {
    match scalar::compute(op, a, b) {
        Ok(v) => {
            println!("{v}");
            Ok(())
        }
        Err(e) => Err(anyhow::anyhow!("{op} {a} {b}: {e} (errno {})", e.errno())),
    }
}

#[expect(clippy::cast_precision_loss, reason = "deterministic sample data")]
fn sample_matrix(size: usize, seed: usize) -> Result<Tensor> {
    Ok(Tensor::from_fn(vec![size, size], |i| {
        ((i * 31 + seed) % 17) as f32 / 17.0
    })?)
}

fn matmul(size: usize, threads: Option<NonZeroUsize>) -> Result<()> {
    let backend = threads.map_or_else(CpuBackend::with_available_parallelism, CpuBackend::new);
    let a = sample_matrix(size, 1)?;
    let b = sample_matrix(size, 2)?;

    let start = Instant::now();
    let single = a.matmul(&b)?;
    let t1 = start.elapsed();
    let start = Instant::now();
    let multi = backend.matmul(&a, &b)?;
    let tn = start.elapsed();

    let diff = single
        .max_abs_diff(&multi)
        .context("result shapes differ")?;
    println!("matmul {size}x{size}");
    println!("  1 thread:   {t1:?}");
    println!(
        "  {} threads: {tn:?} ({:.2}x)",
        backend.threads(),
        speedup(t1, tn)
    );
    println!("  max |diff|: {diff}");
    Ok(())
}

fn speedup(base: Duration, other: Duration) -> f64 {
    base.as_secs_f64() / other.as_secs_f64().max(f64::MIN_POSITIVE)
}

fn intent(text: &str, width: usize, height: usize) -> Result<()> {
    let intent = Intent::parse(text)?;
    let mut fb = Framebuffer::new(width, height)?;
    intent.execute(&mut fb)?;
    println!("intent: {intent}");
    println!(
        "framebuffer {width}x{height}: {} lit pixel(s)",
        fb.lit_pixels()
    );
    Ok(())
}

fn learn(samples: i64) -> Result<()> {
    const NAME: &str = "EvenNumberDetector";
    let mut reg = PredicateRegistry::<i64>::new();
    // Start from a plausible but wrong hypothesis.
    reg.register(NAME, |x| x % 4 == 0)?;

    for x in 1..=samples {
        let verdict = reg.evaluate(NAME, &x).context("predicate missing")?;
        reg.feedback(NAME, verdict == (x % 2 == 0))?;
        let belief = reg.get(NAME).context("predicate missing")?.belief();
        if belief.observations() >= 10 && belief.confidence() < 0.7 {
            println!(
                "x={x:>3}: confidence {:.3} below 0.70, evolving rule to x % 2 == 0",
                belief.confidence()
            );
            reg.evolve(NAME, |x| x % 2 == 0)?;
        } else if x % 10 == 0 {
            println!("x={x:>3}: confidence {:.3}", belief.confidence());
        }
    }
    let p = reg.get(NAME).context("predicate missing")?;
    println!(
        "final: generation {}, confidence {:.3} over {} observations",
        p.generation(),
        p.belief().confidence(),
        p.belief().observations()
    );
    Ok(())
}

fn pipeline(tasks: usize, size: usize) -> Result<()> {
    use std::cell::RefCell;
    use std::rc::Rc;

    let backend = CpuBackend::with_available_parallelism();
    let block_size = size
        .checked_mul(size)
        .and_then(|n| n.checked_mul(4))
        .ok_or(PoolError::InvalidConfig)?;
    let pool = MemoryPool::new(block_size, 4)?;
    let resources = ResourceManager::new(8);
    let graph = Rc::new(RefCell::new(KnowledgeGraph::new()));
    let errors = Rc::new(RefCell::new(Vec::<String>::new()));
    let weights = Rc::new(sample_matrix(size, 7)?);
    let mut sched = Scheduler::new(SchedulerConfig::default());

    sched.submit(TaskClass::Realtime, "sensor-poll", || {});
    for i in 0..tasks {
        let (pool, resources, graph, errors, weights) = (
            pool.clone(),
            resources.clone(),
            Rc::clone(&graph),
            Rc::clone(&errors),
            Rc::clone(&weights),
        );
        sched.submit(TaskClass::Ml, format!("infer-{i}"), move || {
            let result = (|| -> Result<f32> {
                let _lease = resources.acquire(2)?;
                let _scratch = pool.allocate()?;
                let input = sample_matrix(size, i)?;
                let out = backend.matmul(&input, &weights)?;
                Ok(out.data().iter().sum::<f32>())
            })();
            match result {
                Ok(score) => {
                    let label = if score > 0.0 { "positive" } else { "negative" };
                    let _ = graph.borrow_mut().reinforce("input", label, true, 0.2);
                }
                Err(e) => errors.borrow_mut().push(format!("infer-{i}: {e}")),
            }
        });
        if i % 4 == 0 {
            sched.submit(TaskClass::Normal, format!("log-{i}"), || {});
        }
    }

    let done = sched.run_to_completion();
    let ml: Vec<_> = done.iter().filter(|c| c.class == TaskClass::Ml).collect();
    let ml_time: Duration = ml.iter().map(|c| c.elapsed).sum();
    println!(
        "ran {} tasks ({} ML, total ML time {ml_time:?})",
        done.len(),
        ml.len()
    );
    println!("pool after run: {:?}", pool.stats());
    println!(
        "resources free: {}/{}",
        resources.available(),
        resources.capacity()
    );
    for (to, w) in graph.borrow().neighbors("input") {
        println!("knowledge: input -> {to} ({w:.3})");
    }
    let errors = errors.borrow();
    anyhow::ensure!(
        errors.is_empty(),
        "{} task(s) failed: {}",
        errors.len(),
        errors.join("; ")
    );
    Ok(())
}
