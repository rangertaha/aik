//! Property tests for the reasoning engine.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use aik_hal::Color;
use aik_neusym::category::{Morphism, agree_on};
use aik_neusym::embedding::Embedding;
use aik_neusym::graph::KnowledgeGraph;
use aik_neusym::intent::Intent;
use aik_neusym::linear::{LinearResource, ResourceManager};
use aik_neusym::predicate::Belief;
use proptest::prelude::*;

#[derive(Debug, Clone)]
enum LeaseOp {
    Acquire(u64),
    Split(usize, u64),
    Merge(usize, usize),
    Drop(usize),
}

fn lease_op() -> impl Strategy<Value = LeaseOp> {
    prop_oneof![
        (0u64..20).prop_map(LeaseOp::Acquire),
        (any::<usize>(), 0u64..20).prop_map(|(i, n)| LeaseOp::Split(i, n)),
        (any::<usize>(), any::<usize>()).prop_map(|(i, j)| LeaseOp::Merge(i, j)),
        any::<usize>().prop_map(LeaseOp::Drop),
    ]
}

/// A random affine `i64 -> i64` map with small coefficients.
fn affine() -> impl Strategy<Value = (i64, i64)> {
    (-5i64..=5, -100i64..=100)
}

fn morphism((m, c): (i64, i64)) -> Morphism<i64, i64> {
    Morphism::new(move |x: i64| x.wrapping_mul(m).wrapping_add(c))
}

proptest! {
    /// Units are conserved through any sequence of lease operations.
    #[test]
    fn leases_conserve_units(capacity in 0u64..50, ops in prop::collection::vec(lease_op(), 0..100)) {
        let mgr = ResourceManager::new(capacity);
        let mut leases: Vec<LinearResource> = Vec::new();
        for op in ops {
            match op {
                LeaseOp::Acquire(n) => {
                    let free = mgr.available();
                    match mgr.acquire(n) {
                        Ok(l) => { prop_assert!(n > 0 && n <= free); leases.push(l); }
                        Err(_) => prop_assert!(n == 0 || n > free),
                    }
                }
                LeaseOp::Split(i, n) if !leases.is_empty() => {
                    let l = leases.swap_remove(i % leases.len());
                    let units = l.units();
                    match l.split(n) {
                        Ok((a, b)) => {
                            prop_assert_eq!((a.units(), b.units()), (n, units - n));
                            leases.push(a);
                            leases.push(b);
                        }
                        Err(l) => { prop_assert_eq!(l.units(), units); leases.push(l); }
                    }
                }
                LeaseOp::Merge(i, j) if leases.len() >= 2 => {
                    let a = leases.swap_remove(i % leases.len());
                    let b = leases.swap_remove(j % leases.len());
                    let total = a.units() + b.units();
                    let merged = a.merge(b).map_err(|_| "same manager must merge");
                    prop_assert_eq!(merged.as_ref().map(LinearResource::units), Ok(total));
                    leases.extend(merged);
                }
                LeaseOp::Drop(i) if !leases.is_empty() => { drop(leases.swap_remove(i % leases.len())); }
                _ => {}
            }
            let held: u64 = leases.iter().map(LinearResource::units).sum();
            prop_assert_eq!(held + mgr.available(), capacity);
        }
        drop(leases);
        prop_assert_eq!(mgr.available(), capacity);
    }

    #[test]
    fn category_laws(f in affine(), g in affine(), h in affine(), xs in prop::collection::vec(any::<i32>(), 1..20)) {
        let xs: Vec<i64> = xs.into_iter().map(i64::from).collect();
        prop_assert!(agree_on(&Morphism::identity().then(morphism(f)), &morphism(f), xs.clone()));
        prop_assert!(agree_on(&morphism(f).then(Morphism::identity()), &morphism(f), xs.clone()));
        let left = morphism(f).then(morphism(g)).then(morphism(h));
        let right = morphism(f).then(morphism(g).then(morphism(h)));
        prop_assert!(agree_on(&left, &right, xs));
    }

    #[test]
    fn belief_stays_in_open_unit_interval(outcomes in prop::collection::vec(any::<bool>(), 0..500)) {
        let mut b = Belief::new();
        for &o in &outcomes { b.observe(o); }
        let c = b.confidence();
        prop_assert!(c > 0.0 && c < 1.0);
        prop_assert_eq!(b.observations(), outcomes.len() as u64);
        let successes = f64::from(u32::try_from(outcomes.iter().filter(|&&o| o).count()).unwrap());
        let total = f64::from(u32::try_from(outcomes.len()).unwrap());
        prop_assert!((c - (successes + 1.0) / (total + 2.0)).abs() < 1e-12);
    }

    #[test]
    fn reinforcement_stays_in_unit_interval(
        steps in prop::collection::vec((any::<bool>(), 0.0f64..=1.0), 1..200)
    ) {
        let mut g = KnowledgeGraph::new();
        for (confirmed, rate) in steps {
            let w = g.reinforce("a", "b", confirmed, rate).unwrap();
            prop_assert!((0.0..=1.0).contains(&w));
        }
    }

    /// The strongest path's strength equals the product of its edges and is
    /// at least the strength of any direct edge.
    #[test]
    fn strongest_path_is_consistent(edges in prop::collection::vec((0u8..6, 0u8..6, 0.01f64..=1.0), 0..30)) {
        let mut g = KnowledgeGraph::new();
        for (a, b, w) in &edges {
            g.relate(&a.to_string(), &b.to_string(), *w).unwrap();
        }
        for from in 0u8..6 {
            for to in 0u8..6 {
                let (from, to) = (from.to_string(), to.to_string());
                if let Some((path, strength)) = g.strongest_path(&from, &to) {
                    prop_assert_eq!(path.first(), Some(&from));
                    prop_assert_eq!(path.last(), Some(&to));
                    let product: f64 = path.windows(2).map(|p| g.weight(&p[0], &p[1]).unwrap()).product();
                    prop_assert!((product - strength).abs() < 1e-9);
                    if let Some(direct) = g.weight(&from, &to) {
                        prop_assert!(strength + 1e-9 >= direct);
                    }
                } else {
                    prop_assert!(g.weight(&from, &to).is_none());
                }
            }
        }
    }

    #[test]
    fn cosine_is_bounded_and_symmetric(
        (a, b) in (1usize..16).prop_flat_map(|d| (
            prop::collection::vec(-100.0f32..100.0, d),
            prop::collection::vec(-100.0f32..100.0, d),
        ))
    ) {
        let (ea, eb) = (Embedding::new(a), Embedding::new(b));
        let ab = ea.cosine_similarity(&eb);
        prop_assert_eq!(ab, eb.cosine_similarity(&ea));
        if let Some(s) = ab { prop_assert!((-1.0..=1.0).contains(&s)); }
    }

    #[test]
    fn draw_intent_round_trips(x in 0usize..100_000, y in 0usize..100_000, ci in 0usize..8) {
        let names = ["black", "white", "red", "green", "blue", "yellow", "cyan", "magenta"];
        let text = format!("draw a {} pixel at ({x}, {y})", names[ci]);
        let color = Color::from_name(names[ci]).unwrap();
        prop_assert_eq!(Intent::parse(&text), Ok(Intent::DrawPixel { x, y, color }));
    }

    /// The parser never panics, whatever the input.
    #[test]
    fn intent_parse_total(text in ".{0,200}") {
        let _ = Intent::parse(&text);
    }
}
