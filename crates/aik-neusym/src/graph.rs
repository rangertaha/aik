//! Weighted knowledge graph.
//!
//! Edges are directed and carry a strength in `[0, 1]`. Strengths move
//! towards observed outcomes with [`KnowledgeGraph::reinforce`], and
//! [`KnowledgeGraph::strongest_path`] finds the chain of facts whose
//! product of strengths is largest.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use thiserror::Error;

/// Errors produced by [`KnowledgeGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum GraphError {
    /// A weight or rate was NaN, infinite or outside `[0, 1]`.
    #[error("{0} must be a finite value in [0, 1]")]
    OutOfRange(f64),
}

/// Initial strength of an edge created by [`KnowledgeGraph::reinforce`].
pub const PRIOR_STRENGTH: f64 = 0.5;

/// A directed graph of named concepts with weighted relations.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KnowledgeGraph {
    edges: BTreeMap<String, BTreeMap<String, f64>>,
}

fn check_unit(v: f64) -> Result<f64, GraphError> {
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(GraphError::OutOfRange(v))
    }
}

impl KnowledgeGraph {
    /// An empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the strength of `from -> to`, creating the edge if needed.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::OutOfRange`] unless `weight` is in `[0, 1]`.
    pub fn relate(&mut self, from: &str, to: &str, weight: f64) -> Result<(), GraphError> {
        let weight = check_unit(weight)?;
        self.edges
            .entry(from.to_owned())
            .or_default()
            .insert(to.to_owned(), weight);
        Ok(())
    }

    /// Strength of `from -> to`, if the edge exists.
    #[must_use]
    pub fn weight(&self, from: &str, to: &str) -> Option<f64> {
        self.edges.get(from)?.get(to).copied()
    }

    /// Moves the strength of `from -> to` towards 1 (`confirmed`) or 0 by `rate`,
    /// creating the edge at [`PRIOR_STRENGTH`] if needed. Returns the new strength.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::OutOfRange`] unless `rate` is in `[0, 1]`.
    pub fn reinforce(
        &mut self,
        from: &str,
        to: &str,
        confirmed: bool,
        rate: f64,
    ) -> Result<f64, GraphError> {
        let rate = check_unit(rate)?;
        let target = if confirmed { 1.0 } else { 0.0 };
        let w = self
            .edges
            .entry(from.to_owned())
            .or_default()
            .entry(to.to_owned())
            .or_insert(PRIOR_STRENGTH);
        *w += rate * (target - *w);
        Ok(*w)
    }

    /// Outgoing edges of `from`, strongest first.
    #[must_use]
    pub fn neighbors(&self, from: &str) -> Vec<(&str, f64)> {
        let mut out: Vec<_> = self
            .edges
            .get(from)
            .map(|m| m.iter().map(|(k, &w)| (k.as_str(), w)).collect())
            .unwrap_or_default();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        out
    }

    /// Number of distinct concepts.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.edges
            .iter()
            .flat_map(|(k, m)| std::iter::once(k).chain(m.keys()))
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// Number of relations.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.values().map(BTreeMap::len).sum()
    }

    /// The path from `from` to `to` maximising the product of edge strengths,
    /// with that product. Zero-strength edges are never used.
    #[must_use]
    pub fn strongest_path(&self, from: &str, to: &str) -> Option<(Vec<String>, f64)> {
        // Dijkstra on cost = -ln(weight): maximising a product of weights in
        // (0, 1] is minimising the sum of their negative logs.
        let mut cost: HashMap<&str, f64> = HashMap::from([(from, 0.0)]);
        let mut prev: HashMap<&str, &str> = HashMap::new();
        let mut done: BTreeSet<&str> = BTreeSet::new();

        while let Some((node, node_cost)) = cost
            .iter()
            .filter(|(n, _)| !done.contains(*n))
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&n, &c)| (n, c))
        {
            if node == to {
                let mut path = vec![to.to_owned()];
                let mut cur = to;
                while let Some(&p) = prev.get(cur) {
                    path.push(p.to_owned());
                    cur = p;
                }
                path.reverse();
                return Some((path, (-node_cost).exp()));
            }
            done.insert(node);
            for (next, &w) in self.edges.get(node).into_iter().flatten() {
                if w <= 0.0 || done.contains(next.as_str()) {
                    continue;
                }
                let c = node_cost - w.ln();
                if cost.get(next.as_str()).is_none_or(|&old| c < old) {
                    cost.insert(next, c);
                    prev.insert(next, node);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relate_validates() {
        let mut g = KnowledgeGraph::new();
        assert!(g.relate("a", "b", 1.5).is_err());
        assert!(g.relate("a", "b", f64::NAN).is_err());
        g.relate("a", "b", 0.3).unwrap();
        assert_eq!(g.weight("a", "b"), Some(0.3));
        assert_eq!(g.weight("b", "a"), None);
        assert_eq!((g.node_count(), g.edge_count()), (2, 1));
    }

    #[test]
    fn reinforcement_converges() {
        let mut g = KnowledgeGraph::new();
        let mut w = 0.0;
        for _ in 0..20 {
            w = g.reinforce("smoke", "fire", true, 0.3).unwrap();
        }
        assert!(w > 0.99);
        let w2 = g.reinforce("smoke", "fire", false, 0.5).unwrap();
        assert!(w2 < w);
        assert!(g.reinforce("a", "b", true, -0.1).is_err());
    }

    #[test]
    fn neighbors_sorted() {
        let mut g = KnowledgeGraph::new();
        g.relate("x", "a", 0.2).unwrap();
        g.relate("x", "b", 0.9).unwrap();
        assert_eq!(g.neighbors("x"), [("b", 0.9), ("a", 0.2)]);
        assert!(g.neighbors("nope").is_empty());
    }

    #[test]
    fn strongest_path_prefers_product() {
        let mut g = KnowledgeGraph::new();
        g.relate("person", "help", 0.4).unwrap(); // direct but weak
        g.relate("person", "speaking", 0.9).unwrap();
        g.relate("speaking", "help", 0.8).unwrap(); // 0.72 via speaking
        g.relate("person", "dead_end", 1.0).unwrap();
        g.relate("x", "zero", 0.0).unwrap();
        let (path, strength) = g.strongest_path("person", "help").unwrap();
        assert_eq!(path, ["person", "speaking", "help"]);
        assert!((strength - 0.72).abs() < 1e-9);
        assert_eq!(g.strongest_path("help", "person"), None);
        assert_eq!(g.strongest_path("x", "zero"), None);
        assert_eq!(g.strongest_path("x", "x").unwrap().0, ["x"]);
    }
}
