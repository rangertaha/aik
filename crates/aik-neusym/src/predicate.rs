//! Predicates with Bayesian confidence.
//!
//! A [`Predicate`] is a named rule `T -> bool`. Every time its verdict is
//! checked against ground truth the outcome updates a Beta–Bernoulli
//! [`Belief`]; a rule whose confidence drops can be replaced in place with
//! [`PredicateRegistry::evolve`].

use std::collections::BTreeMap;
use std::fmt;

use thiserror::Error;

/// Errors produced by [`PredicateRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RegistryError {
    /// A predicate with this name already exists.
    #[error("predicate {0:?} is already registered")]
    Duplicate(String),
    /// No predicate has this name.
    #[error("no predicate named {0:?}")]
    NotFound(String),
}

/// Beta-distributed belief that a rule is correct, starting from a uniform prior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Belief {
    successes: u64,
    failures: u64,
}

impl Default for Belief {
    fn default() -> Self {
        Self::new()
    }
}

impl Belief {
    /// A uniform `Beta(1, 1)` prior.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            successes: 0,
            failures: 0,
        }
    }

    /// Records one outcome.
    pub fn observe(&mut self, correct: bool) {
        if correct {
            self.successes += 1;
        } else {
            self.failures += 1;
        }
    }

    /// Posterior mean probability that the rule is correct.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "counts far below 2^52")]
    pub fn confidence(&self) -> f64 {
        (self.successes as f64 + 1.0) / ((self.successes + self.failures) as f64 + 2.0)
    }

    /// Number of outcomes recorded.
    #[must_use]
    pub fn observations(&self) -> u64 {
        self.successes + self.failures
    }
}

type Rule<T> = Box<dyn Fn(&T) -> bool + Send + Sync>;

/// A named rule and the belief in it.
pub struct Predicate<T> {
    rule: Rule<T>,
    belief: Belief,
    generation: u32,
}

impl<T> fmt::Debug for Predicate<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Predicate")
            .field("belief", &self.belief)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl<T> Predicate<T> {
    /// The current belief.
    #[must_use]
    pub fn belief(&self) -> Belief {
        self.belief
    }

    /// How many times the rule has been replaced.
    #[must_use]
    pub fn generation(&self) -> u32 {
        self.generation
    }
}

/// A set of named predicates over `T`.
pub struct PredicateRegistry<T> {
    predicates: BTreeMap<String, Predicate<T>>,
}

impl<T> fmt::Debug for PredicateRegistry<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(&self.predicates).finish()
    }
}

impl<T> Default for PredicateRegistry<T> {
    fn default() -> Self {
        Self {
            predicates: BTreeMap::new(),
        }
    }
}

impl<T> PredicateRegistry<T> {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a predicate.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::Duplicate`] if the name is taken.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        rule: impl Fn(&T) -> bool + Send + Sync + 'static,
    ) -> Result<(), RegistryError> {
        let name = name.into();
        if self.predicates.contains_key(&name) {
            return Err(RegistryError::Duplicate(name));
        }
        self.predicates.insert(
            name,
            Predicate {
                rule: Box::new(rule),
                belief: Belief::new(),
                generation: 0,
            },
        );
        Ok(())
    }

    /// Evaluates a predicate, or `None` if it does not exist.
    #[must_use]
    pub fn evaluate(&self, name: &str, input: &T) -> Option<bool> {
        self.predicates.get(name).map(|p| (p.rule)(input))
    }

    /// Records whether the predicate's last verdict was correct.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::NotFound`] if the predicate does not exist.
    pub fn feedback(&mut self, name: &str, correct: bool) -> Result<(), RegistryError> {
        self.get_mut(name)?.belief.observe(correct);
        Ok(())
    }

    /// Replaces a predicate's rule and resets its belief.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::NotFound`] if the predicate does not exist.
    pub fn evolve(
        &mut self,
        name: &str,
        rule: impl Fn(&T) -> bool + Send + Sync + 'static,
    ) -> Result<(), RegistryError> {
        let p = self.get_mut(name)?;
        p.rule = Box::new(rule);
        p.belief = Belief::new();
        p.generation += 1;
        Ok(())
    }

    /// Looks up a predicate.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Predicate<T>> {
        self.predicates.get(name)
    }

    /// Predicate names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.predicates.keys().map(String::as_str)
    }

    fn get_mut(&mut self, name: &str) -> Result<&mut Predicate<T>, RegistryError> {
        self.predicates
            .get_mut(name)
            .ok_or_else(|| RegistryError::NotFound(name.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn belief_updates() {
        let mut b = Belief::new();
        assert!((b.confidence() - 0.5).abs() < f64::EPSILON);
        for _ in 0..8 {
            b.observe(true);
        }
        assert!((b.confidence() - 0.9).abs() < 1e-12);
        b.observe(false);
        assert_eq!(b.observations(), 9);
    }

    #[test]
    fn registry_lifecycle() {
        let mut reg = PredicateRegistry::<i64>::new();
        reg.register("even", |x| x % 4 == 0).unwrap();
        assert_eq!(
            reg.register("even", |_| true),
            Err(RegistryError::Duplicate("even".into()))
        );
        assert_eq!(reg.evaluate("even", &2), Some(false));
        assert_eq!(reg.evaluate("odd", &2), None);
        reg.feedback("even", false).unwrap();
        assert!(reg.get("even").unwrap().belief().confidence() < 0.5);

        reg.evolve("even", |x| x % 2 == 0).unwrap();
        assert_eq!(reg.evaluate("even", &2), Some(true));
        let p = reg.get("even").unwrap();
        assert_eq!((p.generation(), p.belief().observations()), (1, 0));
        assert!(reg.feedback("odd", true).is_err());
        assert_eq!(reg.names().collect::<Vec<_>>(), ["even"]);
    }
}
