//! Morphisms and their composition.
//!
//! A [`Morphism<A, B>`] is an arrow from objects of type `A` to objects of
//! type `B`. Morphisms compose sequentially with [`Morphism::then`] and in
//! parallel with [`Morphism::tensor`], which is how pipelines of kernel work
//! are assembled from small, separately tested parts.

use std::fmt;
use std::marker::PhantomData;

type Arrow<A, B> = Box<dyn Fn(A) -> B + Send + Sync>;

/// An arrow `A -> B`.
pub struct Morphism<A, B> {
    f: Arrow<A, B>,
    _types: PhantomData<fn(A) -> B>,
}

impl<A, B> fmt::Debug for Morphism<A, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Morphism<{}, {}>",
            std::any::type_name::<A>(),
            std::any::type_name::<B>()
        )
    }
}

impl<A: 'static, B: 'static> Morphism<A, B> {
    /// Wraps a function as a morphism.
    pub fn new(f: impl Fn(A) -> B + Send + Sync + 'static) -> Self {
        Self {
            f: Box::new(f),
            _types: PhantomData,
        }
    }

    /// Applies the morphism.
    pub fn apply(&self, a: A) -> B {
        (self.f)(a)
    }

    /// Sequential composition: `self` followed by `next` (`next ∘ self`).
    #[must_use]
    pub fn then<C: 'static>(self, next: Morphism<B, C>) -> Morphism<A, C> {
        Morphism::new(move |a| next.apply(self.apply(a)))
    }

    /// Parallel composition: `self ⊗ other` acts on pairs component-wise.
    #[must_use]
    pub fn tensor<C: 'static, D: 'static>(self, other: Morphism<C, D>) -> Morphism<(A, C), (B, D)> {
        Morphism::new(move |(a, c)| (self.apply(a), other.apply(c)))
    }
}

impl<T: 'static> Morphism<T, T> {
    /// The identity morphism on `A`.
    #[must_use]
    pub fn identity() -> Self {
        Self::new(|a| a)
    }
}

/// Whether two morphisms give equal results on every sample.
///
/// This is an extensional check over a finite sample, used to spot
/// redundant pipeline paths. It is evidence of equivalence, not a proof.
pub fn agree_on<A, B, I>(f: &Morphism<A, B>, g: &Morphism<A, B>, samples: I) -> bool
where
    A: Clone + 'static,
    B: PartialEq + 'static,
    I: IntoIterator<Item = A>,
{
    samples
        .into_iter()
        .all(|a| f.apply(a.clone()) == g.apply(a))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inc() -> Morphism<i64, i64> {
        Morphism::new(|x| x + 1)
    }
    fn dbl() -> Morphism<i64, i64> {
        Morphism::new(|x| x * 2)
    }
    fn sq() -> Morphism<i64, i64> {
        Morphism::new(|x| x * x)
    }

    #[test]
    fn identity_laws() {
        let samples = -50..50;
        assert!(agree_on(
            &Morphism::identity().then(inc()),
            &inc(),
            samples.clone()
        ));
        assert!(agree_on(&inc().then(Morphism::identity()), &inc(), samples));
    }

    #[test]
    fn associativity() {
        let left = inc().then(dbl()).then(sq());
        let right = inc().then(dbl().then(sq()));
        assert!(agree_on(&left, &right, -50..50));
    }

    #[test]
    fn tensor_acts_componentwise() {
        let both = inc().tensor(Morphism::new(|s: String| s.len()));
        assert_eq!(both.apply((1, "abc".to_owned())), (2, 3));
    }

    #[test]
    fn detects_disagreement() {
        assert!(!agree_on(&inc().then(dbl()), &dbl().then(inc()), 0..3));
        assert!(format!("{:?}", inc()).contains("i64"));
    }
}
