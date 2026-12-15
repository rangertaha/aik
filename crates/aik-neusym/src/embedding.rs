//! Dense embeddings and similarity.

/// A dense `f32` vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding(Vec<f32>);

impl Embedding {
    /// Wraps a vector.
    #[must_use]
    pub fn new(values: Vec<f32>) -> Self {
        Self(values)
    }

    /// The vector's components.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Number of dimensions.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// Bag-of-words embedding using the hashing trick: each lowercase
    /// alphanumeric token adds 1 to bucket `fnv1a(token) % dim`.
    /// Returns a zero-dimensional embedding when `dim` is zero.
    #[must_use]
    pub fn hashed_bag_of_words(text: &str, dim: usize) -> Self {
        let mut v = vec![0.0; dim];
        if dim == 0 {
            return Self(v);
        }
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
        {
            let h = fnv1a(token.to_lowercase().as_bytes());
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bucket index, truncation is intended"
            )]
            let bucket = h as usize % dim;
            v[bucket] += 1.0;
        }
        Self(v)
    }

    /// Cosine similarity in `[-1, 1]`, or `None` when the dimensions differ
    /// or either vector is all zeros.
    #[must_use]
    pub fn cosine_similarity(&self, other: &Self) -> Option<f32> {
        if self.dim() != other.dim() {
            return None;
        }
        let dot: f32 = self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum();
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let denom = norm(&self.0) * norm(&other.0);
        (denom > 0.0).then(|| (dot / denom).clamp(-1.0, 1.0))
    }
}

/// The candidate most similar to `query`, with its similarity.
#[must_use]
pub fn nearest<'a, L>(query: &Embedding, candidates: &'a [(L, Embedding)]) -> Option<(&'a L, f32)> {
    candidates
        .iter()
        .filter_map(|(label, e)| query.cosine_similarity(e).map(|s| (label, s)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine() {
        let a = Embedding::new(vec![1.0, 0.0]);
        let b = Embedding::new(vec![0.0, 2.0]);
        assert_eq!(a.cosine_similarity(&a), Some(1.0));
        assert_eq!(a.cosine_similarity(&b), Some(0.0));
        assert_eq!(a.cosine_similarity(&Embedding::new(vec![0.0, 0.0])), None);
        assert_eq!(a.cosine_similarity(&Embedding::new(vec![1.0])), None);
    }

    #[test]
    fn hashed_text_is_deterministic_and_case_insensitive() {
        let a = Embedding::hashed_bag_of_words("Draw a PIXEL", 32);
        let b = Embedding::hashed_bag_of_words("draw a pixel", 32);
        assert_eq!(a, b);
        assert!((a.as_slice().iter().sum::<f32>() - 3.0).abs() < f32::EPSILON);
        assert_eq!(Embedding::hashed_bag_of_words("x", 0).dim(), 0);
    }

    #[test]
    fn nearest_picks_best() {
        let cands = [
            (
                "draw",
                Embedding::hashed_bag_of_words("draw paint plot pixel", 64),
            ),
            (
                "clear",
                Embedding::hashed_bag_of_words("clear wipe erase screen", 64),
            ),
        ];
        let q = Embedding::hashed_bag_of_words("please wipe the screen", 64);
        assert_eq!(nearest(&q, &cands).map(|(l, _)| *l), Some("clear"));
        let empty: [(&str, Embedding); 0] = [];
        assert!(nearest(&q, &empty).is_none());
    }
}
