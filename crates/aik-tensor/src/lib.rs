//! Dense `f32` tensors and the compute kernels used by the aik runtime.
//!
//! Matrix multiplication is cache-blocked and can be split across scoped
//! threads by output row, so no data is copied between workers.

pub mod scalar;

use std::num::NonZeroUsize;
use std::thread;

use thiserror::Error;

/// Edge length of the tiles used by the blocked matmul kernel.
const BLOCK: usize = 64;

/// Errors produced by tensor construction and operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TensorError {
    /// The data buffer does not match the element count of the shape.
    #[error("shape {shape:?} holds {expected} elements, got {actual}")]
    DataLength {
        /// Requested shape.
        shape: Vec<usize>,
        /// Element count implied by the shape.
        expected: usize,
        /// Length of the supplied buffer.
        actual: usize,
    },
    /// Two operands that must share a shape do not.
    #[error("shape mismatch: {left:?} vs {right:?}")]
    ShapeMismatch {
        /// Shape of the left operand.
        left: Vec<usize>,
        /// Shape of the right operand.
        right: Vec<usize>,
    },
    /// Operands of a matrix multiplication are not rank 2 with matching inner dimensions.
    #[error("cannot multiply {left:?} by {right:?}")]
    MatmulShape {
        /// Shape of the left operand.
        left: Vec<usize>,
        /// Shape of the right operand.
        right: Vec<usize>,
    },
    /// The shape's element count does not fit in `usize`.
    #[error("shape {0:?} is too large")]
    TooLarge(Vec<usize>),
}

/// Result alias for tensor operations.
pub type Result<T> = std::result::Result<T, TensorError>;

/// A dense, row-major tensor of `f32` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn element_count(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| TensorError::TooLarge(shape.to_vec()))
}

impl Tensor {
    /// Builds a tensor from a shape and a row-major data buffer.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DataLength`] when `data` does not hold exactly
    /// the number of elements the shape implies, or [`TensorError::TooLarge`]
    /// when that number overflows `usize`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = element_count(&shape)?;
        if data.len() != expected {
            return Err(TensorError::DataLength {
                shape,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { shape, data })
    }

    /// Builds a zero-filled tensor.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::TooLarge`] when the element count overflows `usize`.
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let len = element_count(&shape)?;
        Ok(Self {
            shape,
            data: vec![0.0; len],
        })
    }

    /// Builds a tensor whose element at flat index `i` is `f(i)`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::TooLarge`] when the element count overflows `usize`.
    pub fn from_fn(shape: Vec<usize>, f: impl FnMut(usize) -> f32) -> Result<Self> {
        let len = element_count(&shape)?;
        Ok(Self {
            shape,
            data: (0..len).map(f).collect(),
        })
    }

    /// The tensor's dimensions.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The tensor's elements in row-major order.
    #[must_use]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Consumes the tensor and returns its buffer.
    #[must_use]
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// Element-wise sum.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] when the shapes differ.
    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.shape != other.shape {
            return Err(TensorError::ShapeMismatch {
                left: self.shape.clone(),
                right: other.shape.clone(),
            });
        }
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| a + b)
            .collect();
        Ok(Self {
            shape: self.shape.clone(),
            data,
        })
    }

    /// Single-threaded blocked matrix multiplication.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::MatmulShape`] unless both operands are rank 2
    /// and `self`'s column count equals `other`'s row count.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.matmul_parallel(other, NonZeroUsize::MIN)
    }

    /// Blocked matrix multiplication split across up to `threads` workers.
    ///
    /// # Errors
    ///
    /// Same as [`Tensor::matmul`], plus [`TensorError::TooLarge`] when the
    /// output's element count overflows `usize`.
    pub fn matmul_parallel(&self, other: &Self, threads: NonZeroUsize) -> Result<Self> {
        let (rows, inner, cols) = match (self.shape.as_slice(), other.shape.as_slice()) {
            (&[rows, inner], &[inner_b, cols]) if inner == inner_b => (rows, inner, cols),
            _ => {
                return Err(TensorError::MatmulShape {
                    left: self.shape.clone(),
                    right: other.shape.clone(),
                });
            }
        };
        let shape = vec![rows, cols];
        let mut out = vec![0.0f32; element_count(&shape)?];
        if rows == 0 || cols == 0 {
            return Ok(Self { shape, data: out });
        }

        let workers = threads.get().min(rows);
        let (a, b) = (self.data.as_slice(), other.data.as_slice());
        if workers == 1 {
            matmul_rows(a, b, &mut out, inner, cols, 0);
        } else {
            let rows_per = rows.div_ceil(workers);
            thread::scope(|s| {
                for (chunk_idx, chunk) in out.chunks_mut(rows_per * cols).enumerate() {
                    s.spawn(move || matmul_rows(a, b, chunk, inner, cols, chunk_idx * rows_per));
                }
            });
        }
        Ok(Self { shape, data: out })
    }

    /// Largest absolute element-wise difference, or `None` if the shapes differ.
    #[must_use]
    pub fn max_abs_diff(&self, other: &Self) -> Option<f32> {
        (self.shape == other.shape).then(|| {
            self.data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max)
        })
    }
}

/// Computes `out = a[row_start..] * b` for the rows covered by `out`.
fn matmul_rows(a: &[f32], b: &[f32], out: &mut [f32], inner: usize, cols: usize, row_start: usize) {
    let rows = out.len() / cols;
    for kk in (0..inner).step_by(BLOCK) {
        let k_end = (kk + BLOCK).min(inner);
        for jj in (0..cols).step_by(BLOCK) {
            let j_end = (jj + BLOCK).min(cols);
            for i in 0..rows {
                let a_row = &a[(row_start + i) * inner..(row_start + i + 1) * inner];
                let out_row = &mut out[i * cols + jj..i * cols + j_end];
                for (p, &a_ip) in a_row.iter().enumerate().take(k_end).skip(kk) {
                    let b_row = &b[p * cols + jj..p * cols + j_end];
                    for (o, &bv) in out_row.iter_mut().zip(b_row) {
                        *o += a_ip * bv;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(clippy::cast_precision_loss, reason = "small test indices")]
    fn sample(shape: Vec<usize>, seed: usize) -> Tensor {
        Tensor::from_fn(shape, |i| ((i * 31 + seed) % 17) as f32 - 8.0).unwrap()
    }

    #[expect(clippy::many_single_char_names, reason = "textbook notation")]
    fn naive(a: &Tensor, b: &Tensor) -> Tensor {
        let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] = (0..k).map(|p| a.data[i * k + p] * b.data[p * n + j]).sum();
            }
        }
        Tensor::new(vec![m, n], out).unwrap()
    }

    #[test]
    fn rejects_bad_data_length() {
        assert!(matches!(
            Tensor::new(vec![2, 2], vec![1.0; 3]),
            Err(TensorError::DataLength {
                expected: 4,
                actual: 3,
                ..
            })
        ));
    }

    #[test]
    fn rejects_overflowing_shape() {
        assert!(matches!(
            Tensor::zeros(vec![usize::MAX, 2]),
            Err(TensorError::TooLarge(_))
        ));
    }

    #[test]
    fn add_checks_shape() {
        let a = sample(vec![2, 3], 1);
        assert!(a.add(&sample(vec![3, 2], 1)).is_err());
        let sum = a.add(&a).unwrap();
        assert_eq!(
            sum.max_abs_diff(&Tensor::from_fn(vec![2, 3], |i| a.data()[i] * 2.0).unwrap()),
            Some(0.0)
        );
    }

    #[test]
    fn matmul_rejects_incompatible_shapes() {
        let a = sample(vec![2, 3], 0);
        assert!(matches!(a.matmul(&a), Err(TensorError::MatmulShape { .. })));
        assert!(a.matmul(&sample(vec![3], 0)).is_err());
    }

    #[test]
    fn matmul_matches_naive_across_block_edges() {
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 5, 2),
            (63, 65, 64),
            (130, 70, 129),
            (4, 0, 3),
        ] {
            let a = sample(vec![m, k], 3);
            let b = sample(vec![k, n], 7);
            let expected = naive(&a, &b);
            for threads in [1, 2, 3, 8] {
                let got = a
                    .matmul_parallel(&b, NonZeroUsize::new(threads).unwrap())
                    .unwrap();
                assert_eq!(
                    got.max_abs_diff(&expected),
                    Some(0.0),
                    "{m}x{k}x{n} t={threads}"
                );
            }
        }
    }

    #[test]
    fn matmul_handles_empty_output() {
        let a = sample(vec![0, 4], 0);
        let b = sample(vec![4, 3], 0);
        assert_eq!(a.matmul(&b).unwrap().shape(), &[0, 3]);
    }
}
