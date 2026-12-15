//! Property tests for tensor operations.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use std::num::NonZeroUsize;

use aik_tensor::Tensor;
use aik_tensor::scalar::{ComputeError, Op, compute};
use proptest::prelude::*;

/// Small integer-valued floats keep every product exact, so results can be
/// compared bit for bit.
fn matrix(rows: usize, cols: usize) -> impl Strategy<Value = Tensor> {
    prop::collection::vec(-8i8..=8, rows * cols).prop_map(move |v| {
        Tensor::new(vec![rows, cols], v.into_iter().map(f32::from).collect()).unwrap()
    })
}

#[expect(clippy::many_single_char_names, reason = "textbook notation")]
fn naive(a: &Tensor, b: &Tensor) -> Vec<f32> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[1];
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k)
                .map(|p| a.data()[i * k + p] * b.data()[p * n + j])
                .sum();
        }
    }
    out
}

fn matmul_case() -> impl Strategy<Value = (Tensor, Tensor, usize)> {
    (0usize..80, 0usize..80, 0usize..80, 1usize..9)
        .prop_flat_map(|(m, k, n, t)| (matrix(m, k), matrix(k, n), Just(t)))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn parallel_matmul_matches_naive((a, b, threads) in matmul_case()) {
        let got = a.matmul_parallel(&b, NonZeroUsize::new(threads).unwrap()).unwrap();
        prop_assert_eq!(got.shape(), &[a.shape()[0], b.shape()[1]]);
        let expected = naive(&a, &b);
        prop_assert_eq!(got.data(), expected.as_slice());
    }

    #[test]
    fn identity_is_neutral(a in (1usize..40, 1usize..40).prop_flat_map(|(m, n)| matrix(m, n))) {
        let n = a.shape()[1];
        let id = Tensor::from_fn(vec![n, n], |i| if i / n == i % n { 1.0 } else { 0.0 }).unwrap();
        prop_assert_eq!(a.matmul(&id).unwrap(), a);
    }

    #[test]
    fn add_is_commutative(
        (a, b) in (0usize..20, 0usize..20).prop_flat_map(|(m, n)| (matrix(m, n), matrix(m, n)))
    ) {
        prop_assert_eq!(a.add(&b).unwrap(), b.add(&a).unwrap());
    }

    #[test]
    fn mismatched_inner_dims_rejected(m in 1usize..10, k in 1usize..10, k2 in 1usize..10, n in 1usize..10) {
        prop_assume!(k != k2);
        let a = Tensor::zeros(vec![m, k]).unwrap();
        let b = Tensor::zeros(vec![k2, n]).unwrap();
        prop_assert!(a.matmul(&b).is_err());
    }

    #[test]
    fn new_validates_length(shape in prop::collection::vec(0usize..6, 0..4), extra in 1usize..4) {
        let len: usize = shape.iter().product();
        prop_assert!(Tensor::new(shape.clone(), vec![0.0; len]).is_ok());
        prop_assert!(Tensor::new(shape, vec![0.0; len + extra]).is_err());
    }

    /// `compute` agrees with exact 128-bit arithmetic, and fails exactly
    /// when the true result does not fit in `i64`.
    #[test]
    fn compute_matches_i128(a in any::<i64>(), b in any::<i64>(), op in prop_oneof![
        Just(Op::Add), Just(Op::Sub), Just(Op::Mul), Just(Op::Div)
    ]) {
        let (wa, wb) = (i128::from(a), i128::from(b));
        let exact = match op {
            Op::Add => Some(wa + wb),
            Op::Sub => Some(wa - wb),
            Op::Mul => Some(wa * wb),
            Op::Div => (wb != 0).then(|| wa / wb),
        };
        match (compute(op, a, b), exact) {
            (Err(ComputeError::DivisionByZero), None) => {}
            (Ok(v), Some(e)) => prop_assert_eq!(i128::from(v), e),
            (Err(ComputeError::Overflow), Some(e)) => prop_assert!(i64::try_from(e).is_err()),
            (got, want) => prop_assert!(false, "{op} {a} {b}: got {got:?}, exact {want:?}"),
        }
    }
}
