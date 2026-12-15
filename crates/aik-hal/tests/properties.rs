//! Property tests for the HAL.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "tests fail loudly by design"
)]

use std::num::NonZeroUsize;

use aik_hal::{Color, ComputeBackend, CpuBackend, Framebuffer, HalError};
use aik_tensor::Tensor;
use proptest::prelude::*;

proptest! {
    #[test]
    fn set_pixel_respects_bounds(w in 0usize..64, h in 0usize..64, x in 0usize..80, y in 0usize..80, rgb in any::<(u8, u8, u8)>()) {
        let mut fb = Framebuffer::new(w, h).unwrap();
        let color = Color::rgb(rgb.0, rgb.1, rgb.2);
        let result = fb.set_pixel(x, y, color);
        if x < w && y < h {
            prop_assert!(result.is_ok());
            prop_assert_eq!(fb.pixel(x, y), Some(color));
            prop_assert_eq!(fb.lit_pixels(), usize::from(color != Color::BLACK));
        } else {
            let is_oob = matches!(result, Err(HalError::OutOfBounds { .. }));
            prop_assert!(is_oob);
            prop_assert_eq!(fb.pixel(x, y), None);
            prop_assert_eq!(fb.lit_pixels(), 0);
        }
    }

    #[test]
    fn color_channels_round_trip(r in any::<u8>(), g in any::<u8>(), b in any::<u8>()) {
        let packed = Color::rgb(r, g, b).to_u32();
        prop_assert_eq!(packed >> 16, u32::from(r));
        prop_assert_eq!((packed >> 8) & 0xFF, u32::from(g));
        prop_assert_eq!(packed & 0xFF, u32::from(b));
    }

    #[test]
    fn backend_thread_count_does_not_change_results(m in 1usize..40, k in 1usize..40, n in 1usize..40, t in 1usize..9) {
        let a = Tensor::from_fn(vec![m, k], |i| f32::from(u8::try_from(i % 11).unwrap())).unwrap();
        let b = Tensor::from_fn(vec![k, n], |i| f32::from(u8::try_from(i % 7).unwrap())).unwrap();
        let one = CpuBackend::new(NonZeroUsize::MIN).matmul(&a, &b).unwrap();
        let many = CpuBackend::new(NonZeroUsize::new(t).unwrap()).matmul(&a, &b).unwrap();
        prop_assert_eq!(one, many);
    }
}
