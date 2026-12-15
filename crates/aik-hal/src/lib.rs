//! Hardware abstraction layer.
//!
//! [`ComputeBackend`] is the seam between the runtime and whatever executes
//! tensor work: the bundled [`CpuBackend`], or a future GPU/accelerator
//! backend. [`Framebuffer`] is an in-memory pixel surface that intents such
//! as "draw a red pixel at (100, 50)" are lowered onto.

use std::fmt;
use std::num::NonZeroUsize;
use std::thread;

use aik_tensor::{Tensor, TensorError};
use thiserror::Error;

/// Errors produced by HAL operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HalError {
    /// A pixel coordinate lies outside the framebuffer.
    #[error("pixel ({x}, {y}) is outside the {width}x{height} framebuffer")]
    OutOfBounds {
        /// Requested column.
        x: usize,
        /// Requested row.
        y: usize,
        /// Framebuffer width.
        width: usize,
        /// Framebuffer height.
        height: usize,
    },
    /// Framebuffer dimensions overflow `usize`.
    #[error("framebuffer {width}x{height} is too large")]
    TooLarge {
        /// Requested width.
        width: usize,
        /// Requested height.
        height: usize,
    },
    /// A tensor operation failed.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Executes tensor operations on some device.
pub trait ComputeBackend: Send + Sync {
    /// Short device name, for logs.
    fn name(&self) -> &'static str;

    /// Element-wise sum.
    ///
    /// # Errors
    ///
    /// Returns [`HalError::Tensor`] when the shapes differ.
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, HalError>;

    /// Matrix product.
    ///
    /// # Errors
    ///
    /// Returns [`HalError::Tensor`] when the operands are not compatible matrices.
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, HalError>;
}

/// Multi-threaded CPU backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuBackend {
    threads: NonZeroUsize,
}

impl CpuBackend {
    /// A backend that uses up to `threads` worker threads.
    #[must_use]
    pub fn new(threads: NonZeroUsize) -> Self {
        Self { threads }
    }

    /// A backend sized to the machine's available parallelism.
    #[must_use]
    pub fn with_available_parallelism() -> Self {
        Self::new(thread::available_parallelism().unwrap_or(NonZeroUsize::MIN))
    }

    /// Worker thread limit.
    #[must_use]
    pub fn threads(&self) -> NonZeroUsize {
        self.threads
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::with_available_parallelism()
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, HalError> {
        Ok(a.add(b)?)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, HalError> {
        Ok(a.matmul_parallel(b, self.threads)?)
    }
}

/// A 24-bit RGB colour stored as `0xRRGGBB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Color(u32);

impl Color {
    /// Black.
    pub const BLACK: Self = Self(0x00_00_00);
    /// White.
    pub const WHITE: Self = Self(0xFF_FF_FF);
    /// Red.
    pub const RED: Self = Self(0xFF_00_00);
    /// Green.
    pub const GREEN: Self = Self(0x00_FF_00);
    /// Blue.
    pub const BLUE: Self = Self(0x00_00_FF);
    /// Yellow.
    pub const YELLOW: Self = Self(0xFF_FF_00);
    /// Cyan.
    pub const CYAN: Self = Self(0x00_FF_FF);
    /// Magenta.
    pub const MAGENTA: Self = Self(0xFF_00_FF);

    const NAMED: [(&'static str, Self); 8] = [
        ("black", Self::BLACK),
        ("white", Self::WHITE),
        ("red", Self::RED),
        ("green", Self::GREEN),
        ("blue", Self::BLUE),
        ("yellow", Self::YELLOW),
        ("cyan", Self::CYAN),
        ("magenta", Self::MAGENTA),
    ];

    /// Builds a colour from its channels.
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self(((r as u32) << 16) | ((g as u32) << 8) | b as u32)
    }

    /// Looks up a basic colour by English name, case-insensitively.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMED
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|&(_, c)| c)
    }

    /// The packed `0xRRGGBB` value.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match Self::NAMED.iter().find(|(_, c)| *c == *self) {
            Some((name, _)) => f.write_str(name),
            None => write!(f, "#{:06x}", self.0),
        }
    }
}

/// An in-memory RGB pixel surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Framebuffer {
    width: usize,
    height: usize,
    pixels: Vec<Color>,
}

impl Framebuffer {
    /// A black framebuffer of the given size.
    ///
    /// # Errors
    ///
    /// Returns [`HalError::TooLarge`] when `width * height` overflows `usize`.
    pub fn new(width: usize, height: usize) -> Result<Self, HalError> {
        let len = width
            .checked_mul(height)
            .ok_or(HalError::TooLarge { width, height })?;
        Ok(Self {
            width,
            height,
            pixels: vec![Color::BLACK; len],
        })
    }

    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    fn offset(&self, x: usize, y: usize) -> Result<usize, HalError> {
        if x < self.width && y < self.height {
            Ok(y * self.width + x)
        } else {
            Err(HalError::OutOfBounds {
                x,
                y,
                width: self.width,
                height: self.height,
            })
        }
    }

    /// Writes one pixel.
    ///
    /// # Errors
    ///
    /// Returns [`HalError::OutOfBounds`] when `(x, y)` is outside the surface.
    pub fn set_pixel(&mut self, x: usize, y: usize, color: Color) -> Result<(), HalError> {
        let i = self.offset(x, y)?;
        self.pixels[i] = color;
        Ok(())
    }

    /// Reads one pixel, or `None` when out of bounds.
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> Option<Color> {
        self.offset(x, y).ok().map(|i| self.pixels[i])
    }

    /// Sets every pixel to `color`.
    pub fn fill(&mut self, color: Color) {
        self.pixels.fill(color);
    }

    /// Number of pixels that are not black.
    #[must_use]
    pub fn lit_pixels(&self) -> usize {
        self.pixels.iter().filter(|&&c| c != Color::BLACK).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_backend_matmul() {
        let backend = CpuBackend::new(NonZeroUsize::new(2).unwrap());
        let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let id = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(backend.matmul(&a, &id).unwrap(), a);
        assert!(matches!(
            backend.add(&a, &Tensor::zeros(vec![3]).unwrap()),
            Err(HalError::Tensor(_))
        ));
        assert_eq!(backend.name(), "cpu");
    }

    #[test]
    fn colours() {
        assert_eq!(Color::from_name("RED"), Some(Color::RED));
        assert_eq!(Color::rgb(0xFF, 0, 0), Color::RED);
        assert_eq!(Color::RED.to_string(), "red");
        assert_eq!(Color::rgb(1, 2, 3).to_string(), "#010203");
        assert_eq!(Color::from_name("mauve"), None);
    }

    #[test]
    fn framebuffer_bounds() {
        let mut fb = Framebuffer::new(4, 3).unwrap();
        fb.set_pixel(3, 2, Color::BLUE).unwrap();
        assert_eq!(fb.pixel(3, 2), Some(Color::BLUE));
        assert_eq!(fb.lit_pixels(), 1);
        assert!(matches!(
            fb.set_pixel(4, 0, Color::RED),
            Err(HalError::OutOfBounds { .. })
        ));
        assert_eq!(fb.pixel(0, 3), None);
        fb.fill(Color::WHITE);
        assert_eq!(fb.lit_pixels(), 12);
        assert!(Framebuffer::new(usize::MAX, 2).is_err());
    }
}
