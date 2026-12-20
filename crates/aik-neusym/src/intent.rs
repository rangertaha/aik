//! Natural-language intents lowered onto the HAL.
//!
//! [`Intent::parse`] classifies a command by embedding similarity to a set
//! of prototypes (the neural half), confirms the match by requiring at least
//! one real prototype keyword (guarding against hash collisions), and then
//! extracts its arguments with exact token rules (the symbolic half).

use std::fmt;

use aik_hal::{Color, Framebuffer, HalError};
use thiserror::Error;

use crate::embedding::{Embedding, nearest};

const DIM: usize = 128;
const MIN_SIMILARITY: f32 = 0.2;

/// Errors produced by [`Intent::parse`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IntentError {
    /// The text did not resemble any known intent.
    #[error("unrecognised intent: {0:?}")]
    Unrecognized(String),
    /// A draw intent did not include two coordinates.
    #[error("missing coordinates; expected e.g. \"at (100, 50)\"")]
    MissingCoordinates,
}

/// A high-level command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// Set one pixel.
    DrawPixel {
        /// Column.
        x: usize,
        /// Row.
        y: usize,
        /// Colour (white unless named).
        color: Color,
    },
    /// Fill the whole surface (black unless named).
    Clear {
        /// Fill colour.
        color: Color,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Draw,
    Clear,
}

const PROTOTYPES: [(Kind, &str); 2] = [
    (Kind::Draw, "draw plot paint set put pixel point dot at"),
    (
        Kind::Clear,
        "clear wipe erase reset blank fill screen display",
    ),
];

impl Intent {
    /// Parses a command such as `"draw a red pixel at (100, 50)"` or `"clear the screen"`.
    ///
    /// # Errors
    ///
    /// Returns [`IntentError::Unrecognized`] when the text matches no intent
    /// and [`IntentError::MissingCoordinates`] for a draw without coordinates.
    pub fn parse(text: &str) -> Result<Self, IntentError> {
        let lower = text.to_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();

        let protos: Vec<_> = PROTOTYPES
            .iter()
            .map(|&(k, p)| (k, Embedding::hashed_bag_of_words(p, DIM)))
            .collect();
        let query = Embedding::hashed_bag_of_words(text, DIM);
        let kind = match nearest(&query, &protos) {
            Some((&kind, sim)) if sim >= MIN_SIMILARITY => kind,
            _ => return Err(IntentError::Unrecognized(text.to_owned())),
        };
        // Hashed embeddings can collide; only accept the match when the text
        // shares a real keyword with the chosen prototype.
        let vocabulary = PROTOTYPES
            .iter()
            .find(|(k, _)| *k == kind)
            .map_or("", |(_, v)| v);
        if !tokens
            .iter()
            .any(|t| vocabulary.split(' ').any(|w| w == *t))
        {
            return Err(IntentError::Unrecognized(text.to_owned()));
        }

        let color = tokens.iter().find_map(|t| Color::from_name(t));
        match kind {
            Kind::Clear => Ok(Self::Clear {
                color: color.unwrap_or(Color::BLACK),
            }),
            Kind::Draw => {
                // Keep '-' and '.' inside number tokens so "-5" and "1.5"
                // are rejected whole instead of read as 5, or as 1 and 5.
                let mut nums = lower
                    .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '.'))
                    .filter_map(|t| t.trim_end_matches('.').parse::<usize>().ok());
                let (Some(x), Some(y)) = (nums.next(), nums.next()) else {
                    return Err(IntentError::MissingCoordinates);
                };
                Ok(Self::DrawPixel {
                    x,
                    y,
                    color: color.unwrap_or(Color::WHITE),
                })
            }
        }
    }

    /// Applies the intent to a framebuffer.
    ///
    /// # Errors
    ///
    /// Returns [`HalError::OutOfBounds`] when a pixel lies outside the surface.
    pub fn execute(&self, fb: &mut Framebuffer) -> Result<(), HalError> {
        match *self {
            Self::DrawPixel { x, y, color } => fb.set_pixel(x, y, color),
            Self::Clear { color } => {
                fb.fill(color);
                Ok(())
            }
        }
    }
}

impl fmt::Display for Intent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DrawPixel { x, y, color } => write!(f, "DrawPixel({x}, {y}, {color})"),
            Self::Clear { color } => write!(f, "Clear({color})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_paper_example() {
        assert_eq!(
            Intent::parse("Draw a red pixel at (100, 50)"),
            Ok(Intent::DrawPixel {
                x: 100,
                y: 50,
                color: Color::RED
            })
        );
    }

    #[test]
    fn parses_variants() {
        assert_eq!(
            Intent::parse("plot point 3 4"),
            Ok(Intent::DrawPixel {
                x: 3,
                y: 4,
                color: Color::WHITE
            })
        );
        assert_eq!(
            Intent::parse("wipe the screen blue"),
            Ok(Intent::Clear { color: Color::BLUE })
        );
        assert_eq!(
            Intent::parse("clear"),
            Ok(Intent::Clear {
                color: Color::BLACK
            })
        );
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(
            Intent::parse("draw a pixel"),
            Err(IntentError::MissingCoordinates)
        );
        assert!(matches!(
            Intent::parse("make me a sandwich"),
            Err(IntentError::Unrecognized(_))
        ));
        assert!(matches!(
            Intent::parse(""),
            Err(IntentError::Unrecognized(_))
        ));
        // Regression: "make" or "coffee" hash-collides with a prototype bucket.
        assert!(matches!(
            Intent::parse("make coffee"),
            Err(IntentError::Unrecognized(_))
        ));
    }

    #[test]
    fn ignores_numbers_that_are_not_unsigned_integers() {
        // Regression: "-5" was read as 5 and "1.5" as the two numbers 1 and 5.
        assert_eq!(
            Intent::parse("draw a red pixel at (-5, 3)"),
            Err(IntentError::MissingCoordinates)
        );
        assert_eq!(
            Intent::parse("draw a pixel at (1.5, 2)"),
            Err(IntentError::MissingCoordinates)
        );
        assert_eq!(
            Intent::parse("draw a pixel at 7, 8."),
            Ok(Intent::DrawPixel {
                x: 7,
                y: 8,
                color: Color::WHITE
            })
        );
    }

    #[test]
    fn executes() {
        let mut fb = Framebuffer::new(200, 100).unwrap();
        let i = Intent::parse("draw a green pixel at (199, 99)").unwrap();
        i.execute(&mut fb).unwrap();
        assert_eq!(fb.pixel(199, 99), Some(Color::GREEN));
        assert_eq!(i.to_string(), "DrawPixel(199, 99, green)");
        assert!(
            Intent::parse("draw pixel at 200 0")
                .unwrap()
                .execute(&mut fb)
                .is_err()
        );
        Intent::parse("clear screen")
            .unwrap()
            .execute(&mut fb)
            .unwrap();
        assert_eq!(fb.lit_pixels(), 0);
    }
}
