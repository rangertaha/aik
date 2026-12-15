//! Checked integer arithmetic with errno-style error codes.

use std::fmt;
use std::str::FromStr;

use thiserror::Error;

/// Invalid argument (`EINVAL`).
pub const EINVAL: i32 = 22;
/// Result out of range (`ERANGE`).
pub const ERANGE: i32 = 34;

/// An arithmetic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Truncating division.
    Div,
}

/// Errors from [`compute`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ComputeError {
    /// The divisor was zero.
    #[error("division by zero")]
    DivisionByZero,
    /// The result does not fit in `i64`.
    #[error("arithmetic overflow")]
    Overflow,
}

impl ComputeError {
    /// The errno value a syscall-style interface would return.
    #[must_use]
    pub fn errno(self) -> i32 {
        match self {
            Self::DivisionByZero => EINVAL,
            Self::Overflow => ERANGE,
        }
    }
}

/// Error returned when parsing an unknown [`Op`] name.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown operation {0:?} (expected add, sub, mul or div)")]
pub struct ParseOpError(String);

impl FromStr for Op {
    type Err = ParseOpError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "add" | "+" => Ok(Self::Add),
            "sub" | "-" => Ok(Self::Sub),
            "mul" | "*" | "x" => Ok(Self::Mul),
            "div" | "/" => Ok(Self::Div),
            _ => Err(ParseOpError(s.to_owned())),
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
        })
    }
}

/// Applies `op` to `a` and `b`, rejecting overflow and division by zero.
///
/// # Errors
///
/// Returns [`ComputeError::DivisionByZero`] for `Div` with `b == 0` and
/// [`ComputeError::Overflow`] when the result does not fit in `i64`.
pub fn compute(op: Op, a: i64, b: i64) -> Result<i64, ComputeError> {
    match op {
        Op::Add => a.checked_add(b),
        Op::Sub => a.checked_sub(b),
        Op::Mul => a.checked_mul(b),
        Op::Div if b == 0 => return Err(ComputeError::DivisionByZero),
        Op::Div => a.checked_div(b),
    }
    .ok_or(ComputeError::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_ops() {
        assert_eq!(compute(Op::Add, 2, 3), Ok(5));
        assert_eq!(compute(Op::Sub, 2, 3), Ok(-1));
        assert_eq!(compute(Op::Mul, -4, 3), Ok(-12));
        assert_eq!(compute(Op::Div, 7, 2), Ok(3));
    }

    #[test]
    fn errors_map_to_errno() {
        let err = compute(Op::Div, 1, 0).unwrap_err();
        assert_eq!(err.errno(), EINVAL);
        assert_eq!(compute(Op::Add, i64::MAX, 1).unwrap_err().errno(), ERANGE);
        assert_eq!(compute(Op::Div, i64::MIN, -1), Err(ComputeError::Overflow));
    }

    #[test]
    fn parses_ops() {
        assert_eq!("ADD".parse::<Op>(), Ok(Op::Add));
        assert_eq!("/".parse::<Op>(), Ok(Op::Div));
        assert!("pow".parse::<Op>().is_err());
        assert_eq!(Op::Mul.to_string(), "mul");
    }
}
