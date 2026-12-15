//! `RaBAB` neurosymbolic reasoning engine.
//!
//! The engine combines symbolic and numeric parts:
//!
//! - [`category`]: composable morphisms with identity, sequential and
//!   parallel (tensor) composition.
//! - [`linear`]: move-only resource leases, the Rust rendering of linear-logic
//!   resource tokens.
//! - [`predicate`]: rules with Bayesian confidence that evolve from feedback.
//! - [`graph`]: a weighted knowledge graph with reinforcement and
//!   strongest-path inference.
//! - [`embedding`]: dense vectors, cosine similarity and hashed text features.
//! - [`intent`]: turns short natural-language commands into HAL actions.

pub mod category;
pub mod embedding;
pub mod graph;
pub mod intent;
pub mod linear;
pub mod predicate;
