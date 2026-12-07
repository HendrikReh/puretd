//! Exact bearoff evaluation and access to the mapped table.

pub mod lookup;
mod store;

pub use store::{BearoffError, BearoffStore};
