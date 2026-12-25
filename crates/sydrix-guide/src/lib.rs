//! Holding generated text to a grammar (ADR-022).
//!
//! - [`Grammar`] says what may be written: literals, choices, members in any order, free text up to
//!   a tag, and JSON after a JSON Schema ([`Grammar::json`]).
//! - [`Matcher`] is a place in such a text. It takes one byte after another, so it does not matter
//!   how a tokenizer cuts the text into tokens.
//! - [`Vocabulary`] knows the bytes of every token, and says which tokens may come next as the bit
//!   mask that the engine takes.
//!
//! The crate knows neither models nor chat formats nor the engine: `sydrix-chat` writes down how
//! each format calls a tool, and decides when a grammar applies.
//!
//! Checking a token costs well under a microsecond, a mask some milliseconds. So the caller draws
//! freely, checks, and asks for a mask only when a token did not fit.

mod grammar;
mod schema;
mod vocabulary;

pub use grammar::{Grammar, Id, Matcher, Members, Step, Tag};
pub use vocabulary::Vocabulary;

#[cfg(test)]
mod tests;
