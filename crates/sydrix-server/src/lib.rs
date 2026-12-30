//! OpenAI-compatible `/v1/chat/completions` server and the engine worker it shares with
//! `sydrix run` / `sydrix smoke`.
//!
//! - [`api`]: the HTTP routes (axum)
//! - [`cache`]: state of idle sessions on disk (ADR-009)
//! - [`card`]: embedded model cards; resolve a model id / `.sdx` path
//! - [`gate`]: which requests are answered at all
//! - [`host`]: which model is loaded, changed by the requests
//! - [`worker`]: the engine thread (one session, requests in order, prefix KV reuse)
//! - [`stop`]: stop strings across token boundaries
//! - [`smoke`]: the fixed smoke questions (ADR-003)

pub mod api;
pub mod cache;
pub mod card;
pub mod gate;
pub mod host;
pub mod smoke;
pub mod stop;
#[cfg(test)]
mod testing;
pub mod worker;
