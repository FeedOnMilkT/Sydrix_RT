//! OpenAI-compatible `/v1/chat/completions` server (development-plan.md §3.3) and the engine
//! worker it shares with `sydrix run` / `sydrix smoke`.
//!
//! - [`api`]: the HTTP routes (axum)
//! - [`cache`]: state of idle sessions on disk (ADR-009)
//! - [`card`]: embedded model cards; resolve a model id / `.sdx` path
//! - [`host`]: which model is loaded, changed by the requests
//! - [`worker`]: the engine thread (one session, requests in order, prefix KV reuse)
//! - [`stop`]: stop strings across token boundaries
//! - [`smoke`]: the fixed smoke questions (ADR-003)

pub mod api;
pub mod cache;
pub mod card;
pub mod host;
pub mod smoke;
pub mod stop;
pub mod worker;
