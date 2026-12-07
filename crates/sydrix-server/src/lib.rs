//! OpenAI-compatible `/v1/chat/completions` server (development-plan.md §3.3).
//!
//! Planned (P1): axum + tokio, SSE streaming, tools / tool_calls, usage reporting, request
//! serialization and longest-common-prefix KV reuse.
