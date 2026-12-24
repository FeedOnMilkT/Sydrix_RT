//! OpenAI Chat Completions over HTTP (development-plan.md §3.3), as pi's `openai-completions`
//! provider uses it: SSE streaming, `tools` / `tool_calls`, `finish_reason`,
//! `stream_options.include_usage` (with `prompt_tokens_details.cached_tokens` = prefix KV
//! reuse) and thinking as `reasoning_content` (switched by `chat_template_kwargs.enable_thinking`,
//! `enable_thinking` or `reasoning_effort: "none"`).
//!
//! One model, one session: requests queue in the worker and run in order.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use sydrix::{Sampling, WatchdogLevel};
use sydrix_chat::template::json_to_value;
use sydrix_chat::{OutputEvent, RenderOptions};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::worker::{
    ChatRequest, FinishReason, GenError, GenErrorKind, GenEvent, GenParams, Usage, Worker,
};

struct AppState {
    worker: Worker,
    next_id: AtomicU64,
}

pub fn router(worker: Worker) -> Router {
    let state = Arc::new(AppState {
        worker,
        next_id: AtomicU64::new(1),
    });
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/health", get(|| async { "ok" }))
        // pi resends the whole conversation every turn.
        .layer(DefaultBodyLimit::max(256 << 20))
        .with_state(state)
}

pub async fn serve(worker: Worker, host: &str, port: u16) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    axum::serve(listener, router(worker))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let body = json!({"error": {"message": message.into(), "type": "invalid_request_error"}});
    (status, Json(body)).into_response()
}

/// How a failed request is reported, in OpenAI's error shape: an oversized prompt is the
/// client's mistake (400, `context_length_exceeded`), a lack of memory passes (503), anything else
/// is ours (500).
fn gen_error_parts(e: &GenError) -> (StatusCode, Value) {
    match e.kind {
        GenErrorKind::ContextOverflow => (
            StatusCode::BAD_REQUEST,
            json!({"error": {
                "message": e.message,
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }}),
        ),
        GenErrorKind::OutOfMemory => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"error": {"message": e.message, "type": "server_error"}}),
        ),
        GenErrorKind::Internal => (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": {"message": e.message, "type": "server_error"}}),
        ),
    }
}

fn gen_error_response(e: &GenError) -> Response {
    let (status, body) = gen_error_parts(e);
    match e.kind {
        GenErrorKind::OutOfMemory => (status, RETRY_LATER, Json(body)).into_response(),
        _ => (status, Json(body)).into_response(),
    }
}

/// Goes with a 503: memory that other programs hold may be free again by then.
const RETRY_LATER: [(header::HeaderName, &str); 1] = [(header::RETRY_AFTER, "5")];

fn memory_pressure_503(level: WatchdogLevel) -> Response {
    let body = json!({
        "error": {
            "message": format!("server busy under memory pressure ({})", level.as_str()),
            "type": "server_error"
        }
    });
    (StatusCode::SERVICE_UNAVAILABLE, RETRY_LATER, Json(body)).into_response()
}

async fn models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let m = &state.worker.model;
    Json(json!({
        "object": "list",
        "data": [{
            "id": m.card.model.id,
            "object": "model",
            "created": 0,
            "owned_by": "sydrix",
            "context_length": state.worker.max_context,
            "sydrix_file": m.name,
        }]
    }))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopArg {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// The fields we act on; anything else in the body is ignored.
#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    /// Kept raw: tool schemas render in the client's key order.
    #[serde(default)]
    tools: Option<Box<RawValue>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopArg>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

/// Message text: a string, or the text parts of a content array joined by newlines.
fn text_of(content: &Value) -> Result<Value, String> {
    match content {
        Value::Null | Value::String(_) => Ok(content.clone()),
        Value::Array(parts) => {
            let mut texts = Vec::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text") => texts.push(p["text"].as_str().unwrap_or_default()),
                    Some(other) => {
                        return Err(format!("content part type '{other}' is not supported"));
                    }
                    None => return Err("content part without a type".into()),
                }
            }
            Ok(Value::String(texts.join("\n")))
        }
        _ => Err("message content must be a string or an array of parts".into()),
    }
}

/// OpenAI messages -> what the chat template expects: `developer` becomes `system`, content
/// arrays become text, tool-call `arguments` strings become objects (the template writes them
/// with `tojson`, i.e. the way the model itself writes them, so the KV prefix stays reusable).
fn template_messages(messages: &[Value]) -> Result<minijinja::Value, String> {
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        let Value::Object(obj) = m else {
            return Err(format!("messages[{i}] is not an object"));
        };
        let mut msg: Vec<(String, minijinja::Value)> = Vec::new();
        for (k, v) in obj {
            let value = match k.as_str() {
                "role" => {
                    let role = v.as_str().ok_or(format!("messages[{i}].role"))?;
                    minijinja::Value::from(if role == "developer" { "system" } else { role })
                }
                "content" => to_mj(&text_of(v).map_err(|e| format!("messages[{i}]: {e}"))?)?,
                "tool_calls" => minijinja::Value::from(
                    v.as_array()
                        .ok_or(format!("messages[{i}].tool_calls"))?
                        .iter()
                        .map(tool_call_value)
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                _ => to_mj(v)?,
            };
            msg.push((k.clone(), value));
        }
        out.push(minijinja::Value::from_pairs(msg));
    }
    Ok(minijinja::Value::from(out))
}

fn to_mj(v: &Value) -> Result<minijinja::Value, String> {
    serde_json::from_value(v.clone()).map_err(|e| e.to_string())
}

/// A tool call with `function.arguments` (a JSON string on the wire) parsed into an ordered
/// map, so the template re-serializes it Python-style; other arguments pass through.
fn tool_call_value(call: &Value) -> Result<minijinja::Value, String> {
    let Value::Object(obj) = call else {
        return to_mj(call);
    };
    let arguments = |v: &Value| -> Result<minijinja::Value, String> {
        match v.as_str().and_then(|s| json_to_value(s).ok()) {
            Some(m) if m.kind() == minijinja::value::ValueKind::Map => Ok(m),
            _ => to_mj(v),
        }
    };
    let mut pairs = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let value = match (k.as_str(), v) {
            ("function", Value::Object(f)) => {
                let mut fp = Vec::with_capacity(f.len());
                for (fk, fv) in f {
                    let fv = if fk == "arguments" {
                        arguments(fv)?
                    } else {
                        to_mj(fv)?
                    };
                    fp.push((fk.clone(), fv));
                }
                minijinja::Value::from_pairs(fp)
            }
            _ => to_mj(v)?,
        };
        pairs.push((k.clone(), value));
    }
    Ok(minijinja::Value::from_pairs(pairs))
}

fn usage_json(u: &Usage) -> Value {
    json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
    })
}

async fn chat_completions(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let wd = state.worker.watchdog_level();
    if wd >= WatchdogLevel::Throttle {
        return memory_pressure_503(wd);
    }
    let req: CompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad request body: {e}")),
    };
    if req.n.is_some_and(|n| n != 1) {
        return error(StatusCode::BAD_REQUEST, "only n = 1 is supported");
    }
    let messages = match template_messages(&req.messages) {
        Ok(m) => m,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let tools_disabled = req.tool_choice.as_ref().and_then(Value::as_str) == Some("none");
    let tools = match (&req.tools, tools_disabled) {
        (Some(raw), false) => match json_to_value(raw.get()) {
            Ok(v) if v.len().unwrap_or(0) > 0 => Some(v),
            Ok(_) => None,
            Err(e) => return error(StatusCode::BAD_REQUEST, format!("tools: {e}")),
        },
        _ => None,
    };

    let kwargs = req.chat_template_kwargs.unwrap_or_default();
    let thinking = kwargs
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .or(req.enable_thinking)
        .or(req.reasoning_effort.as_deref().map(|e| e != "none"))
        .unwrap_or(true);
    let mut extra: Vec<(String, minijinja::Value)> = Vec::new();
    for (k, v) in &kwargs {
        match to_mj(v) {
            Ok(mv) => extra.push((k.clone(), mv)),
            Err(e) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    format!("chat_template_kwargs.{k}: {e}"),
                );
            }
        }
    }
    if !kwargs.contains_key("enable_thinking") {
        extra.push(("enable_thinking".into(), thinking.into()));
    }

    let card = &state.worker.model.card;
    let base = if thinking {
        card.sampling.think
    } else {
        card.sampling.no_think.unwrap_or(card.sampling.think)
    };
    let sampling = Sampling {
        temperature: req.temperature.unwrap_or(base.temperature),
        top_p: req.top_p.unwrap_or(base.top_p),
        top_k: req.top_k.unwrap_or(base.top_k),
        min_p: req.min_p.unwrap_or(base.min_p),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed.unwrap_or_else(|| now() ^ 0x5DEE_CE66),
    };
    let params = GenParams {
        sampling,
        max_tokens: req.max_completion_tokens.or(req.max_tokens),
        stop: match req.stop {
            None => Vec::new(),
            Some(StopArg::One(s)) => vec![s],
            Some(StopArg::Many(v)) => v,
        },
    };

    let (tx, rx) = unbounded_channel();
    let request = ChatRequest {
        messages,
        render: RenderOptions {
            tools,
            add_generation_prompt: true,
            extra,
        },
        params,
        events: tx,
    };
    if let Err(e) = state.worker.chat(request) {
        return error(StatusCode::SERVICE_UNAVAILABLE, e.to_string());
    }
    let id = format!("chatcmpl-{}", state.next_id.fetch_add(1, Ordering::Relaxed));
    let model = req.model.unwrap_or_else(|| card.model.id.clone());
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    if req.stream {
        stream_response(rx, id, model, include_usage)
    } else {
        full_response(rx, id, model).await
    }
}

/// Logs one finished request on stderr.
fn log_done(id: &str, finish: FinishReason, u: &Usage) {
    let rate = |n: u32, s: f64| if s > 0.0 { f64::from(n) / s } else { 0.0 };
    eprintln!(
        "{id}: prompt {} ({} cached, prefill {} at {:.0} tok/s) + {} generated at {:.1} tok/s -> {:?}",
        u.prompt_tokens,
        u.cached_tokens,
        u.prompt_tokens - u.cached_tokens,
        rate(u.prompt_tokens - u.cached_tokens, u.prefill_seconds),
        u.completion_tokens,
        rate(u.completion_tokens, u.decode_seconds),
        finish
    );
}

fn stream_response(
    mut rx: UnboundedReceiver<GenEvent>,
    id: String,
    model: String,
    include_usage: bool,
) -> Response {
    let (out_tx, out_rx) = unbounded_channel::<Result<Event, Infallible>>();
    let created = now();
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            })
        };
        let send = |v: Value| {
            out_tx
                .send(Ok(Event::default().data(v.to_string())))
                .is_ok()
        };
        if !send(chunk(json!({"role": "assistant", "content": ""}), None)) {
            return;
        }
        let mut calls = 0usize;
        while let Some(ev) = rx.recv().await {
            let ok = match ev {
                GenEvent::Output(OutputEvent::Reasoning(t)) => {
                    send(chunk(json!({"reasoning_content": t}), None))
                }
                GenEvent::Output(OutputEvent::Content(t)) => {
                    send(chunk(json!({"content": t}), None))
                }
                GenEvent::Output(OutputEvent::ToolCall(c)) => {
                    let call = json!({
                        "index": calls,
                        "id": format!("call_{}_{calls}", id.trim_start_matches("chatcmpl-")),
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    });
                    calls += 1;
                    send(chunk(json!({"tool_calls": [call]}), None))
                }
                GenEvent::Done { finish, usage } => {
                    log_done(&id, finish, &usage);
                    send(chunk(json!({}), Some(finish.as_openai())));
                    if include_usage {
                        send(json!({
                            "id": id, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [], "usage": usage_json(&usage),
                        }));
                    }
                    break;
                }
                GenEvent::Error(e) => {
                    eprintln!("{id}: error: {e}");
                    // The 200 status went out with the first chunk, so the error is an SSE event.
                    send(gen_error_parts(&e).1);
                    break;
                }
            };
            if !ok {
                return; // client gone: dropping rx cancels generation
            }
        }
        let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(out_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn full_response(mut rx: UnboundedReceiver<GenEvent>, id: String, model: String) -> Response {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Output(OutputEvent::Reasoning(t)) => reasoning.push_str(&t),
            GenEvent::Output(OutputEvent::Content(t)) => content.push_str(&t),
            GenEvent::Output(OutputEvent::ToolCall(c)) => calls.push(json!({
                "id": format!("call_{}_{}", id.trim_start_matches("chatcmpl-"), calls.len()),
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            })),
            GenEvent::Done { finish, usage } => {
                log_done(&id, finish, &usage);
                let mut message = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content) },
                });
                if !reasoning.is_empty() {
                    message["reasoning_content"] = Value::String(reasoning);
                }
                if !calls.is_empty() {
                    message["tool_calls"] = Value::Array(calls);
                }
                return Json(json!({
                    "id": id, "object": "chat.completion", "created": now(), "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish.as_openai()}],
                    "usage": usage_json(&usage),
                }))
                .into_response();
            }
            GenEvent::Error(e) => {
                eprintln!("{id}: error: {e}");
                return gen_error_response(&e);
            }
        }
    }
    error(StatusCode::INTERNAL_SERVER_ERROR, "engine thread stopped")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_normalized_for_the_template() -> Result<(), String> {
        let msgs = vec![
            json!({"role": "developer", "content": "be brief"}),
            json!({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"z\":1,\"a\":2}"}}
            ]}),
        ];
        let v = template_messages(&msgs)?;
        let get = |i: usize, k: &str| {
            v.get_item(&i.into())
                .and_then(|m| m.get_attr(k))
                .map_err(|e| e.to_string())
        };
        assert_eq!(get(0, "role")?.to_string(), "system");
        assert_eq!(get(1, "content")?.to_string(), "a\nb");
        let args = get(2, "tool_calls")?
            .get_item(&0.into())
            .and_then(|c| c.get_attr("function"))
            .and_then(|f| f.get_attr("arguments"))
            .map_err(|e| e.to_string())?;
        // Parsed into an object, keys in the client's order.
        let keys: Vec<String> = args
            .try_iter()
            .map_err(|e| e.to_string())?
            .map(|k| k.to_string())
            .collect();
        assert_eq!(keys, ["z", "a"]);
        assert!(text_of(&json!([{"type": "image_url"}])).is_err());
        Ok(())
    }

    fn gen_error(kind: GenErrorKind) -> GenError {
        GenError {
            kind,
            message: "prompt is 9000 tokens; the context is 4096".into(),
        }
    }

    #[test]
    fn context_overflow_is_a_400_in_openai_shape() {
        let (status, body) = gen_error_parts(&gen_error(GenErrorKind::ContextOverflow));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("9000") && message.contains("4096"),
            "{message}"
        );
        // The CLI flag is the CLI's business, not the API client's.
        assert!(!message.contains("--ctx"), "{message}");
    }

    #[test]
    fn other_errors_are_a_500_server_error() {
        let (status, body) = gen_error_parts(&gen_error(GenErrorKind::Internal));
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"]["type"], "server_error");
        assert!(body["error"].get("code").is_none());
    }

    #[tokio::test]
    async fn a_lack_of_memory_is_a_503_with_retry_after() {
        let (tx, rx) = unbounded_channel();
        let _ = tx.send(GenEvent::Error(gen_error(GenErrorKind::OutOfMemory)));
        let resp = full_response(rx, "chatcmpl-1".into(), "m".into()).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(resp.headers().contains_key(header::RETRY_AFTER));
    }

    #[tokio::test]
    async fn non_streaming_overflow_returns_the_400_response() {
        let (tx, rx) = unbounded_channel();
        let _ = tx.send(GenEvent::Error(gen_error(GenErrorKind::ContextOverflow)));
        let resp = full_response(rx, "chatcmpl-1".into(), "m".into()).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn memory_pressure_503_includes_retry_after() {
        let resp = memory_pressure_503(WatchdogLevel::Throttle);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp.headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("5")
        );
    }
}
