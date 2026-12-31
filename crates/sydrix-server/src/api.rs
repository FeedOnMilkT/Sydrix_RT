//! OpenAI Chat Completions over HTTP, as pi's `openai-completions` provider uses it: SSE
//! streaming, `tools` / `tool_calls`, `finish_reason`,
//! `stream_options.include_usage` (with `prompt_tokens_details.cached_tokens` = prefix KV
//! reuse) and thinking as `reasoning_content` (switched by `chat_template_kwargs.enable_thinking`,
//! `enable_thinking` or `reasoning_effort: "none"`).
//!
//! One model, one session: requests queue in the worker and run in order. One whose client leaves,
//! or that the server stops under, is given up, whether it waits, reads its prompt or answers.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use sydrix::{Sampling, WatchdogLevel};
use sydrix_chat::template::json_to_value;
use sydrix_chat::{OutputEvent, RenderOptions, ToolCall};
use tokio::signal::unix::{Signal, SignalKind, signal};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio::sync::watch;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::gate::Gate;
use crate::host::{ModelHost, Refusal};
use crate::worker::{
    ChatRequest, FinishReason, GenError, GenErrorKind, GenEvent, GenParams, Usage,
};

struct AppState {
    host: ModelHost,
    gate: Gate,
    next_id: AtomicU64,
    /// Programs that hold `/sydrix/presence` open.
    present: AtomicUsize,
    /// Closed when the server is about to stop.
    closing: watch::Receiver<()>,
}

/// How long after the last program has left the model goes. pi leaves and comes back when it starts
/// another session.
const COMES_BACK: Duration = Duration::from_secs(3);

/// The server gives up all replies once the sender of `closing` is gone.
fn router(models: ModelHost, gate: Gate, closing: watch::Receiver<()>) -> Router {
    let state = Arc::new(AppState {
        host: models,
        gate,
        next_id: AtomicU64::new(1),
        present: AtomicUsize::new(0),
        closing,
    });
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/sydrix/presence", get(presence))
        .route("/health", get(|| async { "ok" }))
        // pi resends the whole conversation every turn.
        .layer(DefaultBodyLimit::max(256 << 20))
        .layer(from_fn_with_state(Arc::clone(&state), admit))
        .with_state(state)
}

/// Answers what the gate lets in, for as long as the server runs.
async fn admit(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    if let Some(why) = state.gate.refusal(request.headers()) {
        return error(StatusCode::FORBIDDEN, why);
    }
    let mut closing = state.closing.clone();
    tokio::select! {
        response = next.run(request) => response,
        _ = closing.changed() => server_error(StatusCode::SERVICE_UNAVAILABLE, STOPPING),
    }
}

/// Ctrl-C, or SIGTERM: what launchd and `kill` send.
struct Signals(Signal, Signal);

impl Signals {
    fn new() -> std::io::Result<Self> {
        let on = |kind| signal(kind);
        Ok(Self(
            on(SignalKind::interrupt())?,
            on(SignalKind::terminate())?,
        ))
    }

    async fn next(&mut self) {
        tokio::select! {
            _ = self.0.recv() => {}
            _ = self.1.recv() => {}
        }
    }
}

/// Serves on `address`, also under `names` (see [`Gate`]), until a signal comes. Then what is being
/// answered is given up, and this returns once the memory of the model is free. A second signal
/// does not wait for that.
pub async fn serve(
    models: ModelHost,
    address: &str,
    port: u16,
    names: &[String],
) -> anyhow::Result<()> {
    let mut signals = Signals::new()?;
    let listener = tokio::net::TcpListener::bind((address, port)).await?;
    let asked_to_stop = async move {
        signals.next().await;
        eprintln!("stopping");
        tokio::spawn(async move {
            signals.next().await;
            std::process::exit(1);
        });
    };
    serve_until(asked_to_stop, listener, models, Gate::new(address, names)).await
}

/// How long the clients have to take their last bytes.
const LAST_BYTES: Duration = Duration::from_secs(1);

async fn serve_until(
    asked_to_stop: impl Future<Output = ()> + Send + 'static,
    listener: tokio::net::TcpListener,
    models: ModelHost,
    gate: Gate,
) -> anyhow::Result<()> {
    let (open, closing) = watch::channel(());
    let mut closed = closing.clone();
    let served = axum::serve(listener, router(models.clone(), gate, closing))
        .with_graceful_shutdown(async move {
            asked_to_stop.await;
            drop(open);
        });
    let overdue = async {
        let _ = closed.changed().await;
        tokio::time::sleep(LAST_BYTES).await;
    };
    tokio::select! {
        served = served.into_future() => served?,
        () = overdue => {}
    }
    models.stop().await;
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

/// Not the client's mistake.
fn server_error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(server_error_body(message))).into_response()
}

fn server_error_body(message: impl Into<String>) -> Value {
    json!({"error": {"message": message.into(), "type": "server_error"}})
}

const STOPPING: &str = "the server is stopping";
/// The engine thread has ended by a bug; the next request starts another one.
const ENGINE_FAILED: &str = "the engine failed; try again";

/// Why no model answers a request. A name that is not served is an error: another model's answer
/// would pass for one of the model that was asked for.
fn refusal_response(refusal: &Refusal) -> Response {
    let (status, message) = match refusal {
        Refusal::NotServed { asked, serves } => (
            StatusCode::NOT_FOUND,
            format!(
                "this server runs {serves}, not {asked}: serve {asked} instead, or ask for {serves}"
            ),
        ),
        Refusal::Unknown { asked } => (
            StatusCode::NOT_FOUND,
            format!("there is no model {asked} here; /v1/models lists those that there are"),
        ),
        Refusal::Unnamed => (
            StatusCode::BAD_REQUEST,
            "no model is loaded: name one of /v1/models".into(),
        ),
        Refusal::Load(e) => {
            eprintln!("error    {e}");
            return gen_error_response(e);
        }
    };
    let body = json!({"error": {
        "message": message,
        "type": "invalid_request_error",
        "param": "model",
        "code": "model_not_found",
    }});
    (status, Json(body)).into_response()
}

/// How a failed request is reported, in OpenAI's error shape: an oversized prompt is the
/// client's mistake (400, `context_length_exceeded`) like any other wrong request, a lack of memory
/// passes (503), anything else is ours (500).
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
        GenErrorKind::InvalidRequest => (
            StatusCode::BAD_REQUEST,
            json!({"error": {"message": e.message, "type": "invalid_request_error"}}),
        ),
        GenErrorKind::OutOfMemory => (
            StatusCode::SERVICE_UNAVAILABLE,
            server_error_body(&e.message),
        ),
        GenErrorKind::Internal => (
            StatusCode::INTERNAL_SERVER_ERROR,
            server_error_body(&e.message),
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
    let body = server_error_body(format!(
        "server busy under memory pressure ({})",
        level.as_str()
    ));
    (StatusCode::SERVICE_UNAVAILABLE, RETRY_LATER, Json(body)).into_response()
}

/// For a request that the engine thread had not begun when it ended: another try will do.
fn engine_failed_503() -> Response {
    let body = server_error_body(ENGINE_FAILED);
    (StatusCode::SERVICE_UNAVAILABLE, RETRY_LATER, Json(body)).into_response()
}

/// A reply without an end, which a program keeps open for as long as it may ask something. When the
/// last of them is gone, whether it said so or not, so is the reason to keep a model in memory.
async fn presence(State(state): State<Arc<AppState>>) -> Response {
    let (events, reply) = unbounded_channel::<Result<Event, Infallible>>();
    state.present.fetch_add(1, Ordering::AcqRel);
    let mut closing = state.closing.clone();
    tokio::spawn(async move {
        tokio::select! {
            () = events.closed() => {}
            _ = closing.changed() => return, // ends the reply, which the server would wait for
        }
        if state.present.fetch_sub(1, Ordering::AcqRel) == 1 {
            tokio::time::sleep(COMES_BACK).await;
            if state.present.load(Ordering::Acquire) == 0 {
                state.host.unload().await;
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(reply))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn list_models(State(state): State<Arc<AppState>>) -> Response {
    let models = match state.host.list() {
        Ok(models) => models,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    };
    let data: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": 0,
                "owned_by": "sydrix",
                "context_length": m.context,
                "sydrix_file": m.file,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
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

/// The fields we act on, and what else is in the body.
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
    #[serde(flatten)]
    others: serde_json::Map<String, Value>,
}

type AsksForNothing = fn(&Value) -> bool;

/// Fields that would change the answer if we acted on them, and whether a value asks for nothing
/// but what everybody gets. Without a word about them the client would take the answer for one that
/// it is not, such as JSON after its schema. All others are ignored: some clients send fields that
/// only their own service knows (`store`, `user`, `prompt_cache_key`).
const UNSUPPORTED: &[(&str, AsksForNothing)] = &[
    ("response_format", |v| v["type"] == "text"),
    ("parallel_tool_calls", |v| *v == true),
    ("logprobs", |v| *v == false),
    ("top_logprobs", |v| v.as_f64() == Some(0.0)),
    ("frequency_penalty", |v| v.as_f64() == Some(0.0)),
    ("presence_penalty", |v| v.as_f64() == Some(0.0)),
    ("logit_bias", |v| *v == json!({})),
    ("functions", |v| *v == json!([])),
    ("function_call", |v| *v == "auto" || *v == "none"),
    ("modalities", |v| *v == json!(["text"])),
    ("audio", |_| false),
    ("web_search_options", |_| false),
    // Of llama.cpp and vLLM: more ways to ask for a form of the answer.
    ("grammar", |_| false),
    ("json_schema", |_| false),
    ("structured_outputs", |_| false),
    ("guided_json", |_| false),
    ("guided_regex", |_| false),
    ("guided_choice", |_| false),
    ("guided_grammar", |_| false),
];

impl CompletionRequest {
    /// The field that asks for something that this server does not do, and what it says about it.
    fn unsupported(&self) -> Option<(&'static str, &'static str)> {
        if self.n.is_some_and(|n| n != 1) {
            return Some(("n", "only n = 1 is supported"));
        }
        if !(self.tool_choice.as_ref()).is_none_or(|v| *v == "auto" || *v == "none") {
            let message = "only \"auto\" and \"none\" are supported; the model decides which tools \
                           it calls";
            return Some(("tool_choice", message));
        }
        let asks = |name: &str, nothing: AsksForNothing| {
            (self.others.get(name)).is_some_and(|v| !v.is_null() && !nothing(v))
        };
        let (name, _) = (UNSUPPORTED.iter()).find(|(name, nothing)| asks(name, *nothing))?;
        Some((name, "this server does not support it; leave it out"))
    }

    /// What the request says about sampling, and `base` for the rest.
    fn sampling(&self, base: &Sampling) -> Sampling {
        Sampling {
            temperature: self.temperature.unwrap_or(base.temperature),
            top_p: self.top_p.unwrap_or(base.top_p),
            top_k: self.top_k.unwrap_or(base.top_k),
            min_p: self.min_p.unwrap_or(base.min_p),
            repetition_penalty: self.repetition_penalty.unwrap_or(base.repetition_penalty),
            seed: self.seed.unwrap_or(base.seed),
        }
    }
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
    if messages.is_empty() {
        return Err("messages: there has to be at least one".into());
    }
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
    let req: CompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad request body: {e}")),
    };
    if let Some((param, why)) = req.unsupported() {
        let body = json!({"error": {
            "message": format!("{param}: {why}"),
            "type": "invalid_request_error",
            "param": param,
        }});
        return (StatusCode::BAD_REQUEST, Json(body)).into_response();
    }
    if let Err(e) = req.sampling(&Sampling::default()).check() {
        return error(StatusCode::BAD_REQUEST, e.message);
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

    let kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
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

    // Only a request that is right may change the model. It keeps the model until the engine thread
    // has the request, and not while it is answered: the next model waits for that thread anyway.
    let worker = match state.host.model(req.model.as_deref()).await {
        Ok(worker) => worker,
        Err(refusal) => return refusal_response(&refusal),
    };
    let level = worker.watchdog_level();
    if level >= WatchdogLevel::Throttle {
        return memory_pressure_503(level);
    }
    let card = &worker.model.card;
    let base = if thinking {
        card.sampling.think
    } else {
        card.sampling.no_think.unwrap_or(card.sampling.think)
    };
    let sampling = req.sampling(&Sampling {
        temperature: base.temperature,
        top_p: base.top_p,
        top_k: base.top_k,
        min_p: base.min_p,
        seed: now() ^ 0x5DEE_CE66,
        ..Sampling::default()
    });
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
    if worker.chat(request).is_err() {
        return engine_failed_503();
    }
    let model = req.model.unwrap_or_else(|| card.model.id.clone());
    drop(worker);
    let id = format!("chatcmpl-{}", state.next_id.fetch_add(1, Ordering::Relaxed));
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    if req.stream {
        stream_response(rx, id, model, include_usage, state.closing.clone()).await
    } else {
        full_response(rx, id, model).await
    }
}

/// Logs one finished request on stderr.
fn log_done(id: &str, finish: FinishReason, u: &Usage) {
    let rate = |n: u32, s: f64| if s > 0.0 { f64::from(n) / s } else { 0.0 };
    let drafts = match u.drafted_tokens {
        0 => String::new(),
        n => format!(" ({} of {n} drafts right)", u.right_drafts),
    };
    eprintln!(
        "{id}: prompt {} ({} cached, prefill {} at {:.0} tok/s) + {} generated at {:.1} tok/s{drafts} -> {:?}",
        u.prompt_tokens,
        u.cached_tokens,
        u.prompt_tokens - u.cached_tokens,
        rate(u.prompt_tokens - u.cached_tokens, u.prefill_seconds),
        u.completion_tokens,
        rate(u.completion_tokens, u.decode_seconds),
        finish
    );
}

/// Answers with a stream once the prompt is known to fit. Until then nothing has been sent, so a
/// request that is refused gets the status that clients act on: an agent shortens its conversation
/// after a 400 `context_length_exceeded`, but may see only the text of an error inside a stream.
async fn stream_response(
    mut rx: UnboundedReceiver<GenEvent>,
    id: String,
    model: String,
    include_usage: bool,
    mut closing: watch::Receiver<()>,
) -> Response {
    let first = match rx.recv().await {
        Some(GenEvent::Error(e)) => {
            eprintln!("{id}: error: {e}");
            return gen_error_response(&e);
        }
        None => return engine_failed_503(),
        first => first,
    };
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
        let mut next = first;
        loop {
            let Some(ev) = next else {
                eprintln!("{id}: error: {ENGINE_FAILED}");
                send(server_error_body(ENGINE_FAILED));
                break;
            };
            let ok = match ev {
                GenEvent::Started => true,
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
                GenEvent::Output(OutputEvent::Arguments(t)) => {
                    let more =
                        json!({"index": calls.saturating_sub(1), "function": {"arguments": t}});
                    send(chunk(json!({"tool_calls": [more]}), None))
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
            next = tokio::select! {
                next = rx.recv() => next,
                // While the prompt is read there is nothing to send that would tell.
                () = out_tx.closed() => return,
                _ = closing.changed() => {
                    send(server_error_body(STOPPING));
                    break;
                }
            };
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
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut started = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Started => started = true,
            GenEvent::Output(OutputEvent::Reasoning(t)) => reasoning.push_str(&t),
            GenEvent::Output(OutputEvent::Content(t)) => content.push_str(&t),
            GenEvent::Output(OutputEvent::ToolCall(c)) => calls.push(c),
            GenEvent::Output(OutputEvent::Arguments(t)) => {
                if let Some(call) = calls.last_mut() {
                    call.arguments.push_str(&t);
                }
            }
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
                    let request = id.trim_start_matches("chatcmpl-");
                    let calls = calls.iter().enumerate().map(|(i, c)| {
                        json!({
                            "id": format!("call_{request}_{i}"),
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        })
                    });
                    message["tool_calls"] = calls.collect();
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
    eprintln!("{id}: error: {ENGINE_FAILED}");
    if started {
        // Perhaps because of this very request.
        return server_error(StatusCode::INTERNAL_SERVER_ERROR, ENGINE_FAILED);
    }
    engine_failed_503()
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    use super::*;
    use crate::testing;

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
            message: "prompt is too long: 9000 tokens; the context is 4096".into(),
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

    /// A stream of a server that does not stop.
    async fn stream(events: UnboundedReceiver<GenEvent>) -> Response {
        let (open, closing) = watch::channel(());
        std::mem::forget(open);
        stream_response(events, "chatcmpl-1".into(), "m".into(), true, closing).await
    }

    #[tokio::test]
    async fn a_stream_is_refused_before_it_starts() {
        for (kind, status) in [
            (GenErrorKind::ContextOverflow, StatusCode::BAD_REQUEST),
            (GenErrorKind::OutOfMemory, StatusCode::SERVICE_UNAVAILABLE),
            (GenErrorKind::Internal, StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let (tx, rx) = unbounded_channel();
            let _ = tx.send(GenEvent::Error(gen_error(kind)));
            let resp = stream(rx).await;
            assert_eq!(resp.status(), status);
        }
    }

    #[tokio::test]
    async fn a_stream_that_started_sends_everything() -> Result<(), String> {
        let (tx, rx) = unbounded_channel();
        for ev in [
            GenEvent::Started,
            GenEvent::Output(OutputEvent::Content("one".into())),
            GenEvent::Output(OutputEvent::Content("two".into())),
            GenEvent::Done {
                finish: FinishReason::Stop,
                usage: Usage::default(),
            },
        ] {
            let _ = tx.send(ev);
        }
        let resp = stream(rx).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&body);
        let at = |what: &str| text.find(what).ok_or(format!("no {what} in {text}"));
        assert!(at("\"one\"")? < at("\"two\"")?);
        assert!(at("\"two\"")? < at("\"stop\"")?);
        assert!(at("\"stop\"")? < at("[DONE]")?);
        Ok(())
    }

    /// A server that is only asked who is there, and what its worker is told.
    fn state() -> anyhow::Result<(
        Arc<AppState>,
        watch::Sender<()>,
        std::sync::mpsc::Receiver<()>,
    )> {
        let (told, unloads) = std::sync::mpsc::channel();
        let model = crate::card::ResolvedModel::named("a")?;
        let worker = crate::worker::Worker::with_thread(model, move |jobs| {
            while let Ok(job) = jobs.recv() {
                if matches!(job, crate::worker::Job::Unload) {
                    let _ = told.send(());
                }
            }
        });
        let (open, closing) = watch::channel(());
        let state = AppState {
            host: ModelHost::fixed(worker, crate::worker::WorkerOptions::default()),
            gate: Gate::default(),
            next_id: AtomicU64::new(1),
            present: AtomicUsize::new(0),
            closing,
        };
        Ok((Arc::new(state), open, unloads))
    }

    #[tokio::test(start_paused = true)]
    async fn the_model_goes_when_the_last_program_has_left() -> anyhow::Result<()> {
        let (state, _open, unloads) = state()?;
        let wait = || tokio::time::sleep(COMES_BACK * 2);
        let first = presence(State(Arc::clone(&state))).await;
        let second = presence(State(Arc::clone(&state))).await;
        drop(first);
        wait().await;
        assert!(unloads.try_recv().is_err(), "another one is still there");
        drop(second);
        tokio::time::sleep(COMES_BACK / 2).await;
        let back = presence(State(Arc::clone(&state))).await;
        wait().await;
        assert!(unloads.try_recv().is_err(), "it came back in time");
        drop(back);
        wait().await;
        assert!(unloads.recv_timeout(Duration::from_secs(5)).is_ok());
        Ok(())
    }

    #[tokio::test]
    async fn an_open_presence_does_not_keep_the_server_from_stopping() -> anyhow::Result<()> {
        let (state, open, _unloads) = state()?;
        let reply = presence(State(state)).await;
        drop(open);
        let end = axum::body::to_bytes(reply.into_body(), 1 << 10);
        tokio::time::timeout(Duration::from_secs(5), end).await??;
        Ok(())
    }

    #[test]
    fn a_refusal_has_the_status_that_fits_its_reason() {
        let asked = || "mellum".to_string();
        let status = |r| refusal_response(&r).status();
        let serves = "ling".into();
        assert_eq!(
            status(Refusal::NotServed {
                asked: asked(),
                serves
            }),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            status(Refusal::Unknown { asked: asked() }),
            StatusCode::NOT_FOUND
        );
        assert_eq!(status(Refusal::Unnamed), StatusCode::BAD_REQUEST);
        assert_eq!(
            status(Refusal::Load(gen_error(GenErrorKind::OutOfMemory))),
            StatusCode::SERVICE_UNAVAILABLE
        );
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

    /// A server on a port of its own, with an engine that has a tiny model.
    struct Served {
        address: std::net::SocketAddr,
        stop: tokio::sync::oneshot::Sender<()>,
        done: tokio::task::JoinHandle<anyhow::Result<()>>,
        host: ModelHost,
    }

    async fn served() -> anyhow::Result<Served> {
        let worker = tokio::task::spawn_blocking(|| testing::worker(testing::Tiny::Attention));
        let host = ModelHost::fixed(worker.await??, testing::options());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
        let address = listener.local_addr()?;
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let stopped = async {
            let _ = stopped.await;
        };
        let gate = Gate::new("127.0.0.1", &[]);
        let done = tokio::spawn(serve_until(stopped, listener, host.clone(), gate));
        Ok(Served {
            address,
            stop,
            done,
            host,
        })
    }

    impl Served {
        /// A connection on which the request has been sent.
        async fn send(&self, headers: &str, body: &str) -> anyhow::Result<TcpStream> {
            let mut connection = TcpStream::connect(self.address).await?;
            let host = if headers.to_lowercase().contains("host:") {
                String::new()
            } else {
                format!("Host: {}\r\n", self.address)
            };
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n{host}{headers}Connection: close\r\n\
                 Content-Length: {}\r\n\r\n{body}",
                body.len()
            );
            connection.write_all(request.as_bytes()).await?;
            Ok(connection)
        }

        /// Status and everything after it.
        async fn ask(&self, headers: &str, body: &Value) -> anyhow::Result<(u16, String)> {
            let mut connection = self.send(headers, &body.to_string()).await?;
            let mut reply = String::new();
            let all = connection.read_to_string(&mut reply);
            tokio::time::timeout(Duration::from_secs(60), all).await??;
            let status = reply.split(' ').nth(1).and_then(|s| s.parse().ok());
            Ok((status.ok_or(anyhow::anyhow!("no status: {reply}"))?, reply))
        }
    }

    /// `more` on top of a short question.
    fn question(more: &Value) -> Value {
        let mut body = json!({
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0,
        });
        if let (Some(body), Some(more)) = (body.as_object_mut(), more.as_object()) {
            body.extend(more.clone());
        }
        body
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn what_a_request_asks_for_is_done_or_refused() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let server = served().await?;
        let schema = json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {}}});
        let named = json!({"type": "function", "function": {"name": "f"}});
        for (field, value) in [
            ("response_format", schema),
            ("response_format", json!({"type": "json_object"})),
            ("tool_choice", json!("required")),
            ("tool_choice", named),
            ("parallel_tool_calls", json!(false)),
            ("logprobs", json!(true)),
            ("top_logprobs", json!(3)),
            ("frequency_penalty", json!(0.5)),
            ("presence_penalty", json!(-1)),
            ("logit_bias", json!({"5": 10})),
            ("functions", json!([{"name": "f"}])),
            ("function_call", json!({"name": "f"})),
            ("modalities", json!(["text", "audio"])),
            ("audio", json!({"voice": "alloy"})),
            ("web_search_options", json!({})),
            ("grammar", json!("root ::= \"a\"")),
            ("json_schema", json!({})),
            ("structured_outputs", json!({"json": {}})),
            ("guided_json", json!({})),
            ("guided_regex", json!("a+")),
            ("guided_choice", json!(["a"])),
            ("guided_grammar", json!("x")),
            ("n", json!(2)),
            ("temperature", json!(-1)),
            ("temperature", json!(1e300)),
            ("top_p", json!(0)),
            ("top_p", json!(1.5)),
            ("min_p", json!(2)),
            ("repetition_penalty", json!(0)),
            ("messages", json!([])),
        ] {
            let (status, reply) = server.ask("", &question(&json!({field: value}))).await?;
            assert_eq!(status, 400, "{field}: {reply}");
            assert!(reply.contains(field), "{field}: {reply}");
            assert!(reply.contains("invalid_request_error"), "{field}: {reply}");
        }
        // What pi sends, what the OpenAI client may, and all of the above where they ask for nothing.
        for more in [
            json!({"chat_template_kwargs": {"enable_thinking": false}, "store": false}),
            json!({"prompt_cache_key": "a", "prompt_cache_retention": "24h", "user": "u"}),
            json!({"metadata": {"a": "b"}, "service_tier": "auto", "reasoning_effort": "low"}),
            json!({"stream_options": null, "stop": null, "seed": 1, "top_k": 5, "tools": []}),
            json!({"tools": [{"type": "function", "function": {
                "name": "f", "parameters": {"type": "object", "properties": {"z": {}, "a": {}}}}}],
                "tool_choice": "auto", "parallel_tool_calls": true}),
            json!({"response_format": {"type": "text"}, "logprobs": false, "top_logprobs": null,
                "frequency_penalty": 0, "presence_penalty": 0.0, "logit_bias": {},
                "functions": null, "function_call": "none", "modalities": ["text"],
                "audio": null, "n": 1, "tool_choice": "none", "guided_json": null}),
        ] {
            let (status, reply) = server.ask("", &question(&more)).await?;
            assert_eq!(status, 200, "{more}: {reply}");
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn web_pages_get_no_answer() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let server = served().await?;
        let body = question(&json!({}));
        for headers in [
            "Host: evil.example\r\n",
            "Origin: https://evil.example\r\nContent-Type: text/plain\r\n",
            "Origin: null\r\n",
            "Sec-Fetch-Site: cross-site\r\n",
        ] {
            let (status, reply) = server.ask(headers, &body).await?;
            assert_eq!(status, 403, "{headers}: {reply}");
        }
        for headers in ["", "Origin: http://localhost:3000\r\n"] {
            let (status, reply) = server.ask(headers, &body).await?;
            assert_eq!(status, 200, "{headers}: {reply}");
        }
        Ok(())
    }

    /// A question whose prompt takes the tiny model a while.
    fn long_question(stream: bool) -> Value {
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(300);
        let messages = json!([{"role": "user", "content": text}]);
        question(&json!({"messages": messages, "stream": stream}))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_that_leaves_takes_its_request_with_it() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let server = served().await?;
        let started = std::time::Instant::now();
        server.ask("", &long_question(false)).await?;
        let whole = started.elapsed();
        for stream in [false, true] {
            // A new beginning, so that nothing of it is in the cache.
            let mut body = long_question(stream);
            body["messages"][0]["role"] = json!(format!("user{stream}"));
            let connection = server.send("", &body.to_string()).await?;
            tokio::time::sleep(whole / 4).await;
            drop(connection);
            // The next one is answered long before the other would have been read. What was read of
            // it is still there.
            let (status, reply) = server.ask("", &body_without_stream(&body)).await?;
            assert_eq!(status, 200, "{reply}");
            let usage: Value = reply
                .split_once("\"usage\":")
                .and_then(|(_, usage)| serde_json::from_str(usage.strip_suffix('}')?).ok())
                .ok_or(anyhow::anyhow!("no usage: {reply}"))?;
            let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
            let prompt = usage["prompt_tokens"].as_u64();
            assert!(
                cached > Some(0) && cached < prompt,
                "stream {stream}: {usage}"
            );
        }
        Ok(())
    }

    fn body_without_stream(body: &Value) -> Value {
        let mut body = body.clone();
        body["stream"] = json!(false);
        body
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_server_stops_while_it_answers() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        for stream in [false, true] {
            let server = served().await?;
            let body = question(&json!({"max_tokens": 16000, "stream": stream}));
            let mut connection = server.send("", &body.to_string()).await?;
            if stream {
                // The first words are there.
                let mut some = [0; 512];
                assert!(connection.read(&mut some).await? > 0);
            } else {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            let asked = std::time::Instant::now();
            let _ = server.stop.send(());
            tokio::time::timeout(Duration::from_secs(10), server.done).await???;
            assert!(
                asked.elapsed() < Duration::from_secs(3),
                "{:?}",
                asked.elapsed()
            );
            let mut rest = String::new();
            connection.read_to_string(&mut rest).await?;
            assert!(rest.contains(STOPPING), "stream {stream}: {rest}");
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn after_the_engine_failed_the_next_request_is_answered() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let server = served().await?;
        let body = question(&json!({}));
        assert_eq!(server.ask("", &body).await?.0, 200);
        let worker = server.host.model(None).await;
        let worker = worker.map_err(|r| anyhow::anyhow!("{r:?}"))?;
        tokio::task::block_in_place(|| worker.kill());
        drop(worker);
        let (status, reply) = server.ask("", &body).await?;
        assert_eq!(status, 200, "{reply}");
        Ok(())
    }

    #[tokio::test]
    async fn a_reply_that_the_engine_does_not_end_is_an_error() -> anyhow::Result<()> {
        let cut = |events: Vec<GenEvent>| {
            let (tx, rx) = unbounded_channel();
            for event in events {
                let _ = tx.send(event);
            }
            rx
        };
        let begun = || {
            let word = GenEvent::Output(OutputEvent::Content("one".into()));
            cut(vec![GenEvent::Started, word])
        };
        let whole = |rx| full_response(rx, "chatcmpl-1".into(), "m".into());
        assert_eq!(whole(begun()).await.status(), 500);
        // One that had not begun is worth another try.
        for reply in [whole(cut(vec![])).await, stream(cut(vec![])).await] {
            assert_eq!(reply.status(), 503);
            assert!(reply.headers().contains_key(header::RETRY_AFTER));
        }
        let reply = stream(begun()).await;
        assert_eq!(reply.status(), 200);
        let body = axum::body::to_bytes(reply.into_body(), 1 << 20).await?;
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("\"error\""), "{text}");
        assert!(!text.contains("\"stop\""), "{text}");
        Ok(())
    }
}
