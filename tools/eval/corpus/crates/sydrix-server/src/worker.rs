//! The engine worker: one thread owns the runtime, model and a single session (P1 serves one
//! conversation at a time, development-plan.md §3.3), and runs chat requests in arrival order.
//!
//! Prefix KV reuse: the session's token history is compared with each new prompt; the longest
//! common prefix stays in the KV cache (`truncate`), only the rest is prefilled (c-abi.md §4.3).
//! pi resends the whole conversation every turn, so this is what makes multi-turn cheap.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use anyhow::Context;
use sydrix::{
    ErrorKind, GenerateOptions, LoadOptions, Profile, Runtime, RuntimeOptions, Sampling,
    SessionOptions, WatchdogLevel,
};
use sydrix_chat::{ChatModel, Detokenizer, OutputEvent, OutputParser, RenderOptions};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::card::ResolvedModel;
use crate::stop::StopMatcher;

/// Generation limits and sampling for one request.
#[derive(Debug, Clone)]
pub struct GenParams {
    pub sampling: Sampling,
    /// Completion token limit; `None` = until a stop token or the context is full.
    pub max_tokens: Option<u32>,
    /// Stop strings in the visible content (OpenAI `stop`).
    pub stop: Vec<String>,
}

pub struct ChatRequest {
    pub messages: minijinja::Value,
    pub render: RenderOptions,
    pub params: GenParams,
    pub events: UnboundedSender<GenEvent>,
}

/// Raw completion (no chat template): the smoke test.
pub struct RawRequest {
    pub prompt: String,
    pub params: GenParams,
    pub events: UnboundedSender<GenEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    /// Stopped by the memory pressure watchdog (ADR-007 ④).
    MemoryPressure,
    /// The client went away.
    Cancelled,
}

impl FinishReason {
    pub fn as_openai(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::MemoryPressure => "memory_pressure",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: u32,
    /// Prompt tokens reused from the KV cache (not prefilled again).
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    Output(OutputEvent),
    Done { finish: FinishReason, usage: Usage },
    Error(GenError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenErrorKind {
    /// The prompt does not fit the session's context: the client's request is at fault.
    ContextOverflow,
    /// Anything else that went wrong while serving the request.
    Internal,
}

/// Why a request failed. The message names no CLI flag: each front end adds its own hint.
#[derive(Debug, Clone)]
pub struct GenError {
    pub kind: GenErrorKind,
    pub message: String,
}

impl GenError {
    fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: GenErrorKind::Internal,
            message: message.into(),
        }
    }

    /// Classifies what `State::generate` returned.
    fn from_anyhow(e: &anyhow::Error) -> Self {
        let kind = if e.downcast_ref::<ContextOverflow>().is_some() {
            GenErrorKind::ContextOverflow
        } else {
            GenErrorKind::Internal
        };
        Self {
            kind,
            message: format!("{e:#}"),
        }
    }
}

impl std::fmt::Display for GenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// The prompt has no room left to generate in; carried through `anyhow` so the worker can tell
/// it from other failures without matching on text.
#[derive(Debug)]
struct ContextOverflow {
    prompt_tokens: usize,
    context: usize,
}

impl std::fmt::Display for ContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt is {} tokens; the context is {}",
            self.prompt_tokens, self.context
        )
    }
}

impl std::error::Error for ContextOverflow {}

enum Job {
    Chat(ChatRequest),
    Raw(RawRequest),
}

/// Handle to the worker thread; cheap to clone.
#[derive(Clone)]
pub struct Worker {
    jobs: UnboundedSender<Job>,
    pub model: Arc<ResolvedModel>,
    pub max_context: u32,
    /// Compute units in use when the worker became ready.
    pub units: sydrix::Units,
    watchdog_level: Arc<AtomicU8>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerOptions {
    /// Resource profile of the engine runtime (memory budget, pacing).
    pub profile: sydrix::Profile,
    /// 0 = the card's context for `profile`.
    pub max_context: u32,
    /// Seconds to wait for the machine-wide GPU heavy-task slot (0 = `$SYDRIX_MEMORY_WAIT` or 0).
    pub memory_wait_seconds: u32,
    /// Sharing prefill with the Neural Engine.
    pub ane: sydrix::AneWeights,
}

impl Worker {
    /// Loads the model on a new thread; returns once it is ready (or failed).
    pub fn start(model: ResolvedModel, options: &WorkerOptions) -> anyhow::Result<Self> {
        let allow_clamp = options.max_context == 0;
        let requested_context = if options.max_context > 0 {
            options.max_context
        } else {
            model.card.profiles.get(options.profile).max_context
        };
        let (jobs_tx, jobs_rx) = unbounded_channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let watchdog_level = Arc::new(AtomicU8::new(WatchdogLevel::Normal as u8));
        let model = Arc::new(model);
        let engine = EngineThread {
            model: Arc::clone(&model),
            runtime: RuntimeOptions {
                profile: options.profile,
                memory_wait_seconds: options.memory_wait_seconds,
                ..RuntimeOptions::default()
            },
            load: LoadOptions {
                ane: options.ane,
                ..LoadOptions::default()
            },
            session: SessionOptions {
                max_context: requested_context,
                allow_clamp_context: allow_clamp,
                ..SessionOptions::default()
            },
            watchdog_level: Arc::clone(&watchdog_level),
        };
        std::thread::Builder::new()
            .name("sydrix-engine".into())
            .spawn(move || engine.run(jobs_rx, ready_tx))
            .context("spawning the engine thread")?;
        let (max_context, units) = ready_rx
            .recv()
            .context("engine thread exited during load")??;
        Ok(Self {
            jobs: jobs_tx,
            model,
            max_context,
            units,
            watchdog_level,
        })
    }

    pub fn watchdog_level(&self) -> WatchdogLevel {
        WatchdogLevel::from_u8(self.watchdog_level.load(Ordering::Acquire))
    }

    pub fn chat(&self, request: ChatRequest) -> anyhow::Result<()> {
        self.jobs
            .send(Job::Chat(request))
            .map_err(|_| anyhow::anyhow!("engine thread has stopped"))
    }

    pub fn raw(&self, request: RawRequest) -> anyhow::Result<()> {
        self.jobs
            .send(Job::Raw(request))
            .map_err(|_| anyhow::anyhow!("engine thread has stopped"))
    }
}

/// Length of the longest common prefix.
fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

struct State<'m, 'c> {
    session: sydrix::Session<'m>,
    /// Tokens currently in the session's KV cache (prompt + generated).
    history: Vec<i32>,
    chat: &'c ChatModel,
    max_context: usize,
    /// `SYDRIX_DEBUG_TOKENS=1`: log every generated token on stderr.
    debug_tokens: bool,
}

/// What the engine thread needs to build the runtime, model and session, and to rebuild them after
/// a memory release.
struct EngineThread {
    model: Arc<ResolvedModel>,
    runtime: RuntimeOptions,
    load: LoadOptions,
    session: SessionOptions,
    watchdog_level: Arc<AtomicU8>,
}

impl EngineThread {
    /// The runtime with its watchdog reporting to `watchdog_level`, and the chat side of the model.
    fn setup(&self) -> anyhow::Result<(Runtime, ChatModel)> {
        let dir = &self.model.dir;
        let chat = ChatModel::load(dir, self.model.card.chat_format()?)
            .with_context(|| format!("loading tokenizer / template from {}", dir.display()))?;
        let mut rt = Runtime::new(&self.runtime)?;
        if let Ok(stats) = rt.stats(false) {
            self.watchdog_level
                .store(stats.watchdog_level as u8, Ordering::Release);
        }
        let level_out = Arc::clone(&self.watchdog_level);
        rt.set_memory_callback(move |level, pressure, reason| {
            level_out.store(level as u8, Ordering::Release);
            if level > WatchdogLevel::Normal {
                eprintln!(
                    "[memory watchdog] {} (pressure: {}): {}",
                    level.as_str(),
                    pressure.as_str(),
                    reason
                );
            } else {
                eprintln!("[memory watchdog] returned to normal");
            }
        });
        Ok((rt, chat))
    }

    /// Serves jobs until the channel closes; `ready` gets the context size, or why loading failed.
    fn run(
        self,
        mut jobs: UnboundedReceiver<Job>,
        ready: std::sync::mpsc::Sender<anyhow::Result<(u32, sydrix::Units)>>,
    ) {
        let (rt, chat) = match self.setup() {
            Ok(v) => v,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        let debug_tokens = std::env::var_os("SYDRIX_DEBUG_TOKENS").is_some_and(|v| v == "1");
        let mut ready = Some(ready);
        let mut pending_job: Option<Job> = None;

        // Outer reload loop: on L3 release, Session (and in companion mode, Model too) drop at the end
        // of the inner scope to hand memory back to macOS immediately (ADR-007 ④).
        loop {
            let engine_model = match rt
                .load_model(&self.model.sdx, &self.load)
                .with_context(|| format!("loading {}", self.model.sdx.display()))
            {
                Ok(m) => m,
                Err(e) => {
                    if let Some(tx) = ready.take() {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    if let Some(job) = pending_job.take() {
                        send_job_error(job, format!("{e:#}"));
                    }
                    // Wait for the next job before retrying load.
                    match jobs.blocking_recv() {
                        Some(job) => {
                            pending_job = Some(job);
                            continue;
                        }
                        None => return,
                    }
                }
            };

            // Dedicated keeps Model resident across L3 session releases; companion unloads Model too.
            loop {
                let session = match engine_model.session(&self.session) {
                    Ok(s) => s,
                    Err(e) => {
                        let err = anyhow::Error::from(e).context("creating the session");
                        if let Some(tx) = ready.take() {
                            let _ = tx.send(Err(err));
                            return;
                        }
                        if let Some(job) = pending_job.take() {
                            send_job_error(job, format!("{err:#}"));
                        }
                        if self.runtime.profile == Profile::Companion {
                            break;
                        }
                        match jobs.blocking_recv() {
                            Some(job) => {
                                pending_job = Some(job);
                                continue;
                            }
                            None => return,
                        }
                    }
                };
                let actual_context = session.max_context();
                if let Some(tx) = ready.take() {
                    let info = engine_model.info().map_err(anyhow::Error::from);
                    let _ = tx.send(info.map(|i| (actual_context, i.placed_units)));
                }
                let mut state = State {
                    session,
                    history: Vec::new(),
                    chat: &chat,
                    max_context: actual_context as usize,
                    debug_tokens,
                };

                loop {
                    let job = match pending_job.take() {
                        Some(j) => j,
                        None => match jobs.blocking_recv() {
                            Some(j) => j,
                            None => return,
                        },
                    };
                    let (events, result) = match job {
                        Job::Chat(req) => {
                            let events = req.events.clone();
                            (events, state.chat_job(req))
                        }
                        Job::Raw(req) => {
                            let events = req.events.clone();
                            (events, state.raw_job(req))
                        }
                    };
                    if let Err(e) = result {
                        let error = GenError::from_anyhow(&e);
                        // An oversized prompt is rejected before the session is touched, so
                        // the cached prefix stays valid for the next request.
                        if error.kind != GenErrorKind::ContextOverflow {
                            state.history.clear();
                            let _ = state.session.truncate(0);
                        }
                        let _ = events.send(GenEvent::Error(error));
                    }
                    if WatchdogLevel::from_u8(self.watchdog_level.load(Ordering::Acquire))
                        == WatchdogLevel::Release
                    {
                        // Drop Session immediately to release KV cache back to Metal/ledger.
                        break;
                    }
                }
                drop(state);
                if self.runtime.profile == Profile::Companion {
                    // Drop engine_model too to release mapped weights.
                    break;
                }
                // Wait for the next request after pressure subsides (or channel closes).
                match jobs.blocking_recv() {
                    Some(job) => pending_job = Some(job),
                    None => return,
                }
            }
            // Companion unloaded Model on L3: unmap weights before waiting for the next job.
            drop(engine_model);
            match jobs.blocking_recv() {
                Some(job) => pending_job = Some(job),
                None => return,
            }
        }
    }
}

fn send_job_error(job: Job, message: String) {
    let events = match job {
        Job::Chat(req) => req.events,
        Job::Raw(req) => req.events,
    };
    let _ = events.send(GenEvent::Error(GenError::internal(message)));
}

/// Raw completion: every piece of text is content.
struct PassThrough;

impl OutputParser for PassThrough {
    fn push(&mut self, text: &str) -> Vec<OutputEvent> {
        vec![OutputEvent::Content(text.to_string())]
    }
    fn finish(&mut self) -> Vec<OutputEvent> {
        Vec::new()
    }
}

impl State<'_, '_> {
    fn chat_job(&mut self, req: ChatRequest) -> anyhow::Result<()> {
        let (_, prompt) = self.chat.prompt_tokens(&req.messages, &req.render)?;
        let mut parser = (self.chat.format.parser)();
        self.generate(&prompt, &req.params, &req.events, parser.as_mut())
    }

    fn raw_job(&mut self, req: RawRequest) -> anyhow::Result<()> {
        let prompt = self.chat.tokenizer.encode(&req.prompt)?;
        self.generate(&prompt, &req.params, &req.events, &mut PassThrough)
    }

    /// Prefills `prompt` (reusing the cached prefix) and generates until a stop condition; the
    /// text goes through `parser` (the chat format) and its events are streamed out.
    fn generate(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        events: &UnboundedSender<GenEvent>,
        parser: &mut dyn OutputParser,
    ) -> anyhow::Result<()> {
        if prompt.is_empty() {
            anyhow::bail!("empty prompt");
        }
        if prompt.len() >= self.max_context {
            return Err(ContextOverflow {
                prompt_tokens: prompt.len(),
                context: self.max_context,
            }
            .into());
        }
        let mut usage = Usage {
            prompt_tokens: prompt.len() as u32,
            ..Usage::default()
        };

        // Prefix reuse. Keeping the whole prompt is fine: generate recomputes the last kept token.
        let t0 = Instant::now();
        let keep = common_prefix(&self.history, prompt);
        self.session.truncate(keep)?;
        self.history.truncate(keep);
        if keep < prompt.len() {
            if let Err(e) = self.session.prefill(&prompt[keep..]) {
                if e.kind == ErrorKind::MemoryPressure {
                    self.history.clear();
                    usage.cached_tokens = keep as u32;
                    usage.prefill_seconds = t0.elapsed().as_secs_f64();
                    let _ = events.send(GenEvent::Done {
                        finish: FinishReason::MemoryPressure,
                        usage,
                    });
                    return Ok(());
                }
                return Err(e.into());
            }
            self.history.extend_from_slice(&prompt[keep..]);
        }
        usage.cached_tokens = keep as u32;
        usage.prefill_seconds = t0.elapsed().as_secs_f64();

        let mut saw_tool_call = false;
        let mut emit = |evs: Vec<OutputEvent>| {
            for ev in evs {
                saw_tool_call |= matches!(ev, OutputEvent::ToolCall(_));
                // A closed channel is noticed by `events.is_closed()` after every token.
                let _ = events.send(GenEvent::Output(ev));
            }
        };
        let mut detok = Detokenizer::new();
        let mut matcher = StopMatcher::new(&params.stop);
        let t1 = Instant::now();
        // Why the callback stopped generation (stop string, client gone), and what went wrong in
        // it. The engine reports those as "callback"; stop tokens, the token limit and the full
        // context it reports itself.
        let mut stopped: Option<FinishReason> = None;
        let mut failure: Option<anyhow::Error> = None;
        let options = GenerateOptions {
            sampling: params.sampling,
            max_tokens: params.max_tokens.unwrap_or(u32::MAX),
            stop_tokens: &self.chat.stop_tokens,
        };
        let mut finish = if events.is_closed() {
            FinishReason::Cancelled
        } else {
            // One engine call for the whole completion; the callback sees each accepted token
            // (the stop token too) after it is in the engine's history, so `self.history` stays
            // equal to it whatever ends the loop.
            let (history, chat, debug_tokens) = (&mut self.history, self.chat, self.debug_tokens);
            let generated = self.session.generate(&options, |token| {
                if debug_tokens {
                    match chat.tokenizer.decode(&[token]) {
                        Ok(text) => eprintln!("[token] {token} {text:?}"),
                        Err(e) => {
                            failure = Some(e.into());
                            return ControlFlow::Break(());
                        }
                    }
                }
                history.push(token);
                usage.completion_tokens += 1;
                if chat.stop_tokens.contains(&token) {
                    return ControlFlow::Break(());
                }
                let text = match detok.push(&chat.tokenizer, token) {
                    Ok(text) => text,
                    Err(e) => {
                        failure = Some(e.into());
                        return ControlFlow::Break(());
                    }
                };
                if !text.is_empty() {
                    // Text that may still become a stop string is held back by the matcher.
                    let (safe, hit) = matcher.push(&text);
                    if !safe.is_empty() {
                        emit(parser.push(&safe));
                    }
                    if hit {
                        stopped = Some(FinishReason::Stop);
                        return ControlFlow::Break(());
                    }
                }
                if events.is_closed() {
                    stopped = Some(FinishReason::Cancelled);
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            });
            if let Some(e) = failure {
                return Err(e);
            }
            match generated?.finish {
                sydrix::FinishReason::StopToken => FinishReason::Stop,
                sydrix::FinishReason::MaxTokens | sydrix::FinishReason::ContextFull => {
                    FinishReason::Length
                }
                sydrix::FinishReason::MemoryPressure => {
                    self.history.clear();
                    FinishReason::MemoryPressure
                }
                sydrix::FinishReason::Callback => stopped.unwrap_or(FinishReason::Stop),
            }
        };
        if finish != FinishReason::Cancelled {
            // After a stop string nothing more is emitted: not the detokenizer's tail, not the
            // held-back text. Otherwise the tail goes through the matcher like any other text
            // (it may complete a stop string), and what the matcher still holds is released.
            if !matcher.is_hit() {
                let tail = detok.finish(&self.chat.tokenizer)?;
                let (safe, hit) = matcher.push(&tail);
                if !safe.is_empty() {
                    emit(parser.push(&safe));
                }
                if hit {
                    if finish == FinishReason::Length {
                        finish = FinishReason::Stop;
                    }
                } else {
                    let held = matcher.finish();
                    if !held.is_empty() {
                        emit(parser.push(&held));
                    }
                }
            }
            emit(parser.finish());
        }
        usage.decode_seconds = t1.elapsed().as_secs_f64();
        let finish = if finish == FinishReason::Stop && saw_tool_call {
            FinishReason::ToolCalls
        } else {
            finish
        };
        let _ = events.send(GenEvent::Done { finish, usage });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_prefix_lengths() {
        assert_eq!(common_prefix(&[], &[1, 2]), 0);
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(common_prefix(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2]), 2);
    }

    #[test]
    fn context_overflow_is_told_apart_from_other_errors() {
        let overflow = anyhow::Error::from(ContextOverflow {
            prompt_tokens: 9000,
            context: 4096,
        })
        .context("while serving");
        let e = GenError::from_anyhow(&overflow);
        assert_eq!(e.kind, GenErrorKind::ContextOverflow);
        assert!(e.message.contains("9000") && e.message.contains("4096"));
        assert!(!e.message.contains("--ctx"));
        let other = GenError::from_anyhow(&anyhow::anyhow!("device lost"));
        assert_eq!(other.kind, GenErrorKind::Internal);
    }
}
