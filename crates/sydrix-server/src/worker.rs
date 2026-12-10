//! The engine worker: one thread owns the runtime, model and a single session (P1 serves one
//! conversation at a time, development-plan.md §3.3), and runs chat requests in arrival order.
//!
//! Prefix KV reuse: the session's token history is compared with each new prompt; the longest
//! common prefix stays in the KV cache (`truncate`), only the rest is prefilled (c-abi.md §4.3).
//! pi resends the whole conversation every turn, so this is what makes multi-turn cheap.

use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use sydrix::{LoadOptions, Runtime, RuntimeOptions, Sampling, SessionOptions};
use sydrix_chat::{ChatModel, Detokenizer, OutputEvent, OutputParser, RenderOptions};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::card::ResolvedModel;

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
    /// The client went away.
    Cancelled,
}

impl FinishReason {
    pub fn as_openai(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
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
    Error(String),
}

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
}

pub struct WorkerOptions {
    /// 0 = the card's dedicated-profile context.
    pub max_context: u32,
}

impl Worker {
    /// Loads the model on a new thread; returns once it is ready (or failed).
    pub fn start(model: ResolvedModel, options: &WorkerOptions) -> anyhow::Result<Self> {
        let max_context = if options.max_context > 0 {
            options.max_context
        } else {
            model.card.profiles.dedicated.max_context
        };
        let (jobs_tx, jobs_rx) = unbounded_channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let model = Arc::new(model);
        let thread_model = Arc::clone(&model);
        std::thread::Builder::new()
            .name("sydrix-engine".into())
            .spawn(move || run(&thread_model, max_context, jobs_rx, ready_tx))
            .context("spawning the engine thread")?;
        ready_rx
            .recv()
            .context("engine thread exited during load")??;
        Ok(Self {
            jobs: jobs_tx,
            model,
            max_context,
        })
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

struct State<'m> {
    session: sydrix::Session<'m>,
    /// Tokens currently in the session's KV cache (prompt + generated).
    history: Vec<i32>,
    chat: ChatModel,
    max_context: usize,
    /// `SYDRIX_DEBUG_TOKENS=1`: log every generated token on stderr.
    debug_tokens: bool,
}

fn run(
    model: &ResolvedModel,
    max_context: u32,
    mut jobs: UnboundedReceiver<Job>,
    ready: std::sync::mpsc::Sender<anyhow::Result<()>>,
) {
    let setup = || -> anyhow::Result<(Runtime, ChatModel)> {
        let chat = ChatModel::load(&model.dir, model.card.chat_format()?).with_context(|| {
            format!("loading tokenizer / template from {}", model.dir.display())
        })?;
        let rt = Runtime::new(&RuntimeOptions::default())?;
        Ok((rt, chat))
    };
    let (rt, chat) = match setup() {
        Ok(v) => v,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let loaded = rt
        .load_model(&model.sdx, &LoadOptions::default())
        .with_context(|| format!("loading {}", model.sdx.display()));
    let engine_model = match loaded {
        Ok(m) => m,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let session = match engine_model.session(&SessionOptions {
        max_context,
        ..SessionOptions::default()
    }) {
        Ok(s) => s,
        Err(e) => {
            let _ = ready.send(Err(anyhow::Error::from(e).context("creating the session")));
            return;
        }
    };
    let mut state = State {
        session,
        history: Vec::new(),
        chat,
        max_context: max_context as usize,
        debug_tokens: std::env::var_os("SYDRIX_DEBUG_TOKENS").is_some_and(|v| v == "1"),
    };
    let _ = ready.send(Ok(()));

    while let Some(job) = jobs.blocking_recv() {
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
            let _ = events.send(GenEvent::Error(format!("{e:#}")));
            // The session may be half-updated: forget the history so the next request
            // starts from a clean prefill.
            state.history.clear();
            let _ = state.session.truncate(0);
        }
    }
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

impl State<'_> {
    fn chat_job(&mut self, req: ChatRequest) -> anyhow::Result<()> {
        let (_, prompt) = self.chat.prompt_tokens(&req.messages, &req.render)?;
        let mut parser = self.chat.format.parser();
        self.generate(&prompt, &req.params, &req.events, parser.as_mut())
    }

    fn raw_job(&mut self, req: RawRequest) -> anyhow::Result<()> {
        let prompt = self.chat.tokenizer.encode(&req.prompt)?;
        self.generate(&prompt, &req.params, &req.events, &mut PassThrough)
    }

    /// Prefills `prompt` (reusing the cached prefix) and decodes until a stop condition; the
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
            anyhow::bail!(
                "prompt is {} tokens; the context is {} (raise --ctx)",
                prompt.len(),
                self.max_context
            );
        }
        let mut usage = Usage {
            prompt_tokens: prompt.len() as u32,
            ..Usage::default()
        };

        // Prefix reuse. Keeping the whole prompt is fine: decode recomputes the last kept token.
        let t0 = Instant::now();
        let keep = common_prefix(&self.history, prompt);
        self.session.truncate(keep)?;
        self.history.truncate(keep);
        if keep < prompt.len() {
            self.session.prefill(&prompt[keep..])?;
            self.history.extend_from_slice(&prompt[keep..]);
        }
        usage.cached_tokens = keep as u32;
        usage.prefill_seconds = t0.elapsed().as_secs_f64();

        let mut saw_tool_call = false;
        let mut cancelled = false;
        let mut emit = |evs: Vec<OutputEvent>| {
            for ev in evs {
                saw_tool_call |= matches!(ev, OutputEvent::ToolCall(_));
                if events.send(GenEvent::Output(ev)).is_err() {
                    cancelled = true;
                }
            }
        };
        let mut detok = Detokenizer::new();
        let mut content = String::new(); // seen text, for stop strings
        let t1 = Instant::now();
        let finish = loop {
            if events.is_closed() {
                break FinishReason::Cancelled;
            }
            if params
                .max_tokens
                .is_some_and(|m| usage.completion_tokens >= m)
                || self.history.len() >= self.max_context
            {
                break FinishReason::Length;
            }
            let token = self.session.decode(&params.sampling, None)?;
            if self.debug_tokens {
                eprintln!(
                    "[token] {token} {:?}",
                    self.chat.tokenizer.decode(&[token])?
                );
            }
            self.history.push(token);
            usage.completion_tokens += 1;
            if self.chat.stop_tokens.contains(&token) {
                break FinishReason::Stop;
            }
            let text = detok.push(&self.chat.tokenizer, token)?;
            if text.is_empty() {
                continue;
            }
            if !params.stop.is_empty() {
                let already = content.len();
                content.push_str(&text);
                let hit = params
                    .stop
                    .iter()
                    .filter_map(|s| content.find(s.as_str()))
                    .min();
                if let Some(at) = hit {
                    if at > already {
                        emit(parser.push(&content[already..at]));
                    }
                    break FinishReason::Stop;
                }
            }
            emit(parser.push(&text));
        };
        if finish != FinishReason::Cancelled {
            let tail = detok.finish(&self.chat.tokenizer)?;
            if !tail.is_empty() {
                emit(parser.push(&tail));
            }
            emit(parser.finish());
        }
        let _ = cancelled;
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
}
