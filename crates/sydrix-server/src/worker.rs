//! The engine worker: one thread owns the runtime, model and a single session (one
//! conversation at a time), and runs chat requests in arrival order.
//!
//! Prefix KV reuse: the session's token history is compared with each new prompt; the longest
//! common prefix stays in the KV cache (`truncate`), only the rest is prefilled (c-abi.md §4.3).
//! pi resends the whole conversation every turn, so this is what makes multi-turn cheap.
//!
//! A recurrent state goes back only to where the engine kept it, which is where a prefill ended
//! (ADR-018). The end of a prompt is the wrong place for the next user turn: the template has begun
//! the reply there, with a `<think>` that it leaves out once the turn is over. So the prompt of such
//! a model is prefilled in two parts, the first up to the end of the user's message
//! ([`ChatModel::settled_tokens`]).
//!
//! With a session cache ([`crate::cache`], ADR-009) the state of an idle session also goes to disk,
//! and a prompt that continues a stored conversation starts from there. All of it happens between
//! requests: generation does not know about it.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context;
use sydrix::{
    ErrorKind, GenerateOptions, HostPolicy, LoadOptions, Runtime, RuntimeOptions, Sampling,
    SessionOptions, Verdict, WatchdogLevel,
};
use sydrix_chat::{
    CallGuide, ChatError, ChatModel, Detokenizer, OutputEvent, OutputParser, RenderOptions,
};
use sydrix_session_store::common_prefix;
use tokio::sync::mpsc::UnboundedSender;

use crate::cache::{CacheOptions, SessionCache};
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
    /// Tokens that were guessed, and how many of those were right (`WorkerOptions::drafts`).
    pub drafted_tokens: u32,
    pub right_drafts: u32,
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    /// The prompt fits and is about to run: always the first event of a request that is not
    /// refused. A refused one gets `Error` instead, so a front end can still choose its status.
    Started,
    Output(OutputEvent),
    Done {
        finish: FinishReason,
        usage: Usage,
    },
    Error(GenError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenErrorKind {
    /// The prompt does not fit the session's context: the client's request is at fault.
    ContextOverflow,
    /// So it is here: a value out of range, or messages that the model's template refuses.
    InvalidRequest,
    /// The model or its session does not fit next to other programs right now: worth another try.
    OutOfMemory,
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
    /// Classifies what loading, creating a session, or `State::generate` returned.
    pub(crate) fn from_anyhow(e: &anyhow::Error) -> Self {
        let engine = e.downcast_ref::<sydrix::Error>().map(|e| e.kind);
        let kind = if e.downcast_ref::<ContextOverflow>().is_some() {
            GenErrorKind::ContextOverflow
        } else if e.downcast_ref::<InvalidRequest>().is_some() {
            GenErrorKind::InvalidRequest
        } else if engine == Some(sydrix::ErrorKind::OutOfMemory) {
            GenErrorKind::OutOfMemory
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
    /// The context without a lack of memory.
    wanted: usize,
}

/// "prompt is too long" are the words by which agents such as pi know that they have to shorten the
/// conversation, where only the text of an error reaches them.
impl std::fmt::Display for ContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt is too long: {} tokens; the context is {}",
            self.prompt_tokens, self.context
        )?;
        if self.context < self.wanted {
            write!(f, ", not {}, because memory is short", self.wanted)?;
        }
        Ok(())
    }
}

impl std::error::Error for ContextOverflow {}

/// What is wrong with a request; carried like [`ContextOverflow`].
#[derive(Debug)]
struct InvalidRequest(String);

impl std::fmt::Display for InvalidRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidRequest {}

pub(crate) enum Job {
    Chat(ChatRequest),
    Raw(RawRequest),
    /// Nobody needs the model any more: free what it holds until the next request.
    Unload,
    /// The memory watchdog changed its level: wakes the engine thread when it is idle.
    Watchdog,
    /// Ends the engine thread as a bug would.
    #[cfg(test)]
    Panic,
}

impl Job {
    /// A request whose client has left before its turn came.
    fn is_abandoned(&self) -> bool {
        match self {
            Self::Chat(req) => req.events.is_closed(),
            Self::Raw(req) => req.events.is_closed(),
            _ => false,
        }
    }
}

/// Handle to the engine thread, which ends when this is dropped.
pub struct Worker {
    jobs: Arc<Sender<Job>>,
    pub model: Arc<ResolvedModel>,
    pub max_context: u32,
    /// What `max_context` would be if there were enough memory.
    pub wanted_context: u32,
    /// Compute units in use when the worker became ready.
    pub units: sydrix::Units,
    watchdog_level: Arc<AtomicU8>,
    thread: JoinHandle<()>,
}

#[derive(Debug, Clone, Default)]
pub struct WorkerOptions {
    /// Resource profile of the engine runtime (memory budget, pacing).
    pub profile: sydrix::Profile,
    /// 0 = the card's context for `profile`.
    pub max_context: u32,
    /// Seconds to wait for the machine-wide GPU heavy-task slot (0 = `$SYDRIX_MEMORY_WAIT` or 0).
    pub memory_wait_seconds: u32,
    /// Sharing prefill with the Neural Engine.
    pub ane: sydrix::AneWeights,
    /// Guess tokens, from the context and with the model's MTP block if its file has one
    /// (`sydrix::SessionOptions::drafts`, `sydrix::LoadOptions::draft_head`).
    pub drafts: bool,
    /// Keeps the state of idle sessions on disk; `None` creates no files and no thread.
    pub cache: Option<CacheOptions>,
    /// Release all memory after this long without a request; `None` = as the profile says.
    pub idle_release: Option<Duration>,
}

/// What `serve` and `run` load every model with, and what `sydrix mem` has to ask about to
/// estimate the same load.
pub fn load_options(ane: sydrix::AneWeights, drafts: bool) -> LoadOptions {
    LoadOptions {
        ane,
        draft_head: drafts,
        ..LoadOptions::default()
    }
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
        let (jobs_tx, jobs_rx) = channel();
        let jobs_tx = Arc::new(jobs_tx);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let watchdog_level = Arc::new(AtomicU8::new(WatchdogLevel::Normal as u8));
        let model = Arc::new(model);
        let engine = EngineThread {
            model: Arc::clone(&model),
            runtime: RuntimeOptions {
                profile: options.profile,
                memory_wait_seconds: options.memory_wait_seconds,
                min_headroom_mib: model.card.profiles.get(options.profile).min_headroom_mib,
                squeeze_mib: model.card.profiles.get(options.profile).squeeze_mib,
                ..RuntimeOptions::default()
            },
            load: load_options(options.ane, options.drafts),
            session: SessionOptions {
                max_context: requested_context,
                allow_clamp_context: allow_clamp,
                drafts: options.drafts,
                ..SessionOptions::default()
            },
            watchdog_level: Arc::clone(&watchdog_level),
            wake: Arc::downgrade(&jobs_tx),
            cache: options.cache.clone(),
            idle_release: options.idle_release,
        };
        let thread = std::thread::Builder::new()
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
            wanted_context: requested_context,
            units,
            watchdog_level,
            thread,
        })
    }

    /// Frees the memory of the model and the GPU slot, after the requests that are already here. The
    /// next request loads the model again.
    pub fn unload(&self) {
        // A thread that has stopped holds nothing.
        let _ = self.jobs.send(Job::Unload);
    }

    /// Whether the engine thread is still there. It ends before the `Worker` does only by a bug.
    pub fn is_running(&self) -> bool {
        !self.thread.is_finished()
    }

    /// Ends the engine thread as a bug would, and waits for that.
    #[cfg(test)]
    pub(crate) fn kill(&self) {
        let _ = self.jobs.send(Job::Panic);
        while self.is_running() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Ends the engine thread and waits until its memory and the GPU slot are free. It answers the
    /// requests that it already has first.
    pub fn stop(self) {
        drop(self.jobs);
        if self.thread.join().is_err() {
            eprintln!("[engine] the thread had panicked");
        }
    }

    /// A worker whose thread does `run` in place of an engine.
    #[cfg(test)]
    pub(crate) fn with_thread(
        model: ResolvedModel,
        run: impl FnOnce(Receiver<Job>) + Send + 'static,
    ) -> Self {
        let (jobs, received) = channel();
        Self {
            jobs: Arc::new(jobs),
            model: Arc::new(model),
            max_context: 4096,
            wanted_context: 4096,
            units: sydrix::Units::GPU,
            watchdog_level: Arc::new(AtomicU8::new(WatchdogLevel::Normal as u8)),
            thread: std::thread::spawn(move || run(received)),
        }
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
struct State<'m, 'c> {
    session: sydrix::Session<'m>,
    /// Tokens currently in the session's KV cache (prompt + generated).
    history: Vec<i32>,
    /// How many of them the next prompt of the conversation has as well; 0: unknown.
    settled: usize,
    chat: &'c ChatModel,
    vocab_size: usize,
    /// The session goes back only to where its state was kept.
    recurrent: bool,
    max_context: usize,
    /// What `max_context` would be if there were enough memory.
    wanted_context: usize,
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
    /// Weak: the thread ends when the last `Worker` is gone.
    wake: Weak<Sender<Job>>,
    cache: Option<CacheOptions>,
    idle_release: Option<Duration>,
}

impl EngineThread {
    /// The runtime with its watchdog reporting to `watchdog_level`, what its profile asks of us, and
    /// the chat side of the model.
    fn setup(&self) -> anyhow::Result<(Runtime, HostPolicy, ChatModel)> {
        let dir = &self.model.dir;
        let chat = ChatModel::load(dir, self.model.card.chat_format()?)
            .with_context(|| format!("loading tokenizer / template from {}", dir.display()))?;
        if chat.vocabulary.is_none() {
            eprintln!(
                "[engine] tool calls are not held to their schemas: unknown kind of tokenizer"
            );
        }
        let mut rt = Runtime::new(&self.runtime)?;
        if let Ok(stats) = rt.stats(false) {
            self.watchdog_level
                .store(stats.watchdog_level as u8, Ordering::Release);
        }
        let level_out = Arc::clone(&self.watchdog_level);
        let wake = Weak::clone(&self.wake);
        rt.set_memory_callback(move |level, pressure, reason| {
            level_out.store(level as u8, Ordering::Release);
            if let Some(jobs) = wake.upgrade() {
                let _ = jobs.send(Job::Watchdog);
            }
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
        let mut policy = rt.host_policy()?;
        policy.idle_release = self.idle_release.or(policy.idle_release);
        Ok((rt, policy, chat))
    }

    /// Serves jobs until the channel closes; `ready` gets the context size, or why loading failed.
    fn run(
        self,
        jobs: Receiver<Job>,
        ready: std::sync::mpsc::Sender<anyhow::Result<(u32, sydrix::Units)>>,
    ) {
        let (rt, policy, chat) = match self.setup() {
            Ok(v) => v,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        let debug_tokens = std::env::var_os("SYDRIX_DEBUG_TOKENS").is_some_and(|v| v == "1");
        let mut ready = Some(ready);
        let mut pending_job: Option<Job> = None;
        let mut cache: Option<SessionCache> = None;

        // Outer reload loop: when memory is released, the session (and the model, if the profile says
        // so) drop at the end of the inner scope and go back to macOS at once (ADR-007 ④).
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
                        send_job_error(job, &e);
                    }
                    // Wait for the next job before retrying load.
                    match next_request(&jobs) {
                        Some(job) => {
                            pending_job = Some(job);
                            continue;
                        }
                        None => return,
                    }
                }
            };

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
                            send_job_error(job, &err);
                        }
                        if policy.release_model_on_pressure {
                            break;
                        }
                        match next_job(&jobs) {
                            Some(Job::Unload) => break,
                            Some(job) => {
                                pending_job = Some(job);
                                continue;
                            }
                            None => return,
                        }
                    }
                };
                let actual_context = session.max_context();
                let info = match engine_model.info() {
                    Ok(info) => info,
                    Err(e) => {
                        if let Some(tx) = ready.take() {
                            let _ = tx.send(Err(e.into()));
                        }
                        return;
                    }
                };
                if let Some(tx) = ready.take() {
                    let _ = tx.send(Ok((actual_context, info.placed_units)));
                }
                let recurrent = session.state_info().is_ok_and(|s| s.carry_bytes != 0);
                let mut state = State {
                    session,
                    recurrent,
                    history: Vec::new(),
                    settled: 0,
                    chat: &chat,
                    vocab_size: info.vocab_size as usize,
                    max_context: actual_context as usize,
                    wanted_context: self.session.max_context as usize,
                    debug_tokens,
                };
                if let (Some(options), None) = (&self.cache, &cache) {
                    cache = SessionCache::open(options, &self.model.sdx, &state.session);
                }

                let idle = loop {
                    let job = match pending_job.take() {
                        Some(j) => j,
                        None => match self.wait(&jobs, &state, cache.as_mut(), policy.idle_release)
                        {
                            Next::Job(j) => j,
                            Next::Release { idle } => break idle,
                            Next::Closed => return,
                        },
                    };
                    let (events, result) = match job {
                        // Its prompt would take the place of a conversation that goes on.
                        job if job.is_abandoned() => continue,
                        Job::Chat(req) => {
                            let events = req.events.clone();
                            (events, state.chat_job(req, cache.as_mut()))
                        }
                        Job::Raw(req) => {
                            let events = req.events.clone();
                            (events, state.raw_job(req, cache.as_mut()))
                        }
                        Job::Unload | Job::Watchdog => continue,
                        #[cfg(test)]
                        Job::Panic => panic!("told to"),
                    };
                    if let Err(e) = result {
                        let error = GenError::from_anyhow(&e);
                        // A request at fault is refused before the session is touched, so the
                        // cached prefix stays valid for the next one.
                        if !matches!(
                            error.kind,
                            GenErrorKind::ContextOverflow | GenErrorKind::InvalidRequest
                        ) {
                            state.history.clear();
                            let _ = state.session.truncate(0);
                        }
                        let _ = events.send(GenEvent::Error(error));
                    }
                    if self.level() == WatchdogLevel::Release {
                        break false;
                    }
                };
                // The same state whether the engine ran out of memory during a reply or the pressure
                // came while idle: the session's state and the Neural Engine's graphs go back at
                // once, and the model stays unless the profile says otherwise. Does nothing for a
                // session that the engine has already released.
                if let Err(e) = state.session.release() {
                    eprintln!("[engine] releasing the session: {e}");
                }
                drop(state);
                if idle || policy.release_model_on_pressure {
                    break;
                }
                // Wait for the next request after pressure subsides (or channel closes).
                match next_job(&jobs) {
                    Some(Job::Unload) => break,
                    Some(job) => pending_job = Some(job),
                    None => return,
                }
            }
            // Unmap the weights before waiting for the next job.
            drop(engine_model);
            eprintln!("freed    {}, until the next request", self.model.name);
            match next_request(&jobs) {
                Some(job) => pending_job = Some(job),
                None => return,
            }
        }
    }
}

impl EngineThread {
    fn level(&self) -> WatchdogLevel {
        WatchdogLevel::from_u8(self.watchdog_level.load(Ordering::Acquire))
    }

    /// Waits for a request with a session in memory. Meanwhile an idle session goes to the cache:
    /// after a while, at once under pressure, never at L3.
    fn wait(
        &self,
        jobs: &Receiver<Job>,
        state: &State<'_, '_>,
        mut cache: Option<&mut SessionCache>,
        idle_release: Option<Duration>,
    ) -> Next {
        let idle = Instant::now();
        let mut saved = cache.is_none();
        let mut unload = false;
        loop {
            // The memory goes back now, not at the next request: a fresh session holds as much of it
            // as a used one.
            if memory_due(self.level()) {
                if let Some(cache) = cache.as_mut() {
                    cache.free_buffers();
                }
                return Next::Release { idle: false };
            }
            let save_in = match &cache {
                Some(_) if !saved && (unload || self.level() > WatchdogLevel::Normal) => {
                    Some(Duration::ZERO)
                }
                Some(cache) if !saved => Some(cache.idle_delay().saturating_sub(idle.elapsed())),
                _ => None,
            };
            let release_in = match idle_release {
                _ if unload => Some(Duration::ZERO),
                after => after.map(|after| after.saturating_sub(idle.elapsed())),
            };
            let job = match (save_in, cache.as_mut()) {
                (Some(Duration::ZERO), Some(cache)) => {
                    saved = true;
                    // Interrupted by the first job that comes in.
                    match cache.save(&state.session, &state.history, state.settled, jobs) {
                        Some(job) => job,
                        None => continue,
                    }
                }
                _ if release_in == Some(Duration::ZERO) => return Next::Release { idle: true },
                _ => {
                    let received = match save_in.into_iter().chain(release_in).min() {
                        Some(left) => jobs.recv_timeout(left),
                        None => jobs.recv().map_err(|_| RecvTimeoutError::Disconnected),
                    };
                    match received {
                        Ok(job) => job,
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => return Next::Closed,
                    }
                }
            };
            match job {
                // Pressure interrupts a save like a request does, and then makes it go on at once.
                Job::Watchdog => saved = cache.as_ref().is_none_or(|c| !c.interrupted()),
                Job::Unload => {
                    saved = cache.as_ref().is_none_or(|c| !c.interrupted());
                    unload = true;
                }
                job => return Next::Job(job),
            }
        }
    }
}

/// Whether the memory of a session in the engine goes back now: at L3, whatever the session has
/// done. The thread then waits for a request before it holds anything again, so this cannot repeat.
fn memory_due(level: WatchdogLevel) -> bool {
    level == WatchdogLevel::Release
}

/// How a wait with a session in memory ends.
enum Next {
    Job(Job),
    /// The session must go: for want of memory, or because nobody has used it for long.
    Release {
        idle: bool,
    },
    /// The last `Worker` is gone.
    Closed,
}

/// The next request, or the order to unload, while the model has no session.
fn next_job(jobs: &Receiver<Job>) -> Option<Job> {
    loop {
        match jobs.recv().ok()? {
            Job::Watchdog => {}
            job if job.is_abandoned() => {}
            job => return Some(job),
        }
    }
}

/// The next request while nothing is loaded.
fn next_request(jobs: &Receiver<Job>) -> Option<Job> {
    loop {
        match next_job(jobs)? {
            Job::Unload => {}
            job => return Some(job),
        }
    }
}

fn send_job_error(job: Job, e: &anyhow::Error) {
    let events = match job {
        Job::Chat(req) => req.events,
        Job::Raw(req) => req.events,
        _ => return,
    };
    let _ = events.send(GenEvent::Error(GenError::from_anyhow(e)));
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
    fn chat_job(
        &mut self,
        req: ChatRequest,
        cache: Option<&mut SessionCache>,
    ) -> anyhow::Result<()> {
        let reply = (self.chat.start_reply(&req.messages, &req.render)).map_err(|e| match e {
            // Templates refuse what they cannot write, such as a conversation without a user.
            ChatError::Template(_) => InvalidRequest(e.to_string()).into(),
            e => anyhow::Error::from(e),
        })?;
        let (mut parser, guide) = (reply.parser, reply.guide);
        let settled = if self.recurrent {
            (self.chat).settled_tokens(&req.messages, &req.render, &reply.prompt)?
        } else {
            None
        };
        self.generate(
            &reply.prompt,
            settled.unwrap_or(0),
            &req.params,
            &req.events,
            parser.as_mut(),
            guide,
            cache,
        )
    }

    fn raw_job(&mut self, req: RawRequest, cache: Option<&mut SessionCache>) -> anyhow::Result<()> {
        let prompt = self.chat.tokenizer.encode(&req.prompt)?;
        let parser = &mut PassThrough;
        self.generate(&prompt, 0, &req.params, &req.events, parser, None, cache)
    }

    /// Prefills `prompt` (reusing the cached prefix) and generates until a stop condition; the
    /// text goes through `parser` (the chat format) and its events are streamed out. No token
    /// comes in that `guide` refuses (ADR-022). The session will be able to go back to the first
    /// `settled` tokens of the prompt (0: no such place).
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        prompt: &[i32],
        settled: usize,
        params: &GenParams,
        events: &UnboundedSender<GenEvent>,
        parser: &mut dyn OutputParser,
        mut guide: Option<CallGuide>,
        mut cache: Option<&mut SessionCache>,
    ) -> anyhow::Result<()> {
        if prompt.is_empty() {
            return Err(InvalidRequest("empty prompt".into()).into());
        }
        (params.sampling.check()).map_err(|e| InvalidRequest(e.message))?;
        if prompt.len() >= self.max_context {
            return Err(ContextOverflow {
                prompt_tokens: prompt.len(),
                context: self.max_context,
                wanted: self.wanted_context,
            }
            .into());
        }
        let _ = events.send(GenEvent::Started);
        let mut usage = Usage {
            prompt_tokens: prompt.len() as u32,
            ..Usage::default()
        };

        // Prefix reuse. Keeping the whole prompt is fine: generate recomputes the last kept token.
        let t0 = Instant::now();
        let mut keep = common_prefix(&self.history, prompt);
        keep = self.session.truncate(keep)?;
        self.history.truncate(keep);
        self.settled = 0; // until the prompt is there
        if let Some(cache) = cache.as_mut() {
            // Whatever is not restored is prefilled; under memory pressure that says so itself.
            if let Err(e) = cache.restore(&mut self.session, &mut self.history, prompt) {
                eprintln!("[session cache] cannot restore: {e}");
            }
            keep = self.history.len();
        }
        if keep < prompt.len() {
            let prefill = Instant::now();
            let (first, rest) = prompt[keep..].split_at(settled.saturating_sub(keep));
            let mut parts = [first, rest].into_iter().filter(|part| !part.is_empty());
            let result = parts.try_for_each(|part| {
                (self.session.prefill_while(part, || !events.is_closed())).map(drop)
            });
            // However far it got: that much of the prompt is in the engine, and the next request can
            // go on from there.
            let done = self.session.n_tokens();
            self.history.clear();
            self.history.extend_from_slice(&prompt[..done]);
            let ended = match result {
                Err(e) if e.kind == ErrorKind::MemoryPressure => Some(FinishReason::MemoryPressure),
                Err(e) => return Err(e.into()),
                Ok(()) if done < prompt.len() => Some(FinishReason::Cancelled),
                Ok(()) => None,
            };
            if let Some(finish) = ended {
                usage.cached_tokens = keep as u32;
                usage.prefill_seconds = t0.elapsed().as_secs_f64();
                let _ = events.send(GenEvent::Done { finish, usage });
                return Ok(());
            }
            if let Some(cache) = cache.as_mut() {
                cache.note_prefill(prompt.len() - keep, prefill.elapsed());
            }
        }
        self.settled = settled;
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
        let drafts = self.session.drafts()?;
        let t1 = Instant::now();
        // Why the callback stopped generation (stop string, client gone), and what went wrong in
        // it. The engine reports those as "callback"; stop tokens, the token limit and the full
        // context it reports itself.
        let mut stopped: Option<FinishReason> = None;
        let mut failure: Option<anyhow::Error> = None;
        let limit = params.max_tokens.unwrap_or(u32::MAX);
        let mut sampling = params.sampling;
        let mut mask: Option<Vec<u32>> = None;
        let mut finish = loop {
            if events.is_closed() {
                break FinishReason::Cancelled;
            }
            // One engine call for the whole completion, or up to the next token that the guide
            // refuses. The callback sees every token (the stop token too), and those that it does
            // not refuse are in the engine's history, so `self.history` stays equal to it whatever
            // ends the loop.
            let options = GenerateOptions {
                sampling,
                max_tokens: limit - usage.completion_tokens,
                stop_tokens: &self.chat.stop_tokens,
                first_mask: mask.as_deref(),
            };
            let (history, chat, debug_tokens) = (&mut self.history, self.chat, self.debug_tokens);
            let generated = self.session.generate(&options, |token| {
                if debug_tokens {
                    match chat.tokenizer.decode(&[token]) {
                        Ok(text) => eprintln!("[token] {token} {text:?}"),
                        Err(e) => {
                            failure = Some(e.into());
                            return Verdict::Stop;
                        }
                    }
                }
                if !guide.as_mut().is_none_or(|guide| guide.accept(token)) {
                    if debug_tokens {
                        eprintln!("[token] {token} refused");
                    }
                    return Verdict::Refuse;
                }
                history.push(token);
                usage.completion_tokens += 1;
                if chat.stop_tokens.contains(&token) {
                    return Verdict::Stop;
                }
                let text = match detok.push(&chat.tokenizer, token) {
                    Ok(text) => text,
                    Err(e) => {
                        failure = Some(e.into());
                        return Verdict::Stop;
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
                        return Verdict::Stop;
                    }
                }
                if events.is_closed() {
                    stopped = Some(FinishReason::Cancelled);
                    return Verdict::Stop;
                }
                Verdict::GoOn
            });
            if let Some(e) = failure {
                return Err(e);
            }
            break match generated?.finish {
                sydrix::FinishReason::Refused => {
                    // Again, among those that fit, and not with the same luck.
                    let words = self.vocab_size.div_ceil(32);
                    mask = guide.as_ref().map(|guide| guide.mask(words));
                    sampling.seed = sampling.seed.wrapping_add(1);
                    continue;
                }
                sydrix::FinishReason::StopToken => FinishReason::Stop,
                sydrix::FinishReason::MaxTokens | sydrix::FinishReason::ContextFull => {
                    FinishReason::Length
                }
                sydrix::FinishReason::MemoryPressure => {
                    self.history.clear();
                    FinishReason::MemoryPressure
                }
                sydrix::FinishReason::Callback => stopped.unwrap_or(FinishReason::Stop),
            };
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
        let now = self.session.drafts()?;
        usage.drafted_tokens = (now.tried - drafts.tried) as u32;
        usage.right_drafts = (now.right - drafts.right) as u32;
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
    use crate::testing::{self, Tiny};

    #[test]
    fn context_overflow_is_told_apart_from_other_errors() {
        let overflow = anyhow::Error::from(ContextOverflow {
            prompt_tokens: 9000,
            context: 4096,
            wanted: 4096,
        })
        .context("while serving");
        let e = GenError::from_anyhow(&overflow);
        assert_eq!(e.kind, GenErrorKind::ContextOverflow);
        assert!(e.message.contains("9000") && e.message.contains("4096"));
        assert!(!e.message.contains("--ctx") && !e.message.contains("memory"));
        let clamped = ContextOverflow {
            prompt_tokens: 9000,
            context: 4096,
            wanted: 16384,
        };
        let text = clamped.to_string();
        assert!(text.ends_with("the context is 4096, not 16384, because memory is short"));
        let other = GenError::from_anyhow(&anyhow::anyhow!("device lost"));
        assert_eq!(other.kind, GenErrorKind::Internal);
    }

    #[test]
    fn a_lack_of_memory_is_told_apart_from_other_errors() {
        let engine = |kind| {
            let message = "no memory left for a session".into();
            anyhow::Error::from(sydrix::Error { kind, message }).context("creating the session")
        };
        let e = GenError::from_anyhow(&engine(sydrix::ErrorKind::OutOfMemory));
        assert_eq!(e.kind, GenErrorKind::OutOfMemory);
        assert!(e.message.contains("no memory left"));
        let e = GenError::from_anyhow(&engine(sydrix::ErrorKind::Device));
        assert_eq!(e.kind, GenErrorKind::Internal);
    }

    #[test]
    fn pressure_takes_the_memory_of_a_session_with_or_without_history() {
        // The decision does not look at what the session did: a fresh session holds as much as a
        // used one.
        assert!(memory_due(WatchdogLevel::Release));
        for level in [
            WatchdogLevel::Normal,
            WatchdogLevel::Tighten,
            WatchdogLevel::Throttle,
        ] {
            assert!(!memory_due(level), "{level:?}");
        }
    }

    #[test]
    fn after_a_release_the_thread_waits_for_a_request() {
        // What the engine thread does once the memory is back: it sleeps through any number of
        // watchdog changes, so that a level that stays at L3 cannot make it release again and
        // again.
        let (tx, rx) = channel();
        for _ in 0..1000 {
            assert!(tx.send(Job::Watchdog).is_ok());
        }
        assert!(tx.send(Job::Unload).is_ok()); // there is nothing left to unload
        let (events, _kept) = tokio::sync::mpsc::unbounded_channel();
        let raw = Job::Raw(RawRequest {
            prompt: "hello".into(),
            params: GenParams {
                sampling: Sampling::default(),
                max_tokens: None,
                stop: Vec::new(),
            },
            events,
        });
        assert!(tx.send(raw).is_ok());
        assert!(matches!(next_request(&rx), Some(Job::Raw(r)) if r.prompt == "hello"));
        assert!(tx.send(Job::Watchdog).is_ok());
        drop(tx);
        assert!(next_request(&rx).is_none());
    }

    fn chat_request(
        messages: &serde_json::Value,
        sampling: Sampling,
        events: UnboundedSender<GenEvent>,
    ) -> anyhow::Result<ChatRequest> {
        Ok(ChatRequest {
            messages: serde_json::from_value(messages.clone())?,
            render: RenderOptions {
                add_generation_prompt: true,
                ..RenderOptions::default()
            },
            params: GenParams {
                sampling,
                max_tokens: Some(8),
                stop: Vec::new(),
            },
            events,
        })
    }

    fn user(text: &str) -> serde_json::Value {
        serde_json::json!([{"role": "user", "content": text}])
    }

    /// The answer, without its text's meaning, or why there is none.
    fn answer(
        worker: &Worker,
        messages: &serde_json::Value,
        sampling: Sampling,
    ) -> anyhow::Result<Result<(String, Usage), GenError>> {
        let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
        worker.chat(chat_request(messages, sampling, events)?)?;
        let mut said = String::new();
        loop {
            match rx.blocking_recv().context("the engine thread is gone")? {
                GenEvent::Started => {}
                GenEvent::Output(output) => said += &format!("{output:?}"),
                GenEvent::Done { usage, .. } => return Ok(Ok((said, usage))),
                GenEvent::Error(e) => return Ok(Err(e)),
            }
        }
    }

    const KINDS: [Tiny; 2] = [Tiny::Attention, Tiny::Recurrent];

    #[test]
    fn a_wrong_request_is_refused_and_leaves_the_conversation_in_the_cache() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        for kind in KINDS {
            let worker = testing::worker(kind)?;
            let talk = user(&"Tell me about the sea. ".repeat(40));
            let greedy = Sampling::default();
            let (said, first) = answer(&worker, &talk, greedy)?.map_err(anyhow::Error::msg)?;
            assert_eq!(first.cached_tokens, 0);
            let wrong = [
                (
                    &talk,
                    Sampling {
                        top_p: 0.0,
                        temperature: 1.0,
                        ..greedy
                    },
                    "top_p",
                ),
                (
                    &talk,
                    Sampling {
                        temperature: -1.0,
                        ..greedy
                    },
                    "temperature",
                ),
                (
                    &user("Something else"),
                    Sampling {
                        min_p: 2.0,
                        ..greedy
                    },
                    "min_p",
                ),
                (&serde_json::json!([]), greedy, "no messages"),
            ];
            for (messages, sampling, why) in wrong {
                let refused = answer(&worker, messages, sampling)?.err().context(why)?;
                assert_eq!(refused.kind, GenErrorKind::InvalidRequest, "{refused}");
                assert!(refused.message.contains(why), "{refused}");
                let (again, usage) = answer(&worker, &talk, greedy)?.map_err(anyhow::Error::msg)?;
                assert_eq!(again, said, "{kind:?} after {why}");
                // With recurrent layers perhaps not the few tokens that begin the reply.
                let read = usage.prompt_tokens - usage.cached_tokens;
                assert!(read < 16, "{kind:?} after {why}: {read} tokens again");
            }
        }
        Ok(())
    }

    #[test]
    fn drafts_do_not_change_the_answer() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        for kind in KINDS {
            let mut said = Vec::new();
            for drafts in [false, true] {
                let options = WorkerOptions {
                    drafts,
                    ..testing::options()
                };
                let worker = Worker::start(testing::model(kind)?, &options)?;
                let greedy = Sampling::default();
                let talk = user(&"Tell me about the sea. ".repeat(40));
                let (text, usage) = answer(&worker, &talk, greedy)?.map_err(anyhow::Error::msg)?;
                assert!(usage.right_drafts <= usage.drafted_tokens);
                assert!(drafts || usage.drafted_tokens == 0);
                said.push((text, usage.completion_tokens));
                worker.stop();
            }
            assert_eq!(said[0], said[1], "{kind:?}");
        }
        Ok(())
    }

    #[test]
    fn a_request_whose_client_left_the_queue_does_nothing() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let worker = testing::worker(Tiny::Attention)?;
        let talk = user(&"Tell me about the sea. ".repeat(40));
        let greedy = Sampling::default();
        answer(&worker, &talk, greedy)?.map_err(anyhow::Error::msg)?;
        let (events, rx) = tokio::sync::mpsc::unbounded_channel();
        drop(rx);
        worker.chat(chat_request(&user(&"other ".repeat(500)), greedy, events)?)?;
        let (_, usage) = answer(&worker, &talk, greedy)?.map_err(anyhow::Error::msg)?;
        assert_eq!(usage.cached_tokens, usage.prompt_tokens);
        Ok(())
    }

    #[test]
    fn a_prompt_that_was_given_up_goes_on_where_it_stopped() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let long = user(&"The quick brown fox jumps over the lazy dog. ".repeat(300));
        let greedy = Sampling::default();
        for kind in KINDS {
            let (expected, whole) =
                answer(&testing::worker(kind)?, &long, greedy)?.map_err(anyhow::Error::msg)?;
            let worker = testing::worker(kind)?;
            let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
            worker.chat(chat_request(&long, greedy, events)?)?;
            assert!(matches!(rx.blocking_recv(), Some(GenEvent::Started)));
            std::thread::sleep(Duration::from_secs_f64(whole.prefill_seconds / 4.0));
            drop(rx);
            // Wherever it stopped, the answer is the one that it would have been.
            let (said, usage) = answer(&worker, &long, greedy)?.map_err(anyhow::Error::msg)?;
            assert_eq!(said, expected, "{kind:?}");
            assert!(usage.cached_tokens > 0, "{kind:?}: nothing was kept");
            assert!(
                usage.cached_tokens < usage.prompt_tokens,
                "{kind:?}: it was not given up"
            );
        }
        Ok(())
    }

    /// What this process holds, as the engine told the other processes; 0 when it holds nothing.
    fn held_bytes() -> anyhow::Result<u64> {
        let home = sydrix_format::store::sydrix_home()?;
        let text = std::fs::read_to_string(home.join("run/memory.json"))?;
        let doc: serde_json::Value = serde_json::from_str(&text)?;
        let own = doc["processes"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|p| p["pid"] == std::process::id());
        Ok(own.and_then(|p| p["reserved_bytes"].as_u64()).unwrap_or(0))
    }

    #[test]
    fn pressure_while_idle_leaves_only_the_weights_and_the_next_request_works() -> anyhow::Result<()>
    {
        let store = sydrix_format::store::ModelStore::open()?;
        if !store.sdx_path("qwen3-0.6b", "q4_k_m").is_file() {
            eprintln!("skip: qwen3-0.6b q4_k_m is not converted");
            return Ok(());
        }
        let model = crate::card::resolve("qwen3-0.6b", Some("q4_k_m"))?;
        let weights = Runtime::new(&RuntimeOptions::default())?
            .estimate_memory(
                &model.sdx,
                &load_options(sydrix::AneWeights::default(), false),
                &SessionOptions::default(),
            )?
            .weight_bytes;
        let options = WorkerOptions {
            max_context: 1024,
            memory_wait_seconds: 600,
            ..WorkerOptions::default()
        };
        let worker = Worker::start(model, &options)?;
        // First a session that nobody has used, then one with a history.
        for _ in 0..2 {
            let before = held_bytes()?;
            assert!(
                before > weights,
                "{before} with a session, {weights} weights"
            );
            // What the callback of the engine's watchdog does.
            let level = &worker.watchdog_level;
            level.store(WatchdogLevel::Release as u8, Ordering::Release);
            worker.jobs.send(Job::Watchdog)?;
            let asked = Instant::now();
            while held_bytes()? != weights {
                assert!(
                    asked.elapsed() < Duration::from_secs(1),
                    "{} held after a second, {weights} weights",
                    held_bytes()?
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            level.store(WatchdogLevel::Normal as u8, Ordering::Release);

            let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
            worker.raw(RawRequest {
                prompt: "One, two, three,".into(),
                params: GenParams {
                    sampling: Sampling::default(),
                    max_tokens: Some(4),
                    stop: Vec::new(),
                },
                events,
            })?;
            let usage = loop {
                match rx.blocking_recv() {
                    Some(GenEvent::Done { usage, .. }) => break usage,
                    Some(GenEvent::Error(e)) => anyhow::bail!("after a release: {e}"),
                    Some(GenEvent::Started | GenEvent::Output(_)) => {}
                    None => anyhow::bail!("the engine thread is gone"),
                }
            };
            assert_eq!(usage.completion_tokens, 4);
            assert_eq!(usage.cached_tokens, 0);
        }
        Ok(())
    }
}
