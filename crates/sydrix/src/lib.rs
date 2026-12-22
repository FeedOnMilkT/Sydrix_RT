//! Safe wrapper over the Sydrix C ABI. `unsafe` is confined to this crate and `sydrix-sys`.
#![allow(unsafe_code)]

use std::any::Any;
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::os::raw::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::ptr::NonNull;

use sydrix_sys as sys;

/// Error returned by every engine call; mirrors `sdx_status` plus the engine's message.
#[derive(Debug, thiserror::Error)]
#[error("{kind:?}: {message}")]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidArgument,
    Io,
    Format,
    Unsupported,
    Device,
    Internal,
    /// Over the profile's memory budget, or the system is out of memory.
    OutOfMemory,
    /// The session's `max_context` would be exceeded; the session is unchanged.
    ContextFull,
    /// Paused or aborted by the memory pressure watchdog (ADR-007 ④).
    MemoryPressure,
}

pub type Result<T> = std::result::Result<T, Error>;

fn check(status: sys::sdx_status) -> Result<()> {
    if status == sys::SDX_OK {
        return Ok(());
    }
    let kind = match status {
        sys::SDX_ERR_INVALID_ARGUMENT => ErrorKind::InvalidArgument,
        sys::SDX_ERR_IO => ErrorKind::Io,
        sys::SDX_ERR_FORMAT => ErrorKind::Format,
        sys::SDX_ERR_UNSUPPORTED => ErrorKind::Unsupported,
        sys::SDX_ERR_DEVICE => ErrorKind::Device,
        sys::SDX_ERR_OUT_OF_MEMORY => ErrorKind::OutOfMemory,
        sys::SDX_ERR_CONTEXT_FULL => ErrorKind::ContextFull,
        sys::SDX_ERR_MEMORY_PRESSURE => ErrorKind::MemoryPressure,
        _ => ErrorKind::Internal,
    };
    // SAFETY: sdx_last_error never returns NULL and points at thread-local storage that stays
    // valid until the next failing call on this thread; we copy it immediately.
    let message = unsafe { CStr::from_ptr(sys::sdx_last_error()) }
        .to_string_lossy()
        .into_owned();
    Err(Error { kind, message })
}

/// Resource profile (development-plan.md §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    #[default]
    Dedicated,
    Companion,
}

/// Compute units, as a bit mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Units(pub u32);

impl Units {
    pub const CPU: Units = Units(sys::SDX_UNIT_CPU);
    pub const GPU: Units = Units(sys::SDX_UNIT_GPU);
    pub const ANE: Units = Units(sys::SDX_UNIT_ANE);
    pub const ALL: Units = Units(sys::SDX_UNIT_ALL);

    pub fn contains(self, other: Units) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for Units {
    type Output = Units;
    fn bitor(self, rhs: Units) -> Units {
        Units(self.0 | rhs.0)
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeOptions {
    pub profile: Profile,
    pub units: Units,
    /// `None` uses the metallib built alongside the engine.
    pub metallib: Option<std::path::PathBuf>,
    /// Seconds to wait for the machine-wide GPU heavy-task slot (0 = `$SYDRIX_MEMORY_WAIT` or 0).
    pub memory_wait_seconds: u32,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Dedicated,
            units: Units::ALL,
            metallib: None,
            memory_wait_seconds: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub gpu_name: String,
    pub unified_memory_bytes: u64,
    pub gpu_recommended_working_set_bytes: u64,
    pub cpu_performance_cores: u32,
    pub cpu_efficiency_cores: u32,
    pub ane_cores: u32,
    pub available_units: Units,
}

type MemoryCbFn = dyn Fn(WatchdogLevel, MemoryPressure, &str) + Send + Sync;

struct MemoryCallbackBox {
    cb: Box<MemoryCbFn>,
}

unsafe extern "C" fn memory_cb_trampoline(
    level: sys::sdx_watchdog_level,
    pressure: sys::sdx_memory_pressure,
    reason: *const std::os::raw::c_char,
    user: *mut std::os::raw::c_void,
) {
    if user.is_null() {
        return;
    }
    // SAFETY: `user` points to a live MemoryCallbackBox owned by the Runtime; cleared before drop.
    let holder = unsafe { &*(user as *const MemoryCallbackBox) };
    let msg = if reason.is_null() {
        String::new()
    } else {
        // SAFETY: engine guarantees reason is a NUL-terminated C string for the call's duration.
        unsafe { CStr::from_ptr(reason) }
            .to_string_lossy()
            .into_owned()
    };
    (holder.cb)(
        WatchdogLevel::from_raw(level),
        MemoryPressure::from_raw(pressure),
        &msg,
    );
}

/// Owning handle to an engine runtime.
pub struct Runtime {
    raw: NonNull<sys::sdx_runtime>,
    memory_cb: Option<Box<MemoryCallbackBox>>,
}

impl Runtime {
    pub fn new(options: &RuntimeOptions) -> Result<Self> {
        // SAFETY: no arguments, no preconditions.
        let engine_abi = unsafe { sys::sdx_abi_version() };
        if engine_abi != sys::SDX_ABI_VERSION {
            return Err(Error {
                kind: ErrorKind::Unsupported,
                message: format!(
                    "engine ABI version {engine_abi} does not match the bindings ({})",
                    sys::SDX_ABI_VERSION
                ),
            });
        }
        let metallib = options
            .metallib
            .as_ref()
            .map(|p| path_to_cstring(p))
            .transpose()?;
        // SAFETY: zeroed is a valid bit pattern for this POD struct; init fills every field.
        let mut config: sys::sdx_runtime_config = unsafe { std::mem::zeroed() };
        // SAFETY: config is a valid, writable sdx_runtime_config.
        unsafe { sys::sdx_runtime_config_init(&mut config) };
        config.profile = match options.profile {
            Profile::Dedicated => sys::SDX_PROFILE_DEDICATED,
            Profile::Companion => sys::SDX_PROFILE_COMPANION,
        };
        config.allowed_units = options.units.0;
        if let Some(path) = &metallib {
            config.metallib_path = path.as_ptr();
        }
        config.memory_wait_seconds = options.memory_wait_seconds;
        let mut raw = std::ptr::null_mut();
        // SAFETY: config and metallib outlive the call; raw is a valid out-pointer.
        check(unsafe { sys::sdx_runtime_create(&config, &mut raw) })?;
        NonNull::new(raw)
            .map(|raw| Self {
                raw,
                memory_cb: None,
            })
            .ok_or_else(|| Error {
                kind: ErrorKind::Internal,
                message: "null runtime".into(),
            })
    }

    pub fn device_info(&self) -> Result<DeviceInfo> {
        // SAFETY: POD struct; the engine overwrites it entirely on success.
        let mut info: sys::sdx_device_info = unsafe { std::mem::zeroed() };
        // SAFETY: self.raw is a live runtime handle; info is writable.
        check(unsafe { sys::sdx_runtime_device_info(self.raw.as_ptr(), &mut info) })?;
        // SAFETY: the engine NUL-terminates gpu_name within its 64 bytes.
        let gpu_name = unsafe { CStr::from_ptr(info.gpu_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(DeviceInfo {
            gpu_name,
            unified_memory_bytes: info.unified_memory_bytes,
            gpu_recommended_working_set_bytes: info.gpu_recommended_working_set_bytes,
            cpu_performance_cores: info.cpu_performance_cores,
            cpu_efficiency_cores: info.cpu_efficiency_cores,
            ane_cores: info.ane_cores,
            available_units: Units(info.available_units),
        })
    }

    /// Runs the GPU smoke kernel. `ErrorKind::Unsupported` if the GPU or metallib is absent.
    pub fn selftest(&mut self) -> Result<()> {
        // SAFETY: self.raw is a live runtime handle, exclusively borrowed.
        check(unsafe { sys::sdx_runtime_selftest(self.raw.as_ptr()) })
    }

    /// Maps a `.sdx` file, validates its ArchDescriptor and prepares the execution plan.
    pub fn load_model(&self, path: &Path, options: &LoadOptions) -> Result<Model<'_>> {
        let c_path = path_to_cstring(path)?;
        // SAFETY: zeroed is valid for this POD struct; init fills every field.
        let mut opts: sys::sdx_load_options = unsafe { std::mem::zeroed() };
        // SAFETY: opts is a valid, writable sdx_load_options.
        unsafe { sys::sdx_load_options_init(&mut opts) };
        if options.verify_checksums {
            opts.flags |= sys::SDX_LOAD_VERIFY_CHECKSUMS;
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: the runtime handle is live; c_path and opts outlive the call. `Runtime` is not
        // Sync, so no other thread uses this runtime concurrently (c-abi.md §1.1).
        check(unsafe { sys::sdx_model_load(self.raw.as_ptr(), c_path.as_ptr(), &opts, &mut raw) })?;
        NonNull::new(raw)
            .map(|raw| Model {
                raw,
                _runtime: PhantomData,
            })
            .ok_or_else(|| internal("null model"))
    }

    /// Header-only memory estimate against the current profile budget and live system memory
    /// (ADR-007 ③). Does not mmap weights or allocate GPU buffers.
    pub fn estimate_memory(&self, path: &Path, options: &SessionOptions) -> Result<MemoryPlan> {
        let c_path = path_to_cstring(path)?;
        let mut opts = sys::sdx_session_options::default();
        // SAFETY: opts is a valid, writable sdx_session_options.
        unsafe { sys::sdx_session_options_init(&mut opts) };
        opts.max_context = options.max_context;
        opts.kv_dtype = match options.kv_dtype {
            KvDtype::Default => sys::SDX_KV_DEFAULT,
            KvDtype::F16 => sys::SDX_KV_F16,
            KvDtype::Q8 => sys::SDX_KV_Q8,
        };
        if options.allow_clamp_context {
            opts.flags |= sys::SDX_SESSION_CLAMP_CONTEXT;
        }
        let mut plan = sys::sdx_memory_plan::default();
        // SAFETY: plan is a valid, writable sdx_memory_plan.
        unsafe { sys::sdx_memory_plan_init(&mut plan) };
        // SAFETY: live runtime handle; c_path, opts and plan outlive the call.
        check(unsafe {
            sys::sdx_memory_estimate(self.raw.as_ptr(), c_path.as_ptr(), &opts, &mut plan)
        })?;
        Ok(MemoryPlan {
            max_context: plan.max_context,
            fit_context: plan.fit_context,
            model_context_length: plan.model_context_length,
            weight_bytes: plan.weight_bytes,
            state_bytes: plan.state_bytes,
            state_bytes_per_token: plan.state_bytes_per_token,
            activations_bytes: plan.activations_bytes,
            total_bytes: plan.total_bytes,
            available_bytes: plan.available_bytes,
            profile_budget_bytes: plan.profile_budget_bytes,
            system_reclaimable_bytes: plan.system_reclaimable_bytes,
            headroom_bytes: plan.headroom_bytes,
            fits: plan.fits != 0,
            pressure: MemoryPressure::from_raw(plan.pressure_level),
        })
    }

    /// Engine counters since the last reset; `reset` starts a new measurement window.
    pub fn stats(&self, reset: bool) -> Result<Stats> {
        let mut s = sys::sdx_stats::default();
        // SAFETY: live runtime handle; s is writable.
        check(unsafe { sys::sdx_runtime_stats(self.raw.as_ptr(), &mut s, i32::from(reset)) })?;
        // SAFETY: engine NUL-terminates watchdog_reason within its 64 bytes.
        let watchdog_reason = unsafe { CStr::from_ptr(s.watchdog_reason.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(Stats {
            prefill_tokens: s.prefill_tokens,
            decode_tokens: s.decode_tokens,
            prefill_seconds: s.prefill_seconds,
            decode_seconds: s.decode_seconds,
            resident_bytes: s.resident_bytes,
            gpu_busy_fraction: s.unit_busy_fraction[1],
            weights_bytes: s.weights_bytes,
            state_bytes: s.state_bytes,
            activations_bytes: s.activations_bytes,
            staging_bytes: s.staging_bytes,
            peak_resident_bytes: s.peak_resident_bytes,
            memory_budget_bytes: s.memory_budget_bytes,
            available_bytes: s.available_bytes,
            system_reclaimable_bytes: s.system_reclaimable_bytes,
            headroom_bytes: s.headroom_bytes,
            swap_used_bytes: s.swap_used_bytes,
            pressure: MemoryPressure::from_raw(s.pressure_level),
            watchdog_level: WatchdogLevel::from_raw(s.watchdog_level),
            watchdog_reason,
            max_cb_gpu_us: s.max_cb_gpu_us,
            command_buffer_count: s.command_buffer_count,
            cb_gap_seconds: s.cb_gap_seconds,
        })
    }

    /// Adjusts the resource controls of the runtime (c-abi.md §4.5).
    pub fn set_pacing(&mut self, pacing: &Pacing) -> Result<()> {
        let mut p = sys::sdx_pacing::default();
        // SAFETY: p is a valid, writable sdx_pacing.
        unsafe { sys::sdx_pacing_init(&mut p) };
        p.max_command_buffer_us = pacing.max_command_buffer_us;
        p.gpu_duty_cycle_pct = pacing.gpu_duty_cycle_pct;
        p.memory_budget_bytes = pacing.memory_budget_bytes;
        // SAFETY: live runtime handle, exclusively borrowed; p outlives the call.
        check(unsafe { sys::sdx_runtime_set_pacing(self.raw.as_ptr(), &p) })
    }

    /// Registers a thread-safe callback invoked from the memory watchdog thread on tier changes.
    pub fn set_memory_callback<F>(&mut self, cb: F)
    where
        F: Fn(WatchdogLevel, MemoryPressure, &str) + Send + Sync + 'static,
    {
        let boxed = Box::new(MemoryCallbackBox { cb: Box::new(cb) });
        let ptr = (&*boxed as *const MemoryCallbackBox) as *mut std::os::raw::c_void;
        // SAFETY: `boxed` lives inside `self.memory_cb` until replaced or Runtime::drop clears
        // the callback before destroying the runtime.
        unsafe { sys::sdx_set_memory_callback(self.raw.as_ptr(), Some(memory_cb_trampoline), ptr) };
        self.memory_cb = Some(boxed);
    }

    pub fn clear_memory_callback(&mut self) {
        // SAFETY: clearing callback with NULL is always safe on a live runtime.
        unsafe { sys::sdx_set_memory_callback(self.raw.as_ptr(), None, std::ptr::null_mut()) };
        self.memory_cb = None;
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: clear callback before destroying the runtime so the watchdog thread cannot
        // invoke it while tearing down, then destroy the runtime exactly once.
        unsafe {
            sys::sdx_set_memory_callback(self.raw.as_ptr(), None, std::ptr::null_mut());
            sys::sdx_runtime_destroy(self.raw.as_ptr());
        }
    }
}

fn internal(message: &str) -> Error {
    Error {
        kind: ErrorKind::Internal,
        message: message.into(),
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Hash every tensor (xxh64) against the header; slow.
    pub verify_checksums: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub model_id: String,
    pub vocab_size: u32,
    pub n_layers: u32,
    pub context_length: u32,
    pub placed_units: Units,
    pub weight_bytes: u64,
}

/// A loaded model. Borrows the runtime; sessions borrow the model, so the compiler enforces the
/// destruction order the C ABI requires.
pub struct Model<'rt> {
    raw: NonNull<sys::sdx_model>,
    _runtime: PhantomData<&'rt Runtime>,
}

impl Model<'_> {
    pub fn info(&self) -> Result<ModelInfo> {
        // SAFETY: POD struct; fully written on success.
        let mut info: sys::sdx_model_info = unsafe { std::mem::zeroed() };
        // SAFETY: live model handle; info is writable.
        check(unsafe { sys::sdx_model_info_get(self.raw.as_ptr(), &mut info) })?;
        // SAFETY: the engine NUL-terminates model_id within its 128 bytes.
        let model_id = unsafe { CStr::from_ptr(info.model_id.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(ModelInfo {
            model_id,
            vocab_size: info.vocab_size,
            n_layers: info.n_layers,
            context_length: info.context_length,
            placed_units: Units(info.placed_units),
            weight_bytes: info.weight_bytes,
        })
    }

    pub fn session(&self, options: &SessionOptions) -> Result<Session<'_>> {
        let mut opts = sys::sdx_session_options::default();
        // SAFETY: opts is a valid, writable sdx_session_options.
        unsafe { sys::sdx_session_options_init(&mut opts) };
        opts.max_context = options.max_context;
        opts.kv_dtype = match options.kv_dtype {
            KvDtype::Default => sys::SDX_KV_DEFAULT,
            KvDtype::F16 => sys::SDX_KV_F16,
            KvDtype::Q8 => sys::SDX_KV_Q8,
        };
        if options.allow_clamp_context {
            opts.flags |= sys::SDX_SESSION_CLAMP_CONTEXT;
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: live model handle; opts outlives the call; raw is a valid out-pointer.
        check(unsafe { sys::sdx_session_create(self.raw.as_ptr(), &opts, &mut raw) })?;
        NonNull::new(raw)
            .map(|raw| Session {
                raw,
                _model: PhantomData,
            })
            .ok_or_else(|| internal("null session"))
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        // SAFETY: raw came from sdx_model_load; every Session borrowing it has been dropped.
        unsafe { sys::sdx_model_destroy(self.raw.as_ptr()) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDtype {
    /// The profile decides (P1: f16 everywhere).
    #[default]
    Default,
    F16,
    /// Not implemented yet: `ErrorKind::Unsupported`.
    Q8,
}

#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    /// 0 = min(context_length, what the memory budget allows).
    pub max_context: u32,
    pub kv_dtype: KvDtype,
    /// When `max_context > 0`, clamp down to fit with a warning instead of failing (ADR-007 ③).
    pub allow_clamp_context: bool,
}

/// Sampling parameters (c-abi.md §4.4). `Default` is greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

/// Why [`Session::generate`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_tokens` tokens were accepted.
    MaxTokens,
    /// The last accepted token is one of the stop tokens.
    StopToken,
    /// The next token would exceed the session's `max_context`.
    ContextFull,
    /// The callback asked to stop.
    Callback,
    /// The memory watchdog reached L3 (or already had): the session's state was released and its
    /// token history is gone.
    MemoryPressure,
}

impl FinishReason {
    fn from_raw(v: sys::sdx_finish_reason) -> Self {
        match v {
            sys::SDX_FINISH_STOP_TOKEN => Self::StopToken,
            sys::SDX_FINISH_CONTEXT_FULL => Self::ContextFull,
            sys::SDX_FINISH_CALLBACK => Self::Callback,
            sys::SDX_FINISH_MEMORY_PRESSURE => Self::MemoryPressure,
            _ => Self::MaxTokens,
        }
    }
}

/// Limits and sampling of one [`Session::generate`] call.
#[derive(Debug, Clone, Copy)]
pub struct GenerateOptions<'a> {
    pub sampling: Sampling,
    /// At most this many tokens are generated; 0 generates nothing.
    pub max_tokens: u32,
    /// Generation ends after one of these tokens is accepted (it is accepted: in the history and
    /// passed to the callback).
    pub stop_tokens: &'a [i32],
}

impl Default for GenerateOptions<'_> {
    fn default() -> Self {
        Self {
            sampling: Sampling::default(),
            max_tokens: u32::MAX,
            stop_tokens: &[],
        }
    }
}

/// What [`Session::generate`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Generated {
    /// Tokens accepted: appended to the session's history and passed to the callback.
    pub tokens: u32,
    pub finish: FinishReason,
}

/// The closure of a `generate` call and the panic it may have raised.
struct Callback<F> {
    f: F,
    panic: Option<Box<dyn Any + Send>>,
}

/// Runs the closure for the C ABI. A panic must not unwind through C: it is caught, kept for
/// `generate` to resume once the engine has returned, and answered with "stop".
unsafe extern "C" fn token_trampoline<F: FnMut(i32) -> ControlFlow<()>>(
    token: i32,
    user: *mut c_void,
) -> c_int {
    // SAFETY: `user` is the `Callback<F>` that `generate` keeps alive on its stack for the whole
    // engine call; the engine calls us on that thread only, one call at a time.
    let state = unsafe { &mut *user.cast::<Callback<F>>() };
    if state.panic.is_some() {
        return 1;
    }
    match catch_unwind(AssertUnwindSafe(|| (state.f)(token))) {
        Ok(ControlFlow::Continue(())) => 0,
        Ok(ControlFlow::Break(())) => 1,
        Err(payload) => {
            state.panic = Some(payload);
            1
        }
    }
}

/// One conversation's KV cache and token history.
pub struct Session<'m> {
    raw: NonNull<sys::sdx_session>,
    _model: PhantomData<&'m ()>,
}

impl Session<'_> {
    /// Appends tokens and runs them; `ErrorKind::ContextFull` leaves the session unchanged.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<()> {
        // SAFETY: live session, exclusively borrowed; the slice is valid for its length.
        check(unsafe { sys::sdx_session_prefill(self.raw.as_ptr(), tokens.as_ptr(), tokens.len()) })
    }

    /// Samples one token from the pending logits, appends it and runs it.
    /// `allowed_mask`: ceil(vocab_size / 32) words, bit t%32 of word t/32 = token t allowed.
    pub fn decode(&mut self, sampling: &Sampling, allowed_mask: Option<&[u32]>) -> Result<i32> {
        let mut s = sys::sdx_sampling::default();
        // SAFETY: s is a valid, writable sdx_sampling.
        unsafe { sys::sdx_sampling_init(&mut s) };
        s.temperature = sampling.temperature;
        s.top_p = sampling.top_p;
        s.top_k = sampling.top_k;
        s.min_p = sampling.min_p;
        s.repetition_penalty = sampling.repetition_penalty;
        s.seed = sampling.seed;
        let (mask, words) = allowed_mask.map_or((std::ptr::null(), 0), |m| (m.as_ptr(), m.len()));
        let mut token = -1;
        // SAFETY: live session, exclusively borrowed; s and the mask outlive the call.
        check(unsafe { sys::sdx_session_decode(self.raw.as_ptr(), &s, mask, words, &mut token) })?;
        Ok(token)
    }

    /// Generates up to `options.max_tokens` tokens in one call: each is drawn from the pending
    /// logits, appended to the history and handed to `on_token`, which returns
    /// `ControlFlow::Break(())` to stop. Afterwards the session is exactly as after that many
    /// `decode` calls. Greedy and temperature sampling with `top_k` in `1..=64` run on the GPU
    /// with the next step already queued while `on_token` runs; other sampling settings run on
    /// the CPU one step at a time with the same results as `decode`. Token masks need `decode`.
    ///
    /// A full context and memory pressure are reported in [`Generated::finish`], not as errors.
    /// A panic in `on_token` stops generation, and is resumed here once the engine has returned,
    /// so the session stays consistent with the tokens `on_token` saw.
    pub fn generate<F>(&mut self, options: &GenerateOptions<'_>, on_token: F) -> Result<Generated>
    where
        F: FnMut(i32) -> ControlFlow<()>,
    {
        let mut s = sys::sdx_sampling::default();
        // SAFETY: s is a valid, writable sdx_sampling.
        unsafe { sys::sdx_sampling_init(&mut s) };
        s.temperature = options.sampling.temperature;
        s.top_p = options.sampling.top_p;
        s.top_k = options.sampling.top_k;
        s.min_p = options.sampling.min_p;
        s.repetition_penalty = options.sampling.repetition_penalty;
        s.seed = options.sampling.seed;
        // SAFETY: zeroed is a valid bit pattern for this POD struct; init fills every field.
        let mut opts: sys::sdx_generate_options = unsafe { std::mem::zeroed() };
        // SAFETY: opts is a valid, writable sdx_generate_options.
        unsafe { sys::sdx_generate_options_init(&mut opts) };
        let mut state = Callback {
            f: on_token,
            panic: None,
        };
        opts.max_tokens = options.max_tokens;
        opts.sampling = &s;
        opts.stop_tokens = options.stop_tokens.as_ptr();
        opts.n_stop_tokens = options.stop_tokens.len();
        opts.on_token = Some(token_trampoline::<F>);
        opts.user = (&raw mut state).cast::<c_void>();
        let mut n_tokens = 0;
        let mut reason = sys::SDX_FINISH_MAX_TOKENS;
        // SAFETY: live session, exclusively borrowed; opts, s, the stop tokens and `state` outlive
        // the call, and the trampoline never unwinds.
        let status = unsafe {
            sys::sdx_session_generate(self.raw.as_ptr(), &opts, &mut n_tokens, &mut reason)
        };
        if let Some(payload) = state.panic.take() {
            resume_unwind(payload);
        }
        check(status)?;
        Ok(Generated {
            tokens: n_tokens,
            finish: FinishReason::from_raw(reason),
        })
    }

    /// Keeps the first `keep_tokens` tokens (prefix KV reuse).
    pub fn truncate(&mut self, keep_tokens: usize) -> Result<()> {
        // SAFETY: live session, exclusively borrowed.
        check(unsafe { sys::sdx_session_truncate(self.raw.as_ptr(), keep_tokens) })
    }

    pub fn n_tokens(&self) -> usize {
        // SAFETY: live session handle.
        unsafe { sys::sdx_session_n_tokens(self.raw.as_ptr()) }
    }

    pub fn max_context(&self) -> u32 {
        // SAFETY: live session handle.
        unsafe { sys::sdx_session_max_context(self.raw.as_ptr()) as u32 }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: raw came from sdx_session_create and is destroyed exactly once.
        unsafe { sys::sdx_session_destroy(self.raw.as_ptr()) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressure {
    Normal,
    Warn,
    Critical,
}

impl MemoryPressure {
    fn from_raw(v: u32) -> Self {
        match v {
            sys::SDX_PRESSURE_WARN => Self::Warn,
            sys::SDX_PRESSURE_CRITICAL => Self::Critical,
            _ => Self::Normal,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warn => "warn",
            Self::Critical => "critical",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum WatchdogLevel {
    Normal = 0,
    Tighten = 1,
    Throttle = 2,
    Release = 3,
}

impl WatchdogLevel {
    pub fn from_u8(v: u8) -> Self {
        Self::from_raw(u32::from(v))
    }

    fn from_raw(v: u32) -> Self {
        match v {
            sys::SDX_WATCHDOG_L1_TIGHTEN => Self::Tighten,
            sys::SDX_WATCHDOG_L2_THROTTLE => Self::Throttle,
            sys::SDX_WATCHDOG_L3_RELEASE => Self::Release,
            _ => Self::Normal,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "L0 (normal)",
            Self::Tighten => "L1 (tighten)",
            Self::Throttle => "L2 (throttle)",
            Self::Release => "L3 (release)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    pub max_context: u32,
    pub fit_context: u32,
    pub model_context_length: u32,
    pub weight_bytes: u64,
    pub state_bytes: u64,
    pub state_bytes_per_token: u64,
    pub activations_bytes: u64,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub profile_budget_bytes: u64,
    pub system_reclaimable_bytes: u64,
    pub headroom_bytes: u64,
    pub fits: bool,
    pub pressure: MemoryPressure,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub resident_bytes: u64,
    pub gpu_busy_fraction: f64,
    pub weights_bytes: u64,
    pub state_bytes: u64,
    pub activations_bytes: u64,
    pub staging_bytes: u64,
    pub peak_resident_bytes: u64,
    pub memory_budget_bytes: u64,
    pub available_bytes: u64,
    pub system_reclaimable_bytes: u64,
    pub headroom_bytes: u64,
    pub swap_used_bytes: u64,
    pub pressure: MemoryPressure,
    pub watchdog_level: WatchdogLevel,
    pub watchdog_reason: String,
    pub max_cb_gpu_us: u64,
    pub command_buffer_count: u64,
    pub cb_gap_seconds: f64,
}

/// Resource controls; stored by the engine now, enforced from P4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pacing {
    pub max_command_buffer_us: u32,
    pub gpu_duty_cycle_pct: u32,
    pub memory_budget_bytes: u64,
}

impl Default for Pacing {
    fn default() -> Self {
        Self {
            max_command_buffer_us: 0,
            gpu_duty_cycle_pct: 100,
            memory_budget_bytes: 0,
        }
    }
}

/// Preamble information of a `.sdx` file, as validated by the C++ reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileInfo {
    pub format_version: u32,
    pub header_bytes: u64,
    pub data_offset: u64,
    pub file_bytes: u64,
}

pub fn inspect_file(path: &Path) -> Result<FileInfo> {
    let c_path = path_to_cstring(path)?;
    let mut info = sys::sdx_file_info::default();
    // SAFETY: c_path is NUL-terminated and outlives the call; info is writable.
    check(unsafe { sys::sdx_file_inspect(c_path.as_ptr(), &mut info) })?;
    Ok(FileInfo {
        format_version: info.format_version,
        header_bytes: info.header_bytes,
        data_offset: info.data_offset,
        file_bytes: info.file_bytes,
    })
}

pub fn engine_version() -> String {
    // SAFETY: returns a pointer to a static NUL-terminated string.
    unsafe { CStr::from_ptr(sys::sdx_version_string()) }
        .to_string_lossy()
        .into_owned()
}

fn path_to_cstring(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| Error {
        kind: ErrorKind::InvalidArgument,
        message: format!("path contains NUL: {}", path.display()),
    })
}
