//! Safe wrapper over the Sydrix C ABI. `unsafe` is confined to this crate and `sydrix-sys`.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString};
use std::marker::PhantomData;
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
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Dedicated,
            units: Units::ALL,
            metallib: None,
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

/// Owning handle to an engine runtime.
pub struct Runtime {
    raw: NonNull<sys::sdx_runtime>,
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
        let mut raw = std::ptr::null_mut();
        // SAFETY: config and metallib outlive the call; raw is a valid out-pointer.
        check(unsafe { sys::sdx_runtime_create(&config, &mut raw) })?;
        NonNull::new(raw)
            .map(|raw| Self { raw })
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

    /// Engine counters since the last reset; `reset` starts a new measurement window.
    pub fn stats(&self, reset: bool) -> Result<Stats> {
        let mut s = sys::sdx_stats::default();
        // SAFETY: live runtime handle; s is writable.
        check(unsafe { sys::sdx_runtime_stats(self.raw.as_ptr(), &mut s, i32::from(reset)) })?;
        Ok(Stats {
            prefill_tokens: s.prefill_tokens,
            decode_tokens: s.decode_tokens,
            prefill_seconds: s.prefill_seconds,
            decode_seconds: s.decode_seconds,
            resident_bytes: s.resident_bytes,
            gpu_busy_fraction: s.unit_busy_fraction[1],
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
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: raw came from sdx_runtime_create and is destroyed exactly once.
        unsafe { sys::sdx_runtime_destroy(self.raw.as_ptr()) }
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

    /// Keeps the first `keep_tokens` tokens (prefix KV reuse).
    pub fn truncate(&mut self, keep_tokens: usize) -> Result<()> {
        // SAFETY: live session, exclusively borrowed.
        check(unsafe { sys::sdx_session_truncate(self.raw.as_ptr(), keep_tokens) })
    }

    pub fn n_tokens(&self) -> usize {
        // SAFETY: live session handle.
        unsafe { sys::sdx_session_n_tokens(self.raw.as_ptr()) }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: raw came from sdx_session_create and is destroyed exactly once.
        unsafe { sys::sdx_session_destroy(self.raw.as_ptr()) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub resident_bytes: u64,
    pub gpu_busy_fraction: f64,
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
