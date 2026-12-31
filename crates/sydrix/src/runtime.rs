//! The engine runtime: device, memory estimate, counters, pacing and the watchdog callback.

use std::marker::PhantomData;
use std::os::raw::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::time::Duration;

use sydrix_sys as sys;

use crate::convert::{owned_string, path_to_cstring};
use crate::error::{Error, ErrorKind, Result, check, internal};
use crate::memory::{MemoryPlan, MemoryPressure, WatchdogLevel};
use crate::model::{LoadOptions, Model};
use crate::session::SessionOptions;

/// Resource profile.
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

/// "gpu+ane"
impl std::fmt::Display for Units {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = [(Self::CPU, "cpu"), (Self::GPU, "gpu"), (Self::ANE, "ane")];
        let used: Vec<_> = names
            .iter()
            .filter(|(unit, _)| self.contains(*unit))
            .map(|(_, name)| *name)
            .collect();
        f.write_str(&used.join("+"))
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
    /// `None` uses `sydrix.metallib` next to the running program, as in the prebuilt package, or
    /// else the one in the build directory.
    pub metallib: Option<PathBuf>,
    /// Seconds to wait for the machine-wide GPU heavy-task slot (0 = `$SYDRIX_MEMORY_WAIT` or 0).
    pub memory_wait_seconds: u32,
    /// Least memory (MiB) left to the system when a model needs the rest; 0 = the profile's, which
    /// this can only lower.
    pub min_headroom_mib: u32,
    /// Most memory (MiB) that loading a model may squeeze out of idle programs when the system has
    /// too little left; 0 = nothing.
    pub squeeze_mib: u32,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Dedicated,
            units: Units::ALL,
            metallib: None,
            memory_wait_seconds: 0,
            min_headroom_mib: 0,
            squeeze_mib: 0,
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

#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub resident_bytes: u64,
    pub gpu_busy_fraction: f64,
    pub ane_busy_fraction: f64,
    pub weights_bytes: u64,
    pub state_bytes: u64,
    pub activations_bytes: u64,
    /// The Neural Engine's graphs. weights + state + activations + this = `resident_bytes`.
    pub neural_engine_bytes: u64,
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

/// Resource controls; they take effect at once, and 0 is the profile's value for each of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Pacing {
    pub max_command_buffer_us: u32,
    /// Largest share of the time the GPU works for this runtime; 100 = no limit.
    pub gpu_duty_cycle_pct: u32,
    pub memory_budget_bytes: u64,
}

type MemoryCbFn = dyn Fn(WatchdogLevel, MemoryPressure, &str) + Send + Sync;

struct MemoryCallbackBox {
    cb: Box<MemoryCbFn>,
}

unsafe extern "C" fn memory_cb_trampoline(
    level: sys::sdx_watchdog_level,
    pressure: sys::sdx_memory_pressure,
    reason: *const c_char,
    user: *mut c_void,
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
        unsafe { owned_string(reason) }
    };
    (holder.cb)(
        WatchdogLevel::from_raw(level),
        MemoryPressure::from_raw(pressure),
        &msg,
    );
}

/// The part of the resource profile that the owner of models and sessions carries out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPolicy {
    /// At `WatchdogLevel::Release` the model goes too, not only the session.
    pub release_model_on_pressure: bool,
    /// Release session and model after this long without a request.
    pub idle_release: Option<Duration>,
}

/// The kernels in the directory of a program, whose path may be a symbolic link to it.
fn metallib_beside(program: &Path) -> Option<PathBuf> {
    let path = program
        .canonicalize()
        .ok()?
        .with_file_name("sydrix.metallib");
    path.is_file().then_some(path)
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
            .clone()
            .or_else(|| metallib_beside(&std::env::current_exe().ok()?))
            .map(|p| path_to_cstring(&p))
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
        config.min_headroom_mib = options.min_headroom_mib;
        config.squeeze_mib = options.squeeze_mib;
        let mut raw = std::ptr::null_mut();
        // SAFETY: config and metallib outlive the call; raw is a valid out-pointer.
        check(unsafe { sys::sdx_runtime_create(&config, &mut raw) })?;
        NonNull::new(raw)
            .map(|raw| Self {
                raw,
                memory_cb: None,
            })
            .ok_or_else(|| internal("null runtime"))
    }

    pub fn device_info(&self) -> Result<DeviceInfo> {
        // SAFETY: POD struct; the engine overwrites it entirely on success.
        let mut info: sys::sdx_device_info = unsafe { std::mem::zeroed() };
        // SAFETY: self.raw is a live runtime handle; info is writable.
        check(unsafe { sys::sdx_runtime_device_info(self.raw.as_ptr(), &mut info) })?;
        // SAFETY: the engine NUL-terminates gpu_name within its 64 bytes.
        let gpu_name = unsafe { owned_string(info.gpu_name.as_ptr()) };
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

    /// What the resource profile asks of the program around the engine.
    pub fn host_policy(&self) -> Result<HostPolicy> {
        let mut p = sys::sdx_host_policy::default();
        // SAFETY: self.raw is a live runtime handle; p is writable.
        check(unsafe { sys::sdx_runtime_host_policy(self.raw.as_ptr(), &mut p) })?;
        Ok(HostPolicy {
            release_model_on_pressure: p.release_model_on_pressure != 0,
            idle_release: (p.idle_release_seconds != 0)
                .then(|| Duration::from_secs(p.idle_release_seconds.into())),
        })
    }

    /// Runs the GPU smoke kernel. `ErrorKind::Unsupported` if the engine's kernels cannot run here:
    /// no GPU, no metallib, or a GPU without simdgroup matrices, as in a virtual machine.
    pub fn selftest(&mut self) -> Result<()> {
        // SAFETY: self.raw is a live runtime handle, exclusively borrowed.
        check(unsafe { sys::sdx_runtime_selftest(self.raw.as_ptr()) })
    }

    /// Maps a `.sdx` file, validates its ArchDescriptor and prepares the execution plan.
    pub fn load_model(&self, path: &Path, options: &LoadOptions) -> Result<Model<'_>> {
        let c_path = path_to_cstring(path)?;
        let (opts, _calib_dir) = options.to_raw()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the runtime handle is live; c_path, opts and the calib_dir that it points to outlive the call. `Runtime` is not
        // Sync, so no other thread uses this runtime concurrently (c-abi.md §1.1).
        check(unsafe { sys::sdx_model_load(self.raw.as_ptr(), c_path.as_ptr(), &opts, &mut raw) })?;
        NonNull::new(raw)
            .map(|raw| Model {
                raw,
                _runtime: PhantomData,
            })
            .ok_or_else(|| internal("null model"))
    }

    /// Memory estimate against the current profile budget and live system memory (ADR-007 ③).
    /// Reads only the file's header and the calibration data: does not mmap weights or allocate GPU
    /// buffers. Pass the options that `load_model` will get, they decide which graphs of the Neural
    /// Engine count.
    pub fn estimate_memory(
        &self,
        path: &Path,
        load: &LoadOptions,
        options: &SessionOptions,
    ) -> Result<MemoryPlan> {
        let c_path = path_to_cstring(path)?;
        let (load_opts, _calib_dir) = load.to_raw()?;
        let opts = options.to_raw();
        let mut plan = sys::sdx_memory_plan::default();
        // SAFETY: plan is a valid, writable sdx_memory_plan.
        unsafe { sys::sdx_memory_plan_init(&mut plan) };
        // SAFETY: live runtime handle; c_path, the options (and the calib_dir of load_opts) and plan
        // outlive the call.
        check(unsafe {
            sys::sdx_memory_estimate(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                &load_opts,
                &opts,
                &mut plan,
            )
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
            neural_engine_bytes: plan.neural_engine_bytes,
        })
    }

    /// Engine counters since the last reset; `reset` starts a new measurement window.
    pub fn stats(&self, reset: bool) -> Result<Stats> {
        let mut s = sys::sdx_stats::default();
        // SAFETY: live runtime handle; s is writable.
        check(unsafe { sys::sdx_runtime_stats(self.raw.as_ptr(), &mut s, i32::from(reset)) })?;
        // SAFETY: engine NUL-terminates watchdog_reason within its 64 bytes.
        let watchdog_reason = unsafe { owned_string(s.watchdog_reason.as_ptr()) };
        Ok(Stats {
            prefill_tokens: s.prefill_tokens,
            decode_tokens: s.decode_tokens,
            prefill_seconds: s.prefill_seconds,
            decode_seconds: s.decode_seconds,
            resident_bytes: s.resident_bytes,
            gpu_busy_fraction: s.unit_busy_fraction[1],
            ane_busy_fraction: s.unit_busy_fraction[2],
            weights_bytes: s.weights_bytes,
            state_bytes: s.state_bytes,
            activations_bytes: s.activations_bytes,
            neural_engine_bytes: s.neural_engine_bytes,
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
        let ptr = (&*boxed as *const MemoryCallbackBox) as *mut c_void;
        // SAFETY: `boxed` lives inside `self.memory_cb` until replaced or Runtime::drop clears
        // the callback before destroying the runtime.
        unsafe { sys::sdx_set_memory_callback(self.raw.as_ptr(), Some(memory_cb_trampoline), ptr) };
        self.memory_cb = Some(boxed);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_next_to_the_program_come_first() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("sydrix-beside-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("package"))?;
        let program = dir.join("package/sydrix");
        std::fs::write(&program, "")?;
        assert_eq!(metallib_beside(&program), None);

        let metallib = dir.join("package/sydrix.metallib");
        std::fs::write(&metallib, "")?;
        let link = dir.join("sydrix"); // as in a directory of $PATH
        std::os::unix::fs::symlink(&program, &link)?;
        assert_eq!(metallib_beside(&link), Some(metallib.canonicalize()?));
        std::fs::remove_dir_all(dir)
    }
}
