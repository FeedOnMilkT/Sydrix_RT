//! Safe wrapper over the Sydrix C ABI. `unsafe` is confined to this crate and `sydrix-sys`.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString};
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
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: raw came from sdx_runtime_create and is destroyed exactly once.
        unsafe { sys::sdx_runtime_destroy(self.raw.as_ptr()) }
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
