//! Safe wrapper over the Sydrix C ABI. `unsafe` is confined to this crate and `sydrix-sys`.
#![allow(unsafe_code)]

use std::path::Path;

use sydrix_sys as sys;

mod convert;
mod error;
mod memory;
mod model;
mod runtime;
mod session;

pub use error::{Error, ErrorKind, Result};
pub use memory::{MemoryPlan, MemoryPressure, WatchdogLevel};
pub use model::{AneWeights, LoadOptions, Model, ModelInfo};
pub use runtime::{DeviceInfo, HostPolicy, Pacing, Profile, Runtime, RuntimeOptions, Stats, Units};
pub use session::{
    DraftStats, FinishReason, GenerateOptions, Generated, KvDtype, Sampling, Session,
    SessionOptions, Verdict,
};

use convert::{owned_string, path_to_cstring};
use error::check;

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
    unsafe { owned_string(sys::sdx_version_string()) }
}

/// Id of this machine's chip, e.g. `apple-m2-pro-16gc`: names calibration directories and
/// benchmark baselines.
pub fn chip_id() -> String {
    // SAFETY: returns a pointer to a static NUL-terminated string.
    unsafe { owned_string(sys::sdx_chip_id()) }
}
