//! Raw bindings to `engine/include/sydrix/sydrix.h`.
//!
//! Hand-written while the ABI is tiny; switch to bindgen in P1 (development-plan.md §3.2).
//! Every struct here must match the C header byte for byte; `tests` check the sizes.
#![allow(non_camel_case_types, unsafe_code)]

use std::os::raw::c_char;

pub const SDX_ABI_VERSION: u32 = 1;

pub type sdx_status = i32;
pub const SDX_OK: sdx_status = 0;
pub const SDX_ERR_INVALID_ARGUMENT: sdx_status = 1;
pub const SDX_ERR_IO: sdx_status = 2;
pub const SDX_ERR_FORMAT: sdx_status = 3;
pub const SDX_ERR_UNSUPPORTED: sdx_status = 4;
pub const SDX_ERR_DEVICE: sdx_status = 5;
pub const SDX_ERR_INTERNAL: sdx_status = 6;

pub type sdx_profile = u32;
pub const SDX_PROFILE_DEDICATED: sdx_profile = 0;
pub const SDX_PROFILE_COMPANION: sdx_profile = 1;

pub const SDX_UNIT_CPU: u32 = 1 << 0;
pub const SDX_UNIT_GPU: u32 = 1 << 1;
pub const SDX_UNIT_ANE: u32 = 1 << 2;
pub const SDX_UNIT_ALL: u32 = SDX_UNIT_CPU | SDX_UNIT_GPU | SDX_UNIT_ANE;

#[repr(C)]
pub struct sdx_runtime {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sdx_runtime_config {
    pub struct_size: u32,
    pub profile: sdx_profile,
    pub allowed_units: u32,
    pub metallib_path: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sdx_device_info {
    pub struct_size: u32,
    pub gpu_name: [c_char; 64],
    pub unified_memory_bytes: u64,
    pub gpu_recommended_working_set_bytes: u64,
    pub cpu_performance_cores: u32,
    pub cpu_efficiency_cores: u32,
    pub ane_cores: u32,
    pub available_units: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sdx_file_info {
    pub struct_size: u32,
    pub format_version: u32,
    pub header_bytes: u64,
    pub data_offset: u64,
    pub file_bytes: u64,
}

unsafe extern "C" {
    pub fn sdx_abi_version() -> u32;
    pub fn sdx_version_string() -> *const c_char;
    pub fn sdx_runtime_config_init(config: *mut sdx_runtime_config);
    pub fn sdx_runtime_create(
        config: *const sdx_runtime_config,
        out_runtime: *mut *mut sdx_runtime,
    ) -> sdx_status;
    pub fn sdx_runtime_destroy(runtime: *mut sdx_runtime);
    pub fn sdx_runtime_device_info(
        runtime: *const sdx_runtime,
        out_info: *mut sdx_device_info,
    ) -> sdx_status;
    pub fn sdx_runtime_selftest(runtime: *mut sdx_runtime) -> sdx_status;
    pub fn sdx_file_inspect(path: *const c_char, out_info: *mut sdx_file_info) -> sdx_status;
    pub fn sdx_last_error() -> *const c_char;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_matches_header() {
        // SAFETY: no arguments, no state.
        assert_eq!(unsafe { sdx_abi_version() }, SDX_ABI_VERSION);
    }

    #[test]
    fn struct_layouts_match_c() {
        assert_eq!(std::mem::size_of::<sdx_runtime_config>(), 24);
        assert_eq!(std::mem::size_of::<sdx_device_info>(), 104);
        assert_eq!(std::mem::size_of::<sdx_file_info>(), 32);
    }
}
