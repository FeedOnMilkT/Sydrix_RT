//! Raw bindings to `engine/include/sydrix/sydrix.h`.
//!
//! Hand-written; the C++ side static_asserts the same struct sizes (sydrix_capi.cpp).
//! Every struct here must match the C header byte for byte; `tests` check the sizes.
#![allow(non_camel_case_types, unsafe_code)]

use std::os::raw::{c_char, c_int, c_void};

pub const SDX_ABI_VERSION: u32 = 8;

pub type sdx_status = i32;
pub const SDX_OK: sdx_status = 0;
pub const SDX_ERR_INVALID_ARGUMENT: sdx_status = 1;
pub const SDX_ERR_IO: sdx_status = 2;
pub const SDX_ERR_FORMAT: sdx_status = 3;
pub const SDX_ERR_UNSUPPORTED: sdx_status = 4;
pub const SDX_ERR_DEVICE: sdx_status = 5;
pub const SDX_ERR_INTERNAL: sdx_status = 6;
pub const SDX_ERR_OUT_OF_MEMORY: sdx_status = 7;
pub const SDX_ERR_CONTEXT_FULL: sdx_status = 8;
pub const SDX_ERR_MEMORY_PRESSURE: sdx_status = 9;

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
    pub memory_wait_seconds: u32,
    pub min_headroom_mib: u32,
    pub squeeze_mib: u32,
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
pub struct sdx_host_policy {
    pub struct_size: u32,
    pub release_model_on_pressure: u32,
    pub idle_release_seconds: u32,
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

pub type sdx_log_level = u32;
pub const SDX_LOG_DEBUG: sdx_log_level = 0;
pub const SDX_LOG_INFO: sdx_log_level = 1;
pub const SDX_LOG_WARN: sdx_log_level = 2;
pub const SDX_LOG_ERROR: sdx_log_level = 3;
pub type sdx_log_fn =
    Option<unsafe extern "C" fn(level: sdx_log_level, message: *const c_char, user: *mut c_void)>;

#[repr(C)]
pub struct sdx_model {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sdx_session {
    _private: [u8; 0],
}

pub const SDX_LOAD_VERIFY_CHECKSUMS: u32 = 1 << 0;
pub const SDX_LOAD_DRAFT_HEAD: u32 = 1 << 1;

/// `sdx_ane_weights`.
pub const SDX_ANE_DEFAULT: u32 = 0;
pub const SDX_ANE_INT8: u32 = 1;
pub const SDX_ANE_OFF: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sdx_load_options {
    pub struct_size: u32,
    pub flags: u32,
    pub calib_dir: *const c_char,
    pub ane_weights: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sdx_model_info {
    pub struct_size: u32,
    pub model_id: [c_char; 128],
    pub vocab_size: u32,
    pub n_layers: u32,
    pub context_length: u32,
    pub placed_units: u32,
    pub weight_bytes: u64,
}

pub type sdx_kv_dtype = u32;
pub const SDX_KV_DEFAULT: sdx_kv_dtype = 0;
pub const SDX_KV_F16: sdx_kv_dtype = 1;
pub const SDX_KV_Q8: sdx_kv_dtype = 2;

pub const SDX_SESSION_CLAMP_CONTEXT: u32 = 1 << 0;
pub const SDX_SESSION_DRAFTS: u32 = 1 << 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sdx_session_options {
    pub struct_size: u32,
    pub max_context: u32,
    pub kv_dtype: sdx_kv_dtype,
    pub flags: u32,
}

pub type sdx_memory_pressure = u32;
pub const SDX_PRESSURE_NORMAL: sdx_memory_pressure = 0;
pub const SDX_PRESSURE_WARN: sdx_memory_pressure = 1;
pub const SDX_PRESSURE_CRITICAL: sdx_memory_pressure = 2;

pub type sdx_watchdog_level = u32;
pub const SDX_WATCHDOG_L0_NORMAL: sdx_watchdog_level = 0;
pub const SDX_WATCHDOG_L1_TIGHTEN: sdx_watchdog_level = 1;
pub const SDX_WATCHDOG_L2_THROTTLE: sdx_watchdog_level = 2;
pub const SDX_WATCHDOG_L3_RELEASE: sdx_watchdog_level = 3;

pub type sdx_memory_fn = Option<
    unsafe extern "C" fn(
        level: sdx_watchdog_level,
        pressure: sdx_memory_pressure,
        reason: *const c_char,
        user: *mut c_void,
    ),
>;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sdx_memory_plan {
    pub struct_size: u32,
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
    pub fits: u32,
    pub pressure_level: u32,
    pub neural_engine_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sdx_sampling {
    pub struct_size: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

pub type sdx_finish_reason = u32;
pub const SDX_FINISH_MAX_TOKENS: sdx_finish_reason = 0;
pub const SDX_FINISH_STOP_TOKEN: sdx_finish_reason = 1;
pub const SDX_FINISH_CONTEXT_FULL: sdx_finish_reason = 2;
pub const SDX_FINISH_CALLBACK: sdx_finish_reason = 3;
pub const SDX_FINISH_MEMORY_PRESSURE: sdx_finish_reason = 4;
pub const SDX_FINISH_REFUSED: sdx_finish_reason = 5;

pub type sdx_token_verdict = c_int;
pub const SDX_TOKEN_GO_ON: sdx_token_verdict = 0;
pub const SDX_TOKEN_STOP: sdx_token_verdict = 1;
pub const SDX_TOKEN_REFUSE: sdx_token_verdict = 2;

/// Asked during a prefill, between passes and between the layers of long ones, whether to go on;
/// 0 = no.
pub type sdx_go_on_fn = Option<unsafe extern "C" fn(user: *mut c_void) -> c_int>;

/// Called with every token that was drawn; returns an `sdx_token_verdict`.
pub type sdx_token_fn = Option<unsafe extern "C" fn(token: i32, user: *mut c_void) -> c_int>;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sdx_generate_options {
    pub struct_size: u32,
    pub max_tokens: u32,
    pub sampling: *const sdx_sampling,
    pub stop_tokens: *const i32,
    pub n_stop_tokens: usize,
    pub on_token: sdx_token_fn,
    pub user: *mut c_void,
    pub first_mask: *const u32,
    pub first_mask_words: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sdx_pacing {
    pub struct_size: u32,
    pub max_command_buffer_us: u32,
    pub gpu_duty_cycle_pct: u32,
    pub memory_budget_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sdx_stats {
    pub struct_size: u32,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub resident_bytes: u64,
    pub unit_busy_fraction: [f64; 3],
    pub weights_bytes: u64,
    pub state_bytes: u64,
    pub activations_bytes: u64,
    pub neural_engine_bytes: u64,
    pub peak_resident_bytes: u64,
    pub memory_budget_bytes: u64,
    pub available_bytes: u64,
    pub system_reclaimable_bytes: u64,
    pub headroom_bytes: u64,
    pub swap_used_bytes: u64,
    pub pressure_level: u32,
    pub watchdog_level: u32,
    pub watchdog_reason: [c_char; 64],
    pub max_cb_gpu_us: u64,
    pub command_buffer_count: u64,
    pub cb_gap_seconds: f64,
}

impl Default for sdx_stats {
    fn default() -> Self {
        Self {
            struct_size: 0,
            prefill_tokens: 0,
            decode_tokens: 0,
            prefill_seconds: 0.0,
            decode_seconds: 0.0,
            resident_bytes: 0,
            unit_busy_fraction: [0.0; 3],
            weights_bytes: 0,
            state_bytes: 0,
            activations_bytes: 0,
            neural_engine_bytes: 0,
            peak_resident_bytes: 0,
            memory_budget_bytes: 0,
            available_bytes: 0,
            system_reclaimable_bytes: 0,
            headroom_bytes: 0,
            swap_used_bytes: 0,
            pressure_level: 0,
            watchdog_level: 0,
            watchdog_reason: [0; 64],
            max_cb_gpu_us: 0,
            command_buffer_count: 0,
            cb_gap_seconds: 0.0,
        }
    }
}

unsafe extern "C" {
    pub fn sdx_abi_version() -> u32;
    pub fn sdx_version_string() -> *const c_char;
    pub fn sdx_chip_id() -> *const c_char;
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
    pub fn sdx_runtime_host_policy(
        runtime: *const sdx_runtime,
        out_policy: *mut sdx_host_policy,
    ) -> sdx_status;
    pub fn sdx_runtime_selftest(runtime: *mut sdx_runtime) -> sdx_status;
    pub fn sdx_file_inspect(path: *const c_char, out_info: *mut sdx_file_info) -> sdx_status;
    pub fn sdx_last_error() -> *const c_char;

    pub fn sdx_set_log_callback(fn_: sdx_log_fn, user: *mut c_void, min_level: sdx_log_level);

    pub fn sdx_load_options_init(options: *mut sdx_load_options);
    pub fn sdx_model_load(
        runtime: *mut sdx_runtime,
        sdx_path: *const c_char,
        options: *const sdx_load_options,
        out_model: *mut *mut sdx_model,
    ) -> sdx_status;
    pub fn sdx_model_destroy(model: *mut sdx_model);
    pub fn sdx_model_info_get(model: *const sdx_model, out_info: *mut sdx_model_info)
    -> sdx_status;

    pub fn sdx_sampling_init(sampling: *mut sdx_sampling);
    pub fn sdx_sampling_check(sampling: *const sdx_sampling) -> sdx_status;
    pub fn sdx_session_options_init(options: *mut sdx_session_options);
    pub fn sdx_session_create(
        model: *mut sdx_model,
        options: *const sdx_session_options,
        out_session: *mut *mut sdx_session,
    ) -> sdx_status;
    pub fn sdx_session_destroy(session: *mut sdx_session);
    pub fn sdx_session_prefill(
        session: *mut sdx_session,
        tokens: *const i32,
        n_tokens: usize,
    ) -> sdx_status;
    pub fn sdx_session_prefill_while(
        session: *mut sdx_session,
        tokens: *const i32,
        n_tokens: usize,
        go_on: sdx_go_on_fn,
        user: *mut c_void,
        out_n_tokens: *mut usize,
    ) -> sdx_status;
    pub fn sdx_session_decode(
        session: *mut sdx_session,
        sampling: *const sdx_sampling,
        allowed_mask: *const u32,
        mask_words: usize,
        out_token: *mut i32,
    ) -> sdx_status;
    pub fn sdx_generate_options_init(options: *mut sdx_generate_options);
    pub fn sdx_session_generate(
        session: *mut sdx_session,
        options: *const sdx_generate_options,
        out_n_tokens: *mut u32,
        out_reason: *mut sdx_finish_reason,
    ) -> sdx_status;
    pub fn sdx_session_truncate(
        session: *mut sdx_session,
        keep_tokens: usize,
        out_kept: *mut usize,
    ) -> sdx_status;
    pub fn sdx_session_kept(
        session: *const sdx_session,
        keep_tokens: usize,
        out_kept: *mut usize,
    ) -> sdx_status;
    pub fn sdx_session_n_tokens(session: *const sdx_session) -> usize;
    pub fn sdx_session_max_context(session: *const sdx_session) -> usize;
    pub fn sdx_session_drafts(
        session: *const sdx_session,
        out_passes: *mut u64,
        out_tried: *mut u64,
        out_right: *mut u64,
    ) -> sdx_status;
    pub fn sdx_session_state_info(
        session: *const sdx_session,
        out_bytes_per_token: *mut u64,
        out_layout_id: *mut u64,
        out_window: *mut u32,
        out_carry_bytes: *mut u64,
    ) -> sdx_status;
    pub fn sdx_session_state_export(
        session: *const sdx_session,
        first: usize,
        n: usize,
        dst: *mut c_void,
        dst_bytes: usize,
        out_whole: *mut i32,
    ) -> sdx_status;
    pub fn sdx_session_state_import(
        session: *mut sdx_session,
        tokens: *const i32,
        n: usize,
        src: *const c_void,
        src_bytes: usize,
        whole: i32,
    ) -> sdx_status;
    pub fn sdx_session_carry_export(
        session: *const sdx_session,
        n_tokens: usize,
        offset: u64,
        dst: *mut c_void,
        bytes: usize,
    ) -> sdx_status;
    pub fn sdx_session_carry_import(
        session: *mut sdx_session,
        offset: u64,
        src: *const c_void,
        bytes: usize,
    ) -> sdx_status;
    pub fn sdx_session_release(session: *mut sdx_session) -> sdx_status;

    pub fn sdx_memory_plan_init(plan: *mut sdx_memory_plan);
    pub fn sdx_memory_estimate(
        runtime: *const sdx_runtime,
        sdx_path: *const c_char,
        load_options: *const sdx_load_options,
        options: *const sdx_session_options,
        out_plan: *mut sdx_memory_plan,
    ) -> sdx_status;

    pub fn sdx_pacing_init(pacing: *mut sdx_pacing);
    pub fn sdx_runtime_set_pacing(
        runtime: *mut sdx_runtime,
        pacing: *const sdx_pacing,
    ) -> sdx_status;
    pub fn sdx_runtime_stats(
        runtime: *const sdx_runtime,
        out_stats: *mut sdx_stats,
        reset: c_int,
    ) -> sdx_status;
    pub fn sdx_set_memory_callback(
        runtime: *mut sdx_runtime,
        fn_: sdx_memory_fn,
        user: *mut c_void,
    );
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
        assert_eq!(std::mem::size_of::<sdx_runtime_config>(), 40);
        assert_eq!(std::mem::size_of::<sdx_device_info>(), 104);
        assert_eq!(std::mem::size_of::<sdx_host_policy>(), 12);
        assert_eq!(std::mem::size_of::<sdx_file_info>(), 32);
        assert_eq!(std::mem::size_of::<sdx_load_options>(), 24);
        assert_eq!(std::mem::size_of::<sdx_model_info>(), 160);
        assert_eq!(std::mem::size_of::<sdx_session_options>(), 16);
        assert_eq!(std::mem::size_of::<sdx_sampling>(), 32);
        assert_eq!(std::mem::size_of::<sdx_memory_plan>(), 104);
        assert_eq!(std::mem::size_of::<sdx_pacing>(), 24);
        assert_eq!(std::mem::size_of::<sdx_stats>(), 248);
        assert_eq!(std::mem::size_of::<sdx_generate_options>(), 64);
    }
}
