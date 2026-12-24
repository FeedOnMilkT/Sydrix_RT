//! Memory state as the engine reports it: pressure, watchdog tier, estimates (ADR-007).

use sydrix_sys as sys;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressure {
    Normal,
    Warn,
    Critical,
}

impl MemoryPressure {
    pub(crate) fn from_raw(v: u32) -> Self {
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

    pub(crate) fn from_raw(v: u32) -> Self {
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
    /// Weights, state, activations and the Neural Engine's graphs.
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub profile_budget_bytes: u64,
    pub system_reclaimable_bytes: u64,
    pub headroom_bytes: u64,
    /// Whether what the model cannot run without fits; the Neural Engine's part is optional.
    pub fits: bool,
    pub pressure: MemoryPressure,
    /// What the Neural Engine's graphs would hold once the model and a session are there; 0 for
    /// none. Part of `total_bytes`, and never decides `fits`.
    pub neural_engine_bytes: u64,
}
