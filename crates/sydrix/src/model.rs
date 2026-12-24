//! A loaded model.

use std::ffi::CString;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::ptr::NonNull;

use sydrix_sys as sys;

use crate::convert::{owned_string, path_to_cstring};
use crate::error::{Result, check, internal};
use crate::runtime::{Runtime, Units};
use crate::session::{Session, SessionOptions};

#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Hash every tensor (xxh64) against the header; slow.
    pub verify_checksums: bool,
    /// Sharing prefill with the Neural Engine.
    pub ane: AneWeights,
    /// Calibration of this model (default: `$SYDRIX_HOME/calib/<chip>/<model-id>`).
    pub calib_dir: Option<PathBuf>,
}

impl LoadOptions {
    /// The raw options, and the string that `calib_dir` of them points to, which has to stay alive
    /// as long as they are used.
    pub(crate) fn to_raw(&self) -> Result<(sys::sdx_load_options, Option<CString>)> {
        // SAFETY: zeroed is valid for this POD struct; init fills every field.
        let mut opts: sys::sdx_load_options = unsafe { std::mem::zeroed() };
        // SAFETY: opts is a valid, writable sdx_load_options.
        unsafe { sys::sdx_load_options_init(&mut opts) };
        if self.verify_checksums {
            opts.flags |= sys::SDX_LOAD_VERIFY_CHECKSUMS;
        }
        opts.ane_weights = self.ane.to_sys();
        let calib_dir = self.calib_dir.as_deref().map(path_to_cstring).transpose()?;
        if let Some(dir) = &calib_dir {
            opts.calib_dir = dir.as_ptr();
        }
        Ok((opts, calib_dir))
    }
}

/// Weights of the Neural Engine's copy of FFN shares (ADR-010). Without graphs of that width for
/// the model (`scripts/dev ane-calibrate`) prefill runs on the GPU alone, as with `Off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AneWeights {
    #[default]
    Int8,
    /// Half the extra memory of `Int8`, less accurate, not faster.
    Int4,
    Off,
}

impl AneWeights {
    pub(crate) fn to_sys(self) -> u32 {
        match self {
            Self::Int8 => sys::SDX_ANE_INT8,
            Self::Int4 => sys::SDX_ANE_INT4,
            Self::Off => sys::SDX_ANE_OFF,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub model_id: String,
    pub vocab_size: u32,
    pub n_layers: u32,
    pub context_length: u32,
    pub placed_units: Units,
    pub weight_bytes: u64,
    /// Layers whose FFN the Neural Engine takes part in now, during prefill.
    pub shared_layers: u32,
}

/// A loaded model. Borrows the runtime; sessions borrow the model, so the compiler enforces the
/// destruction order the C ABI requires.
pub struct Model<'rt> {
    pub(crate) raw: NonNull<sys::sdx_model>,
    pub(crate) _runtime: PhantomData<&'rt Runtime>,
}

impl Model<'_> {
    pub fn info(&self) -> Result<ModelInfo> {
        // SAFETY: POD struct; fully written on success.
        let mut info: sys::sdx_model_info = unsafe { std::mem::zeroed() };
        // SAFETY: live model handle; info is writable.
        check(unsafe { sys::sdx_model_info_get(self.raw.as_ptr(), &mut info) })?;
        // SAFETY: the engine NUL-terminates model_id within its 128 bytes.
        let model_id = unsafe { owned_string(info.model_id.as_ptr()) };
        Ok(ModelInfo {
            model_id,
            vocab_size: info.vocab_size,
            n_layers: info.n_layers,
            context_length: info.context_length,
            placed_units: Units(info.placed_units),
            weight_bytes: info.weight_bytes,
            shared_layers: info.shared_layers,
        })
    }

    pub fn session(&self, options: &SessionOptions) -> Result<Session<'_>> {
        let opts = options.to_raw();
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
