//! A loaded model.

use std::marker::PhantomData;
use std::ptr::NonNull;

use sydrix_sys as sys;

use crate::convert::owned_string;
use crate::error::{Result, check, internal};
use crate::runtime::{Runtime, Units};
use crate::session::{Session, SessionOptions};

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
