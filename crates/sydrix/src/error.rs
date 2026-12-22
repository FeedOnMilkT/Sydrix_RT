//! Engine status codes as Rust errors.

use sydrix_sys as sys;

use crate::convert::owned_string;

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

pub(crate) fn check(status: sys::sdx_status) -> Result<()> {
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
    let message = unsafe { owned_string(sys::sdx_last_error()) };
    Err(Error { kind, message })
}

pub(crate) fn internal(message: &str) -> Error {
    Error {
        kind: ErrorKind::Internal,
        message: message.into(),
    }
}
