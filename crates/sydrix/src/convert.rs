//! Strings across the C ABI.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};

/// Copies a C string returned by the engine.
///
/// # Safety
/// `s` points to a NUL-terminated string that stays valid during the call.
pub(crate) unsafe fn owned_string(s: *const c_char) -> String {
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

pub(crate) fn path_to_cstring(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| Error {
        kind: ErrorKind::InvalidArgument,
        message: format!("path contains NUL: {}", path.display()),
    })
}
