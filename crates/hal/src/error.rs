use std::ffi::CStr;

use crate::ffi::driver::{self, CUresult};

#[derive(Debug, thiserror::Error)]
pub enum HalError {
    #[error("{call} failed with {name} ({code})")]
    Driver {
        call: &'static str,
        code: CUresult,
        name: String,
    },
    #[error("no CUDA device at ordinal {ordinal} ({count} found)")]
    NoDevice { ordinal: usize, count: usize },
    #[error("{backend} cannot reserve {requested} bytes: {available} of {capacity} left")]
    OutOfSpace {
        backend: &'static str,
        requested: usize,
        available: usize,
        capacity: usize,
    },
    #[error("region access out of bounds: offset {offset} + len {len} > {capacity}")]
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },
    #[error("region is not host-mapped (residency {0:?})")]
    NotHostMapped(crate::memory::Residency),
    #[error("{call} failed with cublasStatus_t({code})")]
    CublasLt { call: &'static str, code: i32 },
    #[error("cuBLASLt is unavailable (built without CUDA toolkit libraries)")]
    CublasLtUnavailable,
    #[error("{call} failed: {detail}")]
    Nvrtc { call: &'static str, detail: String },
    #[error("NVRTC is unavailable (built without CUDA toolkit libraries)")]
    NvrtcUnavailable,
    #[error("invalid CUDA module image: {0}")]
    InvalidModuleImage(&'static str),
}

pub type Result<T> = std::result::Result<T, HalError>;

#[cfg(ion_cublaslt)]
pub(crate) fn check_cublas(call: &'static str, code: i32) -> Result<()> {
    if code == crate::ffi::cublaslt::CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    Err(HalError::CublasLt { call, code })
}

/// Turns a driver status code into a [`HalError::Driver`] naming the call.
pub(crate) fn check(call: &'static str, code: CUresult) -> Result<()> {
    if code == driver::CUDA_SUCCESS {
        return Ok(());
    }
    let mut name = std::ptr::null();
    // SAFETY: cuGetErrorName writes a pointer to a static string or leaves it null.
    let known = unsafe { driver::cuGetErrorName(code, &mut name) } == driver::CUDA_SUCCESS;
    let name = if known && !name.is_null() {
        // SAFETY: the driver returned a valid NUL-terminated static string.
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    } else {
        "CUDA_ERROR_UNKNOWN".to_owned()
    };
    Err(HalError::Driver { call, code, name })
}
