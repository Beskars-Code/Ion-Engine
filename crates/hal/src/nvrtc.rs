//! Safe RAII wrapper over NVRTC runtime CUDA-to-PTX compilation (used by the
//! M2 autotuner to compile shape-specialized tile kernels at runtime).

use crate::device::SmVersion;
use crate::error::{HalError, Result};

/// Returns whether this build was linked with NVRTC.
pub fn nvrtc_available() -> bool {
    cfg!(ion_nvrtc)
}

/// Compiles CUDA C++ `source` into NUL-terminated PTX targeting `arch`, ready
/// to pass directly to [`crate::Module::load_ptx`].
#[cfg(ion_nvrtc)]
pub fn compile_ptx(source: &str, name: &str, arch: SmVersion) -> Result<Vec<u8>> {
    use std::ffi::{CStr, CString, c_char};

    use crate::ffi::nvrtc;

    struct ProgramGuard(nvrtc::nvrtcProgram);
    impl Drop for ProgramGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` came from `nvrtcCreateProgram` and is destroyed once.
                unsafe { nvrtc::nvrtcDestroyProgram(&mut self.0) };
            }
        }
    }

    let c_src = CString::new(source).map_err(|_| HalError::Nvrtc {
        call: "nvrtcCreateProgram",
        detail: "source contains interior NUL byte".to_owned(),
    })?;
    let c_name = CString::new(name).map_err(|_| HalError::Nvrtc {
        call: "nvrtcCreateProgram",
        detail: "program name contains interior NUL byte".to_owned(),
    })?;

    let mut raw = std::ptr::null_mut();
    // SAFETY: valid C strings and null header arrays with `num_headers = 0`.
    let rc = unsafe {
        nvrtc::nvrtcCreateProgram(
            &mut raw,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if rc != nvrtc::NVRTC_SUCCESS {
        return Err(nvrtc_err("nvrtcCreateProgram", rc, String::new()));
    }
    let guard = ProgramGuard(raw);

    let arch_flag = CString::new(format!(
        "--gpu-architecture=compute_{}{}",
        arch.major, arch.minor
    ))
    .expect("arch string is ASCII");
    let std_flag = CString::new("--std=c++17").expect("ascii");
    let opts: [*const c_char; 2] = [arch_flag.as_ptr(), std_flag.as_ptr()];

    // SAFETY: `guard.0` is live and `opts` holds 2 valid C strings.
    let rc = unsafe { nvrtc::nvrtcCompileProgram(guard.0, opts.len() as i32, opts.as_ptr()) };
    if rc != nvrtc::NVRTC_SUCCESS {
        let mut log_len = 0usize;
        let log = unsafe {
            if nvrtc::nvrtcGetProgramLogSize(guard.0, &mut log_len) == nvrtc::NVRTC_SUCCESS
                && log_len > 1
            {
                let mut buf = vec![0u8; log_len];
                if nvrtc::nvrtcGetProgramLog(guard.0, buf.as_mut_ptr().cast())
                    == nvrtc::NVRTC_SUCCESS
                {
                    CStr::from_bytes_until_nul(&buf)
                        .ok()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default()
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        };
        return Err(nvrtc_err("nvrtcCompileProgram", rc, log));
    }

    let mut ptx_len = 0usize;
    // SAFETY: program compiled successfully.
    let rc = unsafe { nvrtc::nvrtcGetPTXSize(guard.0, &mut ptx_len) };
    if rc != nvrtc::NVRTC_SUCCESS {
        return Err(nvrtc_err("nvrtcGetPTXSize", rc, String::new()));
    }
    let mut ptx = vec![0u8; ptx_len];
    let rc = unsafe { nvrtc::nvrtcGetPTX(guard.0, ptx.as_mut_ptr().cast()) };
    if rc != nvrtc::NVRTC_SUCCESS {
        return Err(nvrtc_err("nvrtcGetPTX", rc, String::new()));
    }
    Ok(ptx)
}

#[cfg(ion_nvrtc)]
fn nvrtc_err(call: &'static str, code: crate::ffi::nvrtc::nvrtcResult, log: String) -> HalError {
    use std::ffi::CStr;
    let msg = unsafe {
        let p = crate::ffi::nvrtc::nvrtcGetErrorString(code);
        if p.is_null() {
            format!("nvrtcResult({code})")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    let detail = if log.trim().is_empty() {
        msg
    } else {
        format!("{msg}: {}", log.trim())
    };
    HalError::Nvrtc { call, detail }
}

#[cfg(not(ion_nvrtc))]
pub fn compile_ptx(_source: &str, _name: &str, _arch: SmVersion) -> Result<Vec<u8>> {
    Err(HalError::NvrtcUnavailable)
}
