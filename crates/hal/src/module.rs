//! Loads compiled kernel images (fatbin, cubin, or NUL-terminated PTX) and
//! launches their entry points. No CUDA runtime is involved.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;

use crate::error::{HalError, Result, check};
use crate::ffi::driver::{self, CUfunction, CUmodule};
use crate::stream::Stream;

const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const ELF_MAGIC: [u8; 4] = *b"\x7fELF";

/// Validates that `image` contains a self-delimited fatbin, ELF cubin, or
/// NUL-terminated PTX string so `cuModuleLoadData` cannot read past the slice.
fn validate_module_image(image: &[u8]) -> Result<()> {
    if image.is_empty() {
        return Err(HalError::InvalidModuleImage("empty image"));
    }
    if image.len() >= 16 {
        let magic = u32::from_le_bytes([image[0], image[1], image[2], image[3]]);
        if magic == FATBIN_MAGIC {
            let header_size = u16::from_le_bytes([image[6], image[7]]) as u64;
            let fat_size = u64::from_le_bytes([
                image[8], image[9], image[10], image[11], image[12], image[13], image[14],
                image[15],
            ]);
            let total = header_size
                .checked_add(fat_size)
                .ok_or(HalError::InvalidModuleImage("fatbin size overflow"))?;
            if header_size < 16 || total > image.len() as u64 {
                return Err(HalError::InvalidModuleImage("truncated fatbin image"));
            }
            return Ok(());
        }
        if image[..4] == ELF_MAGIC {
            // 64-bit little-endian ELF header is 64 bytes; verify section table lies within slice.
            if image.len() < 64 || image[4] != 2 || image[5] != 1 {
                return Err(HalError::InvalidModuleImage(
                    "truncated or unsupported ELF cubin",
                ));
            }
            let e_shoff = u64::from_le_bytes(image[40..48].try_into().unwrap());
            let e_shentsize = u16::from_le_bytes([image[58], image[59]]) as u64;
            let e_shnum = u16::from_le_bytes([image[60], image[61]]) as u64;
            let sh_end = e_shoff
                .checked_add(e_shentsize.saturating_mul(e_shnum))
                .ok_or(HalError::InvalidModuleImage("ELF section table overflow"))?;
            if sh_end > image.len() as u64 {
                return Err(HalError::InvalidModuleImage("truncated ELF cubin"));
            }
            return Ok(());
        }
    }
    if image.last() == Some(&0) {
        return Ok(());
    }
    Err(HalError::InvalidModuleImage(
        "expected complete fatbin, ELF cubin, or NUL-terminated PTX",
    ))
}

/// Verifies that `ptx` is pure ASCII PTX source text beginning with a `.version`
/// directive (after optional whitespace and `//` / `/* */` comments), guaranteeing
/// that `cuModuleLoadData` parses it strictly as NUL-terminated PTX text rather
/// than an ELF cubin, fatbin, or other lengthless binary image (F3).
fn validate_ptx_source(ptx: &CStr) -> Result<()> {
    let bytes = ptx.to_bytes();
    if bytes.is_empty() {
        return Err(HalError::InvalidModuleImage("empty PTX string"));
    }
    if !bytes
        .iter()
        .all(|&b| matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7E))
    {
        return Err(HalError::InvalidModuleImage(
            "PTX source must contain printable ASCII text only",
        ));
    }
    let text = ptx
        .to_str()
        .map_err(|_| HalError::InvalidModuleImage("non-UTF-8 PTX source"))?;
    let mut rest = text;
    loop {
        rest = rest.trim_start();
        if let Some(after_line) = rest.strip_prefix("//") {
            rest = match after_line.find('\n') {
                Some(idx) => &after_line[idx + 1..],
                None => "",
            };
        } else if let Some(after_block) = rest.strip_prefix("/*") {
            let Some(end) = after_block.find("*/") else {
                return Err(HalError::InvalidModuleImage(
                    "unterminated block comment in PTX source",
                ));
            };
            rest = &after_block[end + 2..];
        } else {
            break;
        }
    }
    if rest
        .strip_prefix(".version")
        .is_some_and(|after| after.starts_with([' ', '\t']))
    {
        Ok(())
    } else {
        Err(HalError::InvalidModuleImage(
            "PTX source must begin with a `.version` directive",
        ))
    }
}

pub struct Module {
    raw: CUmodule,
}

impl Module {
    /// Loads a NUL-terminated PTX source string into the current CUDA context.
    ///
    /// Safe because [`CStr`] guarantees NUL termination within valid memory and
    /// `validate_ptx_source` enforces pure ASCII PTX text starting with `.version`,
    /// preventing `cuModuleLoadData` from misinterpreting the input as a binary image.
    pub fn load_ptx(ptx: &CStr) -> Result<Self> {
        validate_ptx_source(ptx)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: `ptx` is validated ASCII PTX text with a NUL terminator live for this call.
        check("cuModuleLoadData", unsafe {
            driver::cuModuleLoadData(&mut raw, ptx.as_ptr().cast())
        })?;
        Ok(Self { raw })
    }

    /// Loads a compiled CUDA binary image (fatbin or ELF cubin) into the current
    /// context. The driver JIT-compiles any embedded PTX it needs for the running GPU.
    ///
    /// # Safety
    /// `cuModuleLoadData` accepts a raw pointer without a length parameter. The
    /// caller must guarantee that `image` contains a complete, well-formed NVIDIA
    /// fatbin or ELF cubin (for example, embedded at build time from `nvcc`) whose
    /// internal payload offsets all lie within `image`.
    pub unsafe fn load_binary(image: &[u8]) -> Result<Self> {
        validate_module_image(image)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: caller guarantees `image` is a complete, well-formed binary image
        // and `validate_module_image` verified the top-level header bounds.
        check("cuModuleLoadData", unsafe {
            driver::cuModuleLoadData(&mut raw, image.as_ptr().cast())
        })?;
        Ok(Self { raw })
    }

    pub fn function(&self, name: &CStr) -> Result<Function<'_>> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: module is live; name is NUL-terminated.
        check("cuModuleGetFunction", unsafe {
            driver::cuModuleGetFunction(&mut raw, self.raw, name.as_ptr())
        })?;
        Ok(Function {
            raw,
            _module: PhantomData,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: `raw` was loaded in `load` and is unloaded once.
        unsafe { driver::cuModuleUnload(self.raw) };
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

/// A kernel entry point, valid while its [`Module`] is loaded.
pub struct Function<'m> {
    raw: CUfunction,
    _module: PhantomData<&'m Module>,
}

impl Function<'_> {
    /// Enqueues the kernel on `stream`.
    ///
    /// # Safety
    /// `params` must hold one pointer per kernel parameter, each pointing at a
    /// value of exactly that parameter's type, and every device pointer passed
    /// must stay valid until the kernel completes.
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        config: LaunchConfig,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let [gx, gy, gz] = config.grid;
        let [bx, by, bz] = config.block;
        // SAFETY: upheld by the caller per the contract above.
        check("cuLaunchKernel", unsafe {
            driver::cuLaunchKernel(
                self.raw,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                config.shared_mem_bytes,
                stream.as_raw(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}
