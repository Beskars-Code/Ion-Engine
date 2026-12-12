use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;

use crate::error::{HalError, Result, check};
use crate::ffi::driver::{self, CUfunction, CUmodule};
use crate::stream::Stream;

const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const ELF_MAGIC: [u8; 4] = *b"\x7fELF";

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
    functions: RefCell<HashMap<Box<CStr>, CUfunction>>,
}

impl Module {
    pub fn load_ptx(ptx: &CStr) -> Result<Self> {
        validate_ptx_source(ptx)?;
        let mut raw = std::ptr::null_mut();
        check("cuModuleLoadData", unsafe {
            driver::cuModuleLoadData(&mut raw, ptx.as_ptr().cast())
        })?;
        Ok(Self {
            raw,
            functions: RefCell::default(),
        })
    }

    pub unsafe fn load_binary(image: &[u8]) -> Result<Self> {
        validate_module_image(image)?;
        let mut raw = std::ptr::null_mut();
        check("cuModuleLoadData", unsafe {
            driver::cuModuleLoadData(&mut raw, image.as_ptr().cast())
        })?;
        Ok(Self {
            raw,
            functions: RefCell::default(),
        })
    }

    pub fn function(&self, name: &CStr) -> Result<Function<'_>> {
        let mut functions = self.functions.borrow_mut();
        let raw = if let Some(&raw) = functions.get(name) {
            raw
        } else {
            let mut raw = std::ptr::null_mut();
            check("cuModuleGetFunction", unsafe {
                driver::cuModuleGetFunction(&mut raw, self.raw, name.as_ptr())
            })?;
            functions.insert(name.into(), raw);
            raw
        };
        Ok(Function {
            raw,
            _module: PhantomData,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { driver::cuModuleUnload(self.raw) };
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

pub struct Function<'m> {
    raw: CUfunction,
    _module: PhantomData<&'m Module>,
}

impl Function<'_> {
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        config: LaunchConfig,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let [gx, gy, gz] = config.grid;
        let [bx, by, bz] = config.block;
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
