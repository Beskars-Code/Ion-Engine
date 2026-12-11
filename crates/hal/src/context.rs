use crate::error::{HalError, Result, check};
use crate::ffi::driver::{self, CUcontext, CUdevice};

pub struct Context {
    device: CUdevice,
    raw: CUcontext,
}

impl Context {
    pub fn device_count() -> Result<usize> {
        unsafe {
            check("cuInit", driver::cuInit(0))?;
            let mut count = 0;
            check("cuDeviceGetCount", driver::cuDeviceGetCount(&mut count))?;
            Ok(count.max(0) as usize)
        }
    }

    pub fn new(ordinal: usize) -> Result<Self> {
        let count = Self::device_count()?;
        if ordinal >= count {
            return Err(HalError::NoDevice { ordinal, count });
        }
        unsafe {
            let mut device = 0;
            check(
                "cuDeviceGet",
                driver::cuDeviceGet(&mut device, ordinal as i32),
            )?;
            let mut raw = std::ptr::null_mut();
            check(
                "cuDevicePrimaryCtxRetain",
                driver::cuDevicePrimaryCtxRetain(&mut raw, device),
            )?;
            let context = Self { device, raw };
            context.make_current()?;
            Ok(context)
        }
    }

    pub fn make_current(&self) -> Result<()> {
        check("cuCtxSetCurrent", unsafe {
            driver::cuCtxSetCurrent(self.raw)
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        check("cuCtxSynchronize", unsafe { driver::cuCtxSynchronize() })
    }

    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0, 0);
        check("cuMemGetInfo", unsafe {
            driver::cuMemGetInfo_v2(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    pub(crate) fn device(&self) -> CUdevice {
        self.device
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { driver::cuDevicePrimaryCtxRelease_v2(self.device) };
    }
}
