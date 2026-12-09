use crate::error::{HalError, Result, check};
use crate::ffi::driver::{self, CUcontext, CUdevice};

/// The device's primary context, retained for the lifetime of this value and
/// made current on the creating thread.
pub struct Context {
    device: CUdevice,
    raw: CUcontext,
}

impl Context {
    /// Initializes the driver and returns the number of visible CUDA devices.
    pub fn device_count() -> Result<usize> {
        // SAFETY: plain driver calls writing into locals.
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
        // SAFETY: ordinal is in range; out-pointers are valid locals.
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

    /// Binds this context to the calling thread.
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `raw` is a retained primary context.
        check("cuCtxSetCurrent", unsafe {
            driver::cuCtxSetCurrent(self.raw)
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: no arguments; acts on the current context.
        check("cuCtxSynchronize", unsafe { driver::cuCtxSynchronize() })
    }

    /// Free and total device memory in bytes, as the driver sees it now.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: out-pointers are valid locals.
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
        // SAFETY: balances the retain in `new`.
        unsafe { driver::cuDevicePrimaryCtxRelease_v2(self.device) };
    }
}
