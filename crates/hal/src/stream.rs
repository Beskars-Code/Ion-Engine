use crate::error::{Result, check};
use crate::ffi::driver::{self, CUevent, CUstream};

/// A non-blocking CUDA stream on the current context.
pub struct Stream {
    raw: CUstream,
}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer is a valid local.
        check("cuStreamCreate", unsafe {
            driver::cuStreamCreate(&mut raw, driver::CU_STREAM_NON_BLOCKING)
        })?;
        Ok(Self { raw })
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `raw` is a live stream.
        check("cuStreamSynchronize", unsafe {
            driver::cuStreamSynchronize(self.raw)
        })
    }

    /// Makes all future work submitted to `self` wait on `event` on the GPU.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        // SAFETY: both `self.raw` and `event.raw` are live CUDA handles.
        check("cuStreamWaitEvent", unsafe {
            driver::cuStreamWaitEvent(self.raw, event.raw, 0)
        })
    }

    pub fn as_raw(&self) -> CUstream {
        self.raw
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: `raw` was created by `new` and is destroyed once.
        unsafe { driver::cuStreamDestroy_v2(self.raw) };
    }
}

/// A timing and ordering marker recorded on a [`Stream`].
pub struct Event {
    raw: CUevent,
}

impl Event {
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer is a valid local.
        check("cuEventCreate", unsafe {
            driver::cuEventCreate(&mut raw, driver::CU_EVENT_DEFAULT)
        })?;
        Ok(Self { raw })
    }

    /// Creates a lightweight synchronization-only event (cannot be timed).
    pub fn new_sync_only() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer is a valid local.
        check("cuEventCreate", unsafe {
            driver::cuEventCreate(&mut raw, driver::CU_EVENT_DISABLE_TIMING)
        })?;
        Ok(Self { raw })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        // SAFETY: both handles are live.
        check("cuEventRecord", unsafe {
            driver::cuEventRecord(self.raw, stream.as_raw())
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `raw` is a live event.
        check("cuEventSynchronize", unsafe {
            driver::cuEventSynchronize(self.raw)
        })
    }

    /// Milliseconds between two recorded, completed events.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let mut ms = 0.0;
        // SAFETY: both events are live; out-pointer is a valid local.
        check("cuEventElapsedTime", unsafe {
            driver::cuEventElapsedTime(&mut ms, start.raw, end.raw)
        })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: `raw` was created by `new` and is destroyed once.
        unsafe { driver::cuEventDestroy_v2(self.raw) };
    }
}
