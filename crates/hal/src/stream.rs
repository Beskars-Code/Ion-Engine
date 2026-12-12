use crate::error::{Result, check};
use crate::ffi::driver::{self, CUevent, CUstream};

pub struct Stream {
    raw: CUstream,
}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check("cuStreamCreate", unsafe {
            driver::cuStreamCreate(&mut raw, driver::CU_STREAM_NON_BLOCKING)
        })?;
        Ok(Self { raw })
    }

    pub fn synchronize(&self) -> Result<()> {
        check("cuStreamSynchronize", unsafe {
            driver::cuStreamSynchronize(self.raw)
        })
    }

    pub fn wait_event(&self, event: &Event) -> Result<()> {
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
        unsafe { driver::cuStreamDestroy_v2(self.raw) };
    }
}

pub struct Event {
    raw: CUevent,
}

impl Event {
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check("cuEventCreate", unsafe {
            driver::cuEventCreate(&mut raw, driver::CU_EVENT_DEFAULT)
        })?;
        Ok(Self { raw })
    }

    pub fn new_sync_only() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check("cuEventCreate", unsafe {
            driver::cuEventCreate(&mut raw, driver::CU_EVENT_DISABLE_TIMING)
        })?;
        Ok(Self { raw })
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        check("cuEventRecord", unsafe {
            driver::cuEventRecord(self.raw, stream.as_raw())
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        check("cuEventSynchronize", unsafe {
            driver::cuEventSynchronize(self.raw)
        })
    }

    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let mut ms = 0.0;
        check("cuEventElapsedTime", unsafe {
            driver::cuEventElapsedTime(&mut ms, start.raw, end.raw)
        })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { driver::cuEventDestroy_v2(self.raw) };
    }
}
