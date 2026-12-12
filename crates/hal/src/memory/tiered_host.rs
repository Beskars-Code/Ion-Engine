use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use super::bump::BumpCursor;
use super::{Allocation, DevicePtr, MemoryBackend, Region, Residency};
use crate::error::{Result, check};
use crate::ffi::driver::{self, CUdeviceptr};

pub struct TieredHostOffload {
    alloc: Arc<Allocation>,
    host: NonNull<u8>,
    device: CUdeviceptr,
    cursor: BumpCursor,
}

impl TieredHostOffload {
    pub fn new(capacity: usize) -> Result<Self> {
        let mut host: *mut c_void = std::ptr::null_mut();
        let mut device = 0;
        unsafe {
            check(
                "cuMemHostAlloc",
                driver::cuMemHostAlloc(
                    &mut host,
                    capacity,
                    driver::CU_MEMHOSTALLOC_PORTABLE | driver::CU_MEMHOSTALLOC_DEVICEMAP,
                ),
            )?;
            if let Err(error) = check(
                "cuMemHostGetDevicePointer",
                driver::cuMemHostGetDevicePointer_v2(&mut device, host, 0),
            ) {
                driver::cuMemFreeHost(host);
                return Err(error);
            }
        }
        let host = NonNull::new(host.cast()).expect("cuMemHostAlloc succeeded with null");
        Ok(Self {
            alloc: Arc::new(Allocation::PinnedHost(host)),
            host,
            device,
            cursor: BumpCursor::new("TieredHostOffload", capacity),
        })
    }
}

impl MemoryBackend for TieredHostOffload {
    fn residency(&self) -> Residency {
        Residency::PinnedHostMapped
    }

    fn capacity_bytes(&self) -> usize {
        self.cursor.capacity()
    }

    fn used_bytes(&self) -> usize {
        self.cursor.used()
    }

    fn reserve(&mut self, bytes: usize, align: usize) -> Result<Region> {
        let offset = self.cursor.take(bytes, align)?;
        Ok(Region::new(
            Arc::clone(&self.alloc),
            DevicePtr(self.device).offset(offset),
            Some(unsafe { self.host.add(offset) }),
            bytes,
            Residency::PinnedHostMapped,
        ))
    }
}

pub struct ReadOnlyHostMapping {
    host: *mut c_void,
    device: DevicePtr,
    bytes: usize,
}

impl ReadOnlyHostMapping {
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn new(ptr: *const u8, bytes: usize) -> Result<Self> {
        let host = ptr.cast_mut().cast();
        let mut device = 0;
        unsafe {
            check(
                "cuMemHostRegister",
                driver::cuMemHostRegister_v2(
                    host,
                    bytes,
                    driver::CU_MEMHOSTREGISTER_DEVICEMAP | driver::CU_MEMHOSTREGISTER_READ_ONLY,
                ),
            )?;
            if let Err(error) = check(
                "cuMemHostGetDevicePointer",
                driver::cuMemHostGetDevicePointer_v2(&mut device, host, 0),
            ) {
                driver::cuMemHostUnregister(host);
                return Err(error);
            }
        }
        Ok(Self {
            host,
            device: DevicePtr(device),
            bytes,
        })
    }

    pub fn device_ptr(&self) -> DevicePtr {
        self.device
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

unsafe impl Send for ReadOnlyHostMapping {}

impl Drop for ReadOnlyHostMapping {
    fn drop(&mut self) {
        unsafe { driver::cuMemHostUnregister(self.host) };
    }
}
