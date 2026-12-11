use std::ptr::NonNull;
use std::sync::Arc;

use super::bump::BumpCursor;
use super::{Allocation, DevicePtr, MemoryBackend, Region, Residency};
use crate::error::{Result, check};
use crate::ffi::driver::{self, CUdeviceptr};

pub struct UnifiedCoherentArena {
    alloc: Arc<Allocation>,
    base: CUdeviceptr,
    cursor: BumpCursor,
}

impl UnifiedCoherentArena {
    pub fn new(capacity: usize) -> Result<Self> {
        let mut base = 0;
        check("cuMemAllocManaged", unsafe {
            driver::cuMemAllocManaged(&mut base, capacity, driver::CU_MEM_ATTACH_GLOBAL)
        })?;
        Ok(Self {
            alloc: Arc::new(Allocation::Managed(base)),
            base,
            cursor: BumpCursor::new("UnifiedCoherentArena", capacity),
        })
    }
}

impl MemoryBackend for UnifiedCoherentArena {
    fn residency(&self) -> Residency {
        Residency::UnifiedCoherent
    }

    fn capacity_bytes(&self) -> usize {
        self.cursor.capacity()
    }

    fn used_bytes(&self) -> usize {
        self.cursor.used()
    }

    fn reserve(&mut self, bytes: usize, align: usize) -> Result<Region> {
        let offset = self.cursor.take(bytes, align)?;
        let device_ptr = DevicePtr(self.base).offset(offset);
        Ok(Region::new(
            Arc::clone(&self.alloc),
            device_ptr,
            NonNull::new(device_ptr.0 as *mut u8),
            bytes,
            Residency::UnifiedCoherent,
        ))
    }
}
