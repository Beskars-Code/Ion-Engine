use std::sync::Arc;

use super::bump::BumpCursor;
use super::{Allocation, DevicePtr, MemoryBackend, Region, Residency};
use crate::error::{Result, check};
use crate::ffi::driver::{self, CUdeviceptr};

/// One VRAM slab for hot weights, KV blocks and recurrent state (RTX 5080).
pub struct DiscreteVramArena {
    alloc: Arc<Allocation>,
    base: CUdeviceptr,
    cursor: BumpCursor,
}

impl DiscreteVramArena {
    pub fn new(capacity: usize) -> Result<Self> {
        let mut base = 0;
        // SAFETY: out-pointer is a valid local; requires a current context.
        check("cuMemAlloc", unsafe {
            driver::cuMemAlloc_v2(&mut base, capacity)
        })?;
        Ok(Self {
            alloc: Arc::new(Allocation::Device(base)),
            base,
            cursor: BumpCursor::new("DiscreteVramArena", capacity),
        })
    }
}

impl MemoryBackend for DiscreteVramArena {
    fn residency(&self) -> Residency {
        Residency::DeviceLocal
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
            DevicePtr(self.base).offset(offset),
            None,
            bytes,
            Residency::DeviceLocal,
        ))
    }
}
