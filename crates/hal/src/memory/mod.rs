//! Where tensors live. The planner composes one or more [`MemoryBackend`]s per
//! machine: a VRAM arena plus host offload on discrete GPUs, a single
//! coherent arena on unified-memory machines. A new memory topology is one new
//! backend; callers only see [`Region`]s.

mod bump;
mod discrete;
mod tiered_host;
mod unified;

use std::ptr::NonNull;
use std::sync::Arc;

pub use discrete::DiscreteVramArena;
pub use tiered_host::{ReadOnlyHostMapping, TieredHostOffload};
pub use unified::UnifiedCoherentArena;

use crate::error::{HalError, Result, check};
use crate::ffi::driver::{self, CUdeviceptr};
use crate::stream::Stream;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePtr(pub u64);

impl DevicePtr {
    pub fn offset(self, bytes: usize) -> Self {
        Self(self.0 + bytes as u64)
    }

    /// Blocking copy from device address `self` into host slice `dst`.
    ///
    /// # Safety
    /// `self` must point to at least `dst.len()` valid device-accessible bytes.
    pub unsafe fn copy_to_host(self, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        check("cuMemcpyDtoH", unsafe {
            driver::cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), self.0, dst.len())
        })
    }

    /// Blocking copy from host slice `src` to device address `self`, synchronized
    /// across the context so non-blocking streams observe the write.
    ///
    /// # Safety
    /// `self` must point to at least `src.len()` valid writable device bytes.
    pub unsafe fn copy_from_host(self, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        check("cuMemcpyHtoD", unsafe {
            driver::cuMemcpyHtoD_v2(self.0, src.as_ptr().cast(), src.len())
        })?;
        check("cuCtxSynchronize", unsafe { driver::cuCtxSynchronize() })
    }

    /// Stream-ordered copy from host slice `src` to device address `self`.
    ///
    /// # Safety
    /// `self` must point to at least `src.len()` valid writable bytes and `src`
    /// must remain valid until the copy completes on `stream`.
    pub unsafe fn copy_from_host_async(self, src: &[u8], stream: &Stream) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        check("cuMemcpyHtoDAsync", unsafe {
            driver::cuMemcpyHtoDAsync_v2(self.0, src.as_ptr().cast(), src.len(), stream.as_raw())
        })
    }

    /// Stream-ordered copy from device address `self` into host slice `dst`.
    ///
    /// # Safety
    /// `self` must point to at least `dst.len()` valid device bytes and `dst`
    /// must remain valid until `stream` completes.
    pub unsafe fn copy_to_host_async(self, dst: &mut [u8], stream: &Stream) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        check("cuMemcpyDtoHAsync", unsafe {
            driver::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr().cast(),
                self.0,
                dst.len(),
                stream.as_raw(),
            )
        })
    }

    /// Asynchronous device-to-device copy of `bytes` bytes from `src` to `self`.
    ///
    /// # Safety
    /// Both `self` and `src` must point to at least `bytes` valid device-accessible
    /// bytes and remain live until `stream` completes.
    pub unsafe fn copy_from_device_async(
        self,
        src: DevicePtr,
        bytes: usize,
        stream: &Stream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check("cuMemcpyDtoDAsync", unsafe {
            driver::cuMemcpyDtoDAsync_v2(self.0, src.0, bytes, stream.as_raw())
        })
    }

    /// Asynchronous zero-fill of `bytes` bytes at `self`.
    ///
    /// # Safety
    /// `self` must point to at least `bytes` valid writable device bytes.
    pub unsafe fn zero_async(self, bytes: usize, stream: &Stream) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check("cuMemsetD8Async", unsafe {
            driver::cuMemsetD8Async(self.0, 0, bytes, stream.as_raw())
        })
    }
}

/// Which physical pool a region sits in, and so what a GPU read costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// Device VRAM: full memory bandwidth.
    DeviceLocal,
    /// Page-locked host RAM mapped into the GPU address space: reads cross
    /// PCIe, so only sparse or cold data goes here.
    PinnedHostMapped,
    /// One coherent pool shared by CPU and GPU (GB10): zero-copy both ways.
    UnifiedCoherent,
}

/// Shared allocation owner keeping the backing CUDA memory live for as long as
/// any [`Region`] referencing it exists.
pub(crate) enum Allocation {
    Device(CUdeviceptr),
    PinnedHost(NonNull<u8>),
    Managed(CUdeviceptr),
}

// SAFETY: CUDA allocations are device/host addresses released via driver calls.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        match *self {
            Self::Device(ptr) | Self::Managed(ptr) => {
                // SAFETY: `ptr` came from cuMemAlloc / cuMemAllocManaged and is freed once.
                unsafe { driver::cuMemFree_v2(ptr) };
            }
            Self::PinnedHost(ptr) => {
                // SAFETY: `ptr` came from cuMemHostAlloc and is freed once.
                unsafe { driver::cuMemFreeHost(ptr.as_ptr().cast()) };
            }
        }
    }
}

/// A reserved span inside a backend. Holds a reference to the backing
/// allocation so it can never dangle even if the arena drops first.
#[derive(Clone)]
pub struct Region {
    alloc: Arc<Allocation>,
    device_ptr: DevicePtr,
    host_ptr: Option<NonNull<u8>>,
    bytes: usize,
    residency: Residency,
}

impl std::fmt::Debug for Region {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Region")
            .field("device_ptr", &self.device_ptr)
            .field("bytes", &self.bytes)
            .field("residency", &self.residency)
            .finish()
    }
}

impl Region {
    pub(crate) fn new(
        alloc: Arc<Allocation>,
        device_ptr: DevicePtr,
        host_ptr: Option<NonNull<u8>>,
        bytes: usize,
        residency: Residency,
    ) -> Self {
        Self {
            alloc,
            device_ptr,
            host_ptr,
            bytes,
            residency,
        }
    }

    pub fn device_ptr(&self) -> DevicePtr {
        self.device_ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn residency(&self) -> Residency {
        self.residency
    }

    fn check_bounds(&self, offset: usize, len: usize) -> Result<()> {
        if offset.checked_add(len).is_some_and(|end| end <= self.bytes) {
            return Ok(());
        }
        Err(HalError::OutOfBounds {
            offset,
            len,
            capacity: self.bytes,
        })
    }

    /// Blocking copy of the region's first `dst.len()` bytes to host memory.
    pub fn read_to_host(&self, dst: &mut [u8]) -> Result<()> {
        self.read_to_host_offset(0, dst)
    }

    /// Blocking copy of `dst.len()` bytes starting at `offset` to host memory.
    pub fn read_to_host_offset(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.check_bounds(offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.alloc` keeps the memory live and bounds were checked above.
        unsafe { self.device_ptr.offset(offset).copy_to_host(dst) }
    }

    /// Stream-ordered copy of the region's first `dst.len()` bytes to host memory,
    /// synchronizing `stream` before returning so `dst` holds the final bytes.
    pub fn read_to_host_on_stream(&self, dst: &mut [u8], stream: &Stream) -> Result<()> {
        self.check_bounds(0, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.alloc` keeps device memory live and `stream.synchronize()`
        // completes before `dst` leaves this call.
        unsafe { self.device_ptr.copy_to_host_async(dst, stream)? };
        stream.synchronize()
    }

    /// Blocking copy from host memory into the start of this region, synchronized
    /// so non-blocking streams observe the uploaded bytes.
    pub fn write_from_host(&self, src: &[u8]) -> Result<()> {
        self.check_bounds(0, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        if let Some(host_ptr) = self.host_ptr {
            // SAFETY: `self.alloc` keeps `host_ptr` valid for `self.bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr.as_ptr(), src.len());
            }
            return Ok(());
        }
        // SAFETY: `self.alloc` keeps device memory live and bounds were checked above.
        unsafe { self.device_ptr.copy_from_host(src) }
    }

    /// Stream-ordered copy from pageable host memory into the start of this region.
    /// Synchronizes `stream` before returning so pageable `src` may drop safely
    /// while preserving strict stream order with subsequent kernels on `stream`.
    pub fn write_from_host_on_stream(&self, src: &[u8], stream: &Stream) -> Result<()> {
        self.check_bounds(0, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        if let Some(host_ptr) = self.host_ptr {
            stream.synchronize()?;
            // SAFETY: `stream` is idle and `self.alloc` keeps `host_ptr` valid.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr.as_ptr(), src.len());
            }
            return Ok(());
        }
        // SAFETY: `self.alloc` keeps device memory live and `stream.synchronize()`
        // completes before `src` leaves this call.
        unsafe { self.device_ptr.copy_from_host_async(src, stream)? };
        stream.synchronize()
    }

    /// Writes `src` directly into a pinned-host or unified-coherent region
    /// without synchronizing any stream.
    ///
    /// # Safety
    /// No in-flight GPU kernel or DMA copy may read or write the overwritten
    /// bytes concurrently.
    pub unsafe fn write_host_mapped(&self, src: &[u8]) -> Result<()> {
        self.check_bounds(0, src.len())?;
        let Some(host_ptr) = self.host_ptr else {
            return Err(HalError::NotHostMapped(self.residency));
        };
        if !src.is_empty() {
            // SAFETY: caller guarantees no concurrent GPU access and bounds are checked.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr.as_ptr(), src.len());
            }
        }
        Ok(())
    }

    /// Reads `dst.len()` bytes directly from a pinned-host or unified-coherent region
    /// without synchronizing any stream.
    ///
    /// # Safety
    /// No in-flight GPU kernel or DMA copy may write the read bytes concurrently.
    pub unsafe fn read_host_mapped(&self, dst: &mut [u8]) -> Result<()> {
        self.check_bounds(0, dst.len())?;
        let Some(host_ptr) = self.host_ptr else {
            return Err(HalError::NotHostMapped(self.residency));
        };
        if !dst.is_empty() {
            // SAFETY: caller guarantees GPU writes finished and bounds are checked.
            unsafe {
                std::ptr::copy_nonoverlapping(host_ptr.as_ptr(), dst.as_mut_ptr(), dst.len());
            }
        }
        Ok(())
    }

    /// Enqueues an asynchronous copy of the first `bytes` from `src` into `self`
    /// on `stream`. Issues non-blocking `cuMemcpyHtoDAsync_v2` / `cuMemcpyDtoHAsync_v2`
    /// for pinned host memory and `cuMemcpyDtoDAsync_v2` for device-to-device copies.
    ///
    /// # Safety
    /// Both `self` and `src` must remain live and unmodified in the copied range
    /// until `stream` completes the transfer.
    pub unsafe fn copy_from_region_async(
        &self,
        src: &Region,
        bytes: usize,
        stream: &Stream,
    ) -> Result<()> {
        // SAFETY: forwarded with zero offsets and identical lifetime contract.
        unsafe { self.copy_range_from_region_async(0, src, 0, bytes, stream) }
    }

    /// Enqueues an asynchronous copy of `bytes` from `src[src_offset..]` into
    /// `self[dst_offset..]` on `stream`, selecting HtoD, DtoH, or DtoD by residency.
    ///
    /// # Safety
    /// Both `self` and `src` must remain live and unmodified in their copied ranges
    /// until `stream` completes the transfer.
    pub unsafe fn copy_range_from_region_async(
        &self,
        dst_offset: usize,
        src: &Region,
        src_offset: usize,
        bytes: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.check_bounds(dst_offset, bytes)?;
        src.check_bounds(src_offset, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        if let Some(src_host) = src.host_ptr
            && self.host_ptr.is_none()
        {
            // SAFETY: bounds checked above; `src` is pinned host memory live until `stream` finishes.
            return check("cuMemcpyHtoDAsync", unsafe {
                driver::cuMemcpyHtoDAsync_v2(
                    self.device_ptr.offset(dst_offset).0,
                    src_host.as_ptr().add(src_offset).cast(),
                    bytes,
                    stream.as_raw(),
                )
            });
        }
        if let Some(dst_host) = self.host_ptr
            && src.host_ptr.is_none()
        {
            // SAFETY: bounds checked above; `self` is pinned host memory live until `stream` finishes.
            return check("cuMemcpyDtoHAsync", unsafe {
                driver::cuMemcpyDtoHAsync_v2(
                    dst_host.as_ptr().add(dst_offset).cast(),
                    src.device_ptr.offset(src_offset).0,
                    bytes,
                    stream.as_raw(),
                )
            });
        }
        // SAFETY: both regions are device-accessible and bounds were checked above.
        unsafe {
            self.device_ptr.offset(dst_offset).copy_from_device_async(
                src.device_ptr.offset(src_offset),
                bytes,
                stream,
            )
        }
    }

    /// Asynchronous zero-fill of the entire region on `stream`.
    pub fn zero_async(&self, stream: &Stream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        if self.residency == Residency::PinnedHostMapped
            && let Some(host_ptr) = self.host_ptr
        {
            // `cuMemsetD8Async` is not universally valid on DEVICEMAP pinned host allocations.
            stream.synchronize()?;
            // SAFETY: stream is idle and `self.alloc` keeps `host_ptr` valid for `self.bytes`.
            unsafe {
                std::ptr::write_bytes(host_ptr.as_ptr(), 0, self.bytes);
            }
            return Ok(());
        }
        // SAFETY: `self.alloc` keeps the region live for `self.bytes`.
        unsafe { self.device_ptr.zero_async(self.bytes, stream) }
    }

    /// Returns a bounded sub-region sharing ownership of the backing allocation.
    pub fn subregion(&self, offset: usize, bytes: usize) -> Result<Self> {
        self.check_bounds(offset, bytes)?;
        Ok(Self {
            alloc: Arc::clone(&self.alloc),
            device_ptr: self.device_ptr.offset(offset),
            // SAFETY: `offset <= self.bytes` within the same backing allocation.
            host_ptr: self.host_ptr.map(|p| unsafe { p.add(offset) }),
            bytes,
            residency: self.residency,
        })
    }
}

/// A pool that hands out [`Region`]s. Implementations own one slab and
/// sub-allocate it; weights and caches are sized up front by the planner, so
/// there is no per-region free.
pub trait MemoryBackend {
    fn residency(&self) -> Residency;
    fn capacity_bytes(&self) -> usize;
    fn used_bytes(&self) -> usize;
    fn reserve(&mut self, bytes: usize, align: usize) -> Result<Region>;
}
