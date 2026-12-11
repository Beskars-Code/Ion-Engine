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

    pub unsafe fn copy_to_host(self, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        check("cuMemcpyDtoH", unsafe {
            driver::cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), self.0, dst.len())
        })
    }

    pub unsafe fn copy_from_host(self, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        check("cuMemcpyHtoD", unsafe {
            driver::cuMemcpyHtoD_v2(self.0, src.as_ptr().cast(), src.len())
        })?;
        check("cuCtxSynchronize", unsafe { driver::cuCtxSynchronize() })
    }

    pub unsafe fn copy_from_host_async(self, src: &[u8], stream: &Stream) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        check("cuMemcpyHtoDAsync", unsafe {
            driver::cuMemcpyHtoDAsync_v2(self.0, src.as_ptr().cast(), src.len(), stream.as_raw())
        })
    }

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

    pub unsafe fn zero_async(self, bytes: usize, stream: &Stream) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check("cuMemsetD8Async", unsafe {
            driver::cuMemsetD8Async(self.0, 0, bytes, stream.as_raw())
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    DeviceLocal,
    PinnedHostMapped,
    UnifiedCoherent,
}

pub(crate) enum Allocation {
    Device(CUdeviceptr),
    PinnedHost(NonNull<u8>),
    Managed(CUdeviceptr),
}

unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        match *self {
            Self::Device(ptr) | Self::Managed(ptr) => {
                unsafe { driver::cuMemFree_v2(ptr) };
            }
            Self::PinnedHost(ptr) => {
                unsafe { driver::cuMemFreeHost(ptr.as_ptr().cast()) };
            }
        }
    }
}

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

    pub fn read_to_host(&self, dst: &mut [u8]) -> Result<()> {
        self.read_to_host_offset(0, dst)
    }

    pub fn read_to_host_offset(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        self.check_bounds(offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        unsafe { self.device_ptr.offset(offset).copy_to_host(dst) }
    }

    pub fn read_to_host_on_stream(&self, dst: &mut [u8], stream: &Stream) -> Result<()> {
        self.check_bounds(0, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        unsafe { self.device_ptr.copy_to_host_async(dst, stream)? };
        stream.synchronize()
    }

    pub fn write_from_host(&self, src: &[u8]) -> Result<()> {
        self.check_bounds(0, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        if let Some(host_ptr) = self.host_ptr {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr.as_ptr(), src.len());
            }
            return Ok(());
        }
        unsafe { self.device_ptr.copy_from_host(src) }
    }

    pub fn write_from_host_on_stream(&self, src: &[u8], stream: &Stream) -> Result<()> {
        self.check_bounds(0, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        if let Some(host_ptr) = self.host_ptr {
            stream.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr.as_ptr(), src.len());
            }
            return Ok(());
        }
        unsafe { self.device_ptr.copy_from_host_async(src, stream)? };
        stream.synchronize()
    }

    pub unsafe fn write_host_mapped(&self, src: &[u8]) -> Result<()> {
        self.check_bounds(0, src.len())?;
        let Some(host_ptr) = self.host_ptr else {
            return Err(HalError::NotHostMapped(self.residency));
        };
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), host_ptr.as_ptr(), src.len());
            }
        }
        Ok(())
    }

    pub unsafe fn read_host_mapped(&self, dst: &mut [u8]) -> Result<()> {
        self.check_bounds(0, dst.len())?;
        let Some(host_ptr) = self.host_ptr else {
            return Err(HalError::NotHostMapped(self.residency));
        };
        if !dst.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(host_ptr.as_ptr(), dst.as_mut_ptr(), dst.len());
            }
        }
        Ok(())
    }

    pub unsafe fn copy_from_region_async(
        &self,
        src: &Region,
        bytes: usize,
        stream: &Stream,
    ) -> Result<()> {
        unsafe { self.copy_range_from_region_async(0, src, 0, bytes, stream) }
    }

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
            return check("cuMemcpyDtoHAsync", unsafe {
                driver::cuMemcpyDtoHAsync_v2(
                    dst_host.as_ptr().add(dst_offset).cast(),
                    src.device_ptr.offset(src_offset).0,
                    bytes,
                    stream.as_raw(),
                )
            });
        }
        unsafe {
            self.device_ptr.offset(dst_offset).copy_from_device_async(
                src.device_ptr.offset(src_offset),
                bytes,
                stream,
            )
        }
    }

    pub fn zero_async(&self, stream: &Stream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        if self.residency == Residency::PinnedHostMapped
            && let Some(host_ptr) = self.host_ptr
        {
            stream.synchronize()?;
            unsafe {
                std::ptr::write_bytes(host_ptr.as_ptr(), 0, self.bytes);
            }
            return Ok(());
        }
        unsafe { self.device_ptr.zero_async(self.bytes, stream) }
    }

    pub fn subregion(&self, offset: usize, bytes: usize) -> Result<Self> {
        self.check_bounds(offset, bytes)?;
        Ok(Self {
            alloc: Arc::clone(&self.alloc),
            device_ptr: self.device_ptr.offset(offset),
            host_ptr: self.host_ptr.map(|p| unsafe { p.add(offset) }),
            bytes,
            residency: self.residency,
        })
    }
}

pub trait MemoryBackend {
    fn residency(&self) -> Residency;
    fn capacity_bytes(&self) -> usize;
    fn used_bytes(&self) -> usize;
    fn reserve(&mut self, bytes: usize, align: usize) -> Result<Region>;
}
