use ion_hal::DevicePtr;

use crate::error::{EngineError, Result};
use crate::media::streaming::GpuBuffer;

pub(crate) fn allocate_workspace<const N: usize>(
    sizes: [usize; N],
) -> Result<(GpuBuffer, [DevicePtr; N])> {
    let mut offsets = [0; N];
    let mut capacity = 0usize;
    for (offset, size) in offsets.iter_mut().zip(sizes) {
        *offset = capacity;
        capacity = size
            .checked_next_multiple_of(256)
            .and_then(|aligned| capacity.checked_add(aligned))
            .ok_or_else(|| {
                EngineError::InvalidMediaRequest("DiT workspace size overflow".into())
            })?;
    }
    let arena = GpuBuffer::alloc(capacity)?;
    let pointers = offsets.map(|offset| arena.ptr().offset(offset));
    Ok((arena, pointers))
}
