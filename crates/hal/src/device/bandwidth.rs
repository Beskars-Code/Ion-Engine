use crate::error::{Result, check};
use crate::ffi::driver;
use crate::memory::{DiscreteVramArena, MemoryBackend};
use crate::stream::{Event, Stream};

const WARMUP_COPIES: u32 = 20;
const TIMED_COPIES: u32 = 50;

/// Device-to-device copy bandwidth in GB/s (1e9 bytes). Each copy reads and
/// writes `bytes`, so traffic is counted twice, matching how `ncu` reports
/// DRAM throughput.
pub(super) fn measure_copy_gb_s(bytes: usize) -> Result<f64> {
    let mut arena = DiscreteVramArena::new(bytes * 2)?;
    let src = arena.reserve(bytes, 256)?.device_ptr().0;
    let dst = arena.reserve(bytes, 256)?.device_ptr().0;
    let stream = Stream::new()?;
    let copy = || {
        // SAFETY: both regions are live and `bytes` long.
        check("cuMemcpyDtoDAsync", unsafe {
            driver::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.as_raw())
        })
    };

    for _ in 0..WARMUP_COPIES {
        copy()?;
    }
    let (start, end) = (Event::new()?, Event::new()?);
    start.record(&stream)?;
    for _ in 0..TIMED_COPIES {
        copy()?;
    }
    end.record(&stream)?;
    end.synchronize()?;

    let seconds = f64::from(Event::elapsed_ms(&start, &end)?) / 1e3;
    let moved = 2.0 * bytes as f64 * f64::from(TIMED_COPIES);
    Ok(moved / seconds / 1e9)
}
