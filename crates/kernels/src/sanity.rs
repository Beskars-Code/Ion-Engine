use std::ffi::c_void;

use ion_hal::{DiscreteVramArena, LaunchConfig, MemoryBackend, Stream};

use crate::error::{KernelError, Result};
use crate::images;

const ELEMENTS: u32 = 4096;
const BASE: u32 = 7;

/// Loads the embedded `sanity` fatbin, launches `ion_sanity_iota`, and checks
/// the result on the host. Requires a current [`ion_hal::Context`].
pub fn run_sanity_kernel() -> Result<()> {
    let module = images::load_embedded("sanity")?;
    let function = module.function(c"ion_sanity_iota")?;
    let bytes = ELEMENTS as usize * size_of::<u32>();
    let mut arena = DiscreteVramArena::new(bytes)?;
    let out = arena.reserve(bytes, 256)?;
    let stream = Stream::new()?;

    let (mut out_ptr, mut base, mut n) = (out.device_ptr().0, BASE, ELEMENTS);
    let mut params = [
        (&raw mut out_ptr).cast::<c_void>(),
        (&raw mut base).cast::<c_void>(),
        (&raw mut n).cast::<c_void>(),
    ];
    let config = LaunchConfig {
        grid: [ELEMENTS.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        shared_mem_bytes: 0,
    };
    // SAFETY: params match `(unsigned int*, unsigned int, unsigned int)` and
    // the output region outlives the synchronized launch.
    unsafe { function.launch(&stream, config, &mut params)? };
    stream.synchronize()?;

    let mut host = vec![0u8; bytes];
    out.read_to_host(&mut host)?;
    for (index, chunk) in host.chunks_exact(4).enumerate() {
        let actual = u32::from_ne_bytes(chunk.try_into().unwrap());
        let expected = BASE + index as u32;
        if actual != expected {
            return Err(KernelError::SanityMismatch {
                index,
                expected,
                actual,
            });
        }
    }
    Ok(())
}
