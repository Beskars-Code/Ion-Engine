//! Hardware probing and host memory operations.
//!
//! Every placement decision upstream starts from a [`DeviceProfile`].

mod bandwidth;
mod host;
mod profile;

pub(crate) use host::host_memory;
pub use host::host_memory_bytes;
#[cfg(windows)]
pub use host::prefetch_readonly_rows;
pub use profile::{DeviceProfile, MemoryKind, SmVersion};
