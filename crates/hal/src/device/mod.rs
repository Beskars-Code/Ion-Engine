//! Hardware probing and host memory operations.
//!
//! Every placement decision upstream starts from a [`DeviceProfile`].

mod bandwidth;
mod host;
mod profile;

pub(crate) use host::host_memory;
#[cfg(windows)]
pub use host::prefetch_readonly_rows;
pub use host::{available_host_memory_bytes, host_memory_bytes};
pub use profile::{DeviceProfile, MemoryKind, SmVersion};
