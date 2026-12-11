mod bandwidth;
mod host;
mod profile;

pub(crate) use host::host_memory;
#[cfg(windows)]
pub use host::prefetch_readonly_rows;
pub use host::{available_host_memory_bytes, host_memory_bytes, release_resident_pages};
pub use profile::{DeviceProfile, MemoryKind, SmVersion};
