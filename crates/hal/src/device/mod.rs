//! Startup hardware probing. Every placement decision upstream starts from a
//! [`DeviceProfile`], so new GPU generations only change what is probed here.

mod bandwidth;
mod host;
mod profile;

pub use host::host_memory_bytes;
pub use profile::{DeviceProfile, MemoryKind, SmVersion};
