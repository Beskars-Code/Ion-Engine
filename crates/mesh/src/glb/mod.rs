//! glTF 2.0 binary files: one mesh with a primitive and a metallic-roughness material
//! per part, PNG textures shared by all of them.
//!
//! glTF is Y-up, so vertices are stored as `(x, z, -y)` of the native frame and
//! turned back on read.

mod read;
mod write;

pub use read::read;
pub use write::write;

const MAGIC: u32 = 0x4654_6C67;
const VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;
const COMPONENT_U32: u64 = 5125;
const COMPONENT_F32: u64 = 5126;

fn to_y_up([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, z, -y]
}

fn from_y_up([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, -z, y]
}
