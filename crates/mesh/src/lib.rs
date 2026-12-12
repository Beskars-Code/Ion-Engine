//! CPU mesh pipeline for 3D generative models.
//!
//! The usual path is: voxels in, [`dual_grid::extract`], [`clean::clean`],
//! [`simplify::simplify`], [`bake::bake`], [`glb::write`]. Separately,
//! [`glb::read`] loads a file this crate wrote and [`render::RenderMesh`]
//! draws it in software.
//!
//! Every [`Mesh`] in this crate lives in the model's native frame: Z-up,
//! right-handed, the asset inside `[-0.5, 0.5]^3`, its front facing -Y.
//! Only the GLB boundary converts to and from glTF's Y-up frame.

pub mod asset;
pub mod bake;
pub mod blocks;
pub mod clean;
pub mod dual_grid;
pub mod glb;
pub mod mesh;
pub mod render;
pub mod simplify;
pub mod voxel;

mod error;
mod nearest;

pub use asset::{AlphaMode, Asset, Part, PbrTextures};
pub use error::MeshError;
pub use mesh::Mesh;
