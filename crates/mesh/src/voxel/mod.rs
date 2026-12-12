//! Sparse voxel sets: coordinate lookup and per-voxel attribute sampling.
//!
//! A grid of resolution R spans `[-0.5, 0.5]^3`; voxel `(x, y, z)` covers
//! `[x, x + 1] / R - 0.5` on each axis.

mod field;
mod index;

pub use field::VoxelField;
pub use index::VoxelIndex;
