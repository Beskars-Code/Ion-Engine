//! Flexible dual grid to triangle mesh.

use rayon::prelude::*;

use crate::voxel::VoxelIndex;
use crate::{Mesh, MeshError};

/// Voxels sharing the grid edge that runs along each axis through a voxel's
/// max corner, in quad order.
const QUAD_OFFSETS: [[[i32; 3]; 4]; 3] = [
    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
];

/// Per-voxel output of a flexible dual grid decoder. All arrays share one order.
#[derive(Debug, Clone, Default)]
pub struct DualGrid {
    pub resolution: u32,
    pub coords: Vec<[u32; 3]>,
    /// Position of the voxel's vertex inside the voxel, each component in 0..1.
    pub offsets: Vec<[f32; 3]>,
    /// Per axis: the surface crosses the grid edge along that axis through the voxel's max corner.
    pub edge_flags: Vec<[bool; 3]>,
    /// Positive weight that picks the diagonal of the quads this voxel takes part in.
    pub split_weights: Vec<f32>,
}

/// Builds the mesh: vertex i belongs to voxel i (unused vertices included), and
/// each flagged edge whose 4 voxels all exist gives one quad, cut in two triangles.
/// Face winding is not consistent, run [`crate::clean::clean`] afterwards.
pub fn extract(grid: &DualGrid) -> Result<Mesh, MeshError> {
    let count = grid.coords.len();
    check_len("dual grid offsets", count, grid.offsets.len())?;
    check_len("dual grid edge flags", count, grid.edge_flags.len())?;
    check_len("dual grid split weights", count, grid.split_weights.len())?;
    let index = VoxelIndex::new(grid.resolution, &grid.coords)?;

    let scale = 1.0 / grid.resolution as f32;
    let positions = grid
        .coords
        .iter()
        .zip(&grid.offsets)
        .map(|(coord, offset)| {
            [0, 1, 2].map(|axis| (coord[axis] as f32 + offset[axis]) * scale - 0.5)
        })
        .collect();
    let triangles = (0..count)
        .into_par_iter()
        .flat_map_iter(|voxel| voxel_triangles(grid, &index, voxel))
        .collect();
    Ok(Mesh::new(positions, triangles))
}

fn check_len(what: &'static str, expected: usize, actual: usize) -> Result<(), MeshError> {
    if expected == actual {
        return Ok(());
    }
    Err(MeshError::LengthMismatch {
        what,
        expected,
        actual,
    })
}

fn voxel_triangles<'a>(
    grid: &'a DualGrid,
    index: &'a VoxelIndex,
    voxel: usize,
) -> impl Iterator<Item = [u32; 3]> + 'a {
    (0..3)
        .filter(move |&axis| grid.edge_flags[voxel][axis])
        .filter_map(move |axis| quad(grid, index, voxel, axis))
        .flat_map(move |corners| split(grid, corners))
}

fn quad(grid: &DualGrid, index: &VoxelIndex, voxel: usize, axis: usize) -> Option<[u32; 4]> {
    let coord = grid.coords[voxel].map(|v| v as i32);
    let mut quad = [0u32; 4];
    for (slot, offset) in quad.iter_mut().zip(QUAD_OFFSETS[axis]) {
        *slot = index.row([0, 1, 2].map(|a| coord[a] + offset[a]))?;
    }
    Some(quad)
}

fn split(grid: &DualGrid, q: [u32; 4]) -> [[u32; 3]; 2] {
    let w = q.map(|vertex| grid.split_weights[vertex as usize]);
    if w[0] * w[2] > w[1] * w[3] {
        return [[q[0], q[1], q[2]], [q[0], q[2], q[3]]];
    }
    [[q[0], q[1], q[3]], [q[3], q[1], q[2]]]
}
