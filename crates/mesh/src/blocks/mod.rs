//! Coarse block mesh of a plain occupancy grid, for early previews.

use crate::voxel::VoxelIndex;
use crate::{Mesh, MeshError};

/// One quad per cube face that has no occupied neighbor. Faces wind outward and
/// carry flat normals, so vertices are not shared between faces.
pub fn occupancy_blocks(resolution: u32, occupied: &[[u32; 3]]) -> Result<Mesh, MeshError> {
    let index = VoxelIndex::new(resolution, occupied)?;
    let mut mesh = Mesh::new(Vec::new(), Vec::new());
    let mut normals = Vec::new();
    for coord in occupied {
        let cell = coord.map(|v| v as i32);
        for face in 0..6 {
            let (axis, positive) = (face / 2, face % 2 == 1);
            let mut neighbor = cell;
            neighbor[axis] += if positive { 1 } else { -1 };
            if index.row(neighbor).is_none() {
                push_face(&mut mesh, &mut normals, resolution, cell, axis, positive);
            }
        }
    }
    mesh.normals = Some(normals);
    Ok(mesh)
}

fn push_face(
    mesh: &mut Mesh,
    normals: &mut Vec<[f32; 3]>,
    resolution: u32,
    cell: [i32; 3],
    axis: usize,
    positive: bool,
) {
    // (u, v, axis) is a cyclic permutation, so this loop is counter-clockwise seen from +axis.
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut ring = [[0, 0], [1, 0], [1, 1], [0, 1]];
    if !positive {
        ring.reverse();
    }
    let base = mesh.positions.len() as u32;
    let mut normal = [0.0; 3];
    normal[axis] = if positive { 1.0 } else { -1.0 };
    for [du, dv] in ring {
        let mut corner = cell;
        corner[axis] += i32::from(positive);
        corner[u] += du;
        corner[v] += dv;
        mesh.positions
            .push(corner.map(|c| c as f32 / resolution as f32 - 0.5));
        normals.push(normal);
    }
    mesh.triangles.push([base, base + 1, base + 2]);
    mesh.triangles.push([base, base + 2, base + 3]);
}
