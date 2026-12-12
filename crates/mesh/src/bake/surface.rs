//! The decoded surface the attributes belong to, for moving texel points from
//! the exported mesh back onto it before sampling, as upstream does.

use glam::Vec3;

use crate::Mesh;
use crate::nearest::Nearest;

/// Farthest a texel point may sit from the decoded surface, in voxels: the
/// rebuilt surface wraps it about one voxel out and simplification moves it a
/// little more.
const REACH: i32 = 3;

pub(crate) struct Surface {
    nearest: Nearest,
    voxels: f32,
}

impl Surface {
    /// `voxels` per side over the unit cube, as in the attribute field.
    pub fn new(mesh: &Mesh, voxels: u32) -> Self {
        let scale = voxels as f32;
        let to_lattice = |v: u32| (Vec3::from(mesh.positions[v as usize]) + 0.5) * scale;
        let corners = mesh.triangles.iter().map(|t| t.map(to_lattice)).collect();
        Self {
            nearest: Nearest::new(corners, voxels),
            voxels: scale,
        }
    }

    /// The closest point of the surface to `p`, if one lies within reach.
    pub fn project(&self, p: Vec3) -> Option<Vec3> {
        let lattice = (p + 0.5) * self.voxels;
        let q = self.nearest.closest(lattice, REACH)?;
        Some(q / self.voxels - 0.5)
    }
}
