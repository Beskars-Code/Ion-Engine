//! The triangle mesh every stage reads and writes.

mod adjacency;

use glam::Vec3;

pub(crate) use adjacency::{NON_MANIFOLD, twins};

/// An indexed triangle mesh in the native Z-up frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// One unit normal per vertex.
    pub normals: Option<Vec<[f32; 3]>>,
    /// One texture coordinate per vertex, origin at the top-left texel corner (glTF convention).
    pub uvs: Option<Vec<[f32; 2]>>,
}

impl Mesh {
    pub fn new(positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Self {
        Self {
            positions,
            triangles,
            normals: None,
            uvs: None,
        }
    }

    /// Minimum and maximum corner of the bounding box, both zero for an empty mesh.
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let Some(first) = self.positions.first() else {
            return ([0.0; 3], [0.0; 3]);
        };
        let start = (Vec3::from(*first), Vec3::from(*first));
        let (min, max) = self.positions.iter().fold(start, |(min, max), p| {
            (min.min(Vec3::from(*p)), max.max(Vec3::from(*p)))
        });
        (min.into(), max.into())
    }

    /// Vertex normals: each triangle's normal weighted by its angle at the
    /// vertex, so how finely a surface is split around a vertex does not tilt it.
    pub fn smooth_normals(&self) -> Vec<[f32; 3]> {
        let mut sums = vec![Vec3::ZERO; self.positions.len()];
        for triangle in &self.triangles {
            let corners = corners(&self.positions, *triangle);
            let Some(normal) = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .try_normalize()
            else {
                continue;
            };
            for (k, &vertex) in triangle.iter().enumerate() {
                let at = corners[k];
                let angle = (corners[(k + 1) % 3] - at).angle_between(corners[(k + 2) % 3] - at);
                sums[vertex as usize] += normal * angle;
            }
        }
        sums.iter()
            .map(|sum| sum.try_normalize().unwrap_or(Vec3::Z).into())
            .collect()
    }

    /// Keep only referenced vertices, in first-use order.
    pub(crate) fn compact(positions: &[[f32; 3]], mut triangles: Vec<[u32; 3]>) -> Self {
        const UNUSED: u32 = u32::MAX;
        let mut renumbered = vec![UNUSED; positions.len()];
        let mut kept = Vec::new();
        for index in triangles.iter_mut().flatten() {
            let slot = &mut renumbered[*index as usize];
            if *slot == UNUSED {
                *slot = kept.len() as u32;
                kept.push(positions[*index as usize]);
            }
            *index = *slot;
        }
        Self::new(kept, triangles)
    }
}

pub(crate) fn corners(positions: &[[f32; 3]], triangle: [u32; 3]) -> [Vec3; 3] {
    triangle.map(|vertex| Vec3::from(positions[vertex as usize]))
}

pub(crate) fn area(positions: &[[f32; 3]], triangle: [u32; 3]) -> f32 {
    let [a, b, c] = corners(positions, triangle);
    (b - a).cross(c - a).length() * 0.5
}
