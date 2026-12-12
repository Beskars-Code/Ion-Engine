//! The output vertices: one per mesh vertex, chart and side of a crease, each
//! with its chart's texture coordinate and the normal of the triangles on its
//! side of any crease, weighted by their angle at the vertex.

use std::collections::HashMap;

use glam::Vec3;

use super::unwrap::Layout;
use crate::Mesh;
use crate::mesh::{NON_MANIFOLD, corners};

/// Edges where the surface bends more than this keep separate normals on each
/// side, so shading does not smear across sharp creases.
const CREASE_DEGREES: f32 = 30.0;

pub(crate) fn split(mesh: &Mesh, twin: &[u32], layout: &Layout) -> Mesh {
    let triangles = &mesh.triangles;
    let normals: Vec<Vec3> = triangles
        .iter()
        .map(|t| {
            let [a, b, c] = corners(&mesh.positions, *t);
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();
    let groups = smooth_groups(mesh, twin, &normals);
    let mut sums: HashMap<u32, Vec3> = HashMap::new();
    for (corner, &group) in groups.iter().enumerate() {
        let (t, k) = (corner / 3, corner % 3);
        let p = corners(&mesh.positions, triangles[t]);
        let angle = (p[(k + 1) % 3] - p[k]).angle_between(p[(k + 2) % 3] - p[k]);
        *sums.entry(group).or_default() += normals[t] * if angle.is_finite() { angle } else { 0.0 };
    }
    let mut out = Mesh::new(Vec::new(), Vec::with_capacity(triangles.len()));
    let (mut out_normals, mut uvs) = (Vec::new(), Vec::new());
    let mut index: HashMap<(u32, u32), u32> = HashMap::new();
    for (t, triangle) in triangles.iter().enumerate() {
        let chart = layout.charts[t];
        out.triangles.push(std::array::from_fn(|k| {
            let group = groups[3 * t + k];
            *index.entry((group, chart)).or_insert_with(|| {
                out.positions.push(mesh.positions[triangle[k] as usize]);
                out_normals.push(sums[&group].normalize_or(normals[t]).into());
                uvs.push(layout.uvs[t][k].into());
                (out.positions.len() - 1) as u32
            })
        }));
    }
    out.normals = Some(out_normals);
    out.uvs = Some(uvs);
    out
}

/// For each corner, a group shared by the corners of its vertex reachable
/// around it across edges that bend less than a crease.
fn smooth_groups(mesh: &Mesh, twin: &[u32], normals: &[Vec3]) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..twin.len() as u32).collect();
    fn root(parent: &mut [u32], mut c: u32) -> u32 {
        while parent[c as usize] != c {
            parent[c as usize] = parent[parent[c as usize] as usize];
            c = parent[c as usize];
        }
        c
    }
    let smooth = CREASE_DEGREES.to_radians().cos();
    for (half_edge, &other) in twin.iter().enumerate() {
        let (t, o) = (half_edge / 3, other as usize / 3);
        if other >= NON_MANIFOLD
            || (other as usize) < half_edge
            || normals[t].dot(normals[o]) < smooth
        {
            continue;
        }
        let ends = [half_edge % 3, (half_edge + 1) % 3].map(|k| mesh.triangles[t][k]);
        for v in ends {
            let here = 3 * t
                + mesh.triangles[t]
                    .iter()
                    .position(|&w| w == v)
                    .expect("an edge end");
            let there = 3 * o
                + mesh.triangles[o]
                    .iter()
                    .position(|&w| w == v)
                    .expect("a shared end");
            let (a, b) = (
                root(&mut parent, here as u32),
                root(&mut parent, there as u32),
            );
            parent[a as usize] = b;
        }
    }
    (0..parent.len() as u32)
        .map(|c| root(&mut parent, c))
        .collect()
}
