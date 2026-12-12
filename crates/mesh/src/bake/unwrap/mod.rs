//! UV layout: charts grown by normal cone, each flattened conformally, then
//! packed into the texture.

mod charts;
mod lscm;
mod pack;

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::mesh::area;
use crate::{Mesh, MeshError};

/// Where every triangle lies in the texture.
pub(crate) struct Layout {
    /// Per triangle, its corners' texture coordinates in `0..1`, origin at the
    /// top-left texel corner.
    pub uvs: Vec<[Vec2; 3]>,
    /// Per triangle, its chart.
    pub charts: Vec<u32>,
}

/// Lays out `mesh`, with half-edge adjacency `twin`, in a texture of `size`
/// texels a side with `gutter` texels between charts.
pub(crate) fn unwrap(
    mesh: &Mesh,
    twin: &[u32],
    size: u32,
    gutter: u32,
) -> Result<Layout, MeshError> {
    let (charts, chart_count) = charts::grow(mesh, twin);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); chart_count];
    for (t, &c) in charts.iter().enumerate() {
        members[c as usize].push(t as u32);
    }
    let flat: Vec<(Vec<u32>, Vec<Vec2>)> = members
        .par_iter()
        .map(|faces| flatten(mesh, faces))
        .collect();
    let (locals, mut points): (Vec<Vec<u32>>, Vec<Vec<Vec2>>) = flat.into_iter().unzip();
    pack::pack(&mut points, &locals, size, gutter)?;
    let mut uvs = vec![[Vec2::ZERO; 3]; mesh.triangles.len()];
    for ((faces, local), points) in members.iter().zip(&locals).zip(&points) {
        for (k, &t) in faces.iter().enumerate() {
            uvs[t as usize] = std::array::from_fn(|corner| points[local[3 * k + corner] as usize]);
        }
    }
    Ok(Layout { uvs, charts })
}

/// One chart flattened, scaled to the surface's own area: for each corner of
/// its triangles in order, the index of its vertex among the chart's flat points.
fn flatten(mesh: &Mesh, faces: &[u32]) -> (Vec<u32>, Vec<Vec2>) {
    let mut vertices: Vec<u32> = faces
        .iter()
        .flat_map(|&t| mesh.triangles[t as usize])
        .collect();
    vertices.sort_unstable();
    vertices.dedup();
    let local = |v: u32| vertices.binary_search(&v).expect("a chart vertex") as u32;
    let corners: Vec<u32> = faces
        .iter()
        .flat_map(|&t| mesh.triangles[t as usize].map(local))
        .collect();
    let local_faces: Vec<[u32; 3]> = corners
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let points: Vec<Vec3> = vertices
        .iter()
        .map(|&v| Vec3::from(mesh.positions[v as usize]))
        .collect();
    let mut flat = lscm::flatten(&points, &local_faces);
    let surface: f32 = faces
        .iter()
        .map(|&t| area(&mesh.positions, mesh.triangles[t as usize]))
        .sum();
    let planar: f32 = local_faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|v| flat[v as usize]);
            (b - a).perp_dot(c - a).abs() / 2.0
        })
        .sum();
    let scale = (surface / planar.max(f32::MIN_POSITIVE)).sqrt();
    flat.iter_mut().for_each(|p| *p *= scale);
    (corners, flat)
}
