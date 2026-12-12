//! Turns a raw extracted mesh into a closed, outward-facing surface without
//! floating specks.

mod band;
mod contour;
mod cube;

use std::collections::BTreeMap;

use glam::Vec3;

use self::band::Band;
use crate::Mesh;
use crate::mesh::area;

#[derive(Debug, Clone)]
pub struct CleanOptions {
    /// Connected components with less than this share of the total surface area
    /// are removed, and so are those that wind inward: cavities nobody sees.
    pub min_component_area_fraction: f32,
    /// Cells per side of the grid the surface is rebuilt on, over the unit cube:
    /// the resolution of the voxels the mesh came from.
    pub resolution: u32,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            min_component_area_fraction: 1e-5,
            resolution: 512,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CleanReport {
    pub degenerate_triangles_removed: usize,
    pub components_kept: usize,
    pub components_removed: usize,
}

#[derive(Debug, Clone)]
pub struct Cleaned {
    pub mesh: Mesh,
    pub report: CleanReport,
}

/// Rebuilds the mesh as a closed, manifold surface wound outward, at the grid
/// resolution, the way upstream's narrow band dual contouring does: the new
/// surface is where the distance to the input reaches one cell, so it wraps the
/// input about one cell out whatever its holes, winding or inner walls. Thin
/// parts thicken by two cells, gaps under two cells close, and the shells left
/// inside solid parts wind inward and are removed. Normals and UVs are not
/// carried over.
pub fn clean(mesh: &Mesh, options: &CleanOptions) -> Cleaned {
    let input: Vec<[u32; 3]> = mesh
        .triangles
        .iter()
        .copied()
        .filter(|triangle| area(&mesh.positions, *triangle) > 0.0)
        .collect();
    let degenerate_triangles_removed = mesh.triangles.len() - input.len();

    let band = Band::new(options.resolution, &mesh.positions, &input);
    let (positions, mut triangles) = contour::contour(&band);
    let component = components(positions.len(), &triangles);
    // Per component: area, and enclosed volume, negative for a hidden cavity.
    // Ordered by id so the area total sums alike on every run.
    let mut sizes: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (triangle, id) in triangles.iter().zip(&component) {
        let size = sizes.entry(*id).or_default();
        size.0 += f64::from(area(&positions, *triangle));
        size.1 += signed_volume(&positions, *triangle);
    }
    let threshold = sizes.values().map(|size| size.0).sum::<f64>()
        * f64::from(options.min_component_area_fraction);
    let kept = |size: &(f64, f64)| size.0 >= threshold && size.1 > 0.0;
    let mut index = 0;
    triangles.retain(|_| {
        index += 1;
        kept(&sizes[&component[index - 1]])
    });
    let components_kept = sizes.values().filter(|size| kept(size)).count();

    let mesh = Mesh::compact(&positions, triangles);
    Cleaned {
        mesh,
        report: CleanReport {
            degenerate_triangles_removed,
            components_kept,
            components_removed: sizes.len() - components_kept,
        },
    }
}

/// The volume of the tetrahedron from the origin to the triangle.
fn signed_volume(positions: &[[f32; 3]], triangle: [u32; 3]) -> f64 {
    let [a, b, c] = triangle.map(|v| Vec3::from(positions[v as usize]).as_dvec3());
    a.dot(b.cross(c)) / 6.0
}

/// For each triangle, an id shared by all triangles connected to it through vertices.
fn components(vertex_count: usize, triangles: &[[u32; 3]]) -> Vec<u32> {
    let mut parent: Vec<u32> = (0..vertex_count as u32).collect();
    fn root(parent: &mut [u32], mut vertex: u32) -> u32 {
        while parent[vertex as usize] != vertex {
            parent[vertex as usize] = parent[parent[vertex as usize] as usize];
            vertex = parent[vertex as usize];
        }
        vertex
    }
    for triangle in triangles {
        let first = root(&mut parent, triangle[0]);
        for &vertex in &triangle[1..] {
            let other = root(&mut parent, vertex);
            parent[other as usize] = first;
        }
    }
    triangles
        .iter()
        .map(|triangle| root(&mut parent, triangle[0]))
        .collect()
}
