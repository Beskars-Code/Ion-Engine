//! How the exported mesh uses its texture, read back from the written file.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use ion_mesh::Mesh;

/// Vertex count, chart count (pieces joined through vertices sharing a position
/// and a texture coordinate), share of the texture inside charts, and the 5th
/// and 95th percentiles of texels per unit of surface area over the median,
/// weighted by area.
pub fn summary(mesh: &Mesh, texture_size: u32) -> String {
    let Some(uvs) = &mesh.uvs else {
        return "uv: none".into();
    };
    let mut weld: HashMap<[u32; 5], u32> = HashMap::new();
    let ids: Vec<u32> = (0..mesh.positions.len())
        .map(|v| {
            let [x, y, z] = mesh.positions[v].map(f32::to_bits);
            let [u, w] = uvs[v].map(f32::to_bits);
            let next = weld.len() as u32;
            *weld.entry([x, y, z, u, w]).or_insert(next)
        })
        .collect();
    let mut parent: Vec<u32> = (0..weld.len() as u32).collect();
    fn root(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            parent[v as usize] = parent[parent[v as usize] as usize];
            v = parent[v as usize];
        }
        v
    }
    let mut covered = 0.0f64;
    let mut density: Vec<(f32, f32)> = Vec::new();
    for t in &mesh.triangles {
        let [a, b, c] = t.map(|v| root(&mut parent, ids[v as usize]));
        parent[b as usize] = a;
        parent[c as usize] = a;
        let [p, q, r] = t.map(|v| Vec3::from(mesh.positions[v as usize]));
        let [s, u, w] = t.map(|v| Vec2::from(uvs[v as usize]));
        let flat = (u - s).perp_dot(w - s).abs() / 2.0;
        let surface = (q - p).cross(r - p).length() / 2.0;
        covered += f64::from(flat);
        if surface > 0.0 {
            density.push((
                flat * (texture_size * texture_size) as f32 / surface,
                surface,
            ));
        }
    }
    let charts = (0..parent.len() as u32)
        .filter(|&v| root(&mut parent, v) == v)
        .count();
    density.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f32 = density.iter().map(|d| d.1).sum();
    let at = |share: f32| {
        let mut sum = 0.0;
        density
            .iter()
            .find(|d| {
                sum += d.1;
                sum >= share * total
            })
            .map_or(0.0, |d| d.0)
    };
    let median = at(0.5);
    format!(
        "uv: {} vertices, {charts} charts, coverage {:.1}%, texel density p5 {:.2} p95 {:.2} of median {:.0} texels per unit area",
        mesh.positions.len(),
        covered * 100.0,
        at(0.05) / median,
        at(0.95) / median,
        median,
    )
}
