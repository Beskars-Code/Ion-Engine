//! How far one surface strays from another: exact point to triangle distances
//! from the vertices and triangle centers of the first to the second, in voxels.

use std::collections::HashMap;

use glam::{IVec3, Vec3};
use ion_mesh::Mesh;
use rayon::prelude::*;

/// Search reach in voxels; farther points count as off the surface.
const REACH: i32 = 4;

pub fn summary(label: &str, mesh: &Mesh, reference: &Mesh, resolution: u32) -> String {
    let bins = Bins::new(reference, resolution as f32);
    let probes: Vec<Vec3> = mesh
        .positions
        .iter()
        .map(|p| Vec3::from(*p))
        .chain(mesh.triangles.iter().map(|t| {
            t.iter()
                .map(|&v| Vec3::from(mesh.positions[v as usize]))
                .sum::<Vec3>()
                / 3.0
        }))
        .collect();
    let mut distances: Vec<f32> = probes.par_iter().map(|p| bins.closest(*p).0).collect();
    if distances.is_empty() {
        return format!("{label}: no surface");
    }
    distances.par_sort_unstable_by(f32::total_cmp);
    let at = |share: f64| distances[((distances.len() - 1) as f64 * share) as usize];
    let over_half = distances.iter().filter(|&&d| d > 0.5).count();
    let near: Vec<f64> = distances
        .iter()
        .filter(|d| d.is_finite())
        .map(|&d| f64::from(d))
        .collect();
    format!(
        "{label} (voxels): max {:.3}, p99.9 {:.3}, p99 {:.3}, mean {:.4}, {over_half} of {} probes beyond 0.5, {} beyond {REACH}",
        at(1.0),
        at(0.999),
        at(0.99),
        near.iter().sum::<f64>() / near.len().max(1) as f64,
        distances.len(),
        distances.len() - near.len(),
    )
}

/// Triangles of `mesh` facing away from the reference: their normal and the
/// normal of the closest reference triangle to their center differ by more than
/// 90 degrees. Triangles farther than the search reach are not counted.
pub fn flipped(mesh: &Mesh, reference: &Mesh, resolution: u32) -> usize {
    let bins = Bins::new(reference, resolution as f32);
    let normal = |mesh: &Mesh, t: [u32; 3]| {
        let [a, b, c] = t.map(|v| Vec3::from(mesh.positions[v as usize]));
        ((a + b + c) / 3.0, (b - a).cross(c - a))
    };
    mesh.triangles
        .par_iter()
        .filter(|t| {
            let (center, own) = normal(mesh, **t);
            let (_, nearest) = bins.closest(center);
            nearest.is_some_and(|n| {
                own.dot(normal(reference, reference.triangles[n as usize]).1) < 0.0
            })
        })
        .count()
}

/// The reference triangles binned by the voxels their bounding boxes touch.
struct Bins<'a> {
    mesh: &'a Mesh,
    scale: f32,
    cells: HashMap<IVec3, Vec<u32>>,
}

impl<'a> Bins<'a> {
    fn new(mesh: &'a Mesh, resolution: f32) -> Self {
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (index, t) in mesh.triangles.iter().enumerate() {
            let [a, b, c] = t.map(|v| (Vec3::from(mesh.positions[v as usize]) + 0.5) * resolution);
            let low = a.min(b).min(c).floor().as_ivec3();
            let high = a.max(b).max(c).floor().as_ivec3();
            for z in low.z..=high.z {
                for y in low.y..=high.y {
                    for x in low.x..=high.x {
                        cells
                            .entry(IVec3::new(x, y, z))
                            .or_default()
                            .push(index as u32);
                    }
                }
            }
        }
        Self {
            mesh,
            scale: resolution,
            cells,
        }
    }

    /// Distance in voxels to the closest reference triangle, and that triangle,
    /// exact up to `REACH`.
    fn closest(&self, point: Vec3) -> (f32, Option<u32>) {
        let p = (point + 0.5) * self.scale;
        let home = p.floor().as_ivec3();
        let mut best = (f32::INFINITY, None);
        for reach in 1..=REACH {
            let side = 2 * reach + 1;
            for n in 0..side * side * side {
                let cell = home + IVec3::new(n % side, n / side % side, n / (side * side)) - reach;
                // Inner shells were searched at the previous reach.
                if reach > 1 && (cell - home).abs().max_element() < reach {
                    continue;
                }
                for &t in self.cells.get(&cell).map_or(&[][..], Vec::as_slice) {
                    let corners = self.mesh.triangles[t as usize]
                        .map(|v| (Vec3::from(self.mesh.positions[v as usize]) + 0.5) * self.scale);
                    let d = closest_on_triangle(corners, p).distance(p);
                    if d < best.0 {
                        best = (d, Some(t));
                    }
                }
            }
            // Anything outside the searched block is at least `reach` away.
            if best.0 <= reach as f32 {
                return best;
            }
        }
        best
    }
}

fn closest_on_triangle([a, b, c]: [Vec3; 3], p: Vec3) -> Vec3 {
    let normal = (b - a).cross(c - a);
    let inside = |from: Vec3, to: Vec3| (to - from).cross(p - from).dot(normal) >= 0.0;
    if normal.length_squared() > 0.0 && inside(a, b) && inside(b, c) && inside(c, a) {
        return p - normal * ((p - a).dot(normal) / normal.length_squared());
    }
    [(a, b), (b, c), (c, a)]
        .into_iter()
        .map(|(from, to)| {
            let edge = to - from;
            let along = (p - from).dot(edge) / edge.length_squared().max(f32::MIN_POSITIVE);
            from + edge * along.clamp(0.0, 1.0)
        })
        .min_by(|x, y| x.distance_squared(p).total_cmp(&y.distance_squared(p)))
        .expect("three edges")
}
