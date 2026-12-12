//! Exact nearest-point queries on a triangle soup in lattice units, through the
//! lattice cells each triangle's bounding box touches.

use glam::{IVec3, UVec3, Vec3};
use rayon::prelude::*;

use crate::voxel::VoxelIndex;

pub(crate) struct Nearest {
    corners: Vec<[Vec3; 3]>,
    /// Cells some triangle touches, sorted by key.
    pub occupied: Vec<UVec3>,
    index: VoxelIndex,
    /// Cell `row` holds `triangles[starts[row]..starts[row + 1]]`.
    starts: Vec<u32>,
    triangles: Vec<u32>,
}

impl Nearest {
    /// `cells` per side; every corner lies inside the lattice.
    pub fn new(corners: Vec<[Vec3; 3]>, cells: u32) -> Self {
        let last = cells as i32 - 1;
        let key =
            |c: IVec3| (c.z as u64 * u64::from(cells) + c.y as u64) * u64::from(cells) + c.x as u64;
        let mut touched: Vec<(u64, u32)> = corners
            .par_iter()
            .enumerate()
            .flat_map_iter(|(index, [a, b, c])| {
                let low = a
                    .min(*b)
                    .min(*c)
                    .floor()
                    .as_ivec3()
                    .clamp(IVec3::ZERO, IVec3::splat(last));
                let high = a
                    .max(*b)
                    .max(*c)
                    .floor()
                    .as_ivec3()
                    .clamp(IVec3::ZERO, IVec3::splat(last));
                let size = high - low + 1;
                (0..size.element_product()).map(move |n| {
                    let offset = IVec3::new(n % size.x, n / size.x % size.y, n / (size.x * size.y));
                    (key(low + offset), index as u32)
                })
            })
            .collect();
        touched.par_sort_unstable();
        let mut occupied = Vec::new();
        let mut starts = Vec::new();
        for (at, &(k, _)) in touched.iter().enumerate() {
            if at == 0 || touched[at - 1].0 != k {
                let n = cells as u64;
                occupied.push(UVec3::new(
                    (k % n) as u32,
                    (k / n % n) as u32,
                    (k / (n * n)) as u32,
                ));
                starts.push(at as u32);
            }
        }
        starts.push(touched.len() as u32);
        let coords: Vec<[u32; 3]> = occupied.iter().map(|c| c.to_array()).collect();
        Self {
            index: VoxelIndex::new(cells, &coords).expect("occupied cells lie inside the lattice"),
            occupied,
            starts,
            triangles: touched.into_iter().map(|(_, t)| t).collect(),
            corners,
        }
    }

    /// The closest surface point to `p`, if one lies within `reach` cells.
    pub fn closest(&self, p: Vec3, reach: i32) -> Option<Vec3> {
        let home = p.floor().as_ivec3();
        let mut best: Option<(f32, Vec3)> = None;
        for shell in 0..=reach {
            let side = 2 * shell + 1;
            for n in 0..side * side * side {
                let offset = IVec3::new(n % side, n / side % side, n / (side * side)) - shell;
                // Inner shells were searched already.
                if offset.abs().max_element() < shell {
                    continue;
                }
                let cell = home + offset;
                let gap = (cell.as_vec3() - p)
                    .max(p - cell.as_vec3() - 1.0)
                    .max(Vec3::ZERO);
                if best.is_some_and(|(b, _)| gap.length_squared() >= b) {
                    continue;
                }
                let Some(row) = self.index.row(cell.into()) else {
                    continue;
                };
                let range =
                    self.starts[row as usize] as usize..self.starts[row as usize + 1] as usize;
                for &t in &self.triangles[range] {
                    let q = closest_on_triangle(self.corners[t as usize], p);
                    let d = q.distance_squared(p);
                    if best.is_none_or(|(b, _)| d < b) {
                        best = Some((d, q));
                    }
                }
            }
            // Anything outside the searched block is at least `shell` away.
            if let Some((_, q)) = best.filter(|(d, _)| *d <= (shell * shell) as f32) {
                return Some(q);
            }
        }
        best.filter(|(d, _)| *d <= (reach * reach) as f32)
            .map(|(_, q)| q)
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
