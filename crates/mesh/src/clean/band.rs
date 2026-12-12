//! The unsigned distance to the input surface on the lattice nodes near it, and
//! the band where that distance is under one lattice step, as upstream's
//! narrow band dual contouring defines it.

use std::sync::atomic::{AtomicU64, Ordering};

use glam::{IVec3, UVec3, Vec3};
use rayon::prelude::*;

use crate::nearest::Nearest;
use crate::voxel::VoxelIndex;

/// Width of the band on each side of the surface, in lattice steps.
const BAND: f32 = 1.0;
/// Nodes farther than this from the surface count as outside without a distance.
const REACH: i32 = 2;

pub(crate) struct Band {
    /// Model units per lattice step.
    step: f32,
    /// Lattice cells per side.
    pub resolution: u32,
    /// Every cell the band can cross, sorted by z, y, x.
    pub cells: Vec<UVec3>,
    nodes: VoxelIndex,
    distances: Vec<f32>,
}

impl Band {
    /// `resolution` cells per side span the unit cube plus 1.5 band widths on
    /// each side, so the band never reaches the border.
    pub fn new(resolution: u32, positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let r = resolution as f32;
        let step = (r + 3.0 * BAND) / (r * r);
        let to_lattice = |v: u32| Vec3::from(positions[v as usize]) / step + r / 2.0;
        let nearest = Nearest::new(
            triangles.iter().map(|t| t.map(to_lattice)).collect(),
            resolution,
        );
        let cells = dilate(&nearest.occupied, -1, 1, resolution);
        let nodes = dilate(&nearest.occupied, -1, 2, resolution + 1);
        let distances = nodes
            .par_iter()
            .map(|node| {
                let p = node.as_vec3();
                nearest
                    .closest(p, REACH)
                    .map_or(f32::INFINITY, |q| q.distance(p))
            })
            .collect();
        let coords: Vec<[u32; 3]> = nodes.iter().map(|n| n.to_array()).collect();
        Self {
            nodes: VoxelIndex::new(resolution + 1, &coords).expect("nodes lie inside the lattice"),
            step,
            resolution,
            cells,
            distances,
        }
    }

    pub fn to_model(&self, lattice: Vec3) -> [f32; 3] {
        ((lattice - self.resolution as f32 / 2.0) * self.step).into()
    }

    fn distance(&self, node: IVec3) -> f32 {
        self.nodes
            .row(node.into())
            .map_or(f32::INFINITY, |row| self.distances[row as usize])
    }

    pub fn inside(&self, node: IVec3) -> bool {
        self.distance(node) < BAND
    }

    /// Where the band's boundary crosses the edge from `start` one step along
    /// `axis`, interpolated linearly as upstream does.
    pub fn crossing(&self, start: UVec3, axis: usize) -> Vec3 {
        let mut end = start;
        end[axis] += 1;
        let (d0, d1) = (
            self.distance(start.as_ivec3()),
            self.distance(end.as_ivec3()),
        );
        let mut point = start.as_vec3();
        point[axis] += ((BAND - d0) / (d1 - d0)).clamp(0.0, 1.0);
        point
    }
}

/// The coordinates within `low..=high` of an occupied cell on each axis, inside
/// `0..size`, sorted by z, y, x.
fn dilate(occupied: &[UVec3], low: i32, high: i32, size: u32) -> Vec<UVec3> {
    let n = size as usize;
    let words: Vec<AtomicU64> = (0..(n * n * n).div_ceil(64))
        .map(|_| AtomicU64::new(0))
        .collect();
    let width = high - low + 1;
    occupied.par_iter().for_each(|cell| {
        for k in 0..width * width * width {
            let offset = IVec3::new(k % width, k / width % width, k / (width * width)) + low;
            let c = cell.as_ivec3() + offset;
            if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(size as i32)).any() {
                continue;
            }
            let bit = (c.z as usize * n + c.y as usize) * n + c.x as usize;
            words[bit / 64].fetch_or(1 << (bit % 64), Ordering::Relaxed);
        }
    });
    words
        .par_iter()
        .enumerate()
        .flat_map_iter(|(w, word)| {
            let mut bits = word.load(Ordering::Relaxed);
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let bit = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(UVec3::new(
                    (bit % n) as u32,
                    (bit / n % n) as u32,
                    (bit / (n * n)) as u32,
                ))
            })
        })
        .collect()
}
