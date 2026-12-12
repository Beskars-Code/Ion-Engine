//! Splits the surface into charts: patches grown outward from a seed triangle,
//! nearest first so they stay round, while every triangle faces within a cone
//! of the patch's mean normal.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use glam::Vec3;

use crate::Mesh;
use crate::mesh::{NON_MANIFOLD, corners};

/// Widest angle between a triangle's normal and its chart's mean normal. Under
/// 90 degrees a chart projects onto its mean plane without folding, which the
/// flattening falls back to.
const CONE_DEGREES: f32 = 60.0;

/// The chart of each triangle, numbered from 0, and the chart count.
pub(crate) fn grow(mesh: &Mesh, twin: &[u32]) -> (Vec<u32>, usize) {
    const FREE: u32 = u32::MAX;
    let normals: Vec<Vec3> = mesh
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = corners(&mesh.positions, *t);
            (b - a).cross(c - a)
        })
        .collect();
    let centers: Vec<Vec3> = mesh
        .triangles
        .iter()
        .map(|t| corners(&mesh.positions, *t).iter().sum::<Vec3>() / 3.0)
        .collect();
    let cone = CONE_DEGREES.to_radians().cos();
    let mut chart = vec![FREE; mesh.triangles.len()];
    let mut count = 0;
    for seed in 0..mesh.triangles.len() {
        if chart[seed] != FREE {
            continue;
        }
        let mut axis = Vec3::ZERO;
        let mut front = BinaryHeap::from([(Reverse(0u32), seed as u32)]);
        while let Some((_, t)) = front.pop() {
            let t = t as usize;
            let facing = normals[t].normalize_or_zero().dot(axis.normalize_or_zero());
            // The seed always starts its chart, even when degenerate.
            if chart[t] != FREE || (axis != Vec3::ZERO && facing < cone) {
                continue;
            }
            chart[t] = count;
            axis += normals[t];
            for &other in &twin[3 * t..3 * t + 3] {
                if other >= NON_MANIFOLD || chart[other as usize / 3] != FREE {
                    continue;
                }
                let neighbor = other as usize / 3;
                // Distances are non-negative, so their bits sort like them.
                let distance = centers[neighbor].distance(centers[seed]).to_bits();
                front.push((Reverse(distance), neighbor as u32));
            }
        }
        count += 1;
    }
    (chart, count as usize)
}
