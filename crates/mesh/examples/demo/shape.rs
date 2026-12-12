//! The synthetic test asset: a sphere joined to a torus standing on a thin plate,
//! plus a floating speck, described by a signed distance function.

use glam::{Vec2, Vec3};
use ion_mesh::dual_grid::DualGrid;
use rayon::prelude::*;

/// Surface point of the sphere whose voxel is left out, to give cleanup a hole to close.
const HOLE: Vec3 = Vec3::new(-0.2, -0.16, 0.001);

/// Negative inside the asset.
pub fn sdf(p: Vec3) -> f32 {
    let sphere = (p - Vec3::new(-0.2, 0.0, 0.0)).length() - 0.16;
    let q = p - Vec3::new(0.12, 0.0, 0.0);
    let torus = Vec2::new(Vec2::new(q.x, q.z).length() - 0.2, q.y).length() - 0.05;
    let d = (p - Vec3::new(0.0, 0.0, -0.246)).abs() - Vec3::new(0.42, 0.2, 0.006);
    let plate = d.max(Vec3::ZERO).length() + d.max_element().min(0.0);
    let speck = (p - Vec3::new(0.3, 0.0, 0.3)).length() - 0.008;
    sphere.min(torus).min(plate).min(speck)
}

/// Base color RGB, metallic, roughness, alpha at a point.
pub fn attributes(p: Vec3) -> [f32; 6] {
    let across = p.x + 0.5;
    let band = ((p.z + 0.5) * 10.0).floor() as i32 % 2 == 0;
    let [r, g, b] = if band {
        [0.85, 0.25 + 0.5 * across, 0.15]
    } else {
        [0.15, 0.45, 0.85 - 0.4 * across]
    };
    let metallic = if (p.y - 0.5 * p.x).abs() < 0.03 {
        1.0
    } else {
        0.0
    };
    let roughness = 0.15 + 0.7 * across;
    let patch = (p - Vec3::new(-0.2, -0.13, 0.09)).length() < 0.07;
    [r, g, b, metallic, roughness, if patch { 0.25 } else { 1.0 }]
}

pub fn voxel_center(coord: [u32; 3], resolution: u32) -> Vec3 {
    (Vec3::from(coord.map(|v| v as f32)) + 0.5) / resolution as f32 - 0.5
}

/// Every voxel the surface crosses, with a dual vertex on the surface, the edge
/// flags of its max corner, and a split weight.
pub fn dual_grid(resolution: u32) -> DualGrid {
    let hole = ((HOLE + 0.5) * resolution as f32)
        .floor()
        .to_array()
        .map(|v| v as u32);
    let slabs: Vec<Vec<Voxel>> = (0..resolution)
        .into_par_iter()
        .map(|z| slab(resolution, z, hole))
        .collect();
    let mut grid = DualGrid {
        resolution,
        ..DualGrid::default()
    };
    for voxel in slabs.into_iter().flatten() {
        grid.coords.push(voxel.coord);
        grid.offsets.push(voxel.offset);
        grid.edge_flags.push(voxel.edge_flags);
        grid.split_weights.push(voxel.split_weight);
    }
    grid
}

/// Voxels whose center is inside the asset or within half a voxel of it.
pub fn occupancy(resolution: u32) -> Vec<[u32; 3]> {
    (0..resolution)
        .into_par_iter()
        .flat_map_iter(|z| {
            (0..resolution).flat_map(move |y| (0..resolution).map(move |x| [x, y, z]))
        })
        .filter(|coord| sdf(voxel_center(*coord, resolution)) < 0.5 / resolution as f32)
        .collect()
}

struct Voxel {
    coord: [u32; 3],
    offset: [f32; 3],
    edge_flags: [bool; 3],
    split_weight: f32,
}

fn slab(resolution: u32, z: u32, hole: [u32; 3]) -> Vec<Voxel> {
    let side = resolution as usize + 1;
    let layer = |z: u32| -> Vec<f32> {
        (0..side * side)
            .map(|i| {
                sdf(
                    Vec3::new((i % side) as f32, (i / side) as f32, z as f32) / resolution as f32
                        - 0.5,
                )
            })
            .collect()
    };
    let layers = [layer(z), layer(z + 1)];
    let mut voxels = Vec::new();
    for y in 0..resolution {
        for x in 0..resolution {
            let corners: [f32; 8] = std::array::from_fn(|corner| {
                let (dx, dy, dz) = (corner & 1, (corner >> 1) & 1, corner >> 2);
                layers[dz][(y as usize + dy) * side + x as usize + dx]
            });
            let coord = [x, y, z];
            if coord != hole {
                voxels.extend(voxel(resolution, coord, corners));
            }
        }
    }
    voxels
}

fn voxel(resolution: u32, coord: [u32; 3], corners: [f32; 8]) -> Option<Voxel> {
    let inside = |corner: usize| corners[corner] < 0.0;
    let crossings: Vec<Vec3> = (0..3)
        .flat_map(|axis| {
            (0..8)
                .filter(move |corner| corner & (1 << axis) == 0)
                .map(move |corner| (axis, corner))
        })
        .filter(|&(axis, corner)| inside(corner) != inside(corner | (1 << axis)))
        .map(|(axis, corner)| {
            let (near, far) = (corners[corner], corners[corner | (1 << axis)]);
            let mut point = Vec3::new(
                (corner & 1) as f32,
                ((corner >> 1) & 1) as f32,
                (corner >> 2) as f32,
            );
            point[axis] += near / (near - far);
            point
        })
        .collect();
    if crossings.is_empty() {
        return None;
    }
    let origin = Vec3::from(coord.map(|v| v as f32));
    let mean = crossings.iter().sum::<Vec3>() / crossings.len() as f32;
    let on_surface = project(
        (origin + mean) / resolution as f32 - 0.5,
        0.25 / resolution as f32,
    );
    let offset = ((on_surface + 0.5) * resolution as f32 - origin).clamp(Vec3::ZERO, Vec3::ONE);
    Some(Voxel {
        coord,
        offset: offset.into(),
        edge_flags: [6, 5, 3].map(|corner| inside(corner) != inside(7)),
        split_weight: (-sdf(voxel_center(coord, resolution)) * resolution as f32).exp(),
    })
}

/// Two Newton steps toward the zero level set.
fn project(mut p: Vec3, step: f32) -> Vec3 {
    for _ in 0..2 {
        let gradient = Vec3::new(
            sdf(p + Vec3::X * step) - sdf(p - Vec3::X * step),
            sdf(p + Vec3::Y * step) - sdf(p - Vec3::Y * step),
            sdf(p + Vec3::Z * step) - sdf(p - Vec3::Z * step),
        ) / (2.0 * step);
        p -= gradient * sdf(p) / gradient.length_squared().max(1e-12);
    }
    p
}
