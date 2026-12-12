//! Dual contouring of the band's boundary: one vertex per piece of surface in
//! each cell it crosses, one quad per crossed lattice edge, wound away from the
//! band.

use glam::{UVec3, Vec3};
use rayon::prelude::*;

use super::band::Band;
use super::cube::{PIECES, UNCROSSED, edge_start};
use crate::voxel::VoxelIndex;

/// A cell with surface in it.
struct Cell {
    coord: UVec3,
    /// Bit `n` set when corner `n` is inside the band.
    inside: u8,
    /// Vertex of its first piece; the others follow.
    first: u32,
}

/// The closed boundary of the band, in model units.
pub(crate) fn contour(band: &Band) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let found: Vec<(UVec3, u8, Vec<Vec3>)> = band
        .cells
        .par_iter()
        .filter_map(|&coord| active_cell(band, coord))
        .collect();
    let mut positions = Vec::new();
    let mut cells = Vec::with_capacity(found.len());
    for (coord, inside, vertices) in found {
        let first = positions.len() as u32;
        positions.extend(vertices.into_iter().map(|v| band.to_model(v)));
        cells.push(Cell {
            coord,
            inside,
            first,
        });
    }
    let coords: Vec<[u32; 3]> = cells.iter().map(|c| c.coord.into()).collect();
    let index = VoxelIndex::new(band.resolution, &coords).expect("cells lie inside the lattice");
    let triangles = cells
        .par_iter()
        .flat_map_iter(|cell| (0..3).filter_map(|axis| quad(&cells, &index, cell, axis)))
        .flat_map_iter(|quad| split(&positions, quad))
        .collect();
    (positions, triangles)
}

fn active_cell(band: &Band, coord: UVec3) -> Option<(UVec3, u8, Vec<Vec3>)> {
    let inside = (0..8).fold(0u8, |mask, n| {
        mask | u8::from(band.inside((coord + corner(n)).as_ivec3())) << n
    });
    if inside == 0 || inside == u8::MAX {
        return None;
    }
    Some((coord, inside, vertices(band, coord, inside)))
}

fn corner(n: usize) -> UVec3 {
    UVec3::new(n as u32 & 1, n as u32 >> 1 & 1, n as u32 >> 2)
}

/// One vertex per piece, in lattice units, at the mean of the crossings of
/// its edges, as upstream places it. A plane fit through the crossings would
/// sharpen inner creases, but where its planes meet outside the cell it
/// left teeth along the crease and folded faces.
fn vertices(band: &Band, coord: UVec3, inside: u8) -> Vec<Vec3> {
    let (labels, count) = PIECES[inside as usize];
    (0..count)
        .map(|piece| {
            let crossings: Vec<Vec3> = (0..12)
                .filter(|&edge| labels[edge] == piece)
                .map(|edge| band.crossing(coord + corner(edge_start(edge)), edge / 4))
                .collect();
            crossings.iter().sum::<Vec3>() / crossings.len() as f32
        })
        .collect()
}

/// The quad around the edge leaving `cell`'s low corner along `axis`, if the
/// surface crosses it, counter-clockwise seen from outside.
fn quad(cells: &[Cell], index: &VoxelIndex, cell: &Cell, axis: usize) -> Option<[u32; 4]> {
    let labels = &PIECES[cell.inside as usize].0;
    if labels[4 * axis] == UNCROSSED {
        return None;
    }
    let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
    // The 4 cells around the edge, counter-clockwise about the axis, with the
    // edge's index in each.
    let around = [(1, 1, 3), (0, 1, 2), (0, 0, 0), (1, 0, 1)];
    let mut quad = [0u32; 4];
    for (slot, (db, dc, local)) in quad.iter_mut().zip(around) {
        let mut coord = cell.coord.as_ivec3();
        coord[b] -= db;
        coord[c] -= dc;
        let row = index.row(coord.into())? as usize;
        let piece = PIECES[cells[row].inside as usize].0[4 * axis + local];
        *slot = cells[row].first + u32::from(piece);
    }
    if cell.inside & 1 == 0 {
        quad.reverse();
    }
    Some(quad)
}

/// Cuts a quad along the diagonal that leaves its two halves flatter.
fn split(positions: &[[f32; 3]], q: [u32; 4]) -> [[u32; 3]; 2] {
    let p = |v: u32| Vec3::from(positions[v as usize]);
    let normal = |t: [u32; 3]| {
        (p(t[1]) - p(t[0]))
            .cross(p(t[2]) - p(t[0]))
            .normalize_or_zero()
    };
    let first = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]];
    let second = [[q[0], q[1], q[3]], [q[1], q[2], q[3]]];
    let flatness = |[x, y]: [[u32; 3]; 2]| normal(x).dot(normal(y));
    if flatness(first) >= flatness(second) {
        return first;
    }
    second
}
