use std::f32::consts::{PI, TAU};

use glam::Vec3;
use rayon::prelude::*;

/// Twin value of a half-edge whose edge belongs to one triangle only.
const BOUNDARY: u32 = u32::MAX;
/// Twin value of the half-edge left over on an edge with an odd number of triangles.
pub(crate) const NON_MANIFOLD: u32 = u32::MAX - 1;

/// For half-edge `3 * triangle + corner` (running from that corner to the next),
/// the half-edge on the other side of the same edge. Where more than two
/// triangles meet on an edge, they are paired in order around it, which splits
/// the fan into sheets that each behave like a two-triangle edge.
pub(crate) fn twins(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<u32> {
    let mut edges: Vec<(u64, u32)> = triangles
        .par_iter()
        .enumerate()
        .flat_map_iter(|(index, triangle)| {
            (0..3).map(move |corner| {
                let key = edge_key(triangle[corner], triangle[(corner + 1) % 3]);
                (key, (3 * index + corner) as u32)
            })
        })
        .collect();
    edges.par_sort_unstable();

    let mut twin = vec![BOUNDARY; edges.len()];
    for group in edges.chunk_by(|a, b| a.0 == b.0) {
        match group {
            [_] => {}
            [a, b] => link(&mut twin, a.1, b.1),
            _ => link_around(&mut twin, positions, triangles, group),
        }
    }
    twin
}

fn edge_key(a: u32, b: u32) -> u64 {
    (u64::from(a.min(b)) << 32) | u64::from(a.max(b))
}

fn link(twin: &mut [u32], a: u32, b: u32) {
    twin[a as usize] = b;
    twin[b as usize] = a;
}

/// Pairs the triangles of a crowded edge with their neighbors in angle around
/// it. On the boundary of a solid, inside and outside wedges alternate, so such
/// a pairing joins two faces of one consistently oriented sheet. Of the possible
/// pairings, the one with the flattest pairs wins: it keeps a smooth surface
/// together and leaves a stray triangle attached to it unpaired.
fn link_around(
    twin: &mut [u32],
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    group: &[(u64, u32)],
) {
    let point = |vertex: u32| Vec3::from(positions[vertex as usize]);
    let (low, high) = ((group[0].0 >> 32) as u32, group[0].0 as u32);
    let axis = (point(high) - point(low)).normalize_or_zero();
    let spoke = |half_edge: u32| {
        let opposite = triangles[half_edge as usize / 3][(half_edge as usize + 2) % 3];
        let arm = point(opposite) - point(low);
        arm - axis * arm.dot(axis)
    };
    let reference = spoke(group[0].1);
    let mut around: Vec<(f32, u32)> = group
        .iter()
        .map(|&(_, half_edge)| {
            let arm = spoke(half_edge);
            let angle = axis.dot(reference.cross(arm)).atan2(reference.dot(arm));
            (angle.rem_euclid(TAU), half_edge)
        })
        .collect();
    around.sort_by(|a, b| a.0.total_cmp(&b.0));

    let count = around.len();
    let at = |index: usize| around[index % count];
    let bend = |first: usize| ((at(first + 1).0 - at(first).0).rem_euclid(TAU) - PI).abs();
    let cost = |start: usize| -> f32 { (0..count / 2).map(|pair| bend(start + 2 * pair)).sum() };
    let start = (0..count)
        .min_by(|a, b| cost(*a).total_cmp(&cost(*b)))
        .expect("a crowded edge has triangles");
    for pair in 0..count / 2 {
        link(twin, at(start + 2 * pair).1, at(start + 2 * pair + 1).1);
    }
    if count % 2 == 1 {
        twin[at(start + count - 1).1 as usize] = NON_MANIFOLD;
    }
}
