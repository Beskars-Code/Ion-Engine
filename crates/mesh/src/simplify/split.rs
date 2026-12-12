//! Upstream's non-manifold repair: a vertex gets one copy per fan of triangles
//! joined through edges that border exactly two triangles.

use glam::Vec3;
use rayon::prelude::*;

use super::quadric::Quadric;

/// Splits each vertex where its triangles meet only through it or through an
/// edge more than two triangles share, as a collapse that closes a tunnel
/// leaves: each side becomes a closed surface that simplifies on its own. The
/// copies keep the vertex's place and quadric.
pub(crate) fn split(
    positions: &mut Vec<Vec3>,
    quadrics: &mut Vec<Quadric>,
    triangles: &mut [[u32; 3]],
) {
    let mut fan = fans(triangles);
    let mut first = vec![true; positions.len()];
    let mut copy = vec![u32::MAX; fan.len()];
    for corner in 0..fan.len() {
        let root = root(&mut fan, corner as u32) as usize;
        let vertex = &mut triangles[corner / 3][corner % 3];
        if copy[root] == u32::MAX {
            copy[root] = if std::mem::take(&mut first[*vertex as usize]) {
                *vertex
            } else {
                positions.push(positions[*vertex as usize]);
                quadrics.push(quadrics[*vertex as usize]);
                positions.len() as u32 - 1
            };
        }
        *vertex = copy[root];
    }
}

/// Union-find over the corners, `3 * triangle + slot`: the corners of a vertex
/// in two triangles that share an edge only they border are one.
fn fans(triangles: &[[u32; 3]]) -> Vec<u32> {
    let mut edges: Vec<(u32, u32, u32)> = triangles
        .par_iter()
        .enumerate()
        .flat_map_iter(|(t, &[a, b, c])| {
            [(a, b), (b, c), (c, a)].map(|(p, q)| (p.min(q), p.max(q), t as u32))
        })
        .collect();
    edges.par_sort_unstable();
    let mut fan: Vec<u32> = (0..triangles.len() as u32 * 3).collect();
    let corner = |t: u32, v: u32| {
        let slot = triangles[t as usize].iter().position(|&w| w == v);
        3 * t + slot.expect("edge end") as u32
    };
    for pair in edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        let &[(a, b, s), (_, _, t)] = pair else {
            continue;
        };
        for v in [a, b] {
            let (p, q) = (root(&mut fan, corner(s, v)), root(&mut fan, corner(t, v)));
            fan[p.max(q) as usize] = p.min(q);
        }
    }
    fan
}

fn root(fan: &mut [u32], mut corner: u32) -> u32 {
    while fan[corner as usize] != corner {
        fan[corner as usize] = fan[fan[corner as usize] as usize];
        corner = fan[corner as usize];
    }
    corner
}
