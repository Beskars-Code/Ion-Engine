//! Triangle count reduction by quadric error edge collapse (Garland and
//! Heckbert), in rounds of collapses far enough apart to run in parallel.

mod collapse;
mod quadric;
mod select;
mod split;
mod stars;

use glam::Vec3;
use rayon::prelude::*;

use self::collapse::{Checks, Collapse, allowed, price};
use self::quadric::Quadric;
use self::stars::Stars;
use crate::Mesh;

/// A round considers at least this fraction of the edges, as `1 / n`.
const MIN_ROUND_FRACTION: usize = 16;
/// When less than this fraction of those, as `1 / n`, pass the strict checks,
/// the round checks them with [`Checks::NoFlip`] instead.
const MIN_PASSING_FRACTION: usize = 16;

/// Collapses edges, cheapest quadric error first, until `target_triangles`
/// remain, or one more on an odd difference. No collapse flips a triangle. While
/// enough cheap collapses allow it, none changes the topology, sharply turns a
/// triangle or leaves a new sliver either; past that, as upstream, a collapse
/// may close a tunnel, and the pinch it leaves is cut apart. A mesh can stop
/// above the target when nothing else may collapse: check the returned count.
/// Normals and UVs are dropped because the bake rebuilds them.
pub fn simplify(mesh: &Mesh, target_triangles: usize) -> Mesh {
    let mut positions: Vec<Vec3> = mesh.positions.iter().map(|p| Vec3::from(*p)).collect();
    let mut triangles = mesh.triangles.clone();
    let planes: Vec<Quadric> = triangles
        .par_iter()
        .map(|t| Quadric::of_triangle(t.map(|v| positions[v as usize])))
        .collect();
    let stars = Stars::new(positions.len(), &triangles);
    let mut quadrics: Vec<Quadric> = (0..positions.len() as u32)
        .into_par_iter()
        .map(|v| {
            stars
                .of(v)
                .iter()
                .fold(Quadric::default(), |sum, &t| sum.add(planes[t as usize]))
        })
        .collect();
    while triangles.len() >= target_triangles + 2 {
        let needed = (triangles.len() - target_triangles) / 2;
        let stars = Stars::new(positions.len(), &triangles);
        let view = collapse::Mesh {
            positions: &positions,
            triangles: &triangles,
            quadrics: &quadrics,
            stars: &stars,
        };
        let (candidates, checks) = candidates(&view, needed);
        if candidates.is_empty() {
            break;
        }
        let mut winners = select::independent(&candidates, &stars, triangles.len());
        winners.truncate(needed);
        let mut moved: Vec<u32> = (0..positions.len() as u32).collect();
        for c in winners {
            positions[c.keep as usize] = c.position;
            quadrics[c.keep as usize] = quadrics[c.keep as usize].add(quadrics[c.remove as usize]);
            moved[c.remove as usize] = c.keep;
        }
        triangles = triangles
            .par_iter()
            .map(|t| t.map(|v| moved[v as usize]))
            .filter(|[a, b, c]| a != b && b != c && c != a)
            .collect();
        if matches!(checks, Checks::NoFlip) {
            split::split(&mut positions, &mut quadrics, &mut triangles);
        }
    }
    let positions: Vec<[f32; 3]> = positions.into_iter().map(Into::into).collect();
    Mesh::compact(&positions, triangles)
}

/// The collapses that pass the checks among the cheapest edges: as many as
/// still `needed` or a floor share of the edges so the last rounds still find
/// enough, doubled while none pass. Edges that can never collapse, as where a
/// closed tunnel left an edge between four triangles, stay among the cheapest
/// and could fill the whole window.
fn candidates(mesh: &collapse::Mesh, needed: usize) -> (Vec<Collapse>, Checks) {
    let mut edges: Vec<Collapse> = mesh
        .triangles
        .par_iter()
        .flat_map_iter(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .filter(|(a, b)| a < b)
        .map(|(a, b)| price(mesh, a, b))
        .collect();
    let mut window = needed.max(edges.len() / MIN_ROUND_FRACTION);
    loop {
        let found = passing(mesh, cheapest(&mut edges, window));
        if !found.0.is_empty() || window >= edges.len() {
            return found;
        }
        window *= 2;
    }
}

/// The `window` cheapest of `edges`.
fn cheapest(edges: &mut [Collapse], window: usize) -> &[Collapse] {
    if window >= edges.len() {
        return edges;
    }
    edges.select_nth_unstable_by(window, |a, b| a.cost.total_cmp(&b.cost));
    &edges[..window]
}

/// The collapses in `window` that pass the strict checks or, when nearly all
/// fail them, as on noisy detail or on flat patches where each collapse would
/// leave a sliver, those that flip no triangle: hunting costlier edges for
/// strict passes instead flattened smooth parts while the detail stayed above
/// the target.
fn passing(mesh: &collapse::Mesh, window: &[Collapse]) -> (Vec<Collapse>, Checks) {
    let passing = |checks| -> Vec<Collapse> {
        window
            .par_iter()
            .filter(|c| allowed(mesh, c, checks))
            .copied()
            .collect()
    };
    let strict = passing(Checks::Strict);
    if strict.len() * MIN_PASSING_FRACTION >= window.len() {
        return (strict, Checks::Strict);
    }
    (passing(Checks::NoFlip), Checks::NoFlip)
}
