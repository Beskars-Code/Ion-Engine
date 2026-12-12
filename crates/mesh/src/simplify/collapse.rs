//! Whether one edge may collapse, where its vertex goes, and at what cost.

use glam::Vec3;

use super::quadric::Quadric;
use super::stars::Stars;

/// A triangle may turn by at most this much (45 degrees, as a cosine) in one
/// collapse.
const MIN_TURN_COSINE: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// Shape quality, 1 for equilateral, under which a new triangle is a sliver,
/// refused unless the collapse makes it better.
const SLIVER: f32 = 0.1;
/// Weight of the squared edge length against the quadric error: on flat parts
/// the error is zero, and this prefers short edges there.
const EDGE_LENGTH: f64 = 1e-3;

pub(crate) struct Mesh<'a> {
    pub positions: &'a [Vec3],
    pub triangles: &'a [[u32; 3]],
    pub quadrics: &'a [Quadric],
    pub stars: &'a Stars,
}

/// How strictly a collapse is checked.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Checks {
    /// The topology holds, and no triangle turns sharply, faces away from its
    /// corners or becomes a new sliver.
    Strict,
    /// No triangle flips, upstream's only check, and a tunnel three edges
    /// around may close. For where the strict checks refuse nearly every cheap
    /// collapse, as on noisy fine detail: stuck there, a mesh spent its budget
    /// flattening its smooth parts instead.
    NoFlip,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Collapse {
    pub cost: f32,
    pub keep: u32,
    pub remove: u32,
    pub position: Vec3,
}

/// The collapse of `keep` and `remove` into one vertex at its best place, and
/// its cost, before any check.
pub(crate) fn price(mesh: &Mesh, keep: u32, remove: u32) -> Collapse {
    let quadric = mesh.quadrics[keep as usize].add(mesh.quadrics[remove as usize]);
    let ends = [keep, remove].map(|v| mesh.positions[v as usize]);
    let position = place(&quadric, ends);
    let length = f64::from(ends[0].distance_squared(ends[1]));
    let cost = quadric.error(position) + EDGE_LENGTH * quadric.area() * length;
    Collapse {
        cost: cost as f32,
        keep,
        remove,
        position,
    }
}

/// Whether the collapse passes `checks` on the link of its ends and on every
/// triangle it moves.
pub(crate) fn allowed(mesh: &Mesh, c: &Collapse, checks: Checks) -> bool {
    let ends = [c.keep, c.remove];
    let facing = ends.map(|v| mesh.quadrics[v as usize].facing).iter().sum();
    let touched = mesh.stars.of(c.keep).iter().chain(mesh.stars.of(c.remove));
    links(mesh, c.keep, c.remove, checks)
        && touched
            .filter(|&&t| !ends.iter().all(|v| mesh.triangles[t as usize].contains(v)))
            .all(|&t| {
                let (before, after) = moved(mesh, t, ends, c.position);
                match checks {
                    Checks::Strict => holds_shape(mesh, t, ends, (before, after), facing),
                    Checks::NoFlip => normal(after).dot(normal(before)) > 0.0,
                }
            })
}

/// Triangle `t`'s corners before and after the edge's ends merge at `position`.
fn moved(mesh: &Mesh, t: u32, ends: [u32; 2], position: Vec3) -> ([Vec3; 3], [Vec3; 3]) {
    let corners = mesh.triangles[t as usize];
    let before = corners.map(|v| mesh.positions[v as usize]);
    let after = corners.map(|v| {
        if ends.contains(&v) {
            position
        } else {
            mesh.positions[v as usize]
        }
    });
    (before, after)
}

/// The link condition on a closed manifold: the edge borders exactly two
/// triangles, and its ends share no neighbor but those triangles' third
/// corners, so merging them pinches nothing. `NoFlip` allows one more shared
/// neighbor: a tunnel three edges around closes, pinching the surface along one
/// edge for [`super::split`] to cut. Voxel noise pierces thin parts with
/// hundreds of such pinholes, and keeping each open held the mesh far above
/// its target; upstream has no link condition at all.
fn links(mesh: &Mesh, a: u32, b: u32, checks: Checks) -> bool {
    let star = |v: u32| mesh.stars.of(v).iter().map(|&t| mesh.triangles[t as usize]);
    let shared = star(a).filter(|t| t.contains(&b)).count();
    let pinches = match checks {
        Checks::Strict => 0,
        Checks::NoFlip => 1,
    };
    // Around a manifold vertex each neighbor follows it in exactly one triangle.
    let next = |t: [u32; 3], v: u32| t[(t.iter().position(|&w| w == v).expect("star") + 1) % 3];
    let common = star(a)
        .map(|t| next(t, a))
        .filter(|&w| w != b && star(b).any(|t| t.contains(&w)))
        .count();
    shared == 2 && common <= 2 + pinches
}

/// The point of least error if the quadric pins one down near the edge, or
/// else the best of the two ends and the middle.
fn place(quadric: &Quadric, [a, b]: [Vec3; 2]) -> Vec3 {
    let middle = (a + b) / 2.0;
    if let Some(optimum) = quadric
        .optimum()
        .filter(|p| p.distance(middle) <= a.distance(b))
    {
        return optimum;
    }
    [a, b, middle]
        .into_iter()
        .min_by(|p, q| quadric.error(*p).total_cmp(&quadric.error(*q)))
        .expect("three candidates")
}

/// Whether triangle `t`, moved from `before` to `after` with the edge's ends
/// merged into one vertex facing `facing`, keeps facing the way its corners did
/// and about the way it did, and does not become a worse sliver.
fn holds_shape(
    mesh: &Mesh,
    t: u32,
    ends: [u32; 2],
    (before, after): ([Vec3; 3], [Vec3; 3]),
    facing: Vec3,
) -> bool {
    let corners = mesh.triangles[t as usize];
    let (old, new) = (normal(before), normal(after));
    let faces_away = corners.iter().any(|&v| {
        let corner = if ends.contains(&v) {
            facing
        } else {
            mesh.quadrics[v as usize].facing
        };
        new.dot(corner) <= 0.0
    });
    if faces_away || new.dot(old) < MIN_TURN_COSINE * new.length() * old.length() {
        return false;
    }
    quality(after) >= SLIVER || quality(after) >= quality(before)
}

fn normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

/// 1 for an equilateral triangle, 0 for a degenerate one.
fn quality(corners: [Vec3; 3]) -> f32 {
    let [a, b, c] = corners;
    let edges = a.distance_squared(b) + b.distance_squared(c) + c.distance_squared(a);
    if edges <= 0.0 {
        return 0.0;
    }
    2.0 * 3f32.sqrt() * normal(corners).length() / edges
}
