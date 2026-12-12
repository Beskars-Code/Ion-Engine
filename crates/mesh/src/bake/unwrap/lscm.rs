//! Flattens a chart by least squares conformal maps (Levy and others, 2002):
//! the flat coordinates whose map from each triangle is as close to a rotation
//! and uniform scale as possible, solved by conjugate gradients from the
//! projection onto the chart's mean plane.

use glam::{Vec2, Vec3};

/// Conjugate gradient steps at most per chart.
const MAX_ITERATIONS: usize = 300;
/// The solve stops once the residual falls under this share of where it started.
const TOLERANCE: f32 = 1e-4;

/// Flat coordinates of `points`, in the units of the surface, for the triangles
/// `faces` indexing them, all wound counter-clockwise.
pub(crate) fn flatten(points: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec2> {
    let projected = project(points, faces);
    let Some(solved) = solve(points, faces, &projected) else {
        return projected;
    };
    let folded = faces
        .iter()
        .any(|f| signed_area(f.map(|v| solved[v as usize])) <= 0.0);
    if folded || solved.iter().any(|p| !p.is_finite()) {
        return projected;
    }
    solved
}

/// The projection onto the plane across the chart's mean normal.
fn project(points: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec2> {
    let corner = |v: u32| points[v as usize];
    let axis = faces
        .iter()
        .map(|f| (corner(f[1]) - corner(f[0])).cross(corner(f[2]) - corner(f[0])))
        .sum::<Vec3>()
        .normalize_or(Vec3::Z);
    let tangent = axis.any_orthonormal_vector();
    let bitangent = axis.cross(tangent);
    points
        .iter()
        .map(|p| Vec2::new(p.dot(tangent), p.dot(bitangent)))
        .collect()
}

fn signed_area([a, b, c]: [Vec2; 3]) -> f32 {
    (b - a).perp_dot(c - a)
}

/// The conformal energy of one triangle as two linear rows over its corners'
/// coordinates: for corner `j`, the weights on its u and v in the real row and
/// in the imaginary row.
struct Rows {
    corners: [u32; 3],
    weights: [Vec2; 3],
}

impl Rows {
    fn new(points: &[Vec3], face: [u32; 3]) -> Self {
        let [a, b, c] = face.map(|v| points[v as usize]);
        let x = (b - a).normalize_or_zero();
        let y = (b - a).cross(c - a).normalize_or_zero().cross(x);
        let local = [
            Vec2::ZERO,
            Vec2::new((b - a).dot(x), 0.0),
            Vec2::new((c - a).dot(x), (c - a).dot(y)),
        ];
        let scale = signed_area(local).max(f32::MIN_POSITIVE).sqrt().recip();
        Self {
            corners: face,
            weights: std::array::from_fn(|j| (local[(j + 2) % 3] - local[(j + 1) % 3]) * scale),
        }
    }

    /// Residual of the row pair at coordinates `at`.
    fn residual(&self, at: &[Vec2]) -> Vec2 {
        self.corners
            .iter()
            .zip(self.weights)
            .fold(Vec2::ZERO, |sum, (&v, w)| {
                let p = at[v as usize];
                sum + Vec2::new(w.x * p.x - w.y * p.y, w.y * p.x + w.x * p.y)
            })
    }

    /// Adds the transposed rows times `residual` to `out`.
    fn scatter(&self, residual: Vec2, out: &mut [Vec2]) {
        for (&v, w) in self.corners.iter().zip(self.weights) {
            out[v as usize] += Vec2::new(
                w.x * residual.x + w.y * residual.y,
                w.x * residual.y - w.y * residual.x,
            );
        }
    }
}

/// Minimizes the energy over all coordinates but two pinned ones, the extremes
/// of the projection along its widest axis, held where the projection has them.
fn solve(points: &[Vec3], faces: &[[u32; 3]], start: &[Vec2]) -> Option<Vec<Vec2>> {
    let rows: Vec<Rows> = faces.iter().map(|f| Rows::new(points, *f)).collect();
    let low = (0..start.len()).min_by(|a, b| start[*a].x.total_cmp(&start[*b].x))?;
    let high = (0..start.len()).max_by(|a, b| start[*a].x.total_cmp(&start[*b].x))?;
    if low == high {
        return None;
    }
    let normal = |x: &[Vec2]| {
        let mut out = vec![Vec2::ZERO; x.len()];
        rows.iter().for_each(|r| r.scatter(r.residual(x), &mut out));
        out[low] = Vec2::ZERO;
        out[high] = Vec2::ZERO;
        out
    };
    let mut diagonal = vec![Vec2::ZERO; start.len()];
    for r in &rows {
        for (&v, w) in r.corners.iter().zip(r.weights) {
            diagonal[v as usize] += Vec2::splat(w.length_squared());
        }
    }
    let precondition = |r: &[Vec2]| -> Vec<Vec2> {
        r.iter()
            .zip(&diagonal)
            .map(|(r, d)| *r / d.max(Vec2::splat(f32::MIN_POSITIVE)))
            .collect()
    };
    let dot = |a: &[Vec2], b: &[Vec2]| a.iter().zip(b).map(|(a, b)| a.dot(*b)).sum::<f32>();

    let mut x = start.to_vec();
    let mut residual: Vec<Vec2> = normal(&x).iter().map(|g| -*g).collect();
    let mut z = precondition(&residual);
    let mut direction = z.clone();
    let mut rz = dot(&residual, &z);
    let goal = rz * TOLERANCE * TOLERANCE;
    for _ in 0..MAX_ITERATIONS {
        if rz <= goal {
            break;
        }
        let bent = normal(&direction);
        let step = rz / dot(&direction, &bent);
        if !step.is_finite() {
            break;
        }
        x.iter_mut()
            .zip(&direction)
            .for_each(|(x, d)| *x += *d * step);
        residual
            .iter_mut()
            .zip(&bent)
            .for_each(|(r, b)| *r -= *b * step);
        z = precondition(&residual);
        let next = dot(&residual, &z);
        direction
            .iter_mut()
            .zip(&z)
            .for_each(|(d, z)| *d = *z + *d * (next / rz));
        rz = next;
    }
    Some(x)
}
