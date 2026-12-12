//! Garland-Heckbert error quadrics: the area-weighted sum of squared distances
//! to the planes of the triangles merged into a vertex, with the way those
//! triangles face.

use glam::{DMat3, DVec3, Vec3};

/// Below this, relative to its scale, a quadric's matrix counts as singular:
/// the planes leave a direction free, as on a flat or cylindrical patch.
const SINGULAR: f64 = 1e-6;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Quadric {
    /// The symmetric 3x3 part, by rows: xx, xy, xz, yy, yz, zz.
    a: [f64; 6],
    b: DVec3,
    c: f64,
    /// The area-weighted normal of the merged triangles.
    pub facing: Vec3,
}

impl Quadric {
    /// The plane of the triangle, weighted by its area.
    pub fn of_triangle([p, q, r]: [Vec3; 3]) -> Self {
        let cross = (q - p).cross(r - p).as_dvec3();
        let Some(n) = cross.try_normalize() else {
            return Self::default();
        };
        let weight = cross.length() / 2.0;
        let d = -n.dot(p.as_dvec3());
        Self {
            a: [
                n.x * n.x,
                n.x * n.y,
                n.x * n.z,
                n.y * n.y,
                n.y * n.z,
                n.z * n.z,
            ]
            .map(|v| v * weight),
            b: n * d * weight,
            c: d * d * weight,
            facing: (cross / 2.0).as_vec3(),
        }
    }

    pub fn add(self, other: Self) -> Self {
        Self {
            a: std::array::from_fn(|i| self.a[i] + other.a[i]),
            b: self.b + other.b,
            c: self.c + other.c,
            facing: self.facing + other.facing,
        }
    }

    fn matrix(&self) -> DMat3 {
        let [xx, xy, xz, yy, yz, zz] = self.a;
        DMat3::from_cols_array(&[xx, xy, xz, xy, yy, yz, xz, yz, zz])
    }

    /// The summed area of the triangles merged in: the trace of the matrix,
    /// since each plane normal has unit length.
    pub fn area(&self) -> f64 {
        self.a[0] + self.a[3] + self.a[5]
    }

    pub fn error(&self, v: Vec3) -> f64 {
        let v = v.as_dvec3();
        (v.dot(self.matrix() * v) + 2.0 * self.b.dot(v) + self.c).max(0.0)
    }

    /// The point of least error, if the planes pin it down.
    pub fn optimum(&self) -> Option<Vec3> {
        let matrix = self.matrix();
        if matrix.determinant().abs() <= SINGULAR * self.area().powi(3) {
            return None;
        }
        Some((matrix.inverse() * -self.b).as_vec3())
    }
}
