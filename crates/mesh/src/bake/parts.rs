//! Groups the baked faces into an opaque and a translucent part by the base color
//! alpha under them, the way BLIP-3D's reference GLB export splits its primitives.

use glam::Vec2;
use image::RgbaImage;
use rayon::prelude::*;

use crate::{Mesh, Part};

/// A face is translucent when the mean alpha at its corners and centroid is under this.
const TRANSLUCENT_BELOW: f32 = 200.0;
/// Fewer translucent faces than this count, or than this share of all faces, all stay
/// opaque: a few stray texels are not worth a blended part.
const MIN_TRANSLUCENT_FACES: usize = 64;
const MIN_TRANSLUCENT_SHARE: f64 = 0.003;

/// Moves the translucent faces of `mesh` after the opaque ones, keeping their order,
/// and returns the non-empty parts.
pub(crate) fn group(mesh: &mut Mesh, base_color: &RgbaImage) -> Vec<Part> {
    let uvs = mesh
        .uvs
        .as_deref()
        .expect("the bake gives every vertex a UV");
    let translucent: Vec<bool> = mesh
        .triangles
        .par_iter()
        .map(|triangle| is_translucent(uvs, *triangle, base_color))
        .collect();
    let total = mesh.triangles.len();
    let count = translucent.iter().filter(|&&flag| flag).count();
    let floor = MIN_TRANSLUCENT_FACES.max((total as f64 * MIN_TRANSLUCENT_SHARE) as usize);
    if count < floor {
        return vec![Part::opaque(0..total)];
    }
    if count == total {
        return vec![Part::translucent(0..total)];
    }
    let pick = |wanted: bool| {
        let flags = translucent.iter();
        mesh.triangles
            .iter()
            .zip(flags)
            .filter(move |(_, flag)| **flag == wanted)
            .map(|(triangle, _)| *triangle)
    };
    let triangles = pick(false).chain(pick(true)).collect();
    mesh.triangles = triangles;
    let opaque = total - count;
    vec![Part::opaque(0..opaque), Part::translucent(opaque..total)]
}

fn is_translucent(uvs: &[[f32; 2]], triangle: [u32; 3], base_color: &RgbaImage) -> bool {
    let corners = triangle.map(|vertex| Vec2::from(uvs[vertex as usize]));
    let centroid = (corners[0] + corners[1] + corners[2]) / 3.0;
    let sum: f32 = corners
        .iter()
        .chain([&centroid])
        .map(|uv| alpha_at(base_color, *uv))
        .sum();
    sum / 4.0 < TRANSLUCENT_BELOW
}

/// The alpha of the texel nearest below `uv`, scaled to the last texel as the reference does.
fn alpha_at(image: &RgbaImage, uv: Vec2) -> f32 {
    let (width, height) = image.dimensions();
    let texel =
        |coordinate: f32, size: u32| (coordinate.clamp(0.0, 1.0) * (size - 1) as f32) as u32;
    f32::from(image.get_pixel(texel(uv.x, width), texel(uv.y, height))[3])
}
