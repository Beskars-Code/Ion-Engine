use glam::{Vec2, Vec3};
use rayon::prelude::*;

use super::CHANNELS;
use super::surface::Surface;
use super::unwrap::Layout;
use crate::Mesh;
use crate::mesh::corners;
use crate::voxel::VoxelField;

/// Baked channels of one texel, or `None` where nothing was sampled.
pub(crate) type Texel = Option<[u8; CHANNELS]>;

/// Chart of a texel no triangle covers.
pub(crate) const NO_CHART: u32 = u32::MAX;

/// Barycentric slack that keeps sample points on a shared edge inside.
const EDGE_SLACK: f32 = 1e-4;
/// Sample points inside each texel, a 2 by 2 grid.
const SAMPLES: [Vec2; 4] = [
    Vec2::new(0.25, 0.25),
    Vec2::new(0.75, 0.25),
    Vec2::new(0.25, 0.75),
    Vec2::new(0.75, 0.75),
];

pub(crate) struct Texels {
    pub values: Vec<Texel>,
    /// Per texel, the chart whose triangles cover it, or [`NO_CHART`].
    pub charts: Vec<u32>,
    /// Sample points inside triangles.
    pub samples: usize,
    /// Of those, the ones with no attribute voxel around their point on the
    /// decoded surface, left out of their texel's mean.
    pub fallbacks: usize,
}

/// One texel's samples from one triangle.
struct Hit {
    index: usize,
    chart: u32,
    sums: [u16; CHANNELS],
    found: u8,
    inside: u8,
}

/// Bakes every texel a triangle of the layout covers: each sample point
/// inside the triangle moves onto the decoded `surface`, the attributes there
/// are read trilinearly, and the texel takes their mean.
pub(crate) fn sample(
    mesh: &Mesh,
    layout: &Layout,
    surface: &Surface,
    attributes: &VoxelField,
    texture_size: u32,
) -> Texels {
    let size = texture_size as usize;
    let hits: Vec<Hit> = (0..mesh.triangles.len())
        .into_par_iter()
        .flat_map_iter(|t| {
            let uv = layout.uvs[t].map(|p| p * texture_size as f32);
            let points = corners(&mesh.positions, mesh.triangles[t]);
            let low = uv[0].min(uv[1]).min(uv[2]).floor().max(Vec2::ZERO);
            let high = uv[0].max(uv[1]).max(uv[2]).ceil();
            let high = high.min(Vec2::splat(texture_size as f32));
            let (low, high) = (low.as_uvec2(), high.as_uvec2());
            (low.y..high.y)
                .flat_map(move |y| (low.x..high.x).map(move |x| Vec2::new(x as f32, y as f32)))
                .filter_map(move |texel| {
                    let index = texel.y as usize * size + texel.x as usize;
                    let hit = bake_texel(uv, points, texel, surface, attributes)?;
                    Some(Hit {
                        index,
                        chart: layout.charts[t],
                        ..hit
                    })
                })
        })
        .collect();
    let mut texels = Texels {
        values: vec![None; size * size],
        charts: vec![NO_CHART; size * size],
        samples: 0,
        fallbacks: 0,
    };
    let mut sums = vec![([0u16; CHANNELS], 0u8); size * size];
    for hit in hits {
        let (sum, found) = &mut sums[hit.index];
        sum.iter_mut().zip(hit.sums).for_each(|(s, h)| *s += h);
        *found += hit.found;
        texels.charts[hit.index] = hit.chart;
        texels.samples += usize::from(hit.inside);
        texels.fallbacks += usize::from(hit.inside - hit.found);
    }
    for (value, (sum, found)) in texels.values.iter_mut().zip(sums) {
        let count = u16::from(found);
        *value = (count > 0).then(|| sum.map(|s| ((s + count / 2) / count) as u8));
    }
    texels
}

/// The samples of the texel at `texel` that fall inside the triangle, or
/// `None` when none does.
fn bake_texel(
    uv: [Vec2; 3],
    points: [Vec3; 3],
    texel: Vec2,
    surface: &Surface,
    attributes: &VoxelField,
) -> Option<Hit> {
    let mut hit = Hit {
        index: 0,
        chart: NO_CHART,
        sums: [0; CHANNELS],
        found: 0,
        inside: 0,
    };
    for offset in SAMPLES {
        let Some(weights) = barycentric(uv, texel + offset) else {
            continue;
        };
        hit.inside += 1;
        let point = points
            .iter()
            .zip(weights.to_array())
            .map(|(p, w)| *p * w)
            .sum::<Vec3>();
        let Some(values) = attributes_at(surface, attributes, point) else {
            continue;
        };
        hit.found += 1;
        hit.sums
            .iter_mut()
            .zip(values)
            .for_each(|(s, v)| *s += u16::from(v));
    }
    (hit.inside > 0).then_some(hit)
}

/// The weights of `p` on the triangle's corners, if it lies inside.
fn barycentric([a, b, c]: [Vec2; 3], p: Vec2) -> Option<Vec3> {
    let doubled = (b - a).perp_dot(c - a);
    if doubled == 0.0 {
        return None;
    }
    let weights = Vec3::new(
        (b - p).perp_dot(c - p),
        (c - p).perp_dot(a - p),
        (a - p).perp_dot(b - p),
    ) / doubled;
    weights
        .cmpge(Vec3::splat(-EDGE_SLACK))
        .all()
        .then_some(weights)
}

fn attributes_at(surface: &Surface, attributes: &VoxelField, point: Vec3) -> Texel {
    let on_surface: [f32; 3] = surface.project(point)?.into();
    let mut values = [0.0f32; CHANNELS];
    attributes
        .sample(on_surface, &mut values)
        .then(|| values.map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8))
}
