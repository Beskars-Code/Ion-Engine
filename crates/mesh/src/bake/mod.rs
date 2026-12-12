//! UV layout and texture bake: the surface is cut into charts, flattened and
//! packed, and every texel inside a chart takes the attributes where its
//! surface point lands on the decoded surface.

mod fill;
mod parts;
mod surface;
mod texels;
mod unwrap;
mod vertices;

use image::{Rgb, RgbImage, Rgba, RgbaImage};

use crate::mesh::twins;
use crate::voxel::VoxelField;
use crate::{AlphaMode, Asset, Mesh, MeshError, PbrTextures};

/// Number of attribute channels the bake reads from the field.
pub const CHANNELS: usize = 6;
const RED: usize = 0;
const GREEN: usize = 1;
const BLUE: usize = 2;
const METALLIC: usize = 3;
const ROUGHNESS: usize = 4;
const ALPHA: usize = 5;

const MIN_TEXTURE_SIZE: u32 = 16;
/// Texture side per texel of gutter left between charts and filled from
/// each chart's border: 4 texels at 2048, enough for two mipmap levels.
const SIZE_PER_GUTTER_TEXEL: u32 = 512;

#[derive(Debug, Clone)]
pub struct BakeOptions {
    /// Side of the square textures in texels.
    pub texture_size: u32,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self { texture_size: 2048 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BakeReport {
    /// Points sampled, four per covered texel.
    pub samples: usize,
    /// Of those, the ones that found no attribute voxel on the decoded surface.
    pub fallbacks: usize,
    /// Faces in the opaque part and in the translucent part of the asset.
    pub opaque_faces: usize,
    pub translucent_faces: usize,
}

#[derive(Debug, Clone)]
pub struct Baked {
    pub asset: Asset,
    pub report: BakeReport,
}

/// Lays `mesh` out in a texture atlas and fills it from `attributes`, a field with
/// channels base color RGB, metallic, roughness, alpha (nominal range 0..1),
/// read on `surface`, the decoded surface `mesh` was rebuilt from.
/// The returned mesh splits its vertices at chart borders and sharp creases,
/// with UVs and normals, and its faces are grouped into an opaque and a
/// translucent part by the baked alpha.
pub fn bake(
    mesh: &Mesh,
    surface: &Mesh,
    attributes: &VoxelField,
    options: &BakeOptions,
) -> Result<Baked, MeshError> {
    if attributes.channels() != CHANNELS {
        return Err(MeshError::ChannelCount {
            expected: CHANNELS,
            actual: attributes.channels(),
        });
    }
    let size = options.texture_size.max(MIN_TEXTURE_SIZE);
    let gutter = (size / SIZE_PER_GUTTER_TEXEL).max(2);
    let twin = twins(&mesh.positions, &mesh.triangles);
    let layout = unwrap::unwrap(mesh, &twin, size, gutter)?;
    let surface = surface::Surface::new(surface, attributes.resolution());
    let mut texels = texels::sample(mesh, &layout, &surface, attributes, size);
    fill::fill(&mut texels.values, &mut texels.charts, size, gutter + 2);
    let textures = images(&texels.values, size);
    let mut split = vertices::split(mesh, &twin, &layout);
    let parts = parts::group(&mut split, &textures.base_color);
    let translucent_faces = parts
        .iter()
        .filter(|part| part.alpha_mode == AlphaMode::Blend)
        .map(|part| part.faces.len())
        .sum();

    Ok(Baked {
        report: BakeReport {
            samples: texels.samples,
            fallbacks: texels.fallbacks,
            opaque_faces: split.triangles.len() - translucent_faces,
            translucent_faces,
        },
        asset: Asset {
            mesh: split,
            textures: Some(textures),
            parts,
        },
    })
}

fn images(texels: &[texels::Texel], size: u32) -> PbrTextures {
    // Texels no chart reached: opaque black, fully rough, not metallic.
    const UNCOVERED: [u8; CHANNELS] = [0, 0, 0, 0, 255, 255];
    let texel = |x: u32, y: u32| texels[(y * size + x) as usize].unwrap_or(UNCOVERED);
    PbrTextures {
        base_color: RgbaImage::from_fn(size, size, |x, y| {
            let t = texel(x, y);
            Rgba([t[RED], t[GREEN], t[BLUE], t[ALPHA]])
        }),
        metallic_roughness: RgbImage::from_fn(size, size, |x, y| {
            let t = texel(x, y);
            Rgb([0, t[ROUGHNESS], t[METALLIC]])
        }),
    }
}
