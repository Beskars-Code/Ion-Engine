//! The asset's two PBR images merged into one texel array per mip level, and sampled
//! trilinearly.

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use super::srgb;
use crate::PbrTextures;

/// Base color sRGB, alpha, roughness, metallic.
type Texel = [u8; 6];
/// The channels of a texel decoded to linear values.
type Channels = [f32; 6];

/// Surface properties at one point, colors in linear light.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Material {
    pub albedo: Vec3,
    pub alpha: f32,
    pub roughness: f32,
    pub metallic: f32,
}

pub(crate) struct MaterialTexture {
    /// Full resolution first, then each level half the size of the one before, down
    /// to a single texel.
    levels: Vec<Level>,
}

impl MaterialTexture {
    pub fn new(textures: &PbrTextures) -> Self {
        let mut levels = vec![Level::merge(textures)];
        while let Some(next) = levels.last().and_then(Level::half) {
            levels.push(next);
        }
        Self { levels }
    }

    /// Full-resolution texels per unit of UV, along u and v.
    pub fn size(&self) -> Vec2 {
        Vec2::new(self.levels[0].width as f32, self.levels[0].height as f32)
    }

    /// Trilinear sample at `uv`, whose origin is the top-left corner of the top-left
    /// texel. `footprint` is how many full-resolution texels one pixel spans.
    pub fn sample(&self, uv: Vec2, footprint: f32) -> Material {
        let top = (self.levels.len() - 1) as f32;
        let lod = footprint.max(1.0).log2().min(top);
        let level = lod as usize;
        let near = self.levels[level].bilinear(uv);
        let fraction = lod - level as f32;
        if fraction == 0.0 {
            return material(near);
        }
        let far = self.levels[level + 1].bilinear(uv);
        material(std::array::from_fn(|c| {
            near[c] + (far[c] - near[c]) * fraction
        }))
    }
}

struct Level {
    width: u32,
    height: u32,
    texels: Vec<Texel>,
}

impl Level {
    fn merge(textures: &PbrTextures) -> Self {
        let (width, height) = textures.base_color.dimensions();
        let pbr = &textures.metallic_roughness;
        let texels = textures
            .base_color
            .enumerate_pixels()
            .map(|(x, y, color)| {
                let pbr_texel = pbr.get_pixel(x * pbr.width() / width, y * pbr.height() / height);
                let [_, roughness, metallic] = pbr_texel.0;
                let [r, g, b, a] = color.0;
                [r, g, b, a, roughness, metallic]
            })
            .collect();
        Self {
            width,
            height,
            texels,
        }
    }

    /// The next mip level: each texel the mean of a 2x2 block, colors averaged in
    /// linear light. `None` once a single texel is left.
    fn half(&self) -> Option<Self> {
        if self.width == 1 && self.height == 1 {
            return None;
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let texels = (0..width * height)
            .into_par_iter()
            .map(|index| {
                let (x, y) = (i64::from(index % width) * 2, i64::from(index / width) * 2);
                let mut sum = [0.0f32; 6];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let channels = decode(self.texel(x + dx, y + dy));
                    sum.iter_mut()
                        .zip(channels)
                        .for_each(|(s, c)| *s += c * 0.25);
                }
                encode(sum)
            })
            .collect();
        Some(Self {
            width,
            height,
            texels,
        })
    }

    fn bilinear(&self, uv: Vec2) -> Channels {
        let x = uv.x * self.width as f32 - 0.5;
        let y = uv.y * self.height as f32 - 0.5;
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let mut sum = [0.0f32; 6];
        for (dx, dy, weight) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let channels = decode(self.texel(x.floor() as i64 + dx, y.floor() as i64 + dy));
            sum.iter_mut()
                .zip(channels)
                .for_each(|(s, c)| *s += weight * c);
        }
        sum
    }

    fn texel(&self, x: i64, y: i64) -> Texel {
        let x = x.clamp(0, i64::from(self.width) - 1) as usize;
        let y = y.clamp(0, i64::from(self.height) - 1) as usize;
        self.texels[y * self.width as usize + x]
    }
}

fn decode([r, g, b, alpha, roughness, metallic]: Texel) -> Channels {
    let unit = |value: u8| f32::from(value) / 255.0;
    [
        srgb::to_linear(r),
        srgb::to_linear(g),
        srgb::to_linear(b),
        unit(alpha),
        unit(roughness),
        unit(metallic),
    ]
}

fn encode(channels: Channels) -> Texel {
    std::array::from_fn(|c| {
        if c < 3 {
            return srgb::from_linear(channels[c]);
        }
        (channels[c] * 255.0).round() as u8
    })
}

fn material(channels: Channels) -> Material {
    Material {
        albedo: Vec3::new(channels[0], channels[1], channels[2]),
        alpha: channels[3],
        roughness: channels[4],
        metallic: channels[5],
    }
}
