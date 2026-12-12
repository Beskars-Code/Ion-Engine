//! Software renderer: a z-buffered rasterizer with a studio light rig, mipmapped
//! textures and optional 2x2 supersampling, for thumbnails and interactive orbit
//! previews.

mod camera;
mod film;
mod light;
mod raster;
mod shade;
mod srgb;
mod texture;

use glam::Vec3;
use image::RgbaImage;
use rayon::prelude::*;

use crate::{AlphaMode, Asset, Part};
pub use camera::Camera;
use camera::View;
use film::{Film, Response};
use raster::{BAND_ROWS, Band, Batch, Bins, Facing};
use shade::Shader;
use texture::MaterialTexture;

/// What the surface color shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shading {
    /// The asset's textures, lit. Falls back to clay when there are none.
    Material,
    /// Uniform light gray, lit: shows the geometry alone.
    Clay,
    /// Camera-space normals as colors, unlit.
    Normals,
}

/// How many samples a frame takes per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// One sample per pixel, for frames drawn while the view moves.
    Draft,
    /// A 2x2 grid of samples per pixel, averaged, for a view at rest.
    Final,
}

impl Quality {
    fn samples_per_side(self) -> u32 {
        match self {
            Quality::Draft => 1,
            Quality::Final => 2,
        }
    }
}

/// An asset prepared for rendering. Build it once and reuse it across frames.
pub struct RenderMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Option<Vec<[f32; 2]>>,
    triangles: Vec<[u32; 3]>,
    texture: Option<MaterialTexture>,
    parts: Vec<Part>,
    center: Vec3,
    radius: f32,
}

impl RenderMesh {
    pub fn new(asset: &Asset) -> Self {
        let mesh = &asset.mesh;
        let (min, max) = mesh.bounds();
        let center = (Vec3::from(min) + Vec3::from(max)) * 0.5;
        let positions: Vec<Vec3> = mesh.positions.iter().map(|p| Vec3::from(*p)).collect();
        let normals = mesh
            .normals
            .clone()
            .unwrap_or_else(|| mesh.smooth_normals());
        Self {
            radius: positions
                .iter()
                .map(|p| p.distance(center))
                .fold(0.0, f32::max),
            positions,
            normals: normals.into_iter().map(Vec3::from).collect(),
            uvs: mesh.uvs.clone(),
            triangles: mesh.triangles.clone(),
            texture: asset.textures.as_ref().map(MaterialTexture::new),
            parts: asset.parts.clone(),
            center,
        }
    }

    /// Camera distance at which the whole mesh fits a view with this vertical field of view.
    pub fn framing_distance(&self, fov_y: f32) -> f32 {
        self.radius / (fov_y * 0.5).sin() * 1.05
    }

    /// Draws one frame as straight-alpha sRGB on a transparent background. The
    /// camera orbits the center of the mesh's bounding box, and triangles that reach
    /// behind the camera are skipped. Opaque parts are drawn first; with Material
    /// shading, translucent parts are then blended over them, the nearest far side
    /// first and the nearest near side last.
    pub fn render(
        &self,
        camera: &Camera,
        shading: Shading,
        quality: Quality,
        width: u32,
        height: u32,
    ) -> RgbaImage {
        let factor = quality.samples_per_side();
        let samples = (width * factor, height * factor);
        let view = View::new(camera, self.center, samples.0, samples.1);
        let screen: Vec<raster::ScreenVertex> = self
            .positions
            .par_iter()
            .map(|p| view.project(*p))
            .collect();
        let shader = Shader::new(self, &view, &screen, shading);
        let passes = self
            .passes(shading)
            .map(|batches| raster::bin(&screen, &self.triangles, &batches, samples.1));
        let response = match shading {
            Shading::Normals => Response::Exact,
            Shading::Material | Shading::Clay => Response::Filmic,
        };

        let mut image = RgbaImage::new(width, height);
        let band_bytes = BAND_ROWS / factor as usize * width as usize * 4;
        image
            .par_chunks_mut(band_bytes)
            .enumerate()
            .for_each(|(index, rows)| {
                let band = Band::new(index, samples);
                let film = self.draw_band(band, &screen, &shader, &passes);
                film.develop(factor, response, rows);
            });
        image
    }

    /// The opaque pass, then each translucent pass in front of it, on one band.
    fn draw_band(
        &self,
        mut solid: Band,
        screen: &[raster::ScreenVertex],
        shader: &Shader,
        [opaque, translucent @ ..]: &[Bins; 3],
    ) -> Film {
        solid.draw(screen, &self.triangles, opaque);
        let mut film = Film::new(&solid);
        film.expose(&solid, shader, false);
        for bins in translucent.iter().filter(|bins| !bins.is_empty()) {
            let mut layer = solid.in_front();
            layer.draw(screen, &self.triangles, bins);
            film.expose(&layer, shader, true);
        }
        film
    }

    /// The batches of each pass: opaque faces, then the far and the near sides of
    /// translucent faces. Only Material shading of a textured mesh blends.
    fn passes(&self, shading: Shading) -> [Vec<Batch>; 3] {
        let blends = shading == Shading::Material && self.texture.is_some();
        let batch = |part: &Part, facing: Facing| Batch {
            faces: part.faces.clone(),
            facing,
        };
        let (translucent, opaque): (Vec<&Part>, Vec<&Part>) = self
            .parts
            .iter()
            .partition(|part| blends && part.alpha_mode == AlphaMode::Blend);
        let solid_facing = |part: &Part| {
            if part.double_sided {
                Facing::Both
            } else {
                Facing::Front
            }
        };
        [
            opaque
                .iter()
                .map(|part| batch(part, solid_facing(part)))
                .collect(),
            translucent
                .iter()
                .filter(|part| part.double_sided)
                .map(|part| batch(part, Facing::Back))
                .collect(),
            translucent
                .iter()
                .map(|part| batch(part, Facing::Front))
                .collect(),
        ]
    }
}
