//! A GLB file decoded for drawing, and the frames drawn from it in software.

use std::sync::Arc;

use gpui::RenderImage;
use ion_mesh::MeshError;
use ion_mesh::glb;
use ion_mesh::render::{Camera, Quality, RenderMesh, Shading};

use super::orbit::Orbit;

const FOV_Y: f32 = 0.7;
const THUMBNAIL_SIDE: u32 = 144;

pub struct MeshModel {
    mesh: RenderMesh,
    textured: bool,
}

impl MeshModel {
    /// Decodes the file and its textures. Slow enough to keep off the UI thread.
    pub fn from_glb(bytes: &[u8]) -> Result<Self, MeshError> {
        let asset = glb::read(bytes)?;
        Ok(Self {
            textured: asset.textures.is_some(),
            mesh: RenderMesh::new(&asset),
        })
    }

    /// Whether Material shading shows more than Clay does.
    pub fn is_textured(&self) -> bool {
        self.textured
    }

    /// Draws one frame on a transparent background. Runs on the CPU alone, so call it off
    /// the UI thread.
    pub fn draw(
        &self,
        orbit: Orbit,
        shading: Shading,
        quality: Quality,
        (width, height): (u32, u32),
    ) -> Arc<RenderImage> {
        // The model has to fit the narrower of the frame's two fields of view.
        let aspect = width as f32 / height as f32;
        let fov_x = 2.0 * ((FOV_Y * 0.5).tan() * aspect).atan();
        let camera = Camera {
            yaw: orbit.yaw,
            pitch: orbit.pitch,
            distance: self.mesh.framing_distance(FOV_Y.min(fov_x)) * orbit.zoom,
            fov_y: FOV_Y,
        };
        let mut frame = self.mesh.render(&camera, shading, quality, width, height);
        // GPUI reads a frame's pixels as BGRA.
        for pixel in frame.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        Arc::new(RenderImage::new(vec![image::Frame::new(frame)]))
    }

    pub fn thumbnail(&self) -> Arc<RenderImage> {
        let size = (THUMBNAIL_SIDE, THUMBNAIL_SIDE);
        self.draw(Orbit::default(), Shading::Material, Quality::Final, size)
    }
}
