use glam::Vec3;

use super::raster::ScreenVertex;

/// Subpixel steps per pixel of the rasterizer's fixed-point screen coordinates.
pub(crate) const SUBPIXEL: i32 = 16;
/// Screen coordinates are clamped to this many pixels so edge products fit in 64 bits.
const MAX_PIXELS: f32 = 1e6;
const MAX_PITCH: f32 = 1.55;

/// An orbit camera around the mesh center. Angles are in radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Turn around the up axis. Zero looks at the front (from -Y), positive moves toward +X.
    pub yaw: f32,
    /// Elevation above the horizon.
    pub pitch: f32,
    /// Distance from the mesh center, in world units.
    pub distance: f32,
    /// Vertical field of view.
    pub fov_y: f32,
}

/// A camera resolved for one frame: basis vectors and the pixel mapping.
pub(crate) struct View {
    pub eye: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    focal: f32,
    half_width: f32,
    half_height: f32,
    near: f32,
}

impl View {
    pub fn new(camera: &Camera, target: Vec3, width: u32, height: u32) -> Self {
        let pitch = camera.pitch.clamp(-MAX_PITCH, MAX_PITCH);
        let back = Vec3::new(
            camera.yaw.sin() * pitch.cos(),
            -camera.yaw.cos() * pitch.cos(),
            pitch.sin(),
        );
        let forward = -back;
        let right = forward.cross(Vec3::Z).normalize();
        Self {
            eye: target + back * camera.distance,
            right,
            up: right.cross(forward),
            forward,
            focal: height as f32 * 0.5 / (camera.fov_y * 0.5).tan(),
            half_width: width as f32 * 0.5,
            half_height: height as f32 * 0.5,
            near: camera.distance * 0.01,
        }
    }

    /// Screen position in subpixels plus inverse depth; inverse depth is zero for
    /// a point behind the near plane.
    pub fn project(&self, point: Vec3) -> ScreenVertex {
        let relative = point - self.eye;
        let depth = relative.dot(self.forward);
        if depth < self.near {
            return ScreenVertex {
                x: 0,
                y: 0,
                inv_depth: 0.0,
            };
        }
        let scale = self.focal / depth;
        let snap =
            |pixels: f32| (pixels.clamp(-MAX_PIXELS, MAX_PIXELS) * SUBPIXEL as f32).round() as i32;
        ScreenVertex {
            x: snap(self.half_width + relative.dot(self.right) * scale),
            y: snap(self.half_height - relative.dot(self.up) * scale),
            inv_depth: 1.0 / depth,
        }
    }
}
