//! Where the camera sits around the model.

const RADIANS_PER_PIXEL: f32 = 0.01;
const MAX_PITCH: f32 = 1.5;
/// A wheel turn of this many pixels zooms by a factor of e.
const ZOOM_PIXELS: f32 = 400.0;
const ZOOM_RANGE: (f32, f32) = (0.35, 3.0);

/// Angles are in radians. `zoom` scales the distance at which the whole model fits the frame.
#[derive(Clone, Copy, PartialEq)]
pub struct Orbit {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
}

impl Default for Orbit {
    /// A three-quarter view from slightly above.
    fn default() -> Self {
        Self {
            yaw: 0.6,
            pitch: 0.3,
            zoom: 1.0,
        }
    }
}

impl Orbit {
    /// Turns the model with the pointer: it follows a drag to the right and tips toward the
    /// viewer on a drag down.
    pub fn turn(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * RADIANS_PER_PIXEL;
        self.pitch = (self.pitch + dy * RADIANS_PER_PIXEL).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Moves the camera closer for a wheel turn away from the user (positive pixels).
    pub fn zoom_by(&mut self, wheel_pixels: f32) {
        let (nearest, farthest) = ZOOM_RANGE;
        self.zoom = (self.zoom * (-wheel_pixels / ZOOM_PIXELS).exp()).clamp(nearest, farthest);
    }
}
