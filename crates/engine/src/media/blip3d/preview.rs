//! Preview image of a coarse shape: three depth-shaded axis views side by side.

use super::structure_decoder::SparseStructure;
use crate::error::Result;
use crate::media::ImageBuffer;

/// Screen pixels per voxel.
const SCALE: usize = 4;
const BACKGROUND: [u8; 3] = [18, 20, 26];
/// Surface colour nearest to the viewer, darkened with depth.
const NEAR: [f32; 3] = [236.0, 226.0, 204.0];
/// Brightness left at the far end of the grid.
const FAR_BRIGHTNESS: f32 = 0.25;

/// A view along one grid axis; Z is up in every side view.
#[derive(Clone, Copy)]
enum View {
    /// Looking along +Y: X to the right, Z up.
    Front,
    /// Looking along -X: Y to the right, Z up.
    Side,
    /// Looking down -Z: X to the right, Y up.
    Top,
}

impl View {
    /// Voxel at screen column `u`, screen row `v` (top row first) and `depth` steps from the viewer.
    fn voxel(self, u: usize, v: usize, depth: usize, res: usize) -> (usize, usize, usize) {
        let (up, far) = (res - 1 - v, res - 1 - depth);
        match self {
            Self::Front => (u, depth, up),
            Self::Side => (far, u, up),
            Self::Top => (u, up, far),
        }
    }
}

/// Renders the occupancy grid seen from the front, the side and the top.
pub fn render_views(structure: &SparseStructure) -> Result<ImageBuffer> {
    let res = structure.resolution;
    let views = [View::Front, View::Side, View::Top];
    let (width, height) = (views.len() * res * SCALE, res * SCALE);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for row in 0..height {
        for column in 0..width {
            let view = views[column / (res * SCALE)];
            let (u, v) = (column / SCALE % res, row / SCALE);
            let depth = (0..res).find(|depth| {
                let (x, y, z) = view.voxel(u, v, *depth, res);
                structure.occupancy[(x * res + y) * res + z]
            });
            rgba.extend_from_slice(&shade(depth, res));
            rgba.push(255);
        }
    }
    ImageBuffer::new(width as u32, height as u32, rgba)
}

fn shade(depth: Option<usize>, res: usize) -> [u8; 3] {
    let Some(depth) = depth else {
        return BACKGROUND;
    };
    let nearness = 1.0 - depth as f32 / res as f32;
    let brightness = FAR_BRIGHTNESS + (1.0 - FAR_BRIGHTNESS) * nearness;
    NEAR.map(|channel| (channel * brightness) as u8)
}
