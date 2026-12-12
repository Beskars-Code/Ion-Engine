//! What BiRefNet reads, prepared on the CPU: the normalized image, its half-scale
//! twin, and the tile grids the decoder reads the image through at every scale.

use crate::error::Result;
use crate::media::ImageBuffer;
use crate::media::resample::{Filter, resize};

/// Side of the square BiRefNet reads and predicts.
pub const SIZE: usize = 1024;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The image as BiRefNet reads it, channel-major `[3, SIZE, SIZE]`: resized with
/// Pillow's bilinear filter, as TRELLIS.2 resizes it, and normalized under the
/// ImageNet statistics. Alpha is ignored.
pub fn model_input(image: &ImageBuffer) -> Result<Vec<f32>> {
    let resized = resize(image, SIZE as u32, SIZE as u32, Filter::Bilinear)?;
    Ok((0..3)
        .flat_map(|c| {
            resized
                .rgba
                .chunks_exact(4)
                .map(move |px| (f32::from(px[c]) / 255.0 - MEAN[c]) / STD[c])
        })
        .collect())
}

/// A channel-major `[3, size, size]` image at half its side, resized bilinearly
/// with aligned corners.
pub fn half_scale(pixels: &[f32], size: usize) -> Vec<f32> {
    let half = size / 2;
    let scale = (size - 1) as f32 / (half - 1) as f32;
    let taps: Vec<(usize, usize, f32)> = (0..half)
        .map(|out| {
            let at = scale * out as f32;
            let low = at as usize;
            (low, (low + 1).min(size - 1), at - low as f32)
        })
        .collect();
    let mut out = Vec::with_capacity(3 * half * half);
    for plane in pixels.chunks_exact(size * size) {
        for &(y0, y1, ly) in &taps {
            for &(x0, x1, lx) in &taps {
                let at = |y: usize, x: usize| plane[y * size + x];
                let top = (1.0 - lx) * at(y0, x0) + lx * at(y0, x1);
                let bottom = (1.0 - lx) * at(y1, x0) + lx * at(y1, x1);
                out.push((1.0 - ly) * top + ly * bottom);
            }
        }
    }
    out
}

/// The model input cut into a `grid` by `grid` set of tiles stacked as channels:
/// a `[(SIZE / grid)^2, 3 * grid^2]` map whose channel `(c * grid + ty) * grid + tx`
/// is channel `c` of tile `(ty, tx)`.
pub fn tile_grid(pixels: &[f32], grid: usize) -> Vec<f32> {
    let side = SIZE / grid;
    let mut map = Vec::with_capacity(pixels.len());
    for (y, x) in (0..side).flat_map(|y| (0..side).map(move |x| (y, x))) {
        for channel in 0..3 {
            for (ty, tx) in (0..grid).flat_map(|ty| (0..grid).map(move |tx| (ty, tx))) {
                map.push(pixels[(channel * SIZE + ty * side + y) * SIZE + tx * side + x]);
            }
        }
    }
    map
}
