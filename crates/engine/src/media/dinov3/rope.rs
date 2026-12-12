//! Rotary position tables of `DINOv3`: patch centers in `[-1, 1]` on both axes,
//! rotated per head in rotate-half pairs. Prefix tokens are not rotated.

use std::f64::consts::TAU;

use ion_model::DinoV3Config;

/// `(cos, sin)` tables, each row-major `[prefix + grid_h * grid_w, head_dim / 2]`.
/// The first half of a row encodes the patch row, the second half its column.
pub fn tables(cfg: &DinoV3Config, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
    let per_axis = cfg.head_dim() / 4;
    let inv_freq: Vec<f64> = (0..per_axis)
        .map(|i| cfg.rope_theta.powf(-(i as f64) / per_axis as f64))
        .collect();
    let center = |index: usize, count: usize| 2.0 * (index as f64 + 0.5) / count as f64 - 1.0;
    let prefix = cfg.prefix_tokens() * 2 * per_axis;
    let mut cos = vec![1.0f32; prefix];
    let mut sin = vec![0.0f32; prefix];
    for row in 0..grid_h {
        for col in 0..grid_w {
            for coord in [center(row, grid_h), center(col, grid_w)] {
                let angles = inv_freq.iter().map(|freq| TAU * coord * freq);
                cos.extend(angles.clone().map(|angle| angle.cos() as f32));
                sin.extend(angles.map(|angle| angle.sin() as f32));
            }
        }
    }
    (cos, sin)
}
