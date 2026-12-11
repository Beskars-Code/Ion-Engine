use super::{Codes, SCALE_COUNT, Scales, Weights};

const PALETTES: [[f32; 4]; 2] = [[0.0, 1.0, 2.0, 4.0], [0.5, 1.5, 3.0, 6.0]];

fn nearest(magnitude: f32, palette: &[f32; 4], scale: f32) -> usize {
    usize::from(magnitude > (palette[0] + palette[1]) * scale * 0.5)
        + usize::from(magnitude > (palette[1] + palette[2]) * scale * 0.5)
        + usize::from(magnitude > (palette[2] + palette[3]) * scale * 0.5)
}

fn refine_scale(magnitudes: &Weights, palette: &[f32; 4], mut scale: f32) -> f32 {
    for _ in 0..4 {
        let (mut xy, mut yy) = (0.0, 0.0);
        for &value in magnitudes {
            let q = palette[nearest(value, palette, scale)];
            xy = q.mul_add(value, xy);
            yy += q * q;
        }
        if yy > 0.0 {
            scale = xy / yy;
        }
    }
    scale
}

pub(super) fn encode(row: &Weights, e4m3: &Scales) -> (Codes, u8) {
    let magnitudes = row.map(f32::abs);
    let maximum = magnitudes.iter().copied().fold(0.0, f32::max);
    let mut best_error = f32::INFINITY;
    let (mut best_side, mut best_scale) = (0, 0);
    for (side, palette) in PALETTES.iter().enumerate() {
        for fraction in [0.64, 0.85, 1.0] {
            let scale = refine_scale(&magnitudes, palette, maximum * fraction / palette[3]);
            let upper = e4m3.partition_point(|&value| value < scale * 512.0);
            let first = upper.saturating_sub(1);
            let last = upper.min(SCALE_COUNT - 1);
            for (offset, &value) in e4m3[first..=last].iter().enumerate() {
                let candidate = value / 512.0;
                let error = magnitudes.iter().fold(0.0, |error, &value| {
                    let delta =
                        (-candidate).mul_add(palette[nearest(value, palette, candidate)], value);
                    delta.mul_add(delta, error)
                });
                if error < best_error {
                    best_error = error;
                    best_scale = first + offset;
                    best_side = side;
                }
            }
        }
    }
    let codes = std::array::from_fn(|index| {
        let level = nearest(
            magnitudes[index],
            &PALETTES[best_side],
            e4m3[best_scale] / 512.0,
        );
        level as u8 | (u8::from(row[index] < 0.0) << 2)
    });
    (codes, (best_scale | (best_side << 7)) as u8)
}
