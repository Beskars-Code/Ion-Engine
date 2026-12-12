use super::{Codes, Fit, Magnitudes, Prefix, SCALE_COUNT, Scales, WIDTH, Weights, sort_magnitudes};

const PALETTES: [[f32; 4]; 2] = [[0.5, 1.5, 3.0, 6.0], [0.5, 2.0, 4.0, 6.0]];
const STORED_CODES: [[u8; 4]; 2] = [[0, 1, 2, 3], [0, 2, 1, 3]];

fn nearest(value: f64, palette: &[f32; 4], scale: f64) -> usize {
    usize::from(value > f64::from(palette[0] + palette[1]) * scale / 2.0)
        + usize::from(value > f64::from(palette[1] + palette[2]) * scale / 2.0)
        + usize::from(value > f64::from(palette[2] + palette[3]) * scale / 2.0)
}

fn candidate_scales(
    sorted: &Magnitudes,
    energy: f64,
    palette: &[f32; 4],
    scales: &Scales,
) -> std::ops::RangeInclusive<usize> {
    let guess = (sorted[WIDTH - 1] * 0.85 / f64::from(palette[3])) as f32;
    let seed = scales
        .partition_point(|&scale| scale < guess)
        .min(SCALE_COUNT - 1);
    let scale = f64::from(scales[seed]);
    let seed_loss: f64 = sorted
        .iter()
        .map(|&value| {
            let delta = value - scale * f64::from(palette[nearest(value, palette, scale)]);
            delta * delta
        })
        .sum();
    let rms = (energy / WIDTH as f64).sqrt();
    let noise = (seed_loss / WIDTH as f64).sqrt();
    let lower = (rms - noise) / f64::from(palette[3]);
    let upper = (rms + noise) / f64::from(palette[0]);
    let first = scales
        .partition_point(|&scale| f64::from(scale) < lower)
        .saturating_sub(1)
        .max(1);
    let last =
        (scales.partition_point(|&scale| f64::from(scale) <= upper) + 1).min(SCALE_COUNT - 1);
    first..=last
}

fn fit_palette(
    sorted: &Magnitudes,
    prefix: &Prefix,
    energy: f64,
    palette: &[f32; 4],
    scales: &Scales,
) -> Fit {
    let mut best = energy;
    let mut winner = 0;
    let mut cuts = [0; 3];
    for code in candidate_scales(sorted, energy, palette, scales) {
        let scale = f64::from(scales[code]);
        for (index, cut) in cuts.iter_mut().enumerate() {
            let threshold = scale * f64::from(palette[index] + palette[index + 1]) / 2.0;
            while *cut < WIDTH && sorted[*cut] <= threshold {
                *cut += 1;
            }
        }
        let [low, mid, high] = cuts;
        let xy = f64::from(palette[0] - palette[1]) * prefix[low]
            + f64::from(palette[1] - palette[2]) * prefix[mid]
            + f64::from(palette[2] - palette[3]) * prefix[high]
            + f64::from(palette[3]) * prefix[WIDTH];
        let yy = low as f32 * palette[0] * palette[0]
            + (mid - low) as f32 * palette[1] * palette[1]
            + (high - mid) as f32 * palette[2] * palette[2]
            + (WIDTH - high) as f32 * palette[3] * palette[3];
        let loss = energy + scale * (scale * f64::from(yy) - 2.0 * xy);
        if loss < best {
            best = loss;
            winner = code;
        }
    }
    Fit {
        loss: best.max(0.0) as f32,
        scale: winner,
    }
}

pub(super) fn encode(row: &Weights, scales: &Scales) -> (Codes, u8) {
    let (sorted, prefix, energy) = sort_magnitudes(row);
    if energy == 0.0 {
        return ([0; WIDTH], 0);
    }
    let [a, b] = PALETTES.map(|palette| fit_palette(&sorted, &prefix, energy, &palette, scales));
    let side = usize::from(b.loss < a.loss);
    let scale = [a.scale, b.scale][side];
    let codes = row.map(|value| {
        let level = nearest(
            f64::from(value.abs()),
            &PALETTES[side],
            f64::from(scales[scale]),
        );
        STORED_CODES[side][level] | (u8::from(value < 0.0) << 2)
    });
    (codes, (scale | (side << 7)) as u8)
}
