use super::weighted_order::sort_like_msvc;
use super::{Codes, Fit, Magnitudes, Prefix, Scales, WIDTH, Weights, sort_magnitudes};

const PALETTES: [[f64; 2]; 2] = [[1.0, 3.0], [1.0, 4.0]];
const GROUP_COUNTS: Prefix = {
    let mut counts = [0.0; WIDTH + 1];
    let mut index = 1;
    while index <= WIDTH {
        counts[index] = index as f64;
        index += 1;
    }
    counts
};

fn fit_palette(
    sorted: &Magnitudes,
    weighted_prefix: &Prefix,
    counts: &Prefix,
    energy: f64,
    [low, high]: [f64; 2],
    scales: &Scales,
) -> Fit {
    if energy == 0.0 {
        return Fit {
            loss: 0.0,
            scale: 0,
        };
    }
    let midpoint = 0.5 * (low + high);
    let (low_sq, high_sq) = (low * low, high * high);
    let mut best = energy;
    let (mut winner, mut cut) = (0, 0);
    for (code, &scale) in scales.iter().enumerate().skip(1) {
        let scale = f64::from(scale);
        let threshold = scale * midpoint;
        while cut < WIDTH && sorted[cut] <= threshold {
            cut += 1;
        }
        let xy = (low - high) * weighted_prefix[cut] + high * weighted_prefix[WIDTH];
        let yy = counts[cut] * low_sq + (counts[WIDTH] - counts[cut]) * high_sq;
        let loss = energy + scale * (scale * yy - 2.0 * xy);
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

fn encode_sorted(
    row: &Weights,
    sorted: &Magnitudes,
    weighted_prefix: &Prefix,
    counts: &Prefix,
    energy: f64,
    scales: &Scales,
) -> (Codes, u8) {
    let [a, b] = PALETTES
        .map(|palette| fit_palette(sorted, weighted_prefix, counts, energy, palette, scales));
    let side = usize::from(b.loss < a.loss);
    let scale = [a.scale, b.scale][side];
    let [low, high] = PALETTES[side];
    let threshold = f64::from(scales[scale]) * 0.5 * (low + high);
    let codes = row.map(|value| {
        let magnitude = u8::from(f64::from(value.abs()) > threshold);
        (u8::from(value < 0.0) << 1) | magnitude
    });
    (codes, (scale | (side << 7)) as u8)
}

pub(super) fn encode(row: &Weights, scales: &Scales) -> (Codes, u8) {
    let (sorted, prefix, energy) = sort_magnitudes(row);
    encode_sorted(row, &sorted, &prefix, &GROUP_COUNTS, energy, scales)
}

pub(super) fn encode_weighted(row: &Weights, channels: &Weights, scales: &Scales) -> (Codes, u8) {
    let mut pairs: [(f64, f64); WIDTH] =
        std::array::from_fn(|index| (f64::from(row[index].abs()), f64::from(channels[index])));
    let energy = pairs
        .iter()
        .map(|&(value, weight)| weight * value * value)
        .sum();
    sort_like_msvc(&mut pairs);
    let mut sorted = [0.0; WIDTH];
    let mut weighted_prefix = [0.0; WIDTH + 1];
    let mut counts = [0.0; WIDTH + 1];
    for (index, (value, weight)) in pairs.into_iter().enumerate() {
        sorted[index] = value;
        weighted_prefix[index + 1] = weighted_prefix[index] + weight * value;
        counts[index + 1] = counts[index] + weight;
    }
    encode_sorted(row, &sorted, &weighted_prefix, &counts, energy, scales)
}
