use std::slice::{from_raw_parts, from_raw_parts_mut};

use super::{SCALE_COUNT, Scales, WIDTH, Weights};

const W2: [Palette<2>; 2] = [
    Palette::new([1.0, 3.0], [0, 1], 2, 0.49),
    Palette::new([1.0, 4.0], [0, 1], 2, 0.40),
];
const W3: [Palette<4>; 2] = [
    Palette::new([0.5, 1.5, 3.0, 6.0], [0, 1, 2, 3], 4, 0.44),
    Palette::new([0.5, 2.0, 4.0, 6.0], [0, 2, 1, 3], 4, 0.35),
];

#[unsafe(no_mangle)]
unsafe extern "C" fn rotate_gptq_rows(
    values: *mut f32,
    rows: usize,
    width: usize,
    signs: *const f32,
) {
    let values = unsafe { from_raw_parts_mut(values, rows * width) };
    let signs = unsafe { from_raw_parts(signs, width) };
    let normalize = (width as f32).sqrt().recip();
    for row in values.chunks_exact_mut(width) {
        for (value, &sign) in row.iter_mut().zip(signs) {
            *value *= sign;
        }
        for level in 0..width.ilog2() {
            let half = 1 << level;
            for chunk in row.chunks_exact_mut(2 * half) {
                let (left, right) = chunk.split_at_mut(half);
                for (a, b) in left.iter_mut().zip(right) {
                    let sum = *a + *b;
                    *b = *a - *b;
                    *a = sum;
                }
            }
        }
        for value in row {
            *value *= normalize;
        }
    }
}

struct Palette<const N: usize> {
    magnitudes: [f32; N],
    codes: [u8; N],
    sign_bit: u8,
    rms_scale: f32,
}

impl<const N: usize> Palette<N> {
    const fn new(magnitudes: [f32; N], codes: [u8; N], sign_bit: u8, rms_scale: f32) -> Self {
        Self {
            magnitudes,
            codes,
            sign_bit,
            rms_scale,
        }
    }

    fn bin(&self, value: f32, scale: f32) -> usize {
        let mut bin = 0;
        for i in 1..N {
            bin += usize::from(value > (self.magnitudes[i - 1] + self.magnitudes[i]) * 0.5 * scale);
        }
        bin
    }

    fn quantize(&self, value: f32, scale: f32) -> (f32, u8) {
        let bin = self.bin(value.abs(), scale);
        let sign = u8::from(value.is_sign_negative()) * self.sign_bit;
        (
            (self.magnitudes[bin] * scale).copysign(value),
            self.codes[bin] | sign,
        )
    }

    fn fit(
        &self,
        values: &Weights,
        importance: &Weights,
        rms: f32,
        scales: &Scales,
    ) -> (f32, usize) {
        let mut scale = (self.rms_scale * rms).max(f32::MIN_POSITIVE);
        for _ in 0..3 {
            let mut xy = 0.0;
            let mut yy = 0.0;
            for (&value, &weight) in values.iter().zip(importance) {
                let level = self.magnitudes[self.bin(value, scale)];
                xy += weight * level * value;
                yy += weight * level * level;
            }
            scale = xy / yy;
        }
        let upper = scales
            .partition_point(|&value| value < scale)
            .min(SCALE_COUNT - 1);
        let lower = upper.saturating_sub(1);
        [lower, upper]
            .map(|code| (self.loss(values, importance, scales[code]), code))
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
    }

    fn loss(&self, values: &Weights, importance: &Weights, scale: f32) -> f32 {
        values
            .iter()
            .zip(importance)
            .map(|(&value, &weight)| {
                let delta = value - self.magnitudes[self.bin(value, scale)] * scale;
                weight * delta * delta
            })
            .sum()
    }
}

struct Feedback<'a> {
    factor: &'a [f32],
    importance: &'a [Weights],
    block: usize,
    scales: &'a Scales,
}

impl Feedback<'_> {
    fn encode_group<const N: usize>(
        &self,
        palettes: &[Palette<N>; 2],
        start: usize,
        row: &mut [f32],
        error: &mut [f32],
        codes: &mut [u8],
    ) -> u8 {
        let values: Weights = std::array::from_fn(|i| row[start + i].abs());
        let importance = &self.importance[start / WIDTH];
        let energy: f32 = values
            .iter()
            .zip(importance)
            .map(|(&v, &w)| w * v * v)
            .sum();
        let rms = (energy / importance.iter().sum::<f32>()).sqrt();
        let [a, b] = palettes
            .each_ref()
            .map(|p| p.fit(&values, importance, rms, self.scales));
        let side = usize::from(b.0 < a.0);
        let scale = [a.1, b.1][side];
        for column in start..start + WIDTH {
            let factor = &self.factor[column * self.block + column..(column + 1) * self.block];
            let (value, code) = palettes[side].quantize(row[column], self.scales[scale]);
            let delta = (row[column] - value) / factor[0];
            codes[column] = code;
            row[column] = value;
            error[column] = delta;
            for (weight, &coefficient) in row[column + 1..].iter_mut().zip(&factor[1..]) {
                *weight -= delta * coefficient;
            }
        }
        (scale | (side << 7)) as u8
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn encode_gptq_block(
    weights: *mut f32,
    rows: usize,
    block: usize,
    bits: *const u8,
    factor: *const f32,
    scales: *const Scales,
    errors: *mut f32,
    codes: *mut u8,
    flags: *mut u8,
) {
    let groups = block / WIDTH;
    let weights = unsafe { from_raw_parts_mut(weights, rows * block) };
    let bits = unsafe { from_raw_parts(bits, rows * groups) };
    let factor = unsafe { from_raw_parts(factor, block * block) };
    let errors = unsafe { from_raw_parts_mut(errors, rows * block) };
    let codes = unsafe { from_raw_parts_mut(codes, rows * block) };
    let flags = unsafe { from_raw_parts_mut(flags, rows * groups) };
    let importance: Vec<Weights> = (0..groups)
        .map(|group| {
            std::array::from_fn(|i| {
                let column = group * WIDTH + i;
                factor[column * block + column].recip().powi(2)
            })
        })
        .collect();
    let scales = unsafe { from_raw_parts(scales, rows) };
    for (i, row) in weights.chunks_exact_mut(block).enumerate() {
        let feedback = Feedback {
            factor,
            importance: &importance,
            block,
            scales: &scales[i],
        };
        let error = &mut errors[i * block..][..block];
        let codes = &mut codes[i * block..][..block];
        for group in 0..groups {
            let index = i * groups + group;
            let start = group * WIDTH;
            flags[index] = if bits[index] == 3 {
                feedback.encode_group(&W3, start, row, error, codes)
            } else {
                feedback.encode_group(&W2, start, row, error, codes)
            };
        }
    }
}
