//! Resampling that reproduces Pillow bit for bit, for models whose inputs were
//! prepared with Pillow. A generic Lanczos moves alpha edges by a pixel, which
//! moves the object crop an image encoder sees.

use crate::error::Result;
use crate::media::ImageBuffer;

const CHANNELS: usize = 4;
/// Pillow filters 8 bit channels in fixed point with this many fraction bits.
const PRECISION: u32 = 22;

/// The Pillow resampling filters in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    /// Keys cubic with `a = -0.5`.
    Bicubic,
    /// Three lobes.
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Bilinear => (1.0 - x.abs()).max(0.0),
            Self::Bicubic => keys_cubic(x.abs()),
            Self::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            Self::Lanczos => 0.0,
        }
    }
}

/// Resamples every channel on its own; right for opaque images.
pub fn resize(img: &ImageBuffer, width: u32, height: u32, filter: Filter) -> Result<ImageBuffer> {
    if (img.width, img.height) == (width, height) {
        return Ok(img.clone());
    }
    let (in_w, in_h) = (img.width as usize, img.height as usize);
    let (out_w, out_h) = (width as usize, height as usize);
    let across = Axis {
        lines: in_h,
        step: CHANNELS,
        line_in: in_w * CHANNELS,
        line_out: out_w * CHANNELS,
    };
    let wide = apply(&img.rgba, &across, &taps(in_w, out_w, filter));
    let down = Axis {
        lines: out_w,
        step: out_w * CHANNELS,
        line_in: CHANNELS,
        line_out: CHANNELS,
    };
    ImageBuffer::new(
        width,
        height,
        apply(&wide, &down, &taps(in_h, out_h, filter)),
    )
}

/// Resamples an image with transparency the way Pillow does: colors are weighted
/// by alpha while filtering, so transparent pixels do not bleed into the edges.
pub fn resize_rgba(
    img: &ImageBuffer,
    width: u32,
    height: u32,
    filter: Filter,
) -> Result<ImageBuffer> {
    if (img.width, img.height) == (width, height) {
        return Ok(img.clone());
    }
    let mut weighted = img.clone();
    weighted
        .rgba
        .chunks_exact_mut(CHANNELS)
        .for_each(premultiply);
    let mut resized = resize(&weighted, width, height, filter)?;
    resized
        .rgba
        .chunks_exact_mut(CHANNELS)
        .for_each(unpremultiply);
    Ok(resized)
}

/// The source samples one output sample reads, as fixed point weights.
struct Taps {
    first: usize,
    weights: Vec<i32>,
}

/// One filtering direction over an interleaved buffer: `step` bytes separate
/// neighbours along the direction, `line_in` and `line_out` separate the lines.
struct Axis {
    lines: usize,
    step: usize,
    line_in: usize,
    line_out: usize,
}

fn taps(in_size: usize, out_size: usize, filter: Filter) -> Vec<Taps> {
    let scale = in_size as f64 / out_size as f64;
    let stretch = scale.max(1.0);
    let support = filter.support() * stretch;
    (0..out_size)
        .map(|out| {
            let center = (out as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as usize).min(in_size);
            let raw: Vec<f64> = (first..end)
                .map(|x| filter.weight((x as f64 - center + 0.5) / stretch))
                .collect();
            let total: f64 = raw.iter().sum();
            Taps {
                first,
                weights: raw.iter().map(|w| quantize(w / total)).collect(),
            }
        })
        .collect()
}

/// Pillow's bicubic kernel at `|x|`.
fn keys_cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 1.0 {
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * A;
    }
    0.0
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let angle = x * std::f64::consts::PI;
    angle.sin() / angle
}

/// Rounds half away from zero, as Pillow does.
fn quantize(weight: f64) -> i32 {
    let half = if weight < 0.0 { -0.5 } else { 0.5 };
    (half + weight * f64::from(1u32 << PRECISION)) as i32
}

fn apply(src: &[u8], axis: &Axis, taps: &[Taps]) -> Vec<u8> {
    let mut out = vec![0u8; axis.lines * taps.len() * CHANNELS];
    for line in 0..axis.lines {
        for (pos, tap) in taps.iter().enumerate() {
            for channel in 0..CHANNELS {
                let from = line * axis.line_in + tap.first * axis.step + channel;
                let to = line * axis.line_out + pos * axis.step + channel;
                out[to] = weighted_sample(src, from, axis.step, &tap.weights);
            }
        }
    }
    out
}

fn weighted_sample(src: &[u8], from: usize, step: usize, weights: &[i32]) -> u8 {
    let sum = weights
        .iter()
        .enumerate()
        .fold(1i32 << (PRECISION - 1), |acc, (k, w)| {
            acc + i32::from(src[from + k * step]) * w
        });
    (sum >> PRECISION).clamp(0, 255) as u8
}

/// Pillow's rounded `color * alpha / 255`.
fn premultiply(px: &mut [u8]) {
    let alpha = u32::from(px[3]);
    for color in &mut px[..3] {
        let scaled = u32::from(*color) * alpha + 128;
        *color = (((scaled >> 8) + scaled) >> 8) as u8;
    }
}

fn unpremultiply(px: &mut [u8]) {
    let alpha = u32::from(px[3]);
    if alpha == 0 || alpha == 255 {
        return;
    }
    for color in &mut px[..3] {
        *color = (255 * u32::from(*color) / alpha).min(255) as u8;
    }
}
