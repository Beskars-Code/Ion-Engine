//! The frame being drawn, band by band: linear light with premultiplied alpha, one
//! or more samples per pixel, turned into sRGB pixels once every layer is in.

use glam::Vec4;

use super::raster::{BACKGROUND, Band};
use super::shade::Shader;
use super::srgb;

/// Linear values up to this pass through unchanged; above it a shoulder eases them
/// toward white, so highlights roll off instead of clipping.
const KNEE: f32 = 0.7;

/// How recorded values become display values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Response {
    /// Scene light: tone mapped with the shoulder above [`KNEE`].
    Filmic,
    /// Values that already are display colors in linear form, kept as they are.
    Exact,
}

/// One band of the frame being drawn.
pub(crate) struct Film {
    width: u32,
    first_row: u32,
    pixels: Vec<Vec4>,
}

impl Film {
    /// Clear film for the samples of `band`.
    pub fn new(band: &Band) -> Self {
        Self {
            width: band.width,
            first_row: band.first_row,
            pixels: vec![Vec4::ZERO; band.ids.len()],
        }
    }

    /// Shades every sample `band` covers and lays it over what the film holds. Without
    /// `blend`, the surface hides what lies behind it whatever its alpha.
    pub fn expose(&mut self, band: &Band, shader: &Shader, blend: bool) {
        let width = self.width as usize;
        for (index, (pixel, &id)) in self.pixels.iter_mut().zip(&band.ids).enumerate() {
            if id == BACKGROUND {
                continue;
            }
            let (x, y) = (index % width, index / width);
            let color = shader.pixel(x as u32, self.first_row + y as u32, id);
            let alpha = if blend { color.w } else { 1.0 };
            *pixel = (color * alpha).with_w(alpha) + *pixel * (1.0 - alpha);
        }
    }

    /// Writes the band into `out`, its rows of the image, as straight-alpha sRGB. Each
    /// pixel is the mean of a `factor` by `factor` block of samples (a box filter on
    /// linear light), tone mapped after the mean.
    pub fn develop(&self, factor: u32, response: Response, out: &mut [u8]) {
        let width = self.width / factor;
        let samples = (factor * factor) as f32;
        for (index, pixel) in out.chunks_exact_mut(4).enumerate() {
            let (x, y) = (index as u32 % width * factor, index as u32 / width * factor);
            let mut sum = Vec4::ZERO;
            for row in y..y + factor {
                let start = (row * self.width + x) as usize;
                sum += self.pixels[start..start + factor as usize]
                    .iter()
                    .sum::<Vec4>();
            }
            pixel.copy_from_slice(&encode(sum / samples, response));
        }
    }
}

fn encode(premultiplied: Vec4, response: Response) -> [u8; 4] {
    let alpha = premultiplied.w;
    if alpha <= 0.0 {
        return [0; 4];
    }
    let [r, g, b] = (premultiplied.truncate() / alpha)
        .to_array()
        .map(|linear| match response {
            Response::Filmic => srgb::from_linear(shoulder(linear)),
            Response::Exact => srgb::from_linear(linear),
        });
    [r, g, b, (alpha.min(1.0) * 255.0).round() as u8]
}

fn shoulder(linear: f32) -> f32 {
    if linear <= KNEE {
        return linear;
    }
    let headroom = 1.0 - KNEE;
    KNEE + headroom * (1.0 - (-(linear - KNEE) / headroom).exp())
}
