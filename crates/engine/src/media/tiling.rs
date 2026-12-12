use std::ops::Range;
use std::sync::atomic::AtomicBool;

use crate::error::Result;
use crate::media::{ImageBuffer, check_cancelled};

#[derive(Clone, Copy)]
pub(super) struct TileSize {
    pub side: usize,
    pub overlap: usize,
}

impl TileSize {
    pub fn fits(self, h: usize, w: usize) -> bool {
        h <= self.side && w <= self.side
    }

    pub fn spans(self, size: usize) -> Vec<(usize, usize)> {
        tile_spans(size, self.side, self.side - self.overlap)
    }

    pub fn encode(
        self,
        image: &ImageBuffer,
        scale: usize,
        channels: usize,
        mut encode: impl FnMut(&ImageBuffer) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let height = image.height as usize / scale;
        let width = image.width as usize / scale;
        self.blend(height, width, 1, channels, Blend::Latent, |y, x| {
            let h = y.len() * scale;
            let w = x.len() * scale;
            let mut rgba = Vec::with_capacity(h * w * 4);
            for row in y.start * scale..y.end * scale {
                let offset = (row * image.width as usize + x.start * scale) * 4;
                rgba.extend_from_slice(&image.rgba[offset..offset + w * 4]);
            }
            encode(&ImageBuffer::new(w as u32, h as u32, rgba)?)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        self,
        latents: &[f32],
        h: usize,
        w: usize,
        scale: usize,
        latent_channels: usize,
        output_channels: usize,
        cancel: Option<&AtomicBool>,
        mut decode: impl FnMut(&[f32], usize, usize) -> Result<(Vec<f32>, usize, usize)>,
    ) -> Result<Vec<f32>> {
        self.blend(h, w, scale, output_channels, Blend::Pixels, |y, x| {
            check_cancelled(cancel)?;
            let tile = slice_latent_tile(latents, latent_channels, h, w, &y, &x);
            decode(&tile, y.len(), x.len()).map(|(pixels, _, _)| pixels)
        })
    }

    fn blend(
        self,
        height: usize,
        width: usize,
        scale: usize,
        channels: usize,
        mode: Blend,
        mut load: impl FnMut(Range<usize>, Range<usize>) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let out_w = width * scale;
        let area = height * scale * out_w;
        let mut samples = vec![0.0; channels * area];
        let mut weights = vec![0.0; area];
        let overlap = self.overlap * scale;
        let xs = self.spans(width);
        for (y0, y1) in self.spans(height) {
            let h = (y1 - y0) * scale;
            let wy = feather_weights_1d(h, overlap, y0 > 0, y1 < height);
            for &(x0, x1) in &xs {
                let w = (x1 - x0) * scale;
                let wx = feather_weights_1d(w, overlap, x0 > 0, x1 < width);
                let tile = load(y0..y1, x0..x1)?;
                let tile_area = h * w;
                for (dy, &fy) in wy.iter().enumerate() {
                    let row = (y0 * scale + dy) * out_w;
                    for (dx, &fx) in wx.iter().enumerate() {
                        let weight = fy * fx;
                        let dst = row + x0 * scale + dx;
                        let src = dy * w + dx;
                        weights[dst] += weight;
                        for c in 0..channels {
                            samples[c * area + dst] += tile[c * tile_area + src] * weight;
                        }
                    }
                }
            }
        }
        match mode {
            Blend::Latent => {
                for (idx, weight) in weights.into_iter().enumerate() {
                    let inv = if weight > 1e-6 { 1.0 / weight } else { 0.0 };
                    for c in 0..channels {
                        samples[c * area + idx] *= inv;
                    }
                }
            }
            Blend::Pixels => {
                for channel in samples.chunks_mut(area) {
                    for (sample, &weight) in channel.iter_mut().zip(&weights) {
                        *sample = if weight > 1e-6 {
                            *sample / weight
                        } else {
                            -1.0
                        };
                    }
                }
            }
        }
        Ok(samples)
    }
}

enum Blend {
    Latent,
    Pixels,
}

pub(super) fn tile_spans(total: usize, tile: usize, stride: usize) -> Vec<(usize, usize)> {
    if total <= tile {
        return vec![(0, total)];
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        if pos + tile >= total {
            out.push((total - tile, total));
            break;
        }
        out.push((pos, pos + tile));
        pos += stride;
    }
    out
}

pub(super) fn feather_weights_1d(
    len: usize,
    overlap: usize,
    blend_lo: bool,
    blend_hi: bool,
) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    let f = overlap.min(len / 2);
    if f == 0 {
        return w;
    }
    if blend_lo {
        for (i, slot) in w.iter_mut().take(f).enumerate() {
            *slot = (i as f32 + 0.5) / (f as f32);
        }
    }
    if blend_hi {
        for i in 0..f {
            let ramp = (i as f32 + 0.5) / (f as f32);
            let idx = len - 1 - i;
            w[idx] = w[idx].min(ramp);
        }
    }
    w
}

fn slice_latent_tile(
    latents: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    y: &Range<usize>,
    x: &Range<usize>,
) -> Vec<f32> {
    let mut tile = Vec::with_capacity(channels * y.len() * x.len());
    for c in 0..channels {
        for row in y.clone() {
            let offset = (c * h + row) * w + x.start;
            tile.extend_from_slice(&latents[offset..offset + x.len()]);
        }
    }
    tile
}
