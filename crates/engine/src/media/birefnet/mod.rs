//! `BiRefNet` (`ZhengPeng7/BiRefNet`): dichotomous image segmentation, which
//! finds the main object of an image; used to cut objects out of photos.
//!
//! A Swin-L backbone reads the image at 1024 and at 512. Each stage output of
//! the half scale is resized onto the full scale's and concatenated after it,
//! and a decoder of deformable ASPP blocks walks those levels back up to a 1024
//! square of foreground logits. Everything runs in F32, the reference precision:
//! the checkpoint is F16, which upcasts exactly, and one pass is cheap.

mod decoder;
mod layers;
mod map;
mod pixels;
mod swin;

use ion_hal::{CublasLt, Stream};
use ion_kernels::KernelOps;
use ion_model::WeightIndex;

use self::decoder::{Decoder, LEVELS};
use self::map::{Gpu, Map};
use self::pixels::half_scale;
pub use self::pixels::{SIZE, model_input};
use self::swin::Swin;
use crate::error::Result;
use crate::media::ImageBuffer;
use crate::media::resample::{Filter, resize};

pub struct BiRefNet {
    swin: Swin,
    decoder: Decoder,
}

impl BiRefNet {
    pub fn load(weights: &WeightIndex) -> Result<Self> {
        Ok(Self {
            swin: Swin::load(weights)?,
            decoder: Decoder::load(weights)?,
        })
    }

    /// `image` with the predicted foreground as its alpha, cut out the way
    /// TRELLIS.2 does: the mask is predicted at `SIZE`, truncated to 8 bits and
    /// scaled to the image with Pillow's bicubic filter.
    pub fn cut_out(
        &self,
        ops: &KernelOps,
        cublas: &CublasLt,
        stream: &Stream,
        image: &ImageBuffer,
    ) -> Result<ImageBuffer> {
        let logits = self.logits(ops, cublas, stream, &model_input(image)?)?;
        let mask: Vec<u8> = logits
            .iter()
            .flat_map(|logit| {
                let level = (1.0 / (1.0 + (-logit).exp()) * 255.0) as u8;
                [level, level, level, u8::MAX]
            })
            .collect();
        let mask = ImageBuffer::new(SIZE as u32, SIZE as u32, mask)?;
        let mask = resize(&mask, image.width, image.height, Filter::Bicubic)?;
        let mut cut = image.clone();
        for (px, alpha) in cut.rgba.chunks_exact_mut(4).zip(mask.rgba.chunks_exact(4)) {
            px[3] = alpha[0];
        }
        Ok(cut)
    }

    /// Foreground logits of a model input (see [`model_input`]), row-major `[SIZE, SIZE]`.
    pub fn logits(
        &self,
        ops: &KernelOps,
        cublas: &CublasLt,
        stream: &Stream,
        pixels: &[f32],
    ) -> Result<Vec<f32>> {
        let gpu = Gpu::new(ops, cublas, stream)?;
        let levels = self.encode(&gpu, pixels)?;
        self.decoder.forward(&gpu, pixels, &levels)?.read(stream)
    }

    /// The backbone's stage outputs at full, then half scale, each pixel-major
    /// `[height * width, channels]`.
    pub fn backbone_features(
        &self,
        ops: &KernelOps,
        cublas: &CublasLt,
        stream: &Stream,
        pixels: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let gpu = Gpu::new(ops, cublas, stream)?;
        let full = self.swin.forward(&gpu, pixels, SIZE)?;
        let half = self
            .swin
            .forward(&gpu, &half_scale(pixels, SIZE), SIZE / 2)?;
        full.iter()
            .chain(&half)
            .map(|map| map.read(stream))
            .collect()
    }

    /// The encoder levels: every full-scale stage output with the half-scale one
    /// resized onto it and concatenated after it.
    fn encode(&self, gpu: &Gpu, pixels: &[f32]) -> Result<Vec<Map>> {
        let full = self.swin.forward(gpu, pixels, SIZE)?;
        let half = self
            .swin
            .forward(gpu, &half_scale(pixels, SIZE), SIZE / 2)?;
        full.iter()
            .zip(&half)
            .zip(LEVELS)
            .map(|((sharp, coarse), channels)| {
                let level = Map::alloc(sharp.height, sharp.width, channels)?;
                gpu.resize(sharp, level.slot(0, sharp.channels), false)?;
                gpu.resize(coarse, level.slot(sharp.channels, coarse.channels), false)?;
                Ok(level)
            })
            .collect()
    }
}
