//! `AutoencoderKLFlux2` (RGB 3-channel, 32-channel VAE latents with 2x2 patchify
//! to 128 channels and BatchNorm running mean/var normalization).
//!
//! Runs both encoding (multi-reference editing inputs) and decoding (128-ch packed
//! latents -> RGBA8 pixels) on GPU with Tensor-Core `im2col` Conv2d and feathered
//! spatial tiling for 2K/4K outputs inside 16 GB VRAM.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_kernels::ops::GroupNorm3dArgs;
use ion_model::{Flux2VaeConfig, ModelManifest};

use crate::error::{EngineError, Result};
use crate::media::streaming::GpuBuffer;
use crate::media::tiling::TileSize;
use crate::media::vae_blocks::{Conv2d, spatial_attention_bf16};
use crate::media::vae_weights::{VaeWeights, read_float_tensor};
use crate::media::{ImageBuffer, check_cancelled};

const VAE_GN_EPS: f32 = 1e-6;
#[derive(Default)]
struct VaeScratch {
    col_buf: Option<GpuBuffer>,
    y_buf: Option<GpuBuffer>,
    retired: Vec<GpuBuffer>,
    activations: Vec<Rc<GpuBuffer>>,
}

impl VaeScratch {
    fn reserve_tile(&mut self, elements: [usize; 3]) -> Result<()> {
        for (slot, elements) in elements.into_iter().enumerate() {
            let bytes = elements * 4;
            if let Some(buffer) = self.activations.get_mut(slot) {
                if buffer.bytes() < bytes {
                    *buffer = Rc::new(GpuBuffer::alloc(bytes)?);
                }
            } else {
                self.activations.push(Rc::new(GpuBuffer::alloc(bytes)?));
            }
        }
        Ok(())
    }

    fn activation(&mut self, bytes: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buffer) = self
            .activations
            .iter()
            .filter(|buffer| Rc::strong_count(buffer) == 1 && buffer.bytes() >= bytes)
            .min_by_key(|buffer| buffer.bytes())
        {
            return Ok(Rc::clone(buffer));
        }
        let buffer = Rc::new(GpuBuffer::alloc(bytes)?);
        self.activations.push(Rc::clone(&buffer));
        Ok(buffer)
    }

    fn ensure_col_and_y(
        &mut self,
        col_bytes: usize,
        y_bytes: usize,
    ) -> Result<(DevicePtr, DevicePtr)> {
        if self.col_buf.as_ref().is_none_or(|b| b.bytes() < col_bytes) {
            let buffer = GpuBuffer::alloc(col_bytes.max(64 << 20))?;
            self.retired.extend(self.col_buf.replace(buffer));
        }
        if self.y_buf.as_ref().is_none_or(|b| b.bytes() < y_bytes) {
            let buffer = GpuBuffer::alloc(y_bytes.max(64 << 20))?;
            self.retired.extend(self.y_buf.replace(buffer));
        }
        Ok((
            self.col_buf.as_ref().unwrap().ptr(),
            self.y_buf.as_ref().unwrap().ptr(),
        ))
    }
}

pub struct Flux2Vae {
    cfg: Flux2VaeConfig,
    tile_pixels: Option<usize>,
    weights: VaeWeights,
    bn_mean: Vec<f32>,
    bn_std: Vec<f32>,
    scratch: RefCell<VaeScratch>,
}

impl Flux2Vae {
    pub fn open(cfg: Flux2VaeConfig, weight_paths: &[PathBuf]) -> Result<Self> {
        Self::open_with_tile_pixels(cfg, None, weight_paths)
    }

    pub(in crate::media) fn read_config(
        manifest: &ModelManifest,
    ) -> Result<(Flux2VaeConfig, Option<usize>)> {
        let json = manifest.read_component_json("vae")?;
        let cfg = Flux2VaeConfig::from_json(&json)?;
        let tile_pixels = json
            .get("sample_size")
            .filter(|size| !size.is_null())
            .map(|size| {
                size.as_u64()
                    .and_then(|size| usize::try_from(size).ok())
                    .filter(|&size| size > 0)
                    .ok_or_else(|| {
                        EngineError::InvalidMediaRequest(
                            "VAE sample_size must be a positive integer".into(),
                        )
                    })
            })
            .transpose()?;
        Ok((cfg, tile_pixels))
    }

    pub(in crate::media) fn open_with_tile_pixels(
        cfg: Flux2VaeConfig,
        tile_pixels: Option<usize>,
        weight_paths: &[PathBuf],
    ) -> Result<Self> {
        if cfg.patch_size != [2, 2] {
            return Err(EngineError::InvalidWeight {
                name: "vae/config.json".into(),
                detail: format!(
                    "unsupported FLUX.2 VAE patch_size {:?} (expected [2, 2])",
                    cfg.patch_size
                ),
            });
        }
        if cfg.block_out_channels.is_empty() {
            return Err(EngineError::InvalidWeight {
                name: "vae/config.json".into(),
                detail: "VAE block_out_channels cannot be empty".into(),
            });
        }
        let weights = VaeWeights::open(weight_paths)?;
        let patch_ch = cfg.patch_channels();
        let (bn_mean, bn_std) = if weights.index.contains("bn.running_mean")
            && weights.index.contains("bn.running_var")
        {
            let mean = read_float_tensor(&weights.index, "bn.running_mean", Some(patch_ch))?;
            let var = read_float_tensor(&weights.index, "bn.running_var", Some(patch_ch))?;
            let std = var
                .iter()
                .map(|&v| (v.max(0.0) + cfg.batch_norm_eps).sqrt())
                .collect();
            (mean, std)
        } else {
            (vec![0.0f32; patch_ch], vec![1.0f32; patch_ch])
        };
        Ok(Self {
            cfg,
            tile_pixels,
            weights,
            bn_mean,
            bn_std,
            scratch: RefCell::new(VaeScratch::default()),
        })
    }

    pub fn config(&self) -> &Flux2VaeConfig {
        &self.cfg
    }

    fn prepare_weights(&self, prefix: &str, quant_conv: Option<&str>) -> Result<()> {
        for (key, info) in self.weights.index.iter() {
            let Some((layer, tensor)) = key.rsplit_once('.') else {
                continue;
            };
            if !key.starts_with(prefix) && Some(layer) != quant_conv {
                continue;
            }
            if !self.cfg.mid_block_add_attention && layer.contains(".attentions.") {
                continue;
            }
            let elements = info.shape.iter().map(|&dim| dim as usize).product();
            match tensor {
                "bias" => {
                    self.weights.f32(key, elements)?;
                }
                "weight" => {
                    let cout = info.shape.first().copied().unwrap_or(0) as usize;
                    if info.shape.len() > 1
                        && cout >= 8
                        && cout % 8 == 0
                        && (elements / cout) % 8 == 0
                    {
                        self.weights.bf16(key, elements)?;
                    } else {
                        self.weights.f32(key, elements)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Encodes an RGBA8 image (`W x H`, divisible by 16) into BN-normalized packed
    /// `[128, H/16, W/16]` F32 latents (CHW layout).
    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        self.prepare_weights("encoder.", self.cfg.use_quant_conv.then_some("quant_conv"))?;
        let scale = self.cfg.total_scale_factor();
        let tile = self.tile_size(scale);
        if tile.fits(img.height as usize / scale, img.width as usize / scale) {
            return self.encode_tile(ops, linear, stream, img);
        }
        tile.encode(img, scale, self.cfg.patch_channels(), |image| {
            self.encode_tile(ops, linear, stream, image)
        })
    }

    fn encode_tile(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        let (z_mean, cur_h, cur_w) = self.encode_tile_moments(ops, linear, stream, img)?;
        let mut packed = patchify_latents(&z_mean, self.cfg.latent_channels, cur_h, cur_w);
        let ph = cur_h / 2;
        let pw = cur_w / 2;
        let spatial = ph * pw;
        for c in 0..self.cfg.patch_channels() {
            let mean = self.bn_mean[c];
            let inv_std = 1.0 / self.bn_std[c];
            for s in 0..spatial {
                packed[c * spatial + s] = (packed[c * spatial + s] - mean) * inv_std;
            }
        }
        Ok(packed)
    }

    /// Encodes an RGBA8 image (`W x H`, divisible by 8) into raw unnormalized
    /// `[latent_channels, H/8, W/8]` F32 latents (after `quant_conv`, skipping FLUX.2 BN/patchify).
    /// Used by `Ideogram-4.6-dev` reference image conditioning.
    pub fn encode_raw_32ch(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        self.prepare_weights("encoder.", self.cfg.use_quant_conv.then_some("quant_conv"))?;
        let scale = self.cfg.vae_scale_factor();
        let tile = self.tile_size(scale);
        let encode = |image: &ImageBuffer| {
            self.encode_tile_moments(ops, linear, stream, image)
                .map(|(z, _, _)| z)
        };
        if tile.fits(img.height as usize / scale, img.width as usize / scale) {
            return encode(img);
        }
        tile.encode(img, scale, self.cfg.latent_channels, encode)
    }

    fn encode_tile_moments(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let mut cur_h = img.height as usize;
        let mut cur_w = img.width as usize;
        let input_rgb = rgba_to_rgb_chw_f32(img);
        let mut x = Rc::new(GpuBuffer::from_f32(&input_rgb)?);
        let mut area = cur_h * cur_w;
        let mut largest = 0;
        for &channels in &self.cfg.block_out_channels {
            largest = largest.max(channels * area);
            area /= 4;
        }
        if self.cfg.mid_block_add_attention {
            largest = largest.max(12 * self.cfg.block_out_channels.last().unwrap() * area);
        }
        self.scratch.borrow_mut().reserve_tile([largest; 3])?;
        let mut ch = self.cfg.in_channels;

        let first_ch = self.cfg.block_out_channels[0];
        x = self.conv2d(
            ops,
            linear,
            stream,
            &x,
            "encoder.conv_in",
            ch,
            first_ch,
            cur_h,
            cur_w,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;
        ch = first_ch;

        let num_stages = self.cfg.block_out_channels.len();
        for (stage, &out_ch) in self.cfg.block_out_channels.iter().enumerate() {
            for r in 0..self.cfg.layers_per_block {
                let prefix = format!("encoder.down_blocks.{stage}.resnets.{r}");
                let in_c = if r == 0 { ch } else { out_ch };
                x = self.resblock(ops, linear, stream, &x, &prefix, in_c, out_ch, cur_h, cur_w)?;
            }
            ch = out_ch;
            if stage + 1 < num_stages {
                let nh = cur_h / 2;
                let nw = cur_w / 2;
                let ds = format!("encoder.down_blocks.{stage}.downsamplers.0.conv");
                x = self.conv2d(
                    ops, linear, stream, &x, &ds, ch, ch, cur_h, cur_w, nh, nw, 3, 2, 0,
                )?;
                cur_h = nh;
                cur_w = nw;
            }
        }

        x = self.resblock(
            ops,
            linear,
            stream,
            &x,
            "encoder.mid_block.resnets.0",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;
        if self.cfg.mid_block_add_attention {
            x = self.mid_attention(
                ops,
                linear,
                stream,
                &x,
                "encoder.mid_block.attentions.0",
                ch,
                cur_h,
                cur_w,
            )?;
        }
        x = self.resblock(
            ops,
            linear,
            stream,
            &x,
            "encoder.mid_block.resnets.1",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;

        x = self.groupnorm(
            ops,
            stream,
            &x,
            "encoder.conv_norm_out",
            ch,
            cur_h,
            cur_w,
            true,
        )?;
        let z2 = self.cfg.latent_channels * 2;
        x = self.conv2d(
            ops,
            linear,
            stream,
            &x,
            "encoder.conv_out",
            ch,
            z2,
            cur_h,
            cur_w,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;
        if self.cfg.use_quant_conv {
            x = self.conv2d(
                ops,
                linear,
                stream,
                &x,
                "quant_conv",
                z2,
                z2,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                0,
            )?;
        }
        stream.synchronize()?;
        self.scratch.borrow_mut().retired.clear();
        let mean = x.read_f32(self.cfg.latent_channels * cur_h * cur_w)?;
        Ok((mean, cur_h, cur_w))
    }

    /// Decodes raw `[latent_channels, lat_h, lat_w]` F32 latents (after caller-applied
    /// unpatching and denormalization) into an RGBA8 image (`lat_w*8 x lat_h*8`).
    /// Used by `Ideogram-4.6-dev`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_raw_32ch(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        z_32ch: &[f32],
        lat_h: usize,
        lat_w: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageBuffer> {
        check_cancelled(cancel)?;
        self.prepare_weights(
            "decoder.",
            self.cfg.use_post_quant_conv.then_some("post_quant_conv"),
        )?;
        let scale = self.cfg.vae_scale_factor();
        let tile = self.tile_size(scale);
        let decode = |z: &[f32], h, w| self.decode_tile_raw_32ch(ops, linear, stream, z, h, w);
        if tile.fits(lat_h, lat_w) {
            check_cancelled(cancel)?;
            let (pixels, w, h) = decode(z_32ch, lat_h, lat_w)?;
            return rgb_chw_f32_to_rgba(&pixels, w, h);
        }
        let pixels = tile.decode(
            z_32ch,
            lat_h,
            lat_w,
            scale,
            self.cfg.latent_channels,
            3,
            cancel,
            decode,
        )?;
        rgb_chw_f32_to_rgba(&pixels, lat_w * scale, lat_h * scale)
    }

    fn decode_tile_raw_32ch(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        z_32ch: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let mut cur_h = lat_h;
        let mut cur_w = lat_w;
        let mut ch = self.cfg.latent_channels;
        let mut x = Rc::new(GpuBuffer::from_f32(z_32ch)?);

        let rev_channels: Vec<usize> = self.cfg.block_out_channels.iter().copied().rev().collect();
        let top_ch = rev_channels[0];
        let mut area = lat_h * lat_w;
        let mut large = (if self.cfg.mid_block_add_attention {
            3
        } else {
            1
        }) * top_ch
            * area;
        let mut small = top_ch * area;
        for (stage, &channels) in rev_channels.iter().enumerate() {
            small = small.max(channels * area);
            if stage + 1 < rev_channels.len() {
                area *= 4;
                large = large.max(channels * area);
            }
        }
        self.scratch
            .borrow_mut()
            .reserve_tile([large, large, small])?;

        if self.cfg.use_post_quant_conv {
            x = self.conv2d(
                ops,
                linear,
                stream,
                &x,
                "post_quant_conv",
                ch,
                ch,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                0,
            )?;
        }

        x = self.conv2d(
            ops,
            linear,
            stream,
            &x,
            "decoder.conv_in",
            ch,
            top_ch,
            cur_h,
            cur_w,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;
        ch = top_ch;

        x = self.resblock(
            ops,
            linear,
            stream,
            &x,
            "decoder.mid_block.resnets.0",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;
        if self.cfg.mid_block_add_attention {
            x = self.mid_attention(
                ops,
                linear,
                stream,
                &x,
                "decoder.mid_block.attentions.0",
                ch,
                cur_h,
                cur_w,
            )?;
        }
        x = self.resblock(
            ops,
            linear,
            stream,
            &x,
            "decoder.mid_block.resnets.1",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;

        let num_stages = rev_channels.len();
        let resnets_per_up = self.cfg.layers_per_block + 1;
        for (stage, &out_ch) in rev_channels.iter().enumerate() {
            for r in 0..resnets_per_up {
                let prefix = format!("decoder.up_blocks.{stage}.resnets.{r}");
                let in_c = if r == 0 { ch } else { out_ch };
                x = self.resblock(ops, linear, stream, &x, &prefix, in_c, out_ch, cur_h, cur_w)?;
            }
            ch = out_ch;
            if stage + 1 < num_stages {
                let nh = cur_h * 2;
                let nw = cur_w * 2;
                let up = self.scratch.borrow_mut().activation(ch * nh * nw * 4)?;
                unsafe {
                    ops.upsample_nearest_3d_f32(
                        stream,
                        x.ptr(),
                        up.ptr(),
                        ch as u32,
                        1,
                        cur_h as u32,
                        cur_w as u32,
                        1,
                        2,
                        2,
                    )?;
                }
                drop(x);
                cur_h = nh;
                cur_w = nw;
                let us = format!("decoder.up_blocks.{stage}.upsamplers.0.conv");
                x = self.conv2d(
                    ops, linear, stream, &up, &us, ch, ch, cur_h, cur_w, cur_h, cur_w, 3, 1, 1,
                )?;
            }
        }

        x = self.groupnorm(
            ops,
            stream,
            &x,
            "decoder.conv_norm_out",
            ch,
            cur_h,
            cur_w,
            true,
        )?;
        x = self.conv2d(
            ops,
            linear,
            stream,
            &x,
            "decoder.conv_out",
            ch,
            self.cfg.out_channels,
            cur_h,
            cur_w,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;

        stream.synchronize()?;
        self.scratch.borrow_mut().retired.clear();
        let rgb_chw = x.read_f32(self.cfg.out_channels * cur_h * cur_w)?;
        Ok((rgb_chw, cur_w, cur_h))
    }

    /// Decodes BN-normalized packed `[128, lh, lw]` F32 latents into an RGBA8 image
    /// (`lw*16 x lh*16`, opaque alpha = 255).
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        packed_latents: &[f32],
        lh: usize,
        lw: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageBuffer> {
        check_cancelled(cancel)?;
        self.prepare_weights(
            "decoder.",
            self.cfg.use_post_quant_conv.then_some("post_quant_conv"),
        )?;
        let scale = self.cfg.total_scale_factor();
        let tile = self.tile_size(scale);
        let decode = |z: &[f32], h, w| self.decode_tile(ops, linear, stream, z, h, w);
        if tile.fits(lh, lw) {
            check_cancelled(cancel)?;
            let (pixels, w, h) = decode(packed_latents, lh, lw)?;
            return rgb_chw_f32_to_rgba(&pixels, w, h);
        }
        let pixels = tile.decode(
            packed_latents,
            lh,
            lw,
            scale,
            self.cfg.patch_channels(),
            3,
            cancel,
            decode,
        )?;
        rgb_chw_f32_to_rgba(&pixels, lw * scale, lh * scale)
    }

    fn tile_size(&self, scale: usize) -> TileSize {
        let side = self
            .tile_pixels
            .map_or(64, |pixels| (pixels / self.cfg.total_scale_factor()).max(1))
            * (self.cfg.total_scale_factor() / scale);
        TileSize {
            side,
            overlap: (8 * self.cfg.total_scale_factor() / scale).min(side - 1),
        }
    }

    fn decode_tile(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        packed_latents: &[f32],
        lh: usize,
        lw: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let patch_ch = self.cfg.patch_channels();
        let spatial = lh * lw;
        let mut denorm = vec![0.0f32; patch_ch * spatial];
        for c in 0..patch_ch {
            let mean = self.bn_mean[c];
            let std = self.bn_std[c];
            for s in 0..spatial {
                denorm[c * spatial + s] = packed_latents[c * spatial + s] * std + mean;
            }
        }

        let unpacked = unpatchify_latents(&denorm, self.cfg.latent_channels, lh, lw);
        self.decode_tile_raw_32ch(ops, linear, stream, &unpacked, lh * 2, lw * 2)
    }

    #[allow(clippy::too_many_arguments)]
    fn resblock(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        in_ch: usize,
        out_ch: usize,
        h: usize,
        w: usize,
    ) -> Result<Rc<GpuBuffer>> {
        let mut h_buf = self.groupnorm(
            ops,
            stream,
            x,
            &format!("{prefix}.norm1"),
            in_ch,
            h,
            w,
            true,
        )?;
        h_buf = self.conv2d(
            ops,
            linear,
            stream,
            &h_buf,
            &format!("{prefix}.conv1"),
            in_ch,
            out_ch,
            h,
            w,
            h,
            w,
            3,
            1,
            1,
        )?;
        h_buf = self.groupnorm(
            ops,
            stream,
            &h_buf,
            &format!("{prefix}.norm2"),
            out_ch,
            h,
            w,
            true,
        )?;
        h_buf = self.conv2d(
            ops,
            linear,
            stream,
            &h_buf,
            &format!("{prefix}.conv2"),
            out_ch,
            out_ch,
            h,
            w,
            h,
            w,
            3,
            1,
            1,
        )?;

        let sc_prefix = format!("{prefix}.conv_shortcut");
        let skip_owned;
        let skip_ptr =
            if in_ch != out_ch || self.weights.index.contains(&format!("{sc_prefix}.weight")) {
                skip_owned = self.conv2d(
                    ops, linear, stream, x, &sc_prefix, in_ch, out_ch, h, w, h, w, 1, 1, 0,
                )?;
                skip_owned.ptr()
            } else {
                x.ptr()
            };

        unsafe {
            ops.add_f32(
                stream,
                h_buf.ptr(),
                skip_ptr,
                h_buf.ptr(),
                (out_ch * h * w) as u64,
            )?;
        }
        Ok(h_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn mid_attention(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        ch: usize,
        h: usize,
        w: usize,
    ) -> Result<Rc<GpuBuffer>> {
        let hw = h * w;
        let norm = self.groupnorm(
            ops,
            stream,
            x,
            &format!("{prefix}.group_norm"),
            ch,
            h,
            w,
            false,
        )?;

        let qkv = self.scratch.borrow_mut().activation(3 * ch * hw * 4)?;
        let plane_bytes = ch * hw * 4;
        for (index, projection) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
            self.conv2d_into(
                ops,
                linear,
                stream,
                norm.ptr(),
                qkv.ptr().offset(index * plane_bytes),
                &format!("{prefix}.{projection}"),
                ch,
                ch,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
            )?;
        }

        drop(norm);
        let attn_out = self.scratch.borrow_mut().activation(ch * hw * 4)?;
        if ch % 8 == 0 && hw % 8 == 0 && hw >= 64 {
            spatial_attention_bf16(
                ops,
                linear,
                stream,
                qkv.ptr(),
                attn_out.ptr(),
                ch,
                hw,
                hw.min(1024),
                |packed, scores| self.scratch.borrow_mut().ensure_col_and_y(packed, scores),
            )?;
        } else {
            unsafe {
                ops.spatial_attn_f32(stream, qkv.ptr(), attn_out.ptr(), ch as u32, hw as u32)?;
            }
        }

        drop(qkv);
        let proj = self.conv2d(
            ops,
            linear,
            stream,
            &attn_out,
            &format!("{prefix}.to_out.0"),
            ch,
            ch,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
        )?;
        unsafe {
            ops.add_f32(stream, proj.ptr(), x.ptr(), proj.ptr(), (ch * hw) as u64)?;
        }
        Ok(proj)
    }

    #[allow(clippy::too_many_arguments)]
    fn groupnorm(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        ch: usize,
        h: usize,
        w: usize,
        apply_silu: bool,
    ) -> Result<Rc<GpuBuffer>> {
        let weight = self.weights.f32(&format!("{prefix}.weight"), ch)?;
        let bias = self.weights.f32(&format!("{prefix}.bias"), ch)?;
        let out = self.scratch.borrow_mut().activation(ch * h * w * 4)?;
        let args = GroupNorm3dArgs {
            x: x.ptr(),
            weight: Some(weight.ptr()),
            bias: Some(bias.ptr()),
            out: out.ptr(),
            c: ch as u32,
            t: 1,
            h: h as u32,
            w: w as u32,
            groups: self.cfg.norm_num_groups as u32,
            eps: VAE_GN_EPS,
            t_isolated: false,
            apply_silu,
        };
        if h * w >= 4096 {
            let bytes = KernelOps::spatial_groupnorm_scratch_bytes(&args);
            let (scratch, _) = self.scratch.borrow_mut().ensure_col_and_y(bytes, 0)?;
            unsafe { ops.spatial_groupnorm_f32(stream, &args, scratch)? };
        } else {
            unsafe { ops.groupnorm_3d_f32(stream, &args)? };
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        hin: usize,
        win: usize,
        hout: usize,
        wout: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<Rc<GpuBuffer>> {
        let out = self
            .scratch
            .borrow_mut()
            .activation(cout * hout * wout * 4)?;
        self.conv2d_into(
            ops,
            linear,
            stream,
            x.ptr(),
            out.ptr(),
            prefix,
            cin,
            cout,
            hin,
            win,
            hout,
            wout,
            k,
            stride,
            pad,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_into(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x_ptr: DevicePtr,
        out_ptr: DevicePtr,
        prefix: &str,
        cin: usize,
        cout: usize,
        hin: usize,
        win: usize,
        hout: usize,
        wout: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        Conv2d {
            channels: [cin, cout],
            input: [hin, win],
            output: [hout, wout],
            kernel: k,
            stride,
            padding: pad,
        }
        .run(
            ops,
            linear,
            stream,
            &self.weights,
            prefix,
            x_ptr,
            out_ptr,
            Some(|col, y| self.scratch.borrow_mut().ensure_col_and_y(col, y)),
        )
    }
}

/// Matches `Flux2KleinPipeline._patchify_latents`:
/// `[C, H, W] -> view(C, H/2, 2, W/2, 2).permute(0, 2, 4, 1, 3).reshape(C*4, H/2, W/2)`.
fn patchify_latents(z: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let ph = h / 2;
    let pw = w / 2;
    let mut out = vec![0.0f32; (c * 4) * ph * pw];
    for ch in 0..c {
        for y in 0..ph {
            for x in 0..pw {
                for py in 0..2 {
                    for px in 0..2 {
                        let dst_c = (ch * 2 + py) * 2 + px;
                        let src_val = z[(ch * h + (y * 2 + py)) * w + (x * 2 + px)];
                        out[(dst_c * ph + y) * pw + x] = src_val;
                    }
                }
            }
        }
    }
    out
}

/// Matches `Flux2KleinPipeline._unpatchify_latents`:
/// `[C*4, ph, pw] -> [C, ph*2, pw*2]`.
fn unpatchify_latents(packed: &[f32], c: usize, ph: usize, pw: usize) -> Vec<f32> {
    let h = ph * 2;
    let w = pw * 2;
    let mut out = vec![0.0f32; c * h * w];
    for ch in 0..c {
        for y in 0..ph {
            for x in 0..pw {
                for py in 0..2 {
                    for px in 0..2 {
                        let src_c = (ch * 2 + py) * 2 + px;
                        let val = packed[(src_c * ph + y) * pw + x];
                        out[(ch * h + (y * 2 + py)) * w + (x * 2 + px)] = val;
                    }
                }
            }
        }
    }
    out
}

fn rgba_to_rgb_chw_f32(img: &ImageBuffer) -> Vec<f32> {
    let hw = (img.width as usize) * (img.height as usize);
    let mut out = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        let base = i * 4;
        for c in 0..3 {
            out[c * hw + i] = (img.rgba[base + c] as f32) / 127.5 - 1.0;
        }
    }
    out
}

fn rgb_chw_f32_to_rgba(chw: &[f32], w: usize, h: usize) -> Result<ImageBuffer> {
    let hw = w * h;
    let mut rgba = vec![255u8; hw * 4];
    for i in 0..hw {
        let base = i * 4;
        for c in 0..3 {
            let v = ((chw[c * hw + i].clamp(-1.0, 1.0) + 1.0) * 127.5).round();
            rgba[base + c] = v.clamp(0.0, 255.0) as u8;
        }
    }
    ImageBuffer::new(w as u32, h as u32, rgba)
}
