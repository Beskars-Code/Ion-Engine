//! `AutoencoderKLFlux2` (RGB 3-channel, 32-channel VAE latents with 2x2 patchify
//! to 128 channels and BatchNorm running mean/var normalization).
//!
//! Runs both encoding (multi-reference editing inputs) and decoding (128-ch packed
//! latents -> RGBA8 pixels) on GPU with Tensor-Core `im2col` Conv2d and feathered
//! spatial tiling for 2K/4K outputs inside 16 GB VRAM.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{Conv3dArgs, GroupNorm3dArgs};
use ion_model::{Dtype, Flux2VaeConfig, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::{GpuBuffer, bf16_bytes_to_f32, f32_to_bf16_bytes, fp16_bytes_to_f32};
use crate::media::{ImageBuffer, check_cancelled};

const VAE_GN_EPS: f32 = 1e-6;
/// Packed-latent tile size in `H/16` units (`64 -> 1024x1024` pixels).
const VAE_TILE_PACKED: usize = 64;
/// Overlap border in `H/16` units (`8 -> 128` pixels linear feathering).
const VAE_TILE_OVERLAP: usize = 8;

#[derive(Default)]
struct VaeScratch {
    col_buf: Option<GpuBuffer>,
    y_buf: Option<GpuBuffer>,
}

impl VaeScratch {
    fn ensure_col_and_y(
        &mut self,
        col_bytes: usize,
        y_bytes: usize,
        stream: &Stream,
    ) -> Result<(DevicePtr, DevicePtr)> {
        let grow_col = self.col_buf.as_ref().is_none_or(|b| b.bytes() < col_bytes);
        let grow_y = self.y_buf.as_ref().is_none_or(|b| b.bytes() < y_bytes);
        if (grow_col && self.col_buf.is_some()) || (grow_y && self.y_buf.is_some()) {
            stream.synchronize()?;
        }
        if grow_col {
            self.col_buf = Some(GpuBuffer::alloc(col_bytes)?);
        }
        if grow_y {
            self.y_buf = Some(GpuBuffer::alloc(y_bytes)?);
        }
        Ok((
            self.col_buf.as_ref().unwrap().ptr(),
            self.y_buf.as_ref().unwrap().ptr(),
        ))
    }
}

/// GPU-accelerated RGB encoder/decoder for `FLUX.2` / `FLUX.2-klein`.
pub struct Flux2Vae {
    cfg: Flux2VaeConfig,
    weights: WeightIndex,
    bn_mean: Vec<f32>,
    bn_std: Vec<f32>,
    f32_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
    bf16_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
    scratch: RefCell<VaeScratch>,
}

impl Flux2Vae {
    pub fn open(cfg: Flux2VaeConfig, weight_paths: &[PathBuf]) -> Result<Self> {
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
        let weights = WeightIndex::open_files(weight_paths)?;
        let patch_ch = cfg.patch_channels();
        let (bn_mean, bn_std) =
            if weights.contains("bn.running_mean") && weights.contains("bn.running_var") {
                let mean = read_host_f32_vec(&weights, "bn.running_mean", patch_ch)?;
                let var = read_host_f32_vec(&weights, "bn.running_var", patch_ch)?;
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
            weights,
            bn_mean,
            bn_std,
            f32_cache: RefCell::new(HashMap::new()),
            bf16_cache: RefCell::new(HashMap::new()),
            scratch: RefCell::new(VaeScratch::default()),
        })
    }

    pub fn config(&self) -> &Flux2VaeConfig {
        &self.cfg
    }

    fn get_f32_tensor(&self, key: &str, expected_elems: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buf) = self.f32_cache.borrow().get(key) {
            return Ok(Rc::clone(buf));
        }
        let vals = read_host_f32_vec(&self.weights, key, expected_elems)?;
        let buf = Rc::new(GpuBuffer::from_f32(&vals)?);
        self.f32_cache
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&buf));
        Ok(buf)
    }

    fn get_optional_f32_tensor(
        &self,
        key: &str,
        expected_elems: usize,
    ) -> Result<Option<Rc<GpuBuffer>>> {
        if !self.weights.contains(key) {
            return Ok(None);
        }
        Ok(Some(self.get_f32_tensor(key, expected_elems)?))
    }

    fn get_bf16_tensor(&self, key: &str, expected_elems: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buf) = self.bf16_cache.borrow().get(key) {
            return Ok(Rc::clone(buf));
        }
        let (info, bytes) = self
            .weights
            .tensor(key)
            .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
        let count: usize = info.shape.iter().map(|&d| d as usize).product();
        if count != expected_elems {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("expected {expected_elems} elements, got {count}"),
            });
        }
        let bf16 = match info.dtype {
            Dtype::Bf16 => bytes.to_vec(),
            Dtype::F16 => f32_to_bf16_bytes(&fp16_bytes_to_f32(bytes)),
            Dtype::F32 => {
                let vals: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                f32_to_bf16_bytes(&vals)
            }
            ref other => {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("unsupported VAE tensor dtype {other:?}"),
                });
            }
        };
        let buf = Rc::new(GpuBuffer::from_bytes(&bf16)?);
        self.bf16_cache
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&buf));
        Ok(buf)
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
        let scale = self.cfg.total_scale_factor();
        let lh = (img.height as usize) / scale;
        let lw = (img.width as usize) / scale;
        if lh <= VAE_TILE_PACKED && lw <= VAE_TILE_PACKED {
            return self.encode_tile(ops, linear, stream, img);
        }
        self.encode_tiled(ops, linear, stream, img)
    }

    fn encode_tiled(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        let scale = self.cfg.total_scale_factor();
        let full_w = img.width as usize;
        let lh = (img.height as usize) / scale;
        let lw = full_w / scale;
        let patch_ch = self.cfg.patch_channels();
        let stride = VAE_TILE_PACKED - VAE_TILE_OVERLAP;
        let ys = tile_spans(lh, VAE_TILE_PACKED, stride);
        let xs = tile_spans(lw, VAE_TILE_PACKED, stride);

        let mut accum_lat = vec![0.0f32; patch_ch * lh * lw];
        let mut accum_w = vec![0.0f32; lh * lw];

        for &(y0, y1) in &ys {
            let th = y1 - y0;
            let wy = feather_weights_1d(th, VAE_TILE_OVERLAP, y0 > 0, y1 < lh);
            let py0 = y0 * scale;
            let tile_h_px = th * scale;
            for &(x0, x1) in &xs {
                let tw = x1 - x0;
                let wx = feather_weights_1d(tw, VAE_TILE_OVERLAP, x0 > 0, x1 < lw);
                let px0 = x0 * scale;
                let tile_w_px = tw * scale;

                let mut tile_rgba = vec![0u8; tile_h_px * tile_w_px * 4];
                for dy in 0..tile_h_px {
                    let src_off = ((py0 + dy) * full_w + px0) * 4;
                    let dst_off = dy * tile_w_px * 4;
                    tile_rgba[dst_off..dst_off + tile_w_px * 4]
                        .copy_from_slice(&img.rgba[src_off..src_off + tile_w_px * 4]);
                }
                let tile_img = ImageBuffer::new(tile_w_px as u32, tile_h_px as u32, tile_rgba)?;
                let tile_lat = self.encode_tile(ops, linear, stream, &tile_img)?;

                for (dy, &fy) in wy.iter().enumerate() {
                    let gy = y0 + dy;
                    for (dx, &fx) in wx.iter().enumerate() {
                        let gx = x0 + dx;
                        let w = fy * fx;
                        let g_idx = gy * lw + gx;
                        let t_idx = dy * tw + dx;
                        accum_w[g_idx] += w;
                        for c in 0..patch_ch {
                            accum_lat[c * lh * lw + g_idx] += tile_lat[c * th * tw + t_idx] * w;
                        }
                    }
                }
            }
        }

        let spatial = lh * lw;
        for (p, &w_sum) in accum_w.iter().enumerate() {
            let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
            for c in 0..patch_ch {
                accum_lat[c * spatial + p] *= inv;
            }
        }
        Ok(accum_lat)
    }

    fn encode_tile(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        let mut cur_h = img.height as usize;
        let mut cur_w = img.width as usize;
        let input_rgb = rgba_to_rgb_chw_f32(img);
        let mut x = GpuBuffer::from_f32(&input_rgb)?;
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
                // `pad = 0` in `im2col_2d_f32_to_bf16` zero-pads out-of-bounds right/bottom pixels,
                // matching Diffusers `F.pad(x, (0, 1, 0, 1))` + `Conv2d(k=3, stride=2, padding=0)`.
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
        let moments = x.read_f32(z2 * cur_h * cur_w)?;
        // Take first `latent_channels` (mean), patchify 2x2 -> `[128, H/16, W/16]`, normalize with BN.
        let z_mean = &moments[..self.cfg.latent_channels * cur_h * cur_w];
        let mut packed = patchify_latents(z_mean, self.cfg.latent_channels, cur_h, cur_w);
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
        let scale = self.cfg.vae_scale_factor();
        let lat_h = (img.height as usize) / scale;
        let lat_w = (img.width as usize) / scale;
        let tile_lat = VAE_TILE_PACKED * 2; // 128 -> 1024px
        let ov_lat = VAE_TILE_OVERLAP * 2; // 16 -> 128px
        if lat_h <= tile_lat && lat_w <= tile_lat {
            return self.encode_tile_raw_32ch(ops, linear, stream, img);
        }
        let full_w = img.width as usize;
        let z_ch = self.cfg.latent_channels;
        let stride = tile_lat - ov_lat;
        let ys = tile_spans(lat_h, tile_lat, stride);
        let xs = tile_spans(lat_w, tile_lat, stride);
        let mut accum_lat = vec![0.0f32; z_ch * lat_h * lat_w];
        let mut accum_w = vec![0.0f32; lat_h * lat_w];

        for &(y0, y1) in &ys {
            let th = y1 - y0;
            let wy = feather_weights_1d(th, ov_lat, y0 > 0, y1 < lat_h);
            let py0 = y0 * scale;
            let tile_h_px = th * scale;
            for &(x0, x1) in &xs {
                let tw = x1 - x0;
                let wx = feather_weights_1d(tw, ov_lat, x0 > 0, x1 < lat_w);
                let px0 = x0 * scale;
                let tile_w_px = tw * scale;
                let mut tile_rgba = vec![0u8; tile_h_px * tile_w_px * 4];
                for dy in 0..tile_h_px {
                    let src_off = ((py0 + dy) * full_w + px0) * 4;
                    let dst_off = dy * tile_w_px * 4;
                    tile_rgba[dst_off..dst_off + tile_w_px * 4]
                        .copy_from_slice(&img.rgba[src_off..src_off + tile_w_px * 4]);
                }
                let tile_img = ImageBuffer::new(tile_w_px as u32, tile_h_px as u32, tile_rgba)?;
                let tile_lat_z = self.encode_tile_raw_32ch(ops, linear, stream, &tile_img)?;
                for (dy, &fy) in wy.iter().enumerate() {
                    let gy = y0 + dy;
                    for (dx, &fx) in wx.iter().enumerate() {
                        let gx = x0 + dx;
                        let w = fy * fx;
                        let g_idx = gy * lat_w + gx;
                        let t_idx = dy * tw + dx;
                        accum_w[g_idx] += w;
                        for c in 0..z_ch {
                            accum_lat[c * lat_h * lat_w + g_idx] +=
                                tile_lat_z[c * th * tw + t_idx] * w;
                        }
                    }
                }
            }
        }
        let spatial = lat_h * lat_w;
        for (p, &w_sum) in accum_w.iter().enumerate() {
            let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
            for c in 0..z_ch {
                accum_lat[c * spatial + p] *= inv;
            }
        }
        Ok(accum_lat)
    }

    fn encode_tile_raw_32ch(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        let mut cur_h = img.height as usize;
        let mut cur_w = img.width as usize;
        let input_rgb = rgba_to_rgb_chw_f32(img);
        let mut x = GpuBuffer::from_f32(&input_rgb)?;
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
        let moments = x.read_f32(z2 * cur_h * cur_w)?;
        Ok(moments[..self.cfg.latent_channels * cur_h * cur_w].to_vec())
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
        let tile_lat = VAE_TILE_PACKED * 2; // 128 -> 1024px
        let ov_lat = VAE_TILE_OVERLAP * 2; // 16 -> 128px
        if lat_h <= tile_lat && lat_w <= tile_lat {
            check_cancelled(cancel)?;
            return self.decode_tile_raw_32ch(ops, linear, stream, z_32ch, lat_h, lat_w);
        }
        let scale = self.cfg.vae_scale_factor();
        let out_h = lat_h * scale;
        let out_w = lat_w * scale;
        let stride = tile_lat - ov_lat;
        let overlap_px = ov_lat * scale;
        let ys = tile_spans(lat_h, tile_lat, stride);
        let xs = tile_spans(lat_w, tile_lat, stride);

        let mut accum_rgba = vec![0.0f32; out_h * out_w * 4];
        let mut accum_w = vec![0.0f32; out_h * out_w];

        for &(y0, y1) in &ys {
            let th = y1 - y0;
            let tile_h_px = th * scale;
            let wy = feather_weights_1d(tile_h_px, overlap_px, y0 > 0, y1 < lat_h);
            for &(x0, x1) in &xs {
                check_cancelled(cancel)?;
                let tw = x1 - x0;
                let tile_w_px = tw * scale;
                let wx = feather_weights_1d(tile_w_px, overlap_px, x0 > 0, x1 < lat_w);

                let tile_z = slice_latent_tile(
                    z_32ch,
                    self.cfg.latent_channels,
                    lat_h,
                    lat_w,
                    y0,
                    y1,
                    x0,
                    x1,
                );
                let tile_img = self.decode_tile_raw_32ch(ops, linear, stream, &tile_z, th, tw)?;
                let py0 = y0 * scale;
                let px0 = x0 * scale;
                for (dy, &fy) in wy.iter().enumerate() {
                    let gy = py0 + dy;
                    for (dx, &fx) in wx.iter().enumerate() {
                        let gx = px0 + dx;
                        let w = fy * fx;
                        let src = (dy * tile_w_px + dx) * 4;
                        let dst_px = gy * out_w + gx;
                        let dst = dst_px * 4;
                        accum_w[dst_px] += w;
                        for c in 0..3 {
                            accum_rgba[dst + c] += (tile_img.rgba[src + c] as f32) * w;
                        }
                    }
                }
            }
        }
        let mut rgba = vec![255u8; out_h * out_w * 4];
        for (p, &w_sum) in accum_w.iter().enumerate() {
            let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
            let base = p * 4;
            for c in 0..3 {
                rgba[base + c] = (accum_rgba[base + c] * inv).round().clamp(0.0, 255.0) as u8;
            }
        }
        ImageBuffer::new(out_w as u32, out_h as u32, rgba)
    }

    fn decode_tile_raw_32ch(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        z_32ch: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<ImageBuffer> {
        let mut cur_h = lat_h;
        let mut cur_w = lat_w;
        let mut ch = self.cfg.latent_channels;
        let mut x = GpuBuffer::from_f32(z_32ch)?;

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

        let rev_channels: Vec<usize> = self.cfg.block_out_channels.iter().copied().rev().collect();
        let top_ch = rev_channels[0];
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
                let up = GpuBuffer::alloc(ch * nh * nw * 4)?;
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
                stream.synchronize()?;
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
        let rgb_chw = x.read_f32(self.cfg.out_channels * cur_h * cur_w)?;
        rgb_chw_f32_to_rgba(&rgb_chw, cur_w, cur_h)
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
        if lh <= VAE_TILE_PACKED && lw <= VAE_TILE_PACKED {
            check_cancelled(cancel)?;
            return self.decode_tile(ops, linear, stream, packed_latents, lh, lw);
        }
        self.decode_tiled(ops, linear, stream, packed_latents, lh, lw, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tiled(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        packed_latents: &[f32],
        lh: usize,
        lw: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageBuffer> {
        let scale = self.cfg.total_scale_factor();
        let out_h = lh * scale;
        let out_w = lw * scale;
        let stride = VAE_TILE_PACKED - VAE_TILE_OVERLAP;
        let overlap_px = VAE_TILE_OVERLAP * scale;
        let ys = tile_spans(lh, VAE_TILE_PACKED, stride);
        let xs = tile_spans(lw, VAE_TILE_PACKED, stride);

        let mut accum_rgba = vec![0.0f32; out_h * out_w * 4];
        let mut accum_w = vec![0.0f32; out_h * out_w];

        for &(y0, y1) in &ys {
            let th = y1 - y0;
            let tile_h_px = th * scale;
            let wy = feather_weights_1d(tile_h_px, overlap_px, y0 > 0, y1 < lh);
            for &(x0, x1) in &xs {
                check_cancelled(cancel)?;
                let tw = x1 - x0;
                let tile_w_px = tw * scale;
                let wx = feather_weights_1d(tile_w_px, overlap_px, x0 > 0, x1 < lw);

                let tile_lat = slice_latent_tile(
                    packed_latents,
                    self.cfg.patch_channels(),
                    lh,
                    lw,
                    y0,
                    y1,
                    x0,
                    x1,
                );
                let tile_img = self.decode_tile(ops, linear, stream, &tile_lat, th, tw)?;
                let py0 = y0 * scale;
                let px0 = x0 * scale;

                for (dy, &fy) in wy.iter().enumerate() {
                    let gy = py0 + dy;
                    for (dx, &fx) in wx.iter().enumerate() {
                        let gx = px0 + dx;
                        let w = fy * fx;
                        let src = (dy * tile_w_px + dx) * 4;
                        let dst_px = gy * out_w + gx;
                        let dst = dst_px * 4;
                        accum_w[dst_px] += w;
                        for c in 0..4 {
                            accum_rgba[dst + c] += (tile_img.rgba[src + c] as f32) * w;
                        }
                    }
                }
            }
        }

        let mut rgba = vec![255u8; out_h * out_w * 4];
        for (p, &w_sum) in accum_w.iter().enumerate() {
            let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
            let base = p * 4;
            for c in 0..3 {
                rgba[base + c] = (accum_rgba[base + c] * inv).round().clamp(0.0, 255.0) as u8;
            }
        }
        ImageBuffer::new(out_w as u32, out_h as u32, rgba)
    }

    fn decode_tile(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        packed_latents: &[f32],
        lh: usize,
        lw: usize,
    ) -> Result<ImageBuffer> {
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
        let mut cur_h = lh * 2;
        let mut cur_w = lw * 2;
        let mut ch = self.cfg.latent_channels;
        let mut x = GpuBuffer::from_f32(&unpacked)?;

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

        let rev_channels: Vec<usize> = self.cfg.block_out_channels.iter().copied().rev().collect();
        let top_ch = rev_channels[0];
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
                let up = GpuBuffer::alloc(ch * nh * nw * 4)?;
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
                stream.synchronize()?;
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
        let rgb_chw = x.read_f32(self.cfg.out_channels * cur_h * cur_w)?;
        rgb_chw_f32_to_rgba(&rgb_chw, cur_w, cur_h)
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
    ) -> Result<GpuBuffer> {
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
        let skip_ptr = if in_ch != out_ch || self.weights.contains(&format!("{sc_prefix}.weight")) {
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
        stream.synchronize()?;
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
    ) -> Result<GpuBuffer> {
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

        // Project Q, K, V directly into contiguous `[3 * ch, hw]` F32 for `spatial_attn_f32`.
        let qkv = GpuBuffer::alloc(3 * ch * hw * 4)?;
        let plane_bytes = ch * hw * 4;
        self.conv2d_into(
            ops,
            linear,
            stream,
            norm.ptr(),
            qkv.ptr(),
            &format!("{prefix}.to_q"),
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
        self.conv2d_into(
            ops,
            linear,
            stream,
            norm.ptr(),
            qkv.ptr().offset(plane_bytes),
            &format!("{prefix}.to_k"),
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
        self.conv2d_into(
            ops,
            linear,
            stream,
            norm.ptr(),
            qkv.ptr().offset(2 * plane_bytes),
            &format!("{prefix}.to_v"),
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

        let attn_out = GpuBuffer::alloc(ch * hw * 4)?;
        unsafe {
            ops.spatial_attn_f32(stream, qkv.ptr(), attn_out.ptr(), ch as u32, hw as u32)?;
        }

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
        stream.synchronize()?;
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
    ) -> Result<GpuBuffer> {
        let weight = self.get_f32_tensor(&format!("{prefix}.weight"), ch)?;
        let bias = self.get_f32_tensor(&format!("{prefix}.bias"), ch)?;
        let out = GpuBuffer::alloc(ch * h * w * 4)?;
        unsafe {
            ops.groupnorm_3d_f32(
                stream,
                &GroupNorm3dArgs {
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
                },
            )?;
        }
        stream.synchronize()?;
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
    ) -> Result<GpuBuffer> {
        let out = GpuBuffer::alloc(cout * hout * wout * 4)?;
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
        stream.synchronize()?;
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
        let k_dim = cin * k * k;
        let expected_w = cout * k_dim;
        let bias = self.get_optional_f32_tensor(&format!("{prefix}.bias"), cout)?;
        let out_hw = hout * wout;

        // Tensor-Core im2col + cuBLASLt BF16 GEMM path for all aligned 2D convolutions
        // (including stride-2 asymmetric downsamplers with `pad = 0`).
        if cout >= 8 && cout % 8 == 0 && k_dim % 8 == 0 {
            let wt_bf16 = self.get_bf16_tensor(&format!("{prefix}.weight"), expected_w)?;
            let lin_w = MediaLinearWeight {
                out_features: cout,
                in_features: k_dim,
                data: wt_bf16.ptr(),
                bias_bf16: None,
                bias_f32: bias.as_ref().map(|b| b.ptr()),
                encoding: MediaWeightEncoding::Bf16,
            };
            let max_chunk_bytes = 64usize << 20;
            let pix_chunk = (max_chunk_bytes / (k_dim.max(cout) * 2)).clamp(1, out_hw);
            let (col_ptr, y_ptr) = self.scratch.borrow_mut().ensure_col_and_y(
                pix_chunk * k_dim * 2,
                pix_chunk * cout * 2,
                stream,
            )?;

            let mut pix_off = 0usize;
            while pix_off < out_hw {
                let count = (out_hw - pix_off).min(pix_chunk);
                unsafe {
                    ops.im2col_2d_f32_to_bf16(
                        stream,
                        x_ptr,
                        col_ptr,
                        cin as u32,
                        hin as u32,
                        win as u32,
                        k as u32,
                        stride as u32,
                        pad as u32,
                        wout as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                    linear.forward(ops, stream, &lin_w, col_ptr, y_ptr, count, &[])?;
                    ops.bf16_hwc_to_chw_f32(
                        stream,
                        y_ptr,
                        out_ptr,
                        cout as u32,
                        out_hw as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                }
                pix_off += count;
            }
            return Ok(());
        }

        let wt = self.get_f32_tensor(&format!("{prefix}.weight"), expected_w)?;
        unsafe {
            ops.conv3d_f32(
                stream,
                &Conv3dArgs {
                    x: x_ptr,
                    weight: wt.ptr(),
                    bias: bias.as_ref().map(|b| b.ptr()),
                    out: out_ptr,
                    cin: cin as u32,
                    cout: cout as u32,
                    tin: 1,
                    hin: hin as u32,
                    win: win as u32,
                    tout: 1,
                    hout: hout as u32,
                    wout: wout as u32,
                    kt: 1,
                    kh: k as u32,
                    kw: k as u32,
                    st: 1,
                    sh: stride as u32,
                    sw: stride as u32,
                    pt_left: 0,
                    ph: pad as u32,
                    pw: pad as u32,
                    reflect_spatial: false,
                },
            )?;
        }
        Ok(())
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

fn read_host_f32_vec(weights: &WeightIndex, key: &str, expected_elems: usize) -> Result<Vec<f32>> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let count: usize = info.shape.iter().map(|&d| d as usize).product();
    if count != expected_elems {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("expected {expected_elems} elements, got {count}"),
        });
    }
    let vals = match info.dtype {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Dtype::Bf16 => bf16_bytes_to_f32(bytes),
        Dtype::F16 => fp16_bytes_to_f32(bytes),
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("unsupported VAE tensor dtype {other:?}"),
            });
        }
    };
    Ok(vals)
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

fn tile_spans(total: usize, tile: usize, stride: usize) -> Vec<(usize, usize)> {
    if total <= tile {
        return vec![(0, total)];
    }
    let mut spans = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + tile).min(total);
        spans.push((start, end));
        if end >= total {
            break;
        }
        start = (start + stride).min(total.saturating_sub(tile));
    }
    spans
}

fn feather_weights_1d(len: usize, overlap: usize, fade_left: bool, fade_right: bool) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    let ov = overlap.min(len / 2);
    if fade_left && ov > 0 {
        for (i, slot) in w.iter_mut().enumerate().take(ov) {
            *slot *= (i as f32 + 0.5) / (ov as f32);
        }
    }
    if fade_right && ov > 0 {
        for i in 0..ov {
            w[len - 1 - i] *= (i as f32 + 0.5) / (ov as f32);
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn slice_latent_tile(
    latents: &[f32],
    channels: usize,
    lh: usize,
    lw: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Vec<f32> {
    let th = y1 - y0;
    let tw = x1 - x0;
    let mut tile = vec![0.0f32; channels * th * tw];
    for c in 0..channels {
        for dy in 0..th {
            let src_row = (c * lh + (y0 + dy)) * lw + x0;
            let dst_row = (c * th + dy) * tw;
            tile[dst_row..dst_row + tw].copy_from_slice(&latents[src_row..src_row + tw]);
        }
    }
    tile
}
