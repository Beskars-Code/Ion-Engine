//! `AutoencoderKLQwenImage21` (native RGBA 4-channel, 64 latent channels, 16x spatial).
//!
//! Runs both encoding (input reference images for editing) and decoding (64-ch
//! denoised latents -> RGBA8 pixels) in pure Rust + CUDA using `vision.cu`.

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_kernels::ops::Conv3dArgs;
use ion_model::QwenImage21VaeConfig;

use crate::error::{EngineError, Result};
use crate::media::streaming::GpuBuffer;
use crate::media::tiling::TileSize;
use crate::media::vae_blocks::{Conv2d, spatial_attention_bf16};
use crate::media::vae_weights::VaeWeights;
use crate::media::{ImageBuffer, check_cancelled};

const VAE_RMS_EPS: f32 = 1e-12;
const VAE_TILE_LATENT: usize = 48; // 768x768 px baseline tile (~2.3 GiB)
const VAE_TILE_OVERLAP: usize = 8; // 128 px linear-feathered overlap border

fn pick_decode_tile_latent(free_vram_bytes: u64) -> usize {
    if free_vram_bytes >= 6_000_000_000 {
        80 // 1280x1280 px tiles -> 8 tiles at 4K instead of 24 (~4.4 GiB peak)
    } else if free_vram_bytes >= 4_200_000_000 {
        64 // 1024x1024 px tiles -> 15 tiles at 4K instead of 24 (~3.2 GiB peak)
    } else {
        VAE_TILE_LATENT
    }
}

#[derive(Default)]
struct VaeScratch {
    col_buf: Option<GpuBuffer>,
    y_buf: Option<GpuBuffer>,
    /// Reusable F32 activation slots across tiles (`0..3` ping-pong, `3` stage_in).
    act: [Option<GpuBuffer>; 4],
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

    fn ensure_slot(&mut self, slot: usize, bytes: usize, stream: &Stream) -> Result<DevicePtr> {
        let needs_alloc = self.act[slot].as_ref().is_none_or(|b| b.bytes() < bytes);
        if needs_alloc {
            if self.act[slot].is_some() {
                stream.synchronize()?;
            }
            self.act[slot] = Some(GpuBuffer::alloc(bytes)?);
        }
        Ok(self.act[slot].as_ref().unwrap().ptr())
    }

    fn slot_ptr(&self, slot: usize) -> DevicePtr {
        self.act[slot].as_ref().unwrap().ptr()
    }

    fn write_slot_f32(&mut self, slot: usize, vals: &[f32], stream: &Stream) -> Result<DevicePtr> {
        let bytes = std::mem::size_of_val(vals);
        let _ = self.ensure_slot(slot, bytes, stream)?;
        // SAFETY: `f32` has no padding bytes and aligns cleanly for byte copies.
        let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), bytes) };
        self.act[slot]
            .as_ref()
            .unwrap()
            .write_from_host_on_stream(stream, raw)?;
        Ok(self.slot_ptr(slot))
    }

    fn read_slot_f32(&self, slot: usize, count: usize) -> Result<Vec<f32>> {
        self.act[slot].as_ref().unwrap().read_f32(count)
    }
}

/// GPU-accelerated RGBA encoder/decoder for `Qwen-Image-2.1`.
pub struct QwenImage21Vae {
    cfg: QwenImage21VaeConfig,
    weights: VaeWeights,
    scratch: RefCell<VaeScratch>,
}

impl QwenImage21Vae {
    pub fn open(cfg: QwenImage21VaeConfig, weight_paths: &[std::path::PathBuf]) -> Result<Self> {
        if cfg.dim_mult.is_empty() || !(1..=4).contains(&cfg.in_channels) {
            return Err(EngineError::InvalidMediaRequest(
                "Qwen-Image VAE needs block dimensions and 1 to 4 input channels".into(),
            ));
        }
        let weights = VaeWeights::open(weight_paths)?;
        Ok(Self {
            cfg,
            weights,
            scratch: RefCell::new(VaeScratch::default()),
        })
    }

    pub fn config(&self) -> &QwenImage21VaeConfig {
        &self.cfg
    }

    /// Encodes an RGBA8 image (`W x H`, both divisible by 16) into normalized
    /// `[z_dim, H/16, W/16]` F32 latents (CHW layout, `sample_mode = argmax`).
    ///
    /// Automatically switches to overlap-feathered spatial tiling above `768x768` so
    /// 2K and 4K images encode inside ~1.2 GiB VRAM alongside a resident DiT.
    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        let scale = self.cfg.scale_factor_spatial;
        let tile = TileSize {
            side: VAE_TILE_LATENT,
            overlap: VAE_TILE_OVERLAP,
        };
        if tile.fits(img.height as usize / scale, img.width as usize / scale) {
            return self.encode_tile(ops, linear, stream, img);
        }
        tile.encode(img, scale, self.cfg.z_dim, |image| {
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
        let (h, w) = (img.height as usize, img.width as usize);
        let input_f32 = rgba_to_chw_f32(img, self.cfg.in_channels);
        self.scratch
            .borrow_mut()
            .write_slot_f32(0, &input_f32, stream)?;
        let mut ch = self.cfg.base_dim;
        let mut cur_h = h;
        let mut cur_w = w;
        self.conv2d_slot(
            ops,
            linear,
            stream,
            0,
            1,
            "encoder.conv1",
            self.cfg.in_channels,
            ch,
            h,
            w,
            3,
            1,
            1,
        )?;
        let mut cur = 1;

        let down_stages = self.cfg.dim_mult.len() - 1;
        for (stage, &mult) in self.cfg.dim_mult.iter().enumerate() {
            let out_ch = self.cfg.base_dim * mult;
            let downsample = stage < down_stages;
            let factor_t = if downsample {
                self.temporal_factor(stage)
            } else {
                1
            };
            let factor_s = if downsample { 2 } else { 1 };
            let nh = cur_h / factor_s;
            let nw = cur_w / factor_s;
            let (input, skip) = {
                let mut scratch = self.scratch.borrow_mut();
                let skip = scratch.ensure_slot(3, out_ch * nh * nw * 4, stream)?;
                (scratch.slot_ptr(cur), skip)
            };
            unsafe {
                ops.avg_down_3d_single_frame_f32(
                    stream,
                    input,
                    skip,
                    ch as u32,
                    out_ch as u32,
                    cur_h as u32,
                    cur_w as u32,
                    factor_t,
                    factor_s as u32,
                )?;
            }

            for b in 0..self.cfg.num_res_blocks {
                let p = format!("encoder.downsamples.{stage}.downsamples.{b}");
                let (tmp_a, tmp_b) = [(1, 2), (0, 2), (0, 1)][cur];
                cur = self.resblock_slot(
                    ops, linear, stream, cur, tmp_a, tmp_b, &p, ch, out_ch, cur_h, cur_w,
                )?;
                ch = out_ch;
            }
            if downsample {
                let next = (cur + 1) % 3;
                let rs = format!(
                    "encoder.downsamples.{stage}.downsamples.{}.resample.1",
                    self.cfg.num_res_blocks
                );
                self.conv2d_down_slot(ops, stream, cur, next, &rs, ch, cur_h, cur_w)?;
                cur = next;
            }
            cur_h = nh;
            cur_w = nw;
            let output = self.scratch.borrow().slot_ptr(cur);
            unsafe {
                ops.scale_add_f32(stream, skip, output, 1.0, (ch * nh * nw) as u64)?;
            }
        }

        cur = self.middle(
            ops,
            linear,
            stream,
            cur,
            "encoder.middle",
            ch,
            cur_h,
            cur_w,
            false,
        )?;

        let (norm_slot, out_slot) = [(1, 2), (0, 2), (0, 1)][cur];
        self.rmsnorm_slot(
            ops,
            stream,
            cur,
            norm_slot,
            "encoder.head.0.gamma",
            ch,
            cur_h,
            cur_w,
            true,
        )?;
        let z2 = self.cfg.z_dim * 2;
        self.conv2d_slot(
            ops,
            linear,
            stream,
            norm_slot,
            out_slot,
            "encoder.head.2",
            ch,
            z2,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;
        self.conv2d_slot(
            ops, linear, stream, out_slot, cur, "conv1", z2, z2, cur_h, cur_w, 1, 1, 0,
        )?;

        stream.synchronize()?;
        let moments = self
            .scratch
            .borrow()
            .read_slot_f32(cur, z2 * cur_h * cur_w)?;
        let spatial = cur_h * cur_w;
        let mut latents = vec![0f32; self.cfg.z_dim * spatial];
        for c in 0..self.cfg.z_dim {
            let mean = self.cfg.latents_mean[c];
            let inv_std = 1.0 / self.cfg.latents_std[c];
            for s in 0..spatial {
                latents[c * spatial + s] = (moments[c * spatial + s] - mean) * inv_std;
            }
        }
        Ok(latents)
    }

    /// Decodes normalized `[z_dim, lh, lw]` F32 latents into an RGBA8 image (`lw*16 x lh*16`).
    ///
    /// Automatically adapts tile size (`768`, `1024`, or `1280` px) to available VRAM so 4K
    /// images use 8-15 tiles instead of 24 when headroom allows.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        latents: &[f32],
        lh: usize,
        lw: usize,
        free_vram_bytes: u64,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageBuffer> {
        let tile_latent = pick_decode_tile_latent(free_vram_bytes);
        if lh <= tile_latent && lw <= tile_latent {
            check_cancelled(cancel)?;
            let (pixels, w, h) = self.decode_tile(ops, linear, stream, latents, lh, lw)?;
            return chw_f32_to_rgba(&pixels, self.cfg.out_channels, w as u32, h as u32);
        }
        self.decode_tiled(ops, linear, stream, latents, lh, lw, tile_latent, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tiled(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        latents: &[f32],
        lh: usize,
        lw: usize,
        tile_latent: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageBuffer> {
        let scale = self.cfg.scale_factor_spatial;
        let channels = self.cfg.out_channels.min(4);
        let tile = TileSize {
            side: tile_latent,
            overlap: VAE_TILE_OVERLAP,
        };
        let pixels = tile.decode(
            latents,
            lh,
            lw,
            scale,
            self.cfg.z_dim,
            channels,
            cancel,
            |z, h, w| self.decode_tile(ops, linear, stream, z, h, w),
        )?;
        chw_f32_to_rgba(&pixels, channels, (lw * scale) as u32, (lh * scale) as u32)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tile(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        latents: &[f32],
        lh: usize,
        lw: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let spatial = lh * lw;
        let mut unnorm = vec![0f32; self.cfg.z_dim * spatial];
        for c in 0..self.cfg.z_dim {
            let mean = self.cfg.latents_mean[c];
            let std = self.cfg.latents_std[c];
            for s in 0..spatial {
                unnorm[c * spatial + s] = latents[c * spatial + s] * std + mean;
            }
        }
        let mut cur_h = lh;
        let mut cur_w = lw;
        self.scratch
            .borrow_mut()
            .write_slot_f32(0, &unnorm, stream)?;

        // conv2 (post_quant_conv) + decoder.conv1 (64 -> 1152)
        self.conv2d_slot(
            ops,
            linear,
            stream,
            0,
            1,
            "conv2",
            self.cfg.z_dim,
            self.cfg.z_dim,
            cur_h,
            cur_w,
            1,
            1,
            0,
        )?;
        let mut ch = self.cfg.decoder_base_dim * self.cfg.dim_mult.last().unwrap();
        self.conv2d_slot(
            ops,
            linear,
            stream,
            1,
            0,
            "decoder.conv1",
            self.cfg.z_dim,
            ch,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;

        let mut cur = self.middle(
            ops,
            linear,
            stream,
            0,
            "decoder.middle",
            ch,
            cur_h,
            cur_w,
            true,
        )?;

        // decoder.upsamples.{0..4} (`is_residual = true`: 4 ResBlocks each + 2x nearest
        // upsample + GPU `QwenImage21DupUp3D` outer skip on stages 0..3 with `first_chunk = true`).
        let up_stages = self.cfg.dim_mult.len() - 1;
        for (stage, &mult) in self.cfg.dim_mult.iter().rev().enumerate() {
            let out_ch = self.cfg.decoder_base_dim * mult;
            let up_flag = stage < up_stages;
            let in_ch = ch;
            let in_h = cur_h;
            let in_w = cur_w;
            if up_flag {
                let stage_bytes = in_ch * in_h * in_w * 4;
                let (src_ptr, dst_ptr) = {
                    let mut sc = self.scratch.borrow_mut();
                    let dst = sc.ensure_slot(3, stage_bytes, stream)?;
                    (sc.slot_ptr(cur), dst)
                };
                unsafe {
                    dst_ptr.copy_from_device_async(src_ptr, stage_bytes, stream)?;
                }
                cur = 3;
            }

            for b in 0..=self.cfg.num_res_blocks {
                let p = format!("decoder.upsamples.{stage}.upsamples.{b}");
                let in_c = if b == 0 { ch } else { out_ch };
                let (tmp_a, tmp_b) = match cur {
                    3 => (0, 1),
                    1 => (0, 2),
                    2 => (0, 1),
                    _ => (1, 2),
                };
                cur = self.resblock_slot(
                    ops, linear, stream, cur, tmp_a, tmp_b, &p, in_c, out_ch, cur_h, cur_w,
                )?;
            }
            ch = out_ch;
            if up_flag {
                let nh = cur_h * 2;
                let nw = cur_w * 2;
                let up_bytes = ch * nh * nw * 4;
                // Place largest upsampled buffers in slots 0 and 1 whenever `cur == 2`.
                let (up_slot, out_slot) = match cur {
                    2 => (0, 1),
                    1 => (0, 2),
                    _ => (1, 2),
                };
                let (x_ptr, up_ptr) = {
                    let mut sc = self.scratch.borrow_mut();
                    let up = sc.ensure_slot(up_slot, up_bytes, stream)?;
                    (sc.slot_ptr(cur), up)
                };
                unsafe {
                    ops.upsample_nearest_3d_f32(
                        stream,
                        x_ptr,
                        up_ptr,
                        ch as u32,
                        1,
                        cur_h as u32,
                        cur_w as u32,
                        1,
                        2,
                        2,
                    )?;
                }
                let rs = format!(
                    "decoder.upsamples.{stage}.upsamples.{}.resample.1",
                    self.cfg.num_res_blocks + 1
                );
                self.conv2d_slot(
                    ops, linear, stream, up_slot, out_slot, &rs, ch, ch, nh, nw, 3, 1, 1,
                )?;
                cur_h = nh;
                cur_w = nw;

                // Reuse `up_slot` for GPU `dup_up_3d_first_chunk` skip and add in-place into `out_slot`.
                let factor_t = self.temporal_factor(up_stages - stage - 1);
                let (stage_in_ptr, skip_ptr, out_ptr) = {
                    let sc = self.scratch.borrow();
                    (sc.slot_ptr(3), sc.slot_ptr(up_slot), sc.slot_ptr(out_slot))
                };
                unsafe {
                    ops.dup_up_3d_first_chunk_f32(
                        stream,
                        stage_in_ptr,
                        skip_ptr,
                        in_ch as u32,
                        out_ch as u32,
                        in_h as u32,
                        in_w as u32,
                        factor_t,
                        2,
                    )?;
                    ops.scale_add_f32(
                        stream,
                        skip_ptr,
                        out_ptr,
                        1.0,
                        (out_ch * cur_h * cur_w) as u64,
                    )?;
                }
                cur = out_slot;
            }
        }

        // decoder.head -> RGBA [4, H, W]
        let (norm_slot, out_slot) = match cur {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        self.rmsnorm_slot(
            ops,
            stream,
            cur,
            norm_slot,
            "decoder.head.0.gamma",
            ch,
            cur_h,
            cur_w,
            true,
        )?;
        self.conv2d_slot(
            ops,
            linear,
            stream,
            norm_slot,
            out_slot,
            "decoder.head.2",
            ch,
            self.cfg.out_channels,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;

        stream.synchronize()?;
        let pixels = self
            .scratch
            .borrow()
            .read_slot_f32(out_slot, self.cfg.out_channels * cur_h * cur_w)?;
        Ok((pixels, cur_w, cur_h))
    }

    fn temporal_factor(&self, stage: usize) -> u32 {
        1 + u32::from(
            self.cfg
                .temperal_downsample
                .get(stage)
                .copied()
                .unwrap_or((1..4).contains(&stage)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn middle(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        slot: usize,
        prefix: &str,
        ch: usize,
        h: usize,
        w: usize,
        tensor_cores: bool,
    ) -> Result<usize> {
        let (tmp_a, tmp_b) = [(1, 2), (0, 2), (0, 1)][slot];
        let cur = self.resblock_slot(
            ops,
            linear,
            stream,
            slot,
            tmp_a,
            tmp_b,
            &format!("{prefix}.0"),
            ch,
            ch,
            h,
            w,
        )?;
        let (tmp_a, tmp_b) = [(1, 2), (0, 2), (0, 1)][cur];
        self.mid_attention_slot(
            ops,
            linear,
            stream,
            cur,
            tmp_a,
            tmp_b,
            &format!("{prefix}.1"),
            ch,
            h,
            w,
            tensor_cores,
        )?;
        self.resblock_slot(
            ops,
            linear,
            stream,
            cur,
            tmp_a,
            tmp_b,
            &format!("{prefix}.2"),
            ch,
            ch,
            h,
            w,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resblock_slot(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        in_slot: usize,
        tmp_a: usize,
        tmp_b: usize,
        prefix: &str,
        cin: usize,
        cout: usize,
        h: usize,
        w: usize,
    ) -> Result<usize> {
        self.rmsnorm_slot(
            ops,
            stream,
            in_slot,
            tmp_a,
            &format!("{prefix}.residual.0.gamma"),
            cin,
            h,
            w,
            true,
        )?;
        self.conv2d_slot(
            ops,
            linear,
            stream,
            tmp_a,
            tmp_b,
            &format!("{prefix}.residual.2"),
            cin,
            cout,
            h,
            w,
            3,
            1,
            1,
        )?;
        self.rmsnorm_slot(
            ops,
            stream,
            tmp_b,
            tmp_a,
            &format!("{prefix}.residual.3.gamma"),
            cout,
            h,
            w,
            true,
        )?;
        self.conv2d_slot(
            ops,
            linear,
            stream,
            tmp_a,
            tmp_b,
            &format!("{prefix}.residual.6"),
            cout,
            cout,
            h,
            w,
            3,
            1,
            1,
        )?;

        let skip_key = format!("{prefix}.shortcut.weight");
        let elems = (cout * h * w) as u64;
        let skip_slot = if self.weights.index.contains(&skip_key) {
            self.conv2d_slot(
                ops,
                linear,
                stream,
                in_slot,
                tmp_a,
                &format!("{prefix}.shortcut"),
                cin,
                cout,
                h,
                w,
                1,
                1,
                0,
            )?;
            tmp_a
        } else {
            in_slot
        };
        let sc = self.scratch.borrow();
        unsafe {
            ops.scale_add_f32(
                stream,
                sc.slot_ptr(skip_slot),
                sc.slot_ptr(tmp_b),
                1.0,
                elems,
            )?;
        }
        Ok(tmp_b)
    }

    #[allow(clippy::too_many_arguments)]
    fn mid_attention_slot(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        cur_slot: usize,
        tmp_a: usize,
        tmp_b: usize,
        prefix: &str,
        ch: usize,
        h: usize,
        w: usize,
        tensor_cores: bool,
    ) -> Result<()> {
        let hw = h * w;
        self.rmsnorm_slot(
            ops,
            stream,
            cur_slot,
            tmp_a,
            &format!("{prefix}.norm.gamma"),
            ch,
            h,
            w,
            false,
        )?;
        self.conv2d_slot(
            ops,
            linear,
            stream,
            tmp_a,
            tmp_b,
            &format!("{prefix}.to_qkv"),
            ch,
            ch * 3,
            h,
            w,
            1,
            1,
            0,
        )?;

        if tensor_cores && ch % 8 == 0 && (64..=8192).contains(&hw) {
            // Tensor-Core cuBLASLt BF16 single-head attention (`O = softmax(Q @ K^T / sqrt(ch)) @ V`).
            let (qkv_ptr, attn_ptr) = {
                let mut sc = self.scratch.borrow_mut();
                let attn = sc.ensure_slot(tmp_a, ch * hw * 4, stream)?;
                (sc.slot_ptr(tmp_b), attn)
            };
            spatial_attention_bf16(
                ops,
                linear,
                stream,
                qkv_ptr,
                attn_ptr,
                ch,
                hw,
                hw,
                |packed, scores| {
                    self.scratch
                        .borrow_mut()
                        .ensure_col_and_y(packed, scores, stream)
                },
            )?;
        } else if ch <= 1280 {
            let (qkv_ptr, attn_ptr) = {
                let mut sc = self.scratch.borrow_mut();
                let attn = sc.ensure_slot(tmp_a, ch * hw * 4, stream)?;
                (sc.slot_ptr(tmp_b), attn)
            };
            unsafe {
                ops.spatial_attn_f32(stream, qkv_ptr, attn_ptr, ch as u32, hw as u32)?;
            }
        } else {
            stream.synchronize()?;
            let qkv_host = self.scratch.borrow().read_slot_f32(tmp_b, 3 * ch * hw)?;
            let attn_out_host = spatial_self_attention_f32(&qkv_host, ch, hw);
            self.scratch
                .borrow_mut()
                .write_slot_f32(tmp_a, &attn_out_host, stream)?;
        }
        self.conv2d_slot(
            ops,
            linear,
            stream,
            tmp_a,
            tmp_b,
            &format!("{prefix}.proj"),
            ch,
            ch,
            h,
            w,
            1,
            1,
            0,
        )?;
        let (proj_ptr, cur_ptr) = {
            let sc = self.scratch.borrow();
            (sc.slot_ptr(tmp_b), sc.slot_ptr(cur_slot))
        };
        unsafe {
            ops.scale_add_f32(stream, proj_ptr, cur_ptr, 1.0, (ch * hw) as u64)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_slot(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        in_slot: usize,
        out_slot: usize,
        gamma_key: &str,
        ch: usize,
        h: usize,
        w: usize,
        silu: bool,
    ) -> Result<()> {
        let gamma = self.weights.f32(gamma_key, ch)?;
        let (x_ptr, out_ptr) = {
            let mut sc = self.scratch.borrow_mut();
            let out = sc.ensure_slot(out_slot, ch * h * w * 4, stream)?;
            (sc.slot_ptr(in_slot), out)
        };
        unsafe {
            ops.channel_rmsnorm_3d_f32(
                stream,
                x_ptr,
                gamma.ptr(),
                out_ptr,
                ch as u32,
                (h * w) as u32,
                VAE_RMS_EPS,
                silu,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_slot(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        in_slot: usize,
        out_slot: usize,
        prefix: &str,
        cin: usize,
        cout: usize,
        h: usize,
        w: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        let (x_ptr, out_ptr) = {
            let mut sc = self.scratch.borrow_mut();
            let out = sc.ensure_slot(out_slot, cout * h * w * 4, stream)?;
            (sc.slot_ptr(in_slot), out)
        };
        self.conv2d_into(
            ops, linear, stream, x_ptr, out_ptr, prefix, cin, cout, h, w, k, stride, pad,
        )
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
        h: usize,
        w: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        Conv2d {
            channels: [cin, cout],
            input: [h, w],
            output: [h, w],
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
            (stride == 1)
                .then_some(|col, y| self.scratch.borrow_mut().ensure_col_and_y(col, y, stream)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_down_slot(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        in_slot: usize,
        out_slot: usize,
        prefix: &str,
        ch: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let expected_w = ch
            .checked_mul(ch)
            .and_then(|n| n.checked_mul(9))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "VAE conv2d_down weight size overflow".into(),
            })?;
        let wt = self.weights.f32(&format!("{prefix}.weight"), expected_w)?;
        let bias = self.weights.optional_f32(&format!("{prefix}.bias"), ch)?;
        let (hout, wout) = (h / 2, w / 2);
        let (x, out) = {
            let mut scratch = self.scratch.borrow_mut();
            let out = scratch.ensure_slot(out_slot, ch * hout * wout * 4, stream)?;
            (scratch.slot_ptr(in_slot), out)
        };
        unsafe {
            ops.conv3d_f32(
                stream,
                &Conv3dArgs {
                    x,
                    weight: wt.ptr(),
                    bias: bias.as_ref().map(|b| b.ptr()),
                    out,
                    cin: ch as u32,
                    cout: ch as u32,
                    tin: 1,
                    hin: h as u32,
                    win: w as u32,
                    tout: 1,
                    hout: hout as u32,
                    wout: wout as u32,
                    kt: 1,
                    kh: 3,
                    kw: 3,
                    st: 1,
                    sh: 2,
                    sw: 2,
                    pt_left: 0,
                    ph: 0,
                    pw: 0,
                    reflect_spatial: false,
                },
            )?;
        }
        Ok(())
    }
}

fn spatial_self_attention_f32(qkv: &[f32], ch: usize, hw: usize) -> Vec<f32> {
    let scale = 1.0 / (ch as f32).sqrt();
    let q = &qkv[0..ch * hw];
    let k = &qkv[ch * hw..2 * ch * hw];
    let v = &qkv[2 * ch * hw..3 * ch * hw];
    let mut out = vec![0f32; ch * hw];
    let mut scores = vec![0f32; hw];

    for i in 0..hw {
        let mut max_s = f32::NEG_INFINITY;
        for j in 0..hw {
            let mut dot = 0.0f32;
            for c in 0..ch {
                dot += q[c * hw + i] * k[c * hw + j];
            }
            let s = dot * scale;
            scores[j] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv = 1.0 / sum.max(1e-12);
        for c in 0..ch {
            let mut acc = 0.0f32;
            let v_row = &v[c * hw..(c + 1) * hw];
            for j in 0..hw {
                acc += scores[j] * inv * v_row[j];
            }
            out[c * hw + i] = acc;
        }
    }
    out
}

fn rgba_to_chw_f32(img: &ImageBuffer, channels: usize) -> Vec<f32> {
    let hw = (img.width as usize) * (img.height as usize);
    let mut out = vec![0f32; channels * hw];
    for p in 0..hw {
        for c in 0..channels {
            out[c * hw + p] = (img.rgba[p * 4 + c] as f32 / 255.0) * 2.0 - 1.0;
        }
    }
    out
}

fn chw_f32_to_rgba(pixels: &[f32], channels: usize, w: u32, h: u32) -> Result<ImageBuffer> {
    let hw = (w as usize) * (h as usize);
    let mut rgba = vec![255u8; hw * 4];
    for p in 0..hw {
        for c in 0..channels.min(4) {
            let v = ((pixels[c * hw + p] + 1.0) * 0.5).clamp(0.0, 1.0);
            rgba[p * 4 + c] = (v * 255.0).round() as u8;
        }
    }
    ImageBuffer::new(w, h, rgba)
}
