//! `AutoencoderKLQwenImage21` (native RGBA 4-channel, 64 latent channels, 16x spatial).
//!
//! Runs both encoding (input reference images for editing) and decoding (64-ch
//! denoised latents -> RGBA8 pixels) in pure Rust + CUDA using `vision.cu`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{AttentionMaskMode, Conv3dArgs, DenseSdpaArgs};
use ion_model::{QwenImage21VaeConfig, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::{GpuBuffer, bf16_bytes_to_f32, f32_to_bf16_bytes};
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
    weights: WeightIndex,
    f32_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
    bf16_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
    scratch: RefCell<VaeScratch>,
}

impl QwenImage21Vae {
    pub fn open(cfg: QwenImage21VaeConfig, weight_paths: &[std::path::PathBuf]) -> Result<Self> {
        let weights = WeightIndex::open_files(weight_paths)?;
        Ok(Self {
            cfg,
            weights,
            f32_cache: RefCell::new(HashMap::new()),
            bf16_cache: RefCell::new(HashMap::new()),
            scratch: RefCell::new(VaeScratch::default()),
        })
    }

    fn get_f32_tensor(&self, key: &str, expected_elems: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buf) = self.f32_cache.borrow().get(key) {
            return Ok(Rc::clone(buf));
        }
        let buf = Rc::new(load_f32_tensor(&self.weights, key, expected_elems)?);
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
        let buf = Rc::new(load_bf16_tensor(&self.weights, key, expected_elems)?);
        self.bf16_cache
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&buf));
        Ok(buf)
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
        let lh = (img.height as usize) / scale;
        let lw = (img.width as usize) / scale;
        if lh <= VAE_TILE_LATENT && lw <= VAE_TILE_LATENT {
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
        let scale = self.cfg.scale_factor_spatial;
        let full_w = img.width as usize;
        let lh = (img.height as usize) / scale;
        let lw = full_w / scale;
        let z_dim = self.cfg.z_dim;
        let stride = VAE_TILE_LATENT - VAE_TILE_OVERLAP;
        let ys = tile_spans(lh, VAE_TILE_LATENT, stride);
        let xs = tile_spans(lw, VAE_TILE_LATENT, stride);

        let mut accum_lat = vec![0.0f32; z_dim * lh * lw];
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
                        for c in 0..z_dim {
                            accum_lat[c * lh * lw + g_idx] += tile_lat[c * th * tw + t_idx] * w;
                        }
                    }
                }
            }
        }

        let spatial = lh * lw;
        for (p, &w_sum) in accum_w.iter().enumerate() {
            let inv = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
            for c in 0..z_dim {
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
        let (h, w) = (img.height as usize, img.width as usize);
        let input_f32 = rgba_to_chw_f32(img);
        let mut x = GpuBuffer::from_f32(&input_f32)?;
        let mut ch = 4usize;
        let mut cur_h = h;
        let mut cur_w = w;

        // encoder.conv1: 4 -> base_dim (96)
        x = self.conv2d(
            ops,
            linear,
            stream,
            &x,
            "encoder.conv1",
            ch,
            self.cfg.base_dim,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;
        ch = self.cfg.base_dim;

        // encoder.downsamples.{0..4} (`is_residual = true`: `QwenImage21ResidualDownBlock`
        // adds `QwenImage21AvgDown3D` skip connection across every stage).
        let stage_dims = [96usize, 192, 384, 768, 768];
        let temporal_down = [false, true, true, true, false];
        for (stage, &out_ch) in stage_dims.iter().enumerate() {
            let down_flag = stage < 4;
            let in_ch = ch;
            let in_h = cur_h;
            let in_w = cur_w;
            stream.synchronize()?;
            let x_copy = x.read_f32(in_ch * in_h * in_w)?;

            for b in 0..self.cfg.num_res_blocks {
                let p = format!("encoder.downsamples.{stage}.downsamples.{b}");
                let in_c = if b == 0 { ch } else { out_ch };
                x = self.resblock(ops, linear, stream, &x, &p, in_c, out_ch, cur_h, cur_w)?;
            }
            ch = out_ch;
            if down_flag {
                let rs = format!("encoder.downsamples.{stage}.downsamples.2.resample.1");
                let nh = cur_h / 2;
                let nw = cur_w / 2;
                x = self.conv2d_down(ops, stream, &x, &rs, ch, ch, cur_h, cur_w, nh, nw)?;
                cur_h = nh;
                cur_w = nw;
            }
            let factor_t = if temporal_down[stage] { 2 } else { 1 };
            let factor_s = if down_flag { 2 } else { 1 };
            let skip_vals = avg_down_3d(&x_copy, in_ch, out_ch, in_h, in_w, factor_t, factor_s);
            let skip_gpu = GpuBuffer::from_f32(&skip_vals)?;
            x = add_f32_buffers(ops, stream, &x, &skip_gpu, out_ch * cur_h * cur_w)?;
        }

        // encoder.middle.{0,1,2}
        x = self.resblock(
            ops,
            linear,
            stream,
            &x,
            "encoder.middle.0",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;
        x = self.mid_attention(
            ops,
            linear,
            stream,
            &x,
            "encoder.middle.1",
            ch,
            cur_h,
            cur_w,
        )?;
        x = self.resblock(
            ops,
            linear,
            stream,
            &x,
            "encoder.middle.2",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;

        // encoder.head -> conv1 (`2 * z_dim`)
        x = self.rmsnorm_silu(ops, stream, &x, "encoder.head.0.gamma", ch, cur_h, cur_w)?;
        let z2 = self.cfg.z_dim * 2;
        x = self.conv2d(
            ops,
            linear,
            stream,
            &x,
            "encoder.head.2",
            ch,
            z2,
            cur_h,
            cur_w,
            3,
            1,
            1,
        )?;
        x = self.conv2d(
            ops, linear, stream, &x, "conv1", z2, z2, cur_h, cur_w, 1, 1, 0,
        )?;

        stream.synchronize()?;
        let moments = x.read_f32(z2 * cur_h * cur_w)?;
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
        let out_h = lh * scale;
        let out_w = lw * scale;
        let stride = tile_latent - VAE_TILE_OVERLAP;
        let overlap_px = VAE_TILE_OVERLAP * scale;
        let ys = tile_spans(lh, tile_latent, stride);
        let xs = tile_spans(lw, tile_latent, stride);

        let channels = self.cfg.out_channels.min(4);
        let out_area = out_h * out_w;
        let mut accum_chw = vec![0.0f32; channels * out_area];
        let mut accum_w = vec![0.0f32; out_area];

        for &(y0, y1) in &ys {
            let th = y1 - y0;
            let tile_h_px = th * scale;
            let wy = feather_weights_1d(tile_h_px, overlap_px, y0 > 0, y1 < lh);
            for &(x0, x1) in &xs {
                check_cancelled(cancel)?;
                let tw = x1 - x0;
                let tile_w_px = tw * scale;
                let wx = feather_weights_1d(tile_w_px, overlap_px, x0 > 0, x1 < lw);

                let tile_lat = slice_latent_tile(latents, self.cfg.z_dim, lh, lw, y0, y1, x0, x1);
                let (tile_chw, _, _) = self.decode_tile(ops, linear, stream, &tile_lat, th, tw)?;
                let tile_area = tile_h_px * tile_w_px;
                let py0 = y0 * scale;
                let px0 = x0 * scale;

                for (dy, &fy) in wy.iter().enumerate() {
                    let gy = py0 + dy;
                    for (dx, &fx) in wx.iter().enumerate() {
                        let gx = px0 + dx;
                        let w = fy * fx;
                        let src = dy * tile_w_px + dx;
                        let dst_px = gy * out_w + gx;
                        accum_w[dst_px] += w;
                        for c in 0..channels {
                            accum_chw[c * out_area + dst_px] += tile_chw[c * tile_area + src] * w;
                        }
                    }
                }
            }
        }

        for channel in accum_chw.chunks_mut(out_area) {
            for (sample, &weight) in channel.iter_mut().zip(&accum_w) {
                *sample = if weight > 1e-6 {
                    *sample / weight
                } else {
                    -1.0
                };
            }
        }
        chw_f32_to_rgba(&accum_chw, channels, out_w as u32, out_h as u32)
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
        let mut ch = self.cfg.decoder_base_dim * 8;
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

        // decoder.middle.{0,1,2}
        let mut cur = self.resblock_slot(
            ops,
            linear,
            stream,
            0,
            1,
            2,
            "decoder.middle.0",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;
        self.mid_attention_slot(
            ops,
            linear,
            stream,
            cur,
            0,
            1,
            "decoder.middle.1",
            ch,
            cur_h,
            cur_w,
        )?;
        cur = self.resblock_slot(
            ops,
            linear,
            stream,
            cur,
            0,
            1,
            "decoder.middle.2",
            ch,
            ch,
            cur_h,
            cur_w,
        )?;

        // decoder.upsamples.{0..4} (`is_residual = true`: 4 ResBlocks each + 2x nearest
        // upsample + GPU `QwenImage21DupUp3D` outer skip on stages 0..3 with `first_chunk = true`).
        let stage_dims = [1152usize, 1152, 576, 288, 144];
        let temporal_up = [true, true, true, false, false];
        for (stage, &out_ch) in stage_dims.iter().enumerate() {
            let up_flag = stage < 4;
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
                let rs = format!("decoder.upsamples.{stage}.upsamples.3.resample.1");
                self.conv2d_slot(
                    ops, linear, stream, up_slot, out_slot, &rs, ch, ch, nh, nw, 3, 1, 1,
                )?;
                cur_h = nh;
                cur_w = nw;

                // Reuse `up_slot` for GPU `dup_up_3d_first_chunk` skip and add in-place into `out_slot`.
                let factor_t = if temporal_up[stage] { 2 } else { 1 };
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
        if self.weights.contains(&skip_key) {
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
            let (skip_ptr, out_ptr) = {
                let sc = self.scratch.borrow();
                (sc.slot_ptr(tmp_a), sc.slot_ptr(tmp_b))
            };
            unsafe {
                ops.scale_add_f32(stream, skip_ptr, out_ptr, 1.0, elems)?;
            }
        } else {
            let (in_ptr, out_ptr) = {
                let sc = self.scratch.borrow();
                (sc.slot_ptr(in_slot), sc.slot_ptr(tmp_b))
            };
            unsafe {
                ops.scale_add_f32(stream, in_ptr, out_ptr, 1.0, elems)?;
            }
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

        if ch % 8 == 0 && (64..=8192).contains(&hw) {
            // Tensor-Core cuBLASLt BF16 single-head attention (`O = softmax(Q @ K^T / sqrt(ch)) @ V`).
            let (qkv_ptr, attn_ptr) = {
                let mut sc = self.scratch.borrow_mut();
                let attn = sc.ensure_slot(tmp_a, ch * hw * 4, stream)?;
                (sc.slot_ptr(tmp_b), attn)
            };
            let qkv_plane_bytes = ch * hw * 4;
            let q_f32 = qkv_ptr;
            let k_f32 = qkv_ptr.offset(qkv_plane_bytes);
            let v_f32 = qkv_ptr.offset(2 * qkv_plane_bytes);

            let q_bf16_bytes = (hw * ch * 2).next_multiple_of(256);
            let scores_bytes = (hw * hw * 2).next_multiple_of(256);
            let (col_ptr, y_ptr) = self.scratch.borrow_mut().ensure_col_and_y(
                3 * q_bf16_bytes,
                scores_bytes + q_bf16_bytes,
                stream,
            )?;
            let q_bf16 = col_ptr;
            let k_bf16 = col_ptr.offset(q_bf16_bytes);
            let vt_bf16 = col_ptr.offset(2 * q_bf16_bytes);
            let scores_bf16 = y_ptr;
            let out_bf16 = y_ptr.offset(scores_bytes);
            let scale = 1.0 / (ch as f32).sqrt();
            unsafe {
                // `im2col` with k=1, stride=1, pad=0 transposes `[ch, hw]` F32 -> `[hw, ch]` BF16.
                ops.im2col_2d_f32_to_bf16(
                    stream, q_f32, q_bf16, ch as u32, h as u32, w as u32, 1, 1, 0, w as u32, 0,
                    hw as u32,
                )?;
                ops.im2col_2d_f32_to_bf16(
                    stream, k_f32, k_bf16, ch as u32, h as u32, w as u32, 1, 1, 0, w as u32, 0,
                    hw as u32,
                )?;
                ops.f32_to_bf16(stream, v_f32, vt_bf16, (ch * hw) as u64)?;
                linear
                    .cublas()
                    .gemm_bf16_tn(stream, hw, hw, ch, k_bf16, q_bf16, scores_bf16)?;
                ops.softmax_rows_bf16(stream, scores_bf16, hw as u32, hw as u32, scale)?;
                linear
                    .cublas()
                    .gemm_bf16_tn(stream, ch, hw, hw, vt_bf16, scores_bf16, out_bf16)?;
                ops.bf16_hwc_to_chw_f32(
                    stream, out_bf16, attn_ptr, ch as u32, hw as u32, 0, hw as u32,
                )?;
            }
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
        let gamma = self.get_f32_tensor(gamma_key, ch)?;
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
    fn resblock(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        h: usize,
        w: usize,
    ) -> Result<GpuBuffer> {
        let h1 = self.rmsnorm_silu(
            ops,
            stream,
            x,
            &format!("{prefix}.residual.0.gamma"),
            cin,
            h,
            w,
        )?;
        let h2 = self.conv2d(
            ops,
            linear,
            stream,
            &h1,
            &format!("{prefix}.residual.2"),
            cin,
            cout,
            h,
            w,
            3,
            1,
            1,
        )?;
        stream.synchronize()?;
        drop(h1);
        let h3 = self.rmsnorm_silu(
            ops,
            stream,
            &h2,
            &format!("{prefix}.residual.3.gamma"),
            cout,
            h,
            w,
        )?;
        stream.synchronize()?;
        drop(h2);
        let out = self.conv2d(
            ops,
            linear,
            stream,
            &h3,
            &format!("{prefix}.residual.6"),
            cout,
            cout,
            h,
            w,
            3,
            1,
            1,
        )?;
        stream.synchronize()?;
        drop(h3);

        let skip_key = format!("{prefix}.shortcut.weight");
        let skip = if self.weights.contains(&skip_key) {
            self.conv2d(
                ops,
                linear,
                stream,
                x,
                &format!("{prefix}.shortcut"),
                cin,
                cout,
                h,
                w,
                1,
                1,
                0,
            )?
        } else {
            return add_f32_buffers(ops, stream, &out, x, cout * h * w);
        };
        let res = add_f32_buffers(ops, stream, &out, &skip, cout * h * w)?;
        stream.synchronize()?;
        Ok(res)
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
        let normed = self.rmsnorm_raw(
            ops,
            stream,
            x,
            &format!("{prefix}.norm.gamma"),
            ch,
            h,
            w,
            false,
        )?;
        let qkv = self.conv2d(
            ops,
            linear,
            stream,
            &normed,
            &format!("{prefix}.to_qkv"),
            ch,
            ch * 3,
            h,
            w,
            1,
            1,
            0,
        )?;
        stream.synchronize()?;
        drop(normed);

        let attn_gpu = if ch <= 1280 {
            let out = GpuBuffer::alloc(ch * hw * 4)?;
            unsafe {
                ops.spatial_attn_f32(stream, qkv.ptr(), out.ptr(), ch as u32, hw as u32)?;
            }
            out
        } else {
            stream.synchronize()?;
            let qkv_host = qkv.read_f32(3 * ch * hw)?;
            let attn_out_host = spatial_self_attention_f32(&qkv_host, ch, hw);
            GpuBuffer::from_f32(&attn_out_host)?
        };
        stream.synchronize()?;
        drop(qkv);
        let proj = self.conv2d(
            ops,
            linear,
            stream,
            &attn_gpu,
            &format!("{prefix}.proj"),
            ch,
            ch,
            h,
            w,
            1,
            1,
            0,
        )?;
        stream.synchronize()?;
        drop(attn_gpu);
        add_f32_buffers(ops, stream, &proj, x, ch * hw)
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_silu(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        gamma_key: &str,
        ch: usize,
        h: usize,
        w: usize,
    ) -> Result<GpuBuffer> {
        self.rmsnorm_raw(ops, stream, x, gamma_key, ch, h, w, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_raw(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        gamma_key: &str,
        ch: usize,
        h: usize,
        w: usize,
        silu: bool,
    ) -> Result<GpuBuffer> {
        let gamma = self.get_f32_tensor(gamma_key, ch)?;
        let out = GpuBuffer::alloc(ch * h * w * 4)?;
        unsafe {
            ops.channel_rmsnorm_3d_f32(
                stream,
                x.ptr(),
                gamma.ptr(),
                out.ptr(),
                ch as u32,
                (h * w) as u32,
                VAE_RMS_EPS,
                silu,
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
        h: usize,
        w: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<GpuBuffer> {
        let out = GpuBuffer::alloc(cout * h * w * 4)?;
        self.conv2d_into(
            ops,
            linear,
            stream,
            x.ptr(),
            out.ptr(),
            prefix,
            cin,
            cout,
            h,
            w,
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
        h: usize,
        w: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<()> {
        let k_dim = cin
            .checked_mul(k)
            .and_then(|n| n.checked_mul(k))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "VAE conv2d input dim overflow".into(),
            })?;
        let expected_w = cout
            .checked_mul(k_dim)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "VAE conv2d weight size overflow".into(),
            })?;
        let bias = self.get_optional_f32_tensor(&format!("{prefix}.bias"), cout)?;
        let hw = h * w;

        // Fast Tensor-Core im2col + cuBLASLt BF16 GEMM path for aligned 2D convolutions.
        if stride == 1 && cout >= 8 && cout % 8 == 0 && k_dim % 8 == 0 {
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
            let pix_chunk = (max_chunk_bytes / (k_dim.max(cout) * 2)).clamp(1, hw);
            let (col_ptr, y_ptr) = self.scratch.borrow_mut().ensure_col_and_y(
                pix_chunk * k_dim * 2,
                pix_chunk * cout * 2,
                stream,
            )?;

            let mut pix_off = 0usize;
            while pix_off < hw {
                let count = (hw - pix_off).min(pix_chunk);
                unsafe {
                    ops.im2col_2d_f32_to_bf16(
                        stream,
                        x_ptr,
                        col_ptr,
                        cin as u32,
                        h as u32,
                        w as u32,
                        k as u32,
                        stride as u32,
                        pad as u32,
                        w as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                    linear.forward(ops, stream, &lin_w, col_ptr, y_ptr, count, &[])?;
                    ops.bf16_hwc_to_chw_f32(
                        stream,
                        y_ptr,
                        out_ptr,
                        cout as u32,
                        hw as u32,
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
                    hin: h as u32,
                    win: w as u32,
                    tout: 1,
                    hout: h as u32,
                    wout: w as u32,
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

    #[allow(clippy::too_many_arguments)]
    fn conv2d_down(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        hin: usize,
        win: usize,
        hout: usize,
        wout: usize,
    ) -> Result<GpuBuffer> {
        let expected_w = cout
            .checked_mul(cin)
            .and_then(|n| n.checked_mul(9))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "VAE conv2d_down weight size overflow".into(),
            })?;
        let wt = self.get_f32_tensor(&format!("{prefix}.weight"), expected_w)?;
        let bias = self.get_optional_f32_tensor(&format!("{prefix}.bias"), cout)?;
        let out = GpuBuffer::alloc(cout * hout * wout * 4)?;
        unsafe {
            ops.conv3d_f32(
                stream,
                &Conv3dArgs {
                    x: x.ptr(),
                    weight: wt.ptr(),
                    bias: bias.as_ref().map(|b| b.ptr()),
                    out: out.ptr(),
                    cin: cin as u32,
                    cout: cout as u32,
                    tin: 1,
                    hin: hin as u32,
                    win: win as u32,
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
                    ph: 0, // ZeroPad2d((0, 1, 0, 1)): right/bottom out-of-bounds reads 0
                    pw: 0,
                    reflect_spatial: false,
                },
            )?;
        }
        stream.synchronize()?;
        Ok(out)
    }
}

fn load_f32_tensor(weights: &WeightIndex, key: &str, expected_elems: usize) -> Result<GpuBuffer> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let elem_bytes = match info.dtype {
        ion_model::Dtype::F32 => 4usize,
        ion_model::Dtype::Bf16 | ion_model::Dtype::F16 => 2usize,
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("unexpected VAE dtype {other:?}"),
            });
        }
    };
    let expected_bytes =
        expected_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: "VAE tensor byte size overflow".into(),
            })?;
    let shape_elems: usize = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .unwrap_or(0);
    if shape_elems != expected_elems || bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected {expected_elems} elements ({expected_bytes} bytes), got shape {:?} ({} bytes)",
                info.shape,
                bytes.len()
            ),
        });
    }
    let vals = match info.dtype {
        ion_model::Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        ion_model::Dtype::Bf16 => bf16_bytes_to_f32(bytes),
        ion_model::Dtype::F16 => crate::media::streaming::fp16_bytes_to_f32(bytes),
        _ => unreachable!(),
    };
    GpuBuffer::from_f32(&vals)
}

fn load_bf16_tensor(weights: &WeightIndex, key: &str, expected_elems: usize) -> Result<GpuBuffer> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let elem_bytes = match info.dtype {
        ion_model::Dtype::F32 => 4usize,
        ion_model::Dtype::Bf16 | ion_model::Dtype::F16 => 2usize,
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("unexpected VAE dtype {other:?}"),
            });
        }
    };
    let expected_bytes =
        expected_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: "VAE tensor byte size overflow".into(),
            })?;
    let shape_elems: usize = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .unwrap_or(0);
    if shape_elems != expected_elems || bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected {expected_elems} elements ({expected_bytes} bytes), got shape {:?} ({} bytes)",
                info.shape,
                bytes.len()
            ),
        });
    }
    match info.dtype {
        ion_model::Dtype::Bf16 => GpuBuffer::from_bytes(bytes),
        ion_model::Dtype::F32 => {
            let vals: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            GpuBuffer::from_bytes(&f32_to_bf16_bytes(&vals))
        }
        ion_model::Dtype::F16 => {
            let vals = crate::media::streaming::fp16_bytes_to_f32(bytes);
            GpuBuffer::from_bytes(&f32_to_bf16_bytes(&vals))
        }
        _ => unreachable!(),
    }
}

fn add_f32_buffers(
    ops: &KernelOps,
    stream: &Stream,
    a: &GpuBuffer,
    b: &GpuBuffer,
    n: usize,
) -> Result<GpuBuffer> {
    let out = GpuBuffer::alloc(n * 4)?;
    unsafe {
        ops.add_f32(stream, a.ptr(), b.ptr(), out.ptr(), n as u64)?;
    }
    stream.synchronize()?;
    Ok(out)
}

/// Exact single-head spatial self-attention for the compact `H/16 x W/16` middle block.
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

/// Exact `QwenImage21AvgDown3D` shortcut for single-image (`T = 1`) encode.
fn avg_down_3d(
    x: &[f32],
    in_c: usize,
    out_c: usize,
    h: usize,
    w: usize,
    factor_t: usize,
    factor_s: usize,
) -> Vec<f32> {
    let factor = factor_t * factor_s * factor_s;
    let group_size = (in_c * factor) / out_c;
    let oh = h / factor_s;
    let ow = w / factor_s;
    // Temporal pad `(factor_t - 1)` zero frames before `t = 0`, so the single real
    // image sits at temporal index `ft = factor_t - 1`.
    let real_ft = factor_t - 1;
    let inv_group = 1.0 / (group_size as f32);
    let mut out = vec![0f32; out_c * oh * ow];
    for ic in 0..in_c {
        for oy in 0..oh {
            for ox in 0..ow {
                for dy in 0..factor_s {
                    for dx in 0..factor_s {
                        let val = x[(ic * h + oy * factor_s + dy) * w + (ox * factor_s + dx)];
                        let m = (((ic * factor_t) + real_ft) * factor_s + dy) * factor_s + dx;
                        let oc = m / group_size;
                        out[(oc * oh + oy) * ow + ox] += val * inv_group;
                    }
                }
            }
        }
    }
    out
}

fn rgba_to_chw_f32(img: &ImageBuffer) -> Vec<f32> {
    let hw = (img.width as usize) * (img.height as usize);
    let mut out = vec![0f32; 4 * hw];
    for p in 0..hw {
        for c in 0..4 {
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

fn tile_spans(total: usize, tile: usize, stride: usize) -> Vec<(usize, usize)> {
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

fn feather_weights_1d(len: usize, overlap: usize, blend_lo: bool, blend_hi: bool) -> Vec<f32> {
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

#[allow(clippy::too_many_arguments)]
fn slice_latent_tile(
    latents: &[f32],
    c: usize,
    lh: usize,
    lw: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Vec<f32> {
    let th = y1 - y0;
    let tw = x1 - x0;
    let mut out = vec![0.0f32; c * th * tw];
    for ch in 0..c {
        let src_c = ch * lh * lw;
        let dst_c = ch * th * tw;
        for dy in 0..th {
            let src_row = src_c + (y0 + dy) * lw + x0;
            let dst_row = dst_c + dy * tw;
            out[dst_row..dst_row + tw].copy_from_slice(&latents[src_row..src_row + tw]);
        }
    }
    out
}

#[allow(dead_code)]
fn _keep_imports_used(_: DevicePtr, _: AttentionMaskMode, _: DenseSdpaArgs) {}
