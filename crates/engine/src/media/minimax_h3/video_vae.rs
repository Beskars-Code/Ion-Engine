//! `MiniMaxH3VideoVAE`: 3D Causal CNN encoder (for FL2VA first/last frames) and
//! 36-layer `ViT3DDecoder` (layer-streamed in BF16/FP16 to stay well inside 16 GB VRAM).

use std::cell::RefCell;
use std::path::PathBuf;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{LoraBranch, MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{
    AttentionMaskMode, Conv3dArgs, DenseSdpaArgs, GroupNorm3dArgs, LayerNormArgs, RmsNormArgs,
    RopeTableArgs,
};
use ion_model::{MiniMaxH3VideoVaeConfig, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::ImageBuffer;
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, estimate_staged_bytes,
    f32_to_bf16_bytes, fp16_bytes_to_f32,
};

const VIT_DIM: usize = 2048;
const VIT_HEADS: usize = 32;
const VIT_HEAD_DIM: usize = 64;
const VIT_FFN_DIM: usize = 8192;
const VIT_LAYERS: usize = 36;
const VIT_WORKSPACE_RESERVE_BYTES: u64 = 1_300_000_000;
const VIT_PATCH_T: usize = 4;
const VIT_PATCH_S: usize = 16;
const TILE_LATENT: usize = 16; // 256 px spatial tiles matching `vae_tile_size = 256`
const OVERLAP_LATENT: usize = 4; // 64 px minimum overlap matching `vae_tile_overlap_min = 64`
const CLIP_LATENTS: usize = 5; // 5 latent frames = 20 raw frames (17 after 3-frame drop on clip 0)

pub struct MiniMaxH3VideoVae {
    cfg: MiniMaxH3VideoVaeConfig,
    weights: WeightIndex,
    decoder_heads: RefCell<Option<VitDecoderHeads>>,
    resident_blocks: RefCell<Vec<ResidentVitBlock>>,
}

impl MiniMaxH3VideoVae {
    pub fn open(cfg: MiniMaxH3VideoVaeConfig, weight_paths: &[PathBuf]) -> Result<Self> {
        let weights = WeightIndex::open_files(weight_paths)?;
        Ok(Self {
            cfg,
            weights,
            decoder_heads: RefCell::new(None),
            resident_blocks: RefCell::new(Vec::new()),
        })
    }

    pub fn config(&self) -> &MiniMaxH3VideoVaeConfig {
        &self.cfg
    }

    /// Encodes a single conditioning frame (`W x H`, divisible by 16) into a
    /// normalized `[24, H/16, W/16]` F32 latent frame using the causal 3D CNN encoder.
    pub fn encode_single_frame(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img: &ImageBuffer,
    ) -> Result<Vec<f32>> {
        let (h, w) = (img.height as usize, img.width as usize);
        let input = rgba_to_rgb_chw_f32(img);
        let mut x = GpuBuffer::from_f32(&input)?;
        let mut ch = 3usize;
        let mut cur_h = h;
        let mut cur_w = w;

        // encoder.conv_in: 3 -> 128 (causal 3x3x3 on T=1)
        x = self.conv3d(
            ops,
            linear,
            stream,
            &x,
            "encoder.conv_in",
            ch,
            128,
            1,
            cur_h,
            cur_w,
            1,
            cur_h,
            cur_w,
            1,
            1,
        )?;
        ch = 128;

        // ch_mult = [1, 2, 2, 4, 4, 8] -> [128, 256, 256, 512, 512, 1024]
        // space_down = [2, 2, 2, 2, 1, 1]
        let stage_dims = [128usize, 256, 256, 512, 512, 1024];
        let space_down = [true, true, true, true, false, false];
        for (stage, (&out_ch, &do_down)) in stage_dims.iter().zip(space_down.iter()).enumerate() {
            for b in 0..2 {
                let p = format!("encoder.down.{stage}.block.{b}");
                let in_c = if b == 0 { ch } else { out_ch };
                x = self.enc_resblock(ops, linear, stream, &x, &p, in_c, out_ch, cur_h, cur_w)?;
            }
            ch = out_ch;
            if do_down {
                let ds = format!("encoder.down.{stage}.downsample.conv");
                let nh = cur_h / 2;
                let nw = cur_w / 2;
                x = self.conv3d(
                    ops, linear, stream, &x, &ds, ch, ch, 1, cur_h, cur_w, 1, nh, nw, 2, 2,
                )?;
                cur_h = nh;
                cur_w = nw;
            }
        }

        // encoder.norm_out -> SiLU -> encoder.conv_out (1024 -> 48) -> quant_conv (48 -> 48)
        x = self.groupnorm_silu(ops, stream, &x, "encoder.norm_out", ch, cur_h, cur_w)?;
        let z2 = self.cfg.latent_channels * 2;
        x = self.conv3d(
            ops,
            linear,
            stream,
            &x,
            "encoder.conv_out",
            ch,
            z2,
            1,
            cur_h,
            cur_w,
            1,
            cur_h,
            cur_w,
            1,
            1,
        )?;
        x = self.conv3d_1x1(
            ops,
            linear,
            stream,
            &x,
            "quant_conv",
            z2,
            z2,
            1,
            cur_h,
            cur_w,
        )?;

        stream.synchronize()?;
        let moments = x.read_f32(z2 * cur_h * cur_w)?;
        let spatial = cur_h * cur_w;
        let mut out = vec![0f32; self.cfg.latent_channels * spatial];
        for c in 0..self.cfg.latent_channels {
            let mean = self.cfg.latents_mean[c];
            let inv_std = 1.0 / self.cfg.latents_std[c];
            for s in 0..spatial {
                out[c * spatial + s] = (moments[c * spatial + s] - mean) * inv_std;
            }
        }
        Ok(out)
    }

    /// Decodes normalized video latents `[lt, lh, lw, 24]` (row-major tokens) into
    /// RGBA8 video frames (`4 * lt - vae_token_drop` frames, `lw * 16 x lh * 16`).
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn decode_clip(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        latents_thwc: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
        free_vram: u64,
    ) -> Result<Vec<ImageBuffer>> {
        let c = self.cfg.latent_channels;
        let out_h = lh * VIT_PATCH_S;
        let out_w = lw * VIT_PATCH_S;

        let mut heads = self.decoder_heads.borrow_mut();
        if heads.is_none() {
            *heads = Some(self.load_vit_heads(ops, stream, c)?);
        }
        let mut blocks = self.resident_blocks.borrow_mut();
        let slot_bytes = (blocks.len()..VIT_LAYERS)
            .map(|idx| self.estimate_vit_block_bytes(idx))
            .max()
            .unwrap_or(1);
        let remaining = VIT_LAYERS - blocks.len();
        let needed = (slot_bytes as u64).saturating_mul(remaining as u64);
        let resident_count = if needed <= free_vram.saturating_sub(VIT_WORKSPACE_RESERVE_BYTES) {
            VIT_LAYERS
        } else {
            blocks.len()
        };
        let mut staging = if blocks.len() < VIT_LAYERS {
            Some(DoubleBufferedStaging::new(slot_bytes)?)
        } else {
            None
        };
        if resident_count > blocks.len() {
            let uploader = staging.as_mut().unwrap();
            let buffers = (blocks.len()..resident_count)
                .map(|_| GpuBuffer::alloc(slot_bytes))
                .collect::<Result<Vec<_>>>()?;
            for (slot, storage) in buffers.into_iter().enumerate() {
                let layer = blocks.len();
                let staged = self.stage_vit_block(uploader.begin_pack(slot)?, layer)?;
                uploader.commit_copy(slot)?;
                uploader.begin_compute(slot, stream)?;
                unsafe {
                    storage
                        .ptr()
                        .copy_from_device_async(staged.n1, slot_bytes, stream)?;
                }
                uploader.end_compute(slot, stream)?;
                let mut weights = staged.relocated(storage.ptr());
                for weight in [
                    &mut weights.qkv_w,
                    &mut weights.out_w,
                    &mut weights.w1,
                    &mut weights.w2,
                ] {
                    convert_linear_to_bf16(ops, stream, weight)?;
                }
                blocks.push(ResidentVitBlock {
                    weights,
                    _storage: storage,
                });
            }
            if blocks.len() == VIT_LAYERS {
                staging = None;
            }
        }

        let y_tiles = split_latent_tiles(lh, TILE_LATENT, OVERLAP_LATENT);
        let x_tiles = split_latent_tiles(lw, TILE_LATENT, OVERLAP_LATENT);

        let mut all_frames = Vec::new();
        let mut t0 = 0usize;
        while t0 < lt {
            let ct = (lt - t0).min(CLIP_LATENTS);
            let drop_leading = if t0 == 0 { self.cfg.vae_token_drop } else { 0 };
            let raw_frames = ct * VIT_PATCH_T;
            let keep_start = drop_leading.min(raw_frames.saturating_sub(1));
            let kept = raw_frames - keep_start;

            let mut accum_rgb = vec![0.0f32; kept * out_h * out_w * 3];
            let mut accum_w = vec![0.0f32; out_h * out_w];

            for &(ty0, th) in &y_tiles {
                for &(tx0, tw) in &x_tiles {
                    let mut tile_lat = Vec::with_capacity(ct * th * tw * c);
                    for dt in 0..ct {
                        for dy in 0..th {
                            let row_start = (((t0 + dt) * lh + (ty0 + dy)) * lw + tx0) * c;
                            tile_lat
                                .extend_from_slice(&latents_thwc[row_start..row_start + tw * c]);
                        }
                    }
                    let tile_packed = self.decode_tile_packed(
                        ops,
                        linear,
                        stream,
                        heads.as_ref().unwrap(),
                        &blocks,
                        staging.as_mut(),
                        &tile_lat,
                        ct,
                        th,
                        tw,
                    )?;
                    let py0 = ty0 * VIT_PATCH_S;
                    let px0 = tx0 * VIT_PATCH_S;
                    let ph = th * VIT_PATCH_S;
                    let pw = tw * VIT_PATCH_S;
                    let feather_y =
                        build_feather_1d(ph, ty0 > 0, ty0 + th < lh, OVERLAP_LATENT * VIT_PATCH_S);
                    let feather_x =
                        build_feather_1d(pw, tx0 > 0, tx0 + tw < lw, OVERLAP_LATENT * VIT_PATCH_S);

                    for py in 0..ph {
                        let wy = feather_y[py];
                        for px in 0..pw {
                            accum_w[(py0 + py) * out_w + (px0 + px)] += wy * feather_x[px];
                        }
                    }

                    for dt in 0..ct {
                        for lpy in 0..th {
                            for lpx in 0..tw {
                                let p_idx = (dt * th + lpy) * tw + lpx;
                                let patch = &tile_packed[p_idx * 3072..(p_idx + 1) * 3072];
                                for f_sub in 0..VIT_PATCH_T {
                                    let f_local = dt * VIT_PATCH_T + f_sub;
                                    if f_local < keep_start {
                                        continue;
                                    }
                                    let f_out = f_local - keep_start;
                                    for dy in 0..VIT_PATCH_S {
                                        let ty = lpy * VIT_PATCH_S + dy;
                                        let gy = py0 + ty;
                                        let wy = feather_y[ty];
                                        for dx in 0..VIT_PATCH_S {
                                            let tx = lpx * VIT_PATCH_S + dx;
                                            let gx = px0 + tx;
                                            let w = wy * feather_x[tx];
                                            let dst_base = ((f_out * out_h + gy) * out_w + gx) * 3;
                                            for ch in 0..3 {
                                                let v_idx =
                                                    ((ch * VIT_PATCH_T + f_sub) * VIT_PATCH_S + dy)
                                                        * VIT_PATCH_S
                                                        + dx;
                                                accum_rgb[dst_base + ch] += patch[v_idx] * w;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for f_out in 0..kept {
                let mut rgba = vec![255u8; out_h * out_w * 4];
                for p in 0..(out_h * out_w) {
                    let inv_w = 1.0 / accum_w[p].max(1e-6);
                    let src = (f_out * out_h * out_w + p) * 3;
                    for ch in 0..3 {
                        let v = ((accum_rgb[src + ch] * inv_w + 1.0) * 0.5).clamp(0.0, 1.0);
                        rgba[p * 4 + ch] = (v * 255.0).round() as u8;
                    }
                }
                all_frames.push(ImageBuffer::new(out_w as u32, out_h as u32, rgba)?);
            }
            t0 += ct;
        }
        stream.synchronize()?;
        Ok(all_frames)
    }

    fn load_vit_heads(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        c: usize,
    ) -> Result<VitDecoderHeads> {
        let post_w = load_1x1_as_linear(&self.weights, "post_quant_conv", c, c)?;
        let x_embed = self.load_resident_linear(ops, stream, "decoder.x_embedder", VIT_DIM, c)?;
        let reg_bytes =
            load_fp16_as_bf16_bytes_multiple(&self.weights, "decoder.register_tokens", VIT_DIM)?;
        let num_reg = reg_bytes.len() / (VIT_DIM * 2);
        let reg_gpu = GpuBuffer::from_bytes(&reg_bytes)?;
        let norm_out_w = GpuBuffer::from_bytes(&load_fp16_as_bf16_bytes_checked(
            &self.weights,
            "decoder.norm_out.weight",
            VIT_DIM,
        )?)?;
        let norm_out_b = GpuBuffer::from_bytes(&load_fp16_as_bf16_bytes_checked(
            &self.weights,
            "decoder.norm_out.bias",
            VIT_DIM,
        )?)?;
        let proj_out = self.load_resident_linear(ops, stream, "decoder.proj_out", 3072, VIT_DIM)?;
        Ok(VitDecoderHeads {
            post_w,
            x_embed,
            reg_gpu,
            num_reg,
            norm_out_w,
            norm_out_b,
            proj_out,
        })
    }

    fn load_resident_linear(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<LoadedLinear> {
        let mut linear =
            LoadedLinear::load_checked(&self.weights, prefix, out_features, in_features)?;
        convert_linear_to_bf16(ops, stream, &mut linear.weight)?;
        Ok(linear)
    }

    fn estimate_vit_block_bytes(&self, layer_idx: usize) -> usize {
        let p = format!("decoder.transformer_blocks.{layer_idx}");
        let linears = vec![
            format!("{p}.attn.to_qkv"),
            format!("{p}.attn.to_out"),
            format!("{p}.ff.w1"),
            format!("{p}.ff.w2"),
        ];
        let extras = vec![
            format!("{p}.norm1.weight"),
            format!("{p}.scale1"),
            format!("{p}.norm2.weight"),
            format!("{p}.scale2"),
        ];
        estimate_staged_bytes(&self.weights, &linears, &extras)
    }

    fn stage_vit_block(&self, slot: &mut StagingSlot, layer_idx: usize) -> Result<StagedVitBlock> {
        let p = format!("decoder.transformer_blocks.{layer_idx}");
        let n1 = slot.stage_bytes(&load_fp16_as_bf16_bytes_checked(
            &self.weights,
            &format!("{p}.norm1.weight"),
            VIT_DIM,
        )?)?;
        let s1 = slot.stage_bytes(&load_fp16_as_bf16_bytes_checked(
            &self.weights,
            &format!("{p}.scale1"),
            VIT_DIM,
        )?)?;
        let qkv_w = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.attn.to_qkv"),
            3 * VIT_DIM,
            VIT_DIM,
        )?;
        let out_w = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.attn.to_out"),
            VIT_DIM,
            VIT_DIM,
        )?;
        let n2 = slot.stage_bytes(&load_fp16_as_bf16_bytes_checked(
            &self.weights,
            &format!("{p}.norm2.weight"),
            VIT_DIM,
        )?)?;
        let s2 = slot.stage_bytes(&load_fp16_as_bf16_bytes_checked(
            &self.weights,
            &format!("{p}.scale2"),
            VIT_DIM,
        )?)?;
        let w1 = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.ff.w1"),
            2 * VIT_FFN_DIM,
            VIT_DIM,
        )?;
        let w2 =
            slot.stage_linear_checked(&self.weights, &format!("{p}.ff.w2"), VIT_DIM, VIT_FFN_DIM)?;
        Ok(StagedVitBlock {
            n1,
            s1,
            qkv_w,
            out_w,
            n2,
            s2,
            w1,
            w2,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tile_packed(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        heads: &VitDecoderHeads,
        resident: &[ResidentVitBlock],
        staging: Option<&mut DoubleBufferedStaging>,
        latents_thwc: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
    ) -> Result<Vec<f32>> {
        let num_patches = lt * lh * lw;
        let c = self.cfg.latent_channels;

        // 1. Un-normalize + post_quant_conv + x_embedder directly into `hidden[0..num_patches]`.
        let mut unnorm = vec![0f32; num_patches * c];
        for p in 0..num_patches {
            for ch in 0..c {
                unnorm[p * c + ch] =
                    latents_thwc[p * c + ch] * self.cfg.latents_std[ch] + self.cfg.latents_mean[ch];
            }
        }
        let num_reg = heads.num_reg;
        let num_suffix = num_reg + 1;
        let total_tokens = num_patches + num_suffix;
        let hidden = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;

        let z_in = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&unnorm))?;
        let z_post = GpuBuffer::alloc(num_patches * c * 2)?;
        let patch_bytes = num_patches * VIT_DIM * 2;
        let reg_bytes = num_reg * VIT_DIM * 2;
        let cls_bytes = VIT_DIM * 2;
        unsafe {
            linear.forward(
                ops,
                stream,
                &heads.post_w.weight,
                z_in.ptr(),
                z_post.ptr(),
                num_patches,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &heads.x_embed.weight,
                z_post.ptr(),
                hidden.ptr(),
                num_patches,
                &[],
            )?;
            // 2. Append 4 register tokens + 1 zero CLS token on GPU (zero host roundtrip).
            hidden.ptr().offset(patch_bytes).copy_from_device_async(
                heads.reg_gpu.ptr(),
                reg_bytes,
                stream,
            )?;
            hidden
                .ptr()
                .offset(patch_bytes + reg_bytes)
                .zero_async(cls_bytes, stream)?;
        }

        // 3. Build 3D RoPE (`rope_dim_ratio = 0.75`, `rope_theta = 100.0`, `use_angle = True`,
        // `length_normalized` coords in `(-1, 1)`, non-interleaved split-half on dims `0..48`).
        let (cos_h, sin_h) = build_vit3d_rope(lt, lh, lw, num_suffix);
        let cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        // 4. Execute all 36 ViT3D decoder blocks (resident or double-buffered async streamed).
        let norm_buf = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;
        let qkv_buf = GpuBuffer::alloc(total_tokens * 3 * VIT_DIM * 2)?;
        let q_buf = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;
        let k_buf = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;
        let v_buf = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;
        let attn_buf = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;
        let proj_buf = GpuBuffer::alloc(total_tokens * VIT_DIM * 2)?;
        let ffn_gu = GpuBuffer::alloc(total_tokens * 2 * VIT_FFN_DIM * 2)?;
        let ffn_act = GpuBuffer::alloc(total_tokens * VIT_FFN_DIM * 2)?;

        for block in resident {
            dispatch_vit_decoder_block(
                ops,
                linear,
                stream,
                &block.weights,
                total_tokens,
                &hidden,
                &norm_buf,
                &qkv_buf,
                &q_buf,
                &k_buf,
                &v_buf,
                &attn_buf,
                &proj_buf,
                &ffn_gu,
                &ffn_act,
                cos_gpu.ptr(),
                sin_gpu.ptr(),
            )?;
        }
        if let Some(staging) = staging {
            let first_layer = resident.len();
            let slot = staging.begin_pack(0)?;
            let mut block = self.stage_vit_block(slot, first_layer)?;
            staging.commit_copy(0)?;
            for i in first_layer..VIT_LAYERS {
                let cur_slot = (i - first_layer) & 1;
                staging.begin_compute(cur_slot, stream)?;
                dispatch_vit_decoder_block(
                    ops,
                    linear,
                    stream,
                    &block,
                    total_tokens,
                    &hidden,
                    &norm_buf,
                    &qkv_buf,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    &attn_buf,
                    &proj_buf,
                    &ffn_gu,
                    &ffn_act,
                    cos_gpu.ptr(),
                    sin_gpu.ptr(),
                )?;
                staging.end_compute(cur_slot, stream)?;
                if i + 1 < VIT_LAYERS {
                    let next_slot = cur_slot ^ 1;
                    let slot = staging.begin_pack(next_slot)?;
                    block = self.stage_vit_block(slot, i + 1)?;
                    staging.commit_copy(next_slot)?;
                }
            }
        }

        // 5. `decoder.norm_out` (LayerNorm) -> `decoder.proj_out` (`2048 -> 3072`) on `:num_patches`.
        let patches_bf16 = GpuBuffer::alloc(num_patches * 3072 * 2)?;
        let patches_f32 = GpuBuffer::alloc(num_patches * 3072 * 4)?;
        unsafe {
            ops.layernorm_bf16(
                stream,
                &LayerNormArgs {
                    x: hidden.ptr(),
                    weight: Some(heads.norm_out_w.ptr()),
                    bias: Some(heads.norm_out_b.ptr()),
                    out: norm_buf.ptr(),
                    rows: num_patches as u32,
                    dim: VIT_DIM as u32,
                    eps: 1e-5,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &heads.proj_out.weight,
                norm_buf.ptr(),
                patches_bf16.ptr(),
                num_patches,
                &[],
            )?;
            ops.bf16_to_f32(
                stream,
                patches_bf16.ptr(),
                patches_f32.ptr(),
                (num_patches * 3072) as u64,
            )?;
        }
        // Single synchronization per tile keeps `z_in`/`z_post` and all tile scratch live until complete.
        stream.synchronize()?;
        drop((z_in, z_post));
        patches_f32.read_f32(num_patches * 3072)
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_resblock(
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
        let h1 = self.groupnorm_silu(ops, stream, x, &format!("{prefix}.norm1"), cin, h, w)?;
        let h2 = self.conv3d(
            ops,
            linear,
            stream,
            &h1,
            &format!("{prefix}.conv1"),
            cin,
            cout,
            1,
            h,
            w,
            1,
            h,
            w,
            1,
            1,
        )?;
        let h3 = self.groupnorm_silu(ops, stream, &h2, &format!("{prefix}.norm2"), cout, h, w)?;
        let out = self.conv3d(
            ops,
            linear,
            stream,
            &h3,
            &format!("{prefix}.conv2"),
            cout,
            cout,
            1,
            h,
            w,
            1,
            h,
            w,
            1,
            1,
        )?;
        let elems = (cout * h * w) as u64;
        if self
            .weights
            .contains(&format!("{prefix}.nin_shortcut.weight"))
        {
            let skip = self.conv3d_1x1(
                ops,
                linear,
                stream,
                x,
                &format!("{prefix}.nin_shortcut"),
                cin,
                cout,
                1,
                h,
                w,
            )?;
            unsafe {
                ops.scale_add_f32(stream, skip.ptr(), out.ptr(), 1.0, elems)?;
            }
            stream.synchronize()?;
        } else {
            unsafe {
                ops.scale_add_f32(stream, x.ptr(), out.ptr(), 1.0, elems)?;
            }
            stream.synchronize()?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn groupnorm_silu(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<GpuBuffer> {
        let wt = load_f16_as_f32_gpu_checked(&self.weights, &format!("{prefix}.weight"), c)?;
        let bs = load_f16_as_f32_gpu_checked(&self.weights, &format!("{prefix}.bias"), c)?;
        let out = GpuBuffer::alloc(c * h * w * 4)?;
        unsafe {
            ops.groupnorm_3d_f32(
                stream,
                &GroupNorm3dArgs {
                    x: x.ptr(),
                    weight: Some(wt.ptr()),
                    bias: Some(bs.ptr()),
                    out: out.ptr(),
                    c: c as u32,
                    t: 1,
                    h: h as u32,
                    w: w as u32,
                    groups: 32,
                    eps: 1e-6,
                    t_isolated: true,
                    apply_silu: true,
                },
            )?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3d(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        tin: usize,
        hin: usize,
        win: usize,
        tout: usize,
        hout: usize,
        wout: usize,
        sh: usize,
        sw: usize,
    ) -> Result<GpuBuffer> {
        let expected_w = cout
            .checked_mul(cin)
            .and_then(|n| n.checked_mul(27))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "conv3d weight size overflow".into(),
            })?;
        let bs = load_f16_as_f32_gpu_checked(&self.weights, &format!("{prefix}.bias"), cout)?;
        let out = GpuBuffer::alloc(cout * tout * hout * wout * 4)?;

        // For single-frame (`T = 1`) causal `3x3x3` conv (`pt_left = 2`), only temporal kernel
        // slice `dt == 2` touches `it == 0`. Use Tensor-Core 2D im2col + cuBLASLt BF16 GEMM.
        let k_dim = cin * 9;
        if tin == 1 && tout == 1 && sh == sw && cout >= 8 && cout % 8 == 0 && k_dim % 8 == 0 {
            let full_w = read_float_tensor_elems(
                &self.weights,
                &format!("{prefix}.weight"),
                Some(expected_w),
            )?;
            let mut slice_dt2 = Vec::with_capacity(cout * k_dim);
            for oc in 0..cout {
                for ic in 0..cin {
                    let base = (oc * cin + ic) * 27 + 18; // dt = 2 slice (`2 * 9 = 18`)
                    slice_dt2.extend_from_slice(&full_w[base..base + 9]);
                }
            }
            let wt_bf16 = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&slice_dt2))?;
            let lin_w = MediaLinearWeight {
                out_features: cout,
                in_features: k_dim,
                data: wt_bf16.ptr(),
                bias_bf16: None,
                bias_f32: Some(bs.ptr()),
                encoding: MediaWeightEncoding::Bf16,
            };
            let hw_out = hout * wout;
            let pad = if sh > 1 { 0 } else { 1 };
            let max_chunk_bytes = 64usize << 20;
            let pix_chunk = (max_chunk_bytes / (k_dim.max(cout) * 2)).clamp(1, hw_out);
            let col_buf = GpuBuffer::alloc(pix_chunk * k_dim * 2)?;
            let y_buf = GpuBuffer::alloc(pix_chunk * cout * 2)?;
            let mut pix_off = 0usize;
            while pix_off < hw_out {
                let count = (hw_out - pix_off).min(pix_chunk);
                unsafe {
                    ops.im2col_2d_f32_to_bf16(
                        stream,
                        x.ptr(),
                        col_buf.ptr(),
                        cin as u32,
                        hin as u32,
                        win as u32,
                        3,
                        sh as u32,
                        pad as u32,
                        wout as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                    linear.forward(ops, stream, &lin_w, col_buf.ptr(), y_buf.ptr(), count, &[])?;
                    ops.bf16_hwc_to_chw_f32(
                        stream,
                        y_buf.ptr(),
                        out.ptr(),
                        cout as u32,
                        hw_out as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                }
                pix_off += count;
            }
            stream.synchronize()?;
            return Ok(out);
        }

        let wt =
            load_f16_as_f32_gpu_checked(&self.weights, &format!("{prefix}.weight"), expected_w)?;
        unsafe {
            ops.conv3d_f32(
                stream,
                &Conv3dArgs {
                    x: x.ptr(),
                    weight: wt.ptr(),
                    bias: Some(bs.ptr()),
                    out: out.ptr(),
                    cin: cin as u32,
                    cout: cout as u32,
                    tin: tin as u32,
                    hin: hin as u32,
                    win: win as u32,
                    tout: tout as u32,
                    hout: hout as u32,
                    wout: wout as u32,
                    kt: 3,
                    kh: 3,
                    kw: 3,
                    st: 1,
                    sh: sh as u32,
                    sw: sw as u32,
                    pt_left: 2, // causal temporal pad
                    ph: if sh > 1 { 0 } else { 1 },
                    pw: if sw > 1 { 0 } else { 1 },
                    reflect_spatial: false,
                },
            )?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv3d_1x1(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<GpuBuffer> {
        let expected_w = cout
            .checked_mul(cin)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "conv3d 1x1 weight size overflow".into(),
            })?;
        let bs = load_f16_as_f32_gpu_checked(&self.weights, &format!("{prefix}.bias"), cout)?;
        let out = GpuBuffer::alloc(cout * t * h * w * 4)?;

        if t == 1 && cout >= 8 && cout % 8 == 0 && cin % 8 == 0 {
            let wt_bf16 = GpuBuffer::from_bytes(&load_fp16_as_bf16_bytes_checked(
                &self.weights,
                &format!("{prefix}.weight"),
                expected_w,
            )?)?;
            let lin_w = MediaLinearWeight {
                out_features: cout,
                in_features: cin,
                data: wt_bf16.ptr(),
                bias_bf16: None,
                bias_f32: Some(bs.ptr()),
                encoding: MediaWeightEncoding::Bf16,
            };
            let hw = h * w;
            let max_chunk_bytes = 64usize << 20;
            let pix_chunk = (max_chunk_bytes / (cin.max(cout) * 2)).clamp(1, hw);
            let col_buf = GpuBuffer::alloc(pix_chunk * cin * 2)?;
            let y_buf = GpuBuffer::alloc(pix_chunk * cout * 2)?;
            let mut pix_off = 0usize;
            while pix_off < hw {
                let count = (hw - pix_off).min(pix_chunk);
                unsafe {
                    ops.im2col_2d_f32_to_bf16(
                        stream,
                        x.ptr(),
                        col_buf.ptr(),
                        cin as u32,
                        h as u32,
                        w as u32,
                        1,
                        1,
                        0,
                        w as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                    linear.forward(ops, stream, &lin_w, col_buf.ptr(), y_buf.ptr(), count, &[])?;
                    ops.bf16_hwc_to_chw_f32(
                        stream,
                        y_buf.ptr(),
                        out.ptr(),
                        cout as u32,
                        hw as u32,
                        pix_off as u32,
                        count as u32,
                    )?;
                }
                pix_off += count;
            }
            stream.synchronize()?;
            return Ok(out);
        }

        let wt =
            load_f16_as_f32_gpu_checked(&self.weights, &format!("{prefix}.weight"), expected_w)?;
        unsafe {
            ops.conv3d_f32(
                stream,
                &Conv3dArgs {
                    x: x.ptr(),
                    weight: wt.ptr(),
                    bias: Some(bs.ptr()),
                    out: out.ptr(),
                    cin: cin as u32,
                    cout: cout as u32,
                    tin: t as u32,
                    hin: h as u32,
                    win: w as u32,
                    tout: t as u32,
                    hout: h as u32,
                    wout: w as u32,
                    kt: 1,
                    kh: 1,
                    kw: 1,
                    st: 1,
                    sh: 1,
                    sw: 1,
                    pt_left: 0,
                    ph: 0,
                    pw: 0,
                    reflect_spatial: false,
                },
            )?;
        }
        stream.synchronize()?;
        Ok(out)
    }
}

struct VitDecoderHeads {
    post_w: LoadedLinear,
    x_embed: LoadedLinear,
    reg_gpu: GpuBuffer,
    num_reg: usize,
    norm_out_w: GpuBuffer,
    norm_out_b: GpuBuffer,
    proj_out: LoadedLinear,
}

struct ResidentVitBlock {
    weights: StagedVitBlock,
    _storage: GpuBuffer,
}

struct StagedVitBlock {
    n1: DevicePtr,
    s1: DevicePtr,
    qkv_w: MediaLinearWeight,
    out_w: MediaLinearWeight,
    n2: DevicePtr,
    s2: DevicePtr,
    w1: MediaLinearWeight,
    w2: MediaLinearWeight,
}

impl StagedVitBlock {
    fn relocated(self, destination: DevicePtr) -> Self {
        let offset = |ptr: DevicePtr| destination.offset((ptr.0 - self.n1.0) as usize);
        let linear = |mut weight: MediaLinearWeight| {
            weight.data = offset(weight.data);
            weight.bias_bf16 = weight.bias_bf16.map(offset);
            weight.bias_f32 = weight.bias_f32.map(offset);
            weight.encoding = match weight.encoding {
                MediaWeightEncoding::Int8Channelwise {
                    scales,
                    convrot_256,
                } => MediaWeightEncoding::Int8Channelwise {
                    scales: offset(scales),
                    convrot_256,
                },
                MediaWeightEncoding::Nvfp4 {
                    scales,
                    tensor_scale,
                    nibble_swap,
                    input_scale,
                    svd_branch,
                } => MediaWeightEncoding::Nvfp4 {
                    scales: offset(scales),
                    tensor_scale,
                    nibble_swap,
                    input_scale: input_scale.map(|(ptr, multiply)| (offset(ptr), multiply)),
                    svd_branch: svd_branch.map(|branch| LoraBranch {
                        a: offset(branch.a),
                        b: offset(branch.b),
                        ..branch
                    }),
                },
                dense @ (MediaWeightEncoding::Bf16
                | MediaWeightEncoding::Fp16
                | MediaWeightEncoding::F32
                | MediaWeightEncoding::Fp8Tensorwise { .. }) => dense,
            };
            weight
        };
        Self {
            n1: destination,
            s1: offset(self.s1),
            qkv_w: linear(self.qkv_w),
            out_w: linear(self.out_w),
            n2: offset(self.n2),
            s2: offset(self.s2),
            w1: linear(self.w1),
            w2: linear(self.w2),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_vit_decoder_block(
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    blk: &StagedVitBlock,
    tokens: usize,
    hidden: &GpuBuffer,
    norm_buf: &GpuBuffer,
    qkv_buf: &GpuBuffer,
    q_buf: &GpuBuffer,
    k_buf: &GpuBuffer,
    v_buf: &GpuBuffer,
    attn_buf: &GpuBuffer,
    proj_buf: &GpuBuffer,
    ffn_gu: &GpuBuffer,
    ffn_act: &GpuBuffer,
    cos_ptr: DevicePtr,
    sin_ptr: DevicePtr,
) -> Result<()> {
    unsafe {
        ops.rmsnorm(
            stream,
            RmsNormArgs {
                x: hidden.ptr(),
                weight: blk.n1,
                out: norm_buf.ptr(),
                rows: tokens as u32,
                dim: VIT_DIM as u32,
                eps: 1e-5,
            },
        )?;
        linear.forward(
            ops,
            stream,
            &blk.qkv_w,
            norm_buf.ptr(),
            qkv_buf.ptr(),
            tokens,
            &[],
        )?;
        ops.split_qkv_per_head_bf16(
            stream,
            qkv_buf.ptr(),
            q_buf.ptr(),
            k_buf.ptr(),
            v_buf.ptr(),
            tokens as u32,
            VIT_HEADS as u32,
            VIT_HEAD_DIM as u32,
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            q_buf.ptr(),
            None,
            tokens as u32,
            VIT_HEADS as u32,
            VIT_HEAD_DIM as u32,
            1e-5,
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            k_buf.ptr(),
            None,
            tokens as u32,
            VIT_HEADS as u32,
            VIT_HEAD_DIM as u32,
            1e-5,
        )?;
        let rq = RopeTableArgs {
            x: q_buf.ptr(),
            cos_table: cos_ptr,
            sin_table: sin_ptr,
            tokens: tokens as u32,
            heads: VIT_HEADS as u32,
            head_dim: VIT_HEAD_DIM as u32,
            rot_half: 24,
            interleaved: false,
        };
        ops.rope_table_bf16(stream, &rq)?;
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: k_buf.ptr(),
                ..rq
            },
        )?;
        ops.dense_sdpa_bf16(
            stream,
            &DenseSdpaArgs {
                q: q_buf.ptr(),
                k: k_buf.ptr(),
                v: v_buf.ptr(),
                out: attn_buf.ptr(),
                q_len: tokens as u32,
                kv_len: tokens as u32,
                q_heads: VIT_HEADS as u32,
                kv_heads: VIT_HEADS as u32,
                head_dim: VIT_HEAD_DIM as u32,
                scale: 1.0 / (VIT_HEAD_DIM as f32).sqrt(),
                mask: AttentionMaskMode::Bidirectional,
            },
        )?;
        linear.forward(
            ops,
            stream,
            &blk.out_w,
            attn_buf.ptr(),
            proj_buf.ptr(),
            tokens,
            &[],
        )?;
        ops.scaled_residual_add_bf16(
            stream,
            hidden.ptr(),
            proj_buf.ptr(),
            blk.s1,
            tokens as u32,
            VIT_DIM as u32,
        )?;

        ops.rmsnorm(
            stream,
            RmsNormArgs {
                x: hidden.ptr(),
                weight: blk.n2,
                out: norm_buf.ptr(),
                rows: tokens as u32,
                dim: VIT_DIM as u32,
                eps: 1e-5,
            },
        )?;
        linear.forward(
            ops,
            stream,
            &blk.w1,
            norm_buf.ptr(),
            ffn_gu.ptr(),
            tokens,
            &[],
        )?;
        ops.swiglu_fused_bf16(
            stream,
            ffn_gu.ptr(),
            ffn_act.ptr(),
            tokens as u32,
            VIT_FFN_DIM as u32,
            true,
        )?;
        linear.forward(
            ops,
            stream,
            &blk.w2,
            ffn_act.ptr(),
            proj_buf.ptr(),
            tokens,
            &[],
        )?;
        ops.scaled_residual_add_bf16(
            stream,
            hidden.ptr(),
            proj_buf.ptr(),
            blk.s2,
            tokens as u32,
            VIT_DIM as u32,
        )?;
    }
    Ok(())
}

fn convert_linear_to_bf16(
    ops: &KernelOps,
    stream: &Stream,
    weight: &mut MediaLinearWeight,
) -> Result<()> {
    if matches!(weight.encoding, MediaWeightEncoding::Fp16) {
        let elements = (weight.out_features as u64) * (weight.in_features as u64);
        unsafe { ops.fp16_to_bf16(stream, weight.data, weight.data, elements)? };
        weight.encoding = MediaWeightEncoding::Bf16;
    }
    Ok(())
}

fn build_vit3d_rope(lt: usize, lh: usize, lw: usize, num_suffix: usize) -> (Vec<f32>, Vec<f32>) {
    // Exact `RotaryEmbeddingND(dim=48, rotary_base=100.0, n_dim=3, use_angle=True)` +
    // `create_token_ids(..., id_type="length_normalized")`:
    //   coords(i, n) = 2 * ((i + 0.5) / n) - 1   in (-1, 1)
    //   angle = 2 * pi * coord * (100^(-d / 8))  for d in 0..8, flattened [t, y, x] -> 24 pairs.
    // Suffix tokens (4 register + 1 zero CLS) have id = [0, 0, 0] -> cos = 1, sin = 0.
    let axis_pairs = 8usize;
    let total_pairs = 24usize;
    let theta = 100.0f64;
    let angle_scale = 2.0 * std::f64::consts::PI;
    let inv_freq: Vec<f64> = (0..axis_pairs)
        .map(|i| angle_scale / theta.powf(i as f64 / axis_pairs as f64))
        .collect();
    let total = lt * lh * lw + num_suffix;
    let mut cos = vec![1.0f32; total * total_pairs];
    let mut sin = vec![0.0f32; total * total_pairs];

    let norm_coord =
        |idx: usize, len: usize| -> f64 { 2.0 * ((idx as f64 + 0.5) / (len as f64)) - 1.0 };

    let mut tok = 0usize;
    for t in 0..lt {
        let ct = norm_coord(t, lt);
        for y in 0..lh {
            let cy = norm_coord(y, lh);
            for x in 0..lw {
                let cx = norm_coord(x, lw);
                let base = tok * total_pairs;
                for d in 0..axis_pairs {
                    let at = ct * inv_freq[d];
                    let ay = cy * inv_freq[d];
                    let ax = cx * inv_freq[d];
                    cos[base + d] = at.cos() as f32;
                    sin[base + d] = at.sin() as f32;
                    cos[base + axis_pairs + d] = ay.cos() as f32;
                    sin[base + axis_pairs + d] = ay.sin() as f32;
                    cos[base + 2 * axis_pairs + d] = ax.cos() as f32;
                    sin[base + 2 * axis_pairs + d] = ax.sin() as f32;
                }
                tok += 1;
            }
        }
    }
    (cos, sin)
}

fn split_latent_tiles(total: usize, tile: usize, min_overlap: usize) -> Vec<(usize, usize)> {
    if total <= tile {
        return vec![(0, total)];
    }
    let step = tile.saturating_sub(min_overlap).max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    loop {
        if start + tile >= total {
            out.push((total - tile, tile));
            break;
        }
        out.push((start, tile));
        start += step;
    }
    out
}

fn build_feather_1d(len: usize, blend_left: bool, blend_right: bool, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    let ramp = overlap.min(len / 2);
    if ramp == 0 {
        return w;
    }
    if blend_left {
        for (i, slot) in w.iter_mut().take(ramp).enumerate() {
            *slot = (i as f32 + 0.5) / ramp as f32;
        }
    }
    if blend_right {
        for i in 0..ramp {
            let v = (i as f32 + 0.5) / ramp as f32;
            w[len - 1 - i] = w[len - 1 - i].min(v);
        }
    }
    w
}

fn load_1x1_as_linear(
    weights: &WeightIndex,
    prefix: &str,
    out_c: usize,
    in_c: usize,
) -> Result<LoadedLinear> {
    let expected_w = out_c
        .checked_mul(in_c)
        .ok_or_else(|| EngineError::InvalidWeight {
            name: format!("{prefix}.weight"),
            detail: "1x1 linear weight size overflow".into(),
        })?;
    let w_bf16 = load_fp16_as_bf16_bytes_checked(weights, &format!("{prefix}.weight"), expected_w)?;
    let b_bf16 = load_fp16_as_bf16_bytes_checked(weights, &format!("{prefix}.bias"), out_c)?;
    let wb = GpuBuffer::from_bytes(&w_bf16)?;
    let bb = GpuBuffer::from_bytes(&b_bf16)?;
    let w_ptr = wb.ptr();
    let b_ptr = bb.ptr();
    Ok(LoadedLinear::from_parts(
        ion_kernels::linear::MediaLinearWeight {
            out_features: out_c,
            in_features: in_c,
            data: w_ptr,
            bias_bf16: Some(b_ptr),
            bias_f32: None,
            encoding: ion_kernels::linear::MediaWeightEncoding::Bf16,
        },
        vec![wb, bb],
    ))
}

fn read_float_tensor_elems(
    weights: &WeightIndex,
    key: &str,
    expected_elems: Option<usize>,
) -> Result<Vec<f32>> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let elem_bytes = match info.dtype {
        ion_model::Dtype::F16 | ion_model::Dtype::Bf16 => 2usize,
        ion_model::Dtype::F32 => 4usize,
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("expected F16/BF16/F32 tensor, got {other:?}"),
            });
        }
    };
    let shape_elems: usize = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("shape overflow for {:?}", info.shape),
        })?;
    let expected_bytes =
        shape_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: "tensor byte size overflow".into(),
            })?;
    if bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "tensor byte length {} != expected {} for {:?} {:?}",
                bytes.len(),
                expected_bytes,
                info.dtype,
                info.shape
            ),
        });
    }
    if let Some(expected) = expected_elems
        && shape_elems != expected
    {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected {expected} elements, got {shape_elems} (shape {:?})",
                info.shape
            ),
        });
    }
    let vals = match info.dtype {
        ion_model::Dtype::F16 => fp16_bytes_to_f32(bytes),
        ion_model::Dtype::Bf16 => crate::media::streaming::bf16_bytes_to_f32(bytes),
        ion_model::Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => unreachable!(),
    };
    Ok(vals)
}

fn load_fp16_as_bf16_bytes_checked(
    weights: &WeightIndex,
    key: &str,
    expected_elems: usize,
) -> Result<Vec<u8>> {
    let vals = read_float_tensor_elems(weights, key, Some(expected_elems))?;
    Ok(f32_to_bf16_bytes(&vals))
}

fn load_fp16_as_bf16_bytes_multiple(
    weights: &WeightIndex,
    key: &str,
    stride: usize,
) -> Result<Vec<u8>> {
    let vals = read_float_tensor_elems(weights, key, None)?;
    if vals.is_empty() || stride == 0 || vals.len() % stride != 0 {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected non-empty multiple of {stride} elements, got {}",
                vals.len()
            ),
        });
    }
    Ok(f32_to_bf16_bytes(&vals))
}

fn load_f16_as_f32_gpu_checked(
    weights: &WeightIndex,
    key: &str,
    expected_elems: usize,
) -> Result<GpuBuffer> {
    let vals = read_float_tensor_elems(weights, key, Some(expected_elems))?;
    GpuBuffer::from_f32(&vals)
}

fn rgba_to_rgb_chw_f32(img: &ImageBuffer) -> Vec<f32> {
    let hw = (img.width as usize) * (img.height as usize);
    let mut out = vec![0f32; 3 * hw];
    for p in 0..hw {
        for c in 0..3 {
            out[c * hw + p] = (img.rgba[p * 4 + c] as f32 / 255.0) * 2.0 - 1.0;
        }
    }
    out
}
