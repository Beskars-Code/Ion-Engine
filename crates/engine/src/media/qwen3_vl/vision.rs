//! 27-layer `Qwen3-VL` Vision Transformer (BF16) with 2D RoPE, 2x2 spatial
//! patch merging, and DeepStack multi-level visual features (`[8, 16, 24]`).

use std::io::ErrorKind;
use std::path::Path;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{AttentionMaskMode, DenseSdpaArgs, LayerNormArgs, RopeTableArgs};
use ion_model::{Dtype, ModelError, Qwen3VlVisionConfig, WeightIndex};

use super::mrope::build_vision_2d_rope;
use crate::error::{EngineError, Result};
use crate::media::ImageBuffer;
use crate::media::codec::resize_image;
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, bf16_bytes_to_f32,
    estimate_staged_bytes, f32_to_bf16_bytes, load_bf16_vec_checked,
};

#[derive(Clone, Copy, serde::Deserialize)]
#[serde(default)]
pub(super) struct ImageNormalization {
    image_mean: [f32; 3],
    image_std: [f32; 3],
}

impl Default for ImageNormalization {
    fn default() -> Self {
        Self {
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        }
    }
}

impl ImageNormalization {
    pub(super) fn load(tokenizer_path: &Path) -> Result<Self> {
        let path = tokenizer_path.with_file_name("preprocessor_config.json");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(source) if source.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(source) => return Err(ModelError::Io { path, source }.into()),
        };
        let config: Self = serde_json::from_slice(&bytes).map_err(|source| ModelError::Json {
            path: path.clone(),
            source,
        })?;
        if config.image_mean.iter().any(|v| !v.is_finite())
            || config.image_std.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(ModelError::InvalidConfig(format!(
                "{} requires finite image_mean and finite, positive image_std values",
                path.display()
            ))
            .into());
        }
        Ok(config)
    }
}

/// Visual embeddings produced for one input image.
pub struct EncodedImage {
    /// Merged visual tokens `[merged_tokens, out_hidden_size]` in BF16 bytes.
    pub merged_bf16: Vec<u8>,
    /// DeepStack features at `[8, 16, 24]`, each `[merged_tokens, out_hidden_size]` BF16.
    pub deepstack_bf16: Vec<Vec<u8>>,
    pub grid_t: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl EncodedImage {
    pub fn merged_tokens(&self) -> usize {
        self.grid_t * self.merged_h * self.merged_w
    }
}

/// Encodes one input image through the 27-layer Qwen3-VL ViT on GPU.
pub fn encode_image_vit(
    cfg: &Qwen3VlVisionConfig,
    weights: &WeightIndex,
    prefix: &str,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    image: &ImageBuffer,
) -> Result<EncodedImage> {
    encode_image_vit_with_normalization(
        cfg,
        weights,
        prefix,
        ops,
        linear,
        stream,
        image,
        ImageNormalization::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_image_vit_with_normalization(
    cfg: &Qwen3VlVisionConfig,
    weights: &WeightIndex,
    prefix: &str,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    image: &ImageBuffer,
    normalization: ImageNormalization,
) -> Result<EncodedImage> {
    let unit = (cfg.patch_size * cfg.spatial_merge_size) as u32;
    let (tw, th) = smart_resize_dims(image.width, image.height, unit, 384 * 384, 768 * 768);
    let resized = resize_image(image, tw, th)?;
    let grid_h = (th as usize) / cfg.patch_size;
    let grid_w = (tw as usize) / cfg.patch_size;
    let num_patches = grid_h * grid_w;
    let merge = cfg.spatial_merge_size;

    let patches_bf16 = extract_patches_bf16(
        &resized,
        cfg.patch_size,
        cfg.temporal_patch_size,
        merge,
        normalization,
    );
    let patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
    let d = cfg.hidden_size;

    // 1. Patch projection `[num_patches, patch_dim] -> [num_patches, d]`.
    let patch_in = GpuBuffer::from_bytes(&patches_bf16)?;
    let mut hidden = GpuBuffer::alloc(num_patches * d * 2)?;
    let proj_w = load_patch_proj(weights, prefix, d, patch_dim)?;
    unsafe {
        linear.forward(
            ops,
            stream,
            &proj_w.weight,
            patch_in.ptr(),
            hidden.ptr(),
            num_patches,
            &[],
        )?;
    }
    stream.synchronize()?;
    drop(proj_w);
    drop(patch_in);

    // 2. Add bilinearly interpolated 2D `pos_embed.weight`.
    let pos_bf16 = interpolate_pos_embed(weights, prefix, cfg, grid_h, grid_w, merge)?;
    let pos_gpu = GpuBuffer::from_bytes(&pos_bf16)?;
    unsafe {
        ops.add_inplace(
            stream,
            hidden.ptr(),
            pos_gpu.ptr(),
            (num_patches * d) as u32,
        )?;
    }
    stream.synchronize()?;
    drop(pos_gpu);

    // 3. Build 2D vision RoPE tables.
    let head_dim = d / cfg.num_heads;
    let (cos_host, sin_host) = build_vision_2d_rope(grid_h, grid_w, merge, head_dim);
    let cos_gpu = GpuBuffer::from_f32(&cos_host)?;
    let sin_gpu = GpuBuffer::from_f32(&sin_host)?;

    // Reusable block scratch buffers.
    let norm_buf = GpuBuffer::alloc(num_patches * d * 2)?;
    let qkv_buf = GpuBuffer::alloc(num_patches * 3 * d * 2)?;
    let attention_dim = if head_dim == 72 {
        cfg.num_heads * 128
    } else {
        d
    };
    let q_buf = GpuBuffer::alloc(num_patches * attention_dim * 2)?;
    let k_buf = GpuBuffer::alloc(num_patches * attention_dim * 2)?;
    let v_buf = GpuBuffer::alloc(num_patches * attention_dim * 2)?;
    let attn_out = GpuBuffer::alloc(num_patches * attention_dim * 2)?;
    let proj_out = GpuBuffer::alloc(num_patches * d * 2)?;
    let mlp_mid = GpuBuffer::alloc(num_patches * cfg.intermediate_size * 2)?;

    let blocks = (0..cfg.depth)
        .map(|layer| VisionBlockKeys::new(&format!("{prefix}blocks.{layer}")))
        .collect::<Vec<_>>();
    let slot_bytes = blocks
        .iter()
        .map(|block| estimate_staged_bytes(weights, &block.linears, &block.norms))
        .max()
        .unwrap_or(0);
    let mut staging = DoubleBufferedStaging::new(slot_bytes)?;
    let mut deepstack_bf16 = Vec::new();
    for (layer_idx, keys) in blocks.iter().enumerate() {
        let slot = layer_idx & 1;
        let block = keys.stage(staging.begin_pack(slot)?, weights, d, cfg.intermediate_size)?;
        staging.commit_copy(slot)?;
        staging.begin_compute(slot, stream)?;
        let computed = run_vit_block(
            cfg,
            &block,
            ops,
            linear,
            stream,
            num_patches,
            &mut hidden,
            &norm_buf,
            &qkv_buf,
            &q_buf,
            &k_buf,
            &v_buf,
            &attn_out,
            &proj_out,
            &mlp_mid,
            cos_gpu.ptr(),
            sin_gpu.ptr(),
        );
        staging.end_compute(slot, stream)?;
        computed?;
        if let Some(ds_idx) = cfg
            .deepstack_visual_indexes
            .iter()
            .position(|&idx| idx == layer_idx)
        {
            let ds_prefix = format!("{prefix}deepstack_merger_list.{ds_idx}");
            let ds_feat = run_merger(
                cfg,
                weights,
                &ds_prefix,
                true,
                ops,
                linear,
                stream,
                hidden.ptr(),
                num_patches,
            )?;
            deepstack_bf16.push(ds_feat);
        }
    }

    let merged_bf16 = run_merger(
        cfg,
        weights,
        &format!("{prefix}merger"),
        false,
        ops,
        linear,
        stream,
        hidden.ptr(),
        num_patches,
    )?;

    stream.synchronize()?;
    Ok(EncodedImage {
        merged_bf16,
        deepstack_bf16,
        grid_t: 1,
        merged_h: grid_h / merge,
        merged_w: grid_w / merge,
    })
}

struct VisionBlockKeys {
    linears: [String; 4],
    norms: [String; 4],
}

impl VisionBlockKeys {
    fn new(prefix: &str) -> Self {
        Self {
            linears: ["attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"]
                .map(|name| format!("{prefix}.{name}")),
            norms: ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"]
                .map(|name| format!("{prefix}.{name}")),
        }
    }

    fn stage(
        &self,
        slot: &mut StagingSlot,
        weights: &WeightIndex,
        dim: usize,
        intermediate: usize,
    ) -> Result<StagedVisionBlock> {
        let [qkv, proj, fc1, fc2] = &self.linears;
        let [n1_w, n1_b, n2_w, n2_b] = &self.norms;
        Ok(StagedVisionBlock {
            qkv: slot.stage_linear_checked(weights, qkv, 3 * dim, dim)?,
            proj: slot.stage_linear_checked(weights, proj, dim, dim)?,
            fc1: slot.stage_linear_checked(weights, fc1, intermediate, dim)?,
            fc2: slot.stage_linear_checked(weights, fc2, dim, intermediate)?,
            n1_w: slot.stage_bf16_vec_checked(weights, n1_w, dim)?,
            n1_b: slot.stage_bf16_vec_checked(weights, n1_b, dim)?,
            n2_w: slot.stage_bf16_vec_checked(weights, n2_w, dim)?,
            n2_b: slot.stage_bf16_vec_checked(weights, n2_b, dim)?,
        })
    }
}

struct StagedVisionBlock {
    qkv: MediaLinearWeight,
    proj: MediaLinearWeight,
    fc1: MediaLinearWeight,
    fc2: MediaLinearWeight,
    n1_w: DevicePtr,
    n1_b: DevicePtr,
    n2_w: DevicePtr,
    n2_b: DevicePtr,
}

#[allow(clippy::too_many_arguments)]
fn run_vit_block(
    cfg: &Qwen3VlVisionConfig,
    block: &StagedVisionBlock,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    num_patches: usize,
    hidden: &mut GpuBuffer,
    norm_buf: &GpuBuffer,
    qkv_buf: &GpuBuffer,
    q_buf: &GpuBuffer,
    k_buf: &GpuBuffer,
    v_buf: &GpuBuffer,
    attn_out: &GpuBuffer,
    proj_out: &GpuBuffer,
    mlp_mid: &GpuBuffer,
    cos_ptr: DevicePtr,
    sin_ptr: DevicePtr,
) -> Result<()> {
    let d = cfg.hidden_size;
    let head_dim = d / cfg.num_heads;

    unsafe {
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: hidden.ptr(),
                weight: Some(block.n1_w),
                bias: Some(block.n1_b),
                out: norm_buf.ptr(),
                rows: num_patches as u32,
                dim: d as u32,
                eps: 1e-6,
            },
        )?;
        linear.forward(
            ops,
            stream,
            &block.qkv,
            norm_buf.ptr(),
            qkv_buf.ptr(),
            num_patches,
            &[],
        )?;
        let attention = if head_dim == 72 {
            ops.vision_attention_d72_bf16(
                stream,
                qkv_buf.ptr(),
                [q_buf.ptr(), k_buf.ptr(), v_buf.ptr(), attn_out.ptr()],
                cos_ptr,
                sin_ptr,
                norm_buf.ptr(),
                num_patches as u32,
                cfg.num_heads as u32,
            )?;
            norm_buf.ptr()
        } else {
            ops.split_qkv_rows_bf16(
                stream,
                qkv_buf.ptr(),
                q_buf.ptr(),
                k_buf.ptr(),
                v_buf.ptr(),
                num_patches as u32,
                d as u32,
            )?;

            let rope_args_q = RopeTableArgs {
                x: q_buf.ptr(),
                cos_table: cos_ptr,
                sin_table: sin_ptr,
                tokens: num_patches as u32,
                heads: cfg.num_heads as u32,
                head_dim: head_dim as u32,
                rot_half: (head_dim / 2) as u32,
                interleaved: false,
            };
            let rope_args_k = RopeTableArgs {
                x: k_buf.ptr(),
                ..rope_args_q
            };
            ops.rope_table_bf16(stream, &rope_args_q)?;
            ops.rope_table_bf16(stream, &rope_args_k)?;
            ops.dense_sdpa_bf16(
                stream,
                &DenseSdpaArgs {
                    q: q_buf.ptr(),
                    k: k_buf.ptr(),
                    v: v_buf.ptr(),
                    out: attn_out.ptr(),
                    q_len: num_patches as u32,
                    kv_len: num_patches as u32,
                    q_heads: cfg.num_heads as u32,
                    kv_heads: cfg.num_heads as u32,
                    head_dim: head_dim as u32,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    mask: AttentionMaskMode::Bidirectional,
                },
            )?;
            attn_out.ptr()
        };
        linear.forward(
            ops,
            stream,
            &block.proj,
            attention,
            proj_out.ptr(),
            num_patches,
            &[],
        )?;
        ops.add_inplace(
            stream,
            hidden.ptr(),
            proj_out.ptr(),
            (num_patches * d) as u32,
        )?;
    }

    unsafe {
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: hidden.ptr(),
                weight: Some(block.n2_w),
                bias: Some(block.n2_b),
                out: norm_buf.ptr(),
                rows: num_patches as u32,
                dim: d as u32,
                eps: 1e-6,
            },
        )?;
        linear.forward(
            ops,
            stream,
            &block.fc1,
            norm_buf.ptr(),
            mlp_mid.ptr(),
            num_patches,
            &[],
        )?;
        ops.gelu_tanh_inplace_bf16(
            stream,
            mlp_mid.ptr(),
            (num_patches * cfg.intermediate_size) as u64,
        )?;
        linear.forward(
            ops,
            stream,
            &block.fc2,
            mlp_mid.ptr(),
            proj_out.ptr(),
            num_patches,
            &[],
        )?;
        ops.add_inplace(
            stream,
            hidden.ptr(),
            proj_out.ptr(),
            (num_patches * d) as u32,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_merger(
    cfg: &Qwen3VlVisionConfig,
    weights: &WeightIndex,
    merger_prefix: &str,
    post_shuffle_norm: bool,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    x_ptr: DevicePtr,
    num_patches: usize,
) -> Result<Vec<u8>> {
    let merge_sq = cfg.spatial_merge_size * cfg.spatial_merge_size;
    let merged_tokens = num_patches / merge_sq;
    let merged_dim = cfg.hidden_size * merge_sq;

    let expected_norm_dim = if post_shuffle_norm {
        merged_dim
    } else {
        cfg.hidden_size
    };
    let (nw, nb) = load_norm_pair(weights, &format!("{merger_prefix}.norm"), expected_norm_dim)?;
    let fc1 = LoadedLinear::load_checked(
        weights,
        &format!("{merger_prefix}.linear_fc1"),
        merged_dim,
        merged_dim,
    )?;
    let fc2 = LoadedLinear::load_checked(
        weights,
        &format!("{merger_prefix}.linear_fc2"),
        cfg.out_hidden_size,
        merged_dim,
    )?;

    let norm_out = GpuBuffer::alloc(num_patches * cfg.hidden_size * 2)?;
    let mid = GpuBuffer::alloc(merged_tokens * merged_dim * 2)?;
    let out = GpuBuffer::alloc(merged_tokens * cfg.out_hidden_size * 2)?;

    let (norm_rows, norm_dim) = if post_shuffle_norm {
        (merged_tokens as u32, merged_dim as u32)
    } else {
        (num_patches as u32, cfg.hidden_size as u32)
    };
    unsafe {
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: x_ptr,
                weight: Some(nw.ptr()),
                bias: Some(nb.ptr()),
                out: norm_out.ptr(),
                rows: norm_rows,
                dim: norm_dim,
                eps: 1e-6,
            },
        )?;
        linear.forward(
            ops,
            stream,
            &fc1.weight,
            norm_out.ptr(),
            mid.ptr(),
            merged_tokens,
            &[],
        )?;
        ops.gelu_tanh_inplace_bf16(stream, mid.ptr(), (merged_tokens * merged_dim) as u64)?;
        linear.forward(
            ops,
            stream,
            &fc2.weight,
            mid.ptr(),
            out.ptr(),
            merged_tokens,
            &[],
        )?;
    }
    stream.synchronize()?;
    out.read_to_vec(merged_tokens * cfg.out_hidden_size * 2)
}

fn load_norm_pair(
    weights: &WeightIndex,
    prefix: &str,
    expected_dim: usize,
) -> Result<(GpuBuffer, GpuBuffer)> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let w = load_bf16_vec_checked(weights, &w_key, expected_dim)?;
    let b = load_bf16_vec_checked(weights, &b_key, expected_dim)?;
    Ok((w, b))
}

fn load_patch_proj(
    weights: &WeightIndex,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) -> Result<LoadedLinear> {
    let w_key = format!("{prefix}patch_embed.proj.weight");
    let b_key = format!("{prefix}patch_embed.proj.bias");
    let (w_info, wb) = weights
        .tensor(&w_key)
        .ok_or_else(|| EngineError::MissingWeight(w_key.clone()))?;
    let expected_elems =
        out_features
            .checked_mul(in_features)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: w_key.clone(),
                detail: "patch_embed.proj dimensions overflow".into(),
            })?;
    let expected_w_bytes =
        expected_elems
            .checked_mul(2)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: w_key.clone(),
                detail: "patch_embed.proj byte size overflow".into(),
            })?;
    let actual_out = w_info.shape.first().copied().unwrap_or(0) as usize;
    let actual_elems: usize = w_info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .unwrap_or(0);
    if w_info.dtype != Dtype::Bf16
        || actual_out != out_features
        || actual_elems != expected_elems
        || wb.len() != expected_w_bytes
    {
        return Err(EngineError::InvalidWeight {
            name: w_key,
            detail: format!(
                "expected BF16 patch_embed [{out_features}, ..] ({expected_w_bytes} bytes), got {:?} shape {:?} ({} bytes)",
                w_info.dtype,
                w_info.shape,
                wb.len()
            ),
        });
    }
    let w_buf = GpuBuffer::from_bytes(wb)?;
    let b_buf = load_bf16_vec_checked(weights, &b_key, out_features)?;
    let w_ptr = w_buf.ptr();
    let b_ptr = b_buf.ptr();
    Ok(LoadedLinear::from_parts(
        MediaLinearWeight {
            out_features,
            in_features,
            data: w_ptr,
            bias_bf16: Some(b_ptr),
            bias_f32: None,
            encoding: MediaWeightEncoding::Bf16,
        },
        vec![w_buf, b_buf],
    ))
}

fn smart_resize_dims(w: u32, h: u32, unit: u32, min_px: u64, max_px: u64) -> (u32, u32) {
    let px = (w as u64) * (h as u64);
    let scale = if px > max_px {
        (max_px as f64 / px as f64).sqrt()
    } else if px < min_px {
        (min_px as f64 / px as f64).sqrt()
    } else {
        1.0
    };
    let nw = (((w as f64 * scale) / unit as f64).round() as u32).max(1) * unit;
    let nh = (((h as f64 * scale) / unit as f64).round() as u32).max(1) * unit;
    (nw, nh)
}

/// Extracts `[num_patches, C * T * P * P]` patches in 2x2 spatial-merge block order.
fn extract_patches_bf16(
    img: &ImageBuffer,
    patch: usize,
    temp_patch: usize,
    merge: usize,
    normalization: ImageNormalization,
) -> Vec<u8> {
    let gh = (img.height as usize) / patch;
    let gw = (img.width as usize) / patch;
    let patch_dim = 3 * temp_patch * patch * patch;
    let mut floats = Vec::with_capacity(gh * gw * patch_dim);

    for bh in 0..(gh / merge) {
        for bw in 0..(gw / merge) {
            for sh in 0..merge {
                for sw in 0..merge {
                    let py0 = (bh * merge + sh) * patch;
                    let px0 = (bw * merge + sw) * patch;
                    for c in 0..3 {
                        for _t in 0..temp_patch {
                            for dy in 0..patch {
                                for dx in 0..patch {
                                    let idx =
                                        ((py0 + dy) * (img.width as usize) + (px0 + dx)) * 4 + c;
                                    let v = (img.rgba[idx] as f32 / 255.0
                                        - normalization.image_mean[c])
                                        / normalization.image_std[c];
                                    floats.push(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    f32_to_bf16_bytes(&floats)
}

fn interpolate_pos_embed(
    weights: &WeightIndex,
    prefix: &str,
    cfg: &Qwen3VlVisionConfig,
    grid_h: usize,
    grid_w: usize,
    merge: usize,
) -> Result<Vec<u8>> {
    let key = format!("{prefix}pos_embed.weight");
    let (_, bytes) = weights
        .tensor(&key)
        .ok_or(EngineError::MissingWeight(key))?;
    let src = bf16_bytes_to_f32(bytes);
    let side = (cfg.num_position_embeddings as f64).sqrt().round() as usize;
    let d = cfg.hidden_size;

    let mut out = vec![0f32; grid_h * grid_w * d];
    let mut tok = 0usize;
    for bh in 0..(grid_h / merge) {
        for bw in 0..(grid_w / merge) {
            for sh in 0..merge {
                for sw in 0..merge {
                    let y =
                        (bh * merge + sh) as f32 * (side - 1) as f32 / (grid_h - 1).max(1) as f32;
                    let x =
                        (bw * merge + sw) as f32 * (side - 1) as f32 / (grid_w - 1).max(1) as f32;
                    let y0 = (y.floor() as usize).min(side - 1);
                    let x0 = (x.floor() as usize).min(side - 1);
                    let y1 = (y0 + 1).min(side - 1);
                    let x1 = (x0 + 1).min(side - 1);
                    let wy = y - y0 as f32;
                    let wx = x - x0 as f32;
                    let dst = &mut out[tok * d..(tok + 1) * d];
                    for k in 0..d {
                        let v00 = src[(y0 * side + x0) * d + k];
                        let v01 = src[(y0 * side + x1) * d + k];
                        let v10 = src[(y1 * side + x0) * d + k];
                        let v11 = src[(y1 * side + x1) * d + k];
                        dst[k] = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                            + wy * ((1.0 - wx) * v10 + wx * v11);
                    }
                    tok += 1;
                }
            }
        }
    }
    Ok(f32_to_bf16_bytes(&out))
}
