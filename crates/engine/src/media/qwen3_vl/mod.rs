//! Parameterized `Qwen3-VL` multimodal text/vision encoder shared by
//! `Qwen-Image-2.1` (8B, 36 layers, INT8 ConvRot) and `MiniMax-H3` (32B,
//! 50 layers, NVFP4-AWQ).
//!
//! Streams one transformer layer at a time into GPU VRAM so even the 15.69 GB
//! `Qwen3-VL-32B` encoder runs in under ~1.2 GB peak VRAM on an RTX 5080.

pub mod mrope;
pub mod vision;

use std::path::Path;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{AttentionMaskMode, DenseSdpaArgs, RmsNormArgs, RopeTableArgs};
use ion_model::{Dtype, QuantScheme, Qwen3VlConfig, Tokenizer, WeightIndex, tensor_quant_scheme};

use crate::error::{EngineError, Result};
use crate::media::ImageBuffer;
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, StagingSlot, estimate_staged_bytes,
};

use self::mrope::{build_mrope_tables, build_qwen3vl_positions};
use self::vision::{EncodedImage, ImageNormalization, encode_image_vit_with_normalization};

/// Prompt formatting mode for Qwen3-VL conditioning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen3VlPromptStyle {
    /// `Qwen-Image-2.1`: system prompt dropped from output, pre-final-norm hidden states.
    QwenImage21,
    /// `MiniMax-H3`: raw prompt + optional vision tags, final-layer hidden states.
    MiniMaxH3,
    /// `Ideogram-4.6-dev` text-to-image: 13-layer interleaved hidden states with assistant header.
    Ideogram46T2i,
    /// `Ideogram-4.6-dev` image-to-image: 13-layer interleaved hidden states without assistant header.
    Ideogram46I2i,
}

/// Output of one Qwen3-VL encoding pass.
#[derive(Clone, Debug)]
pub struct Qwen3VlOutput {
    /// Row-major `[seq_len, hidden_size]` BF16 hidden states.
    pub hidden_bf16: Vec<u8>,
    pub seq_len: usize,
    pub hidden_size: usize,
    /// True at `<|image_pad|>` positions in `hidden_bf16` (used by Qwen-Image-2.1).
    pub image_pad_mask: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PromptCacheKey {
    prompt: String,
    style: Qwen3VlPromptStyle,
    image_dims: Vec<(u32, u32)>,
    images_hash: u128,
}

impl PromptCacheKey {
    fn new(prompt: &str, images: &[ImageBuffer], style: Qwen3VlPromptStyle) -> Self {
        let image_dims = images.iter().map(|img| (img.width, img.height)).collect();
        let images_hash = hash_images_128(images);
        Self {
            prompt: prompt.to_owned(),
            style,
            image_dims,
            images_hash,
        }
    }
}

fn hash_images_128(images: &[ImageBuffer]) -> u128 {
    // Two independent 64-bit FNV-1a lanes with distinct offsets/primes over all RGBA bytes.
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0xaf63_dc4c_8601_ec8c;
    for img in images {
        for b in img
            .width
            .to_le_bytes()
            .into_iter()
            .chain(img.height.to_le_bytes())
        {
            h1 = (h1 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01e5);
        }
        // Hash 8 bytes at a time for fast hashing of multi-megapixel reference images.
        let mut chunks = img.rgba.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            h1 = (h1 ^ word).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ word.rotate_left(29)).wrapping_mul(0x0000_0100_0000_01e5);
        }
        for &b in chunks.remainder() {
            h1 = (h1 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01e5);
        }
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

/// Bounded host-RAM LRU cache for Qwen3-VL prompt (+ conditioning image) embeddings.
pub struct PromptCache {
    capacity: usize,
    entries: std::collections::VecDeque<(PromptCacheKey, Qwen3VlOutput)>,
}

impl PromptCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: std::collections::VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(
        &mut self,
        prompt: &str,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
    ) -> Option<Qwen3VlOutput> {
        let key = PromptCacheKey::new(prompt, images, style);
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let entry = self.entries.remove(pos)?;
        let val = entry.1.clone();
        self.entries.push_front(entry);
        Some(val)
    }

    pub fn insert(
        &mut self,
        prompt: &str,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
        val: Qwen3VlOutput,
    ) {
        let key = PromptCacheKey::new(prompt, images, style);
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        self.entries.push_front((key, val));
        while self.entries.len() > self.capacity {
            self.entries.pop_back();
        }
    }
}

/// Layer-streamed Qwen3-VL encoder runtime.
pub struct Qwen3VlEncoder {
    cfg: Qwen3VlConfig,
    tokenizer: Tokenizer,
    image_normalization: ImageNormalization,
    weights: WeightIndex,
    effective_layers: usize,
    visual_prefix: &'static str,
    text_prefix: &'static str,
}

impl Qwen3VlEncoder {
    pub fn open(
        cfg: Qwen3VlConfig,
        tokenizer_path: &Path,
        weight_paths: &[std::path::PathBuf],
        num_layers_override: Option<usize>,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)?;
        let image_normalization = ImageNormalization::load(tokenizer_path)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let effective_layers = cfg.effective_text_layers(num_layers_override);
        let visual_prefix = if weights.contains("model.visual.patch_embed.proj.weight") {
            "model.visual."
        } else {
            "visual."
        };
        let text_prefix =
            if weights.contains("model.language_model.layers.0.input_layernorm.weight") {
                "model.language_model."
            } else {
                "model."
            };
        Ok(Self {
            cfg,
            tokenizer,
            image_normalization,
            weights,
            effective_layers,
            visual_prefix,
            text_prefix,
        })
    }

    pub fn config(&self) -> &Qwen3VlConfig {
        &self.cfg
    }

    /// Encodes `prompt` and optional `images` on GPU via `ops` and `linear`,
    /// releasing all temporary GPU buffers before returning.
    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompt: &str,
        images: &[ImageBuffer],
        style: Qwen3VlPromptStyle,
    ) -> Result<Qwen3VlOutput> {
        let mut encoded_imgs = Vec::with_capacity(images.len());
        for img in images {
            encoded_imgs.push(encode_image_vit_with_normalization(
                &self.cfg.vision_config,
                &self.weights,
                self.visual_prefix,
                ops,
                linear,
                stream,
                img,
                self.image_normalization,
            )?);
        }

        let (token_ids, drop_prefix) = self.build_token_sequence(prompt, &encoded_imgs, style);
        let seq_len = token_ids.len();
        let h_dim = self.cfg.text_config.hidden_size;

        // 1. Gather token embeddings (supports BF16 and INT8 per-row quantized tables).
        let mut hidden = self.embed_tokens(ops, stream, &token_ids)?;

        // 2. Replace `<|image_pad|>` slots with ViT merged features.
        let image_positions =
            self.inject_visual_tokens(stream, &mut hidden, &token_ids, &encoded_imgs)?;

        // 3. Build 3D MRoPE tables.
        let grids: Vec<(usize, usize, usize)> = encoded_imgs
            .iter()
            .map(|e| (e.grid_t, e.merged_h, e.merged_w))
            .collect();
        let pos3d = build_qwen3vl_positions(&token_ids, self.cfg.image_token_id, &grids);
        let (mrope_section, interleaved) = self
            .cfg
            .text_config
            .rope_scaling
            .as_ref()
            .map_or(([24, 20, 20], true), |r| {
                (r.mrope_section, r.mrope_interleaved)
            });
        let (cos_h, sin_h) = build_mrope_tables(
            &pos3d,
            self.cfg.text_config.head_dim,
            self.cfg.text_config.rope_theta,
            mrope_section,
            interleaved,
        );
        let cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        // 4. Double-buffered async pinned-host -> VRAM streaming across all text layers:
        //    prefetch layer `i + 1` on `copy_stream` while GPU computes layer `i`.
        let tc = &self.cfg.text_config;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;

        let norm_buf = GpuBuffer::alloc(seq_len * h_dim * 2)?;
        let q_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let k_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let v_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let attn_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let proj_buf = GpuBuffer::alloc(seq_len * h_dim * 2)?;
        let gate_buf = GpuBuffer::alloc(seq_len * tc.intermediate_size * 2)?;
        let up_buf = GpuBuffer::alloc(seq_len * tc.intermediate_size * 2)?;

        if self.effective_layers > 0 {
            let slot_bytes = self.text_staging_slot_bytes(self.effective_layers);
            let mut staging = DoubleBufferedStaging::new(slot_bytes)?;
            let mut cur_layer = {
                let slot = staging.begin_pack(0)?;
                let w = self.stage_text_layer(slot, 0)?;
                staging.commit_copy(0)?;
                w
            };

            for layer_idx in 0..self.effective_layers {
                let cur_slot = layer_idx & 1;
                staging.begin_compute(cur_slot, stream)?;
                self.dispatch_text_layer(
                    ops,
                    linear,
                    stream,
                    &cur_layer,
                    seq_len,
                    &hidden,
                    &norm_buf,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    &attn_buf,
                    &proj_buf,
                    &gate_buf,
                    &up_buf,
                    cos_gpu.ptr(),
                    sin_gpu.ptr(),
                )?;
                staging.end_compute(cur_slot, stream)?;

                // Overlap packing + PCIe DMA of layer `i + 1` while GPU computes layer `i`.
                let next_layer = if layer_idx + 1 < self.effective_layers {
                    let next_slot = cur_slot ^ 1;
                    let slot = staging.begin_pack(next_slot)?;
                    let w = self.stage_text_layer(slot, layer_idx + 1)?;
                    staging.commit_copy(next_slot)?;
                    Some(w)
                } else {
                    None
                };

                // DeepStack injection: add deepstack visual features into image_pad positions
                // after layers 0, 1, 2 (one per `deepstack_visual_indexes` entry).
                if layer_idx < self.cfg.vision_config.deepstack_visual_indexes.len()
                    && !image_positions.is_empty()
                {
                    self.add_deepstack_layer(
                        stream,
                        &mut hidden,
                        &image_positions,
                        &encoded_imgs,
                        layer_idx,
                    )?;
                }

                if let Some(nl) = next_layer {
                    cur_layer = nl;
                }
            }
            staging.finish(stream)?;
        }

        // Apply final RMSNorm only for MiniMax-H3 when `model.norm.weight` is present;
        // Qwen-Image-2.1 specifically bypasses `text_model.norm` (diffusers hook).
        let final_norm_key = format!("{}norm.weight", self.text_prefix);
        if style == Qwen3VlPromptStyle::MiniMaxH3 {
            if let Some(nw) = load_optional_bf16_vec(&self.weights, &final_norm_key, h_dim)? {
                unsafe {
                    ops.rmsnorm(
                        stream,
                        RmsNormArgs {
                            x: hidden.ptr(),
                            weight: nw.ptr(),
                            out: norm_buf.ptr(),
                            rows: seq_len as u32,
                            dim: h_dim as u32,
                            eps: tc.rms_norm_eps,
                        },
                    )?;
                }
                stream.synchronize()?;
                let raw = norm_buf.read_to_vec(seq_len * h_dim * 2)?;
                return Ok(slice_output(
                    raw,
                    &token_ids,
                    drop_prefix,
                    h_dim,
                    self.cfg.image_token_id,
                ));
            }
        }

        stream.synchronize()?;
        let raw = hidden.read_to_vec(seq_len * h_dim * 2)?;
        Ok(slice_output(
            raw,
            &token_ids,
            drop_prefix,
            h_dim,
            self.cfg.image_token_id,
        ))
    }

    /// Encodes a prompt for `Ideogram-4.6-dev`: taps 13 intermediate layers
    /// (`(0, 3, 6, ..., 33, 35)`) and packs them in exact `(seq_len, hidden_size, num_taps)`
    /// order (`permute(1, 2, 3, 0)` from `(num_taps, B, L, H)` -> `[seq_len, 53248]` BF16).
    pub fn encode_ideogram46_taps(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompt: &str,
        add_generation_prompt: bool,
        tap_layers: &[usize],
    ) -> Result<Qwen3VlOutput> {
        let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
        if add_generation_prompt {
            text.push_str("<|im_start|>assistant\n");
        }
        let mut token_ids = self.tokenizer.encode(&text);
        if token_ids.is_empty() {
            token_ids.push(self.cfg.text_config.bos_token_id.unwrap_or(151_643));
        }
        if token_ids.len() > 2048 {
            token_ids.truncate(2048);
        }
        let seq_len = token_ids.len();
        let tc = &self.cfg.text_config;
        let h_dim = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let max_tap = tap_layers.iter().copied().max().unwrap_or(0);
        if max_tap >= self.effective_layers {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/config.json".into(),
                detail: format!(
                    "Qwen3-VL has {} layers, need at least {} for Ideogram-4.6 taps",
                    self.effective_layers,
                    max_tap + 1
                ),
            });
        }

        let hidden = self.embed_tokens(ops, stream, &token_ids)?;
        let pos3d: Vec<[i32; 3]> = (0..seq_len)
            .map(|i| [i as i32, i as i32, i as i32])
            .collect();
        let (mrope_section, interleaved) =
            tc.rope_scaling.as_ref().map_or(([24, 20, 20], true), |r| {
                (r.mrope_section, r.mrope_interleaved)
            });
        let (cos_h, sin_h) = build_mrope_tables(
            &pos3d,
            tc.head_dim,
            tc.rope_theta,
            mrope_section,
            interleaved,
        );
        let cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        let norm_buf = GpuBuffer::alloc(seq_len * h_dim * 2)?;
        let q_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let k_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let v_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let attn_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let proj_buf = GpuBuffer::alloc(seq_len * h_dim * 2)?;
        let gate_buf = GpuBuffer::alloc(seq_len * tc.intermediate_size * 2)?;
        let up_buf = GpuBuffer::alloc(seq_len * tc.intermediate_size * 2)?;

        let layers_to_run = max_tap + 1;
        let slot_bytes = self.text_staging_slot_bytes(layers_to_run);
        let mut staging = DoubleBufferedStaging::new(slot_bytes)?;
        let mut cur_layer = {
            let slot = staging.begin_pack(0)?;
            let w = self.stage_text_layer(slot, 0)?;
            staging.commit_copy(0)?;
            w
        };

        let mut captured: std::collections::HashMap<usize, Vec<u8>> =
            std::collections::HashMap::with_capacity(tap_layers.len());

        for layer_idx in 0..layers_to_run {
            let cur_slot = layer_idx & 1;
            staging.begin_compute(cur_slot, stream)?;
            self.dispatch_text_layer(
                ops,
                linear,
                stream,
                &cur_layer,
                seq_len,
                &hidden,
                &norm_buf,
                &q_buf,
                &k_buf,
                &v_buf,
                &attn_buf,
                &proj_buf,
                &gate_buf,
                &up_buf,
                cos_gpu.ptr(),
                sin_gpu.ptr(),
            )?;
            staging.end_compute(cur_slot, stream)?;

            let next_layer = if layer_idx + 1 < layers_to_run {
                let next_slot = cur_slot ^ 1;
                let slot = staging.begin_pack(next_slot)?;
                let w = self.stage_text_layer(slot, layer_idx + 1)?;
                staging.commit_copy(next_slot)?;
                Some(w)
            } else {
                None
            };

            if tap_layers.contains(&layer_idx) {
                stream.synchronize()?;
                captured.insert(layer_idx, hidden.read_to_vec(seq_len * h_dim * 2)?);
            }

            if let Some(nl) = next_layer {
                cur_layer = nl;
            }
        }
        staging.finish(stream)?;

        // Pack in exact `(seq_len, hidden_size, num_taps)` BF16 order matching
        // `torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(B, L, -1)`.
        let num_taps = tap_layers.len();
        let ordered_taps: Vec<&[u8]> = tap_layers
            .iter()
            .map(|idx| captured[idx].as_slice())
            .collect();
        let mut packed = Vec::with_capacity(seq_len * h_dim * num_taps * 2);
        for tok in 0..seq_len {
            let tok_base = tok * h_dim;
            for h in 0..h_dim {
                let byte_off = (tok_base + h) * 2;
                for tap in &ordered_taps {
                    packed.push(tap[byte_off]);
                    packed.push(tap[byte_off + 1]);
                }
            }
        }

        Ok(Qwen3VlOutput {
            hidden_bf16: packed,
            seq_len,
            hidden_size: h_dim * num_taps,
            image_pad_mask: vec![false; seq_len],
        })
    }

    fn build_token_sequence(
        &self,
        prompt: &str,
        imgs: &[EncodedImage],
        style: Qwen3VlPromptStyle,
    ) -> (Vec<u32>, usize) {
        let safe_prompt = if prompt.is_empty() { " " } else { prompt };
        match style {
            Qwen3VlPromptStyle::QwenImage21 => {
                let sys =
                    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
                let sys_tokens = self.tokenizer.encode(sys);
                let mut ids = sys_tokens.clone();
                ids.extend(self.tokenizer.encode("<|im_start|>user\n"));
                for (i, img) in imgs.iter().enumerate() {
                    ids.extend(self.tokenizer.encode(&format!("<image{}>", i + 1)));
                    ids.push(self.cfg.vision_start_token_id);
                    ids.extend(std::iter::repeat_n(
                        self.cfg.image_token_id,
                        img.merged_tokens(),
                    ));
                    ids.push(self.cfg.vision_end_token_id);
                }
                ids.extend(self.tokenizer.encode(safe_prompt));
                ids.extend(self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"));
                (ids, sys_tokens.len())
            }
            Qwen3VlPromptStyle::MiniMaxH3
            | Qwen3VlPromptStyle::Ideogram46T2i
            | Qwen3VlPromptStyle::Ideogram46I2i => {
                let mut ids = Vec::new();
                for (i, img) in imgs.iter().enumerate() {
                    ids.extend(self.tokenizer.encode(&format!("<Picture {}>", i + 1)));
                    ids.push(self.cfg.vision_start_token_id);
                    ids.extend(std::iter::repeat_n(
                        self.cfg.image_token_id,
                        img.merged_tokens(),
                    ));
                    ids.push(self.cfg.vision_end_token_id);
                }
                let cleaned = safe_prompt.replace("\\(", "(").replace("\\)", ")");
                ids.extend(self.tokenizer.encode(&cleaned));
                if ids.is_empty() {
                    ids.push(self.cfg.text_config.bos_token_id.unwrap_or(151_643));
                }
                (ids, 0)
            }
        }
    }

    fn embed_tokens(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        token_ids: &[u32],
    ) -> Result<GpuBuffer> {
        let key = format!("{}embed_tokens.weight", self.text_prefix);
        let (info, bytes) = self
            .weights
            .tensor(&key)
            .ok_or_else(|| EngineError::MissingWeight(key.clone()))?;
        let seq = token_ids.len();
        let h_dim = self.cfg.text_config.hidden_size;
        if info.shape.len() != 2 || info.shape[1] as usize != h_dim || info.shape[0] == 0 {
            return Err(EngineError::InvalidWeight {
                name: key,
                detail: format!(
                    "expected 2D embed_tokens [vocab, {h_dim}], got shape {:?}",
                    info.shape
                ),
            });
        }
        let vocab = info.shape[0] as usize;
        for &tid in token_ids {
            if (tid as usize) >= vocab {
                return Err(EngineError::InvalidTokenId {
                    token: tid,
                    vocab_size: vocab as u32,
                });
            }
        }
        let out = GpuBuffer::alloc(seq * h_dim * 2)?;

        match info.dtype {
            Dtype::I8 => {
                let expected_table_bytes =
                    vocab
                        .checked_mul(h_dim)
                        .ok_or_else(|| EngineError::InvalidWeight {
                            name: key.clone(),
                            detail: "INT8 embed_tokens size overflow".into(),
                        })?;
                if bytes.len() != expected_table_bytes {
                    return Err(EngineError::InvalidWeight {
                        name: key,
                        detail: format!(
                            "INT8 embed_tokens {} bytes != expected {expected_table_bytes}",
                            bytes.len()
                        ),
                    });
                }
                let sc_key = format!("{}embed_tokens.weight_scale", self.text_prefix);
                let (sc_info, sc_bytes) = self
                    .weights
                    .tensor(&sc_key)
                    .ok_or_else(|| EngineError::MissingWeight(sc_key.clone()))?;
                let expected_sc_bytes =
                    vocab
                        .checked_mul(4)
                        .ok_or_else(|| EngineError::InvalidWeight {
                            name: sc_key.clone(),
                            detail: "embed_tokens weight_scale size overflow".into(),
                        })?;
                if sc_info.dtype != Dtype::F32 || sc_bytes.len() != expected_sc_bytes {
                    return Err(EngineError::InvalidWeight {
                        name: sc_key,
                        detail: format!(
                            "expected F32[{vocab}] weight_scale ({expected_sc_bytes} bytes), got {:?} ({} bytes)",
                            sc_info.dtype,
                            sc_bytes.len()
                        ),
                    });
                }
                let mut rows = Vec::with_capacity(seq * h_dim);
                let mut scales = Vec::with_capacity(seq * 4);
                for &id in token_ids {
                    let row = id as usize;
                    rows.extend_from_slice(&bytes[row * h_dim..(row + 1) * h_dim]);
                    scales.extend_from_slice(&sc_bytes[row * 4..(row + 1) * 4]);
                }
                let table_gpu = GpuBuffer::from_bytes(&rows)?;
                let sc_gpu = GpuBuffer::from_bytes(&scales)?;
                let indices: Vec<u32> = (0..seq as u32).collect();
                let ids_gpu = GpuBuffer::from_u32(&indices)?;
                let embed_prefix = format!("{}embed_tokens", self.text_prefix);
                let needs_convrot = matches!(
                    tensor_quant_scheme(&self.weights, &embed_prefix),
                    QuantScheme::Int8Tensorwise {
                        convrot_group_size: Some(256),
                    }
                );
                if needs_convrot && h_dim % 256 != 0 {
                    return Err(EngineError::InvalidWeight {
                        name: embed_prefix,
                        detail: format!("ConvRot-256 requires hidden_size % 256 == 0, got {h_dim}"),
                    });
                }
                unsafe {
                    ops.int8_embed_gather(
                        stream,
                        table_gpu.ptr(),
                        sc_gpu.ptr(),
                        ids_gpu.ptr(),
                        out.ptr(),
                        seq as u32,
                        h_dim as u32,
                    )?;
                    if needs_convrot {
                        ops.fwht_256_bf16(stream, out.ptr(), out.ptr(), seq as u32, h_dim as u32)?;
                    }
                }
                stream.synchronize()?;
            }
            Dtype::Bf16 => {
                let row_bytes = h_dim * 2;
                let expected_table_bytes =
                    vocab
                        .checked_mul(row_bytes)
                        .ok_or_else(|| EngineError::InvalidWeight {
                            name: key.clone(),
                            detail: "BF16 embed_tokens size overflow".into(),
                        })?;
                if bytes.len() != expected_table_bytes {
                    return Err(EngineError::InvalidWeight {
                        name: key,
                        detail: format!(
                            "BF16 embed_tokens {} bytes != expected {expected_table_bytes}",
                            bytes.len()
                        ),
                    });
                }
                // Host-side gather for BF16 embeddings avoids staging a 1.2 GB table in VRAM.
                let mut gathered = Vec::with_capacity(seq * row_bytes);
                for &tid in token_ids {
                    let start = (tid as usize) * row_bytes;
                    gathered.extend_from_slice(&bytes[start..start + row_bytes]);
                }
                out.write_from_host_on_stream(stream, &gathered)?;
            }
            ref other => {
                return Err(EngineError::InvalidWeight {
                    name: key,
                    detail: format!(
                        "unsupported embed_tokens dtype {other:?} (expected I8 or BF16)"
                    ),
                });
            }
        }
        Ok(out)
    }

    fn inject_visual_tokens(
        &self,
        stream: &Stream,
        hidden: &mut GpuBuffer,
        token_ids: &[u32],
        imgs: &[EncodedImage],
    ) -> Result<Vec<usize>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let positions: Vec<usize> = token_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &tid)| (tid == self.cfg.image_token_id).then_some(i))
            .collect();
        let h_dim = self.cfg.text_config.hidden_size;
        let row_bytes = h_dim * 2;
        stream.synchronize()?;
        let mut host = hidden.read_to_vec(token_ids.len() * row_bytes)?;
        let mut cursor = 0usize;
        for img in imgs {
            let count = img.merged_tokens();
            for j in 0..count {
                if let Some(&pos) = positions.get(cursor) {
                    let src = &img.merged_bf16[j * row_bytes..(j + 1) * row_bytes];
                    host[pos * row_bytes..(pos + 1) * row_bytes].copy_from_slice(src);
                }
                cursor += 1;
            }
        }
        hidden.write_from_host_on_stream(stream, &host)?;
        Ok(positions)
    }

    fn add_deepstack_layer(
        &self,
        stream: &Stream,
        hidden: &mut GpuBuffer,
        positions: &[usize],
        imgs: &[EncodedImage],
        ds_idx: usize,
    ) -> Result<()> {
        let h_dim = self.cfg.text_config.hidden_size;
        let row_bytes = h_dim * 2;
        stream.synchronize()?;
        let total_rows = hidden.bytes() / row_bytes;
        let mut host = hidden.read_to_vec(total_rows * row_bytes)?;
        let mut cursor = 0usize;
        for img in imgs {
            let Some(ds_bytes) = img.deepstack_bf16.get(ds_idx) else {
                continue;
            };
            for j in 0..img.merged_tokens() {
                if let Some(&pos) = positions.get(cursor) {
                    add_bf16_row_inplace(
                        &mut host[pos * row_bytes..(pos + 1) * row_bytes],
                        &ds_bytes[j * row_bytes..(j + 1) * row_bytes],
                    );
                }
                cursor += 1;
            }
        }
        hidden.write_from_host_on_stream(stream, &host)?;
        Ok(())
    }

    fn text_staging_slot_bytes(&self, layers: usize) -> usize {
        (0..layers)
            .map(|idx| self.estimate_text_layer_bytes(idx))
            .max()
            .unwrap_or(0)
    }

    fn estimate_text_layer_bytes(&self, layer_idx: usize) -> usize {
        let p = format!("{}layers.{layer_idx}", self.text_prefix);
        let linears = vec![
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
            format!("{p}.self_attn.o_proj"),
            format!("{p}.mlp.gate_proj"),
            format!("{p}.mlp.up_proj"),
            format!("{p}.mlp.down_proj"),
        ];
        let extras = vec![
            format!("{p}.input_layernorm.weight"),
            format!("{p}.self_attn.q_norm.weight"),
            format!("{p}.self_attn.k_norm.weight"),
            format!("{p}.post_attention_layernorm.weight"),
        ];
        estimate_staged_bytes(&self.weights, &linears, &extras)
    }

    fn stage_text_layer(
        &self,
        slot: &mut StagingSlot,
        layer_idx: usize,
    ) -> Result<StagedTextLayer> {
        let tc = &self.cfg.text_config;
        let p = format!("{}layers.{layer_idx}", self.text_prefix);
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;

        let in_norm = slot.stage_bf16_vec_checked(
            &self.weights,
            &format!("{p}.input_layernorm.weight"),
            tc.hidden_size,
        )?;
        let q_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.self_attn.q_proj"),
            q_dim,
            tc.hidden_size,
        )?;
        let k_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.self_attn.k_proj"),
            kv_dim,
            tc.hidden_size,
        )?;
        let v_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.self_attn.v_proj"),
            kv_dim,
            tc.hidden_size,
        )?;
        let o_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.self_attn.o_proj"),
            tc.hidden_size,
            q_dim,
        )?;
        let q_norm = slot.stage_optional_bf16_vec(
            &self.weights,
            &format!("{p}.self_attn.q_norm.weight"),
            tc.head_dim,
        )?;
        let k_norm = slot.stage_optional_bf16_vec(
            &self.weights,
            &format!("{p}.self_attn.k_norm.weight"),
            tc.head_dim,
        )?;
        let post_norm = slot.stage_bf16_vec_checked(
            &self.weights,
            &format!("{p}.post_attention_layernorm.weight"),
            tc.hidden_size,
        )?;
        let gate_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.mlp.gate_proj"),
            tc.intermediate_size,
            tc.hidden_size,
        )?;
        let up_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.mlp.up_proj"),
            tc.intermediate_size,
            tc.hidden_size,
        )?;
        let down_proj = slot.stage_linear_checked(
            &self.weights,
            &format!("{p}.mlp.down_proj"),
            tc.hidden_size,
            tc.intermediate_size,
        )?;

        Ok(StagedTextLayer {
            in_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            post_norm,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_text_layer(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        layer: &StagedTextLayer,
        seq_len: usize,
        hidden: &GpuBuffer,
        norm_buf: &GpuBuffer,
        q_buf: &GpuBuffer,
        k_buf: &GpuBuffer,
        v_buf: &GpuBuffer,
        attn_buf: &GpuBuffer,
        proj_buf: &GpuBuffer,
        gate_buf: &GpuBuffer,
        up_buf: &GpuBuffer,
        cos_ptr: DevicePtr,
        sin_ptr: DevicePtr,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: layer.in_norm,
                    out: norm_buf.ptr(),
                    rows: seq_len as u32,
                    dim: tc.hidden_size as u32,
                    eps: tc.rms_norm_eps,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &layer.q_proj,
                norm_buf.ptr(),
                q_buf.ptr(),
                seq_len,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &layer.k_proj,
                norm_buf.ptr(),
                k_buf.ptr(),
                seq_len,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &layer.v_proj,
                norm_buf.ptr(),
                v_buf.ptr(),
                seq_len,
                &[],
            )?;

            if let Some(qn) = layer.q_norm {
                ops.head_rmsnorm_bf16(
                    stream,
                    q_buf.ptr(),
                    Some(qn),
                    seq_len as u32,
                    tc.num_attention_heads as u32,
                    tc.head_dim as u32,
                    tc.rms_norm_eps,
                )?;
            }
            if let Some(kn) = layer.k_norm {
                ops.head_rmsnorm_bf16(
                    stream,
                    k_buf.ptr(),
                    Some(kn),
                    seq_len as u32,
                    tc.num_key_value_heads as u32,
                    tc.head_dim as u32,
                    tc.rms_norm_eps,
                )?;
            }
            ops.rope_table_bf16(
                stream,
                &RopeTableArgs {
                    x: q_buf.ptr(),
                    cos_table: cos_ptr,
                    sin_table: sin_ptr,
                    tokens: seq_len as u32,
                    heads: tc.num_attention_heads as u32,
                    head_dim: tc.head_dim as u32,
                    rot_half: (tc.head_dim / 2) as u32,
                    interleaved: false,
                },
            )?;
            ops.rope_table_bf16(
                stream,
                &RopeTableArgs {
                    x: k_buf.ptr(),
                    cos_table: cos_ptr,
                    sin_table: sin_ptr,
                    tokens: seq_len as u32,
                    heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    rot_half: (tc.head_dim / 2) as u32,
                    interleaved: false,
                },
            )?;
            ops.dense_sdpa_bf16(
                stream,
                &DenseSdpaArgs {
                    q: q_buf.ptr(),
                    k: k_buf.ptr(),
                    v: v_buf.ptr(),
                    out: attn_buf.ptr(),
                    q_len: seq_len as u32,
                    kv_len: seq_len as u32,
                    q_heads: tc.num_attention_heads as u32,
                    kv_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    scale: 1.0 / (tc.head_dim as f32).sqrt(),
                    mask: AttentionMaskMode::Causal { q_offset: 0 },
                },
            )?;
            linear.forward(
                ops,
                stream,
                &layer.o_proj,
                attn_buf.ptr(),
                proj_buf.ptr(),
                seq_len,
                &[],
            )?;
            ops.add_inplace(
                stream,
                hidden.ptr(),
                proj_buf.ptr(),
                (seq_len * tc.hidden_size) as u32,
            )?;

            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: layer.post_norm,
                    out: norm_buf.ptr(),
                    rows: seq_len as u32,
                    dim: tc.hidden_size as u32,
                    eps: tc.rms_norm_eps,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &layer.gate_proj,
                norm_buf.ptr(),
                gate_buf.ptr(),
                seq_len,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &layer.up_proj,
                norm_buf.ptr(),
                up_buf.ptr(),
                seq_len,
                &[],
            )?;
            ops.swiglu_pair_bf16(
                stream,
                gate_buf.ptr(),
                up_buf.ptr(),
                gate_buf.ptr(),
                (seq_len * tc.intermediate_size) as u64,
            )?;
            linear.forward(
                ops,
                stream,
                &layer.down_proj,
                gate_buf.ptr(),
                proj_buf.ptr(),
                seq_len,
                &[],
            )?;
            ops.add_inplace(
                stream,
                hidden.ptr(),
                proj_buf.ptr(),
                (seq_len * tc.hidden_size) as u32,
            )?;
        }
        Ok(())
    }
}

struct StagedTextLayer {
    in_norm: DevicePtr,
    q_proj: MediaLinearWeight,
    k_proj: MediaLinearWeight,
    v_proj: MediaLinearWeight,
    o_proj: MediaLinearWeight,
    q_norm: Option<DevicePtr>,
    k_norm: Option<DevicePtr>,
    post_norm: DevicePtr,
    gate_proj: MediaLinearWeight,
    up_proj: MediaLinearWeight,
    down_proj: MediaLinearWeight,
}

fn slice_output(
    raw: Vec<u8>,
    token_ids: &[u32],
    drop_prefix: usize,
    hidden_size: usize,
    image_token_id: u32,
) -> Qwen3VlOutput {
    let start = drop_prefix.min(token_ids.len());
    let row_bytes = hidden_size * 2;
    let hidden_bf16 = raw[start * row_bytes..].to_vec();
    let image_pad_mask = token_ids[start..]
        .iter()
        .map(|&t| t == image_token_id)
        .collect();
    Qwen3VlOutput {
        hidden_bf16,
        seq_len: token_ids.len() - start,
        hidden_size,
        image_pad_mask,
    }
}

fn load_optional_bf16_vec(
    weights: &WeightIndex,
    key: &str,
    expected_len: usize,
) -> Result<Option<GpuBuffer>> {
    if weights.tensor(key).is_none() {
        return Ok(None);
    }
    Ok(Some(crate::media::streaming::load_bf16_vec_checked(
        weights,
        key,
        expected_len,
    )?))
}

fn add_bf16_row_inplace(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
        let a = f32::from_bits((u16::from_le_bytes([d[0], d[1]]) as u32) << 16);
        let b = f32::from_bits((u16::from_le_bytes([s[0], s[1]]) as u32) << 16);
        let sum = a + b;
        let bits = sum
            .to_bits()
            .wrapping_add(0x7FFF + ((sum.to_bits() >> 16) & 1));
        d.copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
}
