//! `QwenImage21Transformer2DModel` (7B single-stream DiT, 32 blocks).
//!
//! Implements:
//! - ComfyUI per-tensor FP8 (`qwen-image-2.1-step90000-FP8-comfy.safetensors`) + BF16
//! - Runtime 4-step Turbo LoRA (`chatrlabs-omni-turbo-4step-fp32.safetensors`),
//!   automatically mapping split `img_mlp.gate_layer` + `img_mlp.proj` onto the
//!   fused `img_mlp.gate_up` projection via strided `LoraBranch::col_offset`
//! - Shared `modulation.1` (`4096 -> 16384`) with `causal_condition = true` (`[t, 0]`)
//! - 3-axis RoPE `[16, 56, 56]` with centered negative spatial coordinates
//! - Block-causal prefix KV cache (`extract` on step 0, `cached` on steps 1..N)

use std::collections::BTreeMap;
use std::path::Path;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{LoraBranch, MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, LayerNormArgs,
    RmsNormArgs, RopeTableArgs,
};
use ion_model::{Dtype, LoraAdapter, LoraTargetMapping, QwenImage21Config, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, WeightSink, bf16_bytes_to_f32,
    estimate_staged_bytes, f32_to_bf16_bytes, load_bf16_vec_checked,
};

/// Cached prefix K/V per block across denoising steps (`kv_cache_mode = cached`).
pub struct PrefixKvCache {
    pub prefix_len: usize,
    cos: GpuBuffer,
    sin: GpuBuffer,
    pub k_layers: Vec<GpuBuffer>,
    pub v_layers: Vec<GpuBuffer>,
}

pub(super) struct FirstBlockCache {
    prev_blk0: GpuBuffer,
    residual: GpuBuffer,
    sums: GpuBuffer,
    threshold: f32,
    ready: bool,
    skipped: bool,
}

impl FirstBlockCache {
    pub fn new(bytes: usize, threshold: f32) -> Result<Self> {
        Ok(Self {
            prev_blk0: GpuBuffer::alloc(bytes)?,
            residual: GpuBuffer::alloc(bytes)?,
            sums: GpuBuffer::alloc(8)?,
            threshold,
            ready: false,
            skipped: false,
        })
    }

    pub fn skipped_last_step(&self) -> bool {
        self.skipped
    }
}

/// Contiguous segment within the prefill prefix (`(start, end, is_image)`).
#[derive(Clone, Copy, Debug)]
struct PrefixSegment {
    start: usize,
    end: usize,
    is_image: bool,
}

/// GPU-resident or block-streamed LoRA adapter mapped onto `Qwen-Image-2.1` DiT targets.
enum LoraStore {
    Resident {
        branches: BTreeMap<String, Vec<LoraBranch>>,
        _buffers: Vec<GpuBuffer>,
    },
    Streamed(LoraAdapter),
}

fn load_lora_layer_into(
    adapter: &LoraAdapter,
    layer: &ion_model::LoraLayer,
    branches: &mut BTreeMap<String, Vec<LoraBranch>>,
    sink: &mut impl WeightSink,
) -> Result<()> {
    let (_, a_raw) = adapter
        .tensor_bytes(&layer.lora_a_key)
        .ok_or_else(|| EngineError::MissingWeight(layer.lora_a_key.clone()))?;
    let (_, b_raw) = adapter
        .tensor_bytes(&layer.lora_b_key)
        .ok_or_else(|| EngineError::MissingWeight(layer.lora_b_key.clone()))?;
    let a_bf16 = to_bf16_bytes(&layer.dtype, a_raw);
    let b_bf16 = to_bf16_bytes(&layer.dtype, b_raw);
    let a = sink.upload(&a_bf16)?;
    let b = sink.upload(&b_bf16)?;

    // Map split Diffusers `img_mlp.gate_layer` / `img_mlp.proj` onto ComfyUI's
    // fused `img_mlp.gate_up` (`[gate; up]` along output columns).
    let (mapped_target, col_offset) =
        if let Some(stem) = layer.target_prefix.strip_suffix(".img_mlp.gate_layer") {
            (format!("{stem}.img_mlp.gate_up"), 0)
        } else if let Some(stem) = layer.target_prefix.strip_suffix(".img_mlp.proj") {
            (format!("{stem}.img_mlp.gate_up"), layer.out_features)
        } else {
            (layer.target_prefix.clone(), 0)
        };

    branches.entry(mapped_target).or_default().push(LoraBranch {
        a,
        b,
        rank: layer.rank,
        in_features: layer.in_features,
        out_features: layer.out_features,
        col_offset,
        scale: layer.scale * adapter.strength(),
    });
    Ok(())
}

impl LoraStore {
    fn open(path: &Path, strength: f32, stream_blocks: bool) -> Result<Self> {
        let adapter = LoraAdapter::open(path, strength, LoraTargetMapping::StripModelPrefix)?;
        if stream_blocks {
            return Ok(Self::Streamed(adapter));
        }
        let mut branches = BTreeMap::new();
        let mut buffers = Vec::new();
        for layer in adapter.layers().values() {
            load_lora_layer_into(&adapter, layer, &mut branches, &mut buffers)?;
        }
        Ok(Self::Resident {
            branches,
            _buffers: buffers,
        })
    }

    fn resident_for(&self, target: &str) -> &[LoraBranch] {
        match self {
            Self::Resident { branches, .. } => branches.get(target).map_or(&[], Vec::as_slice),
            Self::Streamed(_) => &[],
        }
    }
}

/// One loaded `QwenImage21Transformer2DModel` block (~220 MB in FP8).
struct DiTBlock {
    norm_q: GpuBuffer,
    norm_k: GpuBuffer,
    to_q: LoadedLinear,
    to_k: LoadedLinear,
    to_v: LoadedLinear,
    to_out: LoadedLinear,
    mlp_gate_up: LoadedLinear,
    mlp_out: LoadedLinear,
}

impl DiTBlock {
    fn load(weights: &WeightIndex, cfg: &QwenImage21Config, idx: usize) -> Result<Self> {
        let p = format!("transformer_blocks.{idx}");
        let d = cfg.hidden_dim();
        let mlp = cfg.mlp_hidden_dim();
        let hd = cfg.attention_head_dim;
        Ok(Self {
            norm_q: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_q.weight"), hd)?,
            norm_k: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_k.weight"), hd)?,
            to_q: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_q"), d, d)?,
            to_k: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_k"), d, d)?,
            to_v: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_v"), d, d)?,
            to_out: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_out.0"), d, d)?,
            mlp_gate_up: LoadedLinear::load_checked(
                weights,
                &format!("{p}.img_mlp.gate_up"),
                2 * mlp,
                d,
            )?,
            mlp_out: LoadedLinear::load_checked(weights, &format!("{p}.img_mlp.out"), d, mlp)?,
        })
    }

    fn vram_bytes(&self) -> u64 {
        self.norm_q.bytes() as u64
            + self.norm_k.bytes() as u64
            + self.to_q.vram_bytes()
            + self.to_k.vram_bytes()
            + self.to_v.vram_bytes()
            + self.to_out.vram_bytes()
            + self.mlp_gate_up.vram_bytes()
            + self.mlp_out.vram_bytes()
    }
}

struct DiTBlockView {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    to_q: MediaLinearWeight,
    to_k: MediaLinearWeight,
    to_v: MediaLinearWeight,
    to_out: MediaLinearWeight,
    mlp_gate_up: MediaLinearWeight,
    mlp_out: MediaLinearWeight,
}

impl DiTBlockView {
    fn resident(block: &DiTBlock) -> Self {
        Self {
            norm_q: block.norm_q.ptr(),
            norm_k: block.norm_k.ptr(),
            to_q: block.to_q.weight,
            to_k: block.to_k.weight,
            to_v: block.to_v.weight,
            to_out: block.to_out.weight,
            mlp_gate_up: block.mlp_gate_up.weight,
            mlp_out: block.mlp_out.weight,
        }
    }

    fn stage(
        slot: &mut StagingSlot,
        weights: &WeightIndex,
        cfg: &QwenImage21Config,
        p: &str,
    ) -> Result<Self> {
        let d = cfg.hidden_dim();
        let mlp = cfg.mlp_hidden_dim();
        let hd = cfg.attention_head_dim;
        Ok(Self {
            norm_q: slot.stage_bf16_vec_checked(weights, &format!("{p}.attn.norm_q.weight"), hd)?,
            norm_k: slot.stage_bf16_vec_checked(weights, &format!("{p}.attn.norm_k.weight"), hd)?,
            to_q: slot.stage_linear_checked(weights, &format!("{p}.attn.to_q"), d, d)?,
            to_k: slot.stage_linear_checked(weights, &format!("{p}.attn.to_k"), d, d)?,
            to_v: slot.stage_linear_checked(weights, &format!("{p}.attn.to_v"), d, d)?,
            to_out: slot.stage_linear_checked(weights, &format!("{p}.attn.to_out.0"), d, d)?,
            mlp_gate_up: slot.stage_linear_checked(
                weights,
                &format!("{p}.img_mlp.gate_up"),
                2 * mlp,
                d,
            )?,
            mlp_out: slot.stage_linear_checked(weights, &format!("{p}.img_mlp.out"), d, mlp)?,
        })
    }
}

struct StreamedBlocks {
    weights: WeightIndex,
    staging: DoubleBufferedStaging,
    bytes: u64,
}

impl StreamedBlocks {
    fn new(weights: WeightIndex, layers: usize, lora: Option<&LoraStore>) -> Result<Self> {
        let lora = match lora {
            Some(LoraStore::Streamed(adapter)) => Some(adapter),
            _ => None,
        };
        let bytes = (0..layers)
            .map(|i| {
                let p = format!("transformer_blocks.{i}.");
                let linears = [
                    format!("{p}attn.to_q"),
                    format!("{p}attn.to_k"),
                    format!("{p}attn.to_v"),
                    format!("{p}attn.to_out.0"),
                    format!("{p}img_mlp.gate_up"),
                    format!("{p}img_mlp.out"),
                ];
                let norms = [
                    format!("{p}attn.norm_q.weight"),
                    format!("{p}attn.norm_k.weight"),
                ];
                let lora_bytes = lora
                    .into_iter()
                    .flat_map(|adapter| adapter.layers().values())
                    .filter(|layer| layer.target_prefix.starts_with(&p))
                    .map(|layer| {
                        (layer.rank * layer.in_features * 2).next_multiple_of(256)
                            + (layer.out_features * layer.rank * 2).next_multiple_of(256)
                    })
                    .sum::<usize>();
                estimate_staged_bytes(&weights, &linears, &norms) + lora_bytes
            })
            .max()
            .unwrap_or(0);
        Ok(Self {
            weights,
            staging: DoubleBufferedStaging::new(bytes)?,
            bytes: 2 * bytes as u64,
        })
    }

    fn prefetch(
        &mut self,
        idx: usize,
        cfg: &QwenImage21Config,
        lora: Option<&LoraStore>,
    ) -> Result<(DiTBlockView, BTreeMap<String, Vec<LoraBranch>>)> {
        let p = format!("transformer_blocks.{idx}");
        self.staging.prefetch(idx, |slot| {
            let view = DiTBlockView::stage(slot, &self.weights, cfg, &p)?;
            let mut branches = BTreeMap::new();
            if let Some(LoraStore::Streamed(adapter)) = lora {
                let prefix = format!("{p}.");
                for layer in adapter
                    .layers()
                    .values()
                    .filter(|layer| layer.target_prefix.starts_with(&prefix))
                {
                    load_lora_layer_into(adapter, layer, &mut branches, slot)?;
                }
            }
            Ok((view, branches))
        })
    }
}

enum BlockStore {
    Resident(Vec<DiTBlock>),
    Streamed(Box<StreamedBlocks>),
}

pub(super) struct DitWorkspace {
    hidden: GpuBuffer,
    norm_buf: GpuBuffer,
    mod_buf: GpuBuffer,
    q_buf: GpuBuffer,
    k_buf: GpuBuffer,
    v_buf: GpuBuffer,
    attn_buf: GpuBuffer,
    k_full: GpuBuffer,
    v_full: GpuBuffer,
    mlp_gu: GpuBuffer,
    mlp_act: GpuBuffer,
    img_in_buf: GpuBuffer,
    t_mid: GpuBuffer,
    t_emb: GpuBuffer,
    mod_gpu: GpuBuffer,
    final_scale_gpu: GpuBuffer,
    out_bf16: GpuBuffer,
}

/// Adaptive `Qwen-Image-2.1` DiT: GPU-resident (~7.12 GB FP8) when free VRAM allows,
/// or automatically layer-streamed (~220 MB active block) when VRAM is constrained.
pub struct QwenImage21DiT {
    cfg: QwenImage21Config,
    img_in: LoadedLinear,
    txt_norm: GpuBuffer,
    txt_in_1: LoadedLinear,
    txt_in_2: LoadedLinear,
    t_lin1: LoadedLinear,
    t_lin2: LoadedLinear,
    modulation: LoadedLinear,
    norm_out_lin: LoadedLinear,
    proj_out: LoadedLinear,
    blocks: BlockStore,
    lora: Option<LoraStore>,
}

impl QwenImage21DiT {
    pub fn load(
        cfg: QwenImage21Config,
        weight_paths: &[std::path::PathBuf],
        lora_path: Option<(&Path, f32)>,
        stream_blocks: bool,
    ) -> Result<Self> {
        let rope_dim_sum = cfg
            .axes_dims_rope
            .iter()
            .try_fold(0usize, |acc, &a| acc.checked_add(a))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: "transformer/config.json".into(),
                detail: format!("axes_dims_rope {:?} sum overflow", cfg.axes_dims_rope),
            })?;
        if rope_dim_sum != cfg.attention_head_dim
            || cfg.attention_head_dim % 2 != 0
            || cfg.axes_dims_rope.iter().any(|&a| a % 2 != 0)
        {
            return Err(EngineError::InvalidWeight {
                name: "transformer/config.json".into(),
                detail: format!(
                    "axes_dims_rope {:?} (sum {rope_dim_sum}) must be even and sum to attention_head_dim {}",
                    cfg.axes_dims_rope, cfg.attention_head_dim
                ),
            });
        }
        let weights = WeightIndex::open_files(weight_paths)?;
        let d = cfg.hidden_dim();
        let img_in = LoadedLinear::load_checked(&weights, "img_in", d, cfg.in_channels)?;
        // `QwenImage21ZeroCenterRMSNorm`: checkpoint stores `scale - 1`, so add `+ 1.0`.
        let (tn_info, tn_bytes) = weights
            .tensor("txt_in.text_norm.weight")
            .ok_or_else(|| EngineError::MissingWeight("txt_in.text_norm.weight".into()))?;
        if tn_info.dtype != Dtype::Bf16 || tn_bytes.len() != cfg.context_in_dim * 2 {
            return Err(EngineError::InvalidWeight {
                name: "txt_in.text_norm.weight".into(),
                detail: format!(
                    "expected BF16[{}], got {:?} ({} bytes)",
                    cfg.context_in_dim,
                    tn_info.dtype,
                    tn_bytes.len()
                ),
            });
        }
        let tn_plus_one: Vec<f32> = bf16_bytes_to_f32(tn_bytes)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let txt_norm = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&tn_plus_one))?;
        let txt_in_1 =
            LoadedLinear::load_checked(&weights, "txt_in.in_layer", d, cfg.context_in_dim)?;
        let txt_in_2 = LoadedLinear::load_checked(&weights, "txt_in.out_layer", d, d)?;
        let t_lin1 = LoadedLinear::load_checked(
            &weights,
            "time_text_embed.timestep_embedder.linear_1",
            d,
            256,
        )?;
        let t_lin2 = LoadedLinear::load_checked(
            &weights,
            "time_text_embed.timestep_embedder.linear_2",
            d,
            d,
        )?;
        let modulation = LoadedLinear::load_checked(&weights, "modulation.1", 4 * d, d)?;
        let norm_out_lin = LoadedLinear::load_checked(&weights, "norm_out.linear", d, d)?;
        let proj_out = LoadedLinear::load_checked(&weights, "proj_out", cfg.out_channels, d)?;

        let lora = match lora_path {
            Some((path, strength)) => Some(LoraStore::open(path, strength, stream_blocks)?),
            None => None,
        };

        let blocks = if stream_blocks {
            BlockStore::Streamed(Box::new(StreamedBlocks::new(
                weights,
                cfg.num_layers,
                lora.as_ref(),
            )?))
        } else {
            let mut vec = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                vec.push(DiTBlock::load(&weights, &cfg, i)?);
            }
            BlockStore::Resident(vec)
        };

        Ok(Self {
            cfg,
            img_in,
            txt_norm,
            txt_in_1,
            txt_in_2,
            t_lin1,
            t_lin2,
            modulation,
            norm_out_lin,
            proj_out,
            blocks,
            lora,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        let base = self.img_in.vram_bytes()
            + self.txt_norm.bytes() as u64
            + self.txt_in_1.vram_bytes()
            + self.txt_in_2.vram_bytes()
            + self.t_lin1.vram_bytes()
            + self.t_lin2.vram_bytes()
            + self.modulation.vram_bytes()
            + self.norm_out_lin.vram_bytes()
            + self.proj_out.vram_bytes();
        let blocks: u64 = match &self.blocks {
            BlockStore::Resident(v) => v.iter().map(DiTBlock::vram_bytes).sum(),
            BlockStore::Streamed(streamed) => streamed.bytes,
        };
        base + blocks
    }

    pub(super) fn first_block_cache(
        &self,
        target_tokens: usize,
        threshold: f32,
    ) -> Result<FirstBlockCache> {
        FirstBlockCache::new(target_tokens * self.cfg.hidden_dim() * 2, threshold)
    }

    pub(super) fn timestep_inputs(timesteps: &[f32]) -> Result<GpuBuffer> {
        let mut bytes = Vec::with_capacity(timesteps.len() * 1024);
        for &timestep in timesteps {
            bytes.extend(f32_to_bf16_bytes(&sinusoidal_timestep_embed(
                &[timestep, 0.0],
                256,
            )));
        }
        GpuBuffer::from_bytes(&bytes)
    }

    pub(super) fn workspace(&self, tokens: usize, target_tokens: usize) -> Result<DitWorkspace> {
        let d = self.cfg.hidden_dim();
        let mlp_chunk = tokens.min(4096);
        Ok(DitWorkspace {
            hidden: GpuBuffer::alloc(tokens * d * 2)?,
            norm_buf: GpuBuffer::alloc(tokens * d * 2)?,
            mod_buf: GpuBuffer::alloc(tokens * d * 2)?,
            q_buf: GpuBuffer::alloc(tokens * d * 2)?,
            k_buf: GpuBuffer::alloc(tokens * d * 2)?,
            v_buf: GpuBuffer::alloc(tokens * d * 2)?,
            attn_buf: GpuBuffer::alloc(tokens * d * 2)?,
            k_full: GpuBuffer::alloc(tokens * d * 2)?,
            v_full: GpuBuffer::alloc(tokens * d * 2)?,
            mlp_gu: GpuBuffer::alloc(mlp_chunk * self.cfg.mlp_hidden_dim() * 4)?,
            mlp_act: GpuBuffer::alloc(mlp_chunk * self.cfg.mlp_hidden_dim() * 2)?,
            img_in_buf: GpuBuffer::alloc(target_tokens * self.cfg.in_channels * 2)?,
            t_mid: GpuBuffer::alloc(2 * d * 2)?,
            t_emb: GpuBuffer::alloc(2 * d * 2)?,
            mod_gpu: GpuBuffer::alloc(2 * 4 * d * 2)?,
            final_scale_gpu: GpuBuffer::alloc(d * 2)?,
            out_bf16: GpuBuffer::alloc(target_tokens * self.cfg.out_channels * 2)?,
        })
    }

    /// Runs one denoising step predicting velocity `[target_tokens, 64]` in F32.
    ///
    /// On step 0 (`cache.is_none()`), processes the full `[prefix + target]`
    /// sequence with block-causal attention and extracts `PrefixKvCache`.
    /// On steps 1..N (`cache.is_some()`), processes only `[target]` tokens
    /// attending against `[cached_prefix_kv; target_kv]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_step(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        target_latents: DevicePtr,
        cond_latents: &[(Vec<f32>, usize, usize)],
        txt_embeds_bf16: &[u8],
        txt_seq_len: usize,
        image_pad_mask: &[bool],
        lh: usize,
        lw: usize,
        timestep_input: DevicePtr,
        cache: &mut Option<PrefixKvCache>,
        mut fb_cache: Option<&mut FirstBlockCache>,
        allow_fb_skip: bool,
        follow_skip: Option<bool>,
        workspace: &DitWorkspace,
        velocity: DevicePtr,
    ) -> Result<()> {
        let d = self.cfg.hidden_dim();
        let target_tokens = lh * lw;
        self.compute_modulation(ops, linear, stream, timestep_input, workspace)?;
        let DitWorkspace {
            hidden,
            norm_buf,
            mod_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            k_full,
            v_full,
            mlp_gu,
            mlp_act,
            img_in_buf,
            mod_gpu,
            final_scale_gpu,
            out_bf16,
            ..
        } = workspace;
        let extract_cache = cache.is_none();
        let full_sequence;
        let mut target_rope = None;
        let (active_tokens, prefix_len, prefix_segments, cos, sin, mod_indices) =
            if let Some(cached) = cache.as_ref() {
                unsafe {
                    ops.f32_to_bf16(
                        stream,
                        target_latents,
                        img_in_buf.ptr(),
                        (target_tokens * self.cfg.in_channels) as u64,
                    )?;
                    linear.forward(
                        ops,
                        stream,
                        &self.img_in.weight,
                        img_in_buf.ptr(),
                        hidden.ptr(),
                        target_tokens,
                        &[],
                    )?;
                }
                (
                    target_tokens,
                    cached.prefix_len,
                    &[][..],
                    cached.cos.ptr(),
                    cached.sin.ptr(),
                    None,
                )
            } else {
                full_sequence = self.build_full_sequence(
                    ops,
                    linear,
                    stream,
                    target_latents,
                    cond_latents,
                    txt_embeds_bf16,
                    txt_seq_len,
                    image_pad_mask,
                    lh,
                    lw,
                    hidden,
                )?;
                let (active, prefix, frame_pos, segments, cos, sin, indices) = &full_sequence;
                let (target_cos, target_sin) = build_qwen_image21_rope_target_only(
                    &self.cfg.axes_dims_rope,
                    *frame_pos,
                    lh,
                    lw,
                );
                target_rope = Some((
                    GpuBuffer::from_f32(&target_cos)?,
                    GpuBuffer::from_f32(&target_sin)?,
                ));
                (
                    *active,
                    *prefix,
                    segments.as_slice(),
                    cos.ptr(),
                    sin.ptr(),
                    Some(indices.ptr()),
                )
            };

        let prefix_bytes = prefix_len * d * 2;
        let new_kv = if extract_cache {
            (0..self.cfg.num_layers)
                .map(|_| {
                    Ok((
                        GpuBuffer::alloc(prefix_bytes)?,
                        GpuBuffer::alloc(prefix_bytes)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };

        let mlp_chunk = active_tokens.min(4096);

        let mut staged = match &mut self.blocks {
            BlockStore::Streamed(blocks) => {
                Some(blocks.prefetch(0, &self.cfg, self.lora.as_ref())?)
            }
            BlockStore::Resident(_) => None,
        };
        for i in 0..self.cfg.num_layers {
            let next = if i + 1 < self.cfg.num_layers
                && let BlockStore::Streamed(blocks) = &mut self.blocks
            {
                Some(blocks.prefetch(i + 1, &self.cfg, self.lora.as_ref())?)
            } else {
                None
            };
            let bp = format!("transformer_blocks.{i}");
            let resident;
            let blk = match &self.blocks {
                BlockStore::Resident(blocks) => {
                    resident = DiTBlockView::resident(&blocks[i]);
                    &resident
                }
                BlockStore::Streamed(blocks) => {
                    blocks.staging.begin_compute(i, stream)?;
                    &staged.as_ref().unwrap().0
                }
            };
            let lora_for = |target: &str| -> &[LoraBranch] {
                if let Some((_, branches)) = &staged {
                    branches.get(target).map_or(&[], Vec::as_slice)
                } else {
                    self.lora
                        .as_ref()
                        .map_or(&[], |lora| lora.resident_for(target))
                }
            };
            let scale1 = mod_gpu.ptr();
            let gate1 = mod_gpu.ptr().offset(d * 2);
            let scale2 = mod_gpu.ptr().offset(2 * d * 2);
            let gate2 = mod_gpu.ptr().offset(3 * d * 2);

            unsafe {
                ops.layernorm_bf16(
                    stream,
                    &LayerNormArgs {
                        x: hidden.ptr(),
                        weight: None,
                        bias: None,
                        out: norm_buf.ptr(),
                        rows: active_tokens as u32,
                        dim: d as u32,
                        eps: self.cfg.eps,
                    },
                )?;
                ops.adaln_modulate_bf16(
                    stream,
                    &AdalnModulateArgs {
                        x_norm: norm_buf.ptr(),
                        scale: scale1,
                        shift: None,
                        mod_indices,
                        out: mod_buf.ptr(),
                        tokens: active_tokens as u32,
                        dim: d as u32,
                        mod_stride: (4 * d) as u32,
                    },
                )?;
                linear.forward_triple_shared_x(
                    ops,
                    stream,
                    mod_buf.ptr(),
                    active_tokens,
                    &blk.to_q,
                    q_buf.ptr(),
                    lora_for(&format!("{bp}.attn.to_q")),
                    &blk.to_k,
                    k_buf.ptr(),
                    lora_for(&format!("{bp}.attn.to_k")),
                    &blk.to_v,
                    v_buf.ptr(),
                    lora_for(&format!("{bp}.attn.to_v")),
                )?;
                ops.head_rmsnorm_bf16(
                    stream,
                    q_buf.ptr(),
                    Some(blk.norm_q),
                    active_tokens as u32,
                    self.cfg.num_attention_heads as u32,
                    self.cfg.attention_head_dim as u32,
                    self.cfg.eps,
                )?;
                ops.head_rmsnorm_bf16(
                    stream,
                    k_buf.ptr(),
                    Some(blk.norm_k),
                    active_tokens as u32,
                    self.cfg.num_attention_heads as u32,
                    self.cfg.attention_head_dim as u32,
                    self.cfg.eps,
                )?;
                let rope_q = RopeTableArgs {
                    x: q_buf.ptr(),
                    cos_table: cos,
                    sin_table: sin,
                    tokens: active_tokens as u32,
                    heads: self.cfg.num_attention_heads as u32,
                    head_dim: self.cfg.attention_head_dim as u32,
                    rot_half: (self.cfg.attention_head_dim / 2) as u32,
                    interleaved: true,
                };
                ops.rope_table_bf16(stream, &rope_q)?;
                ops.rope_table_bf16(
                    stream,
                    &RopeTableArgs {
                        x: k_buf.ptr(),
                        ..rope_q
                    },
                )?;
            }

            if extract_cache {
                let (pk, pv) = &new_kv[i];
                let attn_scale = 1.0 / (self.cfg.attention_head_dim as f32).sqrt();
                unsafe {
                    pk.ptr()
                        .copy_from_device_async(k_buf.ptr(), prefix_bytes, stream)?;
                    pv.ptr()
                        .copy_from_device_async(v_buf.ptr(), prefix_bytes, stream)?;
                    // Exact Qwen-Image-2.1 block-causal prefill attention:
                    // text segments are strictly causal over `[0..end)`; each image block
                    // (condition or target) attends bidirectionally over `[0..end)`.
                    for seg in prefix_segments {
                        let seg_len = seg.end - seg.start;
                        let q_off = seg.start * d * 2;
                        let mask = if seg.is_image {
                            AttentionMaskMode::Bidirectional
                        } else {
                            AttentionMaskMode::Causal {
                                q_offset: seg.start as u32,
                            }
                        };
                        ops.dense_sdpa_bf16(
                            stream,
                            &DenseSdpaArgs {
                                q: q_buf.ptr().offset(q_off),
                                k: k_buf.ptr(),
                                v: v_buf.ptr(),
                                out: attn_buf.ptr().offset(q_off),
                                q_len: seg_len as u32,
                                kv_len: seg.end as u32,
                                q_heads: self.cfg.num_attention_heads as u32,
                                kv_heads: self.cfg.num_attention_heads as u32,
                                head_dim: self.cfg.attention_head_dim as u32,
                                scale: attn_scale,
                                mask,
                            },
                        )?;
                    }
                    let tgt_off = prefix_len * d * 2;
                    ops.dense_sdpa_bf16(
                        stream,
                        &DenseSdpaArgs {
                            q: q_buf.ptr().offset(tgt_off),
                            k: k_buf.ptr(),
                            v: v_buf.ptr(),
                            out: attn_buf.ptr().offset(tgt_off),
                            q_len: target_tokens as u32,
                            kv_len: active_tokens as u32,
                            q_heads: self.cfg.num_attention_heads as u32,
                            kv_heads: self.cfg.num_attention_heads as u32,
                            head_dim: self.cfg.attention_head_dim as u32,
                            scale: attn_scale,
                            mask: AttentionMaskMode::Bidirectional,
                        },
                    )?;
                }
            } else {
                let cached = cache.as_ref().unwrap();
                let full_kv_len = cached.prefix_len + active_tokens;
                let kv_bytes_p = cached.prefix_len * d * 2;
                let kv_bytes_t = active_tokens * d * 2;
                unsafe {
                    k_full.ptr().copy_from_device_async(
                        cached.k_layers[i].ptr(),
                        kv_bytes_p,
                        stream,
                    )?;
                    k_full.ptr().offset(kv_bytes_p).copy_from_device_async(
                        k_buf.ptr(),
                        kv_bytes_t,
                        stream,
                    )?;
                    v_full.ptr().copy_from_device_async(
                        cached.v_layers[i].ptr(),
                        kv_bytes_p,
                        stream,
                    )?;
                    v_full.ptr().offset(kv_bytes_p).copy_from_device_async(
                        v_buf.ptr(),
                        kv_bytes_t,
                        stream,
                    )?;
                    ops.dense_sdpa_bf16(
                        stream,
                        &DenseSdpaArgs {
                            q: q_buf.ptr(),
                            k: k_full.ptr(),
                            v: v_full.ptr(),
                            out: attn_buf.ptr(),
                            q_len: active_tokens as u32,
                            kv_len: full_kv_len as u32,
                            q_heads: self.cfg.num_attention_heads as u32,
                            kv_heads: self.cfg.num_attention_heads as u32,
                            head_dim: self.cfg.attention_head_dim as u32,
                            scale: 1.0 / (self.cfg.attention_head_dim as f32).sqrt(),
                            mask: AttentionMaskMode::Bidirectional,
                        },
                    )?;
                }
            }

            unsafe {
                // `norm_buf` is no longer live after attention, so reuse it as the projection buffer.
                linear.forward(
                    ops,
                    stream,
                    &blk.to_out,
                    attn_buf.ptr(),
                    norm_buf.ptr(),
                    active_tokens,
                    lora_for(&format!("{bp}.attn.to_out.0")),
                )?;
                ops.adaln_gate_add_bf16(
                    stream,
                    &AdalnGateAddArgs {
                        residual: hidden.ptr(),
                        sublayer: norm_buf.ptr(),
                        gate: gate1,
                        mod_indices,
                        tokens: active_tokens as u32,
                        dim: d as u32,
                        mod_stride: (4 * d) as u32,
                        use_tanh: true,
                    },
                )?;

                ops.layernorm_bf16(
                    stream,
                    &LayerNormArgs {
                        x: hidden.ptr(),
                        weight: None,
                        bias: None,
                        out: norm_buf.ptr(),
                        rows: active_tokens as u32,
                        dim: d as u32,
                        eps: self.cfg.eps,
                    },
                )?;
                ops.adaln_modulate_bf16(
                    stream,
                    &AdalnModulateArgs {
                        x_norm: norm_buf.ptr(),
                        scale: scale2,
                        shift: None,
                        mod_indices,
                        out: mod_buf.ptr(),
                        tokens: active_tokens as u32,
                        dim: d as u32,
                        mod_stride: (4 * d) as u32,
                    },
                )?;
                let mut offset = 0usize;
                while offset < active_tokens {
                    let chunk = (active_tokens - offset).min(mlp_chunk);
                    let byte_off = offset * d * 2;
                    linear.forward(
                        ops,
                        stream,
                        &blk.mlp_gate_up,
                        mod_buf.ptr().offset(byte_off),
                        mlp_gu.ptr(),
                        chunk,
                        lora_for(&format!("{bp}.img_mlp.gate_up")),
                    )?;
                    ops.swiglu_fused_bf16(
                        stream,
                        mlp_gu.ptr(),
                        mlp_act.ptr(),
                        chunk as u32,
                        self.cfg.mlp_hidden_dim() as u32,
                        true,
                    )?;
                    linear.forward(
                        ops,
                        stream,
                        &blk.mlp_out,
                        mlp_act.ptr(),
                        norm_buf.ptr().offset(byte_off),
                        chunk,
                        lora_for(&format!("{bp}.img_mlp.out")),
                    )?;
                    offset += chunk;
                }
                ops.adaln_gate_add_bf16(
                    stream,
                    &AdalnGateAddArgs {
                        residual: hidden.ptr(),
                        sublayer: norm_buf.ptr(),
                        gate: gate2,
                        mod_indices,
                        tokens: active_tokens as u32,
                        dim: d as u32,
                        mod_stride: (4 * d) as u32,
                        use_tanh: true,
                    },
                )?;
            }
            if let BlockStore::Streamed(blocks) = &mut self.blocks {
                blocks.staging.end_compute(i, stream)?;
            }

            if i == 0
                && !extract_cache
                && let Some(fbc) = fb_cache.as_deref_mut()
            {
                let elems = (active_tokens * d) as u64;
                fbc.skipped = if let Some(skip) = follow_skip {
                    skip
                } else if allow_fb_skip && fbc.ready && !fbc.skipped {
                    unsafe {
                        ops.l1_diff_bf16(
                            stream,
                            hidden.ptr(),
                            fbc.prev_blk0.ptr(),
                            fbc.sums.ptr(),
                            elems,
                        )?;
                    }
                    stream.synchronize()?;
                    let sums = fbc.sums.read_f32(2)?;
                    let relative = if sums[1] > 1e-6 {
                        sums[0] / sums[1]
                    } else {
                        1.0
                    };
                    relative < fbc.threshold
                } else {
                    false
                };
                if fbc.skipped {
                    unsafe {
                        ops.add_inplace(stream, hidden.ptr(), fbc.residual.ptr(), elems as u32)?;
                    }
                    fb_cache = None;
                    break;
                }
                unsafe {
                    fbc.prev_blk0.ptr().copy_from_device_async(
                        hidden.ptr(),
                        elems as usize * 2,
                        stream,
                    )?;
                }
            }
            staged = next;
        }

        if !extract_cache && let Some(fbc) = fb_cache {
            unsafe {
                ops.sub_bf16(
                    stream,
                    hidden.ptr(),
                    fbc.prev_blk0.ptr(),
                    fbc.residual.ptr(),
                    (active_tokens * d) as u64,
                )?;
            }
            fbc.ready = true;
        }

        if let Some((cos, sin)) = target_rope {
            let (k_layers, v_layers) = new_kv.into_iter().unzip();
            *cache = Some(PrefixKvCache {
                prefix_len,
                cos,
                sin,
                k_layers,
                v_layers,
            });
        }

        // 3. Final norm + proj_out on target tokens only (`[active_tokens - target_tokens..]`).
        let target_offset = (active_tokens - target_tokens) * d * 2;
        let target_ptr = hidden.ptr().offset(target_offset);
        unsafe {
            ops.layernorm_bf16(
                stream,
                &LayerNormArgs {
                    x: target_ptr,
                    weight: None,
                    bias: None,
                    out: norm_buf.ptr(),
                    rows: target_tokens as u32,
                    dim: d as u32,
                    eps: self.cfg.eps,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: norm_buf.ptr(),
                    scale: final_scale_gpu.ptr(),
                    shift: None,
                    mod_indices: None,
                    out: mod_buf.ptr(),
                    tokens: target_tokens as u32,
                    dim: d as u32,
                    mod_stride: d as u32,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &self.proj_out.weight,
                mod_buf.ptr(),
                out_bf16.ptr(),
                target_tokens,
                &[],
            )?;
            ops.bf16_to_f32(
                stream,
                out_bf16.ptr(),
                velocity,
                (target_tokens * self.cfg.out_channels) as u64,
            )?;
        }
        if extract_cache {
            stream.synchronize()?;
        }
        Ok(())
    }

    fn compute_modulation(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        timestep_input: DevicePtr,
        workspace: &DitWorkspace,
    ) -> Result<()> {
        let d = self.cfg.hidden_dim();
        let DitWorkspace {
            t_mid,
            t_emb,
            mod_gpu,
            final_scale_gpu,
            ..
        } = workspace;

        unsafe {
            linear.forward(
                ops,
                stream,
                &self.t_lin1.weight,
                timestep_input,
                t_mid.ptr(),
                2,
                &[],
            )?;
            ops.silu_inplace(stream, t_mid.ptr(), (2 * d) as u32)?;
            linear.forward(
                ops,
                stream,
                &self.t_lin2.weight,
                t_mid.ptr(),
                t_emb.ptr(),
                2,
                &[],
            )?;
            ops.silu_inplace(stream, t_emb.ptr(), (2 * d) as u32)?;
            linear.forward(
                ops,
                stream,
                &self.modulation.weight,
                t_emb.ptr(),
                mod_gpu.ptr(),
                2,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &self.norm_out_lin.weight,
                t_emb.ptr(),
                final_scale_gpu.ptr(),
                1,
                &[],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn build_full_sequence(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        target_latents: DevicePtr,
        cond_latents: &[(Vec<f32>, usize, usize)],
        txt_embeds_bf16: &[u8],
        txt_seq_len: usize,
        image_pad_mask: &[bool],
        lh: usize,
        lw: usize,
        hidden: &GpuBuffer,
    ) -> Result<(
        usize,
        usize,
        i32,
        Vec<PrefixSegment>,
        GpuBuffer,
        GpuBuffer,
        GpuBuffer,
    )> {
        let d = self.cfg.hidden_dim();
        let ctx_d = self.cfg.context_in_dim;
        let expected_txt_bytes = txt_seq_len
            .checked_mul(ctx_d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| {
                EngineError::InvalidMediaRequest("text conditioning buffer overflow".into())
            })?;
        if txt_embeds_bf16.len() != expected_txt_bytes {
            return Err(EngineError::InvalidMediaRequest(format!(
                "text conditioning bytes {} != expected {expected_txt_bytes} ({txt_seq_len}x{ctx_d} BF16)",
                txt_embeds_bf16.len()
            )));
        }
        let txt_raw = GpuBuffer::from_bytes(txt_embeds_bf16)?;
        let txt_normed = GpuBuffer::alloc(expected_txt_bytes)?;
        let txt_mid = GpuBuffer::alloc(txt_seq_len * d * 2)?;
        let txt_proj = GpuBuffer::alloc(txt_seq_len * d * 2)?;
        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: txt_raw.ptr(),
                    weight: self.txt_norm.ptr(),
                    out: txt_normed.ptr(),
                    rows: txt_seq_len as u32,
                    dim: ctx_d as u32,
                    eps: self.cfg.eps,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &self.txt_in_1.weight,
                txt_normed.ptr(),
                txt_mid.ptr(),
                txt_seq_len,
                &[],
            )?;
            ops.gelu_tanh_inplace_bf16(stream, txt_mid.ptr(), (txt_seq_len * d) as u64)?;
            linear.forward(
                ops,
                stream,
                &self.txt_in_2.weight,
                txt_mid.ptr(),
                txt_proj.ptr(),
                txt_seq_len,
                &[],
            )?;
        }

        // Project condition images + target image through `img_in`.
        let mut all_img_f32 = Vec::new();
        let mut cond_tokens = 0usize;
        for (lat, ch_h, ch_w) in cond_latents {
            let expected = ch_h * ch_w * self.cfg.in_channels;
            if lat.len() != expected {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "condition latent length {} != expected {expected}",
                    lat.len()
                )));
            }
            all_img_f32.extend_from_slice(lat);
            cond_tokens += ch_h * ch_w;
        }
        let target_tokens = lh * lw;
        let total_img_tokens = cond_tokens + target_tokens;
        let prefix_bytes = f32_to_bf16_bytes(&all_img_f32);
        let img_in_buf = GpuBuffer::alloc(total_img_tokens * self.cfg.in_channels * 2)?;
        img_in_buf.write_from_host_on_stream(stream, &prefix_bytes)?;
        unsafe {
            ops.f32_to_bf16(
                stream,
                target_latents,
                img_in_buf.ptr().offset(prefix_bytes.len()),
                (target_tokens * self.cfg.in_channels) as u64,
            )?;
        }
        let img_proj = GpuBuffer::alloc(total_img_tokens * d * 2)?;
        unsafe {
            linear.forward(
                ops,
                stream,
                &self.img_in.weight,
                img_in_buf.ptr(),
                img_proj.ptr(),
                total_img_tokens,
                &[],
            )?;
        }

        // Interleave condition-image tokens into `<|image_pad|>` slots (each VLM slot = 4 latent
        // tokens), matching `QwenImage21Transformer2DModel.forward`, and append target tokens.
        let mut joint_is_img: Vec<bool> = Vec::new();
        let row_bytes = d * 2;
        let mut cond_cursor = 0usize;
        let mut img_idx = 0usize;
        let mut i = 0usize;
        while i < txt_seq_len {
            let dst = hidden.ptr().offset(joint_is_img.len() * row_bytes);
            if !cond_latents.is_empty() && image_pad_mask.get(i).copied().unwrap_or(false) {
                while i < txt_seq_len && image_pad_mask.get(i).copied().unwrap_or(false) {
                    i += 1;
                }
                if let Some((_, ch_h, ch_w)) = cond_latents.get(img_idx) {
                    let count = ch_h * ch_w;
                    unsafe {
                        dst.copy_from_device_async(
                            img_proj.ptr().offset(cond_cursor * row_bytes),
                            count * row_bytes,
                            stream,
                        )?;
                    }
                    joint_is_img.extend(std::iter::repeat_n(true, count));
                    cond_cursor += count;
                    img_idx += 1;
                }
            } else {
                let start = i;
                i += 1;
                while i < txt_seq_len
                    && (cond_latents.is_empty() || !image_pad_mask.get(i).copied().unwrap_or(false))
                {
                    i += 1;
                }
                unsafe {
                    dst.copy_from_device_async(
                        txt_proj.ptr().offset(start * row_bytes),
                        (i - start) * row_bytes,
                        stream,
                    )?;
                }
                joint_is_img.resize(joint_is_img.len() + i - start, false);
            }
        }
        let tail_tokens = total_img_tokens - cond_cursor;
        unsafe {
            hidden
                .ptr()
                .offset(joint_is_img.len() * row_bytes)
                .copy_from_device_async(
                    img_proj.ptr().offset(cond_cursor * row_bytes),
                    tail_tokens * row_bytes,
                    stream,
                )?;
        }
        joint_is_img.extend(std::iter::repeat_n(true, tail_tokens));
        stream.synchronize()?;

        let active_tokens = joint_is_img.len();
        let prefix_len = active_tokens - target_tokens;
        let prefix_segments = build_prefix_segments(&joint_is_img[..prefix_len]);

        // Prefix tokens use modulation row 1 (t=0); target tokens use row 0 (t_sample).
        let mut mod_idx = vec![1u32; prefix_len];
        mod_idx.resize(active_tokens, 0u32);
        let mod_gpu = GpuBuffer::from_u32(&mod_idx)?;

        let img_shapes: Vec<(usize, usize)> = cond_latents
            .iter()
            .map(|(_, h, w)| (*h, *w))
            .chain(std::iter::once((lh, lw)))
            .collect();
        let (cos_h, sin_h, target_frame_pos) =
            build_qwen_image21_rope_full(&self.cfg.axes_dims_rope, &img_shapes, &joint_is_img);
        Ok((
            active_tokens,
            prefix_len,
            target_frame_pos,
            prefix_segments,
            GpuBuffer::from_f32(&cos_h)?,
            GpuBuffer::from_f32(&sin_h)?,
            mod_gpu,
        ))
    }
}

fn build_prefix_segments(prefix_is_img: &[bool]) -> Vec<PrefixSegment> {
    let mut segs = Vec::new();
    let mut i = 0usize;
    while i < prefix_is_img.len() {
        let is_image = prefix_is_img[i];
        let start = i;
        while i < prefix_is_img.len() && prefix_is_img[i] == is_image {
            i += 1;
        }
        segs.push(PrefixSegment {
            start,
            end: i,
            is_image,
        });
    }
    segs
}

fn sinusoidal_timestep_embed(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0f64;
    let mut out = vec![0f32; timesteps.len() * dim];
    for (ti, &t) in timesteps.iter().enumerate() {
        let row = ti * dim;
        for i in 0..half {
            let freq = (-(max_period.ln()) * (i as f64) / (half as f64)).exp();
            let arg = (t as f64) * freq;
            out[row + i] = arg.cos() as f32;
            out[row + half + i] = arg.sin() as f32;
        }
    }
    out
}

/// 3-axis RoPE `[16, 56, 56]` matching `QwenImage21Rope.forward`:
/// text advances a shared 1D position across all 3 axes; each image block freezes
/// the frame axis at the current position, lays out centered `(h, w)` around 0,
/// and advances the position counter by `max(height, width)`.
fn build_qwen_image21_rope_full(
    axes_dims: &[usize; 3],
    img_shapes: &[(usize, usize)],
    is_image_token: &[bool],
) -> (Vec<f32>, Vec<f32>, i32) {
    let mut coords: Vec<[i32; 3]> = Vec::with_capacity(is_image_token.len());
    let mut cursor = 0usize;
    let mut position = 0i32;
    let mut last_img_frame_pos = 0i32;

    for &(h, w) in img_shapes {
        let block_start = is_image_token[cursor..]
            .iter()
            .position(|&b| b)
            .map(|p| cursor + p)
            .unwrap_or(is_image_token.len());
        let text_len = block_start - cursor;
        for _ in 0..text_len {
            coords.push([position, position, position]);
            position += 1;
        }
        last_img_frame_pos = position;
        push_centered_grid(&mut coords, position, h, w);
        position += h.max(w) as i32;
        cursor = block_start + h * w;
    }
    while cursor < is_image_token.len() {
        coords.push([position, position, position]);
        position += 1;
        cursor += 1;
    }

    let (cos, sin) = eval_rope_3d(axes_dims, &coords);
    (cos, sin, last_img_frame_pos)
}

fn build_qwen_image21_rope_target_only(
    axes_dims: &[usize; 3],
    target_frame_pos: i32,
    lh: usize,
    lw: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut coords = Vec::with_capacity(lh * lw);
    push_centered_grid(&mut coords, target_frame_pos, lh, lw);
    eval_rope_3d(axes_dims, &coords)
}

fn eval_rope_3d(axes_dims: &[usize; 3], coords: &[[i32; 3]]) -> (Vec<f32>, Vec<f32>) {
    let theta = 10_000.0f64;
    let inv_freqs: [Vec<f64>; 3] = std::array::from_fn(|a| {
        let d = axes_dims[a];
        (0..d / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / d as f64))
            .collect()
    });
    let half_total: usize = axes_dims.iter().map(|&d| d / 2).sum();
    let mut cos = vec![0f32; coords.len() * half_total];
    let mut sin = vec![0f32; coords.len() * half_total];
    for (ti, c3) in coords.iter().enumerate() {
        let mut off = ti * half_total;
        for a in 0..3 {
            for &inv in &inv_freqs[a] {
                let angle = (c3[a] as f64) * inv;
                cos[off] = angle.cos() as f32;
                sin[off] = angle.sin() as f32;
                off += 1;
            }
        }
    }
    (cos, sin)
}

fn push_centered_grid(out: &mut Vec<[i32; 3]>, frame: i32, h: usize, w: usize) {
    let h0 = -((h - h / 2) as i32);
    let w0 = -((w - w / 2) as i32);
    for y in 0..h {
        for x in 0..w {
            out.push([frame, h0 + y as i32, w0 + x as i32]);
        }
    }
}

fn to_bf16_bytes(dtype: &ion_model::Dtype, raw: &[u8]) -> Vec<u8> {
    match dtype {
        ion_model::Dtype::Bf16 => raw.to_vec(),
        ion_model::Dtype::F32 => {
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            f32_to_bf16_bytes(&vals)
        }
        ion_model::Dtype::F16 => {
            f32_to_bf16_bytes(&crate::media::streaming::fp16_bytes_to_f32(raw))
        }
        _ => raw.to_vec(),
    }
}
