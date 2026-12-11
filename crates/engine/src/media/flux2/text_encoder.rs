//! Layer-streamed `Qwen3ForCausalLM` text encoder for `FLUX.2-klein` (4B and 9B).
//!
//! Matches `Flux2KleinPipeline._get_qwen3_prompt_embeds`:
//! - Formats prompts with the Qwen3 no-thinking chat template
//! - Right-pads to `512` tokens with `<|endoftext|>` (`151643`)
//! - Runs layers `0..=26` via double-buffered async PCIe streaming (~1.1 GB peak VRAM)
//! - Extracts hidden states after layers `8`, `17`, and `26` (HF indices `(9, 18, 27)`)
//! - Concatenates per token into row-major `[512, 3 * hidden_size]` BF16 (`[512, 12288]` on 9B)

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{AttentionMaskMode, DenseSdpaArgs, RmsNormArgs, RopeTableArgs};
use ion_model::{Dtype, Qwen3VlTextConfig, Tokenizer, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, StagingSlot, estimate_staged_bytes, f32_to_bf16_bytes,
    fp16_bytes_to_f32,
};

pub const FLUX2_MAX_SEQ_LEN: usize = 512;
const FLUX2_TAP_LAYERS: [usize; 3] = [8, 17, 26]; // HF hidden_states[9], [18], [27]

/// Encoded FLUX.2-klein text conditioning (`[seq_len, 3 * hidden_size]` BF16).
#[derive(Clone, Debug)]
pub struct Flux2PromptEmbeds {
    pub hidden_bf16: Vec<u8>,
    pub seq_len: usize,
    pub joint_dim: usize,
}

/// Bounded host-RAM LRU cache for FLUX.2 prompt embeddings (instant seed re-rolls
/// and zero-cost repeated empty negative prompts).
pub struct Flux2PromptCache {
    capacity: usize,
    entries: VecDeque<(String, Flux2PromptEmbeds)>,
}

impl Flux2PromptCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(&mut self, prompt: &str) -> Option<Flux2PromptEmbeds> {
        let pos = self.entries.iter().position(|(k, _)| k == prompt)?;
        let entry = self.entries.remove(pos)?;
        let val = entry.1.clone();
        self.entries.push_front(entry);
        Some(val)
    }

    pub fn insert(&mut self, prompt: &str, val: Flux2PromptEmbeds) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == prompt) {
            self.entries.remove(pos);
        }
        self.entries.push_front((prompt.to_owned(), val));
        while self.entries.len() > self.capacity {
            self.entries.pop_back();
        }
    }
}

/// Layer-streamed `Qwen3ForCausalLM` encoder runtime for FLUX.2-klein.
pub struct Flux2TextEncoder {
    cfg: Qwen3VlTextConfig,
    tokenizer: Tokenizer,
    weights: WeightIndex,
    pad_token_id: u32,
}

impl Flux2TextEncoder {
    pub fn open(
        cfg: Qwen3VlTextConfig,
        tokenizer_path: &Path,
        weight_paths: &[PathBuf],
    ) -> Result<Self> {
        let max_tap = *FLUX2_TAP_LAYERS.last().unwrap();
        if cfg.num_hidden_layers <= max_tap {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/config.json".into(),
                detail: format!(
                    "Qwen3 text encoder has {} layers, need at least {} for FLUX.2-klein taps",
                    cfg.num_hidden_layers,
                    max_tap + 1
                ),
            });
        }
        let tokenizer = Tokenizer::from_file(tokenizer_path)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let pad_token_id = tokenizer
            .special_token_id("<|endoftext|>")
            .or(cfg.bos_token_id)
            .unwrap_or(151_643);
        Ok(Self {
            cfg,
            tokenizer,
            weights,
            pad_token_id,
        })
    }

    /// Encodes `prompt` into `[512, 3 * hidden_size]` BF16 hidden states and drops all
    /// temporary GPU staging and activation buffers before returning.
    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        prompt: &str,
    ) -> Result<Flux2PromptEmbeds> {
        let formatted = format!(
            "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let mut ids = self.tokenizer.encode(&formatted);
        if ids.is_empty() {
            ids.push(self.pad_token_id);
        }
        let real_len = ids.len().min(FLUX2_MAX_SEQ_LEN);
        ids.truncate(FLUX2_MAX_SEQ_LEN);
        ids.resize(FLUX2_MAX_SEQ_LEN, self.pad_token_id);

        let seq_len = FLUX2_MAX_SEQ_LEN;
        let h_dim = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;

        // Gather only the 512 rows from mmap'd `model.embed_tokens.weight` on CPU (~4 MB)
        // instead of staging the full 1.24 GB vocabulary table into VRAM.
        let hidden = self.gather_embed_tokens(stream, &ids)?;

        let (cos_h, sin_h) = build_1d_rope_tables(seq_len, self.cfg.head_dim, self.cfg.rope_theta);
        let cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        let norm_buf = GpuBuffer::alloc(seq_len * h_dim * 2)?;
        let q_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let k_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let v_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let attn_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let proj_buf = GpuBuffer::alloc(seq_len * h_dim * 2)?;
        let gate_buf = GpuBuffer::alloc(seq_len * self.cfg.intermediate_size * 2)?;
        let up_buf = GpuBuffer::alloc(seq_len * self.cfg.intermediate_size * 2)?;

        let layers_to_run = FLUX2_TAP_LAYERS[FLUX2_TAP_LAYERS.len() - 1] + 1;
        let slot_bytes = self.estimate_layer_bytes(0);
        let mut staging = DoubleBufferedStaging::new(slot_bytes)?;

        let mut cur_layer = {
            let slot = staging.begin_pack(0)?;
            let w = self.stage_layer(slot, 0)?;
            staging.commit_copy(0)?;
            w
        };

        let mut taps: Vec<Vec<u8>> = Vec::with_capacity(FLUX2_TAP_LAYERS.len());

        for layer_idx in 0..layers_to_run {
            let cur_slot = layer_idx & 1;
            staging.begin_compute(cur_slot, stream)?;
            self.dispatch_layer(
                ops,
                linear,
                stream,
                &cur_layer,
                seq_len,
                real_len,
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
                let w = self.stage_layer(slot, layer_idx + 1)?;
                staging.commit_copy(next_slot)?;
                Some(w)
            } else {
                None
            };

            if FLUX2_TAP_LAYERS.contains(&layer_idx) {
                stream.synchronize()?;
                taps.push(hidden.read_to_vec(seq_len * h_dim * 2)?);
            }

            if let Some(nl) = next_layer {
                cur_layer = nl;
            }
        }
        staging.finish(stream)?;

        // Interleave tapped layers per token: `[3, seq_len, h_dim] -> [seq_len, 3 * h_dim]`.
        let num_taps = taps.len();
        let row_bytes = h_dim * 2;
        let mut out_bf16 = Vec::with_capacity(seq_len * num_taps * row_bytes);
        for tok in 0..seq_len {
            let start = tok * row_bytes;
            for tap in &taps {
                out_bf16.extend_from_slice(&tap[start..start + row_bytes]);
            }
        }

        Ok(Flux2PromptEmbeds {
            hidden_bf16: out_bf16,
            seq_len,
            joint_dim: num_taps * h_dim,
        })
    }

    fn gather_embed_tokens(&self, stream: &Stream, token_ids: &[u32]) -> Result<GpuBuffer> {
        let key = "model.embed_tokens.weight";
        let (info, bytes) = self
            .weights
            .tensor(key)
            .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
        let h_dim = self.cfg.hidden_size;
        if info.shape.len() != 2 || info.shape[1] as usize != h_dim || info.shape[0] == 0 {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!(
                    "expected 2D embed_tokens [vocab, {h_dim}], got {:?}",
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

        let seq = token_ids.len();
        let mut gathered = Vec::with_capacity(seq * h_dim * 2);
        match info.dtype {
            Dtype::Bf16 => {
                let row_bytes = h_dim * 2;
                if bytes.len() != vocab * row_bytes {
                    return Err(EngineError::InvalidWeight {
                        name: key.to_owned(),
                        detail: format!(
                            "BF16 embed_tokens {} bytes != expected {}",
                            bytes.len(),
                            vocab * row_bytes
                        ),
                    });
                }
                for &tid in token_ids {
                    let s = (tid as usize) * row_bytes;
                    gathered.extend_from_slice(&bytes[s..s + row_bytes]);
                }
            }
            Dtype::F16 => {
                let row_bytes = h_dim * 2;
                for &tid in token_ids {
                    let s = (tid as usize) * row_bytes;
                    let f32_row = fp16_bytes_to_f32(&bytes[s..s + row_bytes]);
                    gathered.extend_from_slice(&f32_to_bf16_bytes(&f32_row));
                }
            }
            Dtype::F32 => {
                let row_bytes = h_dim * 4;
                for &tid in token_ids {
                    let s = (tid as usize) * row_bytes;
                    let f32_row: Vec<f32> = bytes[s..s + row_bytes]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    gathered.extend_from_slice(&f32_to_bf16_bytes(&f32_row));
                }
            }
            ref other => {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("unsupported embed_tokens dtype {other:?}"),
                });
            }
        }

        let out = GpuBuffer::alloc(seq * h_dim * 2)?;
        out.write_from_host_on_stream(stream, &gathered)?;
        Ok(out)
    }

    fn estimate_layer_bytes(&self, layer_idx: usize) -> usize {
        let p = format!("model.layers.{layer_idx}");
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

    fn stage_layer(&self, slot: &mut StagingSlot, layer_idx: usize) -> Result<StagedQwen3Layer> {
        let c = &self.cfg;
        let p = format!("model.layers.{layer_idx}");
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;

        Ok(StagedQwen3Layer {
            in_norm: slot.stage_bf16_vec_checked(
                &self.weights,
                &format!("{p}.input_layernorm.weight"),
                c.hidden_size,
            )?,
            post_norm: slot.stage_bf16_vec_checked(
                &self.weights,
                &format!("{p}.post_attention_layernorm.weight"),
                c.hidden_size,
            )?,
            q_norm: slot.stage_optional_bf16_vec(
                &self.weights,
                &format!("{p}.self_attn.q_norm.weight"),
                c.head_dim,
            )?,
            k_norm: slot.stage_optional_bf16_vec(
                &self.weights,
                &format!("{p}.self_attn.k_norm.weight"),
                c.head_dim,
            )?,
            q_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                c.hidden_size,
            )?,
            k_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                c.hidden_size,
            )?,
            v_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                c.hidden_size,
            )?,
            o_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.self_attn.o_proj"),
                c.hidden_size,
                q_dim,
            )?,
            gate_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.mlp.gate_proj"),
                c.intermediate_size,
                c.hidden_size,
            )?,
            up_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.mlp.up_proj"),
                c.intermediate_size,
                c.hidden_size,
            )?,
            down_proj: slot.stage_linear_checked(
                &self.weights,
                &format!("{p}.mlp.down_proj"),
                c.hidden_size,
                c.intermediate_size,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_layer(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        layer: &StagedQwen3Layer,
        seq_len: usize,
        real_len: usize,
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
        let c = &self.cfg;
        let q_dim = c.num_attention_heads * c.head_dim;
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: layer.in_norm,
                    out: norm_buf.ptr(),
                    rows: seq_len as u32,
                    dim: c.hidden_size as u32,
                    eps: c.rms_norm_eps,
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
                    c.num_attention_heads as u32,
                    c.head_dim as u32,
                    c.rms_norm_eps,
                )?;
            }
            if let Some(kn) = layer.k_norm {
                ops.head_rmsnorm_bf16(
                    stream,
                    k_buf.ptr(),
                    Some(kn),
                    seq_len as u32,
                    c.num_key_value_heads as u32,
                    c.head_dim as u32,
                    c.rms_norm_eps,
                )?;
            }
            ops.rope_table_bf16(
                stream,
                &RopeTableArgs {
                    x: q_buf.ptr(),
                    cos_table: cos_ptr,
                    sin_table: sin_ptr,
                    tokens: seq_len as u32,
                    heads: c.num_attention_heads as u32,
                    head_dim: c.head_dim as u32,
                    rot_half: (c.head_dim / 2) as u32,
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
                    heads: c.num_key_value_heads as u32,
                    head_dim: c.head_dim as u32,
                    rot_half: (c.head_dim / 2) as u32,
                    interleaved: false,
                },
            )?;

            // Exact right-padded causal attention matching HF `attention_mask`:
            // - Real tokens `0..real_len` attend causally over `0..=i`
            // - Right-pad tokens `real_len..seq_len` attend bidirectionally over `0..real_len`
            ops.dense_sdpa_bf16(
                stream,
                &DenseSdpaArgs {
                    q: q_buf.ptr(),
                    k: k_buf.ptr(),
                    v: v_buf.ptr(),
                    out: attn_buf.ptr(),
                    q_len: real_len as u32,
                    kv_len: real_len as u32,
                    q_heads: c.num_attention_heads as u32,
                    kv_heads: c.num_key_value_heads as u32,
                    head_dim: c.head_dim as u32,
                    scale,
                    mask: AttentionMaskMode::Causal { q_offset: 0 },
                },
            )?;
            if real_len < seq_len {
                let pad_q_off = real_len * q_dim * 2;
                ops.dense_sdpa_bf16(
                    stream,
                    &DenseSdpaArgs {
                        q: q_buf.ptr().offset(pad_q_off),
                        k: k_buf.ptr(),
                        v: v_buf.ptr(),
                        out: attn_buf.ptr().offset(pad_q_off),
                        q_len: (seq_len - real_len) as u32,
                        kv_len: real_len as u32,
                        q_heads: c.num_attention_heads as u32,
                        kv_heads: c.num_key_value_heads as u32,
                        head_dim: c.head_dim as u32,
                        scale,
                        mask: AttentionMaskMode::Bidirectional,
                    },
                )?;
            }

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
                (seq_len * c.hidden_size) as u32,
            )?;

            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: layer.post_norm,
                    out: norm_buf.ptr(),
                    rows: seq_len as u32,
                    dim: c.hidden_size as u32,
                    eps: c.rms_norm_eps,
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
                (seq_len * c.intermediate_size) as u64,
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
                (seq_len * c.hidden_size) as u32,
            )?;
        }
        Ok(())
    }
}

struct StagedQwen3Layer {
    in_norm: DevicePtr,
    post_norm: DevicePtr,
    q_norm: Option<DevicePtr>,
    k_norm: Option<DevicePtr>,
    q_proj: MediaLinearWeight,
    k_proj: MediaLinearWeight,
    v_proj: MediaLinearWeight,
    o_proj: MediaLinearWeight,
    gate_proj: MediaLinearWeight,
    up_proj: MediaLinearWeight,
    down_proj: MediaLinearWeight,
}

fn build_1d_rope_tables(seq_len: usize, head_dim: usize, rope_theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    let mut cos = vec![0f32; seq_len * half];
    let mut sin = vec![0f32; seq_len * half];
    for pos in 0..seq_len {
        let base = pos * half;
        for i in 0..half {
            let angle = (pos as f64) * inv_freq[i];
            cos[base + i] = angle.cos() as f32;
            sin[base + i] = angle.sin() as f32;
        }
    }
    (cos, sin)
}
