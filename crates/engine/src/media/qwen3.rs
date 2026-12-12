use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{AttentionMaskMode, DenseSdpaArgs, RmsNormArgs, RopeTableArgs};
use ion_model::{Dtype, QuantScheme, Qwen3VlTextConfig, WeightIndex, tensor_quant_scheme};

use crate::error::{EngineError, Result};
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, StagingSlot, estimate_staged_bytes, f32_to_bf16_bytes,
    fp16_bytes_to_f32, with_weight_read_ahead,
};

pub(super) fn user_turn(prompt: &str, assistant_header: bool) -> String {
    let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
    if assistant_header {
        text.push_str("<|im_start|>assistant\n");
    }
    text
}

fn text_layer_projections(prefix: &str) -> [String; 7] {
    [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ]
    .map(|name| format!("{prefix}.{name}"))
}

pub(super) struct Qwen3Text<'a> {
    pub cfg: &'a Qwen3VlTextConfig,
    pub weights: &'a WeightIndex,
    pub prefix: &'a str,
    /// Skips the FP8 attention fast path, for callers that read every row.
    pub exact_attention: bool,
}

pub(super) struct TextSequence<'a> {
    pub hidden: &'a mut GpuBuffer,
    pub attended_tokens: usize,
}

impl Qwen3Text<'_> {
    pub fn embed(
        &self,
        ops: Option<&KernelOps>,
        stream: &Stream,
        token_ids: &[u32],
    ) -> Result<GpuBuffer> {
        let key = format!("{}embed_tokens.weight", self.prefix);
        let (info, bytes) = self
            .weights
            .tensor(&key)
            .ok_or_else(|| EngineError::MissingWeight(key.clone()))?;
        let seq = token_ids.len();
        let h_dim = self.cfg.hidden_size;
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

        match (&info.dtype, ops) {
            (Dtype::I8, Some(ops)) => {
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
                let sc_key = format!("{}embed_tokens.weight_scale", self.prefix);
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
                let embed_prefix = format!("{}embed_tokens", self.prefix);
                let needs_convrot = matches!(
                    tensor_quant_scheme(self.weights, &embed_prefix),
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
            (Dtype::Bf16, _) | (Dtype::F16 | Dtype::F32, None) => {
                let row_bytes = if info.dtype == Dtype::F32 {
                    h_dim * 4
                } else {
                    h_dim * 2
                };
                if vocab.checked_mul(row_bytes) != Some(bytes.len()) {
                    return Err(EngineError::InvalidWeight {
                        name: key,
                        detail: format!(
                            "embed_tokens has {} bytes for {vocab} rows of {row_bytes}",
                            bytes.len()
                        ),
                    });
                }
                let mut gathered = Vec::with_capacity(seq * h_dim * 2);
                for &id in token_ids {
                    let start = id as usize * row_bytes;
                    let row = &bytes[start..start + row_bytes];
                    match info.dtype {
                        Dtype::Bf16 => gathered.extend_from_slice(row),
                        Dtype::F16 => gathered.extend(f32_to_bf16_bytes(&fp16_bytes_to_f32(row))),
                        Dtype::F32 => {
                            let values: Vec<_> = row
                                .chunks_exact(4)
                                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                                .collect();
                            gathered.extend(f32_to_bf16_bytes(&values));
                        }
                        _ => unreachable!(),
                    }
                }
                out.write_from_host_on_stream(stream, &gathered)?;
            }
            (other, _) => {
                return Err(EngineError::InvalidWeight {
                    name: key,
                    detail: format!("unsupported embed_tokens dtype {other:?}"),
                });
            }
        }
        Ok(out)
    }

    pub fn slot_bytes(&self, layers: usize) -> usize {
        (0..layers)
            .map(|idx| self.estimate_layer_bytes(idx))
            .max()
            .unwrap_or(0)
    }

    fn estimate_layer_bytes(&self, idx: usize) -> usize {
        let p = format!("{}layers.{idx}", self.prefix);
        let extras = vec![
            format!("{p}.input_layernorm.weight"),
            format!("{p}.self_attn.q_norm.weight"),
            format!("{p}.self_attn.k_norm.weight"),
            format!("{p}.post_attention_layernorm.weight"),
        ];
        estimate_staged_bytes(self.weights, &text_layer_projections(&p), &extras)
    }

    fn stage_layer(&self, slot: &mut StagingSlot, idx: usize) -> Result<StagedLayer> {
        let c = self.cfg;
        let p = format!("{}layers.{idx}", self.prefix);
        let q = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let in_norm = slot.stage_bf16_vec_checked(
            self.weights,
            &format!("{p}.input_layernorm.weight"),
            c.hidden_size,
        )?;
        let post_norm = slot.stage_bf16_vec_checked(
            self.weights,
            &format!("{p}.post_attention_layernorm.weight"),
            c.hidden_size,
        )?;
        let q_norm = slot.stage_optional_bf16_vec(
            self.weights,
            &format!("{p}.self_attn.q_norm.weight"),
            c.head_dim,
        )?;
        let k_norm = slot.stage_optional_bf16_vec(
            self.weights,
            &format!("{p}.self_attn.k_norm.weight"),
            c.head_dim,
        )?;
        let names = text_layer_projections(&p);
        let [
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        ] = names;
        let mut projection =
            |name, output, input| slot.stage_linear_checked(self.weights, name, output, input);
        Ok(StagedLayer {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
            q_proj: projection(&q_proj, q, c.hidden_size)?,
            k_proj: projection(&k_proj, kv, c.hidden_size)?,
            v_proj: projection(&v_proj, kv, c.hidden_size)?,
            o_proj: projection(&o_proj, c.hidden_size, q)?,
            gate_proj: projection(&gate_proj, c.intermediate_size, c.hidden_size)?,
            up_proj: projection(&up_proj, c.intermediate_size, c.hidden_size)?,
            down_proj: projection(&down_proj, c.hidden_size, c.intermediate_size)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        sequences: &mut [TextSequence<'_>],
        seq_len: usize,
        rope: (Vec<f32>, Vec<f32>),
        layers: usize,
        slot_bytes: usize,
        mut after_layer: impl FnMut(usize, &mut [TextSequence<'_>]) -> Result<()>,
    ) -> Result<GpuBuffer> {
        let c = self.cfg;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let cos_gpu = GpuBuffer::from_f32(&rope.0)?;
        let sin_gpu = GpuBuffer::from_f32(&rope.1)?;
        let norm_buf = GpuBuffer::alloc(seq_len * c.hidden_size * 2)?;
        let q_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let k_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let v_buf = GpuBuffer::alloc(seq_len * kv_dim * 2)?;
        let attn_buf = GpuBuffer::alloc(seq_len * q_dim * 2)?;
        let proj_buf = GpuBuffer::alloc(seq_len * c.hidden_size * 2)?;
        let gate_buf = GpuBuffer::alloc(seq_len * c.intermediate_size * 2)?;
        let up_buf = GpuBuffer::alloc(seq_len * c.intermediate_size * 2)?;
        if layers == 0 {
            return Ok(norm_buf);
        }

        let mut staging = DoubleBufferedStaging::new(slot_bytes)?;
        with_weight_read_ahead(
            self.weights,
            &format!("{}layers", self.prefix),
            |read_ahead| {
                if layers > 1 {
                    read_ahead(1);
                }
                let mut current = self.stage_layer(staging.begin_pack(0)?, 0)?;
                staging.commit_copy(0)?;
                for idx in 0..layers {
                    let slot = idx & 1;
                    staging.begin_compute(slot, stream)?;
                    for sequence in sequences.iter() {
                        self.dispatch_text_layer(
                            ops,
                            linear,
                            stream,
                            &current,
                            seq_len,
                            sequence.attended_tokens,
                            sequence.hidden,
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
                    }
                    staging.end_compute(slot, stream)?;
                    if idx + 1 < layers {
                        if idx + 2 < layers {
                            read_ahead(idx + 2);
                        }
                        let next_slot = slot ^ 1;
                        current = self.stage_layer(staging.begin_pack(next_slot)?, idx + 1)?;
                        staging.commit_copy(next_slot)?;
                    }
                    after_layer(idx, sequences)?;
                }
                staging.finish(stream)
            },
        )?;
        Ok(norm_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_text_layer(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        layer: &StagedLayer,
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
        let c = self.cfg;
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
            linear.forward_triple_shared_x(
                ops,
                stream,
                norm_buf.ptr(),
                seq_len,
                &layer.q_proj,
                q_buf.ptr(),
                &[],
                &layer.k_proj,
                k_buf.ptr(),
                &[],
                &layer.v_proj,
                v_buf.ptr(),
                &[],
            )?;

            for (buffer, weight, heads) in [
                (q_buf, layer.q_norm, c.num_attention_heads),
                (k_buf, layer.k_norm, c.num_key_value_heads),
            ] {
                if let Some(weight) = weight {
                    ops.head_rmsnorm_bf16(
                        stream,
                        buffer.ptr(),
                        Some(weight),
                        seq_len as u32,
                        heads as u32,
                        c.head_dim as u32,
                        c.rms_norm_eps,
                    )?;
                }
            }
            for (buffer, heads) in [
                (q_buf, c.num_attention_heads),
                (k_buf, c.num_key_value_heads),
            ] {
                ops.rope_table_bf16(
                    stream,
                    &RopeTableArgs {
                        x: buffer.ptr(),
                        cos_table: cos_ptr,
                        sin_table: sin_ptr,
                        tokens: seq_len as u32,
                        heads: heads as u32,
                        head_dim: c.head_dim as u32,
                        rot_half: (c.head_dim / 2) as u32,
                        interleaved: false,
                    },
                )?;
            }

            let causal = DenseSdpaArgs {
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
            };
            if self.exact_attention {
                ops.dense_sdpa_full_precision_bf16(stream, &causal)?;
            } else {
                ops.dense_sdpa_bf16(stream, &causal)?;
            }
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
            linear.forward_pair_shared_x(
                ops,
                stream,
                norm_buf.ptr(),
                seq_len,
                (&layer.gate_proj, gate_buf.ptr(), &[]),
                (&layer.up_proj, up_buf.ptr(), &[]),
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

struct StagedLayer {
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
