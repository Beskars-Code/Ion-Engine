//! The `xf2` connector: a two-block transformer that maps Qwen hidden states to
//! flow context tokens. Each flow stage ships its own connector weights.
//!
//! Precision: weights, activations and attention are F32, as upstream
//! evaluates the connectors; the context rounds to BF16 once, after the codes.

use ion_kernels::ops::{Activation, AttentionMaskMode, DenseSdpaArgs};
use ion_model::{BLIP3D_CONNECTOR_PREFIX, Blip3dConnectorConfig, WeightIndex};

use super::codes::ConditionCodes;
use super::f32_linear::F32Linear;
use super::runtime::Blip3dRuntime;
use crate::error::{EngineError, Result};
use crate::media::streaming::{GpuBuffer, bf16_bytes_to_f32, read_tensor_f32};

const NORM_EPS: f32 = 1e-5;

struct Norm {
    weight: GpuBuffer,
    bias: GpuBuffer,
    dim: usize,
}

impl Norm {
    fn load(weights: &WeightIndex, prefix: &str, dim: usize) -> Result<Self> {
        let vector = |name: &str| {
            GpuBuffer::from_f32(&read_tensor_f32(weights, &format!("{prefix}.{name}"), dim)?)
        };
        Ok(Self {
            weight: vector("weight")?,
            bias: vector("bias")?,
            dim,
        })
    }

    /// Normalizes `rows` rows of `x` into `out` (the two may alias).
    fn apply(&self, rt: &Blip3dRuntime, x: &GpuBuffer, out: &GpuBuffer, rows: usize) -> Result<()> {
        // SAFETY: both buffers hold `rows * dim` F32 values and outlive the stream sync.
        unsafe {
            rt.ops.fm_layernorm_f32(
                &rt.stream,
                x.ptr(),
                Some(self.weight.ptr()),
                Some(self.bias.ptr()),
                out.ptr(),
                rows as u32,
                self.dim as u32,
                NORM_EPS,
            )?;
        }
        Ok(())
    }
}

struct ConnectorBlock {
    norm1: Norm,
    /// Query, key and value thirds of the checkpoint's `qkv` layer.
    qkv: [F32Linear; 3],
    q_norm: Norm,
    k_norm: Norm,
    proj: F32Linear,
    norm2: Norm,
    mlp_in: F32Linear,
    mlp_out: F32Linear,
}

impl ConnectorBlock {
    fn load(weights: &WeightIndex, prefix: &str, cfg: &Blip3dConnectorConfig) -> Result<Self> {
        let dim = cfg.dim;
        let weight = read_tensor_f32(weights, &format!("{prefix}.qkv.weight"), 3 * dim * dim)?;
        let bias = read_tensor_f32(weights, &format!("{prefix}.qkv.bias"), 3 * dim)?;
        let third = |i: usize| {
            F32Linear::upload(
                &weight[i * dim * dim..(i + 1) * dim * dim],
                &bias[i * dim..(i + 1) * dim],
            )
        };
        Ok(Self {
            norm1: Norm::load(weights, &format!("{prefix}.norm1"), dim)?,
            qkv: [third(0)?, third(1)?, third(2)?],
            q_norm: Norm::load(weights, &format!("{prefix}.q_norm"), cfg.head_dim)?,
            k_norm: Norm::load(weights, &format!("{prefix}.k_norm"), cfg.head_dim)?,
            proj: F32Linear::load(weights, &format!("{prefix}.proj"), dim, dim)?,
            norm2: Norm::load(weights, &format!("{prefix}.norm2"), dim)?,
            mlp_in: F32Linear::load(weights, &format!("{prefix}.mlp.0"), cfg.mlp_hidden, dim)?,
            mlp_out: F32Linear::load(weights, &format!("{prefix}.mlp.2"), dim, cfg.mlp_hidden)?,
        })
    }
}

/// F32 activations of one connector pass over `tokens` rows.
struct Scratch {
    x: GpuBuffer,
    h: GpuBuffer,
    /// Queries, keys and values.
    qkv: [GpuBuffer; 3],
    attn: GpuBuffer,
    mlp: GpuBuffer,
}

impl Scratch {
    fn alloc(cfg: &Blip3dConnectorConfig, tokens: usize) -> Result<Self> {
        let rows = |cols: usize| GpuBuffer::alloc(tokens * cols * 4);
        Ok(Self {
            x: rows(cfg.dim)?,
            h: rows(cfg.dim)?,
            qkv: [rows(cfg.dim)?, rows(cfg.dim)?, rows(cfg.dim)?],
            attn: rows(cfg.dim)?,
            mlp: rows(cfg.mlp_hidden)?,
        })
    }
}

pub struct Connector {
    cfg: Blip3dConnectorConfig,
    in_proj: F32Linear,
    blocks: Vec<ConnectorBlock>,
    out_norm: Norm,
    codes: ConditionCodes,
}

impl Connector {
    pub fn load(weights: &WeightIndex) -> Result<Self> {
        let cfg = Blip3dConnectorConfig::from_weights(weights)?;
        let prefix = BLIP3D_CONNECTOR_PREFIX;
        let blocks = (0..cfg.num_blocks)
            .map(|i| ConnectorBlock::load(weights, &format!("{prefix}.blocks.{i}"), &cfg))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            in_proj: F32Linear::load(weights, &format!("{prefix}.in_proj"), cfg.dim, cfg.in_dim)?,
            blocks,
            out_norm: Norm::load(weights, &format!("{prefix}.out_norm"), cfg.dim)?,
            codes: ConditionCodes::load(weights, cfg.dim)?,
            cfg,
        })
    }

    pub fn config(&self) -> &Blip3dConnectorConfig {
        &self.cfg
    }

    /// Codes this stage adds to its context rows after the connector.
    pub fn codes(&self) -> &ConditionCodes {
        &self.codes
    }

    /// Maps `[tokens, in_dim]` BF16 hidden rows to `[tokens, dim]` F32 rows on the host.
    pub fn forward(
        &self,
        rt: &Blip3dRuntime,
        hidden_bf16: &[u8],
        tokens: usize,
    ) -> Result<Vec<f32>> {
        if tokens == 0 || hidden_bf16.len() != tokens * self.cfg.in_dim * 2 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "connector input holds {} bytes, expected {tokens} rows of {} BF16 values",
                hidden_bf16.len(),
                self.cfg.in_dim
            )));
        }
        let s = Scratch::alloc(&self.cfg, tokens)?;
        let input = GpuBuffer::from_f32(&bf16_bytes_to_f32(hidden_bf16))?;
        self.in_proj
            .apply(rt, (&input, &s.x), tokens, false, Activation::None)?;
        for block in &self.blocks {
            self.run_block(rt, block, &s, tokens)?;
        }
        self.out_norm.apply(rt, &s.x, &s.h, tokens)?;
        rt.stream.synchronize()?;
        s.h.read_f32(tokens * self.cfg.dim)
    }

    fn run_block(
        &self,
        rt: &Blip3dRuntime,
        block: &ConnectorBlock,
        s: &Scratch,
        tokens: usize,
    ) -> Result<()> {
        let (heads, head_dim) = (self.cfg.num_heads, self.cfg.head_dim);
        block.norm1.apply(rt, &s.x, &s.h, tokens)?;
        for (layer, out) in block.qkv.iter().zip(&s.qkv) {
            layer.apply(rt, (&s.h, out), tokens, false, Activation::None)?;
        }
        let [q, k, v] = &s.qkv;
        block.q_norm.apply(rt, q, q, tokens * heads)?;
        block.k_norm.apply(rt, k, k, tokens * heads)?;
        let attention = DenseSdpaArgs {
            q: q.ptr(),
            k: k.ptr(),
            v: v.ptr(),
            out: s.attn.ptr(),
            q_len: tokens as u32,
            kv_len: tokens as u32,
            q_heads: heads as u32,
            kv_heads: heads as u32,
            head_dim: head_dim as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            mask: AttentionMaskMode::Bidirectional,
        };
        // SAFETY: every buffer holds `tokens` rows of `dim` F32 values and outlives the stream sync.
        unsafe { rt.ops.fm_attention_f32(&rt.stream, &attention)? };
        block
            .proj
            .apply(rt, (&s.attn, &s.x), tokens, true, Activation::None)?;

        block.norm2.apply(rt, &s.x, &s.h, tokens)?;
        block
            .mlp_in
            .apply(rt, (&s.h, &s.mlp), tokens, false, Activation::GeluTanh)?;
        block
            .mlp_out
            .apply(rt, (&s.mlp, &s.x), tokens, true, Activation::None)
    }
}
