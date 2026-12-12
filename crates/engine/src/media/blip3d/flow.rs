//! The flow transformer shared by all three `BLIP-3D` stages: a time-modulated
//! transformer over tokens with integer 3D coordinates, attending to a context
//! sequence. The structure stage feeds it a dense 16^3 grid, the geometry and
//! material stages the occupied cells of a 32^3 grid.

use ion_hal::DevicePtr;
use ion_kernels::linear::{MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, LayerNormArgs,
    RopeTableArgs,
};
use ion_model::{Blip3dFlowConfig, Blip3dStage, WeightIndex};

use super::conditioning::ContextTokens;
use super::runtime::Blip3dRuntime;
use crate::error::{EngineError, Result};
use crate::media::streaming::{
    GpuBuffer, LoadedLinear, bf16_bytes_to_f32, f32_to_bf16_bytes, load_bf16_vec_checked,
    read_tensor_f32,
};

/// LayerNorm eps inside the blocks; the output norm uses a different one.
const BLOCK_NORM_EPS: f32 = 1e-6;
const OUTPUT_NORM_EPS: f32 = 1e-5;
/// Keeps the q/k RMS norm finite for an all-zero head.
const RMS_NORM_EPS: f32 = 1e-12;
const ROPE_THETA: f32 = 10_000.0;
const TIMESTEP_SCALE: f64 = 1000.0;
const TIMESTEP_MAX_PERIOD: f32 = 10_000.0;

/// Per-block modulation chunks, each `width` wide, in checkpoint order.
const MODULATION_CHUNKS: usize = 6;
const SHIFT_ATTN: usize = 0;
const SCALE_ATTN: usize = 1;
const GATE_ATTN: usize = 2;
const SHIFT_MLP: usize = 3;
const SCALE_MLP: usize = 4;
const GATE_MLP: usize = 5;

/// A small linear layer evaluated on the host (the timestep path runs once per pass).
struct HostLinear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
}

impl HostLinear {
    fn load(weights: &WeightIndex, prefix: &str, out_dim: usize, in_dim: usize) -> Result<Self> {
        Ok(Self {
            weight: read_tensor_f32(weights, &format!("{prefix}.weight"), out_dim * in_dim)?,
            bias: read_tensor_f32(weights, &format!("{prefix}.bias"), out_dim)?,
            in_dim,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.weight
            .chunks_exact(self.in_dim)
            .zip(&self.bias)
            .map(|(row, bias)| row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>() + bias)
            .collect()
    }
}

fn silu(values: &mut [f32]) {
    for v in values {
        *v /= 1.0 + (-*v).exp();
    }
}

struct FlowBlock {
    /// Learned `[6 * width]` offset added to the shared timestep modulation.
    modulation: Vec<f32>,
    norm2_weight: GpuBuffer,
    norm2_bias: GpuBuffer,
    self_qkv: LoadedLinear,
    self_q_gamma: GpuBuffer,
    self_k_gamma: GpuBuffer,
    self_out: LoadedLinear,
    cross_q: LoadedLinear,
    /// Owns the `[2 * width, cond]` weight that `cross_k` and `cross_v` view.
    _cross_kv: LoadedLinear,
    cross_k: MediaLinearWeight,
    cross_v: MediaLinearWeight,
    cross_q_gamma: GpuBuffer,
    cross_k_gamma: GpuBuffer,
    cross_out: LoadedLinear,
    mlp_in: LoadedLinear,
    mlp_out: LoadedLinear,
}

impl FlowBlock {
    fn load(weights: &WeightIndex, prefix: &str, cfg: &Blip3dFlowConfig) -> Result<Self> {
        let width = cfg.width;
        let linear = |name: &str, out_dim: usize, in_dim: usize| {
            LoadedLinear::load_checked(weights, &format!("{prefix}.{name}"), out_dim, in_dim)
        };
        let vector =
            |name: &str| load_bf16_vec_checked(weights, &format!("{prefix}.{name}"), width);
        let cross_kv = linear("cross_attn.to_kv", 2 * width, cfg.cond_channels)?;
        Ok(Self {
            modulation: read_tensor_f32(
                weights,
                &format!("{prefix}.modulation"),
                MODULATION_CHUNKS * width,
            )?,
            norm2_weight: vector("norm2.weight")?,
            norm2_bias: vector("norm2.bias")?,
            self_qkv: linear("self_attn.to_qkv", 3 * width, width)?,
            self_q_gamma: vector("self_attn.q_rms_norm.gamma")?,
            self_k_gamma: vector("self_attn.k_rms_norm.gamma")?,
            self_out: linear("self_attn.to_out", width, width)?,
            cross_q: linear("cross_attn.to_q", width, width)?,
            cross_k: output_rows(&cross_kv.weight, 0, width, prefix)?,
            cross_v: output_rows(&cross_kv.weight, width, width, prefix)?,
            _cross_kv: cross_kv,
            cross_q_gamma: vector("cross_attn.q_rms_norm.gamma")?,
            cross_k_gamma: vector("cross_attn.k_rms_norm.gamma")?,
            cross_out: linear("cross_attn.to_out", width, width)?,
            mlp_in: linear("mlp.mlp.0", cfg.mlp_hidden, width)?,
            mlp_out: linear("mlp.mlp.2", width, cfg.mlp_hidden)?,
        })
    }
}

/// A view of `rows` output rows of a dense BF16 projection, starting at `first_row`.
fn output_rows(
    full: &MediaLinearWeight,
    first_row: usize,
    rows: usize,
    name: &str,
) -> Result<MediaLinearWeight> {
    if !matches!(full.encoding, MediaWeightEncoding::Bf16) {
        return Err(EngineError::InvalidWeight {
            name: format!("{name}.cross_attn.to_kv.weight"),
            detail: format!("expected a dense BF16 projection, got {:?}", full.encoding),
        });
    }
    Ok(MediaLinearWeight {
        out_features: rows,
        data: full.data.offset(first_row * full.in_features * 2),
        bias_bf16: full.bias_bf16.map(|bias| bias.offset(first_row * 2)),
        bias_f32: full.bias_f32.map(|bias| bias.offset(first_row * 4)),
        ..*full
    })
}

/// Token positions and activations of one sampling run over a fixed token set.
pub struct FlowSession {
    tokens: usize,
    context_capacity: usize,
    rope_cos: GpuBuffer,
    rope_sin: GpuBuffer,
    /// `[blocks, 6 * width]` BF16, rewritten for every timestep.
    modulation: GpuBuffer,
    input: GpuBuffer,
    x: GpuBuffer,
    h: GpuBuffer,
    qkv: GpuBuffer,
    q: GpuBuffer,
    k: GpuBuffer,
    v: GpuBuffer,
    attn: GpuBuffer,
    mlp: GpuBuffer,
    context_k: GpuBuffer,
    context_v: GpuBuffer,
    output: GpuBuffer,
}

pub struct FlowTransformer {
    cfg: Blip3dFlowConfig,
    input_layer: LoadedLinear,
    timestep_in: HostLinear,
    timestep_out: HostLinear,
    shared_modulation: HostLinear,
    blocks: Vec<FlowBlock>,
    out_layer: LoadedLinear,
}

impl FlowTransformer {
    pub fn load(weights: &WeightIndex, stage: Blip3dStage) -> Result<Self> {
        let prefix = stage.flow_prefix();
        let cfg = Blip3dFlowConfig::from_weights(weights, prefix)?;
        let width = cfg.width;
        let blocks = (0..cfg.num_blocks)
            .map(|i| FlowBlock::load(weights, &format!("{prefix}.blocks.{i}"), &cfg))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            input_layer: LoadedLinear::load_checked(
                weights,
                &format!("{prefix}.input_layer"),
                width,
                cfg.in_channels,
            )?,
            timestep_in: HostLinear::load(
                weights,
                &format!("{prefix}.t_embedder.mlp.0"),
                width,
                cfg.timestep_channels,
            )?,
            timestep_out: HostLinear::load(
                weights,
                &format!("{prefix}.t_embedder.mlp.2"),
                width,
                width,
            )?,
            shared_modulation: HostLinear::load(
                weights,
                &format!("{prefix}.adaLN_modulation.1"),
                MODULATION_CHUNKS * width,
                width,
            )?,
            blocks,
            out_layer: LoadedLinear::load_checked(
                weights,
                &format!("{prefix}.out_layer"),
                cfg.out_channels,
                width,
            )?,
            cfg,
        })
    }

    pub fn config(&self) -> &Blip3dFlowConfig {
        &self.cfg
    }

    /// Prepares a sampling run over tokens at `coords`, attending to at most
    /// `context_capacity` context tokens.
    pub fn begin(&self, coords: &[[u32; 3]], context_capacity: usize) -> Result<FlowSession> {
        let cfg = &self.cfg;
        let tokens = coords.len();
        if tokens == 0 {
            return Err(EngineError::InvalidMediaRequest(
                "a flow needs at least one token".into(),
            ));
        }
        let (cos, sin) = rope_tables(coords, cfg.head_dim);
        let rows = |cols: usize| GpuBuffer::alloc(tokens * cols * 2);
        Ok(FlowSession {
            tokens,
            context_capacity,
            rope_cos: GpuBuffer::from_f32(&cos)?,
            rope_sin: GpuBuffer::from_f32(&sin)?,
            modulation: GpuBuffer::alloc(cfg.num_blocks * MODULATION_CHUNKS * cfg.width * 2)?,
            input: rows(cfg.in_channels)?,
            x: rows(cfg.width)?,
            h: rows(cfg.width)?,
            qkv: rows(3 * cfg.width)?,
            q: rows(cfg.width)?,
            k: rows(cfg.width)?,
            v: rows(cfg.width)?,
            attn: rows(cfg.width)?,
            mlp: rows(cfg.mlp_hidden)?,
            context_k: GpuBuffer::alloc(context_capacity * cfg.width * 2)?,
            context_v: GpuBuffer::alloc(context_capacity * cfg.width * 2)?,
            output: rows(cfg.out_channels)?,
        })
    }

    /// Predicts the velocity for `x` (`[tokens, in_channels]`) at flow time `t` in `0..=1`.
    pub fn velocity(
        &self,
        rt: &Blip3dRuntime,
        session: &FlowSession,
        x: &[f32],
        t: f64,
        context: &ContextTokens,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        if x.len() != session.tokens * cfg.in_channels
            || context.tokens == 0
            || context.tokens > session.context_capacity
        {
            return Err(EngineError::InvalidMediaRequest(format!(
                "flow input of {} values and {} context tokens does not fit a session of {} tokens x {} channels and {} context tokens",
                x.len(),
                context.tokens,
                session.tokens,
                cfg.in_channels,
                session.context_capacity
            )));
        }
        let pass = Pass {
            rt,
            cfg,
            s: session,
            context,
        };
        session
            .input
            .write_from_host_on_stream(&rt.stream, &f32_to_bf16_bytes(x))?;
        session
            .modulation
            .write_from_host_on_stream(&rt.stream, &f32_to_bf16_bytes(&self.modulation(t)))?;
        rt.project(
            &self.input_layer.weight,
            &session.input,
            &session.x,
            session.tokens,
        )?;
        for (index, block) in self.blocks.iter().enumerate() {
            pass.run_block(block, index)?;
        }
        pass.layer_norm(&session.h, None, OUTPUT_NORM_EPS)?;
        rt.project(
            &self.out_layer.weight,
            &session.h,
            &session.output,
            session.tokens,
        )?;
        rt.stream.synchronize()?;
        let bytes = session.tokens * cfg.out_channels * 2;
        Ok(bf16_bytes_to_f32(&session.output.read_to_vec(bytes)?))
    }

    /// Row-major `[blocks, 6 * width]` modulation for flow time `t`.
    fn modulation(&self, t: f64) -> Vec<f32> {
        let half = self.cfg.timestep_channels / 2;
        let scaled = (TIMESTEP_SCALE * t) as f32;
        let angles: Vec<f32> = (0..half)
            .map(|j| scaled * (-TIMESTEP_MAX_PERIOD.ln() * j as f32 / half as f32).exp())
            .collect();
        let embedding: Vec<f32> = angles
            .iter()
            .map(|a| a.cos())
            .chain(angles.iter().map(|a| a.sin()))
            .collect();
        let mut hidden = self.timestep_in.apply(&embedding);
        silu(&mut hidden);
        let mut time = self.timestep_out.apply(&hidden);
        silu(&mut time);
        let shared = self.shared_modulation.apply(&time);
        self.blocks
            .iter()
            .flat_map(|block| {
                block
                    .modulation
                    .iter()
                    .zip(&shared)
                    .map(|(own, all)| own + all)
            })
            .collect()
    }
}

/// Token coordinates of a dense `res^3` grid in row-major `(x, y, z)` order.
pub fn dense_grid_coords(res: usize) -> Vec<[u32; 3]> {
    (0..res * res * res)
        .map(|index| [index / (res * res), index / res % res, index % res].map(|c| c as u32))
        .collect()
}

/// Per-token RoPE tables `[tokens, head_dim / 2]`: three equal axis bands over
/// `(x, y, z)`, with the leftover pairs left unrotated.
fn rope_tables(coords: &[[u32; 3]], head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let pairs = head_dim / 2;
    let band = pairs / 3;
    let freqs: Vec<f32> = (0..band)
        .map(|j| 1.0 / ROPE_THETA.powf(j as f32 / band as f32))
        .collect();
    let mut cos = vec![1.0f32; coords.len() * pairs];
    let mut sin = vec![0.0f32; coords.len() * pairs];
    for (token, coord) in coords.iter().enumerate() {
        for (axis, position) in coord.iter().enumerate() {
            for (j, freq) in freqs.iter().enumerate() {
                let phase = *position as f32 * freq;
                let slot = token * pairs + axis * band + j;
                cos[slot] = phase.cos();
                sin[slot] = phase.sin();
            }
        }
    }
    (cos, sin)
}

/// One forward pass: the kernel launches of a block over a session's buffers.
struct Pass<'a> {
    rt: &'a Blip3dRuntime,
    cfg: &'a Blip3dFlowConfig,
    s: &'a FlowSession,
    context: &'a ContextTokens,
}

impl Pass<'_> {
    fn run_block(&self, block: &FlowBlock, index: usize) -> Result<()> {
        let (rt, s) = (self.rt, self.s);
        let (tokens, width) = (s.tokens, self.cfg.width);
        let chunk = |which: usize| {
            s.modulation
                .ptr()
                .offset((index * MODULATION_CHUNKS + which) * width * 2)
        };

        self.layer_norm(&s.h, None, BLOCK_NORM_EPS)?;
        self.modulate(chunk(SCALE_ATTN), chunk(SHIFT_ATTN))?;
        rt.project(&block.self_qkv.weight, &s.h, &s.qkv, tokens)?;
        // SAFETY: `qkv` holds `[tokens, 3 * width]` and `q`, `k`, `v` `[tokens, width]` BF16.
        unsafe {
            rt.ops.split_qkv_rows_bf16(
                &rt.stream,
                s.qkv.ptr(),
                s.q.ptr(),
                s.k.ptr(),
                s.v.ptr(),
                tokens as u32,
                width as u32,
            )?;
        }
        self.rms_norm(&s.q, &block.self_q_gamma, tokens)?;
        self.rms_norm(&s.k, &block.self_k_gamma, tokens)?;
        self.rotate(&s.q)?;
        self.rotate(&s.k)?;
        self.attend(&s.k, &s.v, tokens)?;
        rt.project(&block.self_out.weight, &s.attn, &s.h, tokens)?;
        self.gate_add(chunk(GATE_ATTN))?;

        let norm2 = (&block.norm2_weight, &block.norm2_bias);
        self.layer_norm(&s.h, Some(norm2), BLOCK_NORM_EPS)?;
        rt.project(&block.cross_q.weight, &s.h, &s.q, tokens)?;
        rt.project(
            &block.cross_k,
            &self.context.buf,
            &s.context_k,
            self.context.tokens,
        )?;
        rt.project(
            &block.cross_v,
            &self.context.buf,
            &s.context_v,
            self.context.tokens,
        )?;
        self.rms_norm(&s.q, &block.cross_q_gamma, tokens)?;
        self.rms_norm(&s.context_k, &block.cross_k_gamma, self.context.tokens)?;
        self.attend(&s.context_k, &s.context_v, self.context.tokens)?;
        rt.project(&block.cross_out.weight, &s.attn, &s.h, tokens)?;
        rt.add_rows(&s.x, &s.h, tokens * width)?;

        self.layer_norm(&s.h, None, BLOCK_NORM_EPS)?;
        self.modulate(chunk(SCALE_MLP), chunk(SHIFT_MLP))?;
        rt.project(&block.mlp_in.weight, &s.h, &s.mlp, tokens)?;
        rt.gelu(&s.mlp, tokens * self.cfg.mlp_hidden)?;
        rt.project(&block.mlp_out.weight, &s.mlp, &s.h, tokens)?;
        self.gate_add(chunk(GATE_MLP))
    }

    /// LayerNorm of the residual stream into `out`, with optional affine weights.
    fn layer_norm(
        &self,
        out: &GpuBuffer,
        affine: Option<(&GpuBuffer, &GpuBuffer)>,
        eps: f32,
    ) -> Result<()> {
        let args = LayerNormArgs {
            x: self.s.x.ptr(),
            weight: affine.map(|(weight, _)| weight.ptr()),
            bias: affine.map(|(_, bias)| bias.ptr()),
            out: out.ptr(),
            rows: self.s.tokens as u32,
            dim: self.cfg.width as u32,
            eps,
        };
        // SAFETY: both buffers hold `[tokens, width]` BF16 and outlive the stream sync.
        unsafe { self.rt.ops.layernorm_bf16(&self.rt.stream, &args)? };
        Ok(())
    }

    /// `h = h * (1 + scale) + shift`, in place.
    fn modulate(&self, scale: DevicePtr, shift: DevicePtr) -> Result<()> {
        let args = AdalnModulateArgs {
            x_norm: self.s.h.ptr(),
            scale,
            shift: Some(shift),
            mod_indices: None,
            out: self.s.h.ptr(),
            tokens: self.s.tokens as u32,
            dim: self.cfg.width as u32,
            mod_stride: self.cfg.width as u32,
        };
        // SAFETY: `h` holds `[tokens, width]` and each chunk `width` BF16 values.
        unsafe { self.rt.ops.adaln_modulate_bf16(&self.rt.stream, &args)? };
        Ok(())
    }

    /// `x += gate * h`.
    fn gate_add(&self, gate: DevicePtr) -> Result<()> {
        let args = AdalnGateAddArgs {
            residual: self.s.x.ptr(),
            sublayer: self.s.h.ptr(),
            gate,
            mod_indices: None,
            tokens: self.s.tokens as u32,
            dim: self.cfg.width as u32,
            mod_stride: self.cfg.width as u32,
            use_tanh: false,
        };
        // SAFETY: `x` and `h` hold `[tokens, width]` and `gate` `width` BF16 values.
        unsafe { self.rt.ops.adaln_gate_add_bf16(&self.rt.stream, &args)? };
        Ok(())
    }

    /// Unit-RMS normalization per head, then the learned `[heads, head_dim]` gain.
    fn rms_norm(&self, x: &GpuBuffer, gamma: &GpuBuffer, rows: usize) -> Result<()> {
        let (heads, head_dim) = (self.cfg.num_heads as u32, self.cfg.head_dim as u32);
        // SAFETY: `x` holds `[rows, heads * head_dim]` and `gamma` one such row in BF16.
        unsafe {
            self.rt.ops.head_rmsnorm_bf16(
                &self.rt.stream,
                x.ptr(),
                None,
                rows as u32,
                heads,
                head_dim,
                RMS_NORM_EPS,
            )?;
            self.rt.ops.channel_scale_bf16(
                &self.rt.stream,
                x.ptr(),
                gamma.ptr(),
                x.ptr(),
                rows as u32,
                heads * head_dim,
                false,
            )?;
        }
        Ok(())
    }

    /// Applies the 3D RoPE of the session's token positions to `x` in place.
    fn rotate(&self, x: &GpuBuffer) -> Result<()> {
        let args = RopeTableArgs {
            x: x.ptr(),
            cos_table: self.s.rope_cos.ptr(),
            sin_table: self.s.rope_sin.ptr(),
            tokens: self.s.tokens as u32,
            heads: self.cfg.num_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rot_half: (self.cfg.head_dim / 2) as u32,
            interleaved: true,
        };
        // SAFETY: `x` holds `[tokens, width]` BF16 and the tables `[tokens, head_dim / 2]` F32.
        unsafe { self.rt.ops.rope_table_bf16(&self.rt.stream, &args)? };
        Ok(())
    }

    /// Attention of the queries in `q` over `kv_len` keys and values, into `attn`.
    fn attend(&self, k: &GpuBuffer, v: &GpuBuffer, kv_len: usize) -> Result<()> {
        let heads = self.cfg.num_heads as u32;
        let args = DenseSdpaArgs {
            q: self.s.q.ptr(),
            k: k.ptr(),
            v: v.ptr(),
            out: self.s.attn.ptr(),
            q_len: self.s.tokens as u32,
            kv_len: kv_len as u32,
            q_heads: heads,
            kv_heads: heads,
            head_dim: self.cfg.head_dim as u32,
            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
            mask: AttentionMaskMode::Bidirectional,
        };
        // The FP8 fast path costs the structure flow its parity with the reference
        // (velocity cosine 0.9973 against 0.9998), so the flow always attends in BF16.
        // SAFETY: `q` and `attn` hold `[tokens, width]`, `k` and `v` `[kv_len, width]` BF16.
        unsafe {
            self.rt
                .ops
                .dense_sdpa_full_precision_bf16(&self.rt.stream, &args)?;
        }
        Ok(())
    }
}
