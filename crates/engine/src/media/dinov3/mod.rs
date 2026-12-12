//! `DINOv3` image encoder: a ViT with a class token, register tokens and 2D
//! rotary positions on the patch tokens.
//!
//! Activations and weights are BF16 on the shared media kernels (the released
//! checkpoint is FP32). The whole model stays on the GPU while the encoder lives,
//! so one instance encodes several views without reloading.

mod rope;
mod weights;

use ion_hal::Stream;
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{AttentionMaskMode, DenseSdpaArgs, LayerNormArgs, RopeTableArgs};
use ion_model::{DinoV3Config, WeightIndex};

use self::weights::{AffineNorm, Block, load_linear};
use crate::error::{EngineError, Result};
use crate::media::streaming::{
    GpuBuffer, LoadedLinear, bf16_bytes_to_f32, f32_to_bf16_bytes, read_tensor_f32,
};

const IMAGE_CHANNELS: usize = 3;

pub struct DinoV3Encoder {
    cfg: DinoV3Config,
    /// Class token then register tokens, row-major `[prefix, hidden]` BF16.
    prefix_rows: Vec<u8>,
    patch_embed: LoadedLinear,
    blocks: Vec<Block>,
}

/// Kernel handles of one encoding pass and the token count they run over.
struct Pass<'a> {
    ops: &'a KernelOps,
    linear: &'a MediaLinearRunner,
    stream: &'a Stream,
    tokens: usize,
}

/// Activations of one pass, each `[tokens, width]` BF16.
struct Scratch {
    hidden: GpuBuffer,
    branch: GpuBuffer,
    query: GpuBuffer,
    key: GpuBuffer,
    value: GpuBuffer,
    attended: GpuBuffer,
    mlp: GpuBuffer,
    rope_cos: GpuBuffer,
    rope_sin: GpuBuffer,
}

impl DinoV3Encoder {
    pub fn load(cfg: DinoV3Config, weights: &WeightIndex) -> Result<Self> {
        let dim = cfg.hidden_size;
        let patch_values = IMAGE_CHANNELS * cfg.patch_size * cfg.patch_size;
        let mut prefix = read_tensor_f32(weights, "embeddings.cls_token", dim)?;
        prefix.extend(read_tensor_f32(
            weights,
            "embeddings.register_tokens",
            cfg.num_register_tokens * dim,
        )?);
        let blocks = (0..cfg.num_hidden_layers)
            .map(|index| Block::load(weights, &cfg, index))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            prefix_rows: f32_to_bf16_bytes(&prefix),
            patch_embed: load_linear(
                weights,
                "embeddings.patch_embeddings",
                dim,
                patch_values,
                None,
            )?,
            blocks,
            cfg,
        })
    }

    pub fn config(&self) -> &DinoV3Config {
        &self.cfg
    }

    /// Encodes one normalized image, channel-major `[3, height, width]`, into
    /// `[prefix + patches, hidden]` rows: class token, register tokens, then the
    /// patches in raster order.
    ///
    /// The rows are the last block's states under a plain layer norm; the
    /// checkpoint's own final norm is not applied (the readout TRELLIS-family
    /// models were trained on).
    pub fn encode(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        pixels: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let patch = self.cfg.patch_size;
        let fits = height > 0 && width > 0 && height % patch == 0 && width % patch == 0;
        if !fits || pixels.len() != IMAGE_CHANNELS * height * width {
            return Err(EngineError::InvalidMediaRequest(format!(
                "DINOv3 needs a {IMAGE_CHANNELS}-channel image whose sides are multiples of {patch}, got {width}x{height} with {} values",
                pixels.len()
            )));
        }
        let (grid_h, grid_w) = (height / patch, width / patch);
        let pass = Pass {
            ops,
            linear,
            stream,
            tokens: self.cfg.prefix_tokens() + grid_h * grid_w,
        };
        let scratch = self.embed(&pass, pixels, grid_h, grid_w)?;
        for block in &self.blocks {
            self.run_block(&pass, block, &scratch)?;
        }
        pass.layer_norm(
            None,
            &scratch.hidden,
            &scratch.branch,
            self.cfg.layer_norm_eps,
        )?;
        stream.synchronize()?;
        let bytes = scratch
            .branch
            .read_to_vec(pass.tokens * self.cfg.hidden_size * 2)?;
        Ok(bf16_bytes_to_f32(&bytes))
    }

    /// Projects the patches, puts the prefix tokens in front and allocates the pass buffers.
    fn embed(&self, pass: &Pass, pixels: &[f32], grid_h: usize, grid_w: usize) -> Result<Scratch> {
        let (dim, patches) = (self.cfg.hidden_size, grid_h * grid_w);
        let rows = patch_rows(pixels, self.cfg.patch_size, grid_h, grid_w);
        let input = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&rows))?;
        let projected = GpuBuffer::alloc(patches * dim * 2)?;
        pass.project_rows(&self.patch_embed.weight, &input, &projected, patches)?;
        pass.stream.synchronize()?;
        let mut hidden = self.prefix_rows.clone();
        hidden.extend(projected.read_to_vec(patches * dim * 2)?);

        let (cos, sin) = rope::tables(&self.cfg, grid_h, grid_w);
        let rows_of = |width: usize| GpuBuffer::alloc(pass.tokens * width * 2);
        Ok(Scratch {
            hidden: GpuBuffer::from_bytes(&hidden)?,
            branch: rows_of(dim)?,
            query: rows_of(dim)?,
            key: rows_of(dim)?,
            value: rows_of(dim)?,
            attended: rows_of(dim)?,
            mlp: rows_of(self.cfg.intermediate_size)?,
            rope_cos: GpuBuffer::from_f32(&cos)?,
            rope_sin: GpuBuffer::from_f32(&sin)?,
        })
    }

    fn run_block(&self, pass: &Pass, block: &Block, s: &Scratch) -> Result<()> {
        let (dim, heads, head_dim) = (
            self.cfg.hidden_size,
            self.cfg.num_attention_heads,
            self.cfg.head_dim(),
        );
        let eps = self.cfg.layer_norm_eps;
        pass.layer_norm(Some(&block.norm1), &s.hidden, &s.branch, eps)?;
        pass.project(&block.query.weight, &s.branch, &s.query)?;
        pass.project(&block.key.weight, &s.branch, &s.key)?;
        pass.project(&block.value.weight, &s.branch, &s.value)?;
        let rotate = |x: &GpuBuffer| RopeTableArgs {
            x: x.ptr(),
            cos_table: s.rope_cos.ptr(),
            sin_table: s.rope_sin.ptr(),
            tokens: pass.tokens as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            rot_half: (head_dim / 2) as u32,
            interleaved: false,
        };
        let attention = DenseSdpaArgs {
            q: s.query.ptr(),
            k: s.key.ptr(),
            v: s.value.ptr(),
            out: s.attended.ptr(),
            q_len: pass.tokens as u32,
            kv_len: pass.tokens as u32,
            q_heads: heads as u32,
            kv_heads: heads as u32,
            head_dim: head_dim as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            mask: AttentionMaskMode::Bidirectional,
        };
        // SAFETY: every buffer holds `tokens` rows of its width and outlives the stream sync.
        unsafe {
            pass.ops.rope_table_bf16(pass.stream, &rotate(&s.query))?;
            pass.ops.rope_table_bf16(pass.stream, &rotate(&s.key))?;
            pass.ops.dense_sdpa_bf16(pass.stream, &attention)?;
        }
        pass.project(&block.attn_out.weight, &s.attended, &s.branch)?;
        pass.add(&s.hidden, &s.branch, dim)?;

        pass.layer_norm(Some(&block.norm2), &s.hidden, &s.branch, eps)?;
        pass.project(&block.mlp_up.weight, &s.branch, &s.mlp)?;
        let mlp_values = (pass.tokens * self.cfg.intermediate_size) as u64;
        // SAFETY: `mlp` holds `tokens` rows of the MLP width.
        unsafe {
            pass.ops
                .gelu_erf_inplace_bf16(pass.stream, s.mlp.ptr(), mlp_values)?
        };
        pass.project(&block.mlp_down.weight, &s.mlp, &s.branch)?;
        pass.add(&s.hidden, &s.branch, dim)
    }
}

impl Pass<'_> {
    fn project(&self, weight: &MediaLinearWeight, x: &GpuBuffer, y: &GpuBuffer) -> Result<()> {
        self.project_rows(weight, x, y, self.tokens)
    }

    fn project_rows(
        &self,
        weight: &MediaLinearWeight,
        x: &GpuBuffer,
        y: &GpuBuffer,
        rows: usize,
    ) -> Result<()> {
        // SAFETY: callers size `x` and `y` for `rows` rows of the weight's widths,
        // and both outlive the next stream sync.
        unsafe {
            self.linear
                .forward(self.ops, self.stream, weight, x.ptr(), y.ptr(), rows, &[])?;
        }
        Ok(())
    }

    /// Layer norm over every token row; without `affine` it only centers and scales.
    fn layer_norm(
        &self,
        affine: Option<&AffineNorm>,
        x: &GpuBuffer,
        out: &GpuBuffer,
        eps: f32,
    ) -> Result<()> {
        let args = LayerNormArgs {
            x: x.ptr(),
            weight: affine.map(|norm| norm.weight.ptr()),
            bias: affine.map(|norm| norm.bias.ptr()),
            out: out.ptr(),
            rows: self.tokens as u32,
            dim: (x.bytes() / (self.tokens * 2)) as u32,
            eps,
        };
        // SAFETY: both buffers hold `tokens` rows of the same width.
        unsafe { self.ops.layernorm_bf16(self.stream, &args)? };
        Ok(())
    }

    /// `acc += delta` over `tokens` rows of `width` values.
    fn add(&self, acc: &GpuBuffer, delta: &GpuBuffer, width: usize) -> Result<()> {
        let values = (self.tokens * width) as u32;
        // SAFETY: both buffers hold at least `values` BF16 values.
        unsafe {
            self.ops
                .add_inplace(self.stream, acc.ptr(), delta.ptr(), values)?
        };
        Ok(())
    }
}

/// Cuts a channel-major image into `[grid_h * grid_w, 3 * patch * patch]` rows in
/// raster order, each row laid out like one filter of the patch convolution.
pub(crate) fn patch_rows(pixels: &[f32], patch: usize, grid_h: usize, grid_w: usize) -> Vec<f32> {
    let (height, width) = (grid_h * patch, grid_w * patch);
    let mut rows = Vec::with_capacity(pixels.len());
    for (row, col) in (0..grid_h).flat_map(|row| (0..grid_w).map(move |col| (row, col))) {
        for channel in 0..IMAGE_CHANNELS {
            for dy in 0..patch {
                let start = (channel * height + row * patch + dy) * width + col * patch;
                rows.extend_from_slice(&pixels[start..start + patch]);
            }
        }
    }
    rows
}
