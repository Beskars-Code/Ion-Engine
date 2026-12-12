//! Swin-L backbone: patch embedding, four stages of shifted window attention
//! blocks with relative position bias, patch merging between stages, and a
//! layer norm on each stage's output.

use ion_kernels::ops::{Activation, SWIN_HEAD_DIM, SWIN_WINDOW, WindowAttentionArgs};
use ion_model::WeightIndex;

use super::layers::{LayerNorm, Linear};
use super::map::{Gpu, Map};
use crate::error::{EngineError, Result};
use crate::media::dinov3::patch_rows;
use crate::media::streaming::{GpuBuffer, read_tensor_f32};

const EMBED_DIM: usize = 192;
const PATCH: usize = 4;
const DEPTHS: [usize; 4] = [2, 2, 18, 2];
const MLP_RATIO: usize = 4;
/// Odd blocks roll their windows by half a window.
const SHIFT: u32 = SWIN_WINDOW / 2;

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    /// `[(2 * window - 1)^2, heads]` relative position bias.
    table: GpuBuffer,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    shift: u32,
}

struct Stage {
    dim: usize,
    blocks: Vec<Block>,
    /// Applied to the stage's output, not to what the next stage reads.
    out_norm: LayerNorm,
    /// Patch merging into the next stage: norm over `4 * dim`, then `4 * dim -> 2 * dim`.
    merge: Option<(LayerNorm, Linear)>,
}

pub struct Swin {
    embed: Linear,
    embed_norm: LayerNorm,
    stages: Vec<Stage>,
}

/// Activations of one stage, each `[tokens, width]`.
struct Scratch {
    branch: Map,
    qkv: Map,
    attended: Map,
    mlp: Map,
}

impl Swin {
    pub fn load(weights: &WeightIndex) -> Result<Self> {
        let stages = DEPTHS
            .iter()
            .enumerate()
            .map(|(index, &depth)| Stage::load(weights, index, depth))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed: Linear::load(
                weights,
                "bb.patch_embed.proj",
                EMBED_DIM,
                3 * PATCH * PATCH,
                true,
            )?,
            embed_norm: LayerNorm::load(weights, "bb.patch_embed.norm", EMBED_DIM)?,
            stages,
        })
    }

    /// The four stage outputs of a normalized image, channel-major `[3, size, size]`
    /// with `size` a multiple of 32: maps at `1/4`, `1/8`, `1/16` and `1/32` of `size`.
    pub fn forward(&self, gpu: &Gpu, pixels: &[f32], size: usize) -> Result<Vec<Map>> {
        let side = size / PATCH;
        let rows = Map::upload(
            side,
            side,
            3 * PATCH * PATCH,
            &patch_rows(pixels, PATCH, side, side),
        )?;
        let mut hidden = Map::alloc(side, side, EMBED_DIM)?;
        self.embed.forward(
            gpu,
            rows.ptr(),
            hidden.all().rows(),
            false,
            Activation::None,
        )?;
        self.embed_norm
            .forward(gpu, hidden.ptr(), hidden.ptr(), hidden.pixels())?;
        let mut outputs = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            let (output, next) = stage.forward(gpu, hidden)?;
            outputs.push(output);
            let Some(next) = next else { break };
            hidden = next;
        }
        Ok(outputs)
    }
}

impl Stage {
    fn load(weights: &WeightIndex, index: usize, depth: usize) -> Result<Self> {
        let dim = EMBED_DIM << index;
        let blocks = (0..depth)
            .map(|block| {
                Block::load(
                    weights,
                    &format!("bb.layers.{index}.blocks.{block}"),
                    dim,
                    block,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let merge_prefix = format!("bb.layers.{index}.downsample");
        let merge = match index + 1 < DEPTHS.len() {
            true => Some((
                LayerNorm::load(weights, &format!("{merge_prefix}.norm"), 4 * dim)?,
                Linear::load(
                    weights,
                    &format!("{merge_prefix}.reduction"),
                    2 * dim,
                    4 * dim,
                    false,
                )?,
            )),
            false => None,
        };
        Ok(Self {
            dim,
            blocks,
            out_norm: LayerNorm::load(weights, &format!("bb.norm{index}"), dim)?,
            merge,
        })
    }

    /// Runs the blocks on `hidden`; returns the normalized stage output and, but
    /// for the last stage, the merged tokens the next stage reads.
    fn forward(&self, gpu: &Gpu, hidden: Map) -> Result<(Map, Option<Map>)> {
        let (h, w, dim) = (hidden.height, hidden.width, self.dim);
        let scratch = Scratch {
            branch: Map::alloc(h, w, dim)?,
            qkv: Map::alloc(h, w, 3 * dim)?,
            attended: Map::alloc(h, w, dim)?,
            mlp: Map::alloc(h, w, MLP_RATIO * dim)?,
        };
        for block in &self.blocks {
            block.forward(gpu, &hidden, &scratch)?;
        }
        let output = Map::alloc(h, w, dim)?;
        self.out_norm
            .forward(gpu, hidden.ptr(), output.ptr(), hidden.pixels())?;
        let Some((norm, reduction)) = &self.merge else {
            return Ok((output, None));
        };
        let merged = Map::alloc(h / 2, w / 2, 4 * dim)?;
        // SAFETY: `hidden` holds `[h * w, dim]` and `merged` its 2x2 blocks; `h` and `w` are even.
        unsafe {
            gpu.ops.swin_patch_merge_f32(
                gpu.stream,
                hidden.ptr(),
                merged.ptr(),
                h as u32,
                w as u32,
                dim as u32,
            )?;
        }
        norm.forward(gpu, merged.ptr(), merged.ptr(), merged.pixels())?;
        let next = Map::alloc(h / 2, w / 2, 2 * dim)?;
        reduction.forward(
            gpu,
            merged.ptr(),
            next.all().rows(),
            false,
            Activation::None,
        )?;
        Ok((output, Some(next)))
    }
}

impl Block {
    fn load(weights: &WeightIndex, prefix: &str, dim: usize, index: usize) -> Result<Self> {
        let heads = dim / SWIN_HEAD_DIM as usize;
        let bias_rows = (2 * SWIN_WINDOW as usize - 1).pow(2);
        let table = read_tensor_f32(
            weights,
            &format!("{prefix}.attn.relative_position_bias_table"),
            bias_rows * heads,
        )?;
        let hidden = MLP_RATIO * dim;
        Ok(Self {
            norm1: LayerNorm::load(weights, &format!("{prefix}.norm1"), dim)?,
            qkv: Linear::load(weights, &format!("{prefix}.attn.qkv"), 3 * dim, dim, true)?,
            table: GpuBuffer::from_f32(&table)?,
            proj: Linear::load(weights, &format!("{prefix}.attn.proj"), dim, dim, true)?,
            norm2: LayerNorm::load(weights, &format!("{prefix}.norm2"), dim)?,
            fc1: Linear::load(weights, &format!("{prefix}.mlp.fc1"), hidden, dim, true)?,
            fc2: Linear::load(weights, &format!("{prefix}.mlp.fc2"), dim, hidden, true)?,
            shift: if index % 2 == 1 { SHIFT } else { 0 },
        })
    }

    /// `hidden += attention(norm1(hidden))`, then `hidden += mlp(norm2(hidden))`.
    fn forward(&self, gpu: &Gpu, hidden: &Map, s: &Scratch) -> Result<()> {
        let tokens = hidden.pixels();
        self.norm1
            .forward(gpu, hidden.ptr(), s.branch.ptr(), tokens)?;
        self.qkv.forward(
            gpu,
            s.branch.ptr(),
            s.qkv.all().rows(),
            false,
            Activation::None,
        )?;
        let qkv_bias = self
            .qkv
            .bias()
            .ok_or_else(|| EngineError::MissingWeight("attn.qkv.bias".into()))?;
        let args = WindowAttentionArgs {
            qkv: s.qkv.ptr(),
            qkv_bias,
            table: self.table.ptr(),
            out: s.attended.ptr(),
            height: hidden.height as u32,
            width: hidden.width as u32,
            heads: (hidden.channels / SWIN_HEAD_DIM as usize) as u32,
            shift: self.shift,
        };
        // SAFETY: every buffer holds the token grid of `hidden` at its width.
        unsafe { gpu.ops.swin_window_attention_f32(gpu.stream, &args)? };
        self.proj.forward(
            gpu,
            s.attended.ptr(),
            hidden.all().rows(),
            true,
            Activation::None,
        )?;

        self.norm2
            .forward(gpu, hidden.ptr(), s.branch.ptr(), tokens)?;
        self.fc1.forward(
            gpu,
            s.branch.ptr(),
            s.mlp.all().rows(),
            false,
            Activation::Gelu,
        )?;
        self.fc2.forward(
            gpu,
            s.mlp.ptr(),
            hidden.all().rows(),
            true,
            Activation::None,
        )
    }
}
