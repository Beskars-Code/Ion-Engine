//! The BiRefNet decoder. The deepest encoder level, joined with the shallower
//! levels resized onto it, is squeezed by a decoder block; then every step back
//! up the scales adds a lateral projection of that scale's encoder level to the
//! upsampled state, appends the input image seen as tiles at that scale, and
//! runs a decoder block (convolution, deformable ASPP, convolution). All but the
//! finest step gate their output with a predicted attention map.

use ion_kernels::ops::Activation;
use ion_model::WeightIndex;

use super::layers::{Conv, DeformConv, HostConv};
use super::map::{Gpu, Map, Slot};
use super::pixels::{SIZE, tile_grid};
use crate::error::Result;
use crate::media::streaming::read_tensor_f32;

/// Encoder level widths, finest first: the Swin stage widths doubled by the two scales.
pub const LEVELS: [usize; 4] = [384, 768, 1536, 3072];
/// Width inside decoder and input blocks.
const INNER: usize = 64;
/// Width of every ASPP branch.
const BRANCH: usize = 256;
/// Kernel sizes of the deformable ASPP branches.
const BRANCH_KERNELS: [usize; 4] = [1, 1, 3, 7];
const GATE: usize = 16;
/// Channels of the final features the head reads, and of the image block beside them.
const HEAD_FEATURES: usize = LEVELS[0] / 2;
const HEAD_IMAGE: usize = LEVELS[0] / 8;

/// Atrous spatial pyramid pooling of deformable branches plus a global pool.
struct Aspp {
    branches: Vec<DeformConv>,
    pool: Conv,
    merge: Conv,
}

/// Convolution, ASPP, convolution, with every batch norm folded in.
struct DecoderBlock {
    conv_in: Conv,
    aspp: Aspp,
    conv_out: Conv,
}

/// Two convolutions over the input image cut into `grid` x `grid` tiles.
struct ImageBlock {
    conv1: Conv,
    conv_out: Conv,
    grid: usize,
}

/// Multiplies a state by the sigmoid of an attention map predicted from it.
struct Gate {
    conv: Conv,
    attn: Conv,
}

/// One step up the scales.
struct Step {
    lateral: Conv,
    image: ImageBlock,
    block: DecoderBlock,
    gate: Option<Gate>,
}

/// The final logits: a 1x1 convolution over the finest state upsampled to the
/// image, concatenated with an image block at full size. A 1x1 convolution
/// commutes with bilinear upsampling, so the finest state is projected first;
/// the image block's second convolution is fused with its share of the 1x1.
struct Head {
    pixel_conv: Conv,
    pixel_logits: Conv,
    state_logits: Conv,
}

pub struct Decoder {
    squeeze: DecoderBlock,
    deepest_image: ImageBlock,
    deepest: DecoderBlock,
    deepest_gate: Gate,
    steps: Vec<Step>,
    head: Head,
}

impl Decoder {
    pub fn load(weights: &WeightIndex) -> Result<Self> {
        let context: usize = LEVELS.iter().sum();
        // Step `n` reads encoder level `n - 1` and the image block one scale coarser.
        let step = |n: usize, gated: bool| -> Result<Step> {
            let (level, image_out) = (LEVELS[n - 1], LEVELS[n] / 8);
            Ok(Step {
                lateral: Conv::load(
                    weights,
                    &format!("decoder.lateral_block{}.conv", n + 1),
                    [level, level, 1],
                    None,
                )?,
                image: ImageBlock::load(weights, n + 1, image_out)?,
                block: DecoderBlock::load(
                    weights,
                    &format!("decoder.decoder_block{n}"),
                    [level + image_out, level / 2],
                )?,
                gate: gated
                    .then(|| Gate::load(weights, n, level / 2))
                    .transpose()?,
            })
        };
        Ok(Self {
            squeeze: DecoderBlock::load(weights, "squeeze_module.0", [context, LEVELS[3]])?,
            deepest_image: ImageBlock::load(weights, 5, LEVELS[3] / 8)?,
            deepest: DecoderBlock::load(
                weights,
                "decoder.decoder_block4",
                [LEVELS[3] + LEVELS[3] / 8, LEVELS[2]],
            )?,
            deepest_gate: Gate::load(weights, 4, LEVELS[2])?,
            steps: vec![step(3, true)?, step(2, true)?, step(1, false)?],
            head: Head::load(weights)?,
        })
    }

    /// Foreground logits `[SIZE * SIZE, 1]` from the encoder `levels`, finest
    /// first, and the model input they were encoded from.
    pub fn forward(&self, gpu: &Gpu, pixels: &[f32], levels: &[Map]) -> Result<Map> {
        let deepest = &levels[3];
        let context = Map::alloc(deepest.height, deepest.width, LEVELS.iter().sum())?;
        let mut offset = 0;
        for level in levels {
            gpu.resize(level, context.slot(offset, level.channels), false)?;
            offset += level.channels;
        }
        let joined = Map::alloc(deepest.height, deepest.width, LEVELS[3] + LEVELS[3] / 8)?;
        self.squeeze
            .forward(gpu, &context, joined.slot(0, LEVELS[3]))?;
        drop(context);
        self.deepest_image
            .forward(gpu, pixels, joined.slot(LEVELS[3], LEVELS[3] / 8))?;
        let mut state = Map::alloc(deepest.height, deepest.width, LEVELS[2])?;
        self.deepest.forward(gpu, &joined, state.all())?;
        self.deepest_gate.forward(gpu, &state)?;
        for (step, level) in self.steps.iter().zip(levels[..3].iter().rev()) {
            state = step.forward(gpu, pixels, &state, level)?;
        }
        self.head.forward(gpu, pixels, &state)
    }
}

impl Step {
    fn forward(&self, gpu: &Gpu, pixels: &[f32], state: &Map, level: &Map) -> Result<Map> {
        let image_out = self.image.out_channels();
        let joined = Map::alloc(level.height, level.width, level.channels + image_out)?;
        let lateral = joined.slot(0, level.channels);
        self.lateral
            .forward(gpu, level, lateral, Activation::None)?;
        gpu.resize(state, lateral, true)?;
        self.image
            .forward(gpu, pixels, joined.slot(level.channels, image_out))?;
        let out = Map::alloc(level.height, level.width, level.channels / 2)?;
        self.block.forward(gpu, &joined, out.all())?;
        if let Some(gate) = &self.gate {
            gate.forward(gpu, &out)?;
        }
        Ok(out)
    }
}

impl DecoderBlock {
    /// `shape` is `[in, out]`.
    fn load(weights: &WeightIndex, prefix: &str, shape: [usize; 2]) -> Result<Self> {
        let [inp, out] = shape;
        Ok(Self {
            conv_in: Conv::load(
                weights,
                &format!("{prefix}.conv_in"),
                [INNER, inp, 3],
                Some(&format!("{prefix}.bn_in")),
            )?,
            aspp: Aspp::load(weights, &format!("{prefix}.dec_att"))?,
            conv_out: Conv::load(
                weights,
                &format!("{prefix}.conv_out"),
                [out, INNER, 3],
                Some(&format!("{prefix}.bn_out")),
            )?,
        })
    }

    fn forward(&self, gpu: &Gpu, x: &Map, out: Slot) -> Result<()> {
        let inner = Map::alloc(x.height, x.width, INNER)?;
        self.conv_in
            .forward(gpu, x, inner.all(), Activation::Relu)?;
        let attended = Map::alloc(x.height, x.width, INNER)?;
        self.aspp.forward(gpu, &inner, attended.all())?;
        self.conv_out.forward(gpu, &attended, out, Activation::None)
    }
}

impl Aspp {
    fn load(weights: &WeightIndex, prefix: &str) -> Result<Self> {
        let branches = BRANCH_KERNELS
            .iter()
            .enumerate()
            .map(|(index, &k)| {
                let module = match index {
                    0 => format!("{prefix}.aspp1"),
                    _ => format!("{prefix}.aspp_deforms.{}", index - 1),
                };
                DeformConv::load(
                    weights,
                    &format!("{module}.atrous_conv"),
                    &format!("{module}.bn"),
                    [BRANCH, INNER, k],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            branches,
            pool: Conv::load(
                weights,
                &format!("{prefix}.global_avg_pool.1"),
                [BRANCH, INNER, 1],
                Some(&format!("{prefix}.global_avg_pool.2")),
            )?,
            merge: Conv::load(
                weights,
                &format!("{prefix}.conv1"),
                [INNER, BRANCH * (BRANCH_KERNELS.len() + 1), 1],
                Some(&format!("{prefix}.bn1")),
            )?,
        })
    }

    fn forward(&self, gpu: &Gpu, x: &Map, out: Slot) -> Result<()> {
        let joined = Map::alloc(x.height, x.width, BRANCH * (self.branches.len() + 1))?;
        for (index, branch) in self.branches.iter().enumerate() {
            branch.forward(gpu, x, joined.slot(index * BRANCH, BRANCH))?;
        }
        let mean = Map::alloc(1, 1, x.channels)?;
        // SAFETY: `x` holds `[pixels, channels]` and `mean` `[channels]`.
        unsafe {
            gpu.ops.fm_column_mean_f32(
                gpu.stream,
                x.ptr(),
                mean.ptr(),
                x.pixels() as u32,
                x.channels as u32,
            )?;
        }
        let pooled = Map::alloc(1, 1, BRANCH)?;
        self.pool
            .forward(gpu, &mean, pooled.all(), Activation::Relu)?;
        gpu.resize(
            &pooled,
            joined.slot(self.branches.len() * BRANCH, BRANCH),
            false,
        )?;
        self.merge.forward(gpu, &joined, out, Activation::Relu)
    }
}

impl ImageBlock {
    /// `index` names `decoder.ipt_blk{index}`: block 1 reads the image itself,
    /// block `i` above it a `2^i` tile grid, the size of encoder level `i - 2`.
    fn load(weights: &WeightIndex, index: usize, out: usize) -> Result<Self> {
        let grid = if index == 1 { 1 } else { 1 << index };
        let prefix = format!("decoder.ipt_blk{index}");
        Ok(Self {
            conv1: Conv::load(
                weights,
                &format!("{prefix}.conv1"),
                [INNER, 3 * grid * grid, 3],
                None,
            )?,
            conv_out: Conv::load(
                weights,
                &format!("{prefix}.conv_out"),
                [out, INNER, 3],
                None,
            )?,
            grid,
        })
    }

    fn out_channels(&self) -> usize {
        self.conv_out.out_channels()
    }

    fn forward(&self, gpu: &Gpu, pixels: &[f32], out: Slot) -> Result<()> {
        let tiles = self.tiles(pixels)?;
        let inner = Map::alloc(tiles.height, tiles.width, INNER)?;
        self.conv1
            .forward(gpu, &tiles, inner.all(), Activation::None)?;
        self.conv_out.forward(gpu, &inner, out, Activation::None)
    }

    fn tiles(&self, pixels: &[f32]) -> Result<Map> {
        let side = SIZE / self.grid;
        Map::upload(
            side,
            side,
            3 * self.grid * self.grid,
            &tile_grid(pixels, self.grid),
        )
    }
}

impl Gate {
    /// `index` names `decoder.gdt_convs_{index}` over a state of `channels`.
    fn load(weights: &WeightIndex, index: usize, channels: usize) -> Result<Self> {
        Ok(Self {
            conv: Conv::load(
                weights,
                &format!("decoder.gdt_convs_{index}.0"),
                [GATE, channels, 3],
                Some(&format!("decoder.gdt_convs_{index}.1")),
            )?,
            attn: Conv::load(
                weights,
                &format!("decoder.gdt_convs_attn_{index}.0"),
                [1, GATE, 1],
                None,
            )?,
        })
    }

    fn forward(&self, gpu: &Gpu, state: &Map) -> Result<()> {
        let hidden = Map::alloc(state.height, state.width, GATE)?;
        self.conv
            .forward(gpu, state, hidden.all(), Activation::Relu)?;
        let attention = Map::alloc(state.height, state.width, 1)?;
        self.attn
            .forward(gpu, &hidden, attention.all(), Activation::None)?;
        // SAFETY: `state` holds `[pixels, channels]` and `attention` `[pixels]`.
        unsafe {
            gpu.ops.fm_gate_f32(
                gpu.stream,
                state.ptr(),
                attention.ptr(),
                state.pixels() as u32,
                state.channels as u32,
            )?;
        }
        Ok(())
    }
}

impl Head {
    fn load(weights: &WeightIndex) -> Result<Self> {
        let width = HEAD_FEATURES + HEAD_IMAGE;
        let out = read_tensor_f32(weights, "decoder.conv_out1.0.weight", width)?;
        let bias = read_tensor_f32(weights, "decoder.conv_out1.0.bias", 1)?;
        let image = "decoder.ipt_blk1";
        let image_out = HostConv::load(
            weights,
            &format!("{image}.conv_out"),
            [HEAD_IMAGE, INNER, 3],
        )?;
        let state = HostConv::new(
            out[..HEAD_FEATURES].to_vec(),
            vec![0.0],
            [1, HEAD_FEATURES, 1],
        );
        Ok(Self {
            pixel_conv: Conv::load(weights, &format!("{image}.conv1"), [INNER, 3, 3], None)?,
            pixel_logits: image_out
                .followed_by(&out[HEAD_FEATURES..], &bias)
                .upload()?,
            state_logits: state.upload()?,
        })
    }

    fn forward(&self, gpu: &Gpu, pixels: &[f32], state: &Map) -> Result<Map> {
        let image = Map::upload(SIZE, SIZE, 3, &tile_grid(pixels, 1))?;
        let inner = Map::alloc(SIZE, SIZE, INNER)?;
        self.pixel_conv
            .forward(gpu, &image, inner.all(), Activation::None)?;
        let logits = Map::alloc(SIZE, SIZE, 1)?;
        self.pixel_logits
            .forward(gpu, &inner, logits.all(), Activation::None)?;
        let coarse = Map::alloc(state.height, state.width, 1)?;
        self.state_logits
            .forward(gpu, state, coarse.all(), Activation::None)?;
        gpu.resize(&coarse, logits.all(), true)?;
        Ok(logits)
    }
}
