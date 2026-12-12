//! Sparse-structure decoder: a dense 3D convolutional decoder from the structure
//! latent to occupancy logits, and the occupancy grid the later stages build on.
//!
//! Volumes are F32 `[channels, x, y, z]`, row-major.

use ion_kernels::ops::Conv3dArgs;
use ion_model::{Blip3dStructureDecoderConfig, WeightIndex};

use super::runtime::Blip3dRuntime;
use crate::error::{EngineError, Result};
use crate::media::streaming::{GpuBuffer, read_tensor_f32};

const NORM_EPS: f32 = 1e-5;
const KERNEL: usize = 3;
/// Each upsample turns 8 channels into one 2x2x2 block of voxels.
const SHUFFLE: usize = 2;

struct Volume {
    data: GpuBuffer,
    channels: usize,
    res: usize,
}

impl Volume {
    fn alloc(channels: usize, res: usize) -> Result<Self> {
        Ok(Self {
            data: GpuBuffer::alloc(channels * res * res * res * 4)?,
            channels,
            res,
        })
    }

    fn voxels(&self) -> usize {
        self.res * self.res * self.res
    }

    fn values(&self) -> usize {
        self.channels * self.voxels()
    }
}

struct Conv {
    weight: GpuBuffer,
    bias: GpuBuffer,
    cin: usize,
    cout: usize,
}

impl Conv {
    fn load(weights: &WeightIndex, prefix: &str, cout: usize, cin: usize) -> Result<Self> {
        let taps = KERNEL * KERNEL * KERNEL;
        let weight = read_tensor_f32(weights, &format!("{prefix}.weight"), cout * cin * taps)?;
        let bias = read_tensor_f32(weights, &format!("{prefix}.bias"), cout)?;
        Ok(Self {
            weight: GpuBuffer::from_f32(&weight)?,
            bias: GpuBuffer::from_f32(&bias)?,
            cin,
            cout,
        })
    }

    fn apply(&self, rt: &Blip3dRuntime, x: &Volume) -> Result<Volume> {
        let out = Volume::alloc(self.cout, x.res)?;
        let (res, kernel) = (x.res as u32, KERNEL as u32);
        let args = Conv3dArgs {
            x: x.data.ptr(),
            weight: self.weight.ptr(),
            bias: Some(self.bias.ptr()),
            out: out.data.ptr(),
            cin: self.cin as u32,
            cout: self.cout as u32,
            tin: res,
            hin: res,
            win: res,
            tout: res,
            hout: res,
            wout: res,
            kt: kernel,
            kh: kernel,
            kw: kernel,
            st: 1,
            sh: 1,
            sw: 1,
            pt_left: 1,
            ph: 1,
            pw: 1,
            reflect_spatial: false,
        };
        // SAFETY: `x` holds `[cin, res^3]` and `out` `[cout, res^3]` F32; the sync
        // keeps both alive until the launch finished.
        unsafe { rt.ops.conv3d_f32(&rt.stream, &args)? };
        rt.stream.synchronize()?;
        Ok(out)
    }
}

/// LayerNorm over the channels of each voxel, followed by SiLU.
struct NormAct {
    weight: GpuBuffer,
    bias: GpuBuffer,
}

impl NormAct {
    fn load(weights: &WeightIndex, prefix: &str, channels: usize) -> Result<Self> {
        let weight = read_tensor_f32(weights, &format!("{prefix}.weight"), channels)?;
        let bias = read_tensor_f32(weights, &format!("{prefix}.bias"), channels)?;
        Ok(Self {
            weight: GpuBuffer::from_f32(&weight)?,
            bias: GpuBuffer::from_f32(&bias)?,
        })
    }

    fn apply(&self, rt: &Blip3dRuntime, x: &Volume) -> Result<Volume> {
        let out = Volume::alloc(x.channels, x.res)?;
        // SAFETY: both volumes hold `[channels, res^3]` F32 and the weights `[channels]`.
        unsafe {
            rt.ops.channel_layernorm_3d_f32(
                &rt.stream,
                x.data.ptr(),
                self.weight.ptr(),
                self.bias.ptr(),
                out.data.ptr(),
                x.channels as u32,
                x.voxels() as u32,
                NORM_EPS,
                true,
            )?;
        }
        rt.stream.synchronize()?;
        Ok(out)
    }
}

struct ResBlock {
    norm1: NormAct,
    conv1: Conv,
    norm2: NormAct,
    conv2: Conv,
}

impl ResBlock {
    fn load(weights: &WeightIndex, prefix: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            norm1: NormAct::load(weights, &format!("{prefix}.norm1"), channels)?,
            conv1: Conv::load(weights, &format!("{prefix}.conv1"), channels, channels)?,
            norm2: NormAct::load(weights, &format!("{prefix}.norm2"), channels)?,
            conv2: Conv::load(weights, &format!("{prefix}.conv2"), channels, channels)?,
        })
    }

    fn apply(&self, rt: &Blip3dRuntime, x: &Volume) -> Result<Volume> {
        let h = self.conv1.apply(rt, &self.norm1.apply(rt, x)?)?;
        let h = self.conv2.apply(rt, &self.norm2.apply(rt, &h)?)?;
        // SAFETY: `h` and `x` hold the same `[channels, res^3]` F32 shape.
        unsafe {
            rt.ops.add_f32(
                &rt.stream,
                h.data.ptr(),
                x.data.ptr(),
                h.data.ptr(),
                h.values() as u64,
            )?;
        }
        rt.stream.synchronize()?;
        Ok(h)
    }
}

enum Layer {
    Res(Box<ResBlock>),
    /// A convolution to 8x the target channels, then a 3D pixel shuffle.
    Upsample(Conv),
}

impl Layer {
    fn apply(&self, rt: &Blip3dRuntime, x: &Volume) -> Result<Volume> {
        match self {
            Self::Res(block) => block.apply(rt, x),
            Self::Upsample(conv) => pixel_shuffle(&conv.apply(rt, x)?),
        }
    }
}

/// Moves each group of 8 channels into the 2x2x2 voxel block it describes.
fn pixel_shuffle(x: &Volume) -> Result<Volume> {
    let group = SHUFFLE * SHUFFLE * SHUFFLE;
    let (channels, res, out_res) = (x.channels / group, x.res, x.res * SHUFFLE);
    let source = x.data.read_f32(x.values())?;
    let mut shuffled = vec![0f32; source.len()];
    for (index, value) in source.iter().enumerate() {
        let (channel, voxel) = (index / x.voxels(), index % x.voxels());
        let (out_channel, corner) = (channel / group, channel % group);
        let (cx, cy, cz) = (voxel / (res * res), voxel / res % res, voxel % res);
        let (dx, dy, dz) = (corner / 4, corner / 2 % 2, corner % 2);
        let (ox, oy, oz) = (cx * SHUFFLE + dx, cy * SHUFFLE + dy, cz * SHUFFLE + dz);
        shuffled[((out_channel * out_res + ox) * out_res + oy) * out_res + oz] = *value;
    }
    Ok(Volume {
        data: GpuBuffer::from_f32(&shuffled)?,
        channels,
        res: out_res,
    })
}

pub struct StructureDecoder {
    cfg: Blip3dStructureDecoderConfig,
    input_layer: Conv,
    layers: Vec<Layer>,
    out_norm: NormAct,
    out_layer: Conv,
}

impl StructureDecoder {
    pub fn load(weights: &WeightIndex, cfg: Blip3dStructureDecoderConfig) -> Result<Self> {
        let first = cfg.channels[0];
        let last = cfg.channels[cfg.channels.len() - 1];
        let mut layers = Vec::new();
        for i in 0..cfg.num_res_blocks_middle {
            let block = ResBlock::load(weights, &format!("middle_block.{i}"), first)?;
            layers.push(Layer::Res(Box::new(block)));
        }
        for (stage, &channels) in cfg.channels.iter().enumerate() {
            for _ in 0..cfg.num_res_blocks {
                let prefix = format!("blocks.{}", layers.len() - cfg.num_res_blocks_middle);
                layers.push(Layer::Res(Box::new(ResBlock::load(
                    weights, &prefix, channels,
                )?)));
            }
            if let Some(&next) = cfg.channels.get(stage + 1) {
                let prefix = format!("blocks.{}.conv", layers.len() - cfg.num_res_blocks_middle);
                let group = SHUFFLE * SHUFFLE * SHUFFLE;
                layers.push(Layer::Upsample(Conv::load(
                    weights,
                    &prefix,
                    next * group,
                    channels,
                )?));
            }
        }
        Ok(Self {
            input_layer: Conv::load(weights, "input_layer", first, cfg.latent_channels)?,
            layers,
            out_norm: NormAct::load(weights, "out_layer.0", last)?,
            out_layer: Conv::load(weights, "out_layer.2", cfg.out_channels, last)?,
            cfg,
        })
    }

    /// Decodes a `[latent_channels, res, res, res]` latent to occupancy logits
    /// `[R, R, R]` with `R = res * upsample_factor`.
    pub fn decode(&self, rt: &Blip3dRuntime, latent: &[f32], res: usize) -> Result<Vec<f32>> {
        if latent.len() != self.cfg.latent_channels * res * res * res {
            return Err(EngineError::InvalidMediaRequest(format!(
                "structure latent holds {} values, expected {} channels at {res}^3",
                latent.len(),
                self.cfg.latent_channels
            )));
        }
        let input = Volume {
            data: GpuBuffer::from_f32(latent)?,
            channels: self.cfg.latent_channels,
            res,
        };
        let mut h = self.input_layer.apply(rt, &input)?;
        for layer in &self.layers {
            h = layer.apply(rt, &h)?;
        }
        let logits = self.out_layer.apply(rt, &self.out_norm.apply(rt, &h)?)?;
        logits.data.read_f32(logits.values())
    }
}

/// The coarse shape of an asset: what the structure stage hands to the geometry stage.
#[derive(Clone, Debug)]
pub struct SparseStructure {
    /// Edge length of the occupancy grid.
    pub resolution: usize,
    /// Row-major `[resolution^3]` occupancy over `(x, y, z)`, Z up.
    pub occupancy: Vec<bool>,
    /// Occupied cells of the half-resolution grid in row-major order. This is the
    /// token set, and the token order, of the geometry and material flows.
    pub coords: Vec<[u32; 3]>,
}

impl SparseStructure {
    /// A voxel is occupied where its logit is positive; a half-resolution cell
    /// where any of its 8 voxels is.
    pub fn from_logits(logits: &[f32], resolution: usize) -> Self {
        let occupancy: Vec<bool> = logits.iter().map(|logit| *logit > 0.0).collect();
        let half = resolution / 2;
        let voxel = |x: usize, y: usize, z: usize| occupancy[(x * resolution + y) * resolution + z];
        let cell = |x: usize, y: usize, z: usize| {
            (0..8).any(|corner| {
                voxel(
                    2 * x + corner / 4,
                    2 * y + corner / 2 % 2,
                    2 * z + corner % 2,
                )
            })
        };
        let coords = (0..half * half * half)
            .map(|index| (index / (half * half), index / half % half, index % half))
            .filter(|&(x, y, z)| cell(x, y, z))
            .map(|(x, y, z)| [x as u32, y as u32, z as u32])
            .collect();
        Self {
            resolution,
            occupancy,
            coords,
        }
    }

    pub fn occupied_voxels(&self) -> usize {
        self.occupancy.iter().filter(|occupied| **occupied).count()
    }
}
