//! Checkpoint description for the `BLIP-3D` text/image to 3D family: the three
//! cascaded flow stages, their per-stage `xf2` connector, and the dense
//! sparse-structure decoder.
//!
//! The released flow `config.json` files carry training settings only, so flow
//! and connector dimensions are read from tensor shapes here and nowhere else.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};
use crate::hf::WeightIndex;
use crate::manifest::ModelManifest;

/// Tensor prefix of the per-stage condition connector inside each flow checkpoint.
pub const BLIP3D_CONNECTOR_PREFIX: &str = "diffusion_connector";

/// One flow stage of the cascade (coarse structure, then geometry, then material).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blip3dStage {
    Structure,
    Shape,
    Texture,
}

impl Blip3dStage {
    /// Manifest component holding this stage's flow and connector weights.
    pub fn component(self) -> &'static str {
        match self {
            Self::Structure => "ss_flow",
            Self::Shape => "shape_flow",
            Self::Texture => "tex_flow",
        }
    }

    /// Tensor prefix of the flow transformer inside the stage checkpoint.
    pub fn flow_prefix(self) -> &'static str {
        match self {
            Self::Structure => "ss_flow",
            Self::Shape => "shape_slat_512",
            Self::Texture => "tex_slat_512",
        }
    }
}

/// Dimensions of one flow transformer, shared by all three stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blip3dFlowConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub width: usize,
    pub cond_channels: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub timestep_channels: usize,
}

impl Blip3dFlowConfig {
    pub fn from_weights(weights: &WeightIndex, prefix: &str) -> Result<Self> {
        let [width, in_channels] = shape2(weights, &format!("{prefix}.input_layer.weight"))?;
        let [out_channels, _] = shape2(weights, &format!("{prefix}.out_layer.weight"))?;
        let [_, timestep_channels] =
            shape2(weights, &format!("{prefix}.t_embedder.mlp.0.weight"))?;
        let block = format!("{prefix}.blocks.0");
        let [_, cond_channels] = shape2(weights, &format!("{block}.cross_attn.to_kv.weight"))?;
        let [num_heads, head_dim] =
            shape2(weights, &format!("{block}.self_attn.q_rms_norm.gamma"))?;
        let [mlp_hidden, _] = shape2(weights, &format!("{block}.mlp.mlp.0.weight"))?;
        let num_blocks = count_blocks(weights, prefix, "modulation");
        if num_heads * head_dim != width || num_blocks == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "BLIP-3D flow `{prefix}`: {num_heads} heads x {head_dim} != width {width}, or no blocks"
            )));
        }
        Ok(Self {
            in_channels,
            out_channels,
            width,
            cond_channels,
            num_blocks,
            num_heads,
            head_dim,
            mlp_hidden,
            timestep_channels,
        })
    }
}

/// Dimensions of the `xf2` connector that maps Qwen hidden states to flow context tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blip3dConnectorConfig {
    pub in_dim: usize,
    pub dim: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
}

impl Blip3dConnectorConfig {
    pub fn from_weights(weights: &WeightIndex) -> Result<Self> {
        let prefix = BLIP3D_CONNECTOR_PREFIX;
        let [dim, in_dim] = shape2(weights, &format!("{prefix}.in_proj.weight"))?;
        let [mlp_hidden, _] = shape2(weights, &format!("{prefix}.blocks.0.mlp.0.weight"))?;
        let head_dim = shape1(weights, &format!("{prefix}.blocks.0.q_norm.weight"))?;
        let num_blocks = count_blocks(weights, prefix, "qkv.weight");
        if head_dim == 0 || dim % head_dim != 0 || num_blocks == 0 {
            return Err(ModelError::InvalidConfig(format!(
                "BLIP-3D connector: dim {dim} is not a multiple of head_dim {head_dim}, or no blocks"
            )));
        }
        Ok(Self {
            in_dim,
            dim,
            num_blocks,
            num_heads: dim / head_dim,
            head_dim,
            mlp_hidden,
        })
    }
}

/// Schema matching `ss_decoder/config.json` (`SparseStructureDecoder`).
#[derive(Clone, Debug, Deserialize)]
pub struct Blip3dStructureDecoderConfig {
    pub out_channels: usize,
    pub latent_channels: usize,
    pub num_res_blocks: usize,
    pub channels: Vec<usize>,
    #[serde(default = "default_res_blocks_middle")]
    pub num_res_blocks_middle: usize,
}

fn default_res_blocks_middle() -> usize {
    2
}

impl Blip3dStructureDecoderConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let args = value.get("args").unwrap_or(value);
        let cfg: Self = serde_json::from_value(args.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Blip3dStructureDecoderConfig: {e}")))?;
        if cfg.channels.is_empty() || cfg.out_channels != 1 {
            return Err(ModelError::InvalidConfig(format!(
                "Blip3dStructureDecoderConfig: expected channel stages and one output channel, got {:?} / {}",
                cfg.channels, cfg.out_channels
            )));
        }
        Ok(cfg)
    }

    /// Each stage after the first doubles the grid with a 3D pixel shuffle.
    pub fn upsample_factor(&self) -> usize {
        1 << (self.channels.len() - 1)
    }
}

fn tensor_shape<'a>(weights: &'a WeightIndex, key: &str) -> Result<&'a [u64]> {
    let (info, _) = weights
        .tensor(key)
        .ok_or_else(|| ModelError::InvalidConfig(format!("BLIP-3D checkpoint is missing `{key}`")))?;
    Ok(&info.shape)
}

fn shape2(weights: &WeightIndex, key: &str) -> Result<[usize; 2]> {
    match tensor_shape(weights, key)? {
        [a, b] => Ok([*a as usize, *b as usize]),
        other => Err(ModelError::InvalidConfig(format!(
            "BLIP-3D tensor `{key}` must be 2D, got {other:?}"
        ))),
    }
}

fn shape1(weights: &WeightIndex, key: &str) -> Result<usize> {
    match tensor_shape(weights, key)? {
        [a] => Ok(*a as usize),
        other => Err(ModelError::InvalidConfig(format!(
            "BLIP-3D tensor `{key}` must be 1D, got {other:?}"
        ))),
    }
}

fn count_blocks(weights: &WeightIndex, prefix: &str, leaf: &str) -> usize {
    (0..)
        .take_while(|i| weights.contains(&format!("{prefix}.blocks.{i}.{leaf}")))
        .count()
}

/// File at the model root with the upstream pipeline settings; it holds the latent statistics.
pub const BLIP3D_PIPELINE_FILE: &str = "trellis2_pipeline.json";

/// Schema matching `shape_decoder/config.json` and `tex_decoder/config.json`: a
/// sparse convolutional decoder that subdivides its voxels between levels.
#[derive(Clone, Debug, Deserialize)]
pub struct Blip3dSparseDecoderConfig {
    /// Feature width of each level, coarsest first.
    pub model_channels: Vec<usize>,
    pub latent_channels: usize,
    /// Residual blocks of each level; every level but the last ends in a subdividing block.
    pub num_blocks: Vec<usize>,
    /// Whether the decoder chooses which children each voxel keeps. One that does
    /// not replays the choices of another decode.
    #[serde(default = "predicts_subdivision")]
    pub pred_subdiv: bool,
}

fn predicts_subdivision() -> bool {
    true
}

impl Blip3dSparseDecoderConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let args = value.get("args").unwrap_or(value);
        let cfg: Self = serde_json::from_value(args.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Blip3dSparseDecoderConfig: {e}")))?;
        // A subdividing block hands each of the 8 children an eighth of its channels.
        let halves = cfg
            .model_channels
            .windows(2)
            .all(|pair| pair[0] % 8 == 0 && pair[1] * 2 == pair[0]);
        if cfg.model_channels.is_empty()
            || cfg.model_channels.len() != cfg.num_blocks.len()
            || !halves
        {
            return Err(ModelError::InvalidConfig(format!(
                "Blip3dSparseDecoderConfig: expected one block count per level and halving widths, got {:?} / {:?}",
                cfg.model_channels, cfg.num_blocks
            )));
        }
        Ok(cfg)
    }
}

/// Per-channel statistics that map a sampled latent back to the units its decoder expects.
#[derive(Clone, Debug, Deserialize)]
pub struct Blip3dLatentNormalization {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl Blip3dLatentNormalization {
    /// Reads the statistics of `stage` from [`BLIP3D_PIPELINE_FILE`] at the model root.
    pub fn load(manifest: &ModelManifest, stage: Blip3dStage) -> Result<Self> {
        let key = match stage {
            Blip3dStage::Structure => {
                return Err(ModelError::InvalidConfig(
                    "the BLIP-3D structure latent has no normalization".into(),
                ));
            }
            Blip3dStage::Shape => "shape_slat_normalization",
            Blip3dStage::Texture => "tex_slat_normalization",
        };
        let path = manifest.resolve_path(BLIP3D_PIPELINE_FILE);
        let text = std::fs::read_to_string(&path).map_err(|source| ModelError::Io {
            path: path.clone(),
            source,
        })?;
        let pipeline: Value =
            serde_json::from_str(&text).map_err(|source| ModelError::Json { path, source })?;
        let stats: Self = pipeline
            .get("args")
            .and_then(|args| args.get(key))
            .cloned()
            .ok_or_else(|| {
                ModelError::InvalidConfig(format!("{BLIP3D_PIPELINE_FILE} has no `{key}`"))
            })
            .and_then(|stats| {
                serde_json::from_value(stats)
                    .map_err(|e| ModelError::InvalidConfig(format!("`{key}`: {e}")))
            })?;
        if stats.mean.is_empty() || stats.mean.len() != stats.std.len() {
            return Err(ModelError::InvalidConfig(format!(
                "`{key}`: {} means for {} deviations",
                stats.mean.len(),
                stats.std.len()
            )));
        }
        Ok(stats)
    }

    /// Maps normalized rows `[tokens, channels]` to decoder units in place.
    pub fn denormalize(&self, rows: &mut [f32]) {
        for row in rows.chunks_exact_mut(self.mean.len()) {
            for ((value, mean), std) in row.iter_mut().zip(&self.mean).zip(&self.std) {
                *value = *value * std + mean;
            }
        }
    }
}
