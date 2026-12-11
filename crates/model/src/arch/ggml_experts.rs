//! Native routed projections declared by the packed checkpoint manifest.
use serde::Deserialize;
use serde_json::Value;

use super::{Architecture, FfnSpec, WeightClass};
use crate::{Dtype, ModelError, Result, WeightIndex};

const FP8_BLOCK_SIZE: u64 = 128;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[repr(u32)]
pub enum IqFormat {
    #[serde(rename = "ION_W3_E2M1_G64")]
    W3E2m1G64 = 64,
    #[serde(rename = "ION_W3_E2M1_G64_V2")]
    W3E2m1G64V2 = 65,
    #[serde(rename = "ION_W2_E2M1_G64")]
    W2E2m1G64 = 66,
    #[serde(rename = "ION_W2_W3_NEURON_SPLIT")]
    W2W3NeuronSplit = 67,
    #[serde(rename = "ION_W2_W3_NEURON_SPLIT_V3")]
    W2W3NeuronSplitV3 = 68,
    #[serde(rename = "IQ2_XXS")]
    Iq2Xxs = 16,
    #[serde(rename = "IQ2_XS")]
    Iq2Xs = 17,
    #[serde(rename = "IQ3_XXS")]
    Iq3Xxs = 18,
    #[serde(rename = "IQ1_S")]
    Iq1S = 19,
    #[serde(rename = "IQ3_S")]
    Iq3S = 21,
    #[serde(rename = "IQ2_S")]
    Iq2S = 22,
    #[serde(rename = "IQ1_M")]
    Iq1M = 29,
}

impl IqFormat {
    pub fn is_w3(self) -> bool {
        matches!(
            self,
            Self::W3E2m1G64
                | Self::W3E2m1G64V2
                | Self::W2E2m1G64
                | Self::W2W3NeuronSplit
                | Self::W2W3NeuronSplitV3
        )
    }

    pub fn is_w2(self) -> bool {
        self == Self::W2E2m1G64
    }

    pub fn is_neuron_split(self) -> bool {
        matches!(self, Self::W2W3NeuronSplit | Self::W2W3NeuronSplitV3)
    }

    pub fn is_neuron_split_v3(self) -> bool {
        self == Self::W2W3NeuronSplitV3
    }

    pub fn row_bytes(self, width: u32) -> Result<u64> {
        // GGML groups have 256 values. A 16x64 W3 tile stores three 128-byte planes + 16 scale
        // bytes (25 B/row/group); a 16x64 W2 tile stores two 128-byte planes + 16 scale bytes (17 B/row/group).
        // Neuron-split layers use the worst-case W3 row size for tiered slot sizing.
        let (group, bytes) = match self {
            Self::W3E2m1G64
            | Self::W3E2m1G64V2
            | Self::W2W3NeuronSplit
            | Self::W2W3NeuronSplitV3 => (64, 25),
            Self::W2E2m1G64 => (64, 17),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq1M => (256, 56),
        };
        if width == 0 || width % group != 0 {
            return Err(ModelError::InvalidConfig(format!(
                "invalid {self:?} row width {width}"
            )));
        }
        Ok(u64::from(width / group) * bytes)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct IqProjections {
    pub gate_up: IqFormat,
    #[serde(default)]
    pub up: Option<IqFormat>,
    pub down: IqFormat,
    #[serde(skip)]
    pub q8_decode: bool,
    #[serde(skip)]
    pub w3_residual_verify: bool,
}

impl IqProjections {
    pub fn is_w3(self) -> bool {
        self.gate_up.is_w3()
    }

    pub fn tensor_keys(self) -> [&'static str; 2] {
        if self.is_w3() {
            ["ion_gate_up", "ion_down"]
        } else {
            ["gate_up_proj.ggml_blocks", "down_proj.ggml_blocks"]
        }
    }

    pub fn shapes(self, experts: u32, hidden: u32, inter: u32) -> Result<[Vec<u64>; 2]> {
        let experts = u64::from(experts);
        let inter_rows = u64::from(inter);
        let gate_row = self.gate_up.row_bytes(hidden)?;
        // A split-format expert stores all gate rows followed by all up rows.
        let gate_up = if let Some(up) = self.up {
            vec![experts, inter_rows * (gate_row + up.row_bytes(hidden)?)]
        } else {
            vec![experts, 2 * inter_rows, gate_row]
        };
        Ok([
            gate_up,
            vec![experts, u64::from(hidden), self.down.row_bytes(inter)?],
        ])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedLayerFormat {
    Packed(IqProjections),
    /// Official per-expert gate, up and down weights with block-128 scales.
    SplitFp8,
}

impl RoutedLayerFormat {
    pub fn packed(self) -> Option<IqProjections> {
        match self {
            Self::Packed(formats) => Some(formats),
            Self::SplitFp8 => None,
        }
    }

    /// Gate/up data and scales, then down data and scales, per expert.
    pub fn expert_region_bytes(self, hidden: u32, inter: u32) -> Result<[u64; 4]> {
        match self {
            Self::Packed(formats) => {
                let [gate_up, down] = formats.shapes(1, hidden, inter)?;
                Ok([gate_up.iter().product(), 0, down.iter().product(), 0])
            }
            Self::SplitFp8 => {
                let (h, i) = (u64::from(hidden), u64::from(inter));
                let scales = 4 * fp8_scale_shape(h, i).iter().product::<u64>();
                Ok([2 * h * i, 2 * scales, h * i, scales])
            }
        }
    }
}

pub fn fp8_scale_shape(rows: u64, cols: u64) -> [u64; 2] {
    [rows.div_ceil(FP8_BLOCK_SIZE), cols.div_ceil(FP8_BLOCK_SIZE)]
}

/// Byte length of one projection bank (`gate`, `up`, or `down`, 512 neurons = 8 chunks of 64)
/// with `w3_chunks` in `0..=8` encoded as W3 v2 and `8 - w3_chunks` encoded as W2.
pub const NEURON_SPLIT_W2_BANK_BYTES: u64 = 278_528;
pub const NEURON_SPLIT_CHUNK_DELTA_BYTES: u64 = 16_384;
pub const NEURON_SPLIT_MAX_CHUNKS: u8 = 8;

pub fn neuron_split_bank_bytes(w3_chunks: u8) -> u64 {
    NEURON_SPLIT_W2_BANK_BYTES + u64::from(w3_chunks) * NEURON_SPLIT_CHUNK_DELTA_BYTES
}

#[derive(Default, Deserialize)]
enum DecodeActivations {
    #[default]
    #[serde(rename = "bf16")]
    Bf16,
    #[serde(rename = "q8_1")]
    Q8,
    #[serde(rename = "w3a4r_verify8")]
    W3ResidualVerify,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    encoding: String,
    #[serde(alias = "block_values")]
    group_size: u32,
    global_scale: Option<f32>,
    layer_formats: Vec<Option<IqProjections>>,
    #[serde(default)]
    decode_activations: DecodeActivations,
}

pub(super) fn parse(raw: &Value, layers: u32) -> Result<Option<Vec<RoutedLayerFormat>>> {
    let Some(value) = raw.get("ion_routed_experts") else {
        return Ok(None);
    };
    let mut m: Manifest = serde_json::from_value(value.clone())
        .map_err(|err| ModelError::InvalidConfig(format!("ion_routed_experts: {err}")))?;
    if m.layer_formats.len() != layers as usize {
        return Err(ModelError::InvalidConfig(
            "expected one routed format per target layer".into(),
        ));
    }
    enum Family {
        Ggml,
        ExactTc(IqFormat),
        MixedTc,
    }
    let family = match (m.version, m.encoding.as_str()) {
        (1, "ggml_blocks")
            if m.group_size == 256
                && m.global_scale.is_none()
                && !matches!(m.decode_activations, DecodeActivations::W3ResidualVerify) =>
        {
            Family::Ggml
        }
        (1, "ion_w3_e2m1_g64")
            if m.group_size == 64
                && m.global_scale == Some(1. / 512.)
                && !matches!(m.decode_activations, DecodeActivations::Q8) =>
        {
            Family::ExactTc(IqFormat::W3E2m1G64)
        }
        (2, "ion_w3_e2m1_g64_v2")
            if m.group_size == 64
                && m.global_scale == Some(1. / 512.)
                && !matches!(m.decode_activations, DecodeActivations::Q8) =>
        {
            Family::ExactTc(IqFormat::W3E2m1G64V2)
        }
        (3, "ion_w2_w3_mixed")
            if m.group_size == 64
                && m.global_scale == Some(1. / 512.)
                && !matches!(m.decode_activations, DecodeActivations::Q8) =>
        {
            Family::MixedTc
        }
        (4, "ion_w2_w3_neuron_split")
            if m.group_size == 64
                && m.global_scale == Some(1. / 512.)
                && !matches!(m.decode_activations, DecodeActivations::Q8) =>
        {
            Family::ExactTc(IqFormat::W2W3NeuronSplit)
        }
        (5, "ion_w2_w3_neuron_split_v3")
            if m.group_size == 64
                && m.global_scale.is_none()
                && !matches!(m.decode_activations, DecodeActivations::Q8) =>
        {
            Family::ExactTc(IqFormat::W2W3NeuronSplitV3)
        }
        _ => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported routed version {}, encoding, group size, scale or decode mode for {}",
                m.version, m.encoding
            )));
        }
    };
    if !matches!(
        family,
        Family::Ggml | Family::ExactTc(IqFormat::W2W3NeuronSplitV3)
    ) && m.layer_formats.iter().any(Option::is_none)
    {
        return Err(ModelError::InvalidConfig(
            "split FP8 routed layers require the ggml_blocks manifest".into(),
        ));
    }
    for layer in m.layer_formats.iter_mut().flatten() {
        let valid = [layer.gate_up, layer.down]
            .into_iter()
            .chain(layer.up)
            .all(|format| match family {
                Family::Ggml => !format.is_w3(),
                Family::ExactTc(expected) => format == expected,
                Family::MixedTc => format.is_w3() && !format.is_neuron_split(),
            })
            && layer
                .up
                .is_none_or(|up| matches!(family, Family::Ggml) && up != layer.gate_up);
        if !valid {
            return Err(ModelError::InvalidConfig(format!(
                "routed tensor formats disagree with {}",
                m.encoding
            )));
        }
        layer.q8_decode = matches!(m.decode_activations, DecodeActivations::Q8);
        layer.w3_residual_verify =
            matches!(m.decode_activations, DecodeActivations::W3ResidualVerify);
    }
    Ok(Some(
        m.layer_formats
            .into_iter()
            .map(|layer| layer.map_or(RoutedLayerFormat::SplitFp8, RoutedLayerFormat::Packed))
            .collect(),
    ))
}

pub(crate) fn validate(index: &WeightIndex, architecture: &dyn Architecture) -> Result<()> {
    let config = architecture.config();
    let Some(formats) = &config.iq_experts else {
        if index.iter().any(|(n, _)| {
            n.ends_with(".ggml_blocks")
                || n.ends_with(".ion_gate_up")
                || n.ends_with(".ion_down")
                || n.ends_with(".ion_splits")
                || n.ends_with(".ion_bank_scales")
        }) {
            return Err(ModelError::InvalidConfig(
                "packed routed weights require ion_routed_experts in config.json".into(),
            ));
        }
        return Ok(());
    };
    let prefix = [
        "model.",
        "model.language_model.",
        "model.language_model.model.",
    ]
    .into_iter()
    .find(|p| index.contains(&format!("{p}embed_tokens.weight")))
    .ok_or_else(|| ModelError::InvalidConfig("missing target token embedding".into()))?;
    let mut expected = 0;
    for (i, (&format, layer)) in formats.iter().zip(&config.layers).enumerate() {
        let FfnSpec::Moe {
            routed_experts,
            expert_intermediate,
            ..
        } = layer.ffn;
        let base = format!("{prefix}layers.{i}.mlp.experts");
        let Some(formats) = format.packed() else {
            let h = u64::from(config.hidden_size);
            let inter = u64::from(expert_intermediate);
            if inter % FP8_BLOCK_SIZE != 0 {
                return Err(ModelError::InvalidConfig(format!(
                    "{base} requires an expert intermediate size divisible by 128 for split FP8"
                )));
            }
            for expert in 0..routed_experts {
                for (proj, rows, cols) in [("gate", inter, h), ("up", inter, h), ("down", h, inter)]
                {
                    let name = format!("{base}.{expert}.{proj}_proj.weight");
                    validate_tensor(index, &name, Dtype::F8E4M3, &[rows, cols])?;
                    validate_tensor(
                        index,
                        &format!("{name}_scale_inv"),
                        Dtype::F32,
                        &fp8_scale_shape(rows, cols),
                    )?;
                    expected += 2;
                }
            }
            continue;
        };
        if formats.is_w3()
            && (config.hidden_size != 2048
                || expert_intermediate != 512
                || !matches!(
                    layer.ffn,
                    FfnSpec::Moe {
                        active_experts: 8,
                        ..
                    }
                ))
        {
            return Err(ModelError::InvalidConfig("W3 E2M1 G64 requires hidden size 2048, expert intermediate size 512 and eight active experts".into()));
        }
        if formats.gate_up.is_neuron_split_v3() {
            let splits_name = format!("{base}.ion_splits");
            let scales_name = format!("{base}.ion_bank_scales");
            validate_tensor(
                index,
                &splits_name,
                Dtype::U8,
                &[u64::from(routed_experts), 3],
            )?;
            validate_tensor(
                index,
                &scales_name,
                Dtype::F32,
                &[u64::from(routed_experts), 3],
            )?;
            let (_, splits_bytes) = index.tensor(&splits_name).ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing declared routed tensor {splits_name}"))
            })?;
            let (_, scales_bytes) = index.tensor(&scales_name).ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing declared routed tensor {scales_name}"))
            })?;
            for (idx, chunk) in scales_bytes.chunks_exact(4).enumerate() {
                let sc = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !sc.is_finite() || sc <= 0.0 {
                    return Err(ModelError::InvalidConfig(format!(
                        "{scales_name} entry {idx} has invalid non-positive scale {sc}"
                    )));
                }
            }
            let mut expected_gu = 0u64;
            let mut expected_dn = 0u64;
            for (e, triple) in splits_bytes.chunks_exact(3).enumerate() {
                if triple[0] > NEURON_SPLIT_MAX_CHUNKS
                    || triple[1] > NEURON_SPLIT_MAX_CHUNKS
                    || triple[2] > NEURON_SPLIT_MAX_CHUNKS
                {
                    return Err(ModelError::InvalidConfig(format!(
                        "{splits_name} expert {e} has invalid W3 chunk split ({}, {}, {}) > {NEURON_SPLIT_MAX_CHUNKS}",
                        triple[0], triple[1], triple[2]
                    )));
                }
                expected_gu +=
                    neuron_split_bank_bytes(triple[0]) + neuron_split_bank_bytes(triple[1]);
                expected_dn += neuron_split_bank_bytes(triple[2]);
            }
            validate_tensor(
                index,
                &format!("{base}.ion_gate_up"),
                Dtype::U8,
                &[expected_gu],
            )?;
            validate_tensor(
                index,
                &format!("{base}.ion_down"),
                Dtype::U8,
                &[expected_dn],
            )?;
            expected += 4;
            continue;
        }
        if formats.gate_up.is_neuron_split() {
            let splits_name = format!("{base}.ion_splits");
            validate_tensor(
                index,
                &splits_name,
                Dtype::U8,
                &[u64::from(routed_experts), 2],
            )?;
            let (_, splits_bytes) = index.tensor(&splits_name).ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing declared routed tensor {splits_name}"))
            })?;
            let mut expected_gu = 0u64;
            let mut expected_dn = 0u64;
            for (e, pair) in splits_bytes.chunks_exact(2).enumerate() {
                if pair[0] > NEURON_SPLIT_MAX_CHUNKS || pair[1] > NEURON_SPLIT_MAX_CHUNKS {
                    return Err(ModelError::InvalidConfig(format!(
                        "{splits_name} expert {e} has invalid W3 chunk split ({}, {}) > {NEURON_SPLIT_MAX_CHUNKS}",
                        pair[0], pair[1]
                    )));
                }
                expected_gu += 2 * neuron_split_bank_bytes(pair[0]);
                expected_dn += neuron_split_bank_bytes(pair[1]);
            }
            validate_tensor(
                index,
                &format!("{base}.ion_gate_up"),
                Dtype::U8,
                &[expected_gu],
            )?;
            validate_tensor(
                index,
                &format!("{base}.ion_down"),
                Dtype::U8,
                &[expected_dn],
            )?;
            expected += 3;
            continue;
        }
        let shapes = formats.shapes(routed_experts, config.hidden_size, expert_intermediate)?;
        for (proj, shape) in formats.tensor_keys().into_iter().zip(shapes) {
            validate_tensor(index, &format!("{base}.{proj}"), Dtype::U8, &shape)?;
            expected += 1;
        }
    }
    if index
        .iter()
        .filter(|(n, _)| architecture.classify_tensor(n) == WeightClass::RoutedExpert)
        .count()
        != expected
    {
        return Err(ModelError::InvalidConfig(
            "unexpected additional routed expert tensors in packed routed checkpoint".into(),
        ));
    }
    Ok(())
}

fn validate_tensor(index: &WeightIndex, name: &str, dtype: Dtype, shape: &[u64]) -> Result<()> {
    let (info, _) = index.tensor(name).ok_or_else(|| {
        ModelError::InvalidConfig(format!("missing declared routed tensor {name}"))
    })?;
    let bytes = dtype
        .byte_size()
        .and_then(|size| shape.iter().try_fold(size as u64, |a, b| a.checked_mul(*b)));
    if info.dtype != dtype || info.shape != shape || bytes != Some(info.bytes() as u64) {
        return Err(ModelError::InvalidConfig(format!(
            "{name} requires {dtype:?} {shape:?}, found {:?} {:?} with {} bytes",
            info.dtype,
            info.shape,
            info.bytes(),
        )));
    }
    Ok(())
}
