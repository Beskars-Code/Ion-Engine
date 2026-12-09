//! Packed routed projections in native safetensors: GGML blocks or W3 E2M1 tiles.
use serde::Deserialize;
use serde_json::Value;

use super::{Architecture, FfnSpec, WeightClass};
use crate::{Dtype, ModelError, Result, WeightIndex};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[repr(u32)]
pub enum IqFormat {
    #[serde(rename = "ION_W3_E2M1_G64")]
    W3E2m1G64 = 64,
    #[serde(rename = "ION_W3_E2M1_G64_V2")]
    W3E2m1G64V2 = 65,
    #[serde(rename = "ION_W2_E2M1_G64")]
    W2E2m1G64 = 66,
    #[serde(rename = "IQ2_XXS")]
    Iq2Xxs = 16,
    #[serde(rename = "IQ2_XS")]
    Iq2Xs = 17,
    #[serde(rename = "IQ3_XXS")]
    Iq3Xxs = 18,
    #[serde(rename = "IQ3_S")]
    Iq3S = 21,
    #[serde(rename = "IQ2_S")]
    Iq2S = 22,
    #[serde(rename = "IQ1_M")]
    Iq1M = 29,
}

impl IqFormat {
    pub fn is_w3(self) -> bool {
        matches!(self, Self::W3E2m1G64 | Self::W3E2m1G64V2 | Self::W2E2m1G64)
    }

    pub fn is_w2(self) -> bool {
        self == Self::W2E2m1G64
    }

    pub fn row_bytes(self, width: u32) -> Result<u64> {
        // GGML groups have 256 values. A 16x64 W3 tile stores three 128-byte planes + 16 scale
        // bytes (25 B/row/group); a 16x64 W2 tile stores two 128-byte planes + 16 scale bytes (17 B/row/group).
        let (group, bytes) = match self {
            Self::W3E2m1G64 | Self::W3E2m1G64V2 => (64, 25),
            Self::W2E2m1G64 => (64, 17),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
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

    pub fn shapes(self, experts: u32, hidden: u32, inter: u32) -> Result<[[u64; 3]; 2]> {
        Ok([
            [
                u64::from(experts),
                2 * u64::from(inter),
                self.gate_up.row_bytes(hidden)?,
            ],
            [
                u64::from(experts),
                u64::from(hidden),
                self.down.row_bytes(inter)?,
            ],
        ])
    }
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
    group_size: u32,
    global_scale: Option<f32>,
    layer_formats: Vec<IqProjections>,
    #[serde(default)]
    decode_activations: DecodeActivations,
}

pub(super) fn parse(raw: &Value, layers: u32) -> Result<Option<Vec<IqProjections>>> {
    let Some(value) = raw.get("ion_routed_experts") else {
        return Ok(None);
    };
    let mut m: Manifest = serde_json::from_value(value.clone())
        .map_err(|err| ModelError::InvalidConfig(format!("ion_routed_experts: {err}")))?;
    if m.layer_formats.len() != layers as usize {
        return Err(ModelError::InvalidConfig(
            "expected one routed format pair per target layer".into(),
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
        _ => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported routed version {}, encoding, group size, scale or decode mode for {}",
                m.version, m.encoding
            )));
        }
    };
    for layer in &mut m.layer_formats {
        let valid = [layer.gate_up, layer.down]
            .into_iter()
            .all(|format| match family {
                Family::Ggml => !format.is_w3(),
                Family::ExactTc(expected) => format == expected,
                Family::MixedTc => format.is_w3(),
            });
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
    Ok(Some(m.layer_formats))
}

pub(crate) fn validate(index: &WeightIndex, architecture: &dyn Architecture) -> Result<()> {
    let config = architecture.config();
    let Some(formats) = &config.iq_experts else {
        if index.iter().any(|(n, _)| {
            n.ends_with(".ggml_blocks") || n.ends_with(".ion_gate_up") || n.ends_with(".ion_down")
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
    for (i, (formats, layer)) in formats.iter().zip(&config.layers).enumerate() {
        let FfnSpec::Moe {
            routed_experts,
            expert_intermediate,
            ..
        } = layer.ffn;
        let shapes = formats.shapes(routed_experts, config.hidden_size, expert_intermediate)?;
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
        for (proj, shape) in formats.tensor_keys().into_iter().zip(shapes) {
            let name = format!("{prefix}layers.{i}.mlp.experts.{proj}");
            let (info, _) = index.tensor(&name).ok_or_else(|| {
                ModelError::InvalidConfig(format!("missing declared routed tensor {name}"))
            })?;
            let bytes = shape.iter().try_fold(1u64, |a, b| a.checked_mul(*b));
            if info.dtype != Dtype::U8 || info.shape != shape || bytes != Some(info.bytes() as u64)
            {
                return Err(ModelError::InvalidConfig(format!(
                    "{name} requires U8 {shape:?}, found {:?} {:?}",
                    info.dtype, info.shape
                )));
            }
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
