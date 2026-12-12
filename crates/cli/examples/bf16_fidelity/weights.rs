use std::collections::BTreeSet;
use std::ops::Range;
use std::path::PathBuf;

use anyhow::{Context as _, Result, ensure};
use ion_model::arch::RoutedLayerFormat;
use ion_model::{Architecture, Dtype, Model, ModelConfig, WeightClass, WeightIndex};

use super::Precision;

pub(super) fn parse_layers(value: &str) -> Result<Range<usize>> {
    let (start, end) = value.split_once("..").context("expected START..END")?;
    let (start, end) = (start.parse()?, end.parse()?);
    ensure!(start < end, "empty expert layer range");
    Ok(start..end)
}

pub(super) fn apply_override(
    mut model: Model,
    precision: Option<Precision>,
    files: &[PathBuf],
    expert_layers: Option<Range<usize>>,
) -> Result<Model> {
    let Some(
        precision @ (Precision::Bf16Head
        | Precision::Bf16DenseWeights
        | Precision::Bf16ExpertWeights),
    ) = precision
    else {
        ensure!(
            files.is_empty(),
            "--bf16-weights requires a BF16 weight override"
        );
        return Ok(model);
    };
    ensure!(
        !files.is_empty(),
        "supply the original BF16 tensors with --bf16-weights"
    );
    ensure!(
        expert_layers.is_some() == matches!(precision, Precision::Bf16ExpertWeights),
        "supply --expert-layers only for the BF16 expert weight override"
    );
    let mut source = WeightIndex::open_files(files)?;
    let names = match precision {
        Precision::Bf16Head => BTreeSet::from(["lm_head.weight".to_owned()]),
        Precision::Bf16DenseWeights => dense_names(&model),
        Precision::Bf16ExpertWeights => {
            let layers = expert_layers.expect("expert layer range validated");
            let mut config = model.architecture.config().clone();
            let formats = config
                .iq_experts
                .as_mut()
                .context("expected a packed routed checkpoint")?;
            let selected = formats
                .get_mut(layers.clone())
                .context("expert layer range out of bounds")?;
            let prefix = model
                .weights
                .iter()
                .find_map(|(name, _)| name.strip_suffix("embed_tokens.weight"))
                .context("cannot find the text model prefix")?;
            let names = layers
                .flat_map(|layer| {
                    ["gate_up_proj", "down_proj"].map(|projection| {
                        format!("{prefix}layers.{layer}.mlp.experts.{projection}")
                    })
                })
                .collect();
            selected.fill(RoutedLayerFormat::FusedBf16);
            model.architecture = Box::new(ExpertOverride {
                original: model.architecture,
                config,
            });
            names
        }
        _ => unreachable!(),
    };
    ensure!(
        !names.is_empty(),
        "the model has no weights for the selected override"
    );
    for name in &names {
        ensure!(
            source
                .tensor(name)
                .is_some_and(|(info, _)| info.dtype == Dtype::Bf16),
            "missing original BF16 tensor {name}"
        );
    }
    source.retain(|name| names.contains(name));
    model.weights.overlay(source, |name| replaced(name, &names));
    Ok(model)
}

fn dense_names(model: &Model) -> BTreeSet<String> {
    model
        .weights
        .iter()
        .filter(|(name, _)| model.architecture.classify_tensor(name) == WeightClass::Dense)
        .filter_map(|(name, _)| name.strip_suffix(".weight_packed"))
        .map(|base| format!("{base}.weight"))
        .collect()
}

fn replaced(name: &str, selected: &BTreeSet<String>) -> bool {
    if let Some((base, suffix)) = name.rsplit_once('.') {
        return match suffix {
            "weight_packed"
            | "weight_scale"
            | "weight_global_scale"
            | "input_global_scale"
            | "weight_scale_inv" => selected.contains(&format!("{base}.weight")),
            "ion_splits" | "ion_bank_scales" | "ion_gate_up" | "ion_down" => {
                selected.contains(&format!("{base}.gate_up_proj"))
            }
            _ => false,
        };
    }
    false
}

struct ExpertOverride {
    original: Box<dyn Architecture>,
    config: ModelConfig,
}

impl Architecture for ExpertOverride {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn classify_tensor(&self, name: &str) -> WeightClass {
        self.original.classify_tensor(name)
    }
}
