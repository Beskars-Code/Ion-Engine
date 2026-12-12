use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use super::dir::ModelDir;
use super::safetensors::{SafetensorsFile, TensorInfo};
use crate::Dtype;
use crate::arch::{Architecture, WeightClass};
use crate::error::{ModelError, Result};

pub struct WeightIndex {
    shards: Vec<SafetensorsFile>,
    by_name: BTreeMap<String, usize>,
}

impl WeightIndex {
    pub fn open(dir: &ModelDir) -> Result<Self> {
        let entries = fs::read_dir(dir.root()).map_err(|source| ModelError::Io {
            path: dir.root().to_path_buf(),
            source,
        })?;
        let mut paths: Vec<_> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        if paths.is_empty() {
            return Err(ModelError::NoWeights(dir.root().to_path_buf()));
        }
        paths.sort();
        Self::open_files(&paths)
    }

    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut by_name = BTreeMap::new();
        for path in paths {
            let shard = SafetensorsFile::open(path)?;
            for name in shard.tensors().keys() {
                by_name.insert(name.clone(), shards.len());
            }
            shards.push(shard);
        }
        Ok(Self { shards, by_name })
    }

    pub fn overlay(&mut self, mut source: Self, remove: impl Fn(&str) -> bool) {
        self.retain(|name| !remove(name) && !source.contains(name));
        let offset = self.shards.len();
        self.by_name.extend(
            source
                .by_name
                .into_iter()
                .map(|(name, index)| (name, offset + index)),
        );
        self.shards.append(&mut source.shards);
    }

    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        for shard in &mut self.shards {
            shard.retain_tensors(&keep);
        }
        self.by_name.retain(|name, _| keep(name));
    }

    pub fn metadata(&self) -> BTreeMap<String, String> {
        let mut merged = BTreeMap::new();
        for shard in &self.shards {
            for (k, v) in shard.metadata() {
                merged.insert(k.clone(), v.clone());
            }
        }
        merged
    }

    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Option<(&TensorInfo, &[u8])> {
        let shard = &self.shards[*self.by_name.get(name)?];
        let info = shard.tensors().get(name)?;
        Some((info, shard.data(info)))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.shards.iter().flat_map(|shard| {
            shard
                .tensors()
                .iter()
                .map(|(name, info)| (name.as_str(), info))
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct WeightInventory {
    pub bytes: BTreeMap<WeightClass, u64>,
    pub has_official_mtp: bool,
    pub has_official_qsa_indexer: bool,
    pub bf16_hyperconn_bytes: u64,
}

impl WeightInventory {
    pub fn tally(index: &WeightIndex, architecture: &dyn Architecture) -> Self {
        let mut bytes = BTreeMap::new();
        let mut has_official_mtp = false;
        let mut has_official_qsa_indexer = false;
        let mut bf16_hyperconn_bytes = 0u64;
        for (name, info) in index.iter() {
            *bytes.entry(architecture.classify_tensor(name)).or_default() += info.bytes() as u64;
            if name == "mtp.pre_fc_norm_embedding.weight"
                || name.ends_with(".mtp.pre_fc_norm_embedding.weight")
            {
                has_official_mtp = true;
            }
            if name.ends_with(".indexer.index_qk_proj.weight") {
                has_official_qsa_indexer = true;
            }
            if info.dtype == Dtype::Bf16
                && !name.starts_with("mtp")
                && !name.contains(".mtp.")
                && (name.ends_with(".input_mix_weight_down.weight")
                    || name.ends_with(".input_mix_weight_up.weight"))
                && matches!(info.shape.as_slice(), [256, 8192] | [8192, 256])
            {
                bf16_hyperconn_bytes += info.bytes() as u64;
            }
        }
        Self {
            bytes,
            has_official_mtp,
            has_official_qsa_indexer,
            bf16_hyperconn_bytes,
        }
    }

    pub fn bytes_of(&self, class: WeightClass) -> u64 {
        self.bytes.get(&class).copied().unwrap_or(0)
    }

    pub fn total_bytes(&self) -> u64 {
        self.bytes.values().sum()
    }
}
