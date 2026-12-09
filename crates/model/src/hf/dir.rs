use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{ModelError, Result};

/// A checkpoint directory holding `config.json`, `tokenizer.json`, and
/// safetensors shards.
#[derive(Clone, Debug)]
pub struct ModelDir {
    root: PathBuf,
}

impl ModelDir {
    /// Accepts a local directory, or an `org/name` id resolved through the
    /// HuggingFace hub cache (`HF_HUB_CACHE`, `HF_HOME/hub`, or
    /// `~/.cache/huggingface/hub`) at its `main` revision.
    pub fn resolve(spec: &str) -> Result<Self> {
        let path = Path::new(spec);
        if path.is_dir() {
            return Ok(Self {
                root: path.to_path_buf(),
            });
        }
        hub_snapshot(spec)
            .map(|root| Self { root })
            .ok_or_else(|| ModelError::NotFound(spec.to_owned()))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn tokenizer_path(&self) -> PathBuf {
        let direct = self.root.join("tokenizer.json");
        if direct.is_file() {
            return direct;
        }
        // Official Qwen4 checkpoints ship HF tokenizer JSON under `tokenizer-compat/` (F19).
        let compat = self.root.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            return compat;
        }
        direct
    }

    pub fn read_config(&self) -> Result<serde_json::Value> {
        let path = self.root.join("config.json");
        let text = fs::read_to_string(&path).map_err(|source| ModelError::Io {
            path: path.clone(),
            source,
        })?;
        serde_json::from_str(&text).map_err(|source| ModelError::Json { path, source })
    }
}

fn hub_snapshot(id: &str) -> Option<PathBuf> {
    let (org, name) = id.split_once('/')?;
    let repo = hub_cache()?.join(format!("models--{org}--{name}"));
    let revision = fs::read_to_string(repo.join("refs").join("main")).ok()?;
    let snapshot = repo.join("snapshots").join(revision.trim());
    snapshot.is_dir().then_some(snapshot)
}

fn hub_cache() -> Option<PathBuf> {
    if let Some(cache) = env::var_os("HF_HUB_CACHE") {
        return Some(cache.into());
    }
    if let Some(home) = env::var_os("HF_HOME") {
        return Some(PathBuf::from(home).join("hub"));
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub"),
    )
}
