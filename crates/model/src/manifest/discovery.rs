//! Recursive checkpoint discovery under a models root (such as `Z:/models`).
//!
//! Recognizes `<models-root>/<family>/<variant>` directories containing
//! `ion_pipeline.json`, `model_index.json`, or a supported text `config.json`.
//! Draft-only checkpoints (`draft-*`) are skipped from primary model listings.

use std::fs;
use std::path::Path;

use super::ModelManifest;
use crate::error::{ModelError, Result};

const MAX_DISCOVERY_DEPTH: usize = 3;

/// Scans `root` (or opens `root` directly if it is already a checkpoint) and
/// returns all loadable text, image, and video manifests in sorted id order.
pub fn discover_models(root: &Path) -> Result<Vec<ModelManifest>> {
    if !root.exists() {
        return Err(ModelError::NotFound(root.display().to_string()));
    }
    if is_checkpoint_dir(root) {
        return Ok(vec![ModelManifest::from_dir(root)?]);
    }
    let mut found = Vec::new();
    walk_dir(root, 0, &mut found);
    found.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(found)
}

fn walk_dir(dir: &Path, depth: usize, out: &mut Vec<ModelManifest>) {
    if depth > MAX_DISCOVERY_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut subdirs: Vec<_> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort();

    for sub in subdirs {
        if should_skip_dir(&sub) {
            continue;
        }
        if is_checkpoint_dir(&sub) {
            if let Ok(manifest) = ModelManifest::from_dir(&sub) {
                out.push(manifest);
            }
            continue;
        }
        walk_dir(&sub, depth + 1, out);
    }
}

fn is_checkpoint_dir(path: &Path) -> bool {
    path.join("ion_pipeline.json").is_file()
        || path.join("model_index.json").is_file()
        || path.join("config.json").is_file()
}

fn should_skip_dir(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return true;
    };
    name.starts_with('.') || name.starts_with("draft-")
}
