use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Bytes;

use super::HubError;

const MAX_ARTIFACT_BYTES: usize = 512 * 1024 * 1024;
const MAX_ARTIFACTS: usize = 128;
static NEXT_ARTIFACT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct StoredArtifact {
    pub content_type: &'static str,
    pub bytes: Bytes,
}

pub(super) struct PendingArtifact {
    pub(super) id: String,
    artifact: StoredArtifact,
}

impl PendingArtifact {
    pub(super) fn new(content_type: &'static str, bytes: Vec<u8>) -> Self {
        Self {
            id: format!("art-{}", NEXT_ARTIFACT_ID.fetch_add(1, Ordering::Relaxed)),
            artifact: StoredArtifact {
                content_type,
                bytes: Bytes::from(bytes),
            },
        }
    }

    pub(super) fn url(&self) -> String {
        format!("/v1/artifacts/{}", self.id)
    }
}

#[derive(Default)]
pub(super) struct ArtifactStore {
    map: HashMap<String, StoredArtifact>,
    order: VecDeque<String>,
    bytes: usize,
}

impl ArtifactStore {
    pub(super) fn publish(&mut self, artifacts: Vec<PendingArtifact>) -> Result<(), HubError> {
        let bytes = artifacts
            .iter()
            .map(|a| a.artifact.bytes.len())
            .sum::<usize>();
        if bytes > MAX_ARTIFACT_BYTES || artifacts.len() > MAX_ARTIFACTS {
            return Err(HubError::Internal(
                "generated artifacts exceed server storage capacity".to_owned(),
            ));
        }
        while self.bytes + bytes > MAX_ARTIFACT_BYTES
            || self.map.len() + artifacts.len() > MAX_ARTIFACTS
        {
            let oldest = self
                .order
                .pop_front()
                .expect("artifact store over capacity");
            self.remove_bytes(&oldest);
        }
        for PendingArtifact { id, artifact } in artifacts {
            self.order.push_back(id.clone());
            self.map.insert(id, artifact);
        }
        self.bytes += bytes;
        Ok(())
    }

    pub(super) fn remove(&mut self, id: &str) {
        if self.remove_bytes(id) {
            self.order.retain(|candidate| candidate != id);
        }
    }

    fn remove_bytes(&mut self, id: &str) -> bool {
        let Some(artifact) = self.map.remove(id) else {
            return false;
        };
        self.bytes -= artifact.bytes.len();
        true
    }

    pub(super) fn get(&self, id: &str) -> Option<StoredArtifact> {
        self.map.get(id).cloned()
    }
}
