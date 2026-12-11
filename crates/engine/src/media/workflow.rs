//! Typed workflow graph seam shared by Phase-1 studio runs and future
//! Phase-2 ComfyUI-style visual node workflows.

use serde::{Deserialize, Serialize};

/// Discrete stage in a local multi-model AI workflow.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowStage {
    TextGenerate,
    EncodePrompt,
    EncodeImage,
    DenoiseImage,
    DenoiseVideo,
    DecodeImage,
    DecodeVideo,
    DecodeAudio,
}

/// Reference to a produced artifact that can be fed into a downstream node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkflowArtifact {
    Text {
        content: String,
    },
    Image {
        artifact_id: String,
        width: u32,
        height: u32,
    },
    Video {
        artifact_id: String,
        width: u32,
        height: u32,
        frames: u32,
        fps: u32,
        has_audio: bool,
    },
    Audio {
        artifact_id: String,
        sample_rate: u32,
        channels: u16,
    },
}

/// One node in a local workflow DAG.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkflowNode {
    pub id: String,
    pub model_id: String,
    pub stage: WorkflowStage,
    pub input_node_ids: Vec<String>,
}

/// Ordered workflow description. Phase-1 studio submits single-model or chained
/// two-step runs (such as Image -> Edit or Image -> Video); a future ComfyUI-like
/// GPUI canvas edits and submits the same graph structure.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkflowGraph {
    pub nodes: Vec<WorkflowNode>,
}

impl WorkflowGraph {
    pub fn single(
        id: impl Into<String>,
        model_id: impl Into<String>,
        stage: WorkflowStage,
    ) -> Self {
        let mut graph = Self::default();
        graph.push_node(id, model_id, stage, Vec::new());
        graph
    }

    pub fn push_node(
        &mut self,
        id: impl Into<String>,
        model_id: impl Into<String>,
        stage: WorkflowStage,
        input_node_ids: Vec<String>,
    ) {
        self.nodes.push(WorkflowNode {
            id: id.into(),
            model_id: model_id.into(),
            stage,
            input_node_ids,
        });
    }
}
