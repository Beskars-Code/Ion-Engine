use serde::{Deserialize, Serialize};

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
    DecodeMesh,
}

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
    Mesh {
        artifact_id: String,
        vertices: u32,
        faces: u32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkflowNode {
    pub id: String,
    pub model_id: String,
    pub stage: WorkflowStage,
    pub input_node_ids: Vec<String>,
}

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
