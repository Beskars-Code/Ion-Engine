use std::sync::Arc;

use gpui::RenderImage;
use ion_engine::{WorkflowArtifact, WorkflowGraph, WorkflowStage};

use crate::media::VideoFrames;
use crate::mesh_view::MeshModel;

pub struct SessionItem {
    pub id: String,
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    pub artifact: WorkflowArtifact,
    pub artifact_url: Option<String>,
    pub audio_url: Option<String>,
    pub preview_png: Option<Arc<Vec<u8>>>,
    pub preview_image: Option<Arc<RenderImage>>,
    pub video_frames: VideoFrames,
    pub mesh: Option<Arc<MeshModel>>,
    pub waveform_bars: Vec<f32>,
    pub wav_bytes: Option<Arc<Vec<u8>>>,
    pub audio_duration_secs: f32,
    pub parent_ids: Vec<String>,
    pub elapsed_ms: u64,
}

impl SessionItem {
    pub fn title(&self) -> String {
        if self.mesh.is_some() && self.prompt.is_empty() {
            return format!("3D from images · {}", self.model_id);
        }
        self.prompt.clone()
    }
}

#[derive(Clone)]
pub struct AttachedImage {
    pub label: String,
    pub png_bytes: Arc<Vec<u8>>,
    pub dims: (u32, u32),
    pub preview: Option<Arc<RenderImage>>,
    pub source_node_id: Option<String>,
}

#[derive(Default)]
pub struct WorkflowSession {
    pub graph: WorkflowGraph,
    pub items: Vec<SessionItem>,
    pub selected_index: Option<usize>,
}

impl WorkflowSession {
    pub fn record(&mut self, item: SessionItem, stage: WorkflowStage, input_node_ids: Vec<String>) {
        self.graph.push_node(
            item.id.clone(),
            item.model_id.clone(),
            stage,
            input_node_ids,
        );
        self.items.push(item);
        self.selected_index = Some(self.items.len() - 1);
    }

    pub fn selected(&self) -> Option<&SessionItem> {
        self.selected_index.and_then(|i| self.items.get(i))
    }
}

pub fn decode_render_image(bytes: &[u8]) -> Option<Arc<RenderImage>> {
    let mut rgba = image::load_from_memory(bytes).ok()?.to_rgba8();
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(rgba)])))
}
