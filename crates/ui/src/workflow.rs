//! Client-side workflow session history built on `ion_engine::WorkflowArtifact`.
//!
//! Keeps studio outputs reusable as inputs to later edit or video steps, and
//! shares the exact artifact seam planned for a node graph view.

use std::sync::Arc;

use gpui::RenderImage;
use ion_engine::{WorkflowArtifact, WorkflowGraph, WorkflowStage};

use crate::media::DecodedVideoFrame;

/// One completed output in the current local workflow session.
#[derive(Clone)]
pub struct SessionItem {
    pub id: String,
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    pub artifact: WorkflowArtifact,
    pub artifact_url: Option<String>,
    pub audio_url: Option<String>,
    pub preview_png: Option<Vec<u8>>,
    pub preview_image: Option<Arc<RenderImage>>,
    pub video_frames: Vec<DecodedVideoFrame>,
    pub waveform_bars: Vec<f32>,
    pub wav_bytes: Option<Arc<Vec<u8>>>,
    pub audio_duration_secs: f32,
    pub parent_ids: Vec<String>,
    pub elapsed_ms: u64,
}

/// An input image attached to the next edit or image-to-video run.
#[derive(Clone)]
pub struct AttachedImage {
    pub label: String,
    pub png_bytes: Vec<u8>,
    pub dims: (u32, u32),
    pub preview: Option<Arc<RenderImage>>,
    /// Producing workflow node ID when this attachment was reused from an earlier output.
    pub source_node_id: Option<String>,
}

/// Active workflow state tracking the real multi-step DAG across session runs.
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

/// Decodes raw PNG/JPEG bytes into a GPUI [`RenderImage`] (BGRA8 frame).
pub fn decode_render_image(bytes: &[u8]) -> Option<Arc<RenderImage>> {
    let mut rgba = image::load_from_memory(bytes).ok()?.to_rgba8();
    // GPUI `RenderImage` expects BGRA pixel order in `image::Frame`.
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(rgba)])))
}
