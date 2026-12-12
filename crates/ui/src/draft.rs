use ion_engine::MeshSampling;
use ion_engine::media::mesh::{DEFAULT_MESH_FACES, DEFAULT_MESH_TEXTURE_SIZE};
use ion_engine::media::{MAX_IMAGE_INPUTS, MAX_VIDEO_REFERENCES};
use ion_model::{Blip3dStage, ModelCapability, ModelKind};

use crate::client::ServedModel;
use crate::workflow::AttachedImage;

#[derive(Clone, Copy, Debug)]
pub struct ResolutionPreset {
    pub label: &'static str,
    pub width: u32,
    pub height: u32,
}

pub const IMAGE_RESOLUTIONS: &[ResolutionPreset] = &[
    ResolutionPreset {
        label: "1K 16:9",
        width: 1344,
        height: 768,
    },
    ResolutionPreset {
        label: "1K Sq",
        width: 1024,
        height: 1024,
    },
    ResolutionPreset {
        label: "2K",
        width: 2048,
        height: 1152,
    },
    ResolutionPreset {
        label: "2K Sq",
        width: 2048,
        height: 2048,
    },
    ResolutionPreset {
        label: "4K",
        width: 3840,
        height: 2160,
    },
];

pub const VIDEO_RESOLUTIONS: &[ResolutionPreset] = &[
    ResolutionPreset {
        label: "320p",
        width: 512,
        height: 320,
    },
    ResolutionPreset {
        label: "448p",
        width: 768,
        height: 448,
    },
    ResolutionPreset {
        label: "720p HD",
        width: 1280,
        height: 704,
    },
];

pub const VIDEO_FRAME_PRESETS: &[u32] = &[9, 17, 25, 49, 97];
pub const MESH_FACE_PRESETS: &[u32] = &[50_000, 100_000, 200_000, 500_000];
pub const MESH_STEP_PRESETS: &[u32] = &[8, 12, 16, 24, 32];
pub const MESH_STAGES: [(Blip3dStage, &str); 3] = [
    (Blip3dStage::Structure, "Structure"),
    (Blip3dStage::Shape, "Shape"),
    (Blip3dStage::Texture, "Texture"),
];
pub const CHAT_MAX_TOKEN_PRESETS: &[u32] = &[256, 512, 1024, 2048, 4096];
pub const CHAT_TEMP_PRESETS: &[f32] = &[0.0, 0.3, 0.7, 1.0];
pub const CHAT_REASONING_PRESETS: &[(&str, &str)] = &[
    ("off", "Off"),
    ("low", "Low"),
    ("high", "High"),
    ("xhigh", "XHigh"),
];
pub const CHAT_CONTEXT_PRESETS: &[(&str, u64)] = &[
    ("32K", 32_768),
    ("128K", 131_072),
    ("256K", 262_144),
    ("524K", 524_288),
];

#[derive(Clone)]
pub struct ModeDraft {
    pub prompt: String,
    pub negative_prompt: String,
    pub seed_text: String,
    pub attached: Vec<AttachedImage>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance: f32,
    pub frames: u32,
    pub fps: u32,
    pub audio: bool,
    pub lora: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub reasoning_effort: &'static str,
    pub context_tokens: u64,
    pub speculate: bool,
    pub preload_ple: bool,
    pub text_engine_synced: bool,
    pub target_faces: u32,
    pub texture_size: u32,
    pub mesh_sampler: MeshSampling,
    pub synced_model_id: String,
}

impl ModeDraft {
    pub fn for_kind(kind: ModelKind) -> Self {
        let video = kind == ModelKind::Video;
        Self {
            prompt: String::new(),
            negative_prompt: String::new(),
            seed_text: String::new(),
            attached: Vec::new(),
            width: if video { 768 } else { 1024 },
            height: if video { 448 } else { 1024 },
            steps: 4,
            guidance: 1.0,
            frames: if video { 49 } else { 1 },
            fps: 24,
            audio: video,
            lora: None,
            max_tokens: 2048,
            temperature: 0.7,
            reasoning_effort: "low",
            context_tokens: 32_768,
            speculate: true,
            preload_ple: true,
            text_engine_synced: false,
            target_faces: DEFAULT_MESH_FACES,
            texture_size: DEFAULT_MESH_TEXTURE_SIZE,
            mesh_sampler: MeshSampling::default(),
            synced_model_id: String::new(),
        }
    }

    pub fn sync_from_model(&mut self, model: &ServedModel) {
        if self.synced_model_id == model.id {
            return;
        }
        self.synced_model_id.clone_from(&model.id);
        self.apply_media_defaults(model);
    }

    pub fn apply_media_defaults(&mut self, model: &ServedModel) {
        let fallback = Self::for_kind(model.kind.unwrap_or(ModelKind::Text));
        let defaults = model.defaults.as_ref();
        self.width = defaults.and_then(|d| d.width).unwrap_or(fallback.width);
        self.height = defaults.and_then(|d| d.height).unwrap_or(fallback.height);
        self.steps = defaults.and_then(|d| d.steps).unwrap_or(fallback.steps);
        self.guidance = defaults
            .and_then(|d| d.guidance_scale)
            .unwrap_or(fallback.guidance);
        self.frames = defaults.and_then(|d| d.frames).unwrap_or(fallback.frames);
        self.fps = defaults.and_then(|d| d.fps).unwrap_or(fallback.fps);
        self.audio = defaults.and_then(|d| d.audio).unwrap_or(fallback.audio);
        self.lora = defaults
            .filter(|d| {
                d.lora
                    .as_deref()
                    .is_some_and(|name| !name.eq_ignore_ascii_case("none"))
            })
            .and_then(|_| model.default_lora());
    }

    pub fn lora_param(&self) -> String {
        self.lora.clone().unwrap_or_else(|| "none".to_owned())
    }

    pub fn parsed_seed(&self) -> Option<u64> {
        let t = self.seed_text.trim();
        if t.is_empty() {
            None
        } else {
            t.parse::<u64>().ok()
        }
    }

    pub fn compact_summary(&self, kind: ModelKind, has_audio_cap: bool) -> String {
        match kind {
            ModelKind::Image => {
                format!(
                    "{}x{}  {} steps  CFG {:.1}",
                    self.width, self.height, self.steps, self.guidance
                )
            }
            ModelKind::Video => {
                let aud = if self.audio && has_audio_cap {
                    " +Audio"
                } else {
                    ""
                };
                format!(
                    "{}x{}  {}f  {}s  CFG {:.1}{aud}",
                    self.width, self.height, self.frames, self.steps, self.guidance
                )
            }
            ModelKind::Text => {
                let ctx = format!("{}K", self.context_tokens / 1024);
                let spec = if self.speculate { "DFlash2" } else { "1-tok" };
                format!(
                    "max {}  T {:.1}  think {}  {}  {}",
                    self.max_tokens, self.temperature, self.reasoning_effort, ctx, spec
                )
            }
            ModelKind::Mesh => format!(
                "{}k faces  {}K texture",
                self.target_faces / 1000,
                self.texture_size / 1024
            ),
        }
    }

    pub fn attachment_validation_error(&self, model: Option<&ServedModel>) -> Option<String> {
        let model = model?;
        if self.attached.is_empty() {
            return None;
        }
        let max = attachment_limit(model);
        if max == 0 {
            return Some(format!("{} does not accept attached images", model.id));
        }
        if self.attached.len() > max {
            return Some(format!(
                "At most {max} attached images are supported for {}",
                model.id
            ));
        }
        if model.kind == Some(ModelKind::Image) {
            let dims: Vec<(u32, u32)> = self.attached.iter().map(|a| a.dims).collect();
            let family = model.family.as_deref().unwrap_or("");
            if !family.is_empty()
                && let Err(e) = ion_engine::media::factory::validate_image_attachments_for_family(
                    family,
                    &dims,
                    self.guidance,
                )
            {
                return Some(e.to_string());
            }
        }
        None
    }
}

pub fn attachment_limit(model: &ServedModel) -> usize {
    if model.max_attachments() == 0 {
        return 0;
    }
    match model.kind {
        Some(ModelKind::Image) => MAX_IMAGE_INPUTS,
        Some(ModelKind::Video) => {
            1 + usize::from(model.has_capability(ModelCapability::FirstLastFrame))
                + MAX_VIDEO_REFERENCES
        }
        Some(ModelKind::Mesh) => model.max_attachments(),
        _ => 0,
    }
}
