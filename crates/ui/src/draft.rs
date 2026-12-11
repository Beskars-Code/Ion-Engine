//! Per-mode draft state, quality/resolution presets, and attachment validation.

use ion_model::{ModelCapability, ModelKind};

use crate::client::ServedModel;
use crate::workflow::AttachedImage;

pub const DEFAULT_NEGATIVE_PROMPT: &str = "deformed feet, extra toes, fused toes, mutated hands, \
    extra fingers, bad anatomy, distorted limbs, blurry, lowres, watermark, artifacts";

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

#[derive(Clone, Copy, Debug)]
pub struct QualityPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub steps: u32,
    pub guidance: f32,
    pub use_turbo_lora: bool,
}

pub const IMAGE_QUALITY_PRESETS: &[QualityPreset] = &[
    QualityPreset {
        id: "img-q-turbo",
        label: "Turbo 4s",
        steps: 4,
        guidance: 1.0,
        use_turbo_lora: true,
    },
    QualityPreset {
        id: "img-q-hq",
        label: "HQ 20s",
        steps: 20,
        guidance: 3.5,
        use_turbo_lora: false,
    },
    QualityPreset {
        id: "img-q-max",
        label: "Max 32s",
        steps: 32,
        guidance: 4.0,
        use_turbo_lora: false,
    },
];

pub const VIDEO_QUALITY_PRESETS: &[QualityPreset] = &[
    QualityPreset {
        id: "vid-q-turbo",
        label: "Turbo 8s",
        steps: 8,
        guidance: 1.0,
        use_turbo_lora: true,
    },
    QualityPreset {
        id: "vid-q-hq",
        label: "HQ CFG 12s",
        steps: 12,
        guidance: 3.5,
        use_turbo_lora: false,
    },
];

pub const VIDEO_FRAME_PRESETS: &[u32] = &[9, 17, 25, 49, 97];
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
    pub use_turbo_lora: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub reasoning_effort: &'static str,
    pub context_tokens: u64,
    pub speculate: bool,
    pub preload_ple: bool,
    pub text_engine_synced: bool,
    pub synced_model_id: String,
}

impl ModeDraft {
    pub fn for_kind(kind: ModelKind) -> Self {
        match kind {
            ModelKind::Image => Self {
                prompt: String::new(),
                negative_prompt: String::new(),
                seed_text: String::new(),
                attached: Vec::new(),
                width: 1344,
                height: 768,
                steps: 20,
                guidance: 3.5,
                frames: 1,
                fps: 24,
                audio: false,
                use_turbo_lora: false,
                max_tokens: 512,
                temperature: 0.7,
                reasoning_effort: "low",
                context_tokens: 32_768,
                speculate: true,
                preload_ple: true,
                text_engine_synced: false,
                synced_model_id: String::new(),
            },
            ModelKind::Video => Self {
                prompt: String::new(),
                negative_prompt: String::new(),
                seed_text: String::new(),
                attached: Vec::new(),
                width: 512,
                height: 320,
                steps: 8,
                guidance: 1.0,
                frames: 17,
                fps: 24,
                audio: true,
                use_turbo_lora: true,
                max_tokens: 512,
                temperature: 0.7,
                reasoning_effort: "low",
                context_tokens: 32_768,
                speculate: true,
                preload_ple: true,
                text_engine_synced: false,
                synced_model_id: String::new(),
            },
            ModelKind::Text => Self {
                prompt: String::new(),
                negative_prompt: String::new(),
                seed_text: String::new(),
                attached: Vec::new(),
                width: 1024,
                height: 1024,
                steps: 1,
                guidance: 1.0,
                frames: 1,
                fps: 24,
                audio: false,
                use_turbo_lora: false,
                max_tokens: 2048,
                temperature: 0.7,
                reasoning_effort: "low",
                context_tokens: 32_768,
                speculate: true,
                preload_ple: true,
                text_engine_synced: false,
                synced_model_id: String::new(),
            },
        }
    }

    /// Applies defaults from a newly selected model without wiping the user's
    /// prompt, negative prompt, seed, or compatible attachments.
    pub fn sync_from_model(&mut self, model: &ServedModel) {
        if self.synced_model_id == model.id {
            return;
        }
        self.synced_model_id = model.id.clone();
        if let Some(d) = &model.defaults {
            if let Some(w) = d.width {
                self.width = w;
            }
            if let Some(h) = d.height {
                self.height = h;
            }
            if let Some(s) = d.steps {
                self.steps = s;
            }
            if let Some(g) = d.guidance_scale {
                self.guidance = g;
            }
            if let Some(f) = d.frames {
                self.frames = f;
            }
            if let Some(fps) = d.fps {
                self.fps = fps;
            }
            if let Some(a) = d.audio {
                self.audio = a;
            }
            self.use_turbo_lora = d.lora.is_some();
        } else {
            self.use_turbo_lora = !model.loras.is_empty();
        }
        let max_att = model.max_attachments();
        if self.attached.len() > max_att {
            self.attached.truncate(max_att);
        }
    }

    pub fn parsed_seed(&self) -> Option<u64> {
        let t = self.seed_text.trim();
        if t.is_empty() {
            None
        } else {
            t.parse::<u64>().ok()
        }
    }

    pub fn apply_quality(&mut self, preset: QualityPreset) {
        self.steps = preset.steps;
        self.guidance = preset.guidance;
        self.use_turbo_lora = preset.use_turbo_lora;
    }

    pub fn toggle_turbo_lora(&mut self, kind: ModelKind) {
        self.use_turbo_lora = !self.use_turbo_lora;
        match (kind, self.use_turbo_lora) {
            (ModelKind::Image, true) => {
                if self.steps > 8 {
                    self.steps = 4;
                }
                if self.guidance > 1.5 {
                    self.guidance = 1.0;
                }
            }
            (ModelKind::Image, false) => {
                if self.steps <= 8 {
                    self.steps = 20;
                }
                if self.guidance <= 1.5 {
                    self.guidance = 3.5;
                }
            }
            (ModelKind::Video, true) => {
                if self.steps > 8 {
                    self.steps = 8;
                }
                if self.guidance > 1.5 {
                    self.guidance = 1.0;
                }
            }
            (ModelKind::Video, false) => {
                if self.steps <= 8 {
                    self.steps = 12;
                }
                if self.guidance <= 1.5 {
                    self.guidance = 3.5;
                }
            }
            _ => {}
        }
    }

    pub fn compact_summary(&self, kind: ModelKind, has_audio_cap: bool) -> String {
        match kind {
            ModelKind::Image => {
                let mode = if self.use_turbo_lora { "Turbo" } else { "CFG" };
                format!(
                    "{}x{}  {}s  {} {:.1}",
                    self.width, self.height, self.steps, mode, self.guidance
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
        }
    }

    pub fn attachment_validation_error(&self, model: Option<&ServedModel>) -> Option<String> {
        let model = model?;
        if self.attached.is_empty() {
            return None;
        }
        let max = model.max_attachments();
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
        if model.kind == Some(ModelKind::Video)
            && !model.has_capability(ModelCapability::ImageToVideo)
        {
            return Some(format!("{} does not support image-to-video", model.id));
        }
        None
    }
}
