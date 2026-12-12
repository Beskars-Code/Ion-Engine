use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_client::Client;
use ion_engine::MeshSampling;
use ion_model::{MediaDefaults, ModelCapability, ModelKind};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::runtime::Runtime;

use crate::telemetry::TelemetrySnapshot;

const TELEMETRY_READ_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Debug, Deserialize)]
pub struct ServedModel {
    pub id: String,
    #[serde(default)]
    pub kind: Option<ModelKind>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<ModelCapability>,
    #[serde(default)]
    pub defaults: Option<MediaDefaults>,
    #[serde(default)]
    pub loras: Vec<String>,
    #[serde(default)]
    pub active: bool,
}

impl ServedModel {
    pub fn has_capability(&self, cap: ModelCapability) -> bool {
        self.capabilities.contains(&cap)
    }

    pub fn supports_input_images(&self) -> bool {
        self.has_capability(ModelCapability::ImageEdit)
            || self.has_capability(ModelCapability::ImageToVideo)
            || self.has_capability(ModelCapability::ImageTo3d)
    }

    pub fn max_attachments(&self) -> usize {
        match self.kind {
            Some(ModelKind::Image) if self.has_capability(ModelCapability::ImageEdit) => 3,
            Some(ModelKind::Video) if self.has_capability(ModelCapability::ImageToVideo) => 4,
            Some(ModelKind::Mesh) if self.has_capability(ModelCapability::ImageTo3d) => {
                ion_engine::media::mesh::MAX_MESH_VIEWS
            }
            _ => 0,
        }
    }

    pub fn default_lora(&self) -> Option<String> {
        self.defaults
            .as_ref()
            .and_then(|d| d.lora.clone())
            .or_else(|| self.loras.first().cloned())
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ActiveJob {
    pub job_id: String,
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub step: u32,
    #[serde(default)]
    pub total_steps: u32,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServedStatus {
    pub model_id: String,
    pub model_kind: Option<ModelKind>,
    pub capabilities: Vec<ModelCapability>,
    pub active_job: Option<ActiveJob>,
    pub architecture: String,
    pub weight_format: String,
    pub device_name: String,
    pub device_sm: String,
    pub max_context: u64,
    pub max_batch: u64,
    pub speculation_depth: u32,
    pub dflash_planned_device_bytes: u64,
    pub preload_ple: bool,
    pub total_experts: u64,
    pub resident_experts: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub host_pinned_bytes: u64,
    pub requests_total: u64,
    pub active_requests: u64,
    pub active_batch_size: u64,
    pub prompt_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub prefix_cache_hits_total: u64,
    pub prefix_cache_tokens_saved_total: u64,
    pub total_kv_blocks: u64,
    pub free_kv_blocks: u64,
    pub last_ttft_ms: f64,
    pub last_decode_tok_s: f64,
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_promotions: u64,
    pub expert_zero_copy_fallbacks: u64,
    pub expert_pcie_bytes: u64,
    pub spec_steps: u64,
    pub spec_drafted_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_emitted_tokens: u64,
}

#[derive(Clone, Debug)]
pub struct JobProgressUpdate {
    pub stage: String,
    pub step: u32,
    pub total_steps: u32,
    pub vram_mib: u64,
    pub vram_total_mib: u64,
    pub elapsed_ms: u64,
    pub message: String,
    pub preview_png: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct CompletedMediaJob {
    pub job_id: String,
    pub model_id: String,
    pub artifact_id: String,
    pub artifact_url: String,
    pub audio_url: Option<String>,
    pub preview_png: Option<Vec<u8>>,
    pub avi_bytes: Option<Vec<u8>>,
    pub wav_bytes: Option<Vec<u8>>,
    pub glb_bytes: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub vertex_count: u32,
    pub face_count: u32,
    pub seed: Option<u64>,
    pub elapsed_ms: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TextRuntimeConfig {
    pub context: Option<u64>,
    pub speculate: Option<bool>,
    pub preload_ple: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct ChatStreamResult {
    pub reply: String,
    pub completion_tokens: u32,
}

#[derive(Clone, Debug)]
pub struct ImageJobParams {
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub input_pngs: Vec<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u64>,
    pub lora: Option<String>,
}

#[derive(Clone, Debug)]
pub struct VideoJobParams {
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub first_frame: Option<Vec<u8>>,
    pub last_frame: Option<Vec<u8>>,
    pub reference_frames: Vec<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub guidance: f32,
    pub audio: bool,
    pub seed: Option<u64>,
    pub lora: Option<String>,
}

#[derive(Clone, Debug)]
pub struct MeshJobParams {
    pub model_id: String,
    pub prompt: String,
    pub input_pngs: Vec<Vec<u8>>,
    pub seed: Option<u64>,
    pub texture_size: u32,
    pub target_faces: u32,
    pub sampler: MeshSampling,
}

#[derive(Clone, Debug)]
pub struct StudioClient {
    http: Client,
    runtime: Arc<Runtime>,
}

impl StudioClient {
    pub fn new(base_url: &str) -> anyhow::Result<Self> {
        Ok(Self {
            http: Client::new(base_url)?,
            runtime: Arc::new(
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .enable_all()
                    .build()?,
            ),
        })
    }

    pub fn base_url(&self) -> &str {
        self.http.base_url()
    }

    pub fn list_models(&self) -> anyhow::Result<Vec<ServedModel>> {
        #[derive(Deserialize)]
        struct Catalog {
            data: Vec<ServedModel>,
        }

        let catalog: Catalog = self
            .runtime
            .block_on(self.http.request_json("/v1/models", None))?;
        Ok(catalog.data)
    }

    pub fn status(&self) -> anyhow::Result<ServedStatus> {
        self.runtime
            .block_on(self.http.request_json("/v1/status", None))
    }

    pub fn telemetry(&self) -> anyhow::Result<TelemetrySnapshot> {
        self.runtime.block_on(async {
            tokio::time::timeout(
                TELEMETRY_READ_TIMEOUT,
                self.http.request_json("/v1/telemetry", None),
            )
            .await
            .context("timed out reading ion serve telemetry")?
        })
    }

    pub fn select_model(
        &self,
        model_id: &str,
        runtime: Option<TextRuntimeConfig>,
    ) -> anyhow::Result<ServedStatus> {
        let mut body = json!({ "model": model_id });
        if let Some(rt) = runtime {
            if let Some(ctx) = rt.context {
                body["context"] = json!(ctx);
            }
            if let Some(spec) = rt.speculate {
                body["speculate"] = json!(spec);
            }
            if let Some(ple) = rt.preload_ple {
                body["preload_ple"] = json!(ple);
            }
        }
        self.runtime
            .block_on(self.http.request_json("/v1/models/select", Some(&body)))
    }

    pub fn unload_model(&self) -> anyhow::Result<ServedStatus> {
        self.runtime.block_on(
            self.http
                .request_json("/v1/models/unload", Some(&json!({}))),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stream_chat<F>(
        &self,
        model_id: &str,
        messages: &[(String, String)],
        max_tokens: u32,
        temperature: f32,
        reasoning_effort: Option<&str>,
        cancel: &AtomicBool,
        on_delta: F,
    ) -> anyhow::Result<ChatStreamResult>
    where
        F: FnMut(&str),
    {
        let payload_msgs: Vec<Value> = messages
            .iter()
            .map(|(role, content)| json!({ "role": role, "content": content }))
            .collect();
        let mut body = json!({
            "model": model_id,
            "messages": payload_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": true
        });
        if temperature > 0.0 {
            body["top_p"] = json!(0.95);
            body["top_k"] = json!(40);
        }
        if let Some(effort) = reasoning_effort {
            body["reasoning_effort"] = json!(effort);
        }
        self.runtime.block_on(async {
            let generation = async {
                if model_id.is_empty() {
                    body["model"] = self.http.model_for("text", None).await?.into();
                }
                let (reply, stats) = self.http.stream_chat(&body, on_delta).await?;
                Ok(ChatStreamResult {
                    reply,
                    completion_tokens: stats.completion_tokens,
                })
            };
            let cancelled = async {
                while !cancel.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                bail!("generation cancelled")
            };
            tokio::select! {
                biased;
                result = cancelled => result,
                result = generation => result,
            }
        })
    }

    pub fn run_image_job<F, J>(
        &self,
        params: &ImageJobParams,
        on_job_id: J,
        on_progress: F,
    ) -> anyhow::Result<CompletedMediaJob>
    where
        F: FnMut(JobProgressUpdate),
        J: FnMut(String),
    {
        let encoded: Vec<String> = params.input_pngs.iter().map(|b| BASE64.encode(b)).collect();
        let endpoint = if encoded.is_empty() {
            "/v1/images/generations"
        } else {
            "/v1/images/edits"
        };
        let neg = params
            .negative_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let body = json!({
            "model": params.model_id,
            "prompt": params.prompt,
            "negative_prompt": neg,
            "input_images": encoded,
            "width": params.width,
            "height": params.height,
            "steps": params.steps,
            "guidance_scale": params.guidance,
            "seed": params.seed,
            "lora": params.lora,
            "async_job": true,
        });
        let capability = (!encoded.is_empty()).then_some("image_edit");
        self.run_media_job(
            endpoint,
            ("image", capability),
            body,
            on_job_id,
            on_progress,
        )
    }

    pub fn run_video_job<F, J>(
        &self,
        params: &VideoJobParams,
        on_job_id: J,
        on_progress: F,
    ) -> anyhow::Result<CompletedMediaJob>
    where
        F: FnMut(JobProgressUpdate),
        J: FnMut(String),
    {
        let refs: Vec<String> = params
            .reference_frames
            .iter()
            .map(|b| BASE64.encode(b))
            .collect();
        let neg = params
            .negative_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let body = json!({
            "model": params.model_id,
            "prompt": params.prompt,
            "negative_prompt": neg,
            "first_frame_b64": params.first_frame.as_deref().map(|b| BASE64.encode(b)),
            "last_frame_b64": params.last_frame.as_deref().map(|b| BASE64.encode(b)),
            "reference_images_b64": refs,
            "width": params.width,
            "height": params.height,
            "frames": params.frames,
            "fps": params.fps,
            "steps": params.steps,
            "guidance_scale": params.guidance,
            "audio": params.audio,
            "seed": params.seed,
            "lora": params.lora,
            "async_job": true,
        });
        let capability = if params.last_frame.is_some() {
            Some("first_last_frame")
        } else {
            (params.first_frame.is_some() || !params.reference_frames.is_empty())
                .then_some("image_to_video")
        };
        self.run_media_job(
            "/v1/videos/generations",
            ("video", capability),
            body,
            on_job_id,
            on_progress,
        )
    }

    pub fn run_mesh_job<F, J>(
        &self,
        params: &MeshJobParams,
        on_job_id: J,
        on_progress: F,
    ) -> anyhow::Result<CompletedMediaJob>
    where
        F: FnMut(JobProgressUpdate),
        J: FnMut(String),
    {
        let encoded: Vec<String> = params.input_pngs.iter().map(|b| BASE64.encode(b)).collect();
        let body = json!({
            "model": params.model_id,
            "prompt": params.prompt,
            "input_images": encoded,
            "seed": params.seed,
            "texture_size": params.texture_size,
            "target_faces": params.target_faces,
            "sampler": params.sampler,
            "async_job": true,
        });
        let capability = if encoded.is_empty() {
            "text_to_3d"
        } else {
            "image_to_3d"
        };
        let mut job = self.run_media_job(
            "/v1/meshes/generations",
            ("mesh", Some(capability)),
            body,
            on_job_id,
            on_progress,
        )?;
        job.glb_bytes = Some(self.download_artifact(&job.artifact_url)?);
        Ok(job)
    }

    pub fn cancel_job(&self, job_id: &str) -> anyhow::Result<()> {
        self.runtime.block_on(
            self.http
                .request_json::<Value>(&format!("/v1/jobs/{job_id}/cancel"), Some(&json!({}))),
        )?;
        Ok(())
    }

    pub fn download_artifact(&self, path: &str) -> anyhow::Result<Vec<u8>> {
        self.runtime.block_on(self.http.download(path))
    }

    fn run_media_job(
        &self,
        endpoint: &str,
        (kind, capability): (&str, Option<&str>),
        mut body: Value,
        mut on_job_id: impl FnMut(String),
        mut on_progress: impl FnMut(JobProgressUpdate),
    ) -> anyhow::Result<CompletedMediaJob> {
        self.runtime.block_on(async {
            if body["model"].as_str() == Some("") {
                body["model"] = self.http.model_for(kind, capability).await?.into();
            }
            let accepted: Value = self.http.request_json(endpoint, Some(&body)).await?;
            let job_id = accepted["job_id"]
                .as_str()
                .ok_or_else(|| anyhow!("missing job_id: {accepted}"))?;
            on_job_id(job_id.to_owned());
            let value = self
                .http
                .watch_job(job_id, |progress| {
                    on_progress(JobProgressUpdate {
                        stage: progress["stage"].as_str().unwrap_or("").to_owned(),
                        step: progress["step"].as_u64().unwrap_or(0) as u32,
                        total_steps: progress["total_steps"].as_u64().unwrap_or(0) as u32,
                        vram_mib: progress["vram_used_mib"].as_u64().unwrap_or(0),
                        vram_total_mib: progress["vram_total_mib"].as_u64().unwrap_or(0),
                        elapsed_ms: progress["elapsed_ms"].as_u64().unwrap_or(0),
                        message: progress["message"].as_str().unwrap_or("").to_owned(),
                        preview_png: progress["preview_b64"]
                            .as_str()
                            .and_then(|s| BASE64.decode(s).ok()),
                    });
                })
                .await?;
            let frames = value["frames"].as_u64().unwrap_or(1) as u32;
            let artifact_url = value["artifact_url"]
                .as_str()
                .context("job finished without artifact_url")?
                .to_owned();
            let audio_url = value["audio_artifact_url"].as_str().map(str::to_owned);
            let preview_png = match value["preview_artifact_url"].as_str() {
                Some(path) => Some(self.http.download(path).await?),
                None => None,
            };
            let avi_bytes = if frames > 1 {
                Some(self.http.download(&artifact_url).await?)
            } else {
                None
            };
            let wav_bytes = match &audio_url {
                Some(path) => Some(self.http.download(path).await?),
                None => None,
            };
            Ok(CompletedMediaJob {
                job_id: job_id.to_owned(),
                model_id: value["model_id"].as_str().unwrap_or("").to_owned(),
                artifact_id: value["artifact_id"].as_str().unwrap_or("").to_owned(),
                artifact_url,
                audio_url,
                preview_png,
                avi_bytes,
                wav_bytes,
                glb_bytes: None,
                width: value["width"].as_u64().unwrap_or(0) as u32,
                height: value["height"].as_u64().unwrap_or(0) as u32,
                frames,
                fps: value["fps"].as_u64().unwrap_or(24) as u32,
                vertex_count: value["vertex_count"].as_u64().unwrap_or(0) as u32,
                face_count: value["face_count"].as_u64().unwrap_or(0) as u32,
                seed: value["seed"].as_u64(),
                elapsed_ms: value["elapsed_ms"].as_u64().unwrap_or(0),
            })
        })
    }
}
