//! Blocking HTTP/1.1 + SSE client run on background threads for `ion-ui`.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::MeshSampling;
use ion_model::{MediaDefaults, ModelCapability, ModelKind};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::telemetry::TelemetrySnapshot;

/// Generation requests may hold the socket for minutes between bytes.
const GENERATION_READ_TIMEOUT: Duration = Duration::from_secs(600);
/// A telemetry poll that takes longer than this counts as a dropped link.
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

/// The media job the server is running right now.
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

/// Engine status from `GET /v1/status`. Counters are zero unless a text model is resident.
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
    base_url: String,
    host: String,
    addr: String,
}

impl StudioClient {
    pub fn new(base_url: &str) -> anyhow::Result<Self> {
        let trimmed = base_url.trim_end_matches('/').to_owned();
        let stripped = trimmed
            .strip_prefix("http://")
            .ok_or_else(|| anyhow!("only http:// URLs are supported (got `{trimmed}`)"))?;
        let host = stripped.split('/').next().unwrap_or(stripped).to_owned();
        let addr = if host.contains(':') {
            host.clone()
        } else {
            format!("{host}:80")
        };
        Ok(Self {
            base_url: trimmed,
            host,
            addr,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn list_models(&self) -> anyhow::Result<Vec<ServedModel>> {
        let val = self.get_json("/v1/models")?;
        let data = val
            .get("data")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        Ok(serde_json::from_value(data)?)
    }

    pub fn status(&self) -> anyhow::Result<ServedStatus> {
        let val = self.get_json("/v1/status")?;
        Ok(serde_json::from_value(val)?)
    }

    /// Hardware, engine, per-model and request telemetry in one read-only call.
    pub fn telemetry(&self) -> anyhow::Result<TelemetrySnapshot> {
        let val = self.get_json_within("/v1/telemetry", TELEMETRY_READ_TIMEOUT)?;
        Ok(serde_json::from_value(val)?)
    }

    pub fn select_model(&self, model_id: &str) -> anyhow::Result<ServedStatus> {
        let val = self.post_json("/v1/models/select", &json!({ "model": model_id }))?;
        Ok(serde_json::from_value(val)?)
    }

    pub fn unload_model(&self) -> anyhow::Result<ServedStatus> {
        let val = self.post_json("/v1/models/unload", &json!({}))?;
        Ok(serde_json::from_value(val)?)
    }

    pub fn stream_chat<F>(
        &self,
        model_id: &str,
        messages: &[(String, String)],
        max_tokens: u32,
        temperature: f32,
        cancel: &AtomicBool,
        mut on_delta: F,
    ) -> anyhow::Result<ChatStreamResult>
    where
        F: FnMut(&str),
    {
        let payload_msgs: Vec<Value> = messages
            .iter()
            .map(|(role, content)| json!({ "role": role, "content": content }))
            .collect();
        let body = json!({
            "model": model_id,
            "messages": payload_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": true
        });
        let bytes = serde_json::to_vec(&body)?;
        let mut stream = TcpStream::connect(&self.addr)
            .with_context(|| format!("connect to {}", self.base_url))?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            bytes.len()
        );
        stream.write_all(req.as_bytes())?;
        stream.write_all(&bytes)?;

        let mut reader = BufReader::new(stream);
        let status = read_http_headers_cancellable(&mut reader, cancel)?;
        if status >= 400 {
            let err_body = read_remaining_cancellable(&mut reader, cancel)?;
            if let Ok(val) = serde_json::from_slice::<Value>(&err_body)
                && let Some(msg) = val["error"]["message"].as_str()
            {
                bail!("{msg}");
            }
            bail!("HTTP {status} from /v1/chat/completions");
        }

        let mut reply = String::new();
        let mut completion_tokens = 0u32;
        let mut line = String::new();
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!("generation cancelled");
            }
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
            let Some(data) = line.trim().strip_prefix("data:") else {
                continue;
            };
            let trimmed = data.trim();
            if trimmed == "[DONE]" {
                break;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(err_msg) = val["error"]["message"].as_str() {
                bail!("{err_msg}");
            }
            if let Some(piece) = val["choices"][0]["delta"]["content"].as_str()
                && !piece.is_empty()
            {
                reply.push_str(piece);
                on_delta(piece);
            }
            if let Some(toks) = val["usage"]["completion_tokens"].as_u64() {
                completion_tokens = toks as u32;
            }
        }
        Ok(ChatStreamResult {
            reply,
            completion_tokens,
        })
    }

    pub fn run_image_job<F, J>(
        &self,
        params: &ImageJobParams,
        mut on_job_id: J,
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
        let accepted = self.post_json(endpoint, &body)?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id: {accepted}"))?;
        on_job_id(job_id.to_owned());
        self.stream_media_job(job_id, on_progress)
    }

    pub fn run_video_job<F, J>(
        &self,
        params: &VideoJobParams,
        mut on_job_id: J,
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
        let accepted = self.post_json("/v1/videos/generations", &body)?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id: {accepted}"))?;
        on_job_id(job_id.to_owned());
        self.stream_media_job(job_id, on_progress)
    }

    pub fn run_mesh_job<F, J>(
        &self,
        params: &MeshJobParams,
        mut on_job_id: J,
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
        let accepted = self.post_json("/v1/meshes/generations", &body)?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id: {accepted}"))?;
        on_job_id(job_id.to_owned());
        let mut job = self.stream_media_job(job_id, on_progress)?;
        job.glb_bytes = Some(self.download_artifact(&job.artifact_url)?);
        Ok(job)
    }

    pub fn cancel_job(&self, job_id: &str) -> anyhow::Result<()> {
        let _ = self.post_json(&format!("/v1/jobs/{job_id}/cancel"), &json!({}))?;
        Ok(())
    }

    pub fn download_artifact(&self, path: &str) -> anyhow::Result<Vec<u8>> {
        let mut stream = self.connect()?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            self.host
        );
        stream.write_all(req.as_bytes())?;
        let (status, payload) = read_response(stream)?;
        if status >= 400 {
            bail!("HTTP {status} fetching {path}");
        }
        Ok(payload)
    }

    fn stream_media_job<F>(
        &self,
        job_id: &str,
        mut on_progress: F,
    ) -> anyhow::Result<CompletedMediaJob>
    where
        F: FnMut(JobProgressUpdate),
    {
        let mut stream = TcpStream::connect(&self.addr)
            .with_context(|| format!("connect to {}", self.base_url))?;
        let req = format!(
            "GET /v1/jobs/{job_id}/events HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n",
            self.host
        );
        stream.write_all(req.as_bytes())?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
        }
        while {
            line.clear();
            reader.read_line(&mut line)? > 0
        } {
            let Some(data) = line.trim().strip_prefix("data:") else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<Value>(data.trim()) else {
                continue;
            };
            if let Some(p) = val.get("progress").and_then(|v| v.as_object()) {
                let preview_png = p
                    .get("preview_b64")
                    .and_then(|v| v.as_str())
                    .and_then(|s| BASE64.decode(s).ok());
                on_progress(JobProgressUpdate {
                    stage: p.get("stage").and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                    step: p.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    total_steps: p.get("total_steps").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    vram_mib: p.get("vram_used_mib").and_then(|v| v.as_u64()).unwrap_or(0),
                    vram_total_mib: p.get("vram_total_mib").and_then(|v| v.as_u64()).unwrap_or(0),
                    elapsed_ms: p.get("elapsed_ms").and_then(|v| v.as_u64()).unwrap_or(0),
                    message: p
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_owned(),
                    preview_png,
                });
            }
            match val["status"].as_str() {
                Some("completed") => {
                    let frames = val["frames"].as_u64().unwrap_or(1) as u32;
                    let artifact_url = val["artifact_url"].as_str().unwrap_or("").to_owned();
                    let audio_url = val["audio_artifact_url"].as_str().map(str::to_owned);
                    let preview_png = val["preview_artifact_url"]
                        .as_str()
                        .and_then(|u| self.download_artifact(u).ok());
                    let avi_bytes = if frames > 1 && !artifact_url.is_empty() {
                        self.download_artifact(&artifact_url).ok()
                    } else {
                        None
                    };
                    let wav_bytes = audio_url
                        .as_deref()
                        .and_then(|u| self.download_artifact(u).ok());
                    return Ok(CompletedMediaJob {
                        job_id: job_id.to_owned(),
                        model_id: val["model_id"].as_str().unwrap_or("").to_owned(),
                        artifact_id: val["artifact_id"].as_str().unwrap_or("").to_owned(),
                        artifact_url,
                        audio_url,
                        preview_png,
                        avi_bytes,
                        wav_bytes,
                        glb_bytes: None,
                        width: val["width"].as_u64().unwrap_or(0) as u32,
                        height: val["height"].as_u64().unwrap_or(0) as u32,
                        frames,
                        fps: val["fps"].as_u64().unwrap_or(24) as u32,
                        vertex_count: val["vertex_count"].as_u64().unwrap_or(0) as u32,
                        face_count: val["face_count"].as_u64().unwrap_or(0) as u32,
                        seed: val["seed"].as_u64(),
                        elapsed_ms: val["elapsed_ms"].as_u64().unwrap_or(0),
                    });
                }
                Some("failed") | Some("cancelled") => {
                    bail!(
                        "{}",
                        val["error"].as_str().unwrap_or("generation stopped")
                    );
                }
                _ => {}
            }
        }
        bail!("SSE stream ended before job completed")
    }

    fn connect(&self) -> anyhow::Result<TcpStream> {
        self.connect_within(GENERATION_READ_TIMEOUT)
    }

    fn connect_within(&self, read_timeout: Duration) -> anyhow::Result<TcpStream> {
        let stream = TcpStream::connect(&self.addr)
            .with_context(|| format!("connect to {}", self.base_url))?;
        let _ = stream.set_read_timeout(Some(read_timeout));
        Ok(stream)
    }

    fn get_json(&self, path: &str) -> anyhow::Result<Value> {
        self.get_json_within(path, GENERATION_READ_TIMEOUT)
    }

    fn get_json_within(&self, path: &str, read_timeout: Duration) -> anyhow::Result<Value> {
        let mut stream = self.connect_within(read_timeout)?;
        let req = format!(
            "GET {path} HTTP/1.1
Host: {}
Connection: close

",
            self.host
        );
        stream.write_all(req.as_bytes())?;
        let (status, payload) = read_response(stream)?;
        if status == 404 {
            bail!("this server has no {path} (update `ion serve`)");
        }
        let val: Value = serde_json::from_slice(&payload)?;
        if status >= 400 {
            bail!(
                "{}",
                val["error"]["message"].as_str().unwrap_or(&val.to_string())
            );
        }
        Ok(val)
    }

    fn post_json(&self, path: &str, body: &Value) -> anyhow::Result<Value> {
        let mut stream = self.connect()?;
        let bytes = serde_json::to_vec(body)?;
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            bytes.len()
        );
        stream.write_all(req.as_bytes())?;
        stream.write_all(&bytes)?;
        let (status, payload) = read_response(stream)?;
        let val: Value = serde_json::from_slice(&payload)?;
        if status >= 400 {
            bail!(
                "{}",
                val["error"]["message"].as_str().unwrap_or(&val.to_string())
            );
        }
        Ok(val)
    }
}

fn read_http_headers_cancellable(
    reader: &mut BufReader<TcpStream>,
    cancel: &AtomicBool,
) -> anyhow::Result<u16> {
    let mut status = 200u16;
    let mut first_line = true;
    let mut line = String::new();
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("generation cancelled");
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if first_line {
                    status = line
                        .split_whitespace()
                        .nth(1)
                        .and_then(|s| s.parse::<u16>().ok())
                        .unwrap_or(500);
                    first_line = false;
                }
                if line == "\r\n" || line == "\n" {
                    break;
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(status)
}

fn read_remaining_cancellable(
    reader: &mut BufReader<TcpStream>,
    cancel: &AtomicBool,
) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("generation cancelled");
        }
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(out)
}

fn read_response(mut stream: TcpStream) -> anyhow::Result<(u16, Vec<u8>)> {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow!("malformed HTTP response"))?;
    let headers = std::str::from_utf8(&raw[..split])?;
    let status = headers
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    let body = &raw[split + 4..];
    if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        Ok((status, decode_chunked(body)?))
    } else {
        Ok((status, body.to_vec()))
    }
}

fn decode_chunked(mut src: &[u8]) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(pos) = src.windows(2).position(|w| w == b"\r\n") {
        let hex = std::str::from_utf8(&src[..pos])?.trim();
        let len = usize::from_str_radix(hex.split(';').next().unwrap_or("0"), 16)?;
        src = &src[pos + 2..];
        if len == 0 {
            break;
        }
        if src.len() < len {
            bail!("truncated chunked body");
        }
        out.extend_from_slice(&src[..len]);
        src = &src[(len + 2).min(src.len())..];
    }
    Ok(out)
}
