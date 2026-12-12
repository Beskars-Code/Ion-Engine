//! CLI commands driving image, video, mesh, and GPUI studio workflows against `ion serve`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, anyhow, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::MeshSampling;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

pub struct ImageCliArgs {
    pub url: String,
    pub model: Option<String>,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub input_images: Vec<PathBuf>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub guidance_scale: Option<f32>,
    pub seed: Option<u64>,
    pub lora: Option<String>,
    pub lora_strength: f32,
    pub out: PathBuf,
}

pub struct VideoCliArgs {
    pub url: String,
    pub model: Option<String>,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub first_frame: Option<PathBuf>,
    pub last_frame: Option<PathBuf>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frames: Option<u32>,
    pub fps: Option<u32>,
    pub steps: Option<u32>,
    pub guidance_scale: Option<f32>,
    pub seed: Option<u64>,
    pub audio: Option<bool>,
    pub lora: Option<String>,
    pub lora_strength: f32,
    pub out: PathBuf,
}

pub struct MeshCliArgs {
    pub url: String,
    pub model: Option<String>,
    pub prompt: String,
    pub images: Vec<PathBuf>,
    pub seed: Option<u64>,
    pub texture_size: Option<u32>,
    pub faces: Option<u32>,
    pub sampler: MeshSampling,
    pub out: PathBuf,
}

pub fn run_image(args: ImageCliArgs) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let mut input_b64 = Vec::with_capacity(args.input_images.len());
        for p in &args.input_images {
            input_b64.push(encode_file_b64(p)?);
        }
        let endpoint = if input_b64.is_empty() {
            "/v1/images/generations"
        } else {
            "/v1/images/edits"
        };
        let payload = json!({
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "model": args.model,
            "input_images": input_b64,
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "lora": args.lora,
            "lora_strength": args.lora_strength,
            "async_job": true,
        });
        let accepted = post_json(&args.url, endpoint, &payload).await?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id in server response: {accepted}"))?;
        let done = stream_job_until_done(&args.url, job_id).await?;
        let art_url = done["artifact_url"]
            .as_str()
            .ok_or_else(|| anyhow!("job finished without artifact_url: {done}"))?;
        let bytes = get_bytes(&args.url, art_url).await?;
        write_out(&args.out, &bytes)?;
        println!(
            "saved {} ({}x{}, seed {}, {:.2}s)",
            args.out.display(),
            done["width"].as_u64().unwrap_or(0),
            done["height"].as_u64().unwrap_or(0),
            done["seed"].as_u64().unwrap_or(0),
            done["elapsed_ms"].as_u64().unwrap_or(0) as f64 / 1000.0
        );
        Ok(())
    })
}

pub fn run_video(args: VideoCliArgs) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let first_b64 = args.first_frame.as_deref().map(encode_file_b64).transpose()?;
        let last_b64 = args.last_frame.as_deref().map(encode_file_b64).transpose()?;
        let payload = json!({
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "model": args.model,
            "first_frame_b64": first_b64,
            "last_frame_b64": last_b64,
            "width": args.width,
            "height": args.height,
            "frames": args.frames,
            "fps": args.fps,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "audio": args.audio,
            "lora": args.lora,
            "lora_strength": args.lora_strength,
            "async_job": true,
        });
        let accepted = post_json(&args.url, "/v1/videos/generations", &payload).await?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id in server response: {accepted}"))?;
        let done = stream_job_until_done(&args.url, job_id).await?;
        let art_url = done["artifact_url"]
            .as_str()
            .ok_or_else(|| anyhow!("job finished without artifact_url: {done}"))?;
        let bytes = get_bytes(&args.url, art_url).await?;
        let wav_bytes = if let Some(audio_url) = done["audio_artifact_url"].as_str() {
            Some(get_bytes(&args.url, audio_url).await?)
        } else {
            None
        };
        let wants_mp4 = args
            .out
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"));
        if wants_mp4 {
            remux_to_mp4(&args.out, &bytes, wav_bytes.as_deref())?;
        } else {
            write_out(&args.out, &bytes)?;
            if let Some(wav) = &wav_bytes {
                let wav_path = args.out.with_extension("wav");
                write_out(&wav_path, wav)?;
                println!("saved audio {}", wav_path.display());
            }
        }
        println!(
            "saved {} ({}x{}, {} frames @ {} fps, seed {}, {:.2}s)",
            args.out.display(),
            done["width"].as_u64().unwrap_or(0),
            done["height"].as_u64().unwrap_or(0),
            done["frames"].as_u64().unwrap_or(0),
            done["fps"].as_u64().unwrap_or(24),
            done["seed"].as_u64().unwrap_or(0),
            done["elapsed_ms"].as_u64().unwrap_or(0) as f64 / 1000.0
        );
        Ok(())
    })
}

pub fn run_mesh(args: MeshCliArgs) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let mut input_b64 = Vec::with_capacity(args.images.len());
        for path in &args.images {
            input_b64.push(encode_file_b64(path)?);
        }
        let payload = json!({
            "prompt": args.prompt,
            "model": args.model,
            "input_images": input_b64,
            "seed": args.seed,
            "texture_size": args.texture_size,
            "target_faces": args.faces,
            "sampler": args.sampler,
            "async_job": true,
        });
        let accepted = post_json(&args.url, "/v1/meshes/generations", &payload).await?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id in server response: {accepted}"))?;
        let done = stream_job_until_done(&args.url, job_id).await?;
        let art_url = done["artifact_url"]
            .as_str()
            .ok_or_else(|| anyhow!("job finished without artifact_url: {done}"))?;
        let bytes = get_bytes(&args.url, art_url).await?;
        write_out(&args.out, &bytes)?;
        println!(
            "saved {} ({} vertices, {} faces, seed {}, {:.2}s)",
            args.out.display(),
            done["vertex_count"].as_u64().unwrap_or(0),
            done["face_count"].as_u64().unwrap_or(0),
            done["seed"].as_u64().unwrap_or(0),
            done["elapsed_ms"].as_u64().unwrap_or(0) as f64 / 1000.0
        );
        Ok(())
    })
}

/// Launches the sibling `ion-ui` Zed GPUI binary (auto-starting a local lazy
/// `ion serve` inside `ion-ui` when nothing is listening at `url`).
pub fn run_ui(
    url: &str,
    models_dir: Option<&str>,
    active: Option<&str>,
    no_autostart: bool,
) -> anyhow::Result<()> {
    let exe = std::env::current_exe().context("resolve current ion executable")?;
    let sibling = exe.with_file_name(if cfg!(windows) {
        "ion-ui.exe"
    } else {
        "ion-ui"
    });
    let bin = if sibling.is_file() {
        sibling
    } else {
        PathBuf::from("ion-ui")
    };
    let mut cmd = Command::new(&bin);
    cmd.args(["--url", url]);
    if let Some(dir) = models_dir {
        cmd.args(["--models-dir", dir]);
    }
    if let Some(model) = active {
        cmd.args(["--active", model]);
    }
    if no_autostart {
        cmd.arg("--no-autostart");
    }
    cmd.spawn().with_context(|| {
        format!(
            "failed to launch {} (build it with `cargo build --release -p ion-ui`)",
            bin.display()
        )
    })?;
    println!("launched Ion Studio ({url})");
    Ok(())
}

fn encode_file_b64(path: &Path) -> anyhow::Result<String> {
    let raw = fs::read(path).with_context(|| format!("read input image {}", path.display()))?;
    Ok(BASE64.encode(raw))
}

fn write_out(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

fn parse_host_port(base_url: &str) -> anyhow::Result<(String, String)> {
    let stripped = base_url
        .trim_end_matches('/')
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("only http:// URLs are supported (got `{base_url}`)"))?;
    let host = stripped.split('/').next().unwrap_or(stripped).to_owned();
    let connect = if host.contains(':') {
        host.clone()
    } else {
        format!("{host}:80")
    };
    Ok((host, connect))
}

async fn post_json(base_url: &str, path: &str, body: &Value) -> anyhow::Result<Value> {
    let (host, addr) = parse_host_port(base_url)?;
    let bytes = serde_json::to_vec(body)?;
    let mut stream = TcpStream::connect(&addr)
        .await
        .with_context(|| format!("connect to {base_url}"))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.write_all(&bytes).await?;
    let (status, payload) = read_http_response(stream).await?;
    let val: Value = serde_json::from_slice(&payload)
        .with_context(|| format!("HTTP {status}: {}", String::from_utf8_lossy(&payload)))?;
    if status >= 400 {
        bail!(
            "server error (HTTP {status}): {}",
            val["error"]["message"].as_str().unwrap_or(&val.to_string())
        );
    }
    Ok(val)
}

async fn get_bytes(base_url: &str, path: &str) -> anyhow::Result<Vec<u8>> {
    let (host, addr) = parse_host_port(base_url)?;
    let mut stream = TcpStream::connect(&addr)
        .await
        .with_context(|| format!("connect to {base_url}"))?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await?;
    let (status, payload) = read_http_response(stream).await?;
    if status >= 400 {
        bail!(
            "GET {path} failed (HTTP {status}): {}",
            String::from_utf8_lossy(&payload)
        );
    }
    Ok(payload)
}

async fn stream_job_until_done(base_url: &str, job_id: &str) -> anyhow::Result<Value> {
    let (host, addr) = parse_host_port(base_url)?;
    let mut stream = TcpStream::connect(&addr)
        .await
        .with_context(|| format!("connect to {base_url}"))?;
    let req = format!(
        "GET /v1/jobs/{job_id}/events HTTP/1.1\r\nHost: {host}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    // Skip HTTP status + headers.
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }
    while {
        line.clear();
        reader.read_line(&mut line).await? > 0
    } {
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<Value>(data.trim()) else {
            continue;
        };
        if let Some(p) = val.get("progress").and_then(|v| v.as_object()) {
            eprintln!(
                "[{:?}] {}/{} ({} MiB VRAM) {}",
                p.get("stage").and_then(|v| v.as_str()).unwrap_or(""),
                p.get("step").and_then(|v| v.as_u64()).unwrap_or(0),
                p.get("total_steps").and_then(|v| v.as_u64()).unwrap_or(0),
                p.get("vram_used_mib").and_then(|v| v.as_u64()).unwrap_or(0),
                p.get("message").and_then(|v| v.as_str()).unwrap_or(""),
            );
        }
        match val["status"].as_str() {
            Some("completed") => return Ok(val),
            Some("failed") => {
                bail!(
                    "job {job_id} failed: {}",
                    val["error"].as_str().unwrap_or("unknown error")
                )
            }
            _ => {}
        }
    }
    bail!("SSE stream ended before job {job_id} completed")
}

async fn read_http_response(mut stream: TcpStream) -> anyhow::Result<(u16, Vec<u8>)> {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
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
    let is_chunked = headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let decoded = if is_chunked {
        decode_chunked(body)?
    } else {
        body.to_vec()
    };
    Ok((status, decoded))
}

fn remux_to_mp4(out_mp4: &Path, avi_bytes: &[u8], wav_bytes: Option<&[u8]>) -> anyhow::Result<()> {
    ion_engine::media::codec::remux_avi_to_mp4(out_mp4, avi_bytes, wav_bytes)
        .map_err(|e| anyhow!("{e}"))
}

fn decode_chunked(mut src: &[u8]) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(pos) = src.windows(2).position(|w| w == b"\r\n") {
        let size_hex = std::str::from_utf8(&src[..pos])?.trim();
        let size = usize::from_str_radix(size_hex.split(';').next().unwrap_or("0"), 16)?;
        src = &src[pos + 2..];
        if size == 0 {
            break;
        }
        if src.len() < size {
            bail!("truncated chunked HTTP body");
        }
        out.extend_from_slice(&src[..size]);
        src = &src[(size + 2).min(src.len())..];
    }
    Ok(out)
}
