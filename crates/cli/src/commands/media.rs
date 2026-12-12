use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, anyhow};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_client::Client;
use ion_engine::MeshSampling;
use serde_json::{Value, json};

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
        let client = Client::new(&args.url)?;
        let model = match args.model {
            Some(model) => model,
            None => {
                let capability = (!input_b64.is_empty()).then_some("image_edit");
                client.model_for("image", capability).await?
            }
        };
        let payload = json!({
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "model": model,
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
        let accepted: Value = client.request_json(endpoint, Some(&payload)).await?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id in server response: {accepted}"))?;
        let done = client.watch_job(job_id, report_progress).await?;
        let art_url = done["artifact_url"]
            .as_str()
            .ok_or_else(|| anyhow!("job finished without artifact_url: {done}"))?;
        let bytes = client.download(art_url).await?;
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
        let first_b64 = args
            .first_frame
            .as_deref()
            .map(encode_file_b64)
            .transpose()?;
        let last_b64 = args
            .last_frame
            .as_deref()
            .map(encode_file_b64)
            .transpose()?;
        let client = Client::new(&args.url)?;
        let model = match args.model {
            Some(model) => model,
            None => {
                let capability = if last_b64.is_some() {
                    Some("first_last_frame")
                } else {
                    first_b64.is_some().then_some("image_to_video")
                };
                client.model_for("video", capability).await?
            }
        };
        let payload = json!({
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "model": model,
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
        let accepted: Value = client
            .request_json("/v1/videos/generations", Some(&payload))
            .await?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id in server response: {accepted}"))?;
        let done = client.watch_job(job_id, report_progress).await?;
        let art_url = done["artifact_url"]
            .as_str()
            .ok_or_else(|| anyhow!("job finished without artifact_url: {done}"))?;
        let bytes = client.download(art_url).await?;
        let wav_bytes = if let Some(audio_url) = done["audio_artifact_url"].as_str() {
            Some(client.download(audio_url).await?)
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
        let client = Client::new(&args.url)?;
        let model = match args.model {
            Some(model) => model,
            None => {
                let capability = if input_b64.is_empty() {
                    "text_to_3d"
                } else {
                    "image_to_3d"
                };
                client.model_for("mesh", Some(capability)).await?
            }
        };
        let payload = json!({
            "prompt": args.prompt,
            "model": model,
            "input_images": input_b64,
            "seed": args.seed,
            "texture_size": args.texture_size,
            "target_faces": args.faces,
            "sampler": args.sampler,
            "async_job": true,
        });
        let accepted: Value = client
            .request_json("/v1/meshes/generations", Some(&payload))
            .await?;
        let job_id = accepted["job_id"]
            .as_str()
            .ok_or_else(|| anyhow!("missing job_id in server response: {accepted}"))?;
        let done = client.watch_job(job_id, report_progress).await?;
        let art_url = done["artifact_url"]
            .as_str()
            .ok_or_else(|| anyhow!("job finished without artifact_url: {done}"))?;
        let bytes = client.download(art_url).await?;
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

fn report_progress(progress: &Value) {
    eprintln!(
        "[{}] {}/{} ({} MiB VRAM) {}",
        progress["stage"].as_str().unwrap_or(""),
        progress["step"].as_u64().unwrap_or(0),
        progress["total_steps"].as_u64().unwrap_or(0),
        progress["vram_used_mib"].as_u64().unwrap_or(0),
        progress["message"].as_str().unwrap_or(""),
    );
}

fn remux_to_mp4(out_mp4: &Path, avi_bytes: &[u8], wav_bytes: Option<&[u8]>) -> anyhow::Result<()> {
    ion_engine::media::codec::remux_avi_to_mp4(out_mp4, avi_bytes, wav_bytes)
        .map_err(|e| anyhow!("{e}"))
}
