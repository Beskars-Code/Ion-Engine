//! `ion`: probe the GPU, plan a model onto it, and (as milestones land) serve,
//! benchmark, and verify it.

mod client;
mod commands;
mod report;
use server::ReasoningEffort;
mod server;
mod session;
mod tui;

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use ion_engine::MeshSampling;
use ion_engine::media::StageSampling;

#[derive(Parser)]
#[command(
    name = "ion",
    version,
    about = "Rust + CUDA inference engine for text, images, video and 3D meshes"
)]
struct Cli {
    /// CUDA device ordinal.
    #[arg(long, global = true, default_value_t = 0)]
    device: usize,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Probe the GPU and print its capabilities and roofline ceiling.
    Info,
    /// Serve text, image, video and 3D models over HTTP/SSE.
    Serve {
        /// Checkpoint directory, models root (for example `Z:/models`), or HuggingFace id.
        #[arg(required_unless_present_any = ["models_dir", "extra_models"])]
        model: Option<String>,
        /// Directory scanned for text, image, video and 3D checkpoints.
        #[arg(long)]
        models_dir: Option<String>,
        /// Additional checkpoint paths to register alongside `<model>` or `--models-dir`.
        #[arg(long = "model")]
        extra_models: Vec<String>,
        /// Optional initial active model id when serving multiple models.
        #[arg(long)]
        active: Option<String>,
        /// Defer loading any model into VRAM until the first request arrives.
        #[arg(long)]
        lazy: bool,
        #[arg(long, default_value = "127.0.0.1:8080")]
        listen: SocketAddr,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    /// Generate or edit an image against `ion serve`.
    Image {
        /// Base URL of the running `ion serve` instance.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional target image model id (defaults to active model on server).
        #[arg(long)]
        model: Option<String>,
        /// Text prompt describing the image or edit.
        #[arg(long)]
        prompt: String,
        /// Optional negative prompt (used when `--guidance-scale > 1.0`).
        #[arg(long)]
        negative_prompt: Option<String>,
        /// Optional input image file(s) for editing (repeatable).
        #[arg(long = "input-image")]
        input_images: Vec<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        guidance_scale: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Named LoRA (for example `turbo-4step`, `none`) or safetensors path.
        #[arg(long)]
        lora: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        lora_strength: f32,
        /// Output PNG path.
        #[arg(long, short = 'o', default_value = "ion-image.png")]
        out: PathBuf,
    },
    /// Generate a video (+ optional stereo audio) against `ion serve`.
    Video {
        /// Base URL of the running `ion serve` instance.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional target video model id (defaults to active model on server).
        #[arg(long)]
        model: Option<String>,
        /// Text prompt describing the scene, motion, and sound.
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        negative_prompt: Option<String>,
        /// Optional first-frame image for image-to-video (FL2VA).
        #[arg(long)]
        first_frame: Option<PathBuf>,
        /// Optional last-frame image for first+last-frame video (FL2VA).
        #[arg(long)]
        last_frame: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long)]
        frames: Option<u32>,
        #[arg(long)]
        fps: Option<u32>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long)]
        guidance_scale: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Disable stereo audio generation.
        #[arg(long)]
        no_audio: bool,
        #[arg(long)]
        lora: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        lora_strength: f32,
        /// Output video path (`.avi` or `.mp4` when `ffmpeg` is installed).
        #[arg(long, short = 'o', default_value = "ion-video.avi")]
        out: PathBuf,
    },
    /// Generate a 3D mesh (GLB) from a prompt or images against `ion serve`.
    Mesh {
        /// Base URL of the running `ion serve` instance.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional target mesh model id (defaults to active model on server).
        #[arg(long)]
        model: Option<String>,
        /// Text prompt describing the object.
        #[arg(long, default_value = "")]
        prompt: String,
        /// Use a photo or cut-out of the object instead of the prompt. Repeat for up to four views.
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        #[arg(long)]
        seed: Option<u64>,
        /// Edge length of the baked textures: 1024, 2048 or 4096.
        #[arg(long)]
        texture_size: Option<u32>,
        /// Triangle budget of the mesh.
        #[arg(long)]
        faces: Option<u32>,
        #[arg(long)]
        structure_steps: Option<u32>,
        #[arg(long)]
        shape_steps: Option<u32>,
        #[arg(long)]
        texture_steps: Option<u32>,
        #[arg(long)]
        structure_guidance: Option<f64>,
        #[arg(long)]
        shape_guidance: Option<f64>,
        #[arg(long)]
        texture_guidance: Option<f64>,
        /// Output GLB path.
        #[arg(long, short = 'o', default_value = "ion-mesh.glb")]
        out: PathBuf,
    },
    /// Launch the Zed GPUI desktop studio (auto-starts a local lazy `ion serve` if needed).
    Ui {
        /// Base URL of a running or auto-started `ion serve` instance.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional models root directory for auto-starting a local lazy server.
        #[arg(long)]
        models_dir: Option<String>,
        /// Optional initial model id to preload on auto-start (omitted = lazy 0-VRAM start).
        #[arg(long)]
        active: Option<String>,
        /// Connect only to an existing server at `--url`; never spawn a local server.
        #[arg(long)]
        no_autostart: bool,
    },
    /// Start an interactive terminal chat UI (with live telemetry) connected to `ion serve`.
    Chat {
        /// Base URL of the running `ion serve` instance.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional one-shot prompt (streams reply to stdout and prints telemetry to stderr).
        #[arg(long)]
        prompt: Option<String>,
        /// Optional system prompt prepended to the conversation.
        #[arg(long)]
        system: Option<String>,
        /// Maximum generated tokens per reply.
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,
        /// Sampling temperature (`0.0` for greedy decoding).
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        /// Select the Qwen4 reasoning prompt for this conversation.
        #[arg(long, value_enum)]
        reasoning_effort: Option<ReasoningEffort>,
    },
    /// Run autonomous chat benchmarks against `ion serve`, or offline roofline benchmarks on `<model>`.
    Bench {
        /// Optional checkpoint for offline GPU roofline benchmarking; omit to benchmark a running `ion serve`.
        model: Option<String>,
        /// Base URL of the running `ion serve` instance (used when `<model>` is omitted).
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Max concurrent chat requests in the server burst benchmark.
        #[arg(long, default_value_t = 4)]
        concurrency: u32,
        /// Benchmark five independent single-stream prompts using chat sampling.
        #[arg(long, conflicts_with_all = ["model", "concurrency"])]
        representative: bool,
        /// Measure single-stream decode throughput on all 164 HumanEval prompts, greedy with reasoning off.
        #[arg(long, conflicts_with_all = ["model", "representative", "concurrency", "reasoning_effort", "prompt_tokens", "RuntimeArgs", "device"])]
        human_eval: bool,
        /// Ask for only the implementation statements inside each HumanEval function.
        #[arg(long, requires = "human_eval")]
        body_only: bool,
        /// Qwen4 reasoning effort for the representative chat prompts.
        #[arg(long, value_enum, requires = "representative")]
        reasoning_effort: Option<ReasoningEffort>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: u32,
        /// Output token cap per request (512 for HumanEval).
        #[arg(
            long,
            default_value_t = 128,
            default_value_if("human_eval", "true", "512")
        )]
        gen_tokens: u32,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    /// Compare layer activations and logits with a PyTorch reference dump.
    Verify {
        model: String,
        /// Directory of tensors dumped from the PyTorch reference (see docs/architecture.md).
        #[arg(long)]
        reference: PathBuf,
        /// Max allowed absolute error per tensor (BF16 default 5e-2, ~3 ULPs at |x|=2).
        #[arg(long, default_value_t = 5e-2)]
        tolerance: f32,
        /// Optional cap on routed experts kept in VRAM (the rest offload to pinned host RAM).
        #[arg(long)]
        max_vram_experts: Option<u64>,
        /// Optional speculative draft depth to verify token-identical greedy output (M5).
        #[arg(long)]
        speculate: Option<u32>,
    },
}

/// Sizing the planner reserves caches for.
#[derive(Args, Clone)]
struct RuntimeArgs {
    /// Most sequences decoding at once.
    #[arg(long, default_value_t = 1)]
    max_batch: u32,
    /// Context tokens reserved per sequence.
    #[arg(long, default_value_t = 32_768)]
    context: u64,
    /// Optional cap on VRAM used by the planner, in MiB.
    #[arg(long)]
    vram_budget_mib: Option<u64>,
    /// Optional cap on routed experts kept in VRAM (the rest offload to pinned host RAM).
    #[arg(long)]
    max_vram_experts: Option<u64>,
    /// Read the model's PLE tables into the OS page cache at startup.
    #[arg(long)]
    preload_ple: bool,
    /// Draft tokens per step. DFlash2 defaults to seven (its maximum). Zero disables speculation.
    #[arg(long)]
    speculate: Option<u32>,
    /// DFlash2 or auxiliary language model checkpoint for speculative decoding.
    #[arg(long)]
    draft_model: Option<String>,
    /// Sample DFlash2 proposals from its 16-candidate selector at request temperature.
    /// The default uses point proposals. Greedy requests always use point proposals.
    #[arg(long, requires = "draft_model")]
    dflash_stochastic_proposals: bool,
    /// Opt-in adaptive MoE router threshold (`0.0` = exact stock top-8; e.g. `0.08` drops tail
    /// experts below `0.08 * top1_prob` beyond top-4 to reduce expert weight bandwidth).
    #[arg(long, default_value_t = 0.0)]
    router_threshold: f32,
    /// Opt-in speculative ratio-to-mode acceptance threshold (`0.0` = 100% lossless exact;
    /// e.g. `0.25` accepts tree draft children with `p_target(draft) >= 0.25 * p_target(target)`).
    #[arg(long, default_value_t = 0.0)]
    spec_accept_threshold: f32,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Info => commands::info(cli.device),
        Command::Serve {
            model,
            models_dir,
            extra_models,
            active,
            lazy,
            listen,
            runtime,
        } => {
            let mut specs = Vec::new();
            if let Some(m) = model {
                specs.push(m);
            }
            if let Some(d) = models_dir {
                specs.push(d);
            }
            specs.extend(extra_models);
            commands::serve(&specs, active.as_deref(), cli.device, runtime, listen, lazy)
        }
        Command::Image {
            url,
            model,
            prompt,
            negative_prompt,
            input_images,
            width,
            height,
            steps,
            guidance_scale,
            seed,
            lora,
            lora_strength,
            out,
        } => commands::run_image(commands::ImageCliArgs {
            url,
            model,
            prompt,
            negative_prompt,
            input_images,
            width,
            height,
            steps,
            guidance_scale,
            seed,
            lora,
            lora_strength,
            out,
        }),
        Command::Video {
            url,
            model,
            prompt,
            negative_prompt,
            first_frame,
            last_frame,
            width,
            height,
            frames,
            fps,
            steps,
            guidance_scale,
            seed,
            no_audio,
            lora,
            lora_strength,
            out,
        } => commands::run_video(commands::VideoCliArgs {
            url,
            model,
            prompt,
            negative_prompt,
            first_frame,
            last_frame,
            width,
            height,
            frames,
            fps,
            steps,
            guidance_scale,
            seed,
            audio: if no_audio { Some(false) } else { None },
            lora,
            lora_strength,
            out,
        }),
        Command::Mesh {
            url,
            model,
            prompt,
            images,
            seed,
            texture_size,
            faces,
            structure_steps,
            shape_steps,
            texture_steps,
            structure_guidance,
            shape_guidance,
            texture_guidance,
            out,
        } => commands::run_mesh(commands::MeshCliArgs {
            url,
            model,
            prompt,
            images,
            seed,
            texture_size,
            faces,
            sampler: MeshSampling {
                structure: StageSampling {
                    steps: structure_steps,
                    guidance: structure_guidance,
                },
                shape: StageSampling {
                    steps: shape_steps,
                    guidance: shape_guidance,
                },
                texture: StageSampling {
                    steps: texture_steps,
                    guidance: texture_guidance,
                },
            },
            out,
        }),
        Command::Ui {
            url,
            models_dir,
            active,
            no_autostart,
        } => commands::run_ui(
            &url,
            models_dir.as_deref(),
            active.as_deref(),
            no_autostart,
        ),
        Command::Chat {
            url,
            prompt,
            system,
            max_tokens,
            temperature,
            reasoning_effort,
        } => commands::chat(
            url,
            prompt,
            system,
            max_tokens,
            temperature,
            reasoning_effort,
        ),
        Command::Bench {
            model,
            url,
            concurrency,
            representative,
            human_eval,
            body_only,
            reasoning_effort,
            prompt_tokens,
            gen_tokens,
            runtime,
        } => match model {
            Some(spec) => commands::bench(&spec, cli.device, runtime, prompt_tokens, gen_tokens),
            None => {
                use client::bench_suite::PromptSuite;
                let suite = if human_eval {
                    Some(PromptSuite::HumanEval { body_only })
                } else if representative {
                    Some(PromptSuite::Representative(reasoning_effort))
                } else {
                    None
                };
                commands::bench_server(&url, gen_tokens, concurrency, suite)
            }
        },
        Command::Verify {
            model,
            reference,
            tolerance,
            max_vram_experts,
            speculate,
        } => commands::verify(
            &model,
            cli.device,
            &reference,
            tolerance,
            max_vram_experts,
            speculate,
        ),
    }
}
