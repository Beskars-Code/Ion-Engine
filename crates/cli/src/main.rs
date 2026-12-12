mod client;
mod commands;
mod report;
use server::{ReasoningEffort, ReasoningFormat};
mod server;
mod session;
mod tui;

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use ion_engine::media::StageSampling;
use ion_engine::{MeshSampling, SamplingParams};

#[derive(Parser)]
#[command(
    name = "ion",
    version,
    about = "Rust + CUDA inference engine for text, images, video and 3D meshes"
)]
struct Cli {
    #[arg(long, global = true, default_value_t = 0, help = "CUDA device ordinal")]
    device: usize,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Probe the GPU and print its capabilities and roofline ceiling")]
    Info,
    #[command(about = "Serve one or more text, image, video, and 3D models over HTTP/SSE")]
    Serve {
        #[arg(required_unless_present_any = ["models_dir", "extra_models"], help = "Checkpoint directory, models root (for example `Z:/models`), or HuggingFace id")]
        model: Option<String>,
        #[arg(
            long,
            help = "Optional models root directory scanned for text, image, video, and 3D checkpoints"
        )]
        models_dir: Option<String>,
        #[arg(
            long = "model",
            help = "Additional checkpoint paths to register alongside `<model>` or `--models-dir`"
        )]
        extra_models: Vec<String>,
        #[arg(
            long,
            help = "Optional initial active model id when serving multiple models"
        )]
        active: Option<String>,
        #[arg(
            long,
            help = "Defer loading any model into VRAM until the first request arrives"
        )]
        lazy: bool,
        #[arg(long, default_value = "127.0.0.1:8080")]
        listen: SocketAddr,
        #[arg(long, value_enum, default_value = "inline")]
        reasoning_format: ReasoningFormat,
        #[arg(
            long,
            help = "Directory for persisted prompt state (default: the platform cache directory under ion/prefix)"
        )]
        prefix_cache_dir: Option<PathBuf>,
        #[arg(
            long,
            conflicts_with = "prefix_cache_dir",
            help = "Keep prompt state in memory only"
        )]
        no_prefix_cache: bool,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    #[command(about = "Generate or edit an image against `ion serve`")]
    Image {
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080",
            help = "Base URL of the running `ion serve` instance"
        )]
        url: String,
        #[arg(
            long,
            help = "Optional target image model id (defaults to active model on server)"
        )]
        model: Option<String>,
        #[arg(long, help = "Text prompt describing the image or edit")]
        prompt: String,
        #[arg(
            long,
            help = "Optional negative prompt (used when `--guidance-scale > 1.0`)"
        )]
        negative_prompt: Option<String>,
        #[arg(
            long = "input-image",
            help = "Optional input image file(s) for editing (repeatable)"
        )]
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
        #[arg(
            long,
            help = "Named LoRA (for example `turbo-4step`, `none`) or safetensors path"
        )]
        lora: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        lora_strength: f32,
        #[arg(
            long,
            short = 'o',
            default_value = "ion-image.png",
            help = "Output PNG path"
        )]
        out: PathBuf,
    },
    #[command(about = "Generate a video (+ optional stereo audio) against `ion serve`")]
    Video {
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080",
            help = "Base URL of the running `ion serve` instance"
        )]
        url: String,
        #[arg(
            long,
            help = "Optional target video model id (defaults to active model on server)"
        )]
        model: Option<String>,
        #[arg(long, help = "Text prompt describing the scene, motion, and sound")]
        prompt: String,
        #[arg(long)]
        negative_prompt: Option<String>,
        #[arg(long, help = "Optional first-frame image for image-to-video (FL2VA)")]
        first_frame: Option<PathBuf>,
        #[arg(
            long,
            help = "Optional last-frame image for first+last-frame video (FL2VA)"
        )]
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
        #[arg(long, help = "Disable stereo audio generation")]
        no_audio: bool,
        #[arg(long)]
        lora: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        lora_strength: f32,
        #[arg(
            long,
            short = 'o',
            default_value = "ion-video.avi",
            help = "Output video path (`.avi` or `.mp4` when `ffmpeg` is installed)"
        )]
        out: PathBuf,
    },
    #[command(about = "Generate a 3D mesh (GLB) from a prompt or images against `ion serve`")]
    Mesh {
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080",
            help = "Base URL of the running `ion serve` instance"
        )]
        url: String,
        #[arg(
            long,
            help = "Optional target mesh model id (defaults to the active mesh model on the server)"
        )]
        model: Option<String>,
        #[arg(long, default_value = "", help = "Text prompt describing the object")]
        prompt: String,
        #[arg(
            long = "image",
            help = "Use a photo or cut-out of the object instead of the prompt. Repeat for up to four views"
        )]
        images: Vec<PathBuf>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, help = "Edge length of the baked textures: 1024, 2048 or 4096")]
        texture_size: Option<u32>,
        #[arg(long, help = "Triangle budget of the mesh")]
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
        #[arg(long, short = 'o', default_value = "ion-mesh.glb", help = "Output GLB path")]
        out: PathBuf,
    },
    #[command(
        about = "Launch the Zed GPUI desktop studio (auto-starts a local lazy `ion serve` if needed)"
    )]
    Ui {
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080",
            help = "Base URL of a running or auto-started `ion serve` instance"
        )]
        url: String,
        #[arg(
            long,
            help = "Optional models root directory for auto-starting a local lazy server"
        )]
        models_dir: Option<String>,
        #[arg(
            long,
            help = "Optional initial model id to preload on auto-start (omitted = lazy 0-VRAM start)"
        )]
        active: Option<String>,
        #[arg(
            long,
            help = "Connect only to an existing server at `--url`; never spawn a local server"
        )]
        no_autostart: bool,
    },
    #[command(
        about = "Start an interactive terminal chat UI (with live telemetry) connected to `ion serve`"
    )]
    Chat {
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080",
            help = "Base URL of the running `ion serve` instance"
        )]
        url: String,
        #[arg(
            long,
            help = "Optional one-shot prompt (streams reply to stdout and prints telemetry to stderr)"
        )]
        prompt: Option<String>,
        #[arg(long, help = "Optional system prompt prepended to the conversation")]
        system: Option<String>,
        #[arg(
            long,
            default_value_t = 512,
            help = "Maximum generated tokens per reply"
        )]
        max_tokens: u32,
        #[arg(
            long,
            default_value_t = 0.7,
            help = "Sampling temperature (`0.0` for greedy decoding)"
        )]
        temperature: f32,
        #[arg(
            long,
            value_enum,
            help = "Select the Qwen4 reasoning prompt for this conversation"
        )]
        reasoning_effort: Option<ReasoningEffort>,
    },
    #[command(
        about = "Run autonomous chat benchmarks against `ion serve`, or offline roofline benchmarks on `<model>`"
    )]
    Bench {
        #[arg(
            help = "Optional checkpoint for offline GPU roofline benchmarking; omit to benchmark a running `ion serve`"
        )]
        model: Option<String>,
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080",
            help = "Base URL of the running `ion serve` instance (used when `<model>` is omitted)"
        )]
        url: String,
        #[arg(
            long,
            default_value_t = 4,
            help = "Max concurrent chat requests in the server burst benchmark"
        )]
        concurrency: u32,
        #[arg(long, conflicts_with_all = ["model", "concurrency"], help = "Benchmark five independent single-stream prompts using chat sampling")]
        representative: bool,
        #[arg(long, conflicts_with_all = ["model", "representative", "concurrency", "reasoning_effort", "prompt_tokens", "RuntimeArgs", "device"], help = "Measure single-stream decode throughput on all 164 HumanEval prompts, greedy with reasoning off")]
        human_eval: bool,
        #[arg(
            long,
            requires = "human_eval",
            help = "Ask for only the implementation statements inside each HumanEval function"
        )]
        body_only: bool,
        #[arg(
            long,
            value_enum,
            requires = "representative",
            help = "Qwen4 reasoning effort for the representative chat prompts"
        )]
        reasoning_effort: Option<ReasoningEffort>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: u32,
        #[arg(
            help = "Output token cap per request (512 for HumanEval)",
            long,
            default_value_t = 128,
            default_value_if("human_eval", "true", "512")
        )]
        gen_tokens: u32,
        #[arg(
            long,
            requires = "model",
            help = "Offline sampling temperature (0 = greedy)"
        )]
        temperature: Option<f32>,
        #[arg(
            long,
            requires = "model",
            help = "Offline nucleus sampling cutoff (default 1)"
        )]
        top_p: Option<f32>,
        #[arg(
            long,
            requires = "model",
            help = "Offline top-k sampling cutoff (0 = uncapped)"
        )]
        top_k: Option<u32>,
        #[arg(long, requires = "model", help = "Offline sampling seed")]
        seed: Option<u64>,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    #[command(about = "Compare layer activations and logits with a PyTorch reference dump")]
    Verify {
        model: String,
        #[arg(
            long,
            help = "Directory of tensors dumped from the PyTorch reference (see docs/architecture.md)"
        )]
        reference: PathBuf,
        #[arg(
            long,
            default_value_t = 5e-2,
            help = "Max allowed absolute error per tensor (BF16 default 5e-2, ~3 ULPs at |x|=2)"
        )]
        tolerance: f32,
        #[arg(
            long,
            help = "Optional cap on routed experts kept in VRAM (the rest offload to pinned host RAM)"
        )]
        max_vram_experts: Option<u64>,
        #[arg(
            long,
            help = "Optional speculative draft depth to verify token-identical greedy output (M5)"
        )]
        speculate: Option<u32>,
    },
}

#[derive(Args, Clone)]
#[command(about = "Sizing the planner reserves caches for")]
struct RuntimeArgs {
    #[arg(skip)]
    prefix_cache_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 1, help = "Most sequences decoding at once")]
    max_batch: u32,
    #[arg(
        long,
        default_value_t = 32_768,
        help = "Context tokens reserved per sequence"
    )]
    context: u64,
    #[arg(long, help = "Optional cap on VRAM used by the planner, in MiB")]
    vram_budget_mib: Option<u64>,
    #[arg(
        long,
        help = "Optional cap on routed experts kept in VRAM (the rest offload to pinned host RAM)"
    )]
    max_vram_experts: Option<u64>,
    #[arg(
        long,
        help = "Read the model's PLE tables into the OS page cache at startup"
    )]
    preload_ple: bool,
    #[arg(
        long,
        help = "Draft tokens per step. DFlash2 defaults to seven (its maximum). Zero disables speculation"
    )]
    speculate: Option<u32>,
    #[arg(
        long,
        help = "DFlash2 or auxiliary language model checkpoint for speculative decoding"
    )]
    draft_model: Option<String>,
    #[arg(
        long,
        requires = "draft_model",
        help = "Sample DFlash2 proposals from its 16-candidate selector at request temperature. The default uses point proposals. Greedy requests always use point proposals"
    )]
    dflash_stochastic_proposals: bool,
    #[arg(
        long,
        default_value_t = 0.0,
        help = "Opt-in adaptive MoE router threshold (`0.0` = exact stock top-8; e.g. `0.08` drops tail experts below `0.08 * top1_prob` beyond top-4 to reduce expert weight bandwidth)"
    )]
    router_threshold: f32,
    #[arg(
        long,
        default_value_t = 0.0,
        help = "Opt-in speculative ratio-to-mode acceptance threshold (`0.0` = 100% lossless exact; e.g. `0.25` accepts tree draft children with `p_target(draft) >= 0.25 * p_target(target)`)"
    )]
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
            reasoning_format,
            prefix_cache_dir,
            no_prefix_cache,
            mut runtime,
        } => {
            let mut specs = Vec::new();
            if let Some(m) = model {
                specs.push(m);
            }
            if let Some(d) = models_dir {
                specs.push(d);
            }
            specs.extend(extra_models);
            if !no_prefix_cache {
                runtime.prefix_cache_dir = Some(prefix_cache_dir.unwrap_or_else(|| {
                    ion_kernels::autotune::AutotuneCache::cache_dir().with_file_name("prefix")
                }));
            }
            commands::serve(
                &specs,
                active.as_deref(),
                cli.device,
                runtime,
                listen,
                lazy,
                reasoning_format,
            )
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
        } => commands::run_ui(&url, models_dir.as_deref(), active.as_deref(), no_autostart),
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
            temperature,
            top_p,
            top_k,
            seed,
            runtime,
        } => match model {
            Some(spec) => {
                let sampling = if temperature.is_none()
                    && top_p.is_none()
                    && top_k.is_none()
                    && seed.is_none()
                {
                    SamplingParams::greedy()
                } else {
                    SamplingParams {
                        temperature: temperature.unwrap_or(0.0),
                        top_p: top_p.unwrap_or(1.0),
                        top_k: top_k.unwrap_or(0),
                        seed,
                        logit_options: None,
                    }
                };
                commands::bench(
                    &spec,
                    cli.device,
                    runtime,
                    prompt_tokens,
                    gen_tokens,
                    sampling,
                )
            }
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
