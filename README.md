# Ion-Engine

A local AI inference engine in Rust and CUDA for text, images, video and 3D meshes. Ion calls the CUDA Driver API and cuBLASLt through hand-written `extern "C"` bindings and compiles its own kernels with `nvcc`.

Build Ion and start one local server. The CLI, benchmarks and GPUI desktop studio (`ion ui`) share its model catalog.

```sh
cargo build --release
./target/release/ion serve --models-dir Z:/models --lazy              # discover local models
./target/release/ion ui                                               # Zed GPUI desktop studio
./target/release/ion serve Z:/models/qwen4-35b-a3b/ion-w2rco-1m --draft-model Z:/models/qwen4-35b-a3b/draft-dflash2-nvfp4 --context 524288 --max-batch 1 --preload-ple --spec-accept-threshold 0.20 --vram-budget-mib 15550
./target/release/ion chat                                             # interactive terminal UI with live telemetry
./target/release/ion image --model flux2-klein-base-9b/ion-bf16 --prompt "a red apple" -o out.png
./target/release/ion image --model qwen-image-2.1/ion-fp8 --input-image out.png --prompt "change the apple to green" -o edited.png
./target/release/ion video --model minimax-h3/ion-fl2va-nvfp4 --first-frame out.png --prompt "camera slowly orbits" -o clip.avi
./target/release/ion mesh --model blip-3d/ion-bf16 --prompt "a blue ceramic teapot" -o teapot.glb
./target/release/ion bench --representative                           # five independent mixed chat prompts
./target/release/ion bench --human-eval --body-only                   # 164 single-stream Python coding tasks
```

For Qwen4 DFlash2 decoding, Ion verifies a dynamic `M=16` beam tree in one captured CUDA Graph (`SamDraftSource` + DFlash2 proposals) with exact lossless verification by default. Optional tuning knobs default to `0.0` (exact): `--spec-accept-threshold <f32>` enables ratio-to-mode typical acceptance (for example `0.25`), `--router-threshold <f32>` enables adaptive MoE expert pruning, and `--dflash-stochastic-proposals` samples drafter proposals from its 16 candidates.

The command above targets a 16 GB RTX 5080 with a 524,288-token window (use `--vram-budget-mib 13950` on a desktop with ~2 GiB OS VRAM active for 5/10 KV layers in VRAM, or `15550` when the GPU is idle). At 524,288 tokens with 5/10 KV layers in VRAM (`13.12 GiB` GPU allocation after load-time FP8 HyperConnections and `SharedDequantGemm`), `ion-w2rco-1m` + `draft-dflash2-nvfp4` reaches **419.5 pooled / 428.3 median tok/s** on mixed sampled chat (`28.1 ms` median TTFT), **599.9 pooled / 617.4 median decode tok/s** (`438.4` E2E tok/s, **136/164 passed**, peak `760.5 tok/s`) on full WASI HumanEval-164, **9.86 ms/step** per 16-node speculative tree step (`nsys`), and **5,507 - 5,888 in_tok/s** (`347.82 - 371.91 ms` for 2,048 tokens, **13.64x** faster than prior prefill; `4,448 in_tok/s` at 18,060 tokens in 64K ctx). Ion also supports a 1,048,576-token allocation. [RTX 5080 measurements](docs/benchmarks.md#single-stream-chat-at-524288-tokens)

M0 through M5 and Stages 1 through 3 are implemented. On the RTX 5080, `compute-sanitizer` reported zero errors with the 1M window configured. DGX Spark hardware measurements are pending. [Verification](docs/benchmarks.md#1m-context-architecture-and-verification) · [Roadmap](docs/roadmap.md)

## RTX 5080 head-to-head benchmarks (Qwen4-35B-A3B)

Measured back-to-back on one 16 GB RTX 5080 (Windows WDDM, CUDA 13.5, `~2.2-2.4 GiB` desktop VRAM active). Full methodology, 1M needle checks, and profiling commands live in [docs/benchmarks.md](docs/benchmarks.md).

| Engine & Model | Context | Driver VRAM | Mixed Sampled (med / pooled) | Mixed Greedy (med / pooled) | HumanEval-20 Body (pass, med) | GSM8K / JS |
| --- | ---: | ---: | --- | --- | --- | --- |
| **Ion `qwen4-35b-a3b/ion-w2fast-1m`** (`DFlash2 M=16`, `t=0.25`) | **1,048,576** | **13.67 GiB** | **362.0 / 352.5 tok/s** | 391.9 / **363.8 tok/s** | **16/20**, **485.4 tok/s** | 11/12, 1/4 |
| **Ion `qwen4-35b-a3b/ion-w2rco-1m`** (`DFlash2 M=16`, `t=0.25`) | **1,048,576** | **14.18 GiB** | 287.3 / 296.6 tok/s (`311.7` idle) | **393.7** / 357.4 tok/s (`404.5` idle) | 15/20, 483.8 tok/s | **11/12, 3/4** |
| **Ion `qwen4-35b-a3b/ion-iq3`** (DASLab `IQ3_XXS`, `DFlash2 M=16`) | 4,096 | 15.25 GiB | 152.9 / 151.0 tok/s (`230.2` idle) | 208.1 / 188.5 tok/s | **17/20**, 269.6 tok/s (`442.9` idle) | **11/12, 3/4** |
| `llama.cpp b13104` + ISTA-DASLab `GSQ-RCO IQ2_S` (MTP) | 32,768 | 14.29 GiB | 196.7 / 185.6 tok/s | 236.5 / 210.4 tok/s | **16/20**, 231.5 tok/s | Unmeasured in original run |
| `llama.cpp b13104` + Unsloth `UD-IQ2_XS` (MTP) | 32,768 | 14.6 GiB | 174.5 / 167.0 tok/s | 225.7 / 207.9 tok/s | **16/20**, 221.2 tok/s | Unmeasured in original run |

The original DASLab 16/16 used DFlash2. For repeat runs, the two individual misses, and results from smaller native checkpoints, see the [quality and compression measurements](docs/benchmarks.md#quality-and-compression-on-rtx-5080).

## Model naming convention

Checkpoints live under `<models-root>/<model-family>/<role>-<quant>[-<tier>]`.

```text
Z:\models\
  qwen4-35b-a3b\
    ion-w2rco-1m          # 9.25 GiB routed VRAM, 1M ctx, balanced quality (11/12 GSM8K, 3/4 JS)
    ion-w2fast-1m         # 8.72 GiB routed VRAM, 1M ctx, max sampled throughput (362 tok/s)
    ion-iq3               # 11.28 GiB routed VRAM, DASLab GSQ-RCO IQ3_XXS (137/164 HE-164)
    draft-dflash2-nvfp4   # 0.39 GiB NVFP4 DFlash2 speculative drafter
  qwen-image-2.1\
    ion-fp8               # Qwen-Image-2.1 FP8 DiT + 4-step Turbo LoRA + RGBA VAE + Qwen3-VL-8B INT8 ConvRot
  minimax-h3\
    ion-fl2va-nvfp4       # MiniMax-H3 FL2VA NVFP4+SVDQuant DiT + 4-step Turbo LoRA + ViT3D Video VAE + BigVGAN Audio VAE + Qwen3-VL-32B NVFP4-AWQ
  blip-3d\
    ion-bf16              # BLIP-3D flows, Qwen3-VL-2B, DINOv3 and TRELLIS decoders
```

## Thesis: one engine, hardware-adaptive

Batch-1 decode is memory-bound: every token reads the active weights once, so the speed limit is `bandwidth / bytes_per_token`. What changes between machines is which wall you hit first.

| | RTX 5080 (current) | DGX Spark / GB10 (next) |
| --- | --- | --- |
| Memory | 16 GB GDDR7, discrete | 128 GB LPDDR5x, unified and coherent (NVLink-C2C) |
| Bandwidth | 960 GB/s (`799 GB/s` measured) | ~273 GB/s |
| SMs / arch | 84 / Blackwell `sm_120` | 48 / Blackwell `sm_121a` |
| Host link | PCIe 5.0 x16 | none needed, zero-copy |
| Binding limit | **Capacity**: experts + 1M KV exceed 16 GB | **Bandwidth**: everything fits, reads are slow |
| Strategy | All 10,240 mixed W2/W3 experts in VRAM, 1M NVFP4 KV in `PinnedHost` + `660 MiB` compressed VRAM indexer + `18.2 MiB` `QsaKvStage`, PLE `mmap` on host, `M=16` graphed DFlash2 | Whole FP8/NVFP4 model + PLE + 1M KV resident in one unified pool, speculative decoding to turn idle FP4 tensor cores into extra tokens per byte read |

Other NVIDIA GPUs (Ampere, Ada, Hopper) are supported by building with `ION_CUDA_ARCHS="86;89;90;120;121"` (the default fatbin targets Blackwell `sm_120`/`sm_121` plus `compute_121` PTX).

## Workspace and seams

```
crates/
  hal/       CUDA Driver API + cuBLASLt + NVRTC FFI, DeviceProfile, MemoryBackend, Stream/Event, CUDA Graphs
  kernels/   22 cuda/*.cu/.cuh -> fatbins (sm_120/sm_121 + sm_120a/sm_121a + compute_121 PTX), LinearBackend, MediaLinearRunner, NVRTC autotuner
  model/     HuggingFace + ComfyUI loader (zero-copy safetensors), Architecture + Diffusion/VAE/VLM/LoRA seams, ModelManifest discovery
  engine/    HardwarePlanner -> ExecutionPlan, DecodeStrategy, MediaPipeline, ResidencyManager, WorkflowGraph
  mesh/      CPU mesh extraction, cleanup, simplification, texture baking, GLB I/O and rendering
  cli/       the `ion` binary: info, serve, chat, image, video, mesh, ui, bench, verify
  ui/        the `ion-ui` GPUI desktop studio for text, image, video and 3D workflows
```

| Seam | Crate | Implemented | Next |
| --- | --- | --- | --- |
| `MemoryBackend` | hal | `DiscreteVramArena`, `TieredHostOffload`, `UnifiedCoherentArena` | multi-GPU arenas |
| `KvResidency` | engine | `Vram`, `PinnedHostWithVramIndexer` (1M + `QsaKvStage`), `Unified` | multi-node KV pools |
| `LinearBackend` | kernels | `Bf16CublasLt`, `Fp8Blockwise`, `Nvfp4Gemv`, `Int4Awq`, mixed `W2/W3 E2M1`, GGML IQ | `IQ1_S`, MXFP4, FP6 |
| `Architecture` | model | `Qwen4Moe` (`Qwen4MoeForConditionalGeneration`, `Qwen4ForConditionalGeneration`, `Qwen4MoeForCausalLM`) | Image / Video DiT, Qwen3, Llama |
| `HybridLayerState` | model | `PagedKv`, `Recurrent` | sliding-window KV |
| `DecodeStrategy` | engine | `StandardGraphDecode`, `SpeculativeMtpDecode`, `M=16` dynamic tree verify | wider multi-GPU trees |
| `DraftSource` | engine | `MtpDraftSource`, `NgramDraftSource`, `SamDraftSource`, `SmallDraftModelSource`, `HybridDraftSource` | Eagle heads |
| `RoutingPolicy` | engine | `ExactTopK`, `AdaptiveThreshold` | learned capacity routing |
| `AcceptancePolicy` | engine | `Exact`, `TypicalRatio` | per-domain schedules |
| `ModelManifest`, `LoraAdapter` | model | `ion_pipeline.json` / `model_index.json` / `config.json` discovery, `Qwen-Image-2.1` & `MiniMax-H3` Turbo LoRAs | FLUX.2, Wan2.2, ControlNet |
| `MediaFamily`, `MediaPipeline`, `NoiseScheduler` | engine | `QwenImage21Pipeline` (FP8 + RGBA VAE + Qwen3-VL-8B INT8 ConvRot), `MiniMaxH3Pipeline` (NVFP4+SVDQuant + ViT3D Video VAE + BigVGAN Audio VAE + Qwen3-VL-32B NVFP4-AWQ), `Blip3dPipeline`, `FlowMatchEulerScheduler`, `ResidencyManager` | FLUX.2, Wan2.2, DPM-Solver++ |
| `WorkflowGraph`, `WorkflowStage`, `WorkflowArtifact` | engine / ui | Linear multi-stage session in `ion-ui` (Zed GPUI) | Phase-2 visual node canvas |

## Quickstart

Requirements: Rust 1.85+, an NVIDIA driver, and a CUDA toolkit whose `nvcc --list-gpu-arch` includes `compute_120` and `compute_121` (13.x does), plus MSVC `cl.exe` (Windows) or `gcc` (Linux). Building `ion-ui` in `--release` mode on Windows also needs `fxc.exe` from the Windows 10/11 SDK on `PATH` (use `cargo build --release -p ion-cli` if you only need the server and CLI).

```sh
cargo build --release
./target/release/ion info
./target/release/ion verify target/official-qwen4-fp8 --reference target/dumps/official-qwen4-fp8 --speculate 3
./target/release/ion serve Z:/models/qwen4-35b-a3b/ion-w2rco-1m --draft-model Z:/models/qwen4-35b-a3b/draft-dflash2-nvfp4 --context 524288 --max-batch 1 --preload-ple --spec-accept-threshold 0.20 --vram-budget-mib 15550
./target/release/ion chat
```

### Generate a 3D asset with BLIP-3D

Download the [BLIP-3D weights](https://huggingface.co/weikaih/BLIP-3D) and their companion encoders and decoders once, then start Ion Studio. If a server is already running, restart it to refresh its catalog.

```sh
python scripts/download_media_models.py --only blip-3d --root Z:/models
./target/release/ion ui --models-dir Z:/models
```

In **3D**, describe one object and click **Generate**. To reconstruct an object from photos, attach one to four photos of the same object and click **Reconstruct**. The views replace the prompt. Remove the last view to return to your draft. Drag the result to rotate it, scroll to zoom, and choose **Save GLB** to export it.

With the server running, the same reconstruction is available from the CLI.

```sh
./target/release/ion mesh --model blip-3d/ion-bf16 --image front.png --image side.png --seed 0 --faces 200000 --texture-size 2048 -o object.glb
```

## Docs

- [Architecture](docs/architecture.md): crates, seams, forward pass, hybrid state, memory strategies, `verify` workflow
- [Kernels](docs/kernels.md): kernel catalog, fusion boundaries, layouts, `sm_120`/`sm_121` + PTX, autotuner
- [Benchmarks](docs/benchmarks.md): live RTX 5080 Ion vs `llama.cpp` (DASLab & Unsloth), 1M-context proof, naming convention
- [Design](docs/design.md): visual and interaction tokens shared by `ion chat` TUI and `ion-ui` GPUI studio
- [Roadmap](docs/roadmap.md): milestones and Spark targets
