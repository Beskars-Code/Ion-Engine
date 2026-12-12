# Architecture

Ion-Engine turns a HuggingFace checkpoint and whatever NVIDIA GPU is present into a running OpenAI-compatible server. This document covers the crate boundaries, the extension seams, how Qwen4-35B-A3B runs, how state is cached, how memory is placed on discrete versus unified machines, and how correctness is proven.

## Crates and dependencies

```
ui  --> (HTTP/SSE to ion serve, WorkflowStage/WorkflowArtifact types from engine)
cli --> engine --> model --> kernels --> hal --> CUDA Driver API, cuBLASLt
ui, engine --> mesh (CPU)
```

(`engine` also uses `hal` and `kernels` directly for device profiles and weight formats.)

| Crate | Job | Public surface | Never does |
| --- | --- | --- | --- |
| `hal` | Owns every call into the CUDA driver | `Context`, `DeviceProfile`, `MemoryBackend` + three arenas, `Stream`, `Event`, `GraphCapture`/`CudaGraph`, `Module`/`Function`, `CublasLt`, `host_memory_bytes`, `HardwareMonitor` (NVML and OS counters, every sensor optional), raw `ffi` | Know about models or kernels |
| `kernels` | Custom CUDA code and linear-layer dispatch | `LinearBackend`, `MediaLinearRunner`, `WeightFormat`, `backend_for`, embedded fatbins, `KernelOps`, autotune schema | Decide placement or batching |
| `model` | What a checkpoint is | `Model::open`, `ModelManifest`, `discover_models`, `WeightIndex`, `SafetensorsFile`, `Architecture`, `LoraAdapter`, `QuantScheme` | Touch the GPU |
| `mesh` | CPU mesh work for 3D models; one private nearest-point index (`nearest`) serves both cleanup and bake | `Mesh`, `Asset` (one vertex set, shared `PbrTextures`, faces grouped into `Part`s that each carry an `AlphaMode` and sidedness), `voxel::VoxelField`, `dual_grid::extract`, `blocks::occupancy_blocks`, `clean::clean`, `simplify::simplify`, `bake::bake(mesh, surface, attributes, options)` returning the asset with an opaque and a translucent part and a `BakeReport` of fallbacks and face counts, `glb::write` and `glb::read` (one primitive and material per part), `render::RenderMesh::render(camera, shading, quality, width, height)` | Touch the GPU or know a model |
| `engine` | How the model runs here | `HardwarePlanner`, `ExecutionPlan`, `DecodeStrategy`, `Scheduler`, `HybridCacheManager`, `MediaFamily`, `MediaPipeline`, `FlowMatchEulerScheduler`, `ModelRegistry`, `ResidencyManager`, `WorkflowGraph` | Parse HTTP or draw UI |
| `cli` | The `ion` binary | `info`, `serve` (multi-model selector), `chat` (TUI), `image`, `video`, `mesh`, `ui`, `bench`, `verify` | Contain engine logic |
| `ui` | The `ion-ui` GPUI desktop studio | Chat, Image, Video and 3D views with a shared composer, media history and hardware gauges. The Monitor reads hardware charts, model residency, engine internals and request history from one `TelemetryStore`. | Load GPU weights directly, or measure hardware itself |

### The CUDA boundary (`hal`)

- **No runtime API, no wrapper crates.** The Driver API is declared by hand in `hal/src/ffi/driver.rs` with the exported ABI names (`cuMemAlloc_v2`, `cuStreamBeginCapture_v2`). On Windows it binds to `nvcuda.dll` with `raw-dylib`, so no import library or toolkit install is needed to probe a GPU. On Linux it links `libcuda`, which ships with the driver.
- **cuBLASLt** is declared in `hal/src/ffi/cublaslt.rs` and compiled only when `build.rs` finds the toolkit library (`cfg(ion_cublaslt)`).
- **Kernels load as modules.** `kernels/build.rs` produces fatbins; `Module::load` hands them to `cuModuleLoadData`, which also JIT-compiles the embedded PTX on GPUs newer than the build targets. NVRTC joins later for autotuned variants (M2).
- **RAII everywhere.** Every handle (context, stream, event, graph, module, arena) is an owned value whose `Drop` releases it.

## Extension seams

Each area that will grow has a named seam and one real or pending implementation behind it. Adding a variant is one new type plus one registration line, with no caller edited.

| Seam | Registration point | Implemented | Planned variants |
| --- | --- | --- | --- |
| `hal::MemoryBackend` | planner composes backends per `MemoryKind` | `DiscreteVramArena`, `TieredHostOffload`, `UnifiedCoherentArena` | per-GPU arenas for tensor parallelism |
| `kernels::linear::LinearBackend` | `backend_for(WeightFormat)` | `Bf16CublasLt`, `Fp8Blockwise`, `Nvfp4Gemv`, `Int4Awq` | MXFP4, FP6 |
| `model::Architecture` | `arch::REGISTRY` keyed by `config.json` `architectures[0]` | `Qwen4Moe` (`Qwen4MoeForConditionalGeneration`, `Qwen4ForConditionalGeneration`, `Qwen4MoeForCausalLM`) | Qwen3, Qwen3.5, Llama |
| `model::state::HybridLayerState` | `ModelConfig::state_layout` maps each `MixerSpec` | `PagedKv`, `Recurrent` | sliding-window KV, other linear-attention states |
| `engine::DecodeStrategy` | `strategy_for(&ExecutionPlan)` / `strategy_for_with_draft` | `StandardGraphDecode`, `SpeculativeMtpDecode` | tree-beam speculative verification |
| `engine::speculative::DraftSource` | composed in `SpeculativeMtpDecode` | `MtpDraftSource`, `NgramDraftSource`, `SmallDraftModelSource`, `HybridDraftSource` | Eagle heads |
| `engine::Scheduler`, `engine::HybridCacheManager` | engine construction | `ContinuousScheduler`, `PagedHybridCache` | multi-node prefix routing |
| `model::ModelManifest` | `discover_models` (`ion_pipeline.json`, `model_index.json`, `config.json`) | `QwenImage21` (FP8 DiT + RGBA VAE + Qwen3-VL-8B INT8 ConvRot), `MiniMaxH3` (NVFP4+SVDQuant DiT + ViT3D Video VAE + BigVGAN Audio VAE + Qwen3-VL-32B NVFP4-AWQ), `Qwen4Moe` | FLUX.2, Wan2.2, LTX-Video |
| `model::LoraAdapter` | `LoraAdapter::open` + runtime `LoraBranch` | `Qwen-Image-2.1` rank-64 4-step Turbo, `MiniMax-H3` rank-128 4-step Turbo | ControlNet, IP-Adapter |
| `engine::MediaFamily`, `MediaPipeline`, `NoiseScheduler` | `MEDIA_FAMILIES` (`factory.rs`) + `ResidencyManager` | `QwenImage21Pipeline`, `MiniMaxH3Pipeline`, `Flux2KleinPipeline`, `Blip3dPipeline`, `FlowMatchEulerScheduler` | Wan2.2, DPM-Solver++ |
| `engine::WorkflowGraph`, `WorkflowStage`, `WorkflowArtifact` | shared typed workflow contract (`ion-engine` <-> `ion-ui`) | Phase-1 linear session (`ion-ui`) | Phase-2 ComfyUI-style visual node canvas |

Pending implementations return a typed `Pending { milestone }` error instead of fake output, so `ion` reports exactly what is missing.

## Media generation pipelines

Multi-component media checkpoints live in `<models-root>/<family>/<variant>/` with an `ion_pipeline.json` manifest discovered alongside text checkpoints by `discover_models`. `ion serve` manages a `ModelRegistry`. When switching between text, image, video and mesh models, `ResidencyManager` releases the current model and synchronizes CUDA before allocating the next one.

### Images and video

Inside each media pipeline, stages execute sequentially on one 16 GB RTX 5080 so peak VRAM never stacks across components:

1. **Multimodal prompt and vision encoding (`Qwen3VlEncoder`).** Shared parameterized encoder for both `Qwen3-VL-8B` (36 layers, INT8 tensorwise with 256-point regular Hadamard ConvRot) and `Qwen3-VL-32B` (50 layers, NVFP4-AWQ with `pre_quant_scale`). Streams one transformer layer at a time into GPU VRAM after running the 27-layer BF16 ViT + DeepStack `[8, 16, 24]`.
2. **Condition image VAE encode (when input images are supplied).** Encodes editing inputs through `AutoencoderKLQwenImage21` (native RGBA, 16x spatial) or first/last keyframes through `MiniMaxH3VideoVAE`'s causal 3D CNN encoder (`Kind::cond` tokens).
3. **DiT denoising + runtime LoRA.**
   - `Qwen-Image-2.1`: 32 single-stream blocks in per-tensor FP8 (~7.12 GB resident in VRAM), shared `modulation.1`, zero-centered `txt_in.text_norm`, 3-axis `[16, 56, 56]` RoPE, block-causal prefix KV cache (`extract` on step 0, `cached` on steps 1..N), and runtime rank-64 4-step Turbo LoRA mapped onto fused `img_mlp.gate_up`.
   - `MiniMax-H3` FL2VA: 50 joint video+audio+text DiT blocks streamed layer-by-layer in native NVFP4 + Rank-32 BF16 SVDQuant + SmoothQuant, 2 BF16 `token_refiner` blocks, compressed `adaln_t_table [1025, 8]`, dual video (`shift=12.0`) and audio (`shift=3.0`) FlowMatch schedules, and runtime rank-128 4-step Turbo LoRA.
4. **Media decode.** `AutoencoderKLQwenImage21` outputs RGBA8 PNG; `MiniMaxH3VideoVAE` decodes via a spatially tiled (256 px, 64 px overlap) and temporally chunked (5-latent / 17-frame) 36-layer `ViT3DDecoder` while `MiniMaxH3AudioVAE` synthesizes 32 kHz stereo PCM audio via BigVGAN + SnakeBeta.

### BLIP-3D

`POST /v1/meshes/generations` accepts a `prompt` or one to four base64-encoded `input_images` of the same object. BiRefNet removes the background from views without transparency. Views take precedence over text. The optional `seed`, `target_faces` (10,000 to 1,000,000, default 200,000) and `texture_size` (1024, 2048 or 4096, default 2048) control the result. By default, the server returns a job ID. Stream `/v1/jobs/{id}/events` for progress, then download the GLB from the completed job's `artifact_url`. Set `async_job` to `false` to wait for the job in the original request.

The native [BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) pipeline encodes text with Qwen3-VL-2B. For image input, DINOv3 encodes cropped views and Qwen3-VL encodes the full frames. Ion loads the structure, shape and texture flows and their decoders in sequence. The structure decoder supplies a coarse preview and the occupied cells for both later stages. The texture decoder follows the shape decoder's subdivisions so the material samples align with the surface.

`ion-mesh` extracts and cleans the surface, simplifies it toward the requested face count and bakes color, metallic and roughness textures. It writes a binary glTF asset (`model/gltf-binary`). Studio reads the same GLB for its CPU renderer and saves the original artifact on export.

## Qwen4-35B-A3B forward pass

### Layer layout

```
layer:  0    1    2    3    4    5    6    7   ...  36   37   38   39
mixer:  GDN  GDN  GDN  QSA  GDN  GDN  GDN  QSA ...  GDN  GDN  GDN  QSA
ffn:    MoE  MoE  MoE  MoE  ...                                    MoE
extra:            PLE
```

`Qwen4MoeConfig::is_attention_layer` uses `layer_types` when the config lists it and falls back to every fourth layer (`full_attention_interval = 4`).

### One decode step (batch of B sequences, one new token each)

1. **Embed.** Gather one row per sequence from the 248,320 x 2048 table (host-resident on discrete GPUs; one 4 KB row per token).
2. **HyperConnections in.** The residual stream is 4 branches of width 2048. Each layer reads a learned mix of the branches through a rank-256 bottleneck and writes its output back with learned gates. This replaces the plain `x + f(x)` residual and is fused with RMSNorm (see [kernels.md](kernels.md)).
3. **Mixer.**
   - *Gated DeltaNet layers:* project to Q, K (16 heads x 128), V (32 heads x 128), the output gate, and per-head decay `a` and write strength `b`. Run a width-4 causal depthwise convolution over Q/K/V using the cached last 3 inputs. Update each V head's state matrix with the gated delta rule:

     ```
     S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
     o_t = S_t q_t
     ```

     `S` is 128 x 128 per head, so cost and memory are constant in context length. Each pair of V heads shares one QK head.
   - *QSA layers:* the indexer (4 query heads, 1 shared key head, dim 128) scores every cached 4-token block, keeps the top 512 blocks (2,048 tokens), then full GQA attention (16 Q heads, 2 KV heads, head dim 256, RoPE on the first 64 dims) runs over those tokens only. Decode uses split-K FlashDecoding across the selected blocks.
4. **PLE (layer 2 only).** Hash the recent n-gram context to 16 row ids, gather those rows from the 10M-row table, and add the projected result into the residual. The rows are staged on host and copied during layers 0 and 1, so the gather is off the critical path.
5. **MoE.** Router logits over 256 experts, softmax top-8, renormalize. Run the 8 selected experts (gate/up 2048 -> 2 x 512, SwiGLU, down 512 -> 2048) and the shared expert, then sum weighted outputs. Decode is a grouped GEMV keyed by expert id.
6. **HyperConnections out**, next layer.
7. **Head.** Final RMSNorm, LM head (2048 -> 248,320), sampling on GPU (temperature, top-k, top-p).
8. **MTP (M5).** The MTP head consumes the final hidden state plus the sampled token's embedding and drafts the next tokens; the main model verifies them in one batched pass.

Projection layouts (fused `in_proj_qkvz`, gated Q in QSA) follow Qwen3-Next and are confirmed per layer by `ion verify` against the reference implementation before any optimization.

## Hybrid state and caching

`ModelConfig::state_layout()` derives a `HybridLayerState` per layer from its mixer, so the cache manager never special-cases an architecture.

| State | Layers | Size | Grows with context |
| --- | --- | --- | --- |
| `Recurrent` | 30 GDN | 32 heads x 128 x 128 FP32 = 2.1 MB, plus conv tail (8,192 channels x 3) | No |
| `PagedKv` | 10 QSA | per token: 2 KV heads x 256 x (K + V) + 128 indexer key = 1,152 elements | Yes |

Per sequence: 63 MB recurrent state, plus KV at 648 bytes per token per layer in NVFP4 (1,296 in FP8). At 32K context that is 0.21 GB (NVFP4) for all 10 QSA layers; at 1M it is 6.8 GB.

### Paged hybrid prefix cache (M4)

- **Shared physical GPU KV pool.** QSA KV and indexer caches live in one `PagedKvPool` indexed by 64-token physical pages. Each sequence slot holds a small GPU `kv_block_table` mapping logical page `pos >> 6` to a physical page ID; QSA append, indexer scoring, sparse attention, and FlashDecoding kernels index through `map_kv_slot(block_table, pos)`. Pages are refcounted and shared copy-on-write across sequences matching a verified token prefix with zero KV duplication or DtoD copies.
- **Recurrent snapshots.** A DeltaNet state folds the whole history into one matrix, so it cannot be split at arbitrary tokens. Prefix snapshots store only GDN recurrent matrices, conv tails, and PLE dilated conv tails at chunk boundaries (zero QSA KV duplication). A prefix hit reuses the shared physical KV pages plus restores the recurrent snapshot; the remainder of the prompt is prefilled from there.
- **Eviction** is LRU over prefix nodes, weighing a snapshot (63 MB) against the pages it unlocks.

This is the `HybridCacheManager` contract in `engine/src/cache.rs`.

### Client-server CLI workflow (`ion serve`, `ion chat`, `ion bench`)

- **`ion serve <model>`** hosts OpenAI-compatible `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE with final `usage` and non-streaming JSON), `GET /health`, and `GET /v1/status` (live `ServerStatusSnapshot`: active batch, KV pool free/total pages, prefix cache hits and tokens saved, VRAM and pinned host RAM, tiered expert cache hit rate/promotions/PCIe traffic, and MTP speculative acceptance). `GET /v1/telemetry` adds what one model's engine cannot know: the machine (`hal::HardwareMonitor`: GPU utilization, VRAM, temperature, power and fan through NVML loaded at runtime, host CPU and RAM, the server's own CPU and RSS), every catalog model's state, VRAM, load time and last throughput, the last 50 requests from any client, and token counters that keep growing across model switches. A sensor that cannot be read is `null`, and a missing NVML only removes the `gpu` object; telemetry never fails a request.
- **`ion chat`** connects to a running `ion serve` instance (`--url`, default `http://127.0.0.1:8080`) and opens a `ratatui` terminal UI with the live telemetry panel always visible by default, streaming responses, `Esc` cancellation, and slash commands (`/bench`, `/reset`, `/system`, `/temp`, `/max-tokens`, `/quit`), plus `--prompt` one-shot streaming mode.
- **`ion bench`** runs an autonomous chat benchmark loop (`cold-short`, `prefix-cold`, `prefix-warm`, `multi-turn-3x`, and concurrent burst `c<=N`) against a running `ion serve` instance when `<model>` is omitted, or runs the direct offline GPU roofline benchmark when `<model>` is provided.

## Memory placement

The `HardwarePlanner` reads `DeviceProfile`, `ModelConfig`, the checkpoint's `WeightInventory` (bytes per `WeightClass`, summed from safetensors headers), and host RAM, then emits an `ExecutionPlan`. `ion serve` and `ion bench` print it.

### RTX 5080: capacity-bound (16 GB discrete)

| Data | Pool | Size (NVFP4 recipe) | Rationale |
| --- | --- | --- | --- |
| Mixers, norms, routers, shared expert, HyperConnections | VRAM | ~1.6 GB | read every token |
| LM head | VRAM | 0.51 GB | read every token |
| KV pages, recurrent state | VRAM | 0.27 GB at 32K, batch 1 | read every token |
| Activations, cuBLASLt workspace | VRAM | 1.5 GiB reserve | |
| Hot routed experts | VRAM | ~12 GB of 18.1 GB | expert cache |
| Cold routed experts | pinned host RAM, mapped | remainder | promoted on demand |
| Token embedding | pinned host RAM | 0.51 GB | one row per token |
| PLE table | `mmap` of the checkpoint | 20.5 GB | 16 rows per token |
| MTP head | not loaded until M5 | ~1.1 GB | competes with expert cache |

**Tiered expert cache.** VRAM holds fixed-size expert slots managed by frequency with LRU tie-breaking. Router logits are known before the expert GEMVs, so misses are fetched on a dedicated copy stream while the shared expert runs. A miss either copies the 1.77 MB expert into a slot (about 35 us at 50 GB/s) or, when the slot pool is thrashing, runs the GEMV directly against mapped host memory. Which wins is measured per machine in M3. Batch-1 PCIe cost per token is `320 x miss_rate x 1.77 MB`.

**PLE gather.** The CPU hashes n-grams, gathers 16 rows from the memory-mapped table into a pinned ring buffer, and an async copy lands them before layer 2 runs. Bandwidth is negligible (32 KB per token in FP8); the cost is latency, hidden behind layers 0 and 1.

### DGX Spark / GB10: bandwidth-bound (128 GB unified)

`DeviceProfile` reports `MemoryKind::UnifiedCoherent` (from `CU_DEVICE_ATTRIBUTE_INTEGRATED`) and the planner places every class in `UnifiedCoherentArena`: ~42 GB in the NVFP4 recipe or ~58 GB in FP8, plus up to 6.8 GB of 1M-token KV. Loading is a host write into the coherent pool with no PCIe copy, and the PLE gather becomes a GPU-side index into the same memory.

With ~273 GB/s and ~2.7 GB read per token, batch-1 decode tops out near 100 tok/s. Compute is mostly idle, so M5 spends it on speculation: the MTP head drafts k tokens and one verification pass reads the weights once for up to k + 1 tokens.

### Other NVIDIA GPUs

The same planner covers Ampere (BF16 or INT4 AWQ weights, BF16 KV), Ada and Hopper (FP8 weights and KV), and Blackwell (NVFP4). Formats a GPU cannot run are rejected by `WeightFormat::runs_on`. New targets compile through `ION_CUDA_ARCHS`, and the autotune cache is keyed per device so one machine's tuning never leaks to another.

## Correctness: the `verify` workflow

Fast kernels are worthless if the logits are wrong, so every milestone gates on golden logits.

1. **Reference dump (Python, dev-only).** A script runs the HuggingFace PyTorch implementation on a fixed prompt and writes a dump directory:
   - `meta.json`: model id and revision, prompt token ids, dtype, seed
   - `activations.safetensors`: `embed`, `layers.{i}.mixer_out`, `layers.{i}.output`, `final_norm`, `logits`
2. **Tiny synthetic Qwen4 (M0).** The same script can build a 4-layer Qwen4 config (hidden 64, 8 experts, small PLE) with seeded random weights and save it as a normal checkpoint. Every code path (both mixers, MoE, HyperConnections, PLE, LM head) runs in seconds, so bring-up never waits on 35B of weights.
3. **`ion verify <model> --reference <dump>`** loads the checkpoint, runs the same prompt, and compares each dumped tensor with `SafetensorsFile` on both sides. It reports max absolute error and cosine similarity per layer and stops at the first layer outside tolerance, which localizes a bug to one kernel.
4. **Tolerances** scale with format: BF16 compares tightly against an FP32 reference; FP8 and NVFP4 compare against the same quantized reference and also report top-1 agreement and KL divergence of the final distribution over a held-out prompt set.

`ion verify` runs before and after every kernel change in M2 and M3, so speedups are only accepted with matching logits.
