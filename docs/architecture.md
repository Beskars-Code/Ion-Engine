# Architecture

```mermaid
flowchart LR
    Client["Ion Studio, CLI, or HTTP client"] --> Hub["ion serve / ServerHub"]
    Hub --> Catalog["ModelRegistry"]
    Hub --> Text["Text worker / scheduler"]
    Hub --> Media["Media worker / ResidencyManager"]
    Text --> Runtime["Qwen4 runtime"]
    Media --> Pipeline["Image, video, or mesh pipeline"]
    Pipeline --> Mesh["ion-mesh (CPU)"]
    Runtime --> CUDA["ion-kernels / ion-hal"]
    Pipeline --> CUDA
```

## Workspace

| Crate | Owns |
| --- | --- |
| `ion-hal` | Device and memory profiles, CUDA Driver API and cuBLASLt FFI, buffers, streams, events, graph capture, and hardware telemetry |
| `ion-kernels` | Embedded CUDA modules, typed operation launchers, `LinearBackend`, and media projection dispatch |
| `ion-model` | Checkpoint discovery, safetensors and weight layouts, model architecture, media component manifests, tokenizers, and LoRA metadata |
| `ion-engine` | Hardware planning, model registry, scheduling, hybrid state, text runtime, and media pipelines |
| `ion-mesh` | CPU mesh extraction, cleanup, simplification, texture baking, GLB I/O, and software rendering for 3D models |
| `ion-client` | Shared HTTP/1.1 response parsing, chunked transfer, and SSE |
| `ion-cli` | `ion` commands, the terminal chat UI, and the HTTP server |
| `ion-ui` | GPUI desktop workspace for chat, image, video, 3D, and monitoring |

`HardwarePlanner` builds an `ExecutionPlan` from the device profile, available memory, checkpoint weights, and context budget. The plan selects memory placement and execution paths. `LinearBackend` dispatches by weight format. `DecodeStrategy`, `DraftSource`, `RoutingPolicy`, and `AcceptancePolicy` own their respective text-runtime choices. Media manifests select a `MediaPipeline` through the family registry.

## Request path

1. The Axum server exposes chat/completion, image, video, and mesh endpoints. `ModelRegistry` discovers text checkpoints and media manifests. `ServerHub` resolves an explicit model ID or chooses a fallback of the requested kind. The endpoint and worker check kind and capabilities before running the job.
2. The hub gates residency changes. It releases the previous model's GPU resources before loading the next. `--lazy` defers GPU loading, and a request for a compatible model can trigger the switch.
3. A dedicated text worker owns the decoder, scheduler, and prefix cache. It batches active sequences and returns JSON or streams token deltas over SSE. Completed turns retain the token history needed for prefix reuse, including reasoning delimiters.
4. The media worker owns the resident pipeline. The hub tracks media jobs, progress, and cancellation. Blocking image and video codecs and attachment decoding run off the Tokio executor. A bounded store retains encoded artifacts as `Bytes` for download without copying their payloads on lookup.

The catalog, status, and telemetry endpoints report capabilities, residency, active work, and host and GPU readings. The monitor's hardware readings are sampled on the server, including when the client connects remotely.

### Sampling options

Both text endpoints accept `repetition_penalty` (a positive multiplier, default 1), `presence_penalty` and `frequency_penalty` (-2 to 2, default 0), `logit_bias` (a map of vocabulary token IDs to offsets from -100 to 100), and `min_p` (0 to 1).

Sampling applies the repetition penalty once per token seen in the prompt or completion. It divides nonnegative logits by the multiplier and multiplies negative logits by it. It then subtracts the presence penalty once per token seen in the completion and the frequency penalty once per occurrence in the completion. It adds the logit bias, scales by temperature, applies `top_k` followed by `top_p`, and removes tokens below `min_p` times the most likely token's probability. Greedy decoding picks the highest adjusted logit.

The target sampler applies `logit_bias` and `min_p` to every speculative verification row. Drafts stay unmodified, and verification accepts a draft token only if it matches the processed target draw.

Active history penalties use native single-token decoding and full prompt prefill. Each penalty uses the committed token history.

## Qwen4 text runtime

Qwen4-35B-A3B has 40 layers. Gated DeltaNet (GDN) layers carry FP32 recurrent state and BF16 convolution tails. Qwen sparse attention (QSA) layers carry paged K/V and a compressed key index. The model uses a four-branch HyperConnections residual stream and exact top-8 routed MoE by default. Layer 2 reads per-layer embeddings (PLE) from the checkpoint's n-gram table.

### Prefill

- Prefill works in chunks. Intermediate chunks update state and omit the final norm, LM head, and logits handoff. The final chunk produces the first token.
- `gdn_chunk.cu` hoists Q/K normalization and pairwise products. The chunked prefill kernel preserves the 16-token FP32 state update order. It uses compensated BF16 Tensor Core output projection with FP32 repair at ambiguous BF16 rounding boundaries.
- `qsa_prefill.cu` uses Tensor Cores for the large sparse prefill path. The compressed indexer ranks blocks before attention. QSA reads hot pages directly and can stage sparse data from host pages when required. Smaller and dense shapes retain their own paths.
- Large aligned dense projections can use native cuBLASLt FP4 on intermediate chunks of at least 256 tokens. The chunk that produces logits uses the BF16 projection path. Routed prefill uses single-pass TileM=16 W2/W3 expert projections when eligible, with the original route-weighted reduction order.

### DFlash2 tree decode

- DFlash2 and the suffix automaton (SAM) supply proposals for a dynamic tree. The draft ranks the full 248,320-token vocabulary. The sampled tree uses the request temperature and root/inner widths of 4/3.
- A warm single-sequence step verifies up to 16 rows in an M=16 CUDA graph. At `T > 0`, batched sampling nodes draw from the target logits inside the graph. Each draw follows a matching child or becomes the next emitted token. This preserves the target distribution in exact mode. Greedy verification runs at `T=0`.
- On the registered PLE path, read-only file-backed shards are mapped for GPU gather. Draft, PLE gather, and verification enqueue without a host wait between them. The fast path still reads back the verification result once before host-driven commit. If registration would leave less than the greater of 8 GiB and one eighth of host RAM available, or if mapping fails, Ion stages PLE on the CPU.
- Verification shares GDN Q/K normalization and computes Gram products for ancestor pairs only. Commit advances the recurrent state, convolution tails, and QSA pages along the accepted path. Alternative sampling and routing policies are explicit opt-ins.

### State and memory placement

QSA uses 64-token pages and a logical-to-physical block table. The planner puts hot KV pages in VRAM and can place colder pages in pinned host memory. The compressed key index remains GPU-resident. Hybrid tree decode reads hot pages in place and coalesces transfers for the selected cold rows. Prefix-cache entries share KV pages copy-on-write and restore GDN and PLE state from snapshots before prefilling the uncached suffix.

Discrete GPUs use VRAM and mapped host tiers. The measured RTX 5080 `ion-v1` plan keeps the compressed routed experts in VRAM and places the PLE table in file-backed host memory. DGX Spark uses the unified coherent arena. The [roadmap](roadmap.md) tracks the Spark-specific tiled weight path and measurements.

## Media pipelines

The media request stages are prompt and vision encoding, optional input VAE encode, DiT denoising, VAE decode, and output encoding. FLUX.2, Ideogram-4.6, and Qwen-Image 2.1 generate and edit images. MiniMax-H3 generates video, accepts first/last frame conditioning, and decodes optional stereo audio.

| Shared file under `crates/engine/src/media/` | Owns |
| --- | --- |
| `qwen3.rs` | Qwen3 text transformer, staged weight loading, and user-turn formatting |
| `vae_blocks.rs` | Shared 2D VAE convolution and spatial attention |
| `vae_weights.rs` | VAE tensor reads and uploads |
| `tiling.rs` | Tiled VAE encode/decode and floating-point overlap feathering |
| `latent_layout.rs` | CHW/HWC latent layout conversion |
| `progress.rs` | Stage progress and VRAM reporting |

- The Qwen3-VL vision path uses BF16 Tensor Core attention for 72-wide heads and shares activation preparation across Q/K/V. INT8 text embeddings can gather on the host and upload only prompt rows. Ideogram rejects prompts over 2,048 tokens.
- Persistent DiT workspaces and reusable staging buffers keep allocations out of denoising hot paths. Qwen-Image and MiniMax can double-buffer weight streaming to overlap transfers and compute. The FLUX.2 and Ideogram FP8 packs keep the DiT resident on the measured RTX 5080 and use native FP8 matmuls.
- SageAttention uses stream-ordered scratch reuse. It reduces key-mean partials in a fixed order, which yielded byte-identical seeded repeats in the FP8 media checks.
- The GPU flow sampler runs Euler or 2M latent updates. MiniMax uses a continuous RoPE clock across clips, aligns video and audio lengths, and supports an engine-side raw RGB to H.264 path through FFmpeg. The HTTP video job also serves AVI and WAV artifacts.

### BLIP-3D

`POST /v1/meshes/generations` accepts a `prompt` or one to four base64-encoded `input_images` of the same object. BiRefNet removes the background from views without transparency. Views take precedence over text. The optional `seed`, `target_faces` (10,000 to 1,000,000, default 200,000) and `texture_size` (1024, 2048 or 4096, default 2048) control the result. By default, the server returns a job ID. Stream `/v1/jobs/{id}/events` for progress, then download the GLB from the completed job's `artifact_url`. Set `async_job` to `false` to wait for the job in the original request.

The native [BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) pipeline encodes text with Qwen3-VL-2B. For image input, DINOv3 encodes cropped views and Qwen3-VL encodes the full frames. Ion loads the structure, shape and texture flows and their decoders in sequence. The structure decoder supplies a coarse preview and the occupied cells for both later stages. The texture decoder follows the shape decoder's subdivisions so the material samples align with the surface.

`ion-mesh` extracts and cleans the surface, simplifies it toward the requested face count and bakes color, metallic and roughness textures. It writes a binary glTF asset (`model/gltf-binary`). Studio reads the same GLB for its CPU renderer and saves the original artifact on export.

## Ion Studio and CLI

`ion ui` opens Ion Studio. The sidebar switches between Chat, Image, Video, 3D, and Monitor. The model picker uses server capabilities and defaults. Selecting a model changes the composer immediately. GPU residency changes on Run or an explicit Load or Unload action. Chat streams reasoning and replies. Media jobs show stage and step progress, and generated images can become editing inputs or video keyframes.

`ion chat` is a streaming terminal UI with server telemetry and one-shot `--prompt` mode. `ion image`, `ion video`, and `ion mesh` submit jobs and save artifacts. `ion bench` runs a live server suite or a direct GPU benchmark when given a checkpoint. `ion verify <model> --reference <dump>` compares forward tensors and logits against a reference dump. The clients share HTTP/SSE parsing through `ion-client`. See [Design](design.md) for the interaction rules and [Benchmarks](benchmarks.md#overnight-2026-12-11) for measured results.
