# Roadmap

Six milestones. Each ends with a check anyone can rerun, and the performance milestones end with `nsys`/`ncu` evidence measured against the roofline in [benchmarks.md](benchmarks.md). Correctness gates performance: `ion verify` must pass before a speedup counts.

## Foundation (done)

- Cargo workspace with `hal`, `kernels`, `model`, `engine`, `cli`.
- Hand-written CUDA Driver API and cuBLASLt FFI; `nvcuda.dll` bound with `raw-dylib` on Windows.
- `DeviceProfile` probe and measured copy bandwidth (`ion info`).
- `nvcc` fatbin pipeline with graceful skip, embedded images, sanity kernel.
- HuggingFace directory and hub-cache resolution, zero-copy safetensors reader, Qwen4 config parsing, tensor classification.
- `HardwarePlanner` producing an `ExecutionPlan` for discrete and unified machines.
- Seams: `MemoryBackend`, `LinearBackend`, `Architecture`, `HybridLayerState`, `DecodeStrategy`, `Scheduler`, `HybridCacheManager`.

## M0: tiny Qwen4, HF to API, `verify` (done)

Bring up every code path on a 4-layer synthetic Qwen4 so correctness never waits on 35B of weights.

- Python reference script: build the tiny config with seeded weights, dump activations and logits ([architecture.md](architecture.md#correctness-the-verify-workflow)).
- Native `tokenizer.json` byte-level BPE with the Qwen chat template.
- Straightforward BF16 forward on GPU: embedding, RMSNorm, HyperConnections, Gated DeltaNet recurrence, QSA with indexer, MoE top-8 + shared expert, LM head, GPU sampling. `Bf16CublasLt` implements `LinearBackend`.
- `StandardGraphDecode::step` without graphs yet.
- OpenAI-compatible server: `/v1/chat/completions` and `/v1/completions` with SSE streaming, `/v1/models`, `/metrics` (Prometheus text).

**Done when**

- `ion verify tiny-qwen4 --reference dumps/tiny` passes every layer within BF16 tolerance.
- `curl -N localhost:8080/v1/chat/completions` streams tokens from the tiny model, and the official `openai` Python client works unmodified.
- `ion bench tiny-qwen4` prints TTFT and tok/s.

## M1: full Qwen4-35B-A3B hybrid, PLE host offload (implemented; awaiting full 35B checkpoint run)

- Official HuggingFace Qwen4 config aliases (`Qwen4ForConditionalGeneration`, `hc_count`, `hc_lowrank`, `indexer_*`, `heads_per_ngram`, nested `rope_parameters`/`moe_config`/`text_config.quantization_config`) and `model.language_model.*` tensor prefixes.
- PLE table memory-mapped on host (BF16 and FP8 E4M3fn + block-128 scale), 16-row gather into a double-buffered pinned ring (`PleAsyncRing`), async copy on a dedicated `copy_stream` overlapped behind layers 0 and 1 via CUDA events.
- First expert offload (`--vram-budget-mib`, `--max-vram-experts`): experts that do not fit stay in pinned host memory and run zero-copy.

**Done when**

- `ion verify` passes on synthetic BF16 and official-keys FP8 checkpoints with offloaded experts and `compute-sanitizer` (`memcheck` + `racecheck`) reports 0 errors / 0 hazards (verified on RTX 5080).
- `ion verify Qwen/Qwen4-35B-A3B --reference dumps/full` and `nsys` PLE overlap check on the full 35B checkpoint (TBD once downloaded).

## M2: custom CUDA kernels, CUDA Graphs, autotuner (implemented; verified on RTX 5080)

Replace the bring-up path with the kernels in [kernels.md](kernels.md).

- Fused `ion_rmsnorm_hyperconn_in`, coalesced single-token `ion_gdn_decode_step`, parallel block top-k `ion_qsa_select_topk` + split-K FlashDecoding (`ion_qsa_flash_decode_split`/`combine`), device-side `ion_moe_grouped_gate_up_swiglu_quant`/`down_accum_quant`, 4-token register-reused `ion_bf16_gemv`, fused `ion_lm_head_argmax`.
- CUDA Graph capture and replay (`CapturedDecodeGraph::Single` / `SplitPle` around `ple_ready`) with pinned async input staging (`DecodeInputStaging`).
- Hand-written NVRTC FFI (`hal/src/nvrtc.rs`), real FNV-1a image hash, per-GPU JSON autotune cache, and NVRTC tile sweeps wired into `ion bench`.

**Done when**

- End-to-end synthetic `wide-qwen4` decode reaches 872-903 tok/s (62-64% of measured copy bandwidth) and `ion verify` + `compute-sanitizer` (`memcheck` + `racecheck`) pass (verified on RTX 5080).
- Full 35B `ncu` kernel bandwidth and `nsys` graph launch audit (TBD once 35B checkpoint is downloaded).

## M3: FP8, Blackwell NVFP4, tiered MoE expert cache (implemented; verified on RTX 5080)

- Native `Fp8Blockwise`, `Nvfp4Gemv` (`sm_120a`/`sm_121a` hardware FP4 conversion intrinsics + portable fallback), and `Int4Awq` backends with 4-token weight-reuse tiling.
- Native FP8 and NVFP4 quantized KV append and FlashDecoding for QSA layers.
- `TieredExpertCache`: fixed VRAM expert slots with frequency + LRU tie-break eviction, router-driven async prefetch on a dedicated copy stream overlapped with the shared expert, and zero-copy mapped-host fallback when thrashing.
- `ion verify` reports top-1 agreement and KL divergence; `ion bench` reports expert hit rate, promotions, zero-copy fallbacks, PCIe bytes/step, and `t_min` vs `t_serial` overlap bounds.

**Done when**

- `ion verify` passes natively on BF16, FP8 (`0.000e0` max abs err), NVFP4 (full VRAM and tiered `--max-vram-experts 16`), and AWQ, with `compute-sanitizer --tool memcheck` reporting 0 errors (verified on RTX 5080).
- Full 35B NVFP4 4K/32K `ion bench` and `ncu`/`nsys` runs (TBD once 35B checkpoint is downloaded).

## M4: continuous batching, hybrid paged prefix cache (implemented; verified on RTX 5080)

- `ContinuousScheduler` mixing page-aligned chunked prefill slices with active decode sequences under a per-step token budget.
- `PagedHybridCache`: 64-token refcounted KV pages, rolling 64-bit hash prefix tree, GPU recurrent + KV prefix snapshots at page boundaries, weighted LRU eviction.
- Multi-sequence `Qwen4Runtime::decode_batch`, concurrent `ion serve` worker loop with immediate client-disconnect cancellation, and Prometheus prefix-cache / batch-size / free-KV-block metrics.

**Done when**

- Aggregate throughput scales with concurrency (`wide-qwen4` `ion bench`: 872.4 -> 1,453.2 -> 2,382.0 tok/s across batch 1/4/16; live `ion serve`: 584.4 -> 1,051.2 -> 1,487.0 tok/s across concurrency 1/4/16) (verified on RTX 5080).
- Repeated long system prompt skips prefill on the second request (TTFT 92.97 ms -> 9.74 ms, 384 tokens saved, 100% character-identical output vs cold server) and client disconnect releases all KV blocks cleanly (verified on RTX 5080).
- 8K-token system prompt and `nsys` audit on full 35B checkpoint (TBD once downloaded).

## M5: native MTP speculative decoding, DGX Spark unified mode (implemented; RTX 5080 verified, Spark hardware TBD)

- `SpeculativeMtpDecode` behind `DecodeStrategy` + `DraftSource` seam (`MtpDraftSource`, `NgramDraftSource`, `SmallDraftModelSource`, `HybridDraftSource`).
- Custom CUDA kernels (`speculative.cu`): `ion_tree_attention_mask`, `ion_gdn_rollback`, `ion_mtp_combine`, and `ion_ple_gather_gpu`.
- Lossless greedy verification and exact stochastic rejection sampling with per-step GPU GDN snapshot ring (`SpeculativeRollbackRing`) for zero-recompute rollback.
- `UnifiedCoherentArena` zero-copy weight + PLE loading (`ion_ple_gather_gpu`), auto-enabled MTP speculation on `MemoryKind::UnifiedCoherent`, `recommended_speculation_depth`, and `sm_121`/`sm_121a` + `compute_121` PTX fatbins.

**Done when**

- Greedy speculative output is 100% token-identical to standard greedy decode (`ion verify --speculate 3` passes across BF16 32/32, FP8 8/8, NVFP4 8/8, AWQ 8/8, and `wide-qwen4` 16/16; `compute-sanitizer` `memcheck` 0 errors and `racecheck` 0 hazards) (verified on RTX 5080).
- Native MTP end-to-end speedup measured on `wide-qwen4-fp8-mtp-fit` on RTX 5080 (802.6 -> 1,108.3 tok/s, 2.75 accepted/step, 3.75 tok/step, 1.38x) (verified on RTX 5080).
- Real 35B checkpoint and DGX Spark hardware runs (TBD once checkpoint and Spark hardware are available).
