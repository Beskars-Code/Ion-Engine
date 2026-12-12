# Ion-Engine Overnight Engineering Plan (God-Tier Bottom-Up Edition)

**Created:** 2026-12-10
**Base Checkpoint:** `bdc8c57` (tag `overnight-base` on `main`)
**Target Window:** Overnight autonomous run until 08:00 local time
**Primary Objective:** Push both model output quality and inference speed as far as the RTX 5080 (sm_120) and DGX Spark (sm_121) hardware allows, starting at the bottom (PTX/CUDA/quantization/model fidelity) and climbing all the way up through runtime, prefill, media pipelines, server, CLI, and Ion Studio, while cleaning the codebase to pure Rust/CUDA (+ Python for scripts/tests) and removing 100% of source comments.

---

## Locked User Decisions

1. **Scope:** Full autonomous bottom-up optimization + fixes + cleanup going beyond the initial 7 waves (expanded to 9 Waves + open-ended `nsys`/`ncu` iterative roofline push until ~07:15 AM).
2. **Comments:** Remove **all comments** across `.rs`, `.cu`, `.cuh`, and `.py` in Wave 9 (`T37`), converting the 69 `clap` `///` CLI help lines to `#[arg(help = "...")]` / `#[command(about = "...")]` so `ion --help` stays intact with zero comment tokens anywhere in source files.
3. **Git & Rig:** Full machine access overnight; local commits on `main` after each verified wave (no unasked pushes); leave GPU idle and render a morning visual dashboard (`html_preview` + `html_render`) at the end.
4. **Tests:** No new committed test files; verify every wave by running the real models (`Qwen4-35B-A3B`, `DFlash2`, `Ideogram-4.6-dev`, `FLUX.2-klein-9b`, `Qwen-Image-2.1`, `MiniMax-H3`), `ion verify`, `ion bench`, `bf16_fidelity`, `compute-sanitizer`, `nsys`/`ncu`, and temporary scratch scripts.
5. **Workers:** Main thinker & orchestrator = `gemini-4-neon` (Antigravity). Primary implementation = Codex `gpt-6.2-sol` (`reasoningEffort: "high"`). Fallback on quota/usage limit = Claude `claude-opus-5-5` (`effort: "high"`).

---

## Orchestration & Rollback Invariants

1. **Parallel Disjoint Worktrees:** Assign disjoint file sets to 2-3 `gpt-6.2-sol (high)` workers in `isolation: "worktree"`, review every diff in main context, cherry-pick/merge into `main`, verify on GPU, and checkpoint-commit.
2. **Correctness Gates Speed:** Never keep a change that breaks `T=0.0`/`T=0.7` determinism, `ion verify`, `compute-sanitizer --tool memcheck`, `bf16_fidelity`, needle retrieval, or media image/video integrity.
3. **Strict Rollback Guard:** Measure before/after (`nsys`, `ion bench`, live server/media timings). Revert any slice that regresses speed or quality and log the reason here.
4. **Language Policy:** Production engine/CLI/UI/kernels are strictly Rust/CUDA (`.rs`, `.cu`, `.cuh`). Scripts/tests are strictly Python (`.py`). Zero `.cpp`/`.c`/`.js`/`.ts` source files.

---

## Measured Baseline (`overnight-base` / `bdc8c57`, RTX 5080 15.89 GiB)

| Workload | Baseline Metric | Top Bottlenecks (`nsys`) |
| --- | --- | --- |
| `ion bench` `32K` (`prompt=512, gen=256`, DFlash2) | `850.1 tok/s` (`9.09 ms/step`, `100%` accept) | `tc_gate/down_ns_v3_m16_compact` (`2.11 ms`), `nvfp4_tile_mma*` (`1.59 ms`), `gdn_verify_readonly128_tree` (`1.33 ms`), `dense_a4r_m16` (`1.31 ms`), `fp8_hc_down16`+`upmix` (`1.23 ms`) |
| `ion bench` `512K` auto (`prompt=3072, gen=256`, DFlash2) | `698.4 tok/s` (`10.43 ms/step`, `777.7 ms` TTFT, `138,752` hot VRAM tok) | Decode: above + `qsa_flash_decode_split_256` (`1.05 ms`). Prefill: `gdn_recurrence_reg128` (`222.3 ms`), `tc_gate/down_ns_v3_tiled` (`175.6 ms`), `qsa_sparse_attn_nvfp4_prefill` (`66.6 ms`), `nvfp4_dequant` + cuBLASLt (`~100 ms`) |
| Live `512K` Ion Studio (`4096 tok`, `T=0.7`, `think xhigh` poem) | `272.9 tok/s` (`15.01s`) | `T>0` bitonic top-k sort, `DRAFT_VOCAB_SHORTLIST = 98_304`, hardcoded `tree_temp = 1.0`, `lm_head` BF16-dequant path |
| Live `512K` mixed `T=0.7` chat (5 prompts) | `306.4 tok/s` agg (`237.7 - 487.7 tok/s`) | Same + multi-turn `</think>` prefix-cache miss on turn 2+ |
| Live `512K` cold prefill needle (`14K` / `65K`) | `5.10s` (`~2,691 tok/s`) / `25.26s` (`~2,517 tok/s`), both PASS | Scalar `gdn_recurrence_reg128`, scalar sparse QSA prefill, discarded `lm_head` on every 512-tok chunk, `O(L^2)` BPE |
| Media pipelines (`Ideogram-4.6`, `FLUX.2`, `Qwen-Image-2.1`, `MiniMax-H3`) | 5 models discovered | FP8 unaligned-token fallback (15/16 prompts), non-double-buffered `d256` attn, wrong Qwen3-VL CLIP norm, MiniMax-H3 clip A/V drift, per-step `cuMemAlloc`, ~80 VAE syncs/tile |
| Language & hygiene | 3 `.cpp` files (`scripts/w3tc/fit*.cpp`), 4,488 comment lines, 35 files >800L (`forward.rs` 6,411L) | C++ ctypes encoders, ~1,500 LOC duplicated media code, stale docs |

---

## Architecture Change Diagram

### Before

```mermaid
flowchart LR
  subgraph Client["Ion Studio & CLI"]
    UI["Ion Studio (3 raw HTTP clients, UI-thread dialogs, hardcoded presets)"]
    CLI["ion CLI / TUI (ANSI theme, --lazy 404s)"]
  end
  subgraph Server["ion serve"]
    HUB["ServerHub (blocking codecs on Tokio, unbounded artifacts)"]
    WRK["Worker (busy-spin risk, </think> trim breaks prefix cache)"]
  end
  subgraph LLM["Qwen4 + DFlash2 Engine"]
    PRE["Prefill (scalar GDN 222ms, scalar QSA, wasted chunk lm_head, 2x256 W3)"]
    DEC["Decode M=16 (ResidualFp4 capped, 98K draft cap, unscaled idx_k, 1024 bitonic, serial graph nodes)"]
  end
  subgraph Media["Image & Video Pipelines"]
    DIT["4 DiTs (FP8%16 fallback, 1-buf d256 attn, per-step cuMemAlloc, no graphs, 1500L dup)"]
    VLM["Qwen3-VL (wrong CLIP norm, 622MB INT8 embed upload)"]
    VAE["VAEs (80 syncs/tile, u8 tile blend, MiniMax clip A/V drift, lossy AVI->MP4)"]
  end
  subgraph Tools["Scripts & Codebase"]
    CPP["scripts/w3tc/*.cpp + 4,488 comments + 6,411L forward.rs"]
  end
  Client --> Server
  Server --> LLM
  Server --> Media
```

### After

```mermaid
flowchart LR
  subgraph Client["Ion Studio & CLI"]
    UI["Ion Studio (shared chunked SSE client, async dialogs, dynamic metadata presets, design.md compliant)"]
    CLI["ion CLI / TUI (RGB dark theme, --lazy fixed, unified client)"]
  end
  subgraph Server["ion serve"]
    HUB["ServerHub (spawn_blocking codecs, bounded Bytes artifacts, accurate step telemetry)"]
    WRK["Worker (clean idle park, 99%+ multi-turn prefix cache hit)"]
  end
  subgraph LLM["Qwen4 + DFlash2 Engine"]
    PRE["Prefill (TC chunked WY GDN, fast sparse QSA, native FP4 GEMM, skip chunk lm_head, TileM=16 W3)"]
    DEC["Decode M=16 (broad FP4xFP4 incl. lm_head, full/smart DFlash2 vocab + aligned temp, fused HC+pack, PDL overlap, shared QSA KV, scaled idx_k, FP64 RoPE)"]
  end
  subgraph Media["Image & Video Pipelines"]
    DIT["4 DiTs (padded FP8 TC, 2-buf d256 attn, persistent workspaces, CUDA Graphs, overlapped streaming, shared helpers)"]
    VLM["Qwen3-VL (exact 0.5/0.5 norm, host INT8 gather, shared QKV FWHT, d72 MMA attn)"]
    VAE["VAEs (async fused VAEs, f32 tile feathering, synced MiniMax A/V, direct raw->H.264)"]
  end
  subgraph Tools["Scripts & Codebase"]
    CPP["Pure Rust/CUDA + Python only, modular crates, 0 source comments, refreshed docs, morning dashboard"]
  end
  Client --> Server
  Server --> LLM
  Server --> Media
```

---

## Work Backlog (9 Waves, 39 Tasks + Iterative Roofline Push)

### Wave 1: High-ROI Correctness Bugs & Zero-Risk Instant Speedups
- [x] **T01** - Prefill fast-path: skip intermediate `final_norm`, `lm_head`, and `stream.synchronize()` (`forward.rs`)
- [x] **T02** - Fix Qwen3-VL vision normalization (`mean/std = 0.5` from `preprocessor_config.json`) (`qwen3_vl/vision.rs`)
- [x] **T03** - Fix LLM CUDA hazards (`ion_fp8_hc_down16_reduce` OOB delete, `AdaptiveThreshold` MoE `0xFFFFFFFFu` sentinel, `ion_qsa_dedup_blocks` bounds check, async pinned `kv_block_table`) (`quant_linear.cu`, `moe.cu`, `qsa.cu`, `ops/qsa.rs`, `state.rs`)
- [x] **T04** - Fix media numerical, safety, and tile-blending bugs (SM>=89 FP8 attn gate, `head_dim` validation, BF16/F16 LoRA `.alpha`, two-pass variance, `f32` VAE tile feathering, `sage_scratch` lifetime, max-layer staging estimate, stale `factory.rs` error)
- [x] **T05** - Fix server busy-spin deadlock, multi-turn `</think>` prefix-cache break (target 99%+ hit), accurate media `out.steps` telemetry, cached 1s hardware snapshot, switching state, 422 `ErrorEnvelope`, monotonic/entropy default seed
- [x] **T06** - Zero-allocation BPE tokenizer (`>10x` faster 128K-512K tokenization) & cross-platform parallel PLE prefill (`bpe.rs`, `ple.rs`)

### Wave 2: Bottom-Up Blackwell `sm_120` LLM Decode Kernels & Speculative Quality
- [x] **T07** - Broaden native Blackwell FP4xFP4 `ResidualFp4` (`ion_dense_a4r_m16`) to `lm_head`, `out_proj`, `o_proj`, `shared_expert` + optimize `project_m16` coalescing/tiling + enable `tile_nvfp4` on DGX Spark
- [x] **T08** - Remove DFlash2 `98,304` vocab blind spot (`<|im_end|>`, `<think>`, CJK/code) + target-aligned `tree_temp` + optimal tree deepening
- [x] **T09** - M=16 QSA cross-row KV block sharing + `wmma` Tensor-Core compressed indexer for `prefix_only` + dynamic `pos_ptr`
- [x] **T10** - Optimize `ion_gdn_verify_readonly128_tree` (`#1` decode kernel: Q/K L2 & Gram dedup) + uniform W3 compact parity + cross-layer HC fusion in `forward.rs` + zero-alloc `commit_tree_path`
- [x] **T11** - Low-barrier warp/shortlist `T>0` top-k tree sampling (drop 55-barrier 1024-way bitonic sort for `top_k <= 64`) + single-pass cuBLASLt BF16 `lm_head`
- [x] **T12** - DGX Spark GPU-side official sharded PLE gather + hybrid KV direct hot-page reads when `!all_hot`

### Wave 3: Deep Blackwell Kernel Fusion, PDL Overlap & Model Fidelity Upgrade
- [-] **T13** (built and measured, not merged: 0.4% step gain) - Fuse HyperConnections (`1.23 ms/step`, 161 launches/step) & fuse RMSNorm/HC-inject directly into `ion_pack_a4r` (eliminate BF16 intermediate HBM round-trips before FP4 MMA)
- [x] **T14** - W3/W2 MoE decode roofline push (`tc_gate/down_ns_v3_m16_compact`, `#1` decode subsystem `2.11 ms/step`): `ncu`-guided instruction/register/SMEM scheduling, fused router/tile-prep, eliminate tail wave stalls
- [-] **T15** (built and measured, not merged: flat throughput) - Blackwell `sm_120` Programmatic Dependent Launch (PDL / `griddepcontrol`) inside the M=16 CUDA Graph + redundant graph-node pruning to overlap consecutive kernel prologues/epilogues across all 40 layers
- [x] **T16** - Deep Model Quality Audit & Upgrade (`Qwen4-35B-A3B` + `DFlash2`): run Basalt `bf16_fidelity` + `human-eval` + long-context + `T=0.7` quality audit; optimize residual-FP4 scaling / sensitive-layer precision / DFlash2 target-tap & SAM blending to push both output fidelity and acceptance higher

### Wave 4: LLM Prefill Speed (3x-5x Faster) & 512K Long-Context Recall
- [x] **T17** - Tensor-Core chunked WY GDN prefill (`ion_gdn_recurrence_reg128`, `#1` prefill bottleneck `222 ms` at 3K / `~10s` at 65K -> TF32/BF16 `mma` WY chunked recurrence)
- [x] **T18** - Fast batched / Tensor-Core sparse QSA prefill beyond 2K tokens (`66.6 ms` at 3K)
- [x] **T19** - Native Blackwell FP4/FP8 prefill GEMM + single-pass `TileM=16` W3/W2 prefill MoE (`175.6 ms` at 3K)
- [-] **T20** (replaced by 128K and 256K needle checks at the final gate) - 512K Long-Context Recall: per-group scaled FP8 `idx_k_cache` + FP64 RoPE phase precision (verify `14K` + `65K` + `128K` + `256K` needle retrieval)

### Wave 5: Image & Video Media Pipelines (Speed + Visual/Audio Quality)
- [x] **T21** - Pad FP8 media GEMM rows to 16 + shared-input QKV/MLP transforms across FP8, `convrot_256` (108 fewer FWHTs), and NVFP4
- [x] **T22** - Double-buffer Ideogram-4.6 `d256` Flash Attention (1.5-2.5x faster), Qwen3-VL `d72` MMA path, double-buffered 2-pass NVFP4-AWQ GEMM, fused Norm+AdaLN, warp-per-head `ion_head_rmsnorm_bf16`
- [x] **T23** - Persistent DiT workspaces, GPU Euler/2M step, DtoD `static_cond_gpu`, static text/RoPE caching, overlapped `DoubleBufferedStaging` in `MiniMaxH3DiT` & `QwenImage21DiT`, host INT8 Qwen3-VL embed gather (-622 MB VRAM), pre-unswizzled NVFP4 scales, and CUDA Graph capture for resident DiTs
- [x] **T24** - VAE & Audio-VAE speed overhaul (FLUX.2 zero mid-tile syncs + coalesced spatial attn/groupnorm, Qwen-Image `VaeScratch` + GPU `avg_down_3d`, MiniMax-H3 BF16 resident ViT + fused AdaLN, batched L/R Audio VAE)
- [x] **T25** - Fix MiniMax-H3 multi-clip 3-frame drop + dynamic `fps` A/V sync + consistent 2M solver; Qwen-Image TeaCache CFG sync + HiRes VRAM guard; wire LoRAs into FLUX.2 & Ideogram-4.6; direct raw RGB -> `ffmpeg` H.264 lossless pipe

### Wave 6: Server, CLI & Ion Studio UI Reliability, UX & `docs/design.md` Compliance
- [x] **T26** - Non-blocking `spawn_blocking` media codecs + zero-copy bounded `ArtifactStore` + multi-turn prefix cache tuning (verify 99%+ hit rate)
- [x] **T27** - Unified chunked-aware HTTP/1.1 + SSE client across CLI and Studio + `--lazy` fixes + timeout/EOF validation
- [x] **T28** - Fix Studio `<think>` reasoning fold, `ChatDone` scroll, `user_bubble` wrap, error retry preservation, `ProgressStage::Saving` backwards jump, and dynamic model metadata presets (Ideogram 12-step CFG 1.0, FLUX.2 4-step, multi-LoRA, 10/6 attachments)
- [x] **T29** - Eliminate Studio UI stalls (async file dialogs/IO), pause unfocused blink, cache shaped text & markdown, bound video RAM, full `docs/design.md` + TUI RGB dark canvas polish

### Wave 7: Pure Rust/CUDA + Python Compliance, Deduplication & Structural Cleanup
- [x] **T30** - Port `scripts/w3tc/{fit,fit_v2,fit_w2}.cpp` to bit-identical multi-threaded Rust, delete all `.cpp` & `__pycache__` (0 non-Rust/CUDA/Python source files), add Ideogram-4.6 to `download_media_models.py`
- [x] **T31** - Deduplicate ~1,500 LOC across media pipelines/VAEs/encoders, fix `Ideogram46` prompt formatting, honor VAE configs, delete dead `_keep_imports_used`
- [x] **T32** - Modularize oversized LLM runtime files (`forward.rs`, `weights.rs`, `qsa.cu`, `w3_fp4.cu`) & prune dead CUDA kernels
- [x] **T33** - Clean up oversized CLI/server/UI files (`hub.rs`, `worker.rs`, `app.rs`, `text_input.rs`, `tui/app.rs`), dead state, and clippy suppressions

### Wave 8: Second-Pass Autonomous `nsys` + `ncu` Roofline Push & Independent Code Review (Until ~07:15 AM)
- [x] **T34** - Fresh full-stack `nsys` + `ncu` profile across LLM `32K`/`512K` decode, `65K` prefill, and all 4 media pipelines to surface the NEW top bottlenecks
- [x] **T35** - Execute targeted second-pass kernel/runtime optimizations driven by `T34` until hitting hardware bandwidth/compute rooflines or 07:15 AM
- [-] **T36** (dropped by user) - Independent read-only review (`gpt-6.2-sol xhigh`) of accumulated overnight changes + fix any high/medium findings

### Wave 9: 100% Comment Removal, Docs Refresh, Final Verification Gate & Morning Visualization (~07:15 - 07:55 AM)
- [x] **T37** - Convert 69 `clap` `///` CLI help lines to `#[arg(help = "...")]` / `#[command(about = "...")]`, strip **100% of comments** across all `.rs`, `.cu`, `.cuh`, and `.py` files (literally 0 comment tokens remaining), run `cargo fmt --all`, verify `ion --help` & `clippy -D warnings`
- [x] **T38** - Refresh `README.md` and `docs/*.md` with verified final architecture, kernel counts, model catalog, and overnight metrics
- [x] **T39** - Final verification gate (`clippy`, release `ion.exe` + `ion-ui.exe`, `compute-sanitizer`, `ion verify`, `bf16_fidelity`, `32K`/`512K` `ion bench`, `nsys` vs `overnight-base`, live `512K` determinism/poem/chat/99% prefix cache/`14K`+`65K`+`128K` needles, live all-5-models media checks), leave GPU idle, and render interactive morning HTML visualization (`html_preview` + `html_render`)

---

## Wave 10 (Qwen4-35B-A3B on RTX 5080)

Scope: Qwen4 inference on the RTX 5080 only. Same rules as the overnight run: Rust/CUDA plus Python scripts, no comments, no new tests, evidence from real runs, local commits on `main`, GPU FIFO protocol v2. Quality bar: Basalt unchanged or better, greedy outputs identical unless a change is explained and measured, live sampling stays lossless. Every worker result is re-measured on merged `main` before it counts.

Backlog of 44 items with evidence: `Z:/ion-overnight/tools/W10-BACKLOG.md` (A decode step, B live sampling, C prefill, D quality, E startup and memory). Workstreams:

- [ ] **W10A** prefill orchestration: C8 256K cliff, C10 1,024-token chunks, C1 skip overwritten draft rows, C2 chunk graphs and cached kernel handles, C4 final-chunk FP4 split
- [ ] **W10B** decode launches and host gaps: A1 kernel grouping, A7 host work between steps
- [x] **W10C** decode kernels: A2 routed experts, A3 GDN verify, A4 HyperConnections, A5 QSA block reuse, A11 autotune for FP4/FP8/expert kernels
- [ ] **W10D** tree and sampling: B1 coupled shortlist, B2 wider root, A10 adaptive tree, A9 32-row tree (histogram first), A8 long-copy fast path
- [ ] **W10G** server loop: B5 overlap host bookkeeping, B6 startup warmup, C3 server chunk 512, C13 incremental tokenization, B8 sampled bench, B7 fair concurrent chats
- [x] **W10Q** fidelity tooling and evals: D1 task evals on the default pack, D7 serving-path fidelity, D8 per-component switch
- [ ] **W10P** calibrated packs: D2 larger multilingual calibration, D3 LM head and dense calibration, D6 refit combination, D4 32K quality pack, D5 bias correction
- [ ] **W10E** draft: A6 vocabulary shortlist, B3 draft calibration, B4 BF16 and calibrated draft (after W10D)
- [ ] **W10F** prefill kernels: C5 native FP8 HyperConnections, C6 FP4 repack, C7 fused GDN projections, C14 GDN and QSA prefill profiling (after W10A)
- [ ] **W10H** state, load and memory: C11 rewind points, C12 prefix state on disk, C9 activation reserve, E1 model load, E2 pinned host RAM (after W10A)
- [ ] **W10J** sampling options and structured output: D9 (after W10D and W10G)

## Execution Log

- **2026-12-10 23:25:** Base checkpoint committed on `main` at `bdc8c57` (tag `overnight-base`).
- **2026-12-10 23:47:** User approved full overnight run with expanded bottom-up scope, 100% comment removal, no new committed tests, and morning visualization. Locking `docs/overnight-plan.md` and launching Wave 1 across 3 parallel `gpt-6.2-sol (high)` worktree workers.
- **2026-12-11 00:00:** Orchestration moved to Claude Opus 5.5. User update: T36 review dropped, run continues until all 9 waves are done, ending with the visualization. GPU shared between workers through the `C:\Users\lafga\ion-gpu.lock` directory lock; evidence collected under `Z:\ion-overnight\`.
- **2026-12-11 00:12:** Wave 1 merged (`e1c4c88` W1C, `8215c70` W1B, `156f8a5` W1A) and verified on GPU against `Z:\ion-overnight\bin\ion-base.exe`: 32K decode unchanged (855 tok/s, 100% accept), 512K TTFT 1053 -> 736 ms, multi-turn prefix reuse 0-34% -> 99.9-100%, needle prefill 3131/3034 -> 3293/3239 tok/s (both PASS), T=0 and seeded T=0.7 deterministic, `bf16_fidelity` smoke identical (top1 0.87604, KL 0.36123). Finding: T=0.7 chat runs 120-253 tok/s at 3.33 tok/step and 44% accept, about 25 ms/step vs 9.1 ms greedy; this is the top Wave 2 target. Fidelity `multi` category is weakest (KL 0.97, PPL ratio 2.63) for T16.
- **2026-12-11 00:15:** Merged W6B (`573fbe5`, shared `ion-client` crate), W7A (`74fd3fb`, C++ encoders ported to Rust with byte-identical parity, 216/216 cases), W6C (`2af1d14`, Studio UX), W6A (`88b6411`, non-blocking codecs, bounded zero-copy artifacts, server split). Launched W5A/W5B/W5C (media) and W2A (T>0 speculative), W2B (QSA/GDN), W2C (MoE/FP4 GEMM).
- **2026-12-11 01:45:** GPU access switched to a FIFO ticket queue (`Z:\ion-overnight\tools\GPU-PROTOCOL-V2.md`) after lock starvation. Merged W5B (`b5b5315`): overlapped Qwen-Image/MiniMax weight streaming (61/62 large copies overlapped), GPU Euler/2M sampler (`media_step.cu`), device allocation calls in the streamed window 1,483 -> 6, host INT8 embedding gather (Qwen-Image peak VRAM 13,100 -> 10,647 MiB), MiniMax continuous RoPE clock with exact A/V length, direct RGB -> H.264 encoder (118.5 -> 83 ms per 49 frames). Qwen-Image 4-step image 6.05 -> 5.59 s warm, streamed edit 38.1 -> 31.5 s, MiniMax 49-frame warm 8.05 -> 7.12 s. Open: MiniMax cold first request +5.9 s before denoising (to re-measure without build contention at the final gate).
- **2026-12-11 01:52:** Merged W2A (`4f99e00`): T>0 tree sampling moved into the verify graph as two batched nodes (sampler 13.53 -> 0.16 ms/step), warp top-k and parallel top-p, full 248,320-token DFlash2 draft vocabulary (no more `<|im_end|>`/`<think>`/CJK blind spot), request-temperature tree, 4/3 tree widths. Lossless: the verifier draws from the target at each prefix and accepts a matching child, otherwise emits the draw. T=0.7 step 23.0 -> 9.9 ms; poem 115 -> 249 tok/s; mixed 168 -> 352 tok/s; top-p 0.95 without top-k 30 -> 140 tok/s. Greedy 839 -> 820 tok/s (full-vocab draft head costs ~0.2 ms/step, kept for multilingual acceptance). Fidelity 0.87604 unchanged, T=0 bytes identical.
- **2026-12-11 01:56:** T16 diagnosis done (`Z:\ion-overnight\t16\report.md`): routed-expert quantization (W2 gate/up banks, 37-40% relative weight RMS error vs 18-23% for W3) causes most of the multilingual and chat loss; head, KV, PLE, HyperConnections and router changes are flat. Full NVFP4 routed experts would cut wide multilingual KL 0.490 -> 0.169 but need 16.88 GiB. Shipped an opt-in quality variant `Z:\models\qwen4-35b-a3b\ion-v1-hq` (hardlinked, layers 0, 1, 3, 11, 14, 31, 33, 37, 38, 39 promoted to all-W3: wide multilingual KL 0.490 -> 0.421, +406 MiB, -7.1% decode) and its packer `scripts/pack_qwen4_w3_v3_layers.py`. Default stays the fast pack.
- **2026-12-11 01:59:** Merged W5C (`498b021`): FLUX.2 VAE decode 4,616 -> 602 ms (weight uploads ahead of tiles, 89 -> 1 stream waits, GroupNorm 218 -> 26 ms), Qwen-Image edit VAE encode 830 -> 465 ms (scratch reuse, GPU `avg_down_3d`), Qwen3-VL vision 1,395 -> 1,223 ms (BF16 tensor-core d72 attention 208 -> 16 ms, fused QKV+RoPE), MiniMax audio VAE 423 -> 320 ms (batched stereo, tensor-core convs), MiniMax resident video VAE 5,361 -> 5,193 ms (BF16 resident decoder). PSNR vs baseline 30-32 dB. Found regression from W1B: SageAttention scratch lifetime fix adds per-layer host waits (FLUX.2 request 77.7 -> 118.7 s); event-fenced fix assigned to W5A.
- **2026-12-11 02:04:** Ported the T16 manifest validator relaxation (`d7f5826`) so `ion-v1-hq` (mixed v3 + all-W3 routed layers) loads on main. Launched the quality track (calibrated, error-compensating routed-expert requant at the same byte budget, new opt-in `ion-v1-gptq`) and Wave 4 T17 (Tensor-Core chunked Gated DeltaNet prefill in a new `gdn_chunk.cu` lane). T18/T20 wait for W2B (QSA), T19 waits for W2C (FP4/MoE).
- **2026-12-11 02:20:** Merged W2B (`4f3d902`): GDN tree verify shares Q/K normalization and computes only ancestor Gram pairs (38.84 -> 16.25 us/launch), hybrid tree decode reads hot KV pages in place and coalesces cold-page copies (290 -> 264 us per QSA layer). 32K 860 -> 910 tok/s, 512K 702 -> 748 tok/s, 512K mixed KV 478 -> 504 tok/s; Basalt identical (0.87604 / 0.36123), greedy byte-identical, needles PASS, memcheck clean. Merged W2C (`1aa04c3`): coalesced tile-plane reads for the 8,192-output residual FP4 projection (-26.7% kernel time), 4-warp MoE down projection (56 -> 48 registers, -4.4%), packed FP8->BF16 in HC down (-3%); 32K 848 -> 880 tok/s on its base, Basalt identical. FP4 LM head tried and reverted (KL up). Launched T18 (Tensor-Core QSA prefill, `qsa_prefill.cu`) and T19 (native FP4 prefill GEMM + single-pass MoE prefill). T13/T15 wait for W3A (forward.rs and graph lane).
- **2026-12-11 02:37:** Merged W5A (`12b104f`): padded FP8 tail rows + shared activation prep, double-buffered Ideogram d256 attention (4.08 -> 3.12 ms), double-buffered wide NVFP4-AWQ GEMMs (-19 to -29%), warp-per-head RMSNorm and fused norm+AdaLN (FLUX.2 RMSNorm 611 -> 257 ms aggregate), persistent DiT workspaces (DiT-span allocations 209 -> 0 Ideogram, 1,155 -> 0 FLUX.2), stream-ordered Sage scratch fence replacing the W1B host waits (FLUX.2 fox 75.8 -> 50.9 s), LoRA support for FLUX.2 and Ideogram-4.6. Merged-main clippy clean. Both BF16 transformers still stream blocks every step (17-18 GB), so launched W5D (resident FP8 FLUX.2 + Ideogram variants, deterministic FP8 attention) and T31 (media dedup, Ideogram prompt template, config-driven VAEs, Qwen3-VL shared-x projections).
- **2026-12-11 02:44:** Merged W3A (`a07844d`): PLE shards registered read-only for GPU gather (two event syncs per step removed, 19 GiB file-backed pages registered only when at least max(8 GiB, RAM/8) stays available, CPU staging fallback), warp-local exact top-16 draft selection over the full 248,320 vocabulary (53 -> 17 us). Per-step wall 9.675 -> 9.266 ms greedy and 9.827 -> 9.607 ms at T=0.7; live T=0.7 poem 249 -> 273 tok/s, mixed 352 -> 403 tok/s; greedy byte-identical, Basalt identical, memcheck clean. Launched W3B (T13 HyperConnections + norm-into-pack fusion) and W3C (T15 PDL in the decode graph + GPU-side tree commit to remove the last per-step readback before commit).
- **2026-12-11 02:55:** Merged-main GPU check (`db27d14`, Waves 1, 2A-2C, 3A, 5A-5C, 6, 7A): 32K 850.1 -> 930.1 tok/s (+9.4%, 100% accept, TTFT 117.8 ms), 512K 698.4 -> 753.8 tok/s (+7.9%, TTFT 777.7 -> 720.3 ms), Basalt smoke identical to base (841/960 top-1, grouped KL 0.3612). Evidence `Z:\ion-overnight\main-w2`.
- **2026-12-11 03:26:** T17 first cut (GDN prefill 212 -> 51 ms, 3K TTFT 732 -> 563 ms) held back: Basalt moved 0.87604/0.36123 -> 0.87292/0.37075; sent back for error-compensated state products (bar: Basalt within one row, KL <= 0.3620, rel. inf error <= 1e-3, >= 2.5x). Merged W5D: resident FP8 FLUX.2 and Ideogram-4.6 variants (`Z:\models\flux2-klein-base-9b\ion-fp8`, `Z:\models\ideogram-4.6-dev\ion-fp8`, `scripts/quantize_media_fp8.py`): FLUX.2 warm image 56.8 -> 19.6 s (2.96x DiT), Ideogram 15.3 -> 5.6 s (2.95x DiT), peak VRAM down 1.1-1.7 GB, native FP8 matmuls and zero host-to-device copies in the DiT span; fixed-order SageAttention reduction makes seeded images byte-identical run to run (12/12 pairs). FLUX.2 FP8 recommended as default; Ideogram FP8 stays opt-in (terrarium composition shifted).
- **2026-12-11 03:49:** Merged T31 (`32d6f3c`): media pipelines deduplicated into focused shared modules (`media/qwen3.rs`, `vae_blocks.rs`, `vae_weights.rs`, `tiling.rs`, `latent_layout.rs`, `progress.rs`), 1,053 net lines removed, VAE constants read from configs, Ideogram prompts over 2,048 tokens rejected instead of silently truncated (chat framing already matched upstream), Qwen3-VL shared-x projections. All seven seeded cases pixel-identical, MiniMax audio byte-identical, six of seven faster. VAE `force_upcast` left as is (forcing FP32 would change the mixed-precision path).
- **2026-12-11 04:05:** Merged T18 (`0b92713`): Tensor-Core QSA prefill in `qsa_prefill.cu` with shared helpers in `qsa_common.cuh` (old prefill kernels removed from `qsa.cu`). Scores and selected block IDs identical across 88,064 query rows, attention within one BF16 rounding step, Basalt identical. 3K TTFT 726 -> 689 ms, 65K TTFT 18.59 -> 16.12 s (3,525 -> 4,066 tok/s prefill); live needles PASS, 14K 2,966 -> 3,546 tok/s, 65K 3,174 -> 3,796 tok/s.
- **2026-12-11 04:22:** Quality track merged (`fb2d67b`, scripts only): calibrated GPTQ-style routed-expert packer (route-weighted Hessians from a corpus disjoint from Basalt, inverse-Hessian error feedback inside the exact v3 format, Rust encoder in `scripts/w3tc/src/gptq.rs`). New `Z:\models\qwen4-35b-a3b\ion-v1-gptq` keeps the identical 11,274,299,648-byte expert layout, VRAM plan and kernels: Basalt smoke KL 0.361 -> 0.284 (top-1 0.876 = 0.876), smoke multilingual KL 0.973 -> 0.685, wide KL 0.245 -> 0.217 (top-1 0.893 -> 0.900), wide multilingual 0.490 -> 0.420 (top-1 0.837 -> 0.860), wide chat 0.378 -> 0.367. Undrafted decode unchanged (117.1 vs 116.9 tok/s); one 256-token greedy bench took 34 vs 33 steps. Live A/B (acceptance on poem/mixed/multi) queued before promoting it to the default `ion-v1` at the final gate, after the LLM workers finish their A/B runs on the current pack.
- **2026-12-11 04:28:** W3B (T13) measured and not merged: fused norm-into-pack and HC trims saved only 0.035 ms/step (8.092 -> 8.057 ms wall at 32K, HC 1.228 -> 1.220 ms) with flat throughput (935.2 vs 935.0 tok/s), for +240/-182 lines across the decode path; down-reduction fusion was slower (+0.079 ms) and reverted. Kept main simpler and left `forward.rs` to W3C. Branch `w3b` (`4f0073f`) retained for reference.
- **2026-12-11 04:42:** Merged T37a (`ca88dd1`): token-aware comment stripper (`Z:\ion-overnight\t37\strip_comments.py`, Rust/CUDA/Python, idempotent, `--check`) applied to CLI, UI, client, model, media, registry, engine root, media kernels and scripts: 1,720 comment-bearing lines removed, 69 clap doc lines converted to explicit `about`/`help` attributes with all 27 `--help` captures byte-identical. 2,328 comment tokens remain in HAL, engine runtime and LLM kernels, stripped after the last LLM workers merge.
- **2026-12-11 04:47:** Live A/B (same binary, 512K context, DFlash2): `ion-v1` poem 300.9 tok/s, mixed 446.7 tok/s, 3.31 emitted tok/step (6,976/17,946 drafts accepted); `ion-v1-gptq` poem 287.0 tok/s (-4.6%), mixed 421.3 tok/s (-5.7%), 3.19 tok/step (6,803/18,595). The draft agrees slightly less with the more faithful target. Decision: promote GPTQ experts to the default `ion-v1` at the final gate (quality: smoke KL -21%, wide multilingual top-1 +2.3 points) since net speed stays well above the overnight base; the original pack moves to `ion-v1-rtn` (hardlinks, instantly reversible).
- **2026-12-11 05:18:** Merged T17 v2 (`65647ba`): Tensor-Core chunked Gated DeltaNet prefill in `gdn_chunk.cu` that preserves the scalar kernel's 16-token FP32 update order and uses compensated BF16 Tensor Core output projections with FP32 repair at ambiguous rounding boundaries: BF16 outputs and FP32 state bit-identical to `reg128` at 3K/16K/65K, Basalt identical, greedy token IDs identical. GDN prefill 211.8 -> 100.3 ms (2.11x); TTFT 117.7 -> 97.4 ms at 512 tokens, 716 -> 607 ms at 3K, 18.70 -> 16.30 s at 65K; needles PASS.
- **2026-12-11 05:19:** Launched Wave 8 media (end-to-end phase profiling of all four media models, MiniMax cold regression, text-encoder/VAE/host-gap cuts, hard stop 06:50) and T38 (README and docs refresh from logged evidence). LLM Wave 8 profiling starts after T19 and W3C merge.
- **2026-12-11 05:27:** Merged T19 (`b5d2b65`): single-pass token-bucketed W3 MoE prefill (`moe_prefill.cu`, shared `w3_tiles.cuh`) with the original deterministic route-weighted FMA order (routed GEMMs bit-identical), and native cuBLASLt NVFP4 prefill GEMM with two FP4 activation residual terms on intermediate chunks of at least 256 tokens for the large dense shapes (logits-producing chunk stays BF16). Prefill matmul time 1.63x faster at 3K and 1.70x at 16K; TTFT 671 -> 585 ms at 3K, 3,748 -> 3,182 ms at 16K, 16.14 -> 13.80 s at 65K; decode SASS identical, 222/222 drafts accepted, Basalt smoke and wide identical, needles PASS.
- **2026-12-11 05:28:** Merged T38 (`cf12d1c`): README, architecture, kernel inventory (30 CUDA files), model catalog, overnight benchmark tables sourced from logged evidence, and roadmap refreshed; final-gate rows filled at T39. Launched Wave 8 LLM prefill (profile 3K/16K/65K on main, hard stop 06:20); W3C asked to commit by 06:00.
- **2026-12-11 05:58:** Merged Wave 8 LLM prefill (`1fff931`): fresh 3K/16K/65K profile showed QSA top-k growing 12.3x from 16K to 65K; larger QSA top-k batches (437.7 -> 98.5 ms at 65K) and a tiled GDN causal convolution (157.6 -> 41.9 ms). Main TTFT 478 -> 468 ms at 3K, 2,593 -> 2,506 ms at 16K, 11.43 -> 10.84 s at 65K; GDN and QSA bitwise identical, Basalt identical, needles PASS at 4,267 / 5,218 tok/s.
- **2026-12-11 05:59:** W3C (T15) measured and not merged: in-graph accepted-path selection with GDN/QSA/PLE commit before the readback and PDL on three consumer kernels were output-identical but flat (32K 922.1 -> 921.9 tok/s, 512K 757.1 -> 753.6 tok/s, T=0.7 poem/mixed within 0.5%) for 18 changed files, and the full GPU-side DFlash2 context commit hit sanitizer faults. Branch kept for reference (`db48861`). Decode step on main is ~8.38 ms at 32K, GPU-bound.
- **2026-12-11 06:16:** Merged T32 (`b29e23b`): `forward.rs` 6,581 -> 638 lines (new `forward/` modules: batched_decode, capture, decode, gdn, hyperconn, layer, linear, memory, moe, mtp, ple, prefill, qsa, sampling, verify) and `weights.rs` 2,947 -> 558 lines (hyperconn, layer, linear, mixers, moe, mtp, tensor); dead kernels `ion_sample_topk_merge` and `tc_swiglu` removed. Merged T37b (`8a2e09a`): 2,323 remaining comments stripped from HAL, runtime and LLM kernels; repo-wide check reports zero comments in `crates/` and `scripts/`. Bench 926.2 tok/s (222/222), Basalt identical, CLI help identical.
- **2026-12-11 06:30:** Merged Wave 8 media (`e79505c`): per-phase profile of all four models, weight-load lookahead, repeated-prompt work reuse and faster VAE decode. Cold requests FLUX.2 FP8 31.9 -> 27.6 s, Ideogram FP8 19.8 -> 15.6 s, Qwen-Image 12.6 -> 10.1 s; MiniMax 49-frame warm 6.64 -> 5.29 s; the earlier MiniMax cold regression did not reproduce on fresh main (31.0 s). All 17 profiled artifacts byte-identical. Workspace clippy (including ion-ui) clean; zero comments repo-wide.
- **2026-12-11 06:40:** T39 final gate, base `bdc8c57` vs final main, same RTN pack: 32K decode 844.1 -> 914.8 tok/s, 512K decode 687.5 -> 760.6 tok/s, TTFT 178 -> 95 ms at 32K, 1,046 -> 505 ms at 3K, 5.96 -> 2.50 s at 16K, 24.09 -> 10.91 s at 65K; Basalt identical. GPTQ experts promoted to default `ion-v1` (RTN kept as `ion-v1-rtn`): 32K 857.3 tok/s, 512K 717.9 tok/s, smoke KL 0.361 -> 0.284, wide 0.245 -> 0.217. Live: poem 120 -> 286 tok/s, mixed 175 -> 419 tok/s, prefix reuse 99.9%, needles 14K/65K/128K/256K PASS (256K prefill only 1,316 tok/s, roadmap), compute-sanitizer 0 errors. Media warm: FLUX.2 50.8 -> 19.5 s, Ideogram 16.8 -> 5.6 s, Qwen-Image 2.4 -> 2.1 s, MiniMax 7.9 -> 6.5 s; MP4 write needs `ffmpeg` on PATH. T36 review dropped by request; morning visualization at `Z:\ion-overnightiz\index.html`. GPU idle, no server on 8080.
- **2026-12-11 08:15:** Wave 10 opened (Qwen4 on RTX 5080 only) from the final-gate profiles: W10A prefill chunk sizing, W10B decode launch reduction, W10C decode weight streaming, W10D live sampled decode. Implementation on gpt-6.2-sol high in worktrees from `3a2719e`.
- **2026-12-11 09:35:** Wave 10 widened to 44 items after a code and evidence sweep (first-attempt findings: 2,048-token chunks give only -7.5% TTFT at 65K and cost 6% decode at 512K; sampled steps cost the same GPU time as greedy, live speed is acceptance-limited; the 256K cliff is 16-row KV staging past the hot prefix). Nsight Compute counters now available. Seven workstreams launched, four queued; each result is re-measured on merged main.
- **2026-12-11 10:46:** A1 merged (`d751620`): decode launches 1,293 to 1,133 per step. Dropped by measurement: A7 (host gap between steps 43.65 us, 0.56% of a step), A4 (the HyperConnection chain is one producer to consumer chain, the tap grouping is worth about 0.01 ms), A2 and A3 (isolated kernel gains of 0.48%, 0.24% and 1.34%).
- **2026-12-11 11:00:** Rule change from the user: workers commit without per-item measurement. The orchestrator gates merged batches in one GPU hold (speed against a baseline in the same hold, token identity, Basalt, live chat, needles) and bisects on regression. The orchestrator gate takes the GPU ahead of the worker FIFO.
- **2026-12-11 11:06:** E3 (`7f41b37`, `1a0f6bc`): the PLE pin check counted the loader's own uploaded weight pages (working set 15.2 GiB during load) against free RAM, so with desktop applications open (about 40 GiB available) it fell below its 27.07 GiB requirement and the 19 GiB table stayed pageable. The working set is now released once before the check. Baseline for Wave 10 comparisons: `3a2719e` plus E3.
- **2026-12-11 11:28:** Batch 1 gate passed on `1a0f6bc` (A1, both A1b groupings of the GDN path, B1, B5, B6, B7, B8, C1, C3, C13, D1, D7, D8, E3) in one 14-minute GPU hold. The machine was shared with eight building workers, so absolute values are low and noisy. Decode at 32K 834.5 to 884.5 tok/s (+6.0%), at 512K 691.6 to 727.2 (+5.2%), medians of three interleaved runs, acceptance identical (221/222 and 216/235). Basalt smoke identical per category (0.87604 / 0.28364). Live at 524,288 context: sampled poem 266.0 to 294.9 tok/s, mixed 382.4 to 429.1; 10.6K-token needle 2.48 to 1.75 s, 48.8K-token needle 9.98 to 7.88 s; two concurrent chats 145.5 to 346.1 tok/s aggregate, with output now identical to a solo chat. Needles pass at 14K, 65K, 128K (96,061 tokens in 17.6 s) and 256K (192,061 tokens in 195.3 s, the staging cliff C8 is still open). C1 showed no TTFT change in bench (11.34 s at 65K on both sides) and is under audit; its serving follow-up is on hold.
- **2026-12-11 11:28:** W10Q complete. D7: the 16-row serving tree scores 0.87500 / 0.30100 on smoke and 0.89894 / 0.21612 on wide, against 0.87604 / 0.28364 and 0.90016 / 0.21672 for chunked prefill. D8: exact BF16 dense weights recover 0.0525 nats on smoke and 0.0299 on wide; activations, output head, HyperConnections and KV precision each move under 0.015. D1: GPTQ 144/164 HumanEval, 45/48 GSM8K, 14/16 panel, against RTN 141/164, 45/48, 13/16. W10C complete (A5 merged, A11 committed, A2 and A3 dropped). W10E, W10F and W10J launched from `f4ae4f7`.
- **2026-12-11 11:44:** Batch 2 gate failed and was stopped after 12 minutes. On `f4ae4f7` (C2, C4, A8, C11, C12, C9, A5, D2 and the second A1b grouping `371b902`) 32K decode read 198.6 tok/s against 845.1 for batch 1 and 821.8 for the baseline, with 118/604 drafts accepted at depth 31 instead of 221/222 at depth 7; 512K read 472.3 against 708.5. A8 (long suffix matches verified in one chain) raised the speculation depth to 31 on every prompt and is reverted (`3d28b4f`). With A8 out, the 512-token probe still accepted 34/100 drafts: C4 (FP4 prefix projections in the final prefill chunk) changes the activations the draft reads, so it is reverted (`f7579d3`) and dropped; the probe returned to 53/54. C2 and C4 together had gained about 1% TTFT at 65K. `gate3.sh` now aborts in its first minute when greedy acceptance is under 90%. Correction to the 11:28 entry: batch 1 held one A1b grouping (`78d3488`); `371b902` first ran in batch 2.
- **2026-12-11 11:44:** PLE pin fix (E3) re-measured in interleaved runs: +3.5% at 32K (794.3 to 821.8 tok/s) and +1.5% at 512K (668.7 to 678.9) while RAM pressure stops the unfixed binary from pinning (1.31 GiB pinned against 20.38 GiB). On a quiet machine the unfixed binary pins by itself and the two are equal (861.8 against 865.9, 723.5 against 718.5).
- **2026-12-11 11:51:** All work stopped at the user's request: seven workers cancelled, the `f7579d3` gate killed after two repetitions, GPU idle. Unfinished and not waited for: C8, C10, the A8 redesign, B2, A9, A10, A6, B3, B4, C5, C6, C7, C14, D5, the rest of D9 (logprobs, response_format), E1, E2 and the quality candidate packs.
- **2026-12-11 14:01:** Direction change from the user: local coding with this model goes through OpenCode inside T3 Code instead of a harness built into Ion. `ion serve` gained OpenAI-compatible tool calling in the Qwen4 tool format (`68b0b4c`), `--reasoning-format split`, effort aliases and `context_length_exceeded` (`a3b83b8`), and message data tokenized with special tokens disabled (`3a7d4a3`). Plain chat renders the same prompt tokens as `f7579d3` on seven prompts. Tool round trips reuse the prefix cache (418/440 and 490/511 prompt tokens cached). An OpenCode 1.18.32 session fixed a bug in a scratch project in 12 to 14 s, with 179.8K of 216.3K prompt tokens served from cache; the server holds 14.3 GB VRAM at a 131,072-token context. D9 merged in part (`1c23b29` logit bias and minimum probability, `68c6dd6` repetition, presence and frequency penalties).
- **2026-12-11 14:22:** Final gate passed on `3a7d4a3` (batch 1 plus C2, the second A1b grouping, C11, C12, C9, A5, A11, D2, D3, D4, D6, D9 and the serving work) on a quiet machine, against the batch 1 build and the baseline. Medians of three interleaved runs: 32K decode 865.9 baseline, 932.1 batch 1, 890.4 final; 512K decode 718.5, 761.1, 784.9; acceptance identical (221/222 and 216/235). TTFT at 16K 2,495 / 2,404 / 2,456 ms and at 65K 11,245 / 10,719 / 11,178 ms. 160K-token prompt: TTFT 36.19 to 34.16 s and decode 161.1 to 257.3 tok/s against batch 1 (C9 keeps 266,688 tokens of KV hot). Basalt smoke identical (0.87604 / 0.28364). Live at 524,288 context: needles pass at 10.6K, 48.8K, 96K (20.1 s) and 192K tokens (147.5 to 75.6 s); after a server restart the 192K needle answers in 23.7 s from the restored prompt state (C12); two concurrent chats 240.1 tok/s aggregate with output identical to solo; T=0 and seeded T=0.7 deterministic; multi-turn reuse 99.9% to 100%.
- **2026-12-11 14:35:** The 32K difference in that gate was noise. Five more interleaved runs per build: batch 1 862.1, `f7579d3` 892.9, `68c6dd6` 883.0, final 894.0 tok/s (median, 221/222 each); with 2,048 generated tokens 924.7, 948.2, 890.5 and 934.9; 65K TTFT 11.47, 11.61 and 11.50 s for batch 1, `f7579d3` and final.
- **2026-12-11 14:45:** Live comparison of the same builds through identical steps (two passes each, second pass reported): sampled poem 305.4 batch 1, 312.6 `f7579d3`, 318.6 `68c6dd6`, 319.0 final tok/s; sampled mixed set 448.4, 452.7, 462.4, 462.2; needle at 10.6K tokens 1.71, 1.79, 1.78, 1.76 s and at 48.8K tokens 7.71, 7.88, 7.73, 7.69 s. The lower live numbers in the 14:22 gate came from running the determinism and multi-turn steps first on the candidate only. With `--no-prefix-cache` the final build reads 1.64 s and 7.42 s: the C12 save runs before the response ends and holds it for about 0.1 s at 10K tokens, 0.3 s at 49K and 3.5 s at 96K, once per new long prefix. C12 stays on by default; moving the save after the response is an open follow-up. Build used for the published benchmark: `3a7d4a3`.
- **2026-12-11 15:57:** Head-to-head against `llama.cpp b13171` on the same RTX 5080, six real prompts, thinking off, each engine at its fastest setup (35 llama.cpp configurations tested): Ion 476.5 tok/s greedy and 457.0 sampled against 166.2 and 153.0 for `UD-IQ2_S`, 111.1 and 113.4 for `UD-Q3_K_XL`, 86.2 and 87.4 for `UD-Q4_K_M`. First token on an 8,653-token document 1.47 s against 3.37, 14.38 and 16.34 s; a 96,061-token needle answered in 15.41 s against 43.87 and 98.85 s. HumanEval 144/164 against 138, 139 and 137; GSM8K holdout 45/48 against 46 and 45; panel 14/16 on all. Ion holds 482 to 488 tok/s at 131K and 512K contexts, but the 512K plan (14.63 GiB) leaves too little room for a busy desktop: with 1.6 GB of desktop VRAM in use decode fell to 70 to 79 tok/s. Full table in `docs/benchmarks.md`; raw outputs, chart and draft posts under `Z:/llm-compare/`.
- **2026-12-11 18:27:** Added the remaining head-to-head measures, same machine and builds. Four chats at once, generated tokens per wall second: Ion 367.9 tok/s with `--max-batch 4` (speculation steps one chat at a time, so the total stays near one chat's speed) against 214.6, 129.3 and 87.1 for the 2, 3 and 4-bit GGUFs without a draft. Prompt reading at 96K: 6,233 tok/s against 2,190, 1,137 and 889. GPU energy, one chat: 0.57 J per token (226 W) against 1.11, 1.61 and 1.90 J; at four chats Ion and the 2-bit pack are level at 0.60 and 0.59 J. Basalt wide against BF16: `ion-v1` agrees on the top token at 90.0% (grouped KL 0.217) against 91.7% (0.121), 94.5% (0.060) and 95.5% (0.047), the same order on the 9,088 positions every engine could report, so the pack is the least faithful of the four at the token level while still leading HumanEval. Scorecard images, tables and posts under `Z:/llm-compare/`.
