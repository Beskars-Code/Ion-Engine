# Kernels

Every hot path is a custom kernel in `crates/kernels/cuda/`, compiled by `nvcc` in `build.rs`, embedded as a fatbin, and loaded with `cuModuleLoadData`. cuBLASLt is used for BF16 prefill (`tokens > 4`) and row-chunked media/VLM linear projections (`MediaLinearRunner`). The directory holds `sanity.cu`, `elementwise.cu`, `deltanet.cu`, `qsa.cu`, `moe.cu`, `gemv.cu`, `quant_linear.cu`, `quant_media.cu`, `diffusion.cu`, `vision.cu`, `feature_map.cu`, `swin.cu`, `deform_conv.cu`, `sample.cu`, and `speculative.cu`, plus NVRTC JIT specialization in `autotune.rs`.

## Catalog

Decode at batch 1 is memory-bound, so the target for every decode kernel is a fraction of measured DRAM bandwidth, not FLOPs. Prefill kernels are compute-bound and target tensor-core throughput.

| Family | Kernel | Fuses | Bound (decode) | Status |
| --- | --- | --- | --- | --- |
| Sanity | `ion_sanity_iota` | | | done |
| Norms and residuals | `ion_rmsnorm_hyperconn_in` | branch mix + RMSNorm + BF16 cast | memory | done (M2) |
| | `ion_hyperconn_add` | gated write-back into 4 residual branches | memory | done (M0/M2) |
| Embedding | `ion_embed_gather` | row gather from host-mapped or unified table | latency | done (M0) |
| Gated DeltaNet | `ion_gdn_decode_step` | coalesced `[v_head, k_dim, v_dim]` gated delta update + readout + output gate norm | memory (state + weights) | done (M2) |
| | `ion_gdn_recurrence` | multi-token prefill recurrence | compute | done (M0/M2) |
| QSA | `ion_kv_cache_append_quant` | quantize (FP8/NVFP4) + KV cache write + indexer key write | memory | done (M3) |
| | `ion_qsa_block_scores`, `ion_qsa_select_topk` | grid-stride indexer block scores + parallel binary-search top-k + Hillis-Steele compaction | memory (indexer keys) | done (M2) |
| | `ion_qsa_flash_decode_split`, `ion_qsa_flash_decode_combine` | split-K FlashDecoding over selected blocks (BF16/FP8/NVFP4 KV) + log-sum-exp combine | memory (selected KV) | done (M2/M3) |
| | `ion_qsa_sparse_attn` | block-sparse prefill attention (BF16/FP8/NVFP4 KV) | compute | done (M0/M3) |
| MoE | `ion_moe_route_topk` | softmax + top-k + renormalize | memory | done (M0/M2) |
| | `ion_moe_grouped_gate_up_swiglu_quant`, `ion_moe_grouped_down_accum_quant` | device-side pointer-table grouped GEMV + SwiGLU + weighted scatter-add (BF16/FP8/NVFP4/AWQ) | memory (expert weights) | done (M2/M3) |
| Linear (small-M) | `ion_bf16_gemv`, `ion_fp8_block128_gemv`, `ion_nvfp4_gemv`, `ion_awq_int4_gemv` | 4-token register-reused warp GEMV/GEMM (`sm_120a`/`sm_121a` FP4 intrinsics + fallback) | memory | done (M2/M3/M5) |
| PLE | `PleAsyncRing` (discrete), `ion_ple_gather_gpu` (unified) | async host-mmap DMA overlap or GPU-side unified gather | latency | done (M1/M5) |
| Head | `ion_lm_head_argmax_stage1`, `stage2` | fused LM-head GEMV + partial argmax (eliminates logits DRAM round-trip) | memory | done (M2) |
| Sampling | `ion_sample_logits` | temperature, top-k, top-p, seeded Gumbel-max | latency | done (M0) |
| Speculation | `ion_tree_attention_mask`, `ion_gdn_rollback`, `ion_mtp_combine` | draft-tree mask, GDN recurrent-state rollback, fused dual-RMSNorm MTP combine | memory | done (M5) |
| Media linear & quant | `ion_fp8_tensorwise_dequant_rows_bf16`, `ion_int8_channelwise_dequant_rows_bf16`, `ion_nvfp4_dequant_rows_bf16`, `ion_int8_embed_gather_bf16`, `ion_channel_scale_bf16`, `ion_fwht_256_bf16` | row-chunked FP8/INT8/NVFP4 dequant for cuBLASLt GEMM, AWQ/SmoothQuant channel scale, 256-pt regular Hadamard ConvRot | compute / memory | done |
| Diffusion & DiT | `ion_layernorm_bf16`, `ion_adaln_modulate_bf16`, `ion_adaln_gate_add_bf16`, `ion_gelu_tanh_inplace_bf16`, `ion_gelu_erf_inplace_bf16`, `ion_swiglu_fused_bf16`, `ion_swiglu_pair_bf16`, `ion_rope_table_bf16`, `ion_head_rmsnorm_bf16`, `ion_dense_sdpa_bf16`, `ion_philox_randn_f32`, `ion_flow_match_euler_step_f32` | per-stream AdaLN modulation/gating, table RoPE (2D/3D/MRoPE), online-softmax dense SDPA (bidirectional/causal), Philox RNG, FlowMatch Euler | compute / memory | done |
| Vision & Audio VAE | `ion_groupnorm_3d_f32`, `ion_channel_rmsnorm_3d_f32`, `ion_conv3d_f32`, `ion_upsample_nearest_3d_f32`, `ion_conv1d_f32`, `ion_conv_transpose1d_f32`, `ion_snake_beta_f32` | causal 3D Conv, temporal-isolated GroupNorm + SiLU, channel RMSNorm, nearest 3D upsample, BigVGAN Conv1d/ConvTranspose1d + SnakeBeta | compute / memory | done |

## Fusion boundaries

Fuse when an intermediate would otherwise round-trip DRAM and producer and consumer share the same parallel decomposition. Break the kernel when:

- **A global reduction or selection sits in between.** Indexer top-k needs every block's score before attention starts, and router top-k needs all 256 logits before any expert runs.
- **The decomposition changes.** Norms parallelize over tokens; GEMVs over output rows; attention over heads and KV splits.
- **A different memory tier feeds the next step.** Expert GEMVs may read VRAM slots or mapped host memory; keeping routing separate lets the expert cache act between them.

Every boundary is a CUDA Graph node, so a boundary costs a kernel launch (about 2 to 4 us replayed from a graph), not a CPU round-trip.

## Tensor layouts

| Tensor | Layout | Notes |
| --- | --- | --- |
| Activations | `[tokens, hidden]` row-major BF16 | `hidden = 2048` |
| Residual stream | `[tokens, 4, hidden]` BF16 | 4 HyperConnection branches contiguous per token |
| BF16 / FP8 weights | `[out, in]` row-major, as in the checkpoint | FP8: one FP32 scale per 128 x 128 block |
| NVFP4 weights | `[out, in/2]` packed E2M1 pairs along K; FP8 E4M3 scale per 16 values along K; FP32 global scale | scales repacked at load into the tile order the MMA expects |
| Routed experts | one contiguous span per expert: `gate_up [1024, 2048]` then `down [2048, 512]` | one expert = one 1.77 MB NVFP4 copy for the slot cache |
| KV pages | `[page][kv_head][64 tokens][256]`, K and V in separate pages | page = 64 tokens = 16 indexer blocks |
| Indexer keys | `[page][64 tokens][128]` FP8 | scanned in full each step |
| DeltaNet state | `[sequence][layer][v_head][128 k][128 v]` FP32 | 64 KB per head fits in one SM's shared memory |
| Conv tail | `[sequence][layer][8192 channels][3]` BF16 | last 3 inputs of the width-4 conv |

## Blackwell targets and PTX strategy

`build.rs` compiles each `.cu` file with:

```
-gencode=arch=compute_120,code=sm_120     # RTX 50 series SASS
-gencode=arch=compute_121,code=sm_121     # GB10 / DGX Spark SASS
-gencode=arch=compute_121,code=compute_121  # PTX for the highest listed arch
```

`ION_CUDA_ARCHS` overrides the list (for example `86;89;90;120;121`), and PTX is always emitted for the highest one. The driver JIT-compiles that PTX on any newer GPU, so a future architecture runs (slower) before it gets its own SASS.

Arch-specific features need care:

- **FP4/FP8 block-scaled MMA** on consumer and GB10 Blackwell is exposed through the architecture-specific targets (`sm_120a`, `sm_121a`). Those targets are not forward compatible, so NVFP4 kernels (M3) build `a`-suffixed SASS and keep a non-`a` fallback path in the same fatbin.
- **`tcgen05` and tensor memory** are datacenter Blackwell (`sm_100`) features. Kernels for `sm_120`/`sm_121` use warp-level MMA plus TMA and do not depend on them; each target's instruction availability is confirmed against the PTX ISA when the kernel is written.
- Shared memory per block is probed (`DeviceProfile::max_shared_mem_per_block_bytes`, 99 KiB on the RTX 5080) and kernels size their tiles from it instead of hard-coding it.

When `nvcc` is missing or fails (no host compiler, no runtime headers), the crate still builds with no images, and `ion info` prints the reason.

## Autotuner cache

The schema lives in `crates/kernels/src/autotune.rs`.

- **One file per device key:** `<cache dir>/ion/autotune/<sanitized name>-<sm>-<driver>-<kernels hash>.json`. The key holds GPU name, SM version, SM count, driver version, and a hash of the embedded kernel images. Any change invalidates the file, so a driver update or rebuild re-tunes instead of trusting stale winners.
- **Entry:** kernel name, problem shape (`m` tokens, `n`, `k`, weight format), winning `TileConfig` (threads per block, tile N and K, split-K, pipeline stages), median microseconds, and achieved GB/s.
- **Shapes:** `m` takes the decode graph buckets (1, 2, 4, ...) plus prefill chunk sizes, so a captured graph always has a tuned config.
- **Measurement:** CUDA events around each candidate, warmup then the median of repeated runs, on the real weights (decode working sets exceed the 64 MB L2, so no cache flush is needed for weight-streaming kernels).
- **Search:** a small hand-pruned space per kernel at first; NVRTC generates specialized variants (fixed `k`, unrolled tiles) once the space is known to matter.
- **Report:** `ion bench` prints the chosen config and achieved GB/s per kernel next to the `ncu` numbers.
