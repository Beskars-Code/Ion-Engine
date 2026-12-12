# Kernels

`crates/kernels/build.rs` compiles CUDA sources with `nvcc` and embeds fatbins that the CUDA Driver API loads. The Rust launchers live under `crates/kernels/src/`. cuBLASLt handles dense BF16 GEMMs and selected native FP8 media GEMMs.

## Source inventory

`crates/kernels/cuda/` contains 28 CUDA source files and seven headers. Counts are source lines matching `grep -c "__global__" <file>`. Macro-generated variants and kernels included from headers can produce a different number of compiled symbols.

| File | `__global__` lines | Owns |
| --- | ---: | --- |
| `deltanet.cu` | 13 | GDN convolution, scalar recurrence, read-only tree verification, output gate, and state commit |
| `deform_conv.cu` | 1 | Deformable convolution im2col for the BiRefNet decoder |
| `dense_a4.cu` | 6 | Dense Residual FP4 GEMMs and media NVFP4/AWQ Tensor Core projections |
| `dflash.cu` | 16 | DFlash2 parameters and taps, draft embedding, convolution, attention, context writes, top-16 ranking, and tree selection |
| `diffusion.cu` | 28 | DiT norm, AdaLN, RoPE, dense and FlashAttention, deterministic SageAttention FP8 prep, RNG, Euler primitives, and exact GELU |
| `elementwise.cu` | 29 | Embedding gathers, RMSNorm, activations, HyperConnections, and PLE convolution tails |
| `feature_map.cu` | 7 | F32 feature-map LayerNorm, bias and activation, im2col, resize, gating, and attention for DINOv3 and BiRefNet |
| `fp4_prefill.cu` | 4 | Residual FP4 activation packing, NVFP4 weight and scale layout conversion, and the native GEMM epilogue |
| `gdn_chunk.cu` | 2 | Chunked GDN prefill preparation and compensated BF16 Tensor Core output projection |
| `gemv.cu` | 9 | BF16 GEMV and small-M GEMM, paired projections, LM head, and argmax |
| `half.cu` | 5 | FP16 casts, LayerNorm, SiLU, fills, and residual adds for the BLIP-3D sparse decoders |
| `iq_codebooks.cuh` | 0 | GGML IQ lookup tables |
| `media_step.cu` | 4 | GPU Euler and 2M latent updates, true CFG, and audio latent input/update |
| `moe.cu` | 16 | Exact and threshold routing, expert tile preparation, grouped and tiled expert execution, and weighted sums |
| `moe_iq.cu` | 9 | GGML IQ grouped and tiled experts, Q8 activation packing, and mixed-format expert paths |
| `moe_prefill.cu` | 3 | TileM=16 W2/W3 prefill gate/up, SwiGLU packing, and down projections |
| `nvfp4_tile_read.cuh` | 0 | Tiled NVFP4 weight and scale reads |
| `pack_a4.cuh` | 3 | Shared FP4 and Residual FP4 activation packing |
| `pointer_table.cu` | 1 | Indexed device pointer-table updates |
| `qsa.cu` | 30 | KV and compressed-index writes, selection, hybrid KV gathering, sparse attention, and split decode |
| `qsa_common.cuh` | 0 | Shared QSA page mapping, staged block descriptors, FP8 conversion, and BF16 MMA helpers |
| `qsa_prefill.cu` | 3 | Tensor Core compressed scoring and NVFP4 sparse attention for prefill |
| `quant_linear.cu` | 18 | FP8 and NVFP4 linear projections and dequantization, FP8 HyperConnections, and INT4 AWQ GEMV |
| `quant_media.cu` | 13 | Media weight dequantization, INT8 embeddings, ConvRot Hadamard transforms, casting, and FP8 activation quantization |
| `sample.cu` | 25 | Dense and shortlisted target sampling, top-k/top-p, seeded draws, and tree-edge verification |
| `sanity.cu` | 1 | CUDA sanity probe |
| `sparse_conv.cu` | 5 | Sparse voxel grid hashing, neighbor maps, and FP16 tap and child gathers for TRELLIS sparse convolutions |
| `speculative.cu` | 5 | Draft masks, GDN rollback, MTP input combine, and GPU PLE gather |
| `swin.cu` | 2 | Swin window attention and patch merging for the BiRefNet backbone |
| `vision.cu` | 27 | VAE spatial and temporal processing, channel LayerNorm, audio convolution and upsampling, and vision QKV packing |
| `w3_bf16.cu` | 12 | W2/W3 expert projections with BF16 activations, mixed neuron-split formats, and Hadamard transforms |
| `w3_fp4.cu` | 43 | Blackwell block-scaled W2/W3 expert projections, compact M=16 and tiled variants, and SwiGLU packing |
| `w3_hadamard.cuh` | 0 | Shared seeded Hadamard transforms for low-bit weight paths |
| `w3_palette.cuh` | 0 | W2/W3 palette decoding helpers |
| `w3_tiles.cuh` | 0 | Shared W2/W3 packed weight tile and scale loads |
| **Total** | **340** | |

## Dispatch and layouts

- Decode uses shape-specific GEMV and small-M Tensor Core kernels. DFlash2 graph replay batches tree rows for target verification. MoE routing, expert tiles, and projection stages communicate through device buffers.
- QSA maps logical positions to 64-token physical pages. K and V occupy separate page storage. The compressed index stays on the GPU. Sparse decode gathers selected cold rows and reads hot pages in place.
- W2/W3 v3 experts store neuron-split gate/up and down banks. GPTQ updates packed weights and scales in the same format. The BF16 and FP4 paths share the packed weight format.
- DiT and VAE operations reuse scratch through stream ordering. SageAttention writes key-mean partials, then reduces them in fixed order while quantizing K.

## CUDA targets

The default build emits `sm_120` and `sm_121` SASS plus `compute_121` PTX for portable modules. Selected modules also emit architecture-specific `sm_120a` and `sm_121a` images for block-scaled instructions. The `w3_fp4`, `dense_a4`, `fp4_prefill`, and `moe_prefill` modules emit only the architecture-specific images. The driver can JIT the generic PTX on a newer GPU.

Set `ION_CUDA_ARCHS` to a semicolon-delimited list such as `86;89;90;120;121`. The highest generic target supplies PTX. `ion info` reports kernel image availability. The autotuner in `crates/kernels/src/autotune.rs` caches measured configurations by GPU, driver, and kernel-image hash and can use NVRTC for shape specialization.
