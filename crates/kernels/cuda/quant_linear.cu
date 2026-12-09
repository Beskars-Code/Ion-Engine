// Native quantized linear kernels (M3 + M4/M5 4-token weight reuse):
// - FP8 E4M3fn block-128 (`Fp8Blockwise`)
// - Blackwell NVFP4 E2M1 + per-16 FP8 E4M3 scale + FP32 tensor scale (`Nvfp4Gemv`)
// - INT4 AWQ group-128 packed weights + FP16 scales + INT4 zero-points (`Int4Awq`)
//
// Each kernel processes up to 4 tokens per warp (`grid.y = ceil(m / 4)`), reading
// and dequantizing every weight row once from DRAM across 4 tokens.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

// OCP FP4 E2M1 signed decode: bit 3 = sign, bits 2..0 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nibble) {
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = MAG[nibble & 7u];
    return (nibble & 8u) ? -val : val;
}

// Decode a packed byte (2 FP4 E2M1 values: low nibble = even, high nibble = odd) into float2.
// Uses Blackwell hardware FP4 conversion intrinsics on `sm_120a`/`sm_121a`, with portable
// LUT fallback on non-`a` targets in the same fatbin.
__device__ __forceinline__ float2 fp4x2_to_float2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed),
        __NV_E2M1
    );
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    return __half22float2(hh);
#else
    return make_float2(fp4_e2m1_to_f32(packed & 0xFu), fp4_e2m1_to_f32(packed >> 4));
#endif
}

// -----------------------------------------------------------------------------
// 1. FP8 E4M3fn block-128 GEMV/GEMM: y[m, n] = x[m, k] @ dequant(W[n, k])^T
// Grid: (ceil(n / 4), ceil(m / 4), 1), Block: (128, 1, 1) -> 4 warps/block, 1 row/warp.
// -----------------------------------------------------------------------------
extern "C" __global__ void ion_fp8_block128_gemv(
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale_inv,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    uint32_t tok0 = blockIdx.y * 4u;
    if (row >= n || tok0 >= m) return;
    uint32_t tile_m = (m - tok0 < 4u) ? (m - tok0) : 4u;

    uint32_t scale_cols = (k + 127u) >> 7;
    const float* row_scales = scale_inv + static_cast<uint64_t>(row >> 7) * scale_cols;
    const uint8_t* w_row = w + static_cast<uint64_t>(row) * k;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool aligned8 = (k >= 8u) && ((k & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x + static_cast<uint64_t>(tok0) * k) & 15u) == 0u);
    if (aligned8) {
        const uint2* w8 = reinterpret_cast<const uint2*>(w_row);
        const uint4* x8_0 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0) * k);
        const uint4* x8_1 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + (tile_m > 1u ? 1u : 0u)) * k);
        const uint4* x8_2 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + (tile_m > 2u ? 2u : 0u)) * k);
        const uint4* x8_3 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + (tile_m > 3u ? 3u : 0u)) * k);
        uint32_t k8 = k >> 3;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint2 wv = w8[i];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float sc = row_scales[(i << 3) >> 7];
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wf[j] = fp8_e4m3_to_f32(wb[j]);
            }
            {
                uint4 xv = x8_0[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float local = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    local += wf[2 * j] * xf.x + wf[2 * j + 1] * xf.y;
                }
                acc[0] += local * sc;
            }
            if (tile_m > 1u) {
                uint4 xv = x8_1[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float local = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    local += wf[2 * j] * xf.x + wf[2 * j + 1] * xf.y;
                }
                acc[1] += local * sc;
            }
            if (tile_m > 2u) {
                uint4 xv = x8_2[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float local = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    local += wf[2 * j] * xf.x + wf[2 * j + 1] * xf.y;
                }
                acc[2] += local * sc;
            }
            if (tile_m > 3u) {
                uint4 xv = x8_3[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float local = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    local += wf[2 * j] * xf.x + wf[2 * j + 1] * xf.y;
                }
                acc[3] += local * sc;
            }
        }
    } else {
        for (uint32_t i = lane; i < k; i += 32u) {
            float wv = fp8_e4m3_to_f32(w_row[i]) * row_scales[i >> 7];
            #pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                if (t < tile_m) {
                    acc[t] += wv * __bfloat162float(x[static_cast<uint64_t>(tok0 + t) * k + i]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        if (t < tile_m) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0u) {
                y[static_cast<uint64_t>(tok0 + t) * n + row] = __float2bfloat16(sum);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Blackwell NVFP4 GEMV/GEMM & BF16 dequant for Tensor-Core prefill:
//    w_packed: [n, k/2] uint8 (2 E2M1 values per byte)
//    block_scales: [n, ceil(k/16)] uint8 FP8 E4M3 (one scale per 16 values along K)
//    tensor_scale: FP32 per-tensor multiplier for rows [0, n/2)
//    tensor_scale_hi: FP32 multiplier for rows [n/2, n) (equals tensor_scale unless split gate_up)
// -----------------------------------------------------------------------------

// Specialized batch-1 NVFP4 decode GEMV: 8 warps/block (256 threads) + shared-memory
// activation caching when `k <= 4096`, zero multi-token branching.
// Grid: (ceil(n / 8), 1, 1), Block: (256, 1, 1).
#include "nvfp4_tile_read.cuh"
template<bool Tiled>
__device__ __forceinline__ void nvfp4_gemv_m1(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ block_scales,
    float tensor_scale,
    float tensor_scale_hi,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t n,
    uint32_t k
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const __nv_bfloat16* x_src = x;
    if (k <= 4096u) {
        if ((k & 7u) == 0u && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(x);
            uint4* dst4 = reinterpret_cast<uint4*>(s_x);
            uint32_t k8 = k >> 3;
            for (uint32_t i = threadIdx.x; i < k8; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
                s_x[i] = x[i];
            }
        }
        __syncthreads();
        x_src = s_x;
    }

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= n) return;

    uint32_t k_packed = (k + 1u) >> 1;
    uint32_t num_groups = (k + 15u) >> 4;
    const uint8_t* w_row = w_packed + static_cast<uint64_t>(row) * k_packed;
    Nvfp4Row<Tiled> weight{w_packed,block_scales,row,k};
    float t_sc = (row < (n >> 1)) ? tensor_scale : tensor_scale_hi;

    float acc = 0.0f;
    bool aligned16 = (k >= 16u) && ((k & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u);
    if (aligned16) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x_src);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            uint2 wv = weight.pair(g);
            uint4 xv0 = x8[2u * g];
            uint4 xv1 = x8[2u * g + 1u];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float sc = weight.scale(g);
            float local = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = fp4x2_to_float2(wb[j]);
                float2 xf = __bfloat1622float2(xp0[j]);
                local = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, local));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = fp4x2_to_float2(wb[4 + j]);
                float2 xf = __bfloat1622float2(xp1[j]);
                local = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, local));
            }
            acc = fmaf(local, sc, acc);
        }
    } else {
        for (uint32_t i = lane; i < k; i += 32u) {
            uint8_t packed = weight.byte(i >> 1);
            uint8_t nib = (i & 1u) ? (packed >> 4) : (packed & 0xFu);
            float wv = fp4_e2m1_to_f32(nib) * weight.scale(i >> 4);
            acc = fmaf(wv, __bfloat162float(x_src[i]), acc);
        }
    }
    float sum = warp_reduce_sum(acc) * t_sc;
    if (lane == 0u) {
        y[row] = __float2bfloat16(sum);
    }
}

// Grid: (ceil(n / 4), ceil(m / 4), 1), Block: (128, 1, 1) -> 4 warps/block, 1 row/warp.
template<uint32_t TileRows, bool Tiled>
__device__ __forceinline__ void nvfp4_gemv_rows(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ block_scales,
    float tensor_scale,
    float tensor_scale_hi,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    uint32_t tok0 = blockIdx.y * TileRows;
    if (row >= n || tok0 >= m) return;
    uint32_t tile_m = min(m - tok0, TileRows);

    uint32_t k_packed = (k + 1u) >> 1;
    uint32_t num_groups = (k + 15u) >> 4;
    const uint8_t* w_row = w_packed + static_cast<uint64_t>(row) * k_packed;
    Nvfp4Row<Tiled> weight{w_packed,block_scales,row,k};
    float t_sc = (row < (n >> 1)) ? tensor_scale : tensor_scale_hi;

    float acc[TileRows] = {};
    bool aligned16 = (k >= 16u) && ((k & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x + static_cast<uint64_t>(tok0) * k) & 15u) == 0u);
    if (aligned16) {
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            uint2 wv = weight.pair(g);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float sc = weight.scale(g) * t_sc;
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wf[j] = fp4x2_to_float2(wb[j]);
            }
            #pragma unroll
            for (uint32_t t = 0; t < TileRows; ++t) {
                if (t < tile_m) {
                    const uint4* row_x = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + t) * k);
                    uint4 xv0 = row_x[2 * g];
                    uint4 xv1 = row_x[2 * g + 1];
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float local = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp0[j]);
                        local = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, local));
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp1[j]);
                        local = fmaf(wf[4 + j].x, xf.x, fmaf(wf[4 + j].y, xf.y, local));
                    }
                    acc[t] = fmaf(local, sc, acc[t]);
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < k; i += 32u) {
            uint8_t packed = weight.byte(i >> 1);
            uint8_t nib = (i & 1u) ? (packed >> 4) : (packed & 0xFu);
            float wv = fp4_e2m1_to_f32(nib) * weight.scale(i >> 4) * t_sc;
            #pragma unroll
            for (uint32_t t = 0; t < TileRows; ++t) {
                if (t < tile_m) {
                    acc[t] = fmaf(wv, __bfloat162float(x[static_cast<uint64_t>(tok0 + t) * k + i]), acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0; t < TileRows; ++t) {
        if (t < tile_m) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0u) {
                y[static_cast<uint64_t>(tok0 + t) * n + row] = __float2bfloat16(sum);
            }
        }
    }
}


#define NV1_ARGS const uint8_t* w,const uint8_t* sc,float ts,float hi,const __nv_bfloat16* x,__nv_bfloat16* y,unsigned n,unsigned k
#define NV_MULT_ARGS const uint8_t* w,const uint8_t* sc,float ts,float hi,const __nv_bfloat16* x,__nv_bfloat16* y,unsigned m,unsigned n,unsigned k
#define NV_ENTRY(NAME,TILED) extern "C" __global__ void NAME(NV1_ARGS){ nvfp4_gemv_m1<TILED>(w,sc,ts,hi,x,y,n,k); }
#define NV_ROWS(NAME,M,TILED) extern "C" __global__ void NAME(NV_MULT_ARGS){ nvfp4_gemv_rows<M,TILED>(w,sc,ts,hi,x,y,m,n,k); }
NV_ENTRY(ion_nvfp4_gemv_m1,false)
NV_ENTRY(ion_nvfp4_tile_gemv_m1,true)
NV_ROWS(ion_nvfp4_gemv,4,false)
NV_ROWS(ion_nvfp4_tile_gemv,4,true)
NV_ROWS(ion_nvfp4_gemv_m8,8,false)
NV_ROWS(ion_nvfp4_tile_gemv_m8,8,true)
// Each CTA projects 16 output channels across at most eight token rows.
// Warps split the inner dimension and combine their FP32 accumulators. The
// tensor scale is applied after the dot product. FP4 * FP8 has an exact BF16
// representation before scaling. Only accumulation order differs from GEMV.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
static __device__ __forceinline__ unsigned nvfp4_bf16_pair(unsigned packed, float scale) {
    const float2 v = fp4x2_to_float2(static_cast<uint8_t>(packed));
    const __nv_bfloat162 pair = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    return reinterpret_cast<const unsigned &>(pair);
}
static __device__ __forceinline__ void mma_bf16_16x8(float (&sum)[4], unsigned a0, unsigned a1, unsigned a2,
                                                     unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Each HyperConnections projection warp covers 16 rows, eight tokens,
// and one 128-column FP8 scaling group. The BF16 operands represent the FP8
// codes exactly, so a single FP32 scale applies to each completed group.
__device__ __forceinline__ unsigned hc_pair(unsigned fp8) {
    const auto pair = __floats2bfloat162_rn(fp8_e4m3_to_f32(uint8_t(fp8)),
                                           fp8_e4m3_to_f32(uint8_t(fp8 >> 8)));
    return reinterpret_cast<const unsigned&>(pair);
}
template<unsigned K, unsigned N, unsigned Groups>
__device__ __forceinline__ void hc_fp8_mma(const uint8_t* w, const float* scales,
                           const __nv_bfloat16* x, __nv_bfloat16* y, float* partial) {
    constexpr unsigned blocks = K / 128;
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned tile = warp / (blocks / Groups), part = warp % (blocks / Groups);
    if (tile >= N / 16) return;
    const unsigned lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
    const unsigned lo = tile * 16 + group, hi = lo + 8;
    float acc[4] = {};
    for (unsigned block = part * Groups; block < (part + 1) * Groups; ++block) {
        float dot[4] = {};
        #pragma unroll
        for (unsigned j = 0; j < 128; j += 32) {
            unsigned col = block * 128 + j + pair * 8;
            const uint2 wa = *reinterpret_cast<const uint2*>(w + lo * K + col);
            const uint2 wb = *reinterpret_cast<const uint2*>(w + hi * K + col);
            const uint4 b = *reinterpret_cast<const uint4*>(x + group * K + col);
            mma_bf16_16x8(dot, hc_pair(wa.x), hc_pair(wb.x),
                          hc_pair(wa.x >> 16), hc_pair(wb.x >> 16), b.x, b.y);
            mma_bf16_16x8(dot, hc_pair(wa.y), hc_pair(wb.y),
                          hc_pair(wa.y >> 16), hc_pair(wb.y >> 16), b.z, b.w);
        }
        float scale = scales[(lo / 128) * blocks + block];
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(dot[i], scale, acc[i]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned pos = (2 * pair + (i % 2)) * N + (i >= 2 ? hi : lo);
        if constexpr (Groups == blocks) y[pos] = __float2bfloat16(acc[i]);
        else partial[part * 8 * N + pos] = acc[i];
    }
}

extern "C" __global__ void ion_fp8_hc_up8(const uint8_t* w, const float* scales,
                                          const __nv_bfloat16* x, __nv_bfloat16* y) {
    hc_fp8_mma<256, 8192, 2>(w, scales, x, y, nullptr);
}
extern "C" __global__ void ion_fp8_hc_down8(const uint8_t* w, const float* scales,
                                            const __nv_bfloat16* x, float* partial) {
    hc_fp8_mma<8192, 256, 1>(w, scales, x, nullptr, partial);
}
extern "C" __global__ void ion_fp8_hc_down8_reduce(const float* partial, __nv_bfloat16* y) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (unsigned block = 0; block < 64; ++block) sum += partial[block * 8 * 256 + pos];
    y[pos] = __float2bfloat16(sum);
}
enum class MatrixStorage { RowMajor, Planes, Interleaved };

template<MatrixStorage Layout>
__device__ __forceinline__ void nvfp4_mma8(const uint8_t *w, const uint8_t *scales, float tensor_scale,
                                          float tensor_scale_hi, const __nv_bfloat16 *x, __nv_bfloat16 *y,
                                          unsigned m, unsigned n, unsigned k) {
    const unsigned tok0 = blockIdx.y * 8u;
    if (tok0 >= m) return;
    const unsigned tile_m = (m - tok0 < 8u) ? (m - tok0) : 8u;
    const unsigned lane = threadIdx.x % 32;
    const unsigned tile = blockIdx.x;
    const unsigned slice = threadIdx.x / 32, slices = blockDim.x / 32;
    const unsigned group = lane / 4, part = lane % 4;
    const unsigned low = tile * 16 + group, high = low + 8;
    // Dispatch requires n divisible by 16 and k divisible by 32.
    const unsigned token_low = tok0 + 2 * part, token_high = token_low + 1;
    const unsigned kw = k / 8, ks = k / 16;
    const uint32_t *w_lo = reinterpret_cast<const uint32_t *>(w) + size_t(low) * kw;
    const uint32_t *w_hi = reinterpret_cast<const uint32_t *>(w) + size_t(high) * kw;
    const uint4 *x_row = reinterpret_cast<const uint4 *>(x) + size_t(tok0 + group) * kw;
    float sum[4] = {};
    for (unsigned pack = part + 4 * slice; pack < kw; pack += 4 * slices) {
        uint32_t a, b;
        float ls, hs;
        if constexpr (Layout == MatrixStorage::RowMajor) {
            a = w_lo[pack];
            b = w_hi[pack];
            ls = fp8_e4m3_to_f32(scales[size_t(low) * ks + pack / 2]);
            hs = fp8_e4m3_to_f32(scales[size_t(high) * ks + pack / 2]);
        } else {
            const size_t index = size_t(tile) * (k / 32) + pack / 4;
            const uint8_t* tile_weights = w + index * (Layout == MatrixStorage::Planes ? 256 : 288);
            const uint8_t* tile_scales = Layout == MatrixStorage::Planes ? scales + 32 * index : tile_weights + 256;
            const uint2 fragment = reinterpret_cast<const uint2*>(tile_weights)[lane];
            const unsigned pair = reinterpret_cast<const uint16_t*>(tile_scales)[lane / 2];
            a = fragment.x;
            b = fragment.y;
            ls = fp8_e4m3_to_f32(pair & 255);
            hs = fp8_e4m3_to_f32(pair >> 8);
        }
        uint4 in = group < tile_m ? x_row[pack] : make_uint4(0, 0, 0, 0);
        mma_bf16_16x8(sum, nvfp4_bf16_pair(a, ls), nvfp4_bf16_pair(b, hs), nvfp4_bf16_pair(a >> 8, ls),
                      nvfp4_bf16_pair(b >> 8, hs), in.x, in.y);
        mma_bf16_16x8(sum, nvfp4_bf16_pair(a >> 16, ls), nvfp4_bf16_pair(b >> 16, hs),
                      nvfp4_bf16_pair(a >> 24, ls), nvfp4_bf16_pair(b >> 24, hs), in.z, in.w);
    }
    extern __shared__ float shared[];
    if (slices > 1) {
        if (slice) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                shared[(slice * 4 + i) * 32 + lane] = sum[i];
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1; j < slices; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++)
                sum[i] += shared[(j * 4 + i) * 32 + lane];
        }
    }
    float ls = low < n / 2 ? tensor_scale : tensor_scale_hi;
    float hs = high < n / 2 ? tensor_scale : tensor_scale_hi;
    if (token_low < m) {
        y[size_t(token_low) * n + low] = __float2bfloat16(sum[0] * ls);
        y[size_t(token_low) * n + high] = __float2bfloat16(sum[2] * hs);
    }
    if (token_high < m) {
        y[size_t(token_high) * n + low] = __float2bfloat16(sum[1] * ls);
        y[size_t(token_high) * n + high] = __float2bfloat16(sum[3] * hs);
    }
}

#define NV_MMA(NAME,LAYOUT) extern "C" __global__ void NAME(NV_MULT_ARGS) { \
    nvfp4_mma8<MatrixStorage::LAYOUT>(w,sc,ts,hi,x,y,m,n,k); \
}
NV_MMA(ion_nvfp4_mma8, RowMajor)
NV_MMA(ion_nvfp4_tile_mma_planes, Planes)
NV_MMA(ion_nvfp4_tile_mma_interleaved, Interleaved)

// Single-pass weight-reusing Tensor-Core NVFP4 GEMM for M in 9..=16 (e.g. M=16 speculative trees):
// reads each weight block ONCE from VRAM and runs two m16n8k16 MMAs across token rows 0..8 and 8..m.
template<MatrixStorage Layout>
__device__ __forceinline__ void nvfp4_mma16(const uint8_t *w, const uint8_t *scales, float tensor_scale,
                                            float tensor_scale_hi, const __nv_bfloat16 *x, __nv_bfloat16 *y,
                                            unsigned m, unsigned n, unsigned k) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned tile = blockIdx.x;
    const unsigned slice = threadIdx.x / 32, slices = blockDim.x / 32;
    const unsigned group = lane / 4, part = lane % 4;
    const unsigned low = tile * 16 + group, high = low + 8;
    const unsigned kw = k / 8, ks = k / 16;
    const uint32_t *w_lo = reinterpret_cast<const uint32_t *>(w) + size_t(low) * kw;
    const uint32_t *w_hi = reinterpret_cast<const uint32_t *>(w) + size_t(high) * kw;
    const uint4 *x_row0 = reinterpret_cast<const uint4 *>(x) + size_t(group) * kw;
    const uint4 *x_row1 = reinterpret_cast<const uint4 *>(x) + size_t(8u + group) * kw;
    const bool has_hi = (8u + group) < m;
    float sum0[4] = {};
    float sum1[4] = {};
    for (unsigned pack = part + 4 * slice; pack < kw; pack += 4 * slices) {
        uint32_t a, b;
        float ls, hs;
        if constexpr (Layout == MatrixStorage::RowMajor) {
            a = w_lo[pack];
            b = w_hi[pack];
            ls = fp8_e4m3_to_f32(scales[size_t(low) * ks + pack / 2]);
            hs = fp8_e4m3_to_f32(scales[size_t(high) * ks + pack / 2]);
        } else {
            const size_t index = size_t(tile) * (k / 32) + pack / 4;
            const uint8_t* tile_weights = w + index * (Layout == MatrixStorage::Planes ? 256 : 288);
            const uint8_t* tile_scales = Layout == MatrixStorage::Planes ? scales + 32 * index : tile_weights + 256;
            const uint2 fragment = reinterpret_cast<const uint2*>(tile_weights)[lane];
            const unsigned pair = reinterpret_cast<const uint16_t*>(tile_scales)[lane / 2];
            a = fragment.x;
            b = fragment.y;
            ls = fp8_e4m3_to_f32(pair & 255);
            hs = fp8_e4m3_to_f32(pair >> 8);
        }
        const unsigned p0 = nvfp4_bf16_pair(a, ls), q0 = nvfp4_bf16_pair(b, hs);
        const unsigned p1 = nvfp4_bf16_pair(a >> 8, ls), q1 = nvfp4_bf16_pair(b >> 8, hs);
        const unsigned p2 = nvfp4_bf16_pair(a >> 16, ls), q2 = nvfp4_bf16_pair(b >> 16, hs);
        const unsigned p3 = nvfp4_bf16_pair(a >> 24, ls), q3 = nvfp4_bf16_pair(b >> 24, hs);
        uint4 in0 = x_row0[pack];
        mma_bf16_16x8(sum0, p0, q0, p1, q1, in0.x, in0.y);
        mma_bf16_16x8(sum0, p2, q2, p3, q3, in0.z, in0.w);
        uint4 in1 = has_hi ? x_row1[pack] : make_uint4(0, 0, 0, 0);
        mma_bf16_16x8(sum1, p0, q0, p1, q1, in1.x, in1.y);
        mma_bf16_16x8(sum1, p2, q2, p3, q3, in1.z, in1.w);
    }
    extern __shared__ float shared[];
    if (slices > 1) {
        if (slice) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                shared[(slice * 8 + i) * 32 + lane] = sum0[i];
                shared[(slice * 8 + 4 + i) * 32 + lane] = sum1[i];
            }
        }
        __syncthreads();
        if (slice) return;
        for (unsigned j = 1; j < slices; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                sum0[i] += shared[(j * 8 + i) * 32 + lane];
                sum1[i] += shared[(j * 8 + 4 + i) * 32 + lane];
            }
        }
    }
    float ls = low < n / 2 ? tensor_scale : tensor_scale_hi;
    float hs = high < n / 2 ? tensor_scale : tensor_scale_hi;
    const unsigned t0 = 2 * part, t1 = t0 + 1;
    y[size_t(t0) * n + low] = __float2bfloat16(sum0[0] * ls);
    y[size_t(t0) * n + high] = __float2bfloat16(sum0[2] * hs);
    y[size_t(t1) * n + low] = __float2bfloat16(sum0[1] * ls);
    y[size_t(t1) * n + high] = __float2bfloat16(sum0[3] * hs);
    if (8u + t0 < m) {
        y[size_t(8u + t0) * n + low] = __float2bfloat16(sum1[0] * ls);
        y[size_t(8u + t0) * n + high] = __float2bfloat16(sum1[2] * hs);
    }
    if (8u + t1 < m) {
        y[size_t(8u + t1) * n + low] = __float2bfloat16(sum1[1] * ls);
        y[size_t(8u + t1) * n + high] = __float2bfloat16(sum1[3] * hs);
    }
}

#define NV_MMA16(NAME,LAYOUT) extern "C" __global__ void NAME(NV_MULT_ARGS) { \
    nvfp4_mma16<MatrixStorage::LAYOUT>(w,sc,ts,hi,x,y,m,n,k); \
}
NV_MMA16(ion_nvfp4_mma16, RowMajor)
NV_MMA16(ion_nvfp4_tile_mma16_planes, Planes)
NV_MMA16(ion_nvfp4_tile_mma16_interleaved, Interleaved)
#endif

// Fast coalesced NVFP4 -> BF16 dequantizer for cuBLASLt Tensor-Core prefill (`k` even).
// Grid: (ceil(n * (k / 2) / 256), 1, 1), Block: (256, 1, 1).
template<bool Tiled>
__device__ __forceinline__ void nvfp4_dequant_bf16(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ block_scales,
    float tensor_scale,
    float tensor_scale_hi,
    __nv_bfloat162* __restrict__ out_bf16_pairs,
    uint32_t n,
    uint32_t k
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t k_pairs = k >> 1;
    uint64_t total_pairs = static_cast<uint64_t>(n) * k_pairs;
    if (idx >= total_pairs) return;
    uint32_t row = static_cast<uint32_t>(idx / k_pairs);
    uint32_t pair_col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * k_pairs);
    Nvfp4Row<Tiled> weight{w_packed,block_scales,row,k};
    float t_sc = (row < (n >> 1)) ? tensor_scale : tensor_scale_hi;
    float sc = weight.scale(pair_col >> 3) * t_sc;
    float2 v = fp4x2_to_float2(weight.byte(pair_col));
    out_bf16_pairs[idx] = __floats2bfloat162_rn(v.x * sc, v.y * sc);
}


#define NV_DEQUANT(NAME,TILED) extern "C" __global__ void NAME(const uint8_t* w,const uint8_t* sc,float ts,float hi,__nv_bfloat162* y,unsigned n,unsigned k){ nvfp4_dequant_bf16<TILED>(w,sc,ts,hi,y,n,k); }
NV_DEQUANT(ion_nvfp4_dequant_bf16,false)
NV_DEQUANT(ion_nvfp4_tile_dequant_bf16,true)
// Fast coalesced FP8 block-128 -> BF16 dequantizer for cuBLASLt Tensor-Core prefill.
// Grid: (ceil(n * k / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_fp8_block128_dequant_bf16(
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t n,
    uint32_t k
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n) * k;
    if (idx >= total) return;
    uint32_t row = static_cast<uint32_t>(idx / k);
    uint32_t col = static_cast<uint32_t>(idx - static_cast<uint64_t>(row) * k);
    uint32_t scale_cols = (k + 127u) >> 7;
    float sc = scale_inv[static_cast<uint64_t>(row >> 7) * scale_cols + (col >> 7)];
    out_bf16[idx] = __float2bfloat16(fp8_e4m3_to_f32(w[idx]) * sc);
}

// -----------------------------------------------------------------------------
// 3. INT4 AWQ group-128 GEMV/GEMM (Ampere+ fallback):
//    qweight: [n, k/8] uint32 (8 unsigned 4-bit weights per word along K)
//    scales:  [n, ceil(k/128)] __half
//    qzeros:  [n, ceil(k/128)] uint8 (4-bit zero-point per group)
// Grid: (ceil(n / 4), ceil(m / 4), 1), Block: (128, 1, 1) -> 4 warps/block, 1 row/warp.
// -----------------------------------------------------------------------------
extern "C" __global__ void ion_awq_int4_gemv(
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ qzeros,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    uint32_t tok0 = blockIdx.y * 4u;
    if (row >= n || tok0 >= m) return;
    uint32_t tile_m = (m - tok0 < 4u) ? (m - tok0) : 4u;

    uint32_t k_words = (k + 7u) >> 3;
    uint32_t num_groups = (k + 127u) >> 7;
    const uint32_t* w_row = qweight + static_cast<uint64_t>(row) * k_words;
    const __half* sc_row = scales + static_cast<uint64_t>(row) * num_groups;
    const uint8_t* zp_row = qzeros + static_cast<uint64_t>(row) * num_groups;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t w_idx = lane; w_idx < k_words; w_idx += 32u) {
        uint32_t packed = w_row[w_idx];
        uint32_t col0 = w_idx << 3;
        uint32_t grp = col0 >> 7;
        float sc = __half2float(sc_row[grp]);
        float zp = static_cast<float>(zp_row[grp] & 0xFu);
        float wv[8];
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            wv[j] = (static_cast<float>((packed >> (4u * j)) & 0xFu) - zp) * sc;
        }
        #pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            if (t < tile_m) {
                const __nv_bfloat16* x_row = x + static_cast<uint64_t>(tok0 + t) * k;
                float local = 0.0f;
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    uint32_t col = col0 + j;
                    if (col < k) {
                        local += wv[j] * __bfloat162float(x_row[col]);
                    }
                }
                acc[t] += local;
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        if (t < tile_m) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0u) {
                y[static_cast<uint64_t>(tok0 + t) * n + row] = __float2bfloat16(sum);
            }
        }
    }
}
