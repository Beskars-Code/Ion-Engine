#pragma once
#include "w3_hadamard.cuh"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

// Activation packing and the PTX mma.sync.aligned.m16n8k64.row.col block-scale layout.
// https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-for-mma
static __device__ __forceinline__ float positive_scale(unsigned char b) {
    __nv_fp8_e4m3 s;
    s.__x = b;
    return (float)s;
}

static __device__ __forceinline__ size_t nvfp4_scale_offset(unsigned row, unsigned col, unsigned cols) {
    const size_t tile = static_cast<size_t>(row / 128) * cols + (col & ~3u);
    return tile * 128 + (row % 32) * 16 + ((row / 32) % 4) * 4 + col % 4;
}

template <bool Residual, unsigned Passes = Residual ? 2 : 1, bool TiledScales = false>
static __device__ __forceinline__ void pack_impl(const __nv_bfloat16 *x, unsigned *values,
                                                 unsigned char *scales, float *row_scale,
                                                 unsigned m, unsigned k) {
    __shared__ float warp_max[8];
    unsigned row = blockIdx.x, t = threadIdx.x, lane = t % 32, group = t / 32;
    const unsigned scale_cols = k / 16;
    [[maybe_unused]] const size_t scale_stride = static_cast<size_t>((m + 127) & ~127u) * scale_cols;
    if constexpr (TiledScales) {
        if (row >= m) {
            for (unsigned col = t; col < scale_cols; col += blockDim.x) {
                const size_t offset = nvfp4_scale_offset(row, col, scale_cols);
#pragma unroll
                for (unsigned pass = 0; pass < Passes; ++pass)
                    scales[offset + pass * scale_stride] = 0;
            }
            return;
        }
    }
    const __nv_bfloat162 *src = (const __nv_bfloat162 *)(x + (size_t)row * k);
    float max_abs = 0;
    for (unsigned i = t; i < k / 2; i += blockDim.x) {
        float2 a = __bfloat1622float2(src[i]);
        max_abs = fmaxf(max_abs, fmaxf(fabsf(a.x), fabsf(a.y)));
    }
    for (unsigned w = 16; w; w /= 2)
        max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, w));
    if (lane == 0)
        warp_max[group] = max_abs;
    __syncthreads();
    if (group == 0) {
        max_abs = lane < 8 ? warp_max[lane] : 0.0f;
        for (unsigned w = 4; w; w /= 2)
            max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, w));
        if (lane == 0) {
            float scale = max_abs == 0 ? 1.0f : fmaxf(max_abs * (1.0f / 2688.0f), 1e-35f);
            row_scale[row] = scale;
            warp_max[0] = 1.0f / scale;
        }
    }
    __syncthreads();
    float inv = warp_max[0];
    values += (size_t)row * k / 8;
    if constexpr (!TiledScales)
        scales += (size_t)row * k / 16;
    for (unsigned base = 0; base < k / 2; base += blockDim.x) {
        unsigned i = base + t;
        bool valid = i < k / 2;
        float2 v = valid ? __bfloat1622float2(src[i]) : make_float2(0, 0);
        v.x *= inv;
        v.y *= inv;
#pragma unroll
        for (unsigned pass = 0; pass < Passes; ++pass) {
            float mx = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
            for (unsigned w = 4; w; w /= 2)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, w, 8));
            unsigned char sb = __nv_fp8_e4m3(mx * (1.0f / 6.0f)).__x;
            float sf = positive_scale(sb);
            float ri = sf > 0 ? 1.0f / sf : 0.0f;
            unsigned a = __nv_cvt_float2_to_fp4x2(make_float2(v.x * ri, v.y * ri), __NV_E2M1,
                                                  cudaRoundNearest);
            if (pass + 1 < Passes) {
                __half2_raw dq = __nv_cvt_fp4x2_to_halfraw2(a, __NV_E2M1);
                float2 f = __half22float2(*reinterpret_cast<__half2 *>(&dq));
                v.x -= sf * f.x;
                v.y -= sf * f.y;
            }
            unsigned shift = (lane % 4) * 8;
            unsigned p = a << shift;
            p |= __shfl_xor_sync(0xffffffff, p, 1, 4);
            p |= __shfl_xor_sync(0xffffffff, p, 2, 4);
            if (valid && lane % 4 == 0)
                values[pass * (size_t)m * k / 8 + i / 4] = p;
            if (valid && lane % 8 == 0) {
                if constexpr (TiledScales) {
                    scales[pass * scale_stride + nvfp4_scale_offset(row, i / 8, scale_cols)] = sb;
                } else {
                    scales[pass * (size_t)m * k / 16 + i / 8] = sb;
                }
            }
        }
    }
}

#define PACK_ARGS                                                                                  \
    const __nv_bfloat16 *x, unsigned *values, unsigned char *scales, float *tensor, unsigned m,    \
        unsigned k
extern "C" __global__ void ion_pack_a4(PACK_ARGS) {
    pack_impl<false>(x, values, scales, tensor, m, k);
}
extern "C" __global__ void ion_pack_a4r(PACK_ARGS) {
    pack_impl<true>(x, values, scales, tensor, m, k);
}

// Fused orthogonal Q_in (H_2048 * D_in / sqrt(2048)) + 2-pass residual FP4 activation pack for K=2048.
// Grid: (m, 1, 1), Block: (256, 1, 1). Uses 8 KiB shared memory and 0 extra launches.
extern "C" __global__ void ion_pack_a4r_h2048(PACK_ARGS) {
    __shared__ float smem[2048];
    __shared__ float warp_max[8];
    const unsigned row = blockIdx.x, t = threadIdx.x, lane = t & 31u, group = t >> 5;
    float max_abs = ion_hadamard_2048_to_smem(x + static_cast<size_t>(row) * 2048u, smem);
#pragma unroll
    for (unsigned w = 16u; w; w >>= 1)
        max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, w));
    if (lane == 0u)
        warp_max[group] = max_abs;
    __syncthreads();
    if (group == 0u) {
        max_abs = lane < 8u ? warp_max[lane] : 0.0f;
#pragma unroll
        for (unsigned w = 4u; w; w >>= 1)
            max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, w));
        if (lane == 0u) {
            float scale = max_abs == 0.0f ? 1.0f : fmaxf(max_abs * (1.0f / 2688.0f), 1e-35f);
            tensor[row] = scale;
            warp_max[0] = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv = warp_max[0];
    values += static_cast<size_t>(row) * (2048u / 8u);
    scales += static_cast<size_t>(row) * (2048u / 16u);
    for (unsigned base = 0u; base < 1024u; base += 256u) {
        const unsigned i = base + t;
        float2 v = make_float2(smem[2u * i] * inv, smem[2u * i + 1u] * inv);
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            float mx = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
            for (unsigned w = 4u; w; w >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w, 8));
            const unsigned char sb = __nv_fp8_e4m3(mx * (1.0f / 6.0f)).__x;
            const float sf = positive_scale(sb);
            const float ri = sf > 0.0f ? 1.0f / sf : 0.0f;
            const unsigned a = __nv_cvt_float2_to_fp4x2(make_float2(v.x * ri, v.y * ri),
                                                        __NV_E2M1, cudaRoundNearest);
            if (pass == 0u) {
                const __half2_raw dq = __nv_cvt_fp4x2_to_halfraw2(a, __NV_E2M1);
                const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&dq));
                v.x -= sf * f.x;
                v.y -= sf * f.y;
            }
            const unsigned shift = (lane & 3u) * 8u;
            unsigned p = a << shift;
            p |= __shfl_xor_sync(0xffffffffu, p, 1, 4);
            p |= __shfl_xor_sync(0xffffffffu, p, 2, 4);
            if ((lane & 3u) == 0u)
                values[pass * static_cast<size_t>(m) * (2048u / 8u) + (i >> 2)] = p;
            if ((lane & 7u) == 0u)
                scales[pass * static_cast<size_t>(m) * (2048u / 16u) + (i >> 3)] = sb;
        }
    }
}

// For PTX scale_vec::4X, lane group*4 supplies row group of each scale matrix.
// Lane group*4+1 supplies A row group+8. Each word contains four group16 scales.
static __device__ __forceinline__ void dot(float (&sum)[4], unsigned a0, unsigned a1, unsigned a2,
                                           unsigned a3, unsigned b0, unsigned b1, unsigned sa,
                                           unsigned sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1."
        "f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10,{0,0},%11,{0,0};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

static __device__ __forceinline__ void pack_a4r_512(
    float2 v, unsigned *values, unsigned char *scales, float *row_scale, unsigned m,
    unsigned row, unsigned t, unsigned lane, unsigned group, float *warp_max
) {
    float max_abs = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (unsigned w = 16u; w; w >>= 1)
        max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, w));
    if (lane == 0u)
        warp_max[group] = max_abs;
    __syncthreads();
    if (group == 0u) {
        max_abs = lane < 8u ? warp_max[lane] : 0.0f;
#pragma unroll
        for (unsigned w = 4u; w; w >>= 1)
            max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, w));
        if (lane == 0u) {
            float scale = max_abs == 0.0f ? 1.0f : fmaxf(max_abs * (1.0f / 2688.0f), 1e-35f);
            row_scale[row] = scale;
            warp_max[0] = 1.0f / scale;
        }
    }
    __syncthreads();
    float inv = warp_max[0];
    v.x *= inv;
    v.y *= inv;

    constexpr unsigned k = 512u;
    values += (size_t)row * (k / 8u);
    scales += (size_t)row * (k / 16u);
#pragma unroll
    for (unsigned pass = 0u; pass < 2u; ++pass) {
        float mx = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (unsigned w = 4u; w; w >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w, 8));
        unsigned char sb = __nv_fp8_e4m3(mx * (1.0f / 6.0f)).__x;
        float sf = positive_scale(sb);
        float ri = sf > 0.0f ? 1.0f / sf : 0.0f;
        unsigned a = __nv_cvt_float2_to_fp4x2(make_float2(v.x * ri, v.y * ri), __NV_E2M1,
                                              cudaRoundNearest);
        if (pass == 0u) {
            __half2_raw dq = __nv_cvt_fp4x2_to_halfraw2(a, __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<__half2 *>(&dq));
            v.x -= sf * f.x;
            v.y -= sf * f.y;
        }
        unsigned shift = (lane & 3u) * 8u;
        unsigned p = a << shift;
        p |= __shfl_xor_sync(0xffffffffu, p, 1, 4);
        p |= __shfl_xor_sync(0xffffffffu, p, 2, 4);
        if ((lane & 3u) == 0u)
            values[pass * (size_t)m * (k / 8u) + (t >> 2)] = p;
        if ((lane & 7u) == 0u)
            scales[pass * (size_t)m * (k / 16u) + (t >> 3)] = sb;
    }
}
