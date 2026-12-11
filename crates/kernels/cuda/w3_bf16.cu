#include "w3_hadamard.cuh"
#include "w3_palette.cuh"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

// The low seven bits of each tile scale encode unsigned E4M3; the high
// bit selects the version-specific E2M1 palette for this row and group.
static __device__ __forceinline__ float positive_scale(unsigned char value) {
    __nv_fp8_e4m3 scale;
    scale.__x = value;
    return static_cast<float>(scale);
}

// One warp computes a BF16-input projection row directly from the resident W3 bank.
// The interleaved low bit in each of three planes reconstructs the fourth word.
template <bool V2, unsigned K, unsigned OUT>
__device__ __forceinline__ float w3_dot(const unsigned *bank, unsigned row,
                                        const __nv_bfloat16 *x) {
    constexpr unsigned chunks = K / 64, tiles = OUT / 16 * chunks;
    const unsigned lane = threadIdx.x % 32, grp = (row % 8) * 4;
    const auto *flags = reinterpret_cast<const unsigned char *>(bank + tiles * 96);
    float sum = 0.f;
    for (unsigned word = lane; word < K / 8; word += 32) {
        const unsigned tile = (row / 16) * chunks + word / 8;
        const unsigned quadrant = (row % 16 >= 8) + 2 * ((word % 8) >= 4);
        const unsigned *src = bank + tile * 96 + grp + word % 4;
        const unsigned flag = flags[tile * 16 + row % 16];
        unsigned q = quadrant == 3
                         ? ((src[0] & 0x11111111u) << 1) | ((src[32] & 0x11111111u) << 2) |
                               ((src[64] & 0x11111111u) << 3)
                         : src[quadrant * 32] & 0xeeeeeeeeu;
        q = w3_expand<V2>(q, (flag >> 7) * 0x11111111u);
        const auto xv = *reinterpret_cast<const uint4 *>(x + word * 8);
        const unsigned pairs[4] = {xv.x, xv.y, xv.z, xv.w};
        float partial = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2((q >> (8 * j)) & 255u, __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
            float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pairs[j]));
            partial = fmaf(f.x, v.x, partial);
            partial = fmaf(f.y, v.y, partial);
        }
        sum = fmaf(partial, positive_scale(flag & 127) * (1.f / 512.f), sum);
    }
#pragma unroll
    for (int off = 16; off; off /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    return sum;
}

static __device__ __forceinline__ bool skip_bf16_route(
    unsigned expert, unsigned row, __nv_bfloat16* activation
) {
    if (expert != 0xFFFFFFFFu) return false;
    if ((threadIdx.x & 31u) == 0u) {
        activation[blockIdx.y * 512u + row] = __float2bfloat16_rn(0.0f);
    }
    return true;
}

template <bool V2>
static __device__ __forceinline__ void project_gate16(const unsigned long long *experts,
                                                      const unsigned *ids, const __nv_bfloat16 *x,
                                                      __nv_bfloat16 *out) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned expert = ids[route];
    if (skip_bf16_route(expert, row, out)) return;
    const auto *bank = reinterpret_cast<const unsigned *>(experts[expert]);
    x += (route / 8) * 2048;
    float g = w3_dot<V2, 2048, 512>(bank, row, x),
          u = w3_dot<V2, 2048, 512>(bank + 409600 / 4, row, x);
    if (threadIdx.x % 32 == 0) {
        g = __bfloat162float(__float2bfloat16_rn(g));
        u = __bfloat162float(__float2bfloat16_rn(u));
        out[route * 512 + row] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
    }
}

template <bool V2>
static __device__ __forceinline__ void project_down16(const unsigned long long *experts,
                                                      const unsigned *ids, const __nv_bfloat16 *x,
                                                      __nv_bfloat16 *out) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned expert = ids[route];
    if (expert == 0xFFFFFFFFu) return;
    const auto *bank = reinterpret_cast<const unsigned *>(experts[expert]);
    const float sum = w3_dot<V2, 512, 2048>(bank, row, x + route * 512);
    if (threadIdx.x % 32 == 0)
        out[route * 2048 + row] = __float2bfloat16_rn(sum);
}

template <unsigned K, unsigned OUT>
__device__ __forceinline__ float w2_dot(const unsigned *bank, unsigned row,
                                        const __nv_bfloat16 *x) {
    constexpr unsigned chunks = K / 64, tiles = OUT / 16 * chunks;
    const unsigned lane = threadIdx.x % 32, grp = (row % 8) * 4;
    const auto *flags = reinterpret_cast<const unsigned char *>(bank + tiles * 64);
    float sum = 0.f;
    for (unsigned word = lane; word < K / 8; word += 32) {
        const unsigned tile = (row / 16) * chunks + word / 8;
        const unsigned quadrant = (row % 16 >= 8) + 2 * ((word % 8) >= 4);
        const unsigned *src = bank + tile * 64 + grp + word % 4;
        const unsigned flag = flags[tile * 16 + row % 16];
        unsigned raw2 = (src[(quadrant & 1u) * 32u] >> (quadrant & 2u)) & 0x33333333u;
        unsigned q = w2_expand(raw2, (flag >> 7) * 0x11111111u);
        const auto xv = *reinterpret_cast<const uint4 *>(x + word * 8);
        const unsigned pairs[4] = {xv.x, xv.y, xv.z, xv.w};
        float partial = 0.f;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2((q >> (8 * j)) & 255u, __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
            float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pairs[j]));
            partial = fmaf(f.x, v.x, partial);
            partial = fmaf(f.y, v.y, partial);
        }
        sum = fmaf(partial, positive_scale(flag & 127) * (1.f / 512.f), sum);
    }
#pragma unroll
    for (int off = 16; off; off /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    return sum;
}

#define ARGS                                                                                       \
    const unsigned long long *experts, const unsigned *ids, const __nv_bfloat16 *x,                \
        __nv_bfloat16 *out
extern "C" __global__ void w3_gate16(ARGS) { project_gate16<false>(experts, ids, x, out); }
extern "C" __global__ void w3_gate16_v2(ARGS) { project_gate16<true>(experts, ids, x, out); }
extern "C" __global__ void w3_down16(ARGS) { project_down16<false>(experts, ids, x, out); }
extern "C" __global__ void w3_down16_v2(ARGS) { project_down16<true>(experts, ids, x, out); }
extern "C" __global__ void w2_gate16(ARGS) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned expert = ids[route];
    if (skip_bf16_route(expert, row, out)) return;
    const auto *bank = reinterpret_cast<const unsigned *>(experts[expert]);
    x += (route / 8) * 2048;
    float g = w2_dot<2048, 512>(bank, row, x),
          u = w2_dot<2048, 512>(bank + 278528 / 4, row, x);
    if (threadIdx.x % 32 == 0) {
        g = __bfloat162float(__float2bfloat16_rn(g));
        u = __bfloat162float(__float2bfloat16_rn(u));
        out[route * 512 + row] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
    }
}
extern "C" __global__ void w2_down16(ARGS) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned expert = ids[route];
    if (expert == 0xFFFFFFFFu) return;
    const auto *bank = reinterpret_cast<const unsigned *>(experts[expert]);
    const float sum = w2_dot<512, 2048>(bank, row, x + route * 512);
    if (threadIdx.x % 32 == 0)
        out[route * 2048 + row] = __float2bfloat16_rn(sum);
}

static __device__ __forceinline__ float wns_gate_dot(const unsigned *bank, unsigned s, unsigned row,
                                                     const __nv_bfloat16 *x, float bank_scale) {
    const unsigned lane = threadIdx.x & 31u, grp = (row & 7u) * 4u, rt = row >> 4;
    const bool is_w3 = rt < s * 4u;
    const unsigned *wb = is_w3 ? bank : (bank + s * 12800u);
    const auto *flags = reinterpret_cast<const unsigned char *>(
        is_w3 ? (wb + s * 12288u) : (wb + (8u - s) * 8192u));
    const unsigned tile_base = (is_w3 ? rt : (rt - s * 4u)) * 32u;
    float sum = 0.f;
    for (unsigned word = lane; word < 2048u / 8u; word += 32u) {
        const unsigned tile = tile_base + (word >> 3);
        const unsigned quadrant = ((row & 15u) >= 8u) + 2u * ((word & 7u) >= 4u);
        const unsigned flag = flags[tile * 16u + (row & 15u)];
        unsigned q;
        if (is_w3) {
            const unsigned *src = wb + tile * 96u + grp + (word & 3u);
            q = quadrant == 3u
                    ? ((src[0] & 0x11111111u) << 1) | ((src[32] & 0x11111111u) << 2) |
                          ((src[64] & 0x11111111u) << 3)
                    : src[quadrant * 32u] & 0xeeeeeeeeu;
            q = w3_expand<true>(q, (flag >> 7) * 0x11111111u);
        } else {
            const unsigned *src = wb + tile * 64u + grp + (word & 3u);
            unsigned raw2 = (src[(quadrant & 1u) * 32u] >> (quadrant & 2u)) & 0x33333333u;
            q = w2_expand(raw2, (flag >> 7) * 0x11111111u);
        }
        const auto xv = *reinterpret_cast<const uint4 *>(x + word * 8u);
        const unsigned pairs[4] = {xv.x, xv.y, xv.z, xv.w};
        float partial = 0.f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2((q >> (8u * j)) & 255u, __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
            float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pairs[j]));
            partial = fmaf(f.x, v.x, partial);
            partial = fmaf(f.y, v.y, partial);
        }
        sum = fmaf(partial, positive_scale(flag & 127u) * bank_scale, sum);
    }
#pragma unroll
    for (int off = 16; off; off /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    return sum;
}

static __device__ __forceinline__ float wns_down_dot(const unsigned *bank, unsigned s, unsigned row,
                                                     const __nv_bfloat16 *x, float bank_scale) {
    const unsigned lane = threadIdx.x & 31u, grp = (row & 7u) * 4u, rt = row >> 4;
    const unsigned *w3_b = bank;
    const auto *sc3 = reinterpret_cast<const unsigned char *>(w3_b + s * 12288u);
    const unsigned *w2_b = bank + s * 12800u;
    const auto *sc2 = reinterpret_cast<const unsigned char *>(w2_b + (8u - s) * 8192u);
    float sum = 0.f;
    for (unsigned word = lane; word < 512u / 8u; word += 32u) {
        const unsigned chunk = word >> 3;
        const unsigned quadrant = ((row & 15u) >= 8u) + 2u * ((word & 7u) >= 4u);
        unsigned flag, q;
        if (chunk < s) {
            const unsigned tile = rt * s + chunk;
            const unsigned *src = w3_b + tile * 96u + grp + (word & 3u);
            flag = sc3[tile * 16u + (row & 15u)];
            q = quadrant == 3u
                    ? ((src[0] & 0x11111111u) << 1) | ((src[32] & 0x11111111u) << 2) |
                          ((src[64] & 0x11111111u) << 3)
                    : src[quadrant * 32u] & 0xeeeeeeeeu;
            q = w3_expand<true>(q, (flag >> 7) * 0x11111111u);
        } else {
            const unsigned tile = rt * (8u - s) + (chunk - s);
            const unsigned *src = w2_b + tile * 64u + grp + (word & 3u);
            flag = sc2[tile * 16u + (row & 15u)];
            unsigned raw2 = (src[(quadrant & 1u) * 32u] >> (quadrant & 2u)) & 0x33333333u;
            q = w2_expand(raw2, (flag >> 7) * 0x11111111u);
        }
        const auto xv = *reinterpret_cast<const uint4 *>(x + word * 8u);
        const unsigned pairs[4] = {xv.x, xv.y, xv.z, xv.w};
        float partial = 0.f;
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2((q >> (8u * j)) & 255u, __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
            float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pairs[j]));
            partial = fmaf(f.x, v.x, partial);
            partial = fmaf(f.y, v.y, partial);
        }
        sum = fmaf(partial, positive_scale(flag & 127u) * bank_scale, sum);
    }
#pragma unroll
    for (int off = 16; off; off /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    return sum;
}

extern "C" __global__ void wns_gate16(const unsigned long long *experts,
                                      const unsigned char *splits, const unsigned *ids,
                                      const __nv_bfloat16 *x, __nv_bfloat16 *out) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned exp = ids[route];
    if (skip_bf16_route(exp, row, out)) return;
    const unsigned s = splits[exp];
    const auto *bank = reinterpret_cast<const unsigned *>(experts[exp]);
    const unsigned side_u32 = 69632u + s * 4096u;
    x += (route / 8) * 2048;
    float g = wns_gate_dot(bank, s, row, x, 1.f / 512.f),
          u = wns_gate_dot(bank + side_u32, s, row, x, 1.f / 512.f);
    if ((threadIdx.x & 31u) == 0u) {
        g = __bfloat162float(__float2bfloat16_rn(g));
        u = __bfloat162float(__float2bfloat16_rn(u));
        out[route * 512 + row] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
    }
}

extern "C" __global__ void wns_down16(const unsigned long long *experts,
                                      const unsigned char *splits, const unsigned *ids,
                                      const __nv_bfloat16 *x, __nv_bfloat16 *out) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned exp = ids[route];
    if (exp == 0xFFFFFFFFu) return;
    const unsigned s = splits[exp];
    const auto *bank = reinterpret_cast<const unsigned *>(experts[exp]);
    const float sum = wns_down_dot(bank, s, row, x + route * 512, 1.f / 512.f);
    if ((threadIdx.x & 31u) == 0u)
        out[route * 2048 + row] = __float2bfloat16_rn(sum);
}

// Stage B v3 (`version = 5`, `ION_W2_W3_NEURON_SPLIT_V3`) BF16 fallback kernels (`M < 8`).
// Grid: (rows, 1, 1), Block: (256, 1, 1). Writes orthogonal Q_in * x to `y`.
extern "C" __global__ void ion_hadamard_2048_bf16(const __nv_bfloat16 *__restrict__ x,
                                                  __nv_bfloat16 *__restrict__ y) {
    __shared__ float smem[2048];
    const unsigned row = blockIdx.x, t = threadIdx.x;
    (void)ion_hadamard_2048_to_smem(x + static_cast<size_t>(row) * 2048u, smem);
    __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(y + static_cast<size_t>(row) * 2048u);
#pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
        const unsigned i = k * 256u + t;
        dst[i] = __float22bfloat162_rn(make_float2(smem[2u * i], smem[2u * i + 1u]));
    }
}

// In-place chunk-local orthogonal Q_64 on `[rows, 512]` BF16 (0 SMEM, 0 CTA barriers).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_hadamard_64_bf16(__nv_bfloat16 *__restrict__ x) {
    const unsigned row = blockIdx.x, t = threadIdx.x, lane = t & 31u;
    __nv_bfloat162 *p = reinterpret_cast<__nv_bfloat162 *>(x + static_cast<size_t>(row) * 512u);
    float2 v = __bfloat1622float2(p[t]);
    ion_hadamard_64_warp(v, lane);
    p[t] = __float22bfloat162_rn(v);
}

extern "C" __global__ void wns_v3_gate16(const unsigned long long *experts,
                                         const unsigned char *splits,
                                         const float *bank_scales,
                                         const unsigned *ids,
                                         const __nv_bfloat16 *x_rot,
                                         __nv_bfloat16 *out) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned exp = ids[route];
    if (skip_bf16_route(exp, row, out)) return;
    const unsigned s_gate = splits[2u * exp];
    const unsigned s_up = splits[2u * exp + 1u];
    const float sc_gate = bank_scales[2u * exp];
    const float sc_up = bank_scales[2u * exp + 1u];
    const auto *bank = reinterpret_cast<const unsigned *>(experts[exp]);
    const unsigned up_u32 = 69632u + s_gate * 4096u;
    x_rot += (route / 8) * 2048;
    float g = wns_gate_dot(bank, s_gate, row, x_rot, sc_gate),
          u = wns_gate_dot(bank + up_u32, s_up, row, x_rot, sc_up);
    if ((threadIdx.x & 31u) == 0u) {
        g = __bfloat162float(__float2bfloat16_rn(g));
        u = __bfloat162float(__float2bfloat16_rn(u));
        out[route * 512 + row] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
    }
}

extern "C" __global__ void wns_v3_down16(const unsigned long long *experts,
                                         const unsigned char *splits,
                                         const float *bank_scales,
                                         const unsigned *ids,
                                         const __nv_bfloat16 *x_rot,
                                         __nv_bfloat16 *out) {
    const unsigned route = blockIdx.y, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned exp = ids[route];
    if (exp == 0xFFFFFFFFu) return;
    const unsigned s_dn = splits[exp];
    const float sc_dn = bank_scales[exp];
    const auto *bank = reinterpret_cast<const unsigned *>(experts[exp]);
    const float sum = wns_down_dot(bank, s_dn, row, x_rot + route * 512, sc_dn);
    if ((threadIdx.x & 31u) == 0u)
        out[route * 2048 + row] = __float2bfloat16_rn(sum);
}
