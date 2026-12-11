#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

// Deterministic SplitMix64 sign vectors and orthogonal Walsh-Hadamard transforms for
// `ION_W2_W3_NEURON_SPLIT_V3` (`version = 5`):
//   - Input (`K = 2048`): Q_in = (1 / sqrt(2048)) * H_2048 * D_in
//   - Chunk-local `down` (`K = 512 = 8 x 64`): Q_64 = (1 / 8) * H_64 * D_64 on each 64-neuron chunk
// Because Q_in and Q_64 are orthogonal (Q^T Q = I), the identical transform applies to both
// offline weight rows/chunks and online activations with zero stored rotation parameters.

static __host__ __device__ __forceinline__ uint64_t ion_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static __host__ __device__ __forceinline__ float ion_h2048_sign(unsigned idx) {
    const uint64_t h = ion_splitmix64(0x494F4E5F48323034ULL ^ static_cast<uint64_t>(idx >> 6));
    return ((h >> (idx & 63u)) & 1ULL) ? -1.0f : 1.0f;
}

static __host__ __device__ __forceinline__ float ion_h64_sign(unsigned idx64) {
    const uint64_t h = ion_splitmix64(0x494F4E5F48303634ULL);
    return ((h >> (idx64 & 63u)) & 1ULL) ? -1.0f : 1.0f;
}

static __device__ __forceinline__ void ion_fwht8(float v[8]) {
    // Stage 0 (bit 0)
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];
    // Stage 1 (bit 1)
    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    float b4 = a4 + a6, b6 = a4 - a6;
    float b5 = a5 + a7, b7 = a5 - a7;
    // Stage 2 (bit 2)
    v[0] = b0 + b4; v[4] = b0 - b4;
    v[1] = b1 + b5; v[5] = b1 - b5;
    v[2] = b2 + b6; v[6] = b2 - b6;
    v[3] = b3 + b7; v[7] = b3 - b7;
}

// Block-cooperative orthogonal Q_in * x for K = 2048 (`blockDim.x == 256`).
// Writes the normalized 2048-element result into `smem[2048]` and returns thread-local max_abs.
static __device__ __forceinline__ float ion_hadamard_2048_to_smem(
    const __nv_bfloat16 *__restrict__ x_row,
    float smem[2048]
) {
    constexpr float INV_SQRT_2048 = 0.02209708691207961f;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const unsigned base = (warp << 8) | (lane << 3);
    const uint4 raw = *reinterpret_cast<const uint4 *>(x_row + base);
    const unsigned pairs[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
#pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pairs[j]));
        v[2u * j] = f.x * ion_h2048_sign(base + 2u * j);
        v[2u * j + 1u] = f.y * ion_h2048_sign(base + 2u * j + 1u);
    }
    ion_fwht8(v);
#pragma unroll
    for (unsigned off = 1u; off < 32u; off <<= 1) {
        const bool upper = (lane & off) != 0u;
#pragma unroll
        for (unsigned u = 0u; u < 8u; ++u) {
            const float o = __shfl_xor_sync(0xffffffffu, v[u], off);
            v[u] = upper ? (o - v[u]) : (v[u] + o);
        }
    }
#pragma unroll
    for (unsigned u = 0u; u < 8u; ++u) {
        smem[base + u] = v[u];
    }
    __syncthreads();

    float w[8];
#pragma unroll
    for (unsigned k = 0u; k < 8u; ++k) {
        w[k] = smem[(k << 8) | t];
    }
    ion_fwht8(w);
    float max_abs = 0.0f;
#pragma unroll
    for (unsigned k = 0u; k < 8u; ++k) {
        const float val = w[k] * INV_SQRT_2048;
        smem[(k << 8) | t] = val;
        max_abs = fmaxf(max_abs, fabsf(val));
    }
    __syncthreads();
    return max_abs;
}

// Warp-local orthogonal Q_64 * v (zero SMEM, zero CTA barriers):
// each lane `0..31` holds elements `(2*lane, 2*lane + 1)` of one 64-element chunk.
static __device__ __forceinline__ void ion_hadamard_64_warp(float2 &v, unsigned lane) {
    v.x *= ion_h64_sign(2u * lane);
    v.y *= ion_h64_sign(2u * lane + 1u);
    const float a = v.x + v.y;
    const float b = v.x - v.y;
    v.x = a;
    v.y = b;
#pragma unroll
    for (unsigned off = 1u; off < 32u; off <<= 1) {
        const float ox = __shfl_xor_sync(0xffffffffu, v.x, off);
        const float oy = __shfl_xor_sync(0xffffffffu, v.y, off);
        const bool upper = (lane & off) != 0u;
        v.x = upper ? (ox - v.x) : (v.x + ox);
        v.y = upper ? (oy - v.y) : (v.y + oy);
    }
    v.x *= 0.125f;
    v.y *= 0.125f;
}
