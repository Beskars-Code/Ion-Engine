#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

template<unsigned Threads>
static __device__ __forceinline__ void gdn_tree_conv4_tile(
    const __nv_bfloat16* raw, const __nv_bfloat16* weight, const __nv_bfloat16* tail,
    __nv_bfloat16* out, const int32_t* conv_anc, uint32_t rows, uint32_t channels, uint32_t tile
) {
    __shared__ int32_t s_anc[48];
    __shared__ __nv_bfloat16 s_raw[16][Threads];
    const uint32_t tx = threadIdx.x;
    const uint32_t c = tile * Threads + tx;
    if (tx < 48u) {
        s_anc[tx] = conv_anc[tx];
    }
    if (c < channels) {
        for (uint32_t t = 0u; t < rows; ++t) {
            s_raw[t][tx] = __ldg(&raw[static_cast<uint64_t>(t) * channels + c]);
        }
    }
    __syncthreads();
    if (c >= channels) return;
    const uint2 w_pack = __ldg(reinterpret_cast<const uint2*>(weight + static_cast<size_t>(c) * 4u));
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_pack.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_pack.y));
    const float th0 = __bfloat162float(__ldg(&tail[static_cast<size_t>(c) * 3u + 0u]));
    const float th1 = __bfloat162float(__ldg(&tail[static_cast<size_t>(c) * 3u + 1u]));
    const float th2 = __bfloat162float(__ldg(&tail[static_cast<size_t>(c) * 3u + 2u]));
    for (uint32_t t = 0u; t < rows; ++t) {
        const int32_t a0 = s_anc[t * 3u + 0u];
        const int32_t a1 = s_anc[t * 3u + 1u];
        const int32_t a2 = s_anc[t * 3u + 2u];
        const float x0 = (a0 < 0)
            ? (a0 == -3 ? th0 : (a0 == -2 ? th1 : th2))
            : __bfloat162float(s_raw[a0][tx]);
        const float x1 = (a1 < 0)
            ? (a1 == -3 ? th0 : (a1 == -2 ? th1 : th2))
            : __bfloat162float(s_raw[a1][tx]);
        const float x2 = (a2 < 0)
            ? (a2 == -3 ? th0 : (a2 == -2 ? th1 : th2))
            : __bfloat162float(s_raw[a2][tx]);
        const float x3 = __bfloat162float(s_raw[t][tx]);
        float sum = fmaf(x0, w01.x, fmaf(x1, w01.y, fmaf(x2, w23.x, x3 * w23.y)));
        out[static_cast<uint64_t>(t) * channels + c] = __float2bfloat16(sum / (1.0f + expf(-sum)));
    }
}
