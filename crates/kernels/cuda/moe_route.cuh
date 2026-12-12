#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ void moe_route_warp(
    const __nv_bfloat16* router_logits, uint32_t* topk_ids, float* topk_weights,
    uint32_t token, uint32_t num_experts, uint32_t topk
) {
    const uint32_t lane = threadIdx.x;
    const auto* row = router_logits + static_cast<uint64_t>(token) * num_experts;
    auto* ids = topk_ids + static_cast<uint64_t>(token) * topk;
    auto* weights = topk_weights + static_cast<uint64_t>(token) * topk;
    __shared__ float exponentials[256];
    float logits[8];
    float maximum = -INFINITY;
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t id = i * 32 + lane;
        logits[i] = id < num_experts ? __bfloat162float(row[id]) : -INFINITY;
        maximum = fmaxf(maximum, logits[i]);
    }
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    }
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        exponentials[i * 32 + lane] = expf(logits[i] - maximum);
    }
    __syncwarp();
    float total = 0.0f;
    if (lane == 0) {
        for (uint32_t id = 0; id < num_experts; ++id) total += exponentials[id];
    }
    const float inv_total = 1.0f / __shfl_sync(0xffffffff, total, 0);
    unsigned long long ranks[8];
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t id = i * 32 + lane;
        const float prob = exponentials[id] * inv_total;
        ranks[i] = id < num_experts
            ? (static_cast<unsigned long long>(__float_as_uint(prob)) << 32) | ~id
            : 0;
    }
    float selected_sum = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
        unsigned long long best = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) best = max(best, ranks[i]);
        #pragma unroll
        for (int stride = 16; stride; stride >>= 1) {
            best = max(best, __shfl_xor_sync(0xffffffff, best, stride));
        }
        const uint32_t id = ~static_cast<uint32_t>(best);
        const float prob = __uint_as_float(static_cast<uint32_t>(best >> 32));
        if (lane == 0) {
            ids[k] = id;
            weights[k] = prob;
            selected_sum += prob;
        }
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            if (id == i * 32 + lane) ranks[i] = 0;
        }
    }
    if (lane == 0) {
        const float inv_sum = 1.0f / selected_sum;
        for (uint32_t k = 0; k < topk; ++k) weights[k] *= inv_sum;
    }
}
