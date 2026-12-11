// MoE routing, vectorized decode GEMV, and grouped-token tiled prefill kernels.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// One warp routes a token. Preserve both FP32 normalization sums in their original
// order, including ties introduced when the normalized probabilities round.
extern "C" __global__ void ion_moe_route_warp(
    const __nv_bfloat16* router_logits, uint32_t* topk_ids, float* topk_weights,
    uint32_t tokens, uint32_t num_experts, uint32_t topk
) {
    const uint32_t token = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (token >= tokens) return;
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

// Opt-in adaptive router-threshold warp router (Stage 3b): preserves at least `min_experts`
// top experts per token, drops tail slots whose probability is below `threshold * top1_prob`,
// duplicates slot 0's ID into dropped slots (so deduplicated routed kernels skip loading them),
// sets dropped weights to 0.0f, and renormalizes surviving weights to 1.0.
extern "C" __global__ void ion_moe_route_warp_thresh(
    const __nv_bfloat16* router_logits, uint32_t* topk_ids, float* topk_weights,
    uint32_t tokens, uint32_t num_experts, uint32_t topk, float threshold, uint32_t min_experts
) {
    const uint32_t token = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (token >= tokens) return;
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
        }
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            if (id == i * 32 + lane) ranks[i] = 0;
        }
    }
    if (lane == 0) {
        const uint32_t keep_min = min(min_experts, topk);
        const float cutoff = weights[0] * threshold;
        float surviving_sum = 0.0f;
        for (uint32_t k = 0; k < topk; ++k) {
            if (k >= keep_min && weights[k] < cutoff) {
                ids[k] = 0xFFFFFFFFu;
                weights[k] = 0.0f;
            } else {
                surviving_sum += weights[k];
            }
        }
        const float inv_sum = surviving_sum > 0.0f ? (1.0f / surviving_sum) : 0.0f;
        for (uint32_t k = 0; k < topk; ++k) weights[k] *= inv_sum;
    }
}

// Softmax over `num_experts`, select `topk` highest probabilities (smaller id breaks ties),
// and renormalize the selected weights to sum to 1.0.
// Grid: tokens, Block: 1 thread per token (or 32 threads); single thread per token handles up to 256 experts cleanly.
extern "C" __global__ void ion_moe_route_topk(
    const __nv_bfloat16* router_logits,
    uint32_t* topk_ids,
    float* topk_weights,
    uint32_t tokens,
    uint32_t num_experts,
    uint32_t topk
) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;

    const __nv_bfloat16* row = router_logits + static_cast<uint64_t>(t) * num_experts;
    uint32_t* ids_out = topk_ids + static_cast<uint64_t>(t) * topk;
    float* w_out = topk_weights + static_cast<uint64_t>(t) * topk;

    float max_l = __bfloat162float(row[0]);
    for (uint32_t e = 1; e < num_experts; ++e) {
        float v = __bfloat162float(row[e]);
        if (v > max_l) max_l = v;
    }
    float sum_exp = 0.0f;
    for (uint32_t e = 0; e < num_experts; ++e) {
        sum_exp += expf(__bfloat162float(row[e]) - max_l);
    }
    float inv_sum = 1.0f / sum_exp;

    uint32_t count = 0;
    for (uint32_t e = 0; e < num_experts; ++e) {
        float prob = expf(__bfloat162float(row[e]) - max_l) * inv_sum;
        if (count < topk) {
            ids_out[count] = e;
            w_out[count] = prob;
            ++count;
            for (uint32_t j = count - 1; j > 0; --j) {
                float prev_w = w_out[j - 1];
                uint32_t prev_id = ids_out[j - 1];
                if (prob > prev_w || (prob == prev_w && e < prev_id)) {
                    w_out[j] = prev_w;
                    ids_out[j] = prev_id;
                    w_out[j - 1] = prob;
                    ids_out[j - 1] = e;
                } else {
                    break;
                }
            }
        } else {
            float worst_w = w_out[topk - 1];
            uint32_t worst_id = ids_out[topk - 1];
            if (prob > worst_w || (prob == worst_w && e < worst_id)) {
                w_out[topk - 1] = prob;
                ids_out[topk - 1] = e;
                for (uint32_t j = topk - 1; j > 0; --j) {
                    float prev_w = w_out[j - 1];
                    uint32_t prev_id = ids_out[j - 1];
                    if (prob > prev_w || (prob == prev_w && e < prev_id)) {
                        w_out[j] = prev_w;
                        ids_out[j] = prev_id;
                        w_out[j - 1] = prob;
                        ids_out[j - 1] = e;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    float sel_sum = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) {
        sel_sum += w_out[k];
    }
    float inv_sel = 1.0f / sel_sum;
    for (uint32_t k = 0; k < topk; ++k) {
        w_out[k] *= inv_sel;
    }
}

extern "C" __global__ void ion_moe_accum_weighted(
    float* accum,
    const __nv_bfloat16* expert_out,
    float weight,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden) return;
    accum[idx] += weight * __bfloat162float(expert_out[idx]);
}

extern "C" __global__ void ion_moe_finish(
    const float* accum,
    const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate_logit,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t has_shared
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * hidden;
    if (idx >= total) return;
    float v = accum[idx];
    if (has_shared) {
        uint32_t t = idx / hidden;
        float gate = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
        v += gate * __bfloat162float(shared_out[idx]);
    }
    out[idx] = __float2bfloat16(v);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot_bf16_vec(
    const __nv_bfloat16* w_row,
    const __nv_bfloat16* x_row,
    uint32_t k,
    uint32_t lane
) {
    float acc = 0.0f;
    bool aligned16 = (k >= 8u) && ((k & 7u) == 0u)
        && (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x_row)) & 15u) == 0u);
    if (aligned16) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint32_t k8 = k >> 3;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 wv = w4[i];
            uint4 xv = x4[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wp[j]);
                float2 xf = __bfloat1622float2(xp[j]);
                acc += wf.x * xf.x + wf.y * xf.y;
            }
        }
    } else {
        for (uint32_t i = lane; i < k; i += 32u) {
            acc += __bfloat162float(w_row[i]) * __bfloat162float(x_row[i]);
        }
    }
    return warp_reduce_sum(acc);
}

// Device-side fused MoE Stage 1 (M2): gate_up GEMV + SwiGLU keyed by device pointer table.
// Zero host sync, 100% CUDA Graph compatible, supports both VRAM and pinned-host experts.
// Grid: (ceil(inter / 4), topk, tokens), Block: (128, 1, 1) -> 4 warps/block, 1 row/warp.
extern "C" __global__ void ion_moe_grouped_gate_up_swiglu_bf16(
    const uint64_t* expert_gate_up_ptrs,
    const __nv_bfloat16* x_norm,
    const uint32_t* topk_ids,
    __nv_bfloat16* exp_act,
    uint32_t tokens,
    uint32_t topk,
    uint32_t hidden,
    uint32_t inter
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    uint32_t k_slot = blockIdx.y;
    uint32_t tok = blockIdx.z;
    if (row >= inter || k_slot >= topk || tok >= tokens) return;

    uint32_t expert_id = topk_ids[static_cast<uint64_t>(tok) * topk + k_slot];
    if (expert_id == 0xFFFFFFFFu) {
        if (lane == 0u) exp_act[(static_cast<uint64_t>(tok) * topk + k_slot) * inter + row] =
            __float2bfloat16(0.0f);
        return;
    }
    const __nv_bfloat16* w_gu = reinterpret_cast<const __nv_bfloat16*>(expert_gate_up_ptrs[expert_id]);
    const __nv_bfloat16* x_row = x_norm + static_cast<uint64_t>(tok) * hidden;

    const __nv_bfloat16* w_gate = w_gu + static_cast<uint64_t>(row) * hidden;
    const __nv_bfloat16* w_up = w_gu + static_cast<uint64_t>(inter + row) * hidden;

    float gate_val = dot_bf16_vec(w_gate, x_row, hidden, lane);
    float up_val = dot_bf16_vec(w_up, x_row, hidden, lane);
    if (lane == 0u) {
        float g = __bfloat162float(__float2bfloat16(gate_val));
        float u = __bfloat162float(__float2bfloat16(up_val));
        uint64_t out_idx = (static_cast<uint64_t>(tok) * topk + k_slot) * inter + row;
        exp_act[out_idx] = __float2bfloat16(silu_f32(g) * u);
    }
}

// Device-side fused MoE Stage 2 (M2): down GEMV + weighted sum over top-k experts + optional shared expert.
// Zero atomicAdd, deterministic accumulation order, 100% CUDA Graph compatible.
// Grid: (ceil(hidden / 4), tokens, 1), Block: (128, 1, 1) -> 4 warps/block, 1 hidden row/warp.
extern "C" __global__ void ion_moe_grouped_down_accum_bf16(
    const uint64_t* expert_down_ptrs,
    const __nv_bfloat16* exp_act,
    const uint32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate_logit,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t topk,
    uint32_t hidden,
    uint32_t inter,
    uint32_t has_shared
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h_row = blockIdx.x * 4u + warp_id;
    uint32_t tok = blockIdx.y;
    if (h_row >= hidden || tok >= tokens) return;

    float total = 0.0f;
    for (uint32_t k_slot = 0u; k_slot < topk; ++k_slot) {
        uint64_t route_idx = static_cast<uint64_t>(tok) * topk + k_slot;
        uint32_t expert_id = topk_ids[route_idx];
        if (expert_id == 0xFFFFFFFFu) continue;
        float weight = topk_weights[route_idx];
        const __nv_bfloat16* w_down = reinterpret_cast<const __nv_bfloat16*>(expert_down_ptrs[expert_id]);
        const __nv_bfloat16* w_row = w_down + static_cast<uint64_t>(h_row) * inter;
        const __nv_bfloat16* act_row = exp_act + route_idx * inter;
        float dot = dot_bf16_vec(w_row, act_row, inter, lane);
        if (lane == 0u) {
            total += weight * __bfloat162float(__float2bfloat16(dot));
        }
    }

    if (lane == 0u) {
        uint64_t out_idx = static_cast<uint64_t>(tok) * hidden + h_row;
        if (has_shared) {
            float gate = sigmoid_f32(__bfloat162float(shared_gate_logit[tok]));
            total += gate * __bfloat162float(shared_out[out_idx]);
        }
        out[out_idx] = __float2bfloat16(total);
    }
}

__device__ __forceinline__ float moe_fp8_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

__device__ __forceinline__ float2 moe_fp8x2_to_float2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed),
        __NV_E4M3
    );
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    return __half22float2(hh);
#else
    return make_float2(
        moe_fp8_to_f32(static_cast<uint8_t>(packed & 0xFFu)),
        moe_fp8_to_f32(static_cast<uint8_t>(packed >> 8))
    );
#endif
}

__device__ __forceinline__ float moe_fp4_to_f32(uint8_t nib) {
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = MAG[nib & 7u];
    return (nib & 8u) ? -val : val;
}

__device__ __forceinline__ float2 moe_fp4x2_to_float2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed),
        __NV_E2M1
    );
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    return __half22float2(hh);
#else
    return make_float2(moe_fp4_to_f32(packed & 0xFu), moe_fp4_to_f32(packed >> 4));
#endif
}

// Vectorized quantized row dot product for routed experts (0=BF16, 1=FP8, 2=NVFP4, 3=AWQ).
__device__ __forceinline__ float dot_expert_row(
    uint32_t format_tag,
    uint64_t data_addr,
    uint64_t scale_addr,
    uint64_t meta_addr,
    float tensor_scale,
    uint32_t row,
    const __nv_bfloat16* x_row,
    uint32_t k,
    uint32_t lane
) {
    if (format_tag == 0u) {
        const __nv_bfloat16* w_row =
            reinterpret_cast<const __nv_bfloat16*>(data_addr) + static_cast<uint64_t>(row) * k;
        return dot_bf16_vec(w_row, x_row, k, lane);
    }
    float acc = 0.0f;
    if (format_tag == 1u) {
        // FP8 E4M3fn block-128: vectorized 16-byte (16 FP8 weights) loads.
        uint32_t scale_cols = (k + 127u) >> 7;
        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(data_addr) + static_cast<uint64_t>(row) * k;
        const float* sc_row =
            reinterpret_cast<const float*>(scale_addr) + static_cast<uint64_t>(row >> 7) * scale_cols;
        bool aligned16 = (k >= 16u) && ((k & 15u) == 0u)
            && (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x_row)) & 15u) == 0u);
        if (aligned16) {
            const uint4* w16 = reinterpret_cast<const uint4*>(w_row);
            const uint4* x8 = reinterpret_cast<const uint4*>(x_row);
            uint32_t k16 = k >> 4;
            for (uint32_t i = lane; i < k16; i += 32u) {
                uint4 wv = w16[i];
                uint4 xv0 = x8[2u * i];
                uint4 xv1 = x8[2u * i + 1u];
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float sc = sc_row[(i << 4) >> 7];
                float local = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = moe_fp8x2_to_float2(wp[j]);
                    float2 xf = __bfloat1622float2(xp0[j]);
                    local = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, local));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = moe_fp8x2_to_float2(wp[4 + j]);
                    float2 xf = __bfloat1622float2(xp1[j]);
                    local = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, local));
                }
                acc = fmaf(local, sc, acc);
            }
        } else {
            for (uint32_t i = lane; i < k; i += 32u) {
                acc += (moe_fp8_to_f32(w_row[i]) * sc_row[i >> 7]) * __bfloat162float(x_row[i]);
            }
        }
    } else if (format_tag == 2u) {
        // NVFP4 E2M1 + per-16 FP8 E4M3 scale + FP32 tensor scale: vectorized 8-byte (16 FP4) loads.
        uint32_t k_packed = (k + 1u) >> 1;
        uint32_t groups = (k + 15u) >> 4;
        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(data_addr) + static_cast<uint64_t>(row) * k_packed;
        const uint8_t* sc_row =
            reinterpret_cast<const uint8_t*>(scale_addr) + static_cast<uint64_t>(row) * groups;
        bool aligned16 = (k >= 16u) && ((k & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
            && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);
        if (aligned16) {
            const uint2* w16 = reinterpret_cast<const uint2*>(w_row);
            const uint4* x8 = reinterpret_cast<const uint4*>(x_row);
            for (uint32_t g = lane; g < groups; g += 32u) {
                uint2 wv = w16[g];
                uint4 xv0 = x8[2u * g];
                uint4 xv1 = x8[2u * g + 1u];
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float sc = moe_fp8_to_f32(sc_row[g]);
                float local = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = moe_fp4x2_to_float2(wb[j]);
                    float2 xf = __bfloat1622float2(xp0[j]);
                    local = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, local));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = moe_fp4x2_to_float2(wb[4 + j]);
                    float2 xf = __bfloat1622float2(xp1[j]);
                    local = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, local));
                }
                acc = fmaf(local, sc, acc);
            }
        } else {
            for (uint32_t i = lane; i < k; i += 32u) {
                uint8_t packed = w_row[i >> 1];
                uint8_t nib = (i & 1u) ? (packed >> 4) : (packed & 0xFu);
                float sc = moe_fp8_to_f32(sc_row[i >> 4]);
                acc = fmaf(moe_fp4_to_f32(nib) * sc, __bfloat162float(x_row[i]), acc);
            }
        }
        return warp_reduce_sum(acc) * tensor_scale;
    } else {
        // AWQ INT4 group-128
        uint32_t k_words = (k + 7u) >> 3;
        uint32_t groups = (k + 127u) >> 7;
        const uint32_t* w_row =
            reinterpret_cast<const uint32_t*>(data_addr) + static_cast<uint64_t>(row) * k_words;
        const __half* sc_row =
            reinterpret_cast<const __half*>(scale_addr) + static_cast<uint64_t>(row) * groups;
        const uint8_t* zp_row =
            reinterpret_cast<const uint8_t*>(meta_addr) + static_cast<uint64_t>(row) * groups;
        for (uint32_t wi = lane; wi < k_words; wi += 32u) {
            uint32_t packed = w_row[wi];
            uint32_t col0 = wi << 3;
            uint32_t grp = col0 >> 7;
            float sc = __half2float(sc_row[grp]);
            float zp = static_cast<float>(zp_row[grp] & 0xFu);
            float local = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                uint32_t col = col0 + j;
                if (col < k) {
                    float qv = static_cast<float>((packed >> (4u * j)) & 0xFu);
                    local += (qv - zp) * __bfloat162float(x_row[col]);
                }
            }
            acc += local * sc;
        }
    }
    return warp_reduce_sum(acc);
}

// Quantized MoE Stage 1 (M3): gate_up GEMV + SwiGLU for BF16/FP8/NVFP4/AWQ experts.
// Uses 8 warps/block (256 threads) + shared-memory activation caching when `hidden <= 4096`.
// `expert_tensor_scales` holds `[gate_scale, up_scale]` pairs (2 floats per expert).
// Grid: (ceil(inter / 8), topk, tokens), Block: (256, 1, 1).
extern "C" __global__ void ion_moe_grouped_gate_up_swiglu_quant(
    const uint64_t* expert_data_ptrs,
    const uint64_t* expert_scale_ptrs,
    const uint64_t* expert_meta_ptrs,
    const float* expert_tensor_scales,
    const __nv_bfloat16* x_norm,
    const uint32_t* topk_ids,
    __nv_bfloat16* exp_act,
    uint32_t tokens,
    uint32_t topk,
    uint32_t hidden,
    uint32_t inter,
    uint32_t format_tag
) {
    uint32_t k_slot = blockIdx.y;
    uint32_t tok = blockIdx.z;
    if (k_slot >= topk || tok >= tokens) return;

    extern __shared__ __nv_bfloat16 s_x[];
    const __nv_bfloat16* x_global = x_norm + static_cast<uint64_t>(tok) * hidden;
    const __nv_bfloat16* x_row = x_global;
    if (hidden <= 4096u) {
        if ((hidden & 7u) == 0u && (reinterpret_cast<uintptr_t>(x_global) & 15u) == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(x_global);
            uint4* dst4 = reinterpret_cast<uint4*>(s_x);
            uint32_t h8 = hidden >> 3;
            for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
                s_x[i] = x_global[i];
            }
        }
        __syncthreads();
        x_row = s_x;
    }

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= inter) return;

    uint32_t expert_id = topk_ids[static_cast<uint64_t>(tok) * topk + k_slot];
    if (expert_id == 0xFFFFFFFFu) {
        if (lane == 0u) exp_act[(static_cast<uint64_t>(tok) * topk + k_slot) * inter + row] =
            __float2bfloat16(0.0f);
        return;
    }
    uint64_t data_addr = expert_data_ptrs[expert_id];
    uint64_t scale_addr = expert_scale_ptrs ? expert_scale_ptrs[expert_id] : 0ull;
    uint64_t meta_addr = expert_meta_ptrs ? expert_meta_ptrs[expert_id] : 0ull;
    float t_scale_gate = expert_tensor_scales ? expert_tensor_scales[static_cast<uint64_t>(expert_id) * 2u] : 1.0f;
    float t_scale_up = expert_tensor_scales ? expert_tensor_scales[static_cast<uint64_t>(expert_id) * 2u + 1u] : 1.0f;

    float gate_val = dot_expert_row(
        format_tag, data_addr, scale_addr, meta_addr, t_scale_gate, row, x_row, hidden, lane
    );
    float up_val = dot_expert_row(
        format_tag, data_addr, scale_addr, meta_addr, t_scale_up, inter + row, x_row, hidden, lane
    );
    if (lane == 0u) {
        float g = __bfloat162float(__float2bfloat16(gate_val));
        float u = __bfloat162float(__float2bfloat16(up_val));
        uint64_t out_idx = (static_cast<uint64_t>(tok) * topk + k_slot) * inter + row;
        exp_act[out_idx] = __float2bfloat16(silu_f32(g) * u);
    }
}

// Quantized MoE Stage 2 (M3): down GEMV + weighted sum + optional shared expert.
// Uses 8 warps/block (256 threads) + shared-memory activation caching when `topk * inter <= 8192`.
// Grid: (ceil(hidden / 8), tokens, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_moe_grouped_down_accum_quant(
    const uint64_t* expert_data_ptrs,
    const uint64_t* expert_scale_ptrs,
    const uint64_t* expert_meta_ptrs,
    const float* expert_tensor_scales,
    const __nv_bfloat16* exp_act,
    const uint32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* shared_out,
    const __nv_bfloat16* shared_gate_logit,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t topk,
    uint32_t hidden,
    uint32_t inter,
    uint32_t has_shared,
    uint32_t format_tag
) {
    uint32_t tok = blockIdx.y;
    if (tok >= tokens) return;

    extern __shared__ __nv_bfloat16 s_act[];
    uint32_t act_elems = topk * inter;
    const __nv_bfloat16* act_global = exp_act + static_cast<uint64_t>(tok) * act_elems;
    const __nv_bfloat16* act_base = act_global;
    if (act_elems <= 8192u) {
        if ((act_elems & 7u) == 0u && (reinterpret_cast<uintptr_t>(act_global) & 15u) == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(act_global);
            uint4* dst4 = reinterpret_cast<uint4*>(s_act);
            uint32_t n8 = act_elems >> 3;
            for (uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = threadIdx.x; i < act_elems; i += blockDim.x) {
                s_act[i] = act_global[i];
            }
        }
        __syncthreads();
        act_base = s_act;
    }

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h_row = blockIdx.x * 8u + warp_id;
    if (h_row >= hidden) return;

    float total = 0.0f;
    for (uint32_t k_slot = 0u; k_slot < topk; ++k_slot) {
        uint64_t route_idx = static_cast<uint64_t>(tok) * topk + k_slot;
        uint32_t expert_id = topk_ids[route_idx];
        if (expert_id == 0xFFFFFFFFu) continue;
        float weight = topk_weights[route_idx];
        uint64_t data_addr = expert_data_ptrs[expert_id];
        uint64_t scale_addr = expert_scale_ptrs ? expert_scale_ptrs[expert_id] : 0ull;
        uint64_t meta_addr = expert_meta_ptrs ? expert_meta_ptrs[expert_id] : 0ull;
        float t_scale = expert_tensor_scales ? expert_tensor_scales[expert_id] : 1.0f;
        const __nv_bfloat16* act_row = act_base + static_cast<uint64_t>(k_slot) * inter;
        float dot = dot_expert_row(
            format_tag, data_addr, scale_addr, meta_addr, t_scale, h_row, act_row, inter, lane
        );
        if (lane == 0u) {
            total += weight * __bfloat162float(__float2bfloat16(dot));
        }
    }

    if (lane == 0u) {
        uint64_t out_idx = static_cast<uint64_t>(tok) * hidden + h_row;
        if (has_shared) {
            float gate = sigmoid_f32(__bfloat162float(shared_gate_logit[tok]));
            total += gate * __bfloat162float(shared_out[out_idx]);
        }
        out[out_idx] = __float2bfloat16(total);
    }
}

// -----------------------------------------------------------------------------
// Grouped-token tiled MoE prefill / batched-verify kernels (up to 8 tokens/tile).
// Buckets `(tok, k_slot)` routes by `expert_id` entirely on GPU (zero host sync),
// then reads every expert weight matrix ONCE per tile of up to 8 tokens.
// -----------------------------------------------------------------------------

static constexpr uint32_t MOE_TILE_M = 8u;
static constexpr uint32_t MOE_MAX_GROUP_EXPERTS = 512u;

template<uint32_t TileM>
__device__ __forceinline__ void moe_build_expert_tiles_impl(
    const uint32_t* topk_ids,
    uint32_t* sorted_routes,
    uint32_t* tile_experts,
    uint32_t* tile_starts,
    uint32_t* tile_lens,
    uint32_t* out_tile_count,
    uint32_t* out_expert_counts,
    uint32_t total_items,
    uint32_t num_experts
) {
    __shared__ uint32_t s_counts[MOE_MAX_GROUP_EXPERTS];
    __shared__ uint32_t s_offsets[MOE_MAX_GROUP_EXPERTS];
    __shared__ uint32_t s_cursors[MOE_MAX_GROUP_EXPERTS];
    __shared__ uint32_t s_tile_base[MOE_MAX_GROUP_EXPERTS];

    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < total_items; i += blockDim.x) {
        uint32_t e = topk_ids[i];
        if (e < num_experts) {
            atomicAdd(&s_counts[e], 1u);
        }
    }
    __syncthreads();

    if (num_experts <= 256u && blockDim.x == 256u) {
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5;
        const uint32_t c = (tid < num_experts) ? s_counts[tid] : 0u;
        const uint32_t tc = (c + TileM - 1u) / TileM;

        uint32_t inc_c = c;
        uint32_t inc_t = tc;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t nc = __shfl_up_sync(0xffffffffu, inc_c, off);
            const uint32_t nt = __shfl_up_sync(0xffffffffu, inc_t, off);
            if (lane >= off) {
                inc_c += nc;
                inc_t += nt;
            }
        }
        __shared__ uint32_t s_warp_c[8];
        __shared__ uint32_t s_warp_t[8];
        if (lane == 31u) {
            s_warp_c[warp] = inc_c;
            s_warp_t[warp] = inc_t;
        }
        __syncthreads();
        if (warp == 0u && lane < 8u) {
            uint32_t wc = s_warp_c[lane];
            uint32_t wt = s_warp_t[lane];
            #pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1) {
                const uint32_t nc = __shfl_up_sync(0xffu, wc, off);
                const uint32_t nt = __shfl_up_sync(0xffu, wt, off);
                if (lane >= off) {
                    wc += nc;
                    wt += nt;
                }
            }
            s_warp_c[lane] = wc;
            s_warp_t[lane] = wt;
            if (lane == 7u) {
                *out_tile_count = wt;
            }
        }
        __syncthreads();
        if (tid < num_experts) {
            const uint32_t warp_off_c = (warp > 0u) ? s_warp_c[warp - 1u] : 0u;
            const uint32_t warp_off_t = (warp > 0u) ? s_warp_t[warp - 1u] : 0u;
            const uint32_t ex_c = warp_off_c + inc_c - c;
            const uint32_t ex_t = warp_off_t + inc_t - tc;
            s_offsets[tid] = ex_c;
            s_cursors[tid] = ex_c;
            s_tile_base[tid] = ex_t;
        }
    } else if (threadIdx.x == 0u) {
        uint32_t run_items = 0u;
        uint32_t run_tiles = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            uint32_t c = s_counts[e];
            s_offsets[e] = run_items;
            s_cursors[e] = run_items;
            s_tile_base[e] = run_tiles;
            run_items += c;
            run_tiles += (c + TileM - 1u) / TileM;
        }
        *out_tile_count = run_tiles;
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < total_items; i += blockDim.x) {
        uint32_t e = topk_ids[i];
        if (e < num_experts) {
            uint32_t dst = atomicAdd(&s_cursors[e], 1u);
            sorted_routes[dst] = i;
        }
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        uint32_t c = s_counts[e];
        if (out_expert_counts && c > 0u) {
            out_expert_counts[e] += c;
        }
        uint32_t base_item = s_offsets[e];
        uint32_t tile_id = s_tile_base[e];
        for (uint32_t off = 0u; off < c; off += TileM) {
            uint32_t len = (c - off < TileM) ? (c - off) : TileM;
            tile_experts[tile_id] = e;
            tile_starts[tile_id] = base_item + off;
            tile_lens[tile_id] = len;
            ++tile_id;
        }
    }
}

// Builds sorted route indices and tile descriptors (`expert_id`, `start`, `len <= 8`).
// Grid: (1, 1, 1), Block: (256, 1, 1). Requires `num_experts <= 512`.
extern "C" __global__ void ion_moe_build_expert_tiles(
    const uint32_t* topk_ids,
    uint32_t* sorted_routes,
    uint32_t* tile_experts,
    uint32_t* tile_starts,
    uint32_t* tile_lens,
    uint32_t* out_tile_count,
    uint32_t* out_expert_counts,
    uint32_t total_items,
    uint32_t num_experts
) {
    moe_build_expert_tiles_impl<MOE_TILE_M>(
        topk_ids, sorted_routes, tile_experts, tile_starts, tile_lens,
        out_tile_count, out_expert_counts, total_items, num_experts
    );
}

// Builds compacted per-expert tiles of up to 16 routes (`len in 1..=16`) for M=16 tree verify.
// Packs all active routes contiguously so experts hit by <=8 tokens skip the second MMA pass.
// Grid: (1, 1, 1), Block: (256, 1, 1). Requires `num_experts <= 512`.
extern "C" __global__ void ion_moe_build_expert_tiles_m16(
    const uint32_t* topk_ids,
    uint32_t* sorted_routes,
    uint32_t* tile_experts,
    uint32_t* tile_starts,
    uint32_t* tile_lens,
    uint32_t* out_tile_count,
    uint32_t* out_expert_counts,
    uint32_t total_items,
    uint32_t num_experts
) {
    moe_build_expert_tiles_impl<16u>(
        topk_ids, sorted_routes, tile_experts, tile_starts, tile_lens,
        out_tile_count, out_expert_counts, total_items, num_experts
    );
}

// Multi-token dot product sharing one weight row read across `tile_len <= 8` activation rows.
__device__ __forceinline__ void dot_expert_row_multi(
    uint32_t format_tag,
    uint64_t data_addr,
    uint64_t scale_addr,
    uint64_t meta_addr,
    float tensor_scale,
    uint32_t row,
    const __nv_bfloat16* const* x_ptrs,
    uint32_t tile_len,
    uint32_t k,
    uint32_t lane,
    float acc[MOE_TILE_M]
) {
    #pragma unroll
    for (uint32_t m = 0u; m < MOE_TILE_M; ++m) {
        acc[m] = 0.0f;
    }
    if (format_tag == 0u) {
        const __nv_bfloat16* w_row =
            reinterpret_cast<const __nv_bfloat16*>(data_addr) + static_cast<uint64_t>(row) * k;
        bool aligned16 = (k >= 8u) && ((k & 7u) == 0u)
            && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(x_ptrs[0]) & 15u) == 0u);
        if (aligned16) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
            uint32_t k8 = k >> 3;
            for (uint32_t i = lane; i < k8; i += 32u) {
                uint4 wv = w4[i];
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 wf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
                for (uint32_t m = 0u; m < tile_len; ++m) {
                    uint4 xv = reinterpret_cast<const uint4*>(x_ptrs[m])[i];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float local = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp[j]);
                        local = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, local));
                    }
                    acc[m] += local;
                }
            }
        } else {
            for (uint32_t i = lane; i < k; i += 32u) {
                float wf = __bfloat162float(w_row[i]);
                for (uint32_t m = 0u; m < tile_len; ++m) {
                    acc[m] = fmaf(wf, __bfloat162float(x_ptrs[m][i]), acc[m]);
                }
            }
        }
    } else if (format_tag == 1u) {
        uint32_t scale_cols = (k + 127u) >> 7;
        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(data_addr) + static_cast<uint64_t>(row) * k;
        const float* sc_row =
            reinterpret_cast<const float*>(scale_addr) + static_cast<uint64_t>(row >> 7) * scale_cols;
        bool aligned16 = (k >= 16u) && ((k & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(x_ptrs[0]) & 15u) == 0u);
        if (aligned16) {
            const uint4* w16 = reinterpret_cast<const uint4*>(w_row);
            uint32_t k16 = k >> 4;
            for (uint32_t i = lane; i < k16; i += 32u) {
                uint4 wv = w16[i];
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                float sc = sc_row[(i << 4) >> 7];
                float2 wf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wf[j] = moe_fp8x2_to_float2(wp[j]);
                for (uint32_t m = 0u; m < tile_len; ++m) {
                    const uint4* x8 = reinterpret_cast<const uint4*>(x_ptrs[m]);
                    uint4 xv0 = x8[2u * i];
                    uint4 xv1 = x8[2u * i + 1u];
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
                    acc[m] = fmaf(local, sc, acc[m]);
                }
            }
        } else {
            for (uint32_t i = lane; i < k; i += 32u) {
                float wf = moe_fp8_to_f32(w_row[i]) * sc_row[i >> 7];
                for (uint32_t m = 0u; m < tile_len; ++m) {
                    acc[m] = fmaf(wf, __bfloat162float(x_ptrs[m][i]), acc[m]);
                }
            }
        }
    } else if (format_tag == 2u) {
        uint32_t k_packed = (k + 1u) >> 1;
        uint32_t groups = (k + 15u) >> 4;
        const uint8_t* w_row =
            reinterpret_cast<const uint8_t*>(data_addr) + static_cast<uint64_t>(row) * k_packed;
        const uint8_t* sc_row =
            reinterpret_cast<const uint8_t*>(scale_addr) + static_cast<uint64_t>(row) * groups;
        bool aligned16 = (k >= 16u) && ((k & 15u) == 0u)
            && ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
            && ((reinterpret_cast<uintptr_t>(x_ptrs[0]) & 15u) == 0u);
        if (aligned16) {
            const uint2* w16 = reinterpret_cast<const uint2*>(w_row);
            for (uint32_t g = lane; g < groups; g += 32u) {
                uint2 wv = w16[g];
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                float sc = moe_fp8_to_f32(sc_row[g]);
                float2 wf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wf[j] = moe_fp4x2_to_float2(wb[j]);
                for (uint32_t m = 0u; m < tile_len; ++m) {
                    const uint4* x8 = reinterpret_cast<const uint4*>(x_ptrs[m]);
                    uint4 xv0 = x8[2u * g];
                    uint4 xv1 = x8[2u * g + 1u];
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
                    acc[m] = fmaf(local, sc, acc[m]);
                }
            }
        } else {
            for (uint32_t i = lane; i < k; i += 32u) {
                uint8_t packed = w_row[i >> 1];
                uint8_t nib = (i & 1u) ? (packed >> 4) : (packed & 0xFu);
                float wf = moe_fp4_to_f32(nib) * moe_fp8_to_f32(sc_row[i >> 4]);
                for (uint32_t m = 0u; m < tile_len; ++m) {
                    acc[m] = fmaf(wf, __bfloat162float(x_ptrs[m][i]), acc[m]);
                }
            }
        }
        for (uint32_t m = 0u; m < tile_len; ++m) {
            acc[m] = warp_reduce_sum(acc[m]) * tensor_scale;
        }
        return;
    } else {
        uint32_t k_words = (k + 7u) >> 3;
        uint32_t groups = (k + 127u) >> 7;
        const uint32_t* w_row =
            reinterpret_cast<const uint32_t*>(data_addr) + static_cast<uint64_t>(row) * k_words;
        const __half* sc_row =
            reinterpret_cast<const __half*>(scale_addr) + static_cast<uint64_t>(row) * groups;
        const uint8_t* zp_row =
            reinterpret_cast<const uint8_t*>(meta_addr) + static_cast<uint64_t>(row) * groups;
        for (uint32_t wi = lane; wi < k_words; wi += 32u) {
            uint32_t packed = w_row[wi];
            uint32_t col0 = wi << 3;
            uint32_t grp = col0 >> 7;
            float sc = __half2float(sc_row[grp]);
            float zp = static_cast<float>(zp_row[grp] & 0xFu);
            float wv[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                wv[j] = (static_cast<float>((packed >> (4u * j)) & 0xFu) - zp) * sc;
            }
            for (uint32_t m = 0u; m < tile_len; ++m) {
                float local = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t col = col0 + j;
                    if (col < k) {
                        local = fmaf(wv[j], __bfloat162float(x_ptrs[m][col]), local);
                    }
                }
                acc[m] += local;
            }
        }
    }
    for (uint32_t m = 0u; m < tile_len; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }
}

// Grouped-token MoE Stage 1: gate_up + SwiGLU for up to 8 tokens sharing one expert.
// Grid: (ceil(inter / 8), max_tiles, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_moe_tiled_gate_up_swiglu_quant(
    const uint64_t* expert_data_ptrs,
    const uint64_t* expert_scale_ptrs,
    const uint64_t* expert_meta_ptrs,
    const float* expert_tensor_scales,
    const __nv_bfloat16* x_norm,
    const uint32_t* sorted_routes,
    const uint32_t* tile_experts,
    const uint32_t* tile_starts,
    const uint32_t* tile_lens,
    const uint32_t* tile_count,
    __nv_bfloat16* exp_act,
    uint32_t topk,
    uint32_t hidden,
    uint32_t inter,
    uint32_t format_tag
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *tile_count) return;

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= inter) return;

    uint32_t expert_id = tile_experts[tile_idx];
    uint32_t start = tile_starts[tile_idx];
    uint32_t tile_len = tile_lens[tile_idx];

    uint32_t routes[MOE_TILE_M];
    const __nv_bfloat16* x_ptrs[MOE_TILE_M];
    for (uint32_t m = 0u; m < tile_len; ++m) {
        uint32_t r = sorted_routes[start + m];
        routes[m] = r;
        uint32_t tok = r / topk;
        x_ptrs[m] = x_norm + static_cast<uint64_t>(tok) * hidden;
    }

    uint64_t data_addr = expert_data_ptrs[expert_id];
    uint64_t scale_addr = expert_scale_ptrs ? expert_scale_ptrs[expert_id] : 0ull;
    uint64_t meta_addr = expert_meta_ptrs ? expert_meta_ptrs[expert_id] : 0ull;
    float t_scale_gate = expert_tensor_scales ? expert_tensor_scales[static_cast<uint64_t>(expert_id) * 2u] : 1.0f;
    float t_scale_up = expert_tensor_scales ? expert_tensor_scales[static_cast<uint64_t>(expert_id) * 2u + 1u] : 1.0f;

    float gate_acc[MOE_TILE_M];
    float up_acc[MOE_TILE_M];
    dot_expert_row_multi(
        format_tag, data_addr, scale_addr, meta_addr, t_scale_gate, row, x_ptrs, tile_len, hidden, lane, gate_acc
    );
    dot_expert_row_multi(
        format_tag, data_addr, scale_addr, meta_addr, t_scale_up, inter + row, x_ptrs, tile_len, hidden, lane, up_acc
    );
    if (lane == 0u) {
        for (uint32_t m = 0u; m < tile_len; ++m) {
            float g = __bfloat162float(__float2bfloat16(gate_acc[m]));
            float u = __bfloat162float(__float2bfloat16(up_acc[m]));
            uint64_t out_idx = static_cast<uint64_t>(routes[m]) * inter + row;
            exp_act[out_idx] = __float2bfloat16(silu_f32(g) * u);
        }
    }
}

// Grouped-token MoE Stage 2: down GEMV + weighted atomicAdd into FP32 `accum[tokens, hidden]`.
// Grid: (ceil(hidden / 8), max_tiles, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_moe_tiled_down_accum_quant(
    const uint64_t* expert_data_ptrs,
    const uint64_t* expert_scale_ptrs,
    const uint64_t* expert_meta_ptrs,
    const float* expert_tensor_scales,
    const __nv_bfloat16* exp_act,
    const float* topk_weights,
    const uint32_t* sorted_routes,
    const uint32_t* tile_experts,
    const uint32_t* tile_starts,
    const uint32_t* tile_lens,
    const uint32_t* tile_count,
    float* accum,
    uint32_t topk,
    uint32_t hidden,
    uint32_t inter,
    uint32_t format_tag
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *tile_count) return;

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h_row = blockIdx.x * 8u + warp_id;
    if (h_row >= hidden) return;

    uint32_t expert_id = tile_experts[tile_idx];
    uint32_t start = tile_starts[tile_idx];
    uint32_t tile_len = tile_lens[tile_idx];

    uint32_t routes[MOE_TILE_M];
    const __nv_bfloat16* act_ptrs[MOE_TILE_M];
    for (uint32_t m = 0u; m < tile_len; ++m) {
        uint32_t r = sorted_routes[start + m];
        routes[m] = r;
        act_ptrs[m] = exp_act + static_cast<uint64_t>(r) * inter;
    }

    uint64_t data_addr = expert_data_ptrs[expert_id];
    uint64_t scale_addr = expert_scale_ptrs ? expert_scale_ptrs[expert_id] : 0ull;
    uint64_t meta_addr = expert_meta_ptrs ? expert_meta_ptrs[expert_id] : 0ull;
    float t_scale = expert_tensor_scales ? expert_tensor_scales[expert_id] : 1.0f;

    float dots[MOE_TILE_M];
    dot_expert_row_multi(
        format_tag, data_addr, scale_addr, meta_addr, t_scale, h_row, act_ptrs, tile_len, inter, lane, dots
    );
    if (lane == 0u) {
        for (uint32_t m = 0u; m < tile_len; ++m) {
            uint32_t r = routes[m];
            uint32_t tok = r / topk;
            float w = topk_weights[r];
            float contrib = w * __bfloat162float(__float2bfloat16(dots[m]));
            atomicAdd(&accum[static_cast<uint64_t>(tok) * hidden + h_row], contrib);
        }
    }
}

// Short verify blocks have at most 64 routes. A warp discovers all uses of
// its expert with two ballots. Only the first route launches useful row work,
// so one set of packed weight/scale loads serves all tokens for that expert.
template <bool GateUp, int K>
__device__ __forceinline__ void verify_nvfp4_rows(
    const uint64_t* data_ptrs, const uint64_t* scale_ptrs, const float* tensor_scales,
    const __nv_bfloat16* inputs, const uint32_t* ids, __nv_bfloat16* output,
    uint32_t route_count, uint32_t topk, uint32_t output_dim
) {
    const unsigned leader = blockIdx.y;
    const unsigned lane = threadIdx.x & 31;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned expert = ids[leader];
    if (expert == 0xFFFFFFFFu) {
        if constexpr (GateUp) {
            if (lane == 0u) output[leader * output_dim + row] = __float2bfloat16(0.0f);
        }
        return;
    }
    unsigned lower = __ballot_sync(0xffffffffu, lane < route_count && ids[lane] == expert);
    unsigned upper = __ballot_sync(0xffffffffu, lane + 32 < route_count && ids[lane + 32] == expert);
    const unsigned first = lower ? __ffs(lower) - 1 : 32 + __ffs(upper) - 1;
    if (first != leader) return;

    constexpr unsigned groups = K / 16, rounds = groups / 32;
    const uint2* packed = reinterpret_cast<const uint2*>(data_ptrs[expert]) + row * groups + lane;
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(scale_ptrs[expert]) + row * groups + lane;
    const unsigned up_offset = output_dim * groups;
    const float scale0 = tensor_scales ? tensor_scales[expert * (GateUp ? 2 : 1)] : 1.0f;
    const float scale1 = GateUp && tensor_scales ? tensor_scales[expert * 2 + 1] : 1.0f;
    if (__popc(lower) + __popc(upper) == 1) {
        const auto* x = inputs + size_t(GateUp ? leader / topk : leader) * K;
        const float first_dot = dot_expert_row(
            2, data_ptrs[expert], scale_ptrs[expert], 0, scale0, row, x, K, lane);
        auto value = __float2bfloat16(first_dot);
        if constexpr (GateUp) {
            const float second_dot = dot_expert_row(
                2, data_ptrs[expert], scale_ptrs[expert], 0, scale1, row + output_dim, x, K, lane);
            value = __float2bfloat16(
                silu_f32(__bfloat162float(value)) * __bfloat162float(__float2bfloat16(second_dot)));
        }
        if (lane == 0) output[size_t(leader) * output_dim + row] = value;
        return;
    }
    // Invert the GEMV loops: decode each group of 16 weights once and
    // contribute it to all matching routes before loading the next group.
    float a0[8] = {}, a1[8] = {};
    for (unsigned i = 0; i < rounds; ++i) {
        const uint2 w0 = packed[i * 32];
        uint2 w1;
        if constexpr (GateUp) w1 = packed[up_offset + i * 32];
        const float s0 = moe_fp8_to_f32(scales[i * 32]);
        const float s1 = GateUp ? moe_fp8_to_f32(scales[up_offset + i * 32]) : 0.f;
        float2 wf0[8], wf1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf0[j] = moe_fp4x2_to_float2(reinterpret_cast<const uint8_t*>(&w0)[j]);
            if constexpr (GateUp)
                wf1[j] = moe_fp4x2_to_float2(reinterpret_cast<const uint8_t*>(&w1)[j]);
        }
        unsigned lo = lower, hi = upper;
        #pragma unroll
        for (unsigned m = 0; m < 8; ++m) {
            if (!(lo || hi)) break;
            unsigned route;
            if (lo) {
                route = __ffs(lo) - 1;
                lo &= lo - 1;
            } else {
                route = 32 + __ffs(hi) - 1;
                hi &= hi - 1;
            }
            const unsigned g = i * 32 + lane;
            const unsigned input_row = GateUp ? route / topk : route;
            const uint4* x = reinterpret_cast<const uint4*>(inputs + size_t(input_row) * K);
            const uint4 act[2] = {x[2 * g], x[2 * g + 1]};
            float v0 = 0.f, v1 = 0.f;
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                float2 xf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(act)[j]);
                v0 = fmaf(wf0[j].x, xf.x, fmaf(wf0[j].y, xf.y, v0));
                if constexpr (GateUp) v1 = fmaf(wf1[j].x, xf.x, fmaf(wf1[j].y, xf.y, v1));
            }
            a0[m] = fmaf(v0, s0, a0[m]);
            if constexpr (GateUp) a1[m] = fmaf(v1, s1, a1[m]);
        }
    }
    unsigned lo = lower, hi = upper;
    #pragma unroll
    for (unsigned m = 0; m < 8; ++m) {
        if (!(lo || hi)) break;
        unsigned route;
        if (lo) {
            route = __ffs(lo) - 1;
            lo &= lo - 1;
        } else {
            route = 32 + __ffs(hi) - 1;
            hi &= hi - 1;
        }
        const auto a = __float2bfloat16(warp_reduce_sum(a0[m]) * scale0);
        auto result = a;
        if constexpr (GateUp) {
            const auto b = __float2bfloat16(warp_reduce_sum(a1[m]) * scale1);
            result = __float2bfloat16(silu_f32(__bfloat162float(a)) * __bfloat162float(b));
        }
        if (lane == 0) output[size_t(route) * output_dim + row] = result;
    }
}

extern "C" __global__ void ion_moe_verify_nvfp4_gate_up(
    const uint64_t* data, const uint64_t* scales, const float* tensor_scales,
    const __nv_bfloat16* x, const uint32_t* ids, __nv_bfloat16* activations,
    uint32_t route_count, uint32_t topk
) {
    verify_nvfp4_rows<true, 2048>(data, scales, tensor_scales, x, ids, activations,
                                 route_count, topk, 512);
}

extern "C" __global__ void ion_moe_verify_nvfp4_down(
    const uint64_t* data, const uint64_t* scales, const float* tensor_scales,
    const __nv_bfloat16* activations, const uint32_t* ids, __nv_bfloat16* down_rows,
    uint32_t route_count, uint32_t topk
) {
    verify_nvfp4_rows<false, 512>(data, scales, tensor_scales, activations, ids, down_rows,
                                 route_count, topk, 2048);
}

// Apply route weights in exactly the single-token kernel's selected-rank
// order, including its BF16 projection rounding before the FP32 accumulation.
extern "C" __global__ void ion_moe_verify_nvfp4_finish(
    const __nv_bfloat16* down_rows, const float* weights, const __nv_bfloat16* shared,
    const __nv_bfloat16* gate_logits, __nv_bfloat16* output, uint32_t topk, uint32_t has_shared
) {
    const unsigned row = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (unsigned k = 0; k < topk; ++k) {
        const unsigned route = row * topk + k;
        const float w = weights[route];
        if (w != 0.0f) {
            sum = fmaf(w, __bfloat162float(down_rows[route * 2048 + d]), sum);
        }
    }
    const unsigned idx = row * 2048 + d;
    if (has_shared) sum = fmaf(sigmoid_f32(__bfloat162float(gate_logits[row])),
                               __bfloat162float(shared[idx]), sum);
    output[idx] = __float2bfloat16(sum);
}
