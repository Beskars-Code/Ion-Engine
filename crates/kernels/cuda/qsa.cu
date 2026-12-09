// Qwen Sparse Attention (QSA) kernels (M0 + M2):
// - QK-norm + partial RoPE (supports scalar or device-pointer position for CUDA Graphs)
// - KV + indexer cache append (supports scalar or device-pointer position)
// - Parallel MQA block indexer scoring (grid-stride for fixed CUDA Graph grids)
// - Parallel block-level top-k block selection with exact IEEE-754 tie-break
// - Sparse GQA prefill attention + Split-K FlashDecoding for decode

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float qsa_fp8_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t qsa_f32_to_fp8(float val) {
    __nv_fp8_e4m3 v(val);
    return v.__x;
}

__device__ __forceinline__ float qsa_fp4_to_f32(uint8_t nib) {
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = MAG[nib & 7u];
    return (nib & 8u) ? -val : val;
}

__device__ __forceinline__ float qsa_fp4_packed_lane_to_f32(uint8_t packed, uint32_t odd) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed),
        __NV_E2M1
    );
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    float2 fv = __half22float2(hh);
    return odd ? fv.y : fv.x;
#else
    return qsa_fp4_to_f32(odd ? (packed >> 4) : (packed & 0xFu));
#endif
}

// Nearest OCP FP4 E2M1 quantization in [-6, 6].
__device__ __forceinline__ uint8_t qsa_f32_to_fp4(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t code;
    if (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a < 5.0f) code = 6u;
    else code = 7u;
    return sign | code;
}

// Dequantizes one K or V element from BF16 (kv_mode=0), FP8 (kv_mode=1), or NVFP4 (kv_mode=2).
__device__ __forceinline__ float load_kv_elem(
    const void* cache,
    const void* scales,
    uint32_t kv_mode,
    uint32_t s,
    uint32_t kv_head,
    uint32_t d,
    uint32_t kv_heads,
    uint32_t head_dim
) {
    uint64_t head_slot = static_cast<uint64_t>(s) * kv_heads + kv_head;
    if (kv_mode == 0u) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(cache);
        return __bfloat162float(p[head_slot * head_dim + d]);
    }
    if (kv_mode == 1u) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache);
        const float* sc = reinterpret_cast<const float*>(scales);
        return qsa_fp8_to_f32(p[head_slot * head_dim + d]) * sc[head_slot];
    }
    // kv_mode == 2: NVFP4 packed E2M1 + per-16 FP8 scale
    const uint8_t* p = reinterpret_cast<const uint8_t*>(cache);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(scales);
    uint32_t half_dim = (head_dim + 1u) >> 1;
    uint32_t groups = (head_dim + 15u) >> 4;
    uint8_t packed = p[head_slot * half_dim + (d >> 1)];
    float g_scale = qsa_fp8_to_f32(sc[head_slot * groups + (d >> 4)]);
    return qsa_fp4_packed_lane_to_f32(packed, d & 1u) * g_scale;
}

__device__ __forceinline__ uint32_t load_start_pos(const uint32_t* pos_ptr, uint32_t fallback) {
    return pos_ptr ? *pos_ptr : fallback;
}

// Maps logical token position `pos` into the shared physical paged KV pool
// using 64-token pages (`KV_PAGE_TOKENS = 64`). NULL `block_table` = identity.
__device__ __forceinline__ uint32_t map_kv_slot(const uint32_t* block_table, uint32_t pos) {
    return block_table ? ((block_table[pos >> 6] << 6) | (pos & 63u)) : pos;
}

// Order-preserving bijection from IEEE-754 float to uint32_t (handles negative numbers cleanly).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Per-head RMSNorm followed by split-half RoPE on the first `rope_dim` elements.
__device__ __forceinline__ void head_rmsnorm_rope_impl(
    __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    uint32_t t,
    uint32_t h,
    uint32_t pos_u32,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    float eps,
    float rope_theta
) {
    extern __shared__ float smem[];
    float* s_vals = smem;
    float* s_red = s_vals + head_dim;

    __nv_bfloat16* vec = x + (static_cast<uint64_t>(t) * heads + h) * head_dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        s_vals[i] = v;
        ss += v * v;
    }
    s_red[threadIdx.x] = ss;
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float normed = __bfloat162float(
            __float2bfloat16(s_vals[i] * inv_rms * __bfloat162float(weight[i]))
        );
        s_vals[i] = normed;
    }
    __syncthreads();

    uint32_t half = rope_dim / 2;
    float pos = static_cast<float>(pos_u32);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float out_v = s_vals[i];
        if (i < half) {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            float angle = pos * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            out_v = s_vals[i] * c - s_vals[i + half] * s;
        } else if (i < rope_dim) {
            uint32_t j = i - half;
            float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / static_cast<float>(rope_dim));
            float angle = pos * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            out_v = s_vals[j] * s + s_vals[i] * c;
        }
        vec[i] = __float2bfloat16(out_v);
    }
}

// Grid: (tokens, heads). Block: power-of-two in 32..=256.
extern "C" __global__ void ion_head_rmsnorm_rope(
    __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const uint32_t* pos_ptr,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    float eps,
    float rope_theta
) {
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= tokens || h >= heads) return;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    head_rmsnorm_rope_impl(x, weight, t, h, start_pos + t, heads, head_dim, rope_dim, eps, rope_theta);
}

// Tree-depth RoPE variant (`pos = start_pos + node_depths[t]`).
extern "C" __global__ void ion_head_rmsnorm_rope_tree(
    __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const uint32_t* pos_ptr,
    const uint32_t* node_depths,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    float eps,
    float rope_theta
) {
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= tokens || h >= heads) return;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    head_rmsnorm_rope_impl(x, weight, t, h, start_pos + node_depths[t], heads, head_dim, rope_dim, eps, rope_theta);
}

// Appends K, V, and indexer K for `tokens` consecutive positions starting at `start_pos`.
extern "C" __global__ void ion_kv_cache_append(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t kv_dim,
    uint32_t idx_dim
) {
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t kv_total = static_cast<uint64_t>(tokens) * kv_dim;
    if (idx < kv_total) {
        uint32_t t = static_cast<uint32_t>(idx / kv_dim);
        uint32_t d = static_cast<uint32_t>(idx % kv_dim);
        uint32_t phys = map_kv_slot(block_table, start_pos + t);
        uint64_t dst = static_cast<uint64_t>(phys) * kv_dim + d;
        k_cache[dst] = k_in[idx];
        v_cache[dst] = v_in[idx];
    }
    uint64_t idx_total = static_cast<uint64_t>(tokens) * idx_dim;
    if (idx_dim > 0u && idx_k_cache != nullptr && idx < idx_total) {
        uint32_t t = static_cast<uint32_t>(idx / idx_dim);
        uint32_t d = static_cast<uint32_t>(idx % idx_dim);
        uint32_t phys = map_kv_slot(block_table, start_pos + t);
        uint64_t dst = static_cast<uint64_t>(phys) * idx_dim + d;
        idx_k_cache[dst] = idx_k_in[idx];
    }
}

struct QsaAcceptedPath {
    uint32_t nodes[8];
    uint32_t len;
};

// Commits `path.len` accepted BF16 tree nodes into paged KV cache at `start_pos..start_pos+path.len`.
extern "C" __global__ void ion_kv_cache_append_tree(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* block_table,
    QsaAcceptedPath path,
    uint32_t start_pos,
    uint32_t kv_dim,
    uint32_t idx_dim
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t kv_total = static_cast<uint64_t>(path.len) * kv_dim;
    if (idx < kv_total) {
        uint32_t r = static_cast<uint32_t>(idx / kv_dim);
        uint32_t d = static_cast<uint32_t>(idx % kv_dim);
        uint32_t src_node = path.nodes[r];
        uint32_t phys = map_kv_slot(block_table, start_pos + r);
        uint64_t src = static_cast<uint64_t>(src_node) * kv_dim + d;
        uint64_t dst = static_cast<uint64_t>(phys) * kv_dim + d;
        k_cache[dst] = k_in[src];
        v_cache[dst] = v_in[src];
    }
    uint64_t idx_total = static_cast<uint64_t>(path.len) * idx_dim;
    if (idx_dim > 0u && idx_k_cache != nullptr && idx < idx_total) {
        uint32_t r = static_cast<uint32_t>(idx / idx_dim);
        uint32_t d = static_cast<uint32_t>(idx % idx_dim);
        uint32_t src_node = path.nodes[r];
        uint32_t phys = map_kv_slot(block_table, start_pos + r);
        uint64_t src = static_cast<uint64_t>(src_node) * idx_dim + d;
        uint64_t dst = static_cast<uint64_t>(phys) * idx_dim + d;
        idx_k_cache[dst] = idx_k_in[src];
    }
}

__device__ __forceinline__ void kv_cache_append_quant_one(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    uint8_t* k_cache,
    uint8_t* v_cache,
    void* k_scales,
    void* v_scales,
    __nv_bfloat16* idx_k_cache,
    uint32_t src_row,
    uint32_t phys,
    uint32_t kh,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t idx_dim,
    uint32_t kv_mode
) {
    uint32_t tid = threadIdx.x;
    if (kh == 0u && idx_dim > 0u && idx_k_cache != nullptr) {
        for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
            idx_k_cache[static_cast<uint64_t>(phys) * idx_dim + d] =
                idx_k_in[static_cast<uint64_t>(src_row) * idx_dim + d];
        }
    }

    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_v = s_k + head_dim;
    float* s_red = s_v + head_dim;

    uint64_t src_base = (static_cast<uint64_t>(src_row) * kv_heads + kh) * head_dim;
    uint64_t dst_head = static_cast<uint64_t>(phys) * kv_heads + kh;

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(k_in[src_base + d]);
        float vv = __bfloat162float(v_in[src_base + d]);
        s_k[d] = kv;
        s_v[d] = vv;
        float ak = fabsf(kv);
        float av = fabsf(vv);
        if (ak > k_max) k_max = ak;
        if (av > v_max) v_max = av;
    }
    __syncthreads();

    if (kv_mode == 1u) {
        s_red[tid] = k_max;
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
            __syncthreads();
        }
        float k_scale = fmaxf(s_red[0] / 448.0f, 1.0e-12f);
        __syncthreads();

        s_red[tid] = v_max;
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
            __syncthreads();
        }
        float v_scale = fmaxf(s_red[0] / 448.0f, 1.0e-12f);
        __syncthreads();

        if (tid == 0u) {
            reinterpret_cast<float*>(k_scales)[dst_head] = k_scale;
            reinterpret_cast<float*>(v_scales)[dst_head] = v_scale;
        }
        float inv_k = 1.0f / k_scale;
        float inv_v = 1.0f / v_scale;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            k_cache[dst_head * head_dim + d] = qsa_f32_to_fp8(fminf(fmaxf(s_k[d] * inv_k, -448.0f), 448.0f));
            v_cache[dst_head * head_dim + d] = qsa_f32_to_fp8(fminf(fmaxf(s_v[d] * inv_v, -448.0f), 448.0f));
        }
    } else {
        uint32_t groups = (head_dim + 15u) >> 4;
        uint32_t half_dim = (head_dim + 1u) >> 1;
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_scales);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_scales);
        for (uint32_t g = tid; g < groups; g += blockDim.x) {
            uint32_t d0 = g * 16u;
            uint32_t d1 = (d0 + 16u < head_dim) ? (d0 + 16u) : head_dim;
            float gk_max = 0.0f;
            float gv_max = 0.0f;
            for (uint32_t d = d0; d < d1; ++d) {
                gk_max = fmaxf(gk_max, fabsf(s_k[d]));
                gv_max = fmaxf(gv_max, fabsf(s_v[d]));
            }
            uint8_t k_sc_u8 = qsa_f32_to_fp8(fminf(fmaxf(gk_max / 6.0f, 1.0e-5f), 448.0f));
            uint8_t v_sc_u8 = qsa_f32_to_fp8(fminf(fmaxf(gv_max / 6.0f, 1.0e-5f), 448.0f));
            float k_sc = fmaxf(qsa_fp8_to_f32(k_sc_u8), 1.0e-6f);
            float v_sc = fmaxf(qsa_fp8_to_f32(v_sc_u8), 1.0e-6f);
            ks[dst_head * groups + g] = k_sc_u8;
            vs[dst_head * groups + g] = v_sc_u8;

            float inv_k = 1.0f / k_sc;
            float inv_v = 1.0f / v_sc;
            for (uint32_t d = d0; d < d1; d += 2u) {
                uint8_t k0 = qsa_f32_to_fp4(s_k[d] * inv_k);
                uint8_t k1 = (d + 1u < d1) ? qsa_f32_to_fp4(s_k[d + 1u] * inv_k) : 0u;
                uint8_t v0 = qsa_f32_to_fp4(s_v[d] * inv_v);
                uint8_t v1 = (d + 1u < d1) ? qsa_f32_to_fp4(s_v[d + 1u] * inv_v) : 0u;
                k_cache[dst_head * half_dim + (d >> 1)] = k0 | (k1 << 4);
                v_cache[dst_head * half_dim + (d >> 1)] = v0 | (v1 << 4);
            }
        }
    }
}

// Quantized KV cache append (M3) for FP8 (kv_mode=1) and NVFP4 (kv_mode=2).
// Grid: (tokens, kv_heads), Block: power-of-two in 32..=256.
// Shared memory: (2 * head_dim + blockDim.x) * sizeof(float).
extern "C" __global__ void ion_kv_cache_append_quant(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    uint8_t* k_cache,
    uint8_t* v_cache,
    void* k_scales,
    void* v_scales,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t idx_dim,
    uint32_t kv_mode
) {
    uint32_t t = blockIdx.x;
    uint32_t kh = blockIdx.y;
    if (t >= tokens || kh >= kv_heads) return;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t phys = map_kv_slot(block_table, start_pos + t);
    kv_cache_append_quant_one(
        k_in, v_in, idx_k_in, k_cache, v_cache, k_scales, v_scales, idx_k_cache,
        t, phys, kh, kv_heads, head_dim, idx_dim, kv_mode
    );
}

// Commits `path.len` accepted tree nodes into quantized paged KV cache at `start_pos..start_pos+path.len`.
extern "C" __global__ void ion_kv_cache_append_quant_tree(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    uint8_t* k_cache,
    uint8_t* v_cache,
    void* k_scales,
    void* v_scales,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* block_table,
    QsaAcceptedPath path,
    uint32_t start_pos,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t idx_dim,
    uint32_t kv_mode
) {
    uint32_t r = blockIdx.x;
    uint32_t kh = blockIdx.y;
    if (r >= path.len || kh >= kv_heads) return;
    uint32_t src_node = path.nodes[r];
    uint32_t phys = map_kv_slot(block_table, start_pos + r);
    kv_cache_append_quant_one(
        k_in, v_in, idx_k_in, k_cache, v_cache, k_scales, v_scales, idx_k_cache,
        src_node, phys, kh, kv_heads, head_dim, idx_dim, kv_mode
    );
}

// Computes per-block max indexer score for each (query token t, block blk) using
// a grid-stride loop over active blocks so fixed-grid CUDA Graphs handle any context length.
extern "C" __global__ void ion_qsa_block_scores(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    const float* idx_head_weights,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride
) {
    uint32_t t = blockIdx.y;
    if (t >= tokens) return;

    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t seq_len = start_pos + t + 1;
    uint32_t active_blocks = (seq_len + block_size - 1) / block_size;
    if (active_blocks > scores_stride) active_blocks = scores_stride;

    const __nv_bfloat16* q_tok = idx_q + static_cast<uint64_t>(t) * idx_heads * idx_head_dim;
    uint32_t grid_stride = gridDim.x * blockDim.x;
    for (uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x; blk < active_blocks; blk += grid_stride) {
        uint32_t s0 = blk * block_size;
        uint32_t s1 = s0 + block_size;
        if (s1 > seq_len) s1 = seq_len;

        float best = -1.0e30f;
        for (uint32_t s = s0; s < s1; ++s) {
            uint32_t phys = map_kv_slot(block_table, s);
            const __nv_bfloat16* k_tok = idx_k_cache + static_cast<uint64_t>(phys) * idx_head_dim;
            float score = 0.0f;
            for (uint32_t h = 0; h < idx_heads; ++h) {
                const __nv_bfloat16* q_h = q_tok + h * idx_head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < idx_head_dim; ++d) {
                    dot += __bfloat162float(q_h[d]) * __bfloat162float(k_tok[d]);
                }
                if (dot > 0.0f) {
                    score += idx_head_weights[h] * dot;
                }
            }
            if (score > best) best = score;
        }
        block_scores[static_cast<uint64_t>(t) * scores_stride + blk] = best;
    }
}

// Parallel 256-thread Hillis-Steele inclusive scan in `s_buf[0..256]`.
__device__ __forceinline__ void qsa_scan_256(uint32_t* s_buf, uint32_t tid) {
    #pragma unroll
    for (uint32_t offset = 1u; offset < 256u; offset <<= 1) {
        uint32_t add = (tid >= offset) ? s_buf[tid - offset] : 0u;
        __syncthreads();
        s_buf[tid] += add;
        __syncthreads();
    }
}

// Finds the descending bin index in `s_hist[0..num_bins]` where cumulative count crosses `remaining`.
// Requires `blockDim.x == 256` and `num_bins` divisible by 256 (`1024` or `2048`).
__device__ __forceinline__ void qsa_hist_find_bin(
    const uint32_t* s_hist,
    uint32_t num_bins,
    uint32_t remaining,
    uint32_t* s_buf,
    uint32_t* s_found,
    uint32_t tid
) {
    uint32_t per_t = num_bins >> 8;
    uint32_t chunk = 255u - tid;
    uint32_t bin_hi = (chunk + 1u) * per_t - 1u;
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < per_t; ++i) {
        sum += s_hist[bin_hi - i];
    }
    s_buf[tid] = sum;
    __syncthreads();
    qsa_scan_256(s_buf, tid);
    uint32_t prev = (tid == 0u) ? 0u : s_buf[tid - 1u];
    uint32_t cur = s_buf[tid];
    if (prev < remaining && cur >= remaining) {
        uint32_t acc = prev;
        for (uint32_t i = 0u; i < per_t; ++i) {
            uint32_t b = bin_hi - i;
            uint32_t c = s_hist[b];
            if (acc + c >= remaining) {
                s_found[0] = b;
                s_found[1] = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
}

// Exact 4-pass radix top-k over `scores[0..n]` choosing `want` largest ordered IEEE-754 keys
// with deterministic smaller-index tie breaking, emitted in ascending block order into `out[0..want]`.
// Requires `blockDim.x == 256` and `0 < want < n`.
__device__ __forceinline__ void qsa_radix_select_topk(
    const float* scores,
    uint32_t n,
    uint32_t want,
    uint32_t* out,
    uint32_t tid
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_buf[256];
    __shared__ uint32_t s_found[2];
    __shared__ uint32_t s_write_pos;
    __shared__ uint32_t s_tie_taken;

    // Pass 0: top 11 bits (31..21), 2048 bins.
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    __syncthreads();
    for (uint32_t b = tid; b < n; b += 256u) {
        uint32_t key = float_to_ordered_u32(scores[b]);
        atomicAdd(&s_hist[key >> 21], 1u);
    }
    __syncthreads();
    qsa_hist_find_bin(s_hist, 2048u, want, s_buf, s_found, tid);
    uint32_t bin0 = s_found[0];
    uint32_t remaining = want - s_found[1];

    // Pass 1: middle 11 bits (20..10), 2048 bins.
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    __syncthreads();
    for (uint32_t b = tid; b < n; b += 256u) {
        uint32_t key = float_to_ordered_u32(scores[b]);
        if ((key >> 21) == bin0) {
            atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
        }
    }
    __syncthreads();
    qsa_hist_find_bin(s_hist, 2048u, remaining, s_buf, s_found, tid);
    uint32_t bin1 = s_found[0];
    remaining -= s_found[1];
    uint32_t hi22 = (bin0 << 11) | bin1;

    // Pass 2: low 10 bits (9..0), 1024 bins.
    for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
    __syncthreads();
    for (uint32_t b = tid; b < n; b += 256u) {
        uint32_t key = float_to_ordered_u32(scores[b]);
        if ((key >> 10) == hi22) {
            atomicAdd(&s_hist[key & 1023u], 1u);
        }
    }
    __syncthreads();
    qsa_hist_find_bin(s_hist, 1024u, remaining, s_buf, s_found, tid);
    uint32_t tau_key = (hi22 << 10) | s_found[0];
    uint32_t tie_budget = remaining - s_found[1];

    // Pass 3: single ascending compaction pass with exact smaller-ID tie-break.
    if (tid == 0u) {
        s_write_pos = 0u;
        s_tie_taken = 0u;
    }
    __syncthreads();

    for (uint32_t base = 0u; base < n; base += 256u) {
        uint32_t b = base + tid;
        uint32_t is_strict = 0u;
        uint32_t is_tie = 0u;
        if (b < n) {
            uint32_t key = float_to_ordered_u32(scores[b]);
            is_strict = (key > tau_key) ? 1u : 0u;
            is_tie = (key == tau_key) ? 1u : 0u;
        }
        uint32_t tie_base = s_tie_taken;
        s_buf[tid] = is_tie;
        __syncthreads();
        qsa_scan_256(s_buf, tid);
        uint32_t tie_prefix = s_buf[tid];
        uint32_t chunk_ties = s_buf[255];
        __syncthreads();

        uint32_t keep = is_strict | ((is_tie && (tie_base + tie_prefix <= tie_budget)) ? 1u : 0u);
        if (tid == 0u) s_tie_taken = tie_base + chunk_ties;

        s_buf[tid] = keep;
        __syncthreads();
        qsa_scan_256(s_buf, tid);
        uint32_t chunk_base = s_write_pos;
        if (keep) {
            out[chunk_base + s_buf[tid] - 1u] = b;
        }
        __syncthreads();
        if (tid == 255u) {
            s_write_pos = chunk_base + s_buf[255];
        }
        __syncthreads();
    }
}

// Parallel block-level top-k selection (M2 + 1M radix): 1 block (256 threads) per token.
// Always retains the current block (`last_blk`) and chooses exact top `(topk_blocks - 1)`
// prior blocks with deterministic smaller-index tie-breaking, emitted in ascending order.
extern "C" __global__ void ion_qsa_select_topk(
    const float* block_scores,
    uint32_t* selected_blocks,
    uint32_t* selected_counts,
    const uint32_t* pos_ptr,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    uint32_t tid = threadIdx.x;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t seq_len = start_pos + t + 1u;
    uint32_t num_blocks = (seq_len + block_size - 1u) / block_size;
    if (num_blocks > scores_stride) num_blocks = scores_stride;
    uint32_t* out = selected_blocks + static_cast<uint64_t>(t) * topk_blocks;

    if (num_blocks <= topk_blocks) {
        for (uint32_t b = tid; b < num_blocks; b += blockDim.x) {
            out[b] = b;
        }
        if (tid == 0u) selected_counts[t] = num_blocks;
        return;
    }

    uint32_t last_blk = num_blocks - 1u;
    uint32_t want_prior = topk_blocks - 1u;
    if (want_prior > 0u) {
        const float* scores = block_scores + static_cast<uint64_t>(t) * scores_stride;
        qsa_radix_select_topk(scores, last_blk, want_prior, out, tid);
    }

    if (tid == 0u) {
        out[want_prior] = last_blk;
        selected_counts[t] = topk_blocks;
    }
}

// Maps a compressed QSA group index (`blk = pos / block_size`) into the paged pool when
// `KV_PAGE_TOKENS (64)` is divisible by `block_size` (`groups_per_page = 64 / block_size`).
__device__ __forceinline__ uint32_t map_kv_group(
    const uint32_t* block_table,
    uint32_t blk,
    uint32_t groups_per_page
) {
    if (block_table == nullptr) return blk;
    uint32_t page = blk / groups_per_page;
    uint32_t off = blk - page * groups_per_page;
    return block_table[page] * groups_per_page + off;
}

// Compresses one completed `block_size`-token group (already accumulated as BF16 mean in `s_k`)
// via `+1`-shifted `idx_k_norm` RMSNorm + group-start RoPE and stores BF16 into `idx_k_cache`.
__device__ __forceinline__ void qsa_compress_group_store(
    float* s_k,
    float* s_red,
    const __nv_bfloat16* idx_k_norm,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* block_table,
    uint32_t g,
    uint32_t idx_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    float eps,
    float rope_theta,
    float local_ss
) {
    uint32_t tid = threadIdx.x;
    s_red[tid] = local_ss;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(s_red[0] / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
        s_k[d] = __bfloat162float(
            __float2bfloat16(s_k[d] * inv_rms * __bfloat162float(idx_k_norm[d]))
        );
    }
    __syncthreads();

    uint32_t half = rope_dim / 2u;
    float group_pos = static_cast<float>(g * block_size);
    for (uint32_t d = tid; d < half; d += blockDim.x) {
        float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        float angle = group_pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float a = s_k[d];
        float b = s_k[d + half];
        s_k[d] = __bfloat162float(__float2bfloat16(a * c - b * s));
        s_k[d + half] = __bfloat162float(__float2bfloat16(a * s + b * c));
    }
    __syncthreads();

    uint32_t phys_g = map_kv_group(block_table, g, 64u / block_size);
    __nv_bfloat16* dst = idx_k_cache + static_cast<uint64_t>(phys_g) * idx_dim;
    for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
        dst[d] = __float2bfloat16(s_k[d]);
    }
    __syncthreads();
}

// Race-free online official QSA indexer compression:
// CTA 0 owns the only group that may bridge `idx_k_tail` (gi == 0) AND updates `idx_k_tail`
// for the new incomplete remainder after compressing gi == 0; CTAs >= 1 only touch `idx_k_in`.
template<bool IsTree>
__device__ __forceinline__ void qsa_compress_idx_k_impl(
    const __nv_bfloat16* idx_k_in,
    __nv_bfloat16* idx_k_tail,
    const __nv_bfloat16* idx_k_norm,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    QsaAcceptedPath path,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    float eps,
    float rope_theta
) {
    uint32_t count = IsTree ? path.len : tokens;
    if (count == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t start_pos = (pos_ptr != nullptr) ? (*pos_ptr + start_pos_val) : start_pos_val;
    uint32_t end_pos = start_pos + count;
    uint32_t g_first = start_pos / block_size;
    uint32_t g_end = end_pos / block_size;
    uint32_t old_rem = start_pos - g_first * block_size;
    uint32_t new_rem = end_pos - g_end * block_size;

    if (g_end == g_first) {
        if (blockIdx.x != 0u) return;
        for (uint32_t r = 0u; r < count; ++r) {
            uint32_t src_row = IsTree ? path.nodes[r] : r;
            const __nv_bfloat16* src = idx_k_in + static_cast<uint64_t>(src_row) * idx_dim;
            __nv_bfloat16* dst = idx_k_tail + static_cast<uint64_t>(old_rem + r) * idx_dim;
            for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
                dst[d] = src[d];
            }
        }
        return;
    }

    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_red = s_k + idx_dim;
    float inv_group = 1.0f / static_cast<float>(block_size);
    uint32_t num_groups = g_end - g_first;

    for (uint32_t gi = blockIdx.x; gi < num_groups; gi += gridDim.x) {
        uint32_t g = g_first + gi;
        uint32_t s0 = g * block_size;
        float local_ss = 0.0f;
        for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
            float sum_k = 0.0f;
            for (uint32_t j = 0u; j < block_size; ++j) {
                uint32_t pos = s0 + j;
                __nv_bfloat16 val;
                if (pos < start_pos) {
                    val = idx_k_tail[static_cast<uint64_t>(j) * idx_dim + d];
                } else {
                    uint32_t r = pos - start_pos;
                    uint32_t src_row = IsTree ? path.nodes[r] : r;
                    val = idx_k_in[static_cast<uint64_t>(src_row) * idx_dim + d];
                }
                sum_k += __bfloat162float(val);
            }
            float mean_bf16 = __bfloat162float(__float2bfloat16(sum_k * inv_group));
            s_k[d] = mean_bf16;
            local_ss += mean_bf16 * mean_bf16;
        }
        qsa_compress_group_store(
            s_k, s_red, idx_k_norm, idx_k_cache, block_table,
            g, idx_dim, rope_dim, block_size, eps, rope_theta, local_ss
        );
    }

    if (blockIdx.x == 0u && new_rem > 0u) {
        uint32_t tail_src_base = count - new_rem;
        for (uint32_t j = 0u; j < new_rem; ++j) {
            uint32_t r = tail_src_base + j;
            uint32_t src_row = IsTree ? path.nodes[r] : r;
            const __nv_bfloat16* src = idx_k_in + static_cast<uint64_t>(src_row) * idx_dim;
            __nv_bfloat16* dst = idx_k_tail + static_cast<uint64_t>(j) * idx_dim;
            for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
                dst[d] = src[d];
            }
        }
    }
}

extern "C" __global__ void ion_qsa_compress_idx_k(
    const __nv_bfloat16* idx_k_in,
    __nv_bfloat16* idx_k_tail,
    const __nv_bfloat16* idx_k_norm,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    float eps,
    float rope_theta
) {
    QsaAcceptedPath empty{};
    qsa_compress_idx_k_impl<false>(
        idx_k_in, idx_k_tail, idx_k_norm, idx_k_cache, pos_ptr, block_table,
        empty, tokens, start_pos_val, idx_dim, rope_dim, block_size, eps, rope_theta
    );
}

extern "C" __global__ void ion_qsa_compress_idx_k_tree(
    const __nv_bfloat16* idx_k_in,
    __nv_bfloat16* idx_k_tail,
    const __nv_bfloat16* idx_k_norm,
    __nv_bfloat16* idx_k_cache,
    const uint32_t* block_table,
    QsaAcceptedPath path,
    uint32_t start_pos_val,
    uint32_t idx_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    float eps,
    float rope_theta
) {
    qsa_compress_idx_k_impl<true>(
        idx_k_in, idx_k_tail, idx_k_norm, idx_k_cache, nullptr, block_table,
        path, 0u, start_pos_val, idx_dim, rope_dim, block_size, eps, rope_theta
    );
}

// Warp-tiled multi-row scorer over pre-compressed official QSA indexer keys (`idx_k_cache`).
// Loads each compressed key group ONCE into registers and scores all `tokens` query rows
// (64x less bandwidth at M=16 / 1M context than per-row raw re-compression).
// Grid: (grid_blocks, 1, 1), Block: 128 threads (4 warps).
template<bool PrefixOnly>
__device__ __forceinline__ void qsa_block_scores_compressed_impl(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_warp = blockIdx.x * 4u + warp_id;
    uint32_t total_warps = gridDim.x * 4u;

    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t max_seq = PrefixOnly ? start_pos : (start_pos + tokens);
    uint32_t max_groups = max_seq / block_size;
    if (max_groups > scores_stride) max_groups = scores_stride;
    if (max_groups == 0u) return;

    uint32_t groups_per_page = 64u / block_size;
    float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));

    if (idx_head_dim == 128u) {
        for (uint32_t blk = g_warp; blk < max_groups; blk += total_warps) {
            uint32_t phys_g = map_kv_group(block_table, blk, groups_per_page);
            const uint2 k_raw = reinterpret_cast<const uint2*>(
                idx_k_cache + static_cast<uint64_t>(phys_g) * 128u
            )[lane];
            __nv_bfloat162 k01 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.x);
            __nv_bfloat162 k23 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.y);
            float k0 = __bfloat162float(k01.x);
            float k1 = __bfloat162float(k01.y);
            float k2 = __bfloat162float(k23.x);
            float k3 = __bfloat162float(k23.y);

            uint32_t t_start = 0u;
            if (!PrefixOnly) {
                uint32_t need = (blk + 1u) * block_size;
                t_start = (need > start_pos + 1u) ? (need - start_pos - 1u) : 0u;
            }
            for (uint32_t t = t_start; t < tokens; ++t) {
                const __nv_bfloat16* q_tok = idx_q + static_cast<uint64_t>(t) * idx_heads * 128u;
                float total_score = 0.0f;
                for (uint32_t h = 0u; h < idx_heads; ++h) {
                    const uint2 q_raw = reinterpret_cast<const uint2*>(
                        q_tok + static_cast<uint64_t>(h) * 128u
                    )[lane];
                    __nv_bfloat162 q01 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.x);
                    __nv_bfloat162 q23 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.y);
                    float dot = fmaf(
                        __bfloat162float(q01.x), k0,
                        fmaf(
                            __bfloat162float(q01.y), k1,
                            fmaf(
                                __bfloat162float(q23.x), k2,
                                __bfloat162float(q23.y) * k3
                            )
                        )
                    );
                    #pragma unroll
                    for (int offset = 16; offset >= 1; offset >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                    }
                    if (dot > 0.0f) total_score += dot * inv_sqrt_d;
                }
                if (lane == 0u) {
                    block_scores[static_cast<uint64_t>(t) * scores_stride + blk] = total_score;
                }
            }
        }
        return;
    }

    for (uint32_t blk = g_warp; blk < max_groups; blk += total_warps) {
        uint32_t phys_g = map_kv_group(block_table, blk, groups_per_page);
        const __nv_bfloat16* k_grp = idx_k_cache + static_cast<uint64_t>(phys_g) * idx_head_dim;
        uint32_t t_start = 0u;
        if (!PrefixOnly) {
            uint32_t need = (blk + 1u) * block_size;
            t_start = (need > start_pos + 1u) ? (need - start_pos - 1u) : 0u;
        }
        for (uint32_t t = t_start; t < tokens; ++t) {
            const __nv_bfloat16* q_tok = idx_q + static_cast<uint64_t>(t) * idx_heads * idx_head_dim;
            float total_score = 0.0f;
            for (uint32_t h = 0u; h < idx_heads; ++h) {
                const __nv_bfloat16* q_h = q_tok + static_cast<uint64_t>(h) * idx_head_dim;
                float dot = 0.0f;
                for (uint32_t d = lane; d < idx_head_dim; d += 32u) {
                    dot += __bfloat162float(q_h[d]) * __bfloat162float(k_grp[d]);
                }
                #pragma unroll
                for (int offset = 16; offset >= 1; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                if (dot > 0.0f) total_score += dot * inv_sqrt_d;
            }
            if (lane == 0u) {
                block_scores[static_cast<uint64_t>(t) * scores_stride + blk] = total_score;
            }
        }
    }
}

extern "C" __global__ void ion_qsa_block_scores_compressed(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride
) {
    qsa_block_scores_compressed_impl<false>(
        idx_q, idx_k_cache, block_scores, pos_ptr, block_table,
        tokens, start_pos_val, idx_heads, idx_head_dim, block_size, scores_stride
    );
}

extern "C" __global__ void ion_qsa_block_scores_compressed_tree(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride
) {
    qsa_block_scores_compressed_impl<true>(
        idx_q, idx_k_cache, block_scores, pos_ptr, block_table,
        tokens, start_pos_val, idx_heads, idx_head_dim, block_size, scores_stride
    );
}

// Official Qwen4MoeTextSparseIndexer compressed-key block scoring (F18):
// For each complete compression group `blk` (`0..seq_len / block_size`), averages raw
// keys across `block_size` tokens in FP32, rounds to BF16, applies `+1`-shifted
// `k_layernorm`, applies partial RoPE at group-start position `blk * block_size`,
// and scores `sum_h relu(dot(idx_q[t, h], k_group)) / sqrt(idx_head_dim)`.
// Grid: (grid_blocks, tokens, 1), Block: power-of-two in 32..=256.
// Shared memory: (idx_head_dim + blockDim.x) * sizeof(float).
template<bool PrefixOnly>
__device__ __forceinline__ void qsa_block_scores_official_impl(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    const __nv_bfloat16* idx_k_norm,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    float eps,
    float rope_theta
) {
    uint32_t t = blockIdx.y;
    if (t >= tokens) return;

    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_red = s_k + idx_head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t seq_len = PrefixOnly ? start_pos : (start_pos + t + 1u);
    uint32_t complete_groups = seq_len / block_size;
    if (complete_groups > scores_stride) complete_groups = scores_stride;

    float inv_group = 1.0f / static_cast<float>(block_size);
    float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(idx_head_dim));
    uint32_t half = rope_dim / 2;
    const __nv_bfloat16* q_tok = idx_q + static_cast<uint64_t>(t) * idx_heads * idx_head_dim;

    for (uint32_t blk = blockIdx.x; blk < complete_groups; blk += gridDim.x) {
        uint32_t s0 = blk * block_size;
        float local_ss = 0.0f;
        for (uint32_t d = tid; d < idx_head_dim; d += blockDim.x) {
            float sum_k = 0.0f;
            for (uint32_t j = 0; j < block_size; ++j) {
                uint32_t phys = map_kv_slot(block_table, s0 + j);
                sum_k += __bfloat162float(idx_k_cache[static_cast<uint64_t>(phys) * idx_head_dim + d]);
            }
            float mean_bf16 = __bfloat162float(__float2bfloat16(sum_k * inv_group));
            s_k[d] = mean_bf16;
            local_ss += mean_bf16 * mean_bf16;
        }
        s_red[tid] = local_ss;
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float inv_rms = 1.0f / sqrtf(s_red[0] / static_cast<float>(idx_head_dim) + eps);
        __syncthreads();

        for (uint32_t d = tid; d < idx_head_dim; d += blockDim.x) {
            float normed = __bfloat162float(
                __float2bfloat16(s_k[d] * inv_rms * __bfloat162float(idx_k_norm[d]))
            );
            s_k[d] = normed;
        }
        __syncthreads();

        float group_pos = static_cast<float>(s0);
        for (uint32_t d = tid; d < half; d += blockDim.x) {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
            float angle = group_pos * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float a = s_k[d];
            float b = s_k[d + half];
            s_k[d] = __bfloat162float(__float2bfloat16(a * c - b * s));
            s_k[d + half] = __bfloat162float(__float2bfloat16(a * s + b * c));
        }
        __syncthreads();

        float total_score = 0.0f;
        for (uint32_t h = 0; h < idx_heads; ++h) {
            const __nv_bfloat16* q_h = q_tok + static_cast<uint64_t>(h) * idx_head_dim;
            float local_dot = 0.0f;
            for (uint32_t d = tid; d < idx_head_dim; d += blockDim.x) {
                local_dot += __bfloat162float(q_h[d]) * s_k[d];
            }
            s_red[tid] = local_dot;
            __syncthreads();
            for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) s_red[tid] += s_red[tid + stride];
                __syncthreads();
            }
            if (tid == 0 && s_red[0] > 0.0f) {
                total_score += s_red[0] * inv_sqrt_d;
            }
            __syncthreads();
        }
        if (tid == 0) {
            block_scores[static_cast<uint64_t>(t) * scores_stride + blk] = total_score;
        }
    }
}

extern "C" __global__ void ion_qsa_block_scores_official(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    const __nv_bfloat16* idx_k_norm,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    float eps,
    float rope_theta
) {
    qsa_block_scores_official_impl<false>(
        idx_q, idx_k_cache, idx_k_norm, block_scores, pos_ptr, block_table,
        tokens, start_pos_val, idx_heads, idx_head_dim, rope_dim, block_size,
        scores_stride, eps, rope_theta
    );
}

extern "C" __global__ void ion_qsa_block_scores_official_tree(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_cache,
    const __nv_bfloat16* idx_k_norm,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t rope_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    float eps,
    float rope_theta
) {
    qsa_block_scores_official_impl<true>(
        idx_q, idx_k_cache, idx_k_norm, block_scores, pos_ptr, block_table,
        tokens, start_pos_val, idx_heads, idx_head_dim, rope_dim, block_size,
        scores_stride, eps, rope_theta
    );
}

template<bool PrefixOnly>
__device__ __forceinline__ void qsa_select_topk_official_impl(
    const float* block_scores,
    uint32_t* selected_blocks,
    uint32_t* selected_counts,
    const uint32_t* pos_ptr,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    uint32_t tid = threadIdx.x;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t seq_len = PrefixOnly ? start_pos : (start_pos + t + 1u);
    uint32_t complete_groups = seq_len / block_size;
    if (complete_groups > scores_stride) complete_groups = scores_stride;
    uint32_t has_tail = (seq_len % block_size) != 0u ? 1u : 0u;
    uint32_t sel_stride = topk_blocks + 1u;
    uint32_t* out = selected_blocks + static_cast<uint64_t>(t) * sel_stride;

    if (complete_groups <= topk_blocks) {
        for (uint32_t b = tid; b < complete_groups; b += blockDim.x) {
            out[b] = b;
        }
        if (tid == 0u) {
            if (has_tail) {
                out[complete_groups] = complete_groups;
            }
            selected_counts[t] = complete_groups + has_tail;
        }
        return;
    }

    const float* scores = block_scores + static_cast<uint64_t>(t) * scores_stride;
    qsa_radix_select_topk(scores, complete_groups, topk_blocks, out, tid);

    if (tid == 0u) {
        if (has_tail) {
            out[topk_blocks] = complete_groups;
        }
        selected_counts[t] = topk_blocks + has_tail;
    }
}

extern "C" __global__ void ion_qsa_select_topk_official(
    const float* block_scores,
    uint32_t* selected_blocks,
    uint32_t* selected_counts,
    const uint32_t* pos_ptr,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    qsa_select_topk_official_impl<false>(
        block_scores, selected_blocks, selected_counts, pos_ptr,
        tokens, start_pos_val, block_size, scores_stride, topk_blocks
    );
}

extern "C" __global__ void ion_qsa_select_topk_official_tree(
    const float* block_scores,
    uint32_t* selected_blocks,
    uint32_t* selected_counts,
    const uint32_t* pos_ptr,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    qsa_select_topk_official_impl<true>(
        block_scores, selected_blocks, selected_counts, pos_ptr,
        tokens, start_pos_val, block_size, scores_stride, topk_blocks
    );
}

// Deduplicates selected sparse block IDs across `rows` (`<= 16`) into `unique_blocks[0..U]`
// and remaps `sel_blocks[r, j]` -> `staged_sel_blocks[r, j] = u` in one 256-thread CTA (<5 us).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_qsa_dedup_blocks(
    const uint32_t* sel_blocks,
    const uint32_t* sel_counts,
    uint32_t* hash_key,
    uint32_t* hash_val,
    uint32_t* unique_blocks,
    uint32_t* staged_sel_blocks,
    uint32_t* stage_count,
    uint32_t rows,
    uint32_t sel_stride,
    uint32_t hash_mask
) {
    __shared__ uint32_t s_unique_cnt;
    uint32_t tid = threadIdx.x;
    uint32_t hash_cap = hash_mask + 1u;
    for (uint32_t i = tid; i < hash_cap; i += blockDim.x) {
        hash_key[i] = 0xFFFFFFFFu;
    }
    if (tid == 0u) s_unique_cnt = 0u;
    __syncthreads();

    uint32_t total = rows * sel_stride;
    for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
        uint32_t r = idx / sel_stride;
        uint32_t j = idx - r * sel_stride;
        if (j >= sel_counts[r]) continue;
        uint32_t blk = sel_blocks[idx];
        uint32_t slot = (blk * 2654435761u) & hash_mask;
        while (true) {
            uint32_t prev = atomicCAS(&hash_key[slot], 0xFFFFFFFFu, blk);
            if (prev == 0xFFFFFFFFu) {
                uint32_t u = atomicAdd(&s_unique_cnt, 1u);
                hash_val[slot] = u;
                unique_blocks[u] = blk;
                break;
            }
            if (prev == blk) break;
            slot = (slot + 1u) & hash_mask;
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
        uint32_t r = idx / sel_stride;
        uint32_t j = idx - r * sel_stride;
        if (j >= sel_counts[r]) continue;
        uint32_t blk = sel_blocks[idx];
        uint32_t slot = (blk * 2654435761u) & hash_mask;
        while (hash_key[slot] != blk) {
            slot = (slot + 1u) & hash_mask;
        }
        staged_sel_blocks[idx] = hash_val[slot];
    }
    if (tid == 0u) {
        stage_count[0] = s_unique_cnt;
    }
}

// Gathers unique selected sparse KV blocks from `DEVICEMAP` pinned host RAM into a contiguous
// VRAM staging buffer using coalesced 128-bit `uint4` loads so FlashDecoding runs at GDDR7 speed.
// Grid: (min(max_unique, 512), 1, 1), Block: (128, 1, 1) (4 warps = 4 blocks per CTA iteration).
extern "C" __global__ void ion_qsa_gather_sparse_kv(
    const void* src_k,
    const void* src_v,
    const void* src_k_scales,
    const void* src_v_scales,
    void* dst_k,
    void* dst_v,
    void* dst_k_scales,
    void* dst_v_scales,
    const uint32_t* unique_blocks,
    const uint32_t* stage_count,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t start_pos_val,
    uint32_t rows,
    uint32_t prefix_only,
    uint32_t block_size,
    uint32_t kv_row_bytes,
    uint32_t scale_row_bytes
) {
    uint32_t num_unique = stage_count[0];
    if (num_unique == 0u) return;

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_warp = blockIdx.x * 4u + warp_id;
    uint32_t total_warps = gridDim.x * 4u;

    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t max_seq = prefix_only ? start_pos : (start_pos + rows);

    const uint8_t* sk = reinterpret_cast<const uint8_t*>(src_k);
    const uint8_t* sv = reinterpret_cast<const uint8_t*>(src_v);
    const uint8_t* sks = reinterpret_cast<const uint8_t*>(src_k_scales);
    const uint8_t* svs = reinterpret_cast<const uint8_t*>(src_v_scales);
    uint8_t* dk = reinterpret_cast<uint8_t*>(dst_k);
    uint8_t* dv = reinterpret_cast<uint8_t*>(dst_v);
    uint8_t* dks = reinterpret_cast<uint8_t*>(dst_k_scales);
    uint8_t* dvs = reinterpret_cast<uint8_t*>(dst_v_scales);

    bool vec_kv = (kv_row_bytes & 15u) == 0u;
    bool vec_sc = (scale_row_bytes & 15u) == 0u;
    uint32_t kv_u4 = kv_row_bytes >> 4;
    uint32_t sc_u4 = scale_row_bytes >> 4;

    for (uint32_t u = g_warp; u < num_unique; u += total_warps) {
        uint32_t orig_blk = unique_blocks[u];
        uint32_t s0 = orig_blk * block_size;
        uint32_t dst_base = u * block_size;
        for (uint32_t j = 0u; j < block_size; ++j) {
            uint32_t orig_pos = s0 + j;
            if (orig_pos >= max_seq) break;
            uint32_t src_phys = map_kv_slot(block_table, orig_pos);
            uint32_t dst_phys = dst_base + j;
            uint64_t src_off = static_cast<uint64_t>(src_phys) * kv_row_bytes;
            uint64_t dst_off = static_cast<uint64_t>(dst_phys) * kv_row_bytes;
            if (vec_kv) {
                const uint4* sk4 = reinterpret_cast<const uint4*>(sk + src_off);
                const uint4* sv4 = reinterpret_cast<const uint4*>(sv + src_off);
                uint4* dk4 = reinterpret_cast<uint4*>(dk + dst_off);
                uint4* dv4 = reinterpret_cast<uint4*>(dv + dst_off);
                for (uint32_t i = lane; i < kv_u4; i += 32u) {
                    dk4[i] = sk4[i];
                    dv4[i] = sv4[i];
                }
            } else {
                for (uint32_t i = lane; i < kv_row_bytes; i += 32u) {
                    dk[dst_off + i] = sk[src_off + i];
                    dv[dst_off + i] = sv[src_off + i];
                }
            }
            if (scale_row_bytes > 0u && sks != nullptr && svs != nullptr) {
                uint64_t ss_off = static_cast<uint64_t>(src_phys) * scale_row_bytes;
                uint64_t ds_off = static_cast<uint64_t>(dst_phys) * scale_row_bytes;
                if (vec_sc) {
                    const uint4* sks4 = reinterpret_cast<const uint4*>(sks + ss_off);
                    const uint4* svs4 = reinterpret_cast<const uint4*>(svs + ss_off);
                    uint4* dks4 = reinterpret_cast<uint4*>(dks + ds_off);
                    uint4* dvs4 = reinterpret_cast<uint4*>(dvs + ds_off);
                    for (uint32_t i = lane; i < sc_u4; i += 32u) {
                        dks4[i] = sks4[i];
                        dvs4[i] = svs4[i];
                    }
                } else {
                    for (uint32_t i = lane; i < scale_row_bytes; i += 32u) {
                        dks[ds_off + i] = sks[ss_off + i];
                        dvs[ds_off + i] = svs[ss_off + i];
                    }
                }
            }
        }
    }
}

// Sparse GQA attention over selected blocks (prefill & general path).
// Grid: (tokens, q_heads), Block: power-of-two in 32..=256.
// Shared memory: (head_dim + blockDim.x) * sizeof(float).
extern "C" __global__ void ion_qsa_sparse_attn(
    const __nv_bfloat16* q,
    const void* k_cache,
    const void* v_cache,
    const void* k_scales,
    const void* v_scales,
    const uint32_t* selected_blocks,
    const uint32_t* selected_counts,
    __nv_bfloat16* out,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    const uint32_t* stage_orig_blocks,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t topk_blocks,
    uint32_t kv_mode
) {
    uint32_t t = blockIdx.x;
    uint32_t head = blockIdx.y;
    if (t >= tokens || head >= q_heads) return;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_red = s_q + head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t kv_group = q_heads / kv_heads;
    uint32_t kv_head = head / kv_group;
    uint32_t seq_len = start_pos + t + 1;
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    const __nv_bfloat16* q_vec = q + (static_cast<uint64_t>(t) * q_heads + head) * head_dim;
    if (tid < head_dim) {
        s_q[tid] = __bfloat162float(q_vec[tid]);
    }
    __syncthreads();

    float acc = 0.0f;
    float m_max = -1.0e30f;
    float l_sum = 0.0f;

    uint32_t num_sel = selected_counts[t];
    const uint32_t* sel = selected_blocks + static_cast<uint64_t>(t) * topk_blocks;

    for (uint32_t bi = 0; bi < num_sel; ++bi) {
        uint32_t blk = sel[bi];
        uint32_t orig_blk = (stage_orig_blocks != nullptr) ? stage_orig_blocks[blk] : blk;
        uint32_t s0 = orig_blk * block_size;
        uint32_t s1 = s0 + block_size;
        if (s1 > seq_len) s1 = seq_len;
        uint32_t valid = (s1 > s0) ? (s1 - s0) : 0u;

        for (uint32_t j = 0; j < valid; ++j) {
            uint32_t phys = (stage_orig_blocks != nullptr)
                ? (blk * block_size + j)
                : map_kv_slot(block_table, s0 + j);
            float prod = (tid < head_dim)
                ? (s_q[tid] * load_kv_elem(k_cache, k_scales, kv_mode, phys, kv_head, tid, kv_heads, head_dim))
                : 0.0f;
            s_red[tid] = prod;
            __syncthreads();
            for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) s_red[tid] += s_red[tid + stride];
                __syncthreads();
            }
            float score = s_red[0] * scale;
            __syncthreads();

            float new_max = (score > m_max) ? score : m_max;
            float exp_old = expf(m_max - new_max);
            float exp_cur = expf(score - new_max);
            l_sum = l_sum * exp_old + exp_cur;
            if (tid < head_dim) {
                float v_val = load_kv_elem(v_cache, v_scales, kv_mode, phys, kv_head, tid, kv_heads, head_dim);
                acc = acc * exp_old + exp_cur * v_val;
            }
            m_max = new_max;
        }
    }

    if (tid < head_dim) {
        __nv_bfloat16* out_vec = out + (static_cast<uint64_t>(t) * q_heads + head) * head_dim;
        out_vec[tid] = __float2bfloat16(acc / l_sum);
    }
}

// Split-K FlashDecoding Stage 1 (M2 + M3 quantized KV): parallelizes single-token decode across KV block splits.
// Grid: (q_heads, num_splits, 1), Block: power-of-two in 32..=256.
// Shared memory: (head_dim + blockDim.x) * sizeof(float).
extern "C" __global__ void ion_qsa_flash_decode_split(
    const __nv_bfloat16* q,
    const void* k_cache,
    const void* v_cache,
    const void* k_scales,
    const void* v_scales,
    const uint32_t* selected_blocks,
    const uint32_t* selected_counts,
    float* partial_m,
    float* partial_l,
    float* partial_o,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    const uint32_t* stage_orig_blocks,
    uint32_t start_pos_val,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t num_splits,
    uint32_t kv_mode,
    uint32_t selected_stride
) {
    uint32_t head = blockIdx.x;
    uint32_t split = blockIdx.y;
    uint32_t row = blockIdx.z;
    uint64_t row_head = static_cast<uint64_t>(row) * q_heads + head;
    if (head >= q_heads || split >= num_splits) return;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_red = s_q + head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t seq_len = start_pos + row + 1;
    uint32_t num_sel = selected_counts[row];
    uint32_t blocks_per_split = (num_sel + num_splits - 1) / num_splits;
    uint32_t bi_start = split * blocks_per_split;
    uint32_t bi_end = bi_start + blocks_per_split;
    if (bi_end > num_sel) bi_end = num_sel;

    uint64_t slot = row_head * num_splits + split;
    if (bi_start >= bi_end) {
        if (tid == 0) {
            partial_m[slot] = -1.0e30f;
            partial_l[slot] = 0.0f;
        }
        if (tid < head_dim) {
            partial_o[slot * head_dim + tid] = 0.0f;
        }
        return;
    }

    uint32_t kv_group = q_heads / kv_heads;
    uint32_t kv_head = head / kv_group;
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    const __nv_bfloat16* q_vec = q + row_head * head_dim;
    if (tid < head_dim) {
        s_q[tid] = __bfloat162float(q_vec[tid]);
    }
    __syncthreads();

    float acc = 0.0f;
    float m_max = -1.0e30f;
    float l_sum = 0.0f;

    for (uint32_t bi = bi_start; bi < bi_end; ++bi) {
        uint32_t blk = selected_blocks[static_cast<size_t>(row) * selected_stride + bi];
        uint32_t orig_blk = (stage_orig_blocks != nullptr) ? stage_orig_blocks[blk] : blk;
        uint32_t s0 = orig_blk * block_size;
        uint32_t s1 = s0 + block_size;
        if (s1 > seq_len) s1 = seq_len;
        uint32_t valid = (s1 > s0) ? (s1 - s0) : 0u;

        for (uint32_t j = 0; j < valid; ++j) {
            uint32_t phys = (stage_orig_blocks != nullptr)
                ? (blk * block_size + j)
                : map_kv_slot(block_table, s0 + j);
            float prod = (tid < head_dim)
                ? (s_q[tid] * load_kv_elem(k_cache, k_scales, kv_mode, phys, kv_head, tid, kv_heads, head_dim))
                : 0.0f;
            s_red[tid] = prod;
            __syncthreads();
            for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) s_red[tid] += s_red[tid + stride];
                __syncthreads();
            }
            float score = s_red[0] * scale;
            __syncthreads();

            float new_max = (score > m_max) ? score : m_max;
            float exp_old = expf(m_max - new_max);
            float exp_cur = expf(score - new_max);
            l_sum = l_sum * exp_old + exp_cur;
            if (tid < head_dim) {
                float v_val = load_kv_elem(v_cache, v_scales, kv_mode, phys, kv_head, tid, kv_heads, head_dim);
                acc = acc * exp_old + exp_cur * v_val;
            }
            m_max = new_max;
        }
    }

    if (tid == 0) {
        partial_m[slot] = m_max;
        partial_l[slot] = l_sum;
    }
    if (tid < head_dim) {
        partial_o[slot * head_dim + tid] = acc;
    }
}

// Scores 64 selected positions per tile across 8 warps, then computes the exact
// 64-wide online-softmax factors in two warps (3 barriers per 64 tokens vs 16).
template<uint32_t Mode>
__device__ __forceinline__ void qsa_flash_split_256(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* blocks,
    const uint32_t* block_table, const uint32_t* stage_orig_blocks,
    uint32_t first_block, uint32_t end_block,
    uint32_t block_size, uint32_t seq_len, uint32_t kv_head, uint32_t kv_heads,
    float* partial_m, float* partial_l, float* partial_o
) {
    constexpr uint32_t tile = 64u;
    __shared__ float scores[tile], keep[tile], add[tile];
    __shared__ uint32_t positions[tile];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    float query[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = __bfloat162float(q[lane + 32 * i]);

    float maximum = -1.0e30f, total = 0.0f, acc = 0.0f;
    uint32_t count = (end_block - first_block) * block_size;
    for (uint32_t base = 0; base < count; base += tile) {
        uint32_t limit = min(tile, count - base);
        #pragma unroll 1
        for (uint32_t sub = warp; sub < tile; sub += 8u) {
            uint32_t phys = UINT32_MAX;
            float score = -1.0e30f;
            if (sub < limit) {
                uint32_t index = base + sub;
                uint32_t bi = index / block_size;
                uint32_t sub_in_blk = index - bi * block_size;
                uint32_t blk = blocks[first_block + bi];
                uint32_t orig_blk = (stage_orig_blocks != nullptr) ? stage_orig_blocks[blk] : blk;
                uint32_t pos = orig_blk * block_size + sub_in_blk;
                if (pos < seq_len) {
                    phys = (stage_orig_blocks != nullptr)
                        ? (blk * block_size + sub_in_blk)
                        : map_kv_slot(block_table, pos);
                    float p[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float k = load_kv_elem(k_cache, k_scales, Mode, phys, kv_head,
                                               lane + 32 * i, kv_heads, 256);
                        p[i] = __fmul_rn(query[i], k);
                    }
                    // Match the 256-thread tree: 128, 64 and 32 dimension strides
                    // within the lane followed by 16, 8, 4, 2 and 1 lane strides.
                    float a = (p[0] + p[4]) + (p[2] + p[6]);
                    float b = (p[1] + p[5]) + (p[3] + p[7]);
                    float dot = a + b;
                    #pragma unroll
                    for (int stride = 16; stride >= 1; stride >>= 1)
                        dot += __shfl_down_sync(0xffffffffu, dot, stride);
                    score = dot * (1.0f / 16.0f);
                }
            }
            if (lane == 0u) {
                scores[sub] = score;
                positions[sub] = phys;
            }
        }
        __syncthreads();

        // Warps 0 and 1 derive exact sequential online-softmax factors for all 64 slots.
        if (warp < 2u) {
            float previous = maximum;
            if (warp == 1u) {
                float first = scores[lane];
                #pragma unroll
                for (int stride = 16; stride >= 1; stride >>= 1)
                    first = fmaxf(first, __shfl_xor_sync(0xffffffffu, first, stride));
                previous = fmaxf(previous, first);
            }
            float score = scores[tid];
            float prefix = fmaxf(previous, score);
            #pragma unroll
            for (uint32_t step = 1u; step < 32u; step <<= 1) {
                float earlier = __shfl_up_sync(0xffffffffu, prefix, step);
                if (lane >= step) prefix = fmaxf(prefix, earlier);
            }
            float before = __shfl_up_sync(0xffffffffu, prefix, 1u);
            if (lane == 0u) before = previous;
            keep[tid] = expf(before - prefix);
            add[tid] = expf(score - prefix);
            if (tid == 63u) scores[63] = prefix;
        }
        __syncthreads();

        maximum = scores[63];
        for (uint32_t i = 0; i < limit; ++i) {
            uint32_t phys = positions[i];
            if (phys == UINT32_MAX) continue;
            float exp_old = keep[i];
            float exp_cur = add[i];
            float v = load_kv_elem(v_cache, v_scales, Mode, phys, kv_head, tid, kv_heads, 256);
            total = total * exp_old + exp_cur;
            acc = acc * exp_old + exp_cur * v;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *partial_m = maximum;
        *partial_l = total;
    }
    partial_o[tid] = acc;
}

extern "C" __global__ void ion_qsa_flash_decode_split_256(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* selected_blocks,
    const uint32_t* selected_counts, float* partial_m, float* partial_l,
    float* partial_o, const uint32_t* pos_ptr, const uint32_t* block_table,
    const uint32_t* stage_orig_blocks,
    uint32_t start_pos_val, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t block_size, uint32_t num_splits, uint32_t kv_mode, uint32_t selected_stride
) {
    uint32_t row = blockIdx.z;
    uint64_t row_head = static_cast<uint64_t>(row) * q_heads + blockIdx.x;
    uint64_t slot = row_head * num_splits + blockIdx.y;
    uint32_t n = selected_counts[row];
    uint32_t per_split = (n + num_splits - 1) / num_splits;
    uint32_t first = min(n, blockIdx.y * per_split);
    uint32_t end = min(n, first + per_split);
    uint32_t seq_len = load_start_pos(pos_ptr, start_pos_val) + row + 1;
    uint32_t kv_head = blockIdx.x / (q_heads / kv_heads);
    q += row_head * 256;
    selected_blocks += static_cast<size_t>(row) * selected_stride;
    partial_m += slot;
    partial_l += slot;
    partial_o += slot * 256;
    #define QSA_SPLIT_256_ARGS q, k_cache, v_cache, k_scales, v_scales, selected_blocks, \
        block_table, stage_orig_blocks, first, end, block_size, seq_len, kv_head, kv_heads, \
        partial_m, partial_l, partial_o
    if (kv_mode == 0) qsa_flash_split_256<0>(QSA_SPLIT_256_ARGS);
    else if (kv_mode == 1) qsa_flash_split_256<1>(QSA_SPLIT_256_ARGS);
    else qsa_flash_split_256<2>(QSA_SPLIT_256_ARGS);
    #undef QSA_SPLIT_256_ARGS
}

// Tree-aware QSA split-K decode for head_dim=256 (`M <= 16` tree nodes).
// All splits attend to the committed prefix `0..start_pos-1` in paged KV cache;
// split 0 additionally attends to this node's tree ancestors `{a : (mask >> a) & 1}`
// directly from the BF16 tree K/V scratch (`tree_k`, `tree_v`), keeping sibling
// branches 100% isolated with zero KV cache pollution or rollback.
template<uint32_t Mode>
__device__ __forceinline__ void qsa_flash_split_256_tree(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* blocks,
    const uint32_t* block_table, const uint32_t* stage_orig_blocks,
    uint32_t first_block, uint32_t end_block,
    uint32_t block_size, uint32_t prefix_len, uint32_t kv_head, uint32_t kv_heads,
    const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v, uint32_t ancestor_mask,
    uint32_t tree_nodes, bool do_tree,
    float* partial_m, float* partial_l, float* partial_o
) {
    constexpr uint32_t tile = 64u;
    __shared__ float scores[tile], keep[tile], add[tile];
    __shared__ uint32_t positions[tile];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    float query[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = __bfloat162float(q[lane + 32 * i]);

    float maximum = -1.0e30f, total = 0.0f, acc = 0.0f;
    uint32_t count = (end_block - first_block) * block_size;
    for (uint32_t base = 0; base < count; base += tile) {
        uint32_t limit = min(tile, count - base);
        #pragma unroll 1
        for (uint32_t sub = warp; sub < tile; sub += 8u) {
            uint32_t phys = UINT32_MAX;
            float score = -1.0e30f;
            if (sub < limit) {
                uint32_t index = base + sub;
                uint32_t bi = index / block_size;
                uint32_t sub_in_blk = index - bi * block_size;
                uint32_t blk = blocks[first_block + bi];
                uint32_t orig_blk = (stage_orig_blocks != nullptr) ? stage_orig_blocks[blk] : blk;
                uint32_t pos = orig_blk * block_size + sub_in_blk;
                if (pos < prefix_len) {
                    phys = (stage_orig_blocks != nullptr)
                        ? (blk * block_size + sub_in_blk)
                        : map_kv_slot(block_table, pos);
                    float p[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float k = load_kv_elem(k_cache, k_scales, Mode, phys, kv_head,
                                               lane + 32 * i, kv_heads, 256);
                        p[i] = __fmul_rn(query[i], k);
                    }
                    float a = (p[0] + p[4]) + (p[2] + p[6]);
                    float b = (p[1] + p[5]) + (p[3] + p[7]);
                    float dot = a + b;
                    #pragma unroll
                    for (int stride = 16; stride >= 1; stride >>= 1)
                        dot += __shfl_down_sync(0xffffffffu, dot, stride);
                    score = dot * (1.0f / 16.0f);
                }
            }
            if (lane == 0u) {
                scores[sub] = score;
                positions[sub] = phys;
            }
        }
        __syncthreads();

        if (warp < 2u) {
            float previous = maximum;
            if (warp == 1u) {
                float first = scores[lane];
                #pragma unroll
                for (int stride = 16; stride >= 1; stride >>= 1)
                    first = fmaxf(first, __shfl_xor_sync(0xffffffffu, first, stride));
                previous = fmaxf(previous, first);
            }
            float score = scores[tid];
            float prefix = fmaxf(previous, score);
            #pragma unroll
            for (uint32_t step = 1u; step < 32u; step <<= 1) {
                float earlier = __shfl_up_sync(0xffffffffu, prefix, step);
                if (lane >= step) prefix = fmaxf(prefix, earlier);
            }
            float before = __shfl_up_sync(0xffffffffu, prefix, 1u);
            if (lane == 0u) before = previous;
            keep[tid] = expf(before - prefix);
            add[tid] = expf(score - prefix);
            if (tid == 63u) scores[63] = prefix;
        }
        __syncthreads();

        maximum = scores[63];
        for (uint32_t i = 0; i < limit; ++i) {
            uint32_t phys = positions[i];
            if (phys == UINT32_MAX) continue;
            float exp_old = keep[i];
            float exp_cur = add[i];
            float v = load_kv_elem(v_cache, v_scales, Mode, phys, kv_head, tid, kv_heads, 256);
            total = total * exp_old + exp_cur;
            acc = acc * exp_old + exp_cur * v;
        }
        __syncthreads();
    }

    // Split 0 attends to this node's tree ancestors (at most 16 nodes in BF16 scratch).
    if (do_tree) {
        for (uint32_t sub = warp; sub < 16u; sub += 8u) {
            float score = -1.0e30f;
            uint32_t valid = 0u;
            if (sub < tree_nodes && ((ancestor_mask >> sub) & 1u)) {
                valid = 1u;
                const __nv_bfloat16* k_row = tree_k + (static_cast<uint64_t>(sub) * kv_heads + kv_head) * 256u;
                float p[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p[i] = __fmul_rn(query[i], __bfloat162float(k_row[lane + 32 * i]));
                }
                float a = (p[0] + p[4]) + (p[2] + p[6]);
                float b = (p[1] + p[5]) + (p[3] + p[7]);
                float dot = a + b;
                #pragma unroll
                for (int stride = 16; stride >= 1; stride >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, stride);
                score = dot * (1.0f / 16.0f);
            }
            if (lane == 0u) {
                scores[sub] = score;
                positions[sub] = valid;
            }
        }
        __syncthreads();

        if (warp == 0u) {
            float score = (lane < 16u) ? scores[lane] : -1.0e30f;
            float prefix = fmaxf(maximum, score);
            #pragma unroll
            for (uint32_t step = 1u; step < 16u; step <<= 1) {
                float earlier = __shfl_up_sync(0xffffffffu, prefix, step);
                if (lane >= step) prefix = fmaxf(prefix, earlier);
            }
            float before = __shfl_up_sync(0xffffffffu, prefix, 1u);
            if (lane == 0u) before = maximum;
            if (lane < 16u) {
                keep[lane] = expf(before - prefix);
                add[lane] = expf(score - prefix);
                if (lane == 15u) scores[15] = prefix;
            }
        }
        __syncthreads();

        maximum = scores[15];
        for (uint32_t a = 0u; a < tree_nodes; ++a) {
            if (!positions[a]) continue;
            float exp_old = keep[a];
            float exp_cur = add[a];
            const __nv_bfloat16* v_row = tree_v + (static_cast<uint64_t>(a) * kv_heads + kv_head) * 256u;
            float v = __bfloat162float(v_row[tid]);
            total = total * exp_old + exp_cur;
            acc = acc * exp_old + exp_cur * v;
        }
    }

    if (tid == 0u) {
        *partial_m = maximum;
        *partial_l = total;
    }
    partial_o[tid] = acc;
}

extern "C" __global__ void ion_qsa_flash_decode_split_256_tree(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* selected_blocks,
    const uint32_t* selected_counts, float* partial_m, float* partial_l,
    float* partial_o, const uint32_t* pos_ptr, const uint32_t* block_table,
    const uint32_t* stage_orig_blocks,
    const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v, const uint32_t* ancestor_masks,
    uint32_t start_pos_val, uint32_t tree_nodes, uint32_t q_heads, uint32_t kv_heads,
    uint32_t head_dim, uint32_t block_size, uint32_t num_splits, uint32_t kv_mode,
    uint32_t selected_stride
) {
    uint32_t row = blockIdx.z;
    uint64_t row_head = static_cast<uint64_t>(row) * q_heads + blockIdx.x;
    uint64_t slot = row_head * num_splits + blockIdx.y;
    uint32_t n = selected_counts[row];
    uint32_t per_split = (n + num_splits - 1) / num_splits;
    uint32_t first = min(n, blockIdx.y * per_split);
    uint32_t end = min(n, first + per_split);
    uint32_t prefix_len = load_start_pos(pos_ptr, start_pos_val);
    uint32_t kv_head = blockIdx.x / (q_heads / kv_heads);
    uint32_t mask = ancestor_masks[row];
    bool do_tree = (blockIdx.y == 0u);
    q += row_head * 256;
    selected_blocks += static_cast<size_t>(row) * selected_stride;
    partial_m += slot;
    partial_l += slot;
    partial_o += slot * 256;
    #define QSA_TREE_ARGS q, k_cache, v_cache, k_scales, v_scales, selected_blocks, \
        block_table, stage_orig_blocks, first, end, block_size, prefix_len, kv_head, kv_heads, \
        tree_k, tree_v, mask, tree_nodes, do_tree, partial_m, partial_l, partial_o
    if (kv_mode == 0) qsa_flash_split_256_tree<0>(QSA_TREE_ARGS);
    else if (kv_mode == 1) qsa_flash_split_256_tree<1>(QSA_TREE_ARGS);
    else qsa_flash_split_256_tree<2>(QSA_TREE_ARGS);
    #undef QSA_TREE_ARGS
}

// Split-K FlashDecoding Stage 2 (M2): combines partial LSE states across splits.
// Grid: (q_heads, 1, 1), Block: power-of-two in 32..=256.
extern "C" __global__ void ion_qsa_flash_decode_combine(
    const float* partial_m,
    const float* partial_l,
    const float* partial_o,
    __nv_bfloat16* out,
    uint32_t q_heads,
    uint32_t head_dim,
    uint32_t num_splits
) {
    uint32_t head = blockIdx.x;
    uint64_t row_head = static_cast<uint64_t>(blockIdx.y) * q_heads + head;
    uint32_t tid = threadIdx.x;
    if (head >= q_heads || tid >= head_dim) return;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    uint64_t base_slot = row_head * num_splits;

    for (uint32_t s = 0; s < num_splits; ++s) {
        float l_s = partial_l[base_slot + s];
        if (l_s <= 0.0f) continue;
        float m_s = partial_m[base_slot + s];
        float o_s = partial_o[(base_slot + s) * head_dim + tid];
        float new_max = (m_s > m_max) ? m_s : m_max;
        float scale_old = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        float scale_new = expf(m_s - new_max);
        acc = acc * scale_old + o_s * scale_new;
        l_sum = l_sum * scale_old + l_s * scale_new;
        m_max = new_max;
    }

    out[row_head * head_dim + tid] = __float2bfloat16(acc / l_sum);
}
