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
#include <mma.h>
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

__device__ __forceinline__ float2 qsa_fp8x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2),
        __NV_E4M3
    );
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(qsa_fp8_to_f32(raw2 & 0xFFu), qsa_fp8_to_f32(raw2 >> 8));
#endif
}

__device__ __forceinline__ uint32_t qsa_fp8x2_to_bf162_bits(uint16_t raw2) {
    __nv_bfloat162 b2 = __float22bfloat162_rn(qsa_fp8x2_to_f32x2(raw2));
    return *reinterpret_cast<const uint32_t*>(&b2);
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
    uint32_t idx_dim,
    __nv_bfloat16* cold_k_cache,
    __nv_bfloat16* cold_v_cache,
    uint32_t hot_vram_tokens
) {
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t kv_total = static_cast<uint64_t>(tokens) * kv_dim;
    if (idx < kv_total) {
        uint32_t t = static_cast<uint32_t>(idx / kv_dim);
        uint32_t d = static_cast<uint32_t>(idx % kv_dim);
        uint32_t phys = map_kv_slot(block_table, start_pos + t);
        bool cold = cold_k_cache != nullptr && phys >= hot_vram_tokens;
        uint32_t kv_phys = cold ? (phys - hot_vram_tokens) : phys;
        __nv_bfloat16* dst_k = cold ? cold_k_cache : k_cache;
        __nv_bfloat16* dst_v = cold ? cold_v_cache : v_cache;
        uint64_t dst = static_cast<uint64_t>(kv_phys) * kv_dim + d;
        dst_k[dst] = k_in[idx];
        dst_v[dst] = v_in[idx];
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
    uint32_t idx_dim,
    __nv_bfloat16* cold_k_cache,
    __nv_bfloat16* cold_v_cache,
    uint32_t hot_vram_tokens
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t kv_total = static_cast<uint64_t>(path.len) * kv_dim;
    if (idx < kv_total) {
        uint32_t r = static_cast<uint32_t>(idx / kv_dim);
        uint32_t d = static_cast<uint32_t>(idx % kv_dim);
        uint32_t src_node = path.nodes[r];
        uint32_t phys = map_kv_slot(block_table, start_pos + r);
        bool cold = cold_k_cache != nullptr && phys >= hot_vram_tokens;
        uint32_t kv_phys = cold ? (phys - hot_vram_tokens) : phys;
        __nv_bfloat16* dst_k = cold ? cold_k_cache : k_cache;
        __nv_bfloat16* dst_v = cold ? cold_v_cache : v_cache;
        uint64_t src = static_cast<uint64_t>(src_node) * kv_dim + d;
        uint64_t dst = static_cast<uint64_t>(kv_phys) * kv_dim + d;
        dst_k[dst] = k_in[src];
        dst_v[dst] = v_in[src];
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
    uint32_t idx_phys,
    uint32_t kv_phys,
    uint32_t kh,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t idx_dim,
    uint32_t kv_mode
) {
    uint32_t tid = threadIdx.x;
    if (kh == 0u && idx_dim > 0u && idx_k_cache != nullptr) {
        const __nv_bfloat16* idx_src = idx_k_in + static_cast<uint64_t>(src_row) * idx_dim;
        __nv_bfloat16* idx_dst = idx_k_cache + static_cast<uint64_t>(idx_phys) * idx_dim;
        if ((idx_dim & 7u) == 0u
            && ((reinterpret_cast<uintptr_t>(idx_src) | reinterpret_cast<uintptr_t>(idx_dst)) & 15u) == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(idx_src);
            uint4* dst4 = reinterpret_cast<uint4*>(idx_dst);
            uint32_t n4 = idx_dim >> 3;
            for (uint32_t d = tid; d < n4; d += blockDim.x) {
                dst4[d] = src4[d];
            }
        } else {
            for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
                idx_dst[d] = idx_src[d];
            }
        }
    }

    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_v = s_k + head_dim;
    float* s_red = s_v + head_dim;

    uint64_t src_base = (static_cast<uint64_t>(src_row) * kv_heads + kh) * head_dim;
    uint64_t dst_head = static_cast<uint64_t>(kv_phys) * kv_heads + kh;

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
            if (d1 - d0 == 16u && (half_dim & 7u) == 0u) {
                uint64_t k_pack = 0ull;
                uint64_t v_pack = 0ull;
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint32_t d = d0 + b * 2u;
                    uint8_t k0 = qsa_f32_to_fp4(s_k[d] * inv_k);
                    uint8_t k1 = qsa_f32_to_fp4(s_k[d + 1u] * inv_k);
                    uint8_t v0 = qsa_f32_to_fp4(s_v[d] * inv_v);
                    uint8_t v1 = qsa_f32_to_fp4(s_v[d + 1u] * inv_v);
                    k_pack |= static_cast<uint64_t>(static_cast<uint8_t>(k0 | (k1 << 4))) << (b * 8u);
                    v_pack |= static_cast<uint64_t>(static_cast<uint8_t>(v0 | (v1 << 4))) << (b * 8u);
                }
                reinterpret_cast<uint64_t*>(k_cache)[dst_head * (half_dim >> 3) + g] = k_pack;
                reinterpret_cast<uint64_t*>(v_cache)[dst_head * (half_dim >> 3) + g] = v_pack;
            } else {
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
    uint32_t kv_mode,
    uint8_t* cold_k_cache,
    uint8_t* cold_v_cache,
    void* cold_k_scales,
    void* cold_v_scales,
    uint32_t hot_vram_tokens
) {
    uint32_t t = blockIdx.x;
    uint32_t kh = blockIdx.y;
    if (t >= tokens || kh >= kv_heads) return;
    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t phys = map_kv_slot(block_table, start_pos + t);
    bool cold = cold_k_cache != nullptr && phys >= hot_vram_tokens;
    uint32_t kv_phys = cold ? (phys - hot_vram_tokens) : phys;
    kv_cache_append_quant_one(
        k_in, v_in, idx_k_in,
        cold ? cold_k_cache : k_cache,
        cold ? cold_v_cache : v_cache,
        cold ? cold_k_scales : k_scales,
        cold ? cold_v_scales : v_scales,
        idx_k_cache,
        t, phys, kv_phys, kh, kv_heads, head_dim, idx_dim, kv_mode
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
    uint32_t kv_mode,
    uint8_t* cold_k_cache,
    uint8_t* cold_v_cache,
    void* cold_k_scales,
    void* cold_v_scales,
    uint32_t hot_vram_tokens
) {
    uint32_t r = blockIdx.x;
    uint32_t kh = blockIdx.y;
    if (r >= path.len || kh >= kv_heads) return;
    uint32_t src_node = path.nodes[r];
    uint32_t phys = map_kv_slot(block_table, start_pos + r);
    bool cold = cold_k_cache != nullptr && phys >= hot_vram_tokens;
    uint32_t kv_phys = cold ? (phys - hot_vram_tokens) : phys;
    kv_cache_append_quant_one(
        k_in, v_in, idx_k_in,
        cold ? cold_k_cache : k_cache,
        cold ? cold_v_cache : v_cache,
        cold ? cold_k_scales : k_scales,
        cold ? cold_v_scales : v_scales,
        idx_k_cache,
        src_node, phys, kv_phys, kh, kv_heads, head_dim, idx_dim, kv_mode
    );
}

struct QsaCommitQuantLayer {
    const __nv_bfloat16* k_in;
    const __nv_bfloat16* v_in;
    const __nv_bfloat16* idx_k_in;
    uint8_t* k_cache;
    uint8_t* v_cache;
    void* k_scales;
    void* v_scales;
    __nv_bfloat16* idx_k_cache;
    uint8_t* cold_k_cache;
    uint8_t* cold_v_cache;
    void* cold_k_scales;
    void* cold_v_scales;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t idx_dim;
    uint32_t kv_mode;
    uint32_t hot_vram_tokens;
    uint32_t pad0;
};

struct QsaCommitQuantBatch {
    QsaCommitQuantLayer layers[16];
};

// Batched multi-layer quantized KV commit for accepted tree nodes (1 launch for up to 16 QSA layers).
// Grid: (path.len, max_kv_heads, num_layers), Block: power-of-two in 32..=256.
// Shared memory: (2 * max_head_dim + blockDim.x) * sizeof(float).
extern "C" __global__ void ion_kv_cache_append_quant_layers_tree(
    const __grid_constant__ QsaCommitQuantBatch batch,
    const uint32_t* block_table,
    QsaAcceptedPath path,
    uint32_t start_pos
) {
    const QsaCommitQuantLayer& layer = batch.layers[blockIdx.z];
    uint32_t r = blockIdx.x;
    uint32_t kh = blockIdx.y;
    if (r >= path.len || kh >= layer.kv_heads) return;
    uint32_t src_node = path.nodes[r];
    uint32_t phys = map_kv_slot(block_table, start_pos + r);
    bool cold = layer.cold_k_cache != nullptr && phys >= layer.hot_vram_tokens;
    uint32_t kv_phys = cold ? (phys - layer.hot_vram_tokens) : phys;
    kv_cache_append_quant_one(
        layer.k_in, layer.v_in, layer.idx_k_in,
        cold ? layer.cold_k_cache : layer.k_cache,
        cold ? layer.cold_v_cache : layer.v_cache,
        cold ? layer.cold_k_scales : layer.k_scales,
        cold ? layer.cold_v_scales : layer.v_scales,
        layer.idx_k_cache,
        src_node, phys, kv_phys, kh, layer.kv_heads, layer.head_dim, layer.idx_dim, layer.kv_mode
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

// Inclusive scan across eight warps. Only the warp totals cross warp boundaries.
__device__ __forceinline__ void qsa_scan_256(uint32_t* s_buf, uint32_t tid) {
    __shared__ uint32_t s_warp_totals[8];
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint32_t sum = s_buf[tid];
    #pragma unroll
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1) {
        uint32_t earlier = __shfl_up_sync(0xffffffffu, sum, offset);
        if (lane >= offset) sum += earlier;
    }
    if (lane == 31u) s_warp_totals[warp] = sum;
    __syncthreads();
    #pragma unroll
    for (uint32_t i = 0u; i < 7u; ++i) {
        if (i < warp) sum += s_warp_totals[i];
    }
    s_buf[tid] = sum;
    __syncthreads();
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
        // Both decisions are uniform across the block, including partial tiles.
        bool needs_ties = tie_base < tie_budget;
        if (!__syncthreads_or(is_strict || (is_tie && needs_ties))) continue;

        uint32_t keep = is_strict;
        if (needs_ties) {
            qsa_scan_256(s_buf, tid);
            uint32_t tie_prefix = s_buf[tid];
            uint32_t chunk_ties = s_buf[255];
            __syncthreads();
            keep |= (is_tie && tie_base + tie_prefix <= tie_budget) ? 1u : 0u;
            if (tid == 0u) s_tie_taken = tie_base + chunk_ties;
        }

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
// via `+1`-shifted `idx_k_norm` RMSNorm + group-start RoPE and stores FP8 E4M3 into `idx_k_cache`.
__device__ __forceinline__ void qsa_compress_group_store(
    float* s_k,
    float* s_red,
    const __nv_bfloat16* idx_k_norm,
    uint8_t* idx_k_cache,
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
    uint8_t* dst = idx_k_cache + static_cast<uint64_t>(phys_g) * idx_dim;
    for (uint32_t d = tid; d < idx_dim; d += blockDim.x) {
        dst[d] = qsa_f32_to_fp8(s_k[d]);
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
    uint8_t* idx_k_cache,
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
    uint8_t* idx_k_cache,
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
    uint8_t* idx_k_cache,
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

struct QsaCompressIdxLayer {
    const __nv_bfloat16* idx_k_in;
    __nv_bfloat16* idx_k_tail;
    const __nv_bfloat16* idx_k_norm;
    uint8_t* idx_k_cache;
    uint32_t idx_dim;
    uint32_t rope_dim;
    uint32_t block_size;
    uint32_t reserved;
};

struct QsaCompressIdxBatch {
    QsaCompressIdxLayer layers[16];
};

// Batched multi-layer official QSA indexer compression for accepted tree nodes (1 launch for <= 16 layers).
// Grid: (max_groups, num_layers, 1), Block: power-of-two in 32..=256.
// Shared memory: (max_idx_dim + blockDim.x) * sizeof(float).
extern "C" __global__ void ion_qsa_compress_idx_k_layers_tree(
    const __grid_constant__ QsaCompressIdxBatch batch,
    const uint32_t* block_table,
    QsaAcceptedPath path,
    uint32_t start_pos_val,
    float eps,
    float rope_theta
) {
    const QsaCompressIdxLayer& layer = batch.layers[blockIdx.y];
    qsa_compress_idx_k_impl<true>(
        layer.idx_k_in, layer.idx_k_tail, layer.idx_k_norm, layer.idx_k_cache,
        nullptr, block_table, path, 0u, start_pos_val,
        layer.idx_dim, layer.rope_dim, layer.block_size, eps, rope_theta
    );
}

// Warp-tiled multi-row scorer over pre-compressed FP8 E4M3 official QSA indexer keys (`idx_k_cache`).
// Loads each compressed key group ONCE into registers (128 B/group, 2x less VRAM & bandwidth than BF16)
// and scores all `tokens` query rows.
// Grid: (grid_blocks, 1, 1), Block: 128 threads (4 warps).
template<bool PrefixOnly>
__device__ __forceinline__ void qsa_block_scores_compressed_impl(
    const __nv_bfloat16* idx_q,
    const uint8_t* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_warp = blockIdx.x * 4u + warp_id;
    uint32_t total_warps = gridDim.x * 4u;

    uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    uint32_t max_seq = PrefixOnly ? start_pos : (start_pos + tokens);
    uint32_t max_groups = max_seq / block_size;
    if (max_groups > scores_stride) max_groups = scores_stride;
    if (max_groups <= topk_blocks) return;

    uint32_t groups_per_page = 64u / block_size;
    float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));

    if (idx_head_dim == 128u) {
        for (uint32_t blk = g_warp; blk < max_groups; blk += total_warps) {
            uint32_t phys_g = map_kv_group(block_table, blk, groups_per_page);
            const uint32_t k_raw = reinterpret_cast<const uint32_t*>(
                idx_k_cache + static_cast<uint64_t>(phys_g) * 128u
            )[lane];
            float2 k01 = qsa_fp8x2_to_f32x2(static_cast<uint16_t>(k_raw & 0xFFFFu));
            float2 k23 = qsa_fp8x2_to_f32x2(static_cast<uint16_t>(k_raw >> 16));
            float k0 = k01.x;
            float k1 = k01.y;
            float k2 = k23.x;
            float k3 = k23.y;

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
        const uint8_t* k_grp = idx_k_cache + static_cast<uint64_t>(phys_g) * idx_head_dim;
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
                    dot += __bfloat162float(q_h[d]) * qsa_fp8_to_f32(k_grp[d]);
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
    const uint8_t* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    qsa_block_scores_compressed_impl<false>(
        idx_q, idx_k_cache, block_scores, pos_ptr, block_table,
        tokens, start_pos_val, idx_heads, idx_head_dim, block_size, scores_stride, topk_blocks
    );
}

// One CTA covers 16 tokens and a 16-group FP8 KV page. Each warp multiplies
// four tokens' four query heads by that page, with a separate dot per head.
extern "C" __global__ void ion_qsa_block_scores_compressed_prefill(
    const __nv_bfloat16* idx_q,
    const uint8_t* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda::wmma;
    constexpr uint32_t tile = 16u;
    constexpr uint32_t head_dim = 128u;
    constexpr uint32_t key_stride = head_dim + tile;
    constexpr uint32_t heads = 4u;
    constexpr uint32_t group_tokens = 4u;
    constexpr uint32_t vectors_per_group = head_dim / 8u;
    const uint32_t first_group = blockIdx.x * tile;
    const uint32_t first_token = blockIdx.y * tile;
    const uint32_t group_end = min((start_pos_val + first_token + tile) / group_tokens, scores_stride);
    if (first_group >= group_end) return;

    __shared__ __align__(32) __nv_bfloat16 keys[tile * key_stride];
    __shared__ __align__(32) float dots[4][tile * tile];
    const uint32_t physical_group = map_kv_group(block_table, first_group, tile);
    const auto* source = reinterpret_cast<const uint2*>(
        idx_k_cache + static_cast<uint64_t>(physical_group) * head_dim
    );
    auto* target = reinterpret_cast<uint4*>(keys);
    for (uint32_t v = threadIdx.x; v < tile * vectors_per_group; v += blockDim.x) {
        const uint32_t col = v / vectors_per_group;
        uint4 dst_v = make_uint4(0u, 0u, 0u, 0u);
        if (first_group + col < group_end) {
            const uint2 raw = source[v];
            dst_v.x = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.x & 0xFFFFu));
            dst_v.y = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.x >> 16));
            dst_v.z = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.y & 0xFFFFu));
            dst_v.w = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.y >> 16));
        }
        target[col * (key_stride / 8u) + v % vectors_per_group] = dst_v;
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_token = first_token + warp * (tile / heads);
    const auto* query = idx_q + static_cast<uint64_t>(warp_token) * heads * head_dim;
    fragment<matrix_a, tile, tile, tile, __nv_bfloat16, row_major> a;
    fragment<matrix_b, tile, tile, tile, __nv_bfloat16, col_major> b;
    fragment<accumulator, tile, tile, tile, float> acc;
    fill_fragment(acc, 0.0f);
    #pragma unroll
    for (uint32_t d = 0; d < head_dim; d += tile) {
        load_matrix_sync(a, query + d, head_dim);
        load_matrix_sync(b, keys + d, key_stride);
        mma_sync(acc, a, b, acc);
    }
    store_matrix_sync(dots[warp], acc, tile, mem_row_major);
    __syncwarp();

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    for (uint32_t cell = lane; cell < (tile / heads) * tile; cell += 32u) {
        const uint32_t token_in_warp = cell / tile;
        const uint32_t token = warp_token + token_in_warp;
        const uint32_t col = cell % tile;
        const uint32_t group = first_group + col;
        const uint32_t row_group_end = (start_pos_val + token + 1u) / group_tokens;
        if (group >= row_group_end || group >= scores_stride) continue;
        float score = 0.0f;
        #pragma unroll
        for (uint32_t h = 0; h < heads; ++h) {
            const float dot = dots[warp][(token_in_warp * heads + h) * tile + col];
            if (dot > 0.0f) score += dot * inv_sqrt_d;
        }
        block_scores[static_cast<uint64_t>(token) * scores_stride + group] = score;
    }
#else
    if (blockIdx.y == 0u) {
        qsa_block_scores_compressed_impl<false>(
            idx_q, idx_k_cache, block_scores, pos_ptr, block_table,
            tokens, start_pos_val, idx_heads, idx_head_dim, block_size, scores_stride, topk_blocks
        );
    }
#endif
}

extern "C" __global__ void ion_qsa_block_scores_compressed_tree(
    const __nv_bfloat16* idx_q,
    const uint8_t* idx_k_cache,
    float* block_scores,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t idx_heads,
    uint32_t idx_head_dim,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t topk_blocks
) {
    qsa_block_scores_compressed_impl<true>(
        idx_q, idx_k_cache, block_scores, pos_ptr, block_table,
        tokens, start_pos_val, idx_heads, idx_head_dim, block_size, scores_stride, topk_blocks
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

struct QsaStagedBlocks {
    const void* hot_k;
    const void* hot_v;
    const void* hot_k_scales;
    const void* hot_v_scales;
    const uint32_t* block_table;
    uint32_t hot_vram_tokens;

    __device__ uint32_t* blocks() { return reinterpret_cast<uint32_t*>(this + 1); }
    __device__ const uint32_t* blocks() const { return reinterpret_cast<const uint32_t*>(this + 1); }
};

static_assert(sizeof(QsaStagedBlocks) == 48u);

// Deduplicates selected sparse block IDs across `rows` (`<= 16`) into `unique_blocks[0..U]`
// and remaps `sel_blocks[r, j]` -> `staged_sel_blocks[r, j] = u` in one 256-thread CTA (<5 us).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_qsa_dedup_blocks(
    const uint32_t* sel_blocks,
    const uint32_t* sel_counts,
    uint32_t* hash_key,
    uint32_t* hash_val,
    QsaStagedBlocks* stage,
    uint32_t* staged_sel_blocks,
    uint32_t* stage_count,
    uint32_t rows,
    uint32_t sel_stride,
    uint32_t hash_mask,
    uint32_t max_unique_blocks
) {
    uint32_t* unique_blocks = stage->blocks();
    __shared__ uint32_t s_unique_cnt;
    __shared__ uint32_t s_total_sel;
    __shared__ uint32_t s_key[4096];
    __shared__ uint32_t s_val[4096];
    uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_unique_cnt = 0u;
        uint32_t sum = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            sum += sel_counts[r];
        }
        s_total_sel = sum;
    }
    __syncthreads();

    uint32_t total = rows * sel_stride;
    if (s_total_sel <= 2048u) {
        for (uint32_t i = tid; i < 4096u; i += blockDim.x) {
            s_key[i] = 0xFFFFFFFFu;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
            uint32_t r = idx / sel_stride;
            uint32_t j = idx - r * sel_stride;
            if (j >= sel_counts[r]) continue;
            uint32_t blk = sel_blocks[idx];
            uint32_t slot = (blk * 2654435761u) & 4095u;
            while (true) {
                uint32_t prev = atomicCAS(&s_key[slot], 0xFFFFFFFFu, blk);
                if (prev == 0xFFFFFFFFu) {
                    uint32_t u = atomicAdd(&s_unique_cnt, 1u);
                    s_val[slot] = u < max_unique_blocks ? u : 0xFFFFFFFFu;
                    if (u < max_unique_blocks) unique_blocks[u] = blk;
                    break;
                }
                if (prev == blk) break;
                slot = (slot + 1u) & 4095u;
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
            uint32_t r = idx / sel_stride;
            uint32_t j = idx - r * sel_stride;
            if (j >= sel_counts[r]) continue;
            uint32_t blk = sel_blocks[idx];
            uint32_t slot = (blk * 2654435761u) & 4095u;
            while (s_key[slot] != blk) {
                slot = (slot + 1u) & 4095u;
            }
            staged_sel_blocks[idx] = s_val[slot];
        }
        if (tid == 0u) {
            stage_count[0] = min(s_unique_cnt, max_unique_blocks);
        }
        return;
    }

    uint32_t hash_cap = hash_mask + 1u;
    for (uint32_t i = tid; i < hash_cap; i += blockDim.x) {
        hash_key[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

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
                hash_val[slot] = u < max_unique_blocks ? u : 0xFFFFFFFFu;
                if (u < max_unique_blocks) unique_blocks[u] = blk;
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
        stage_count[0] = min(s_unique_cnt, max_unique_blocks);
    }
}

__device__ __forceinline__ uint32_t qsa_block_start(
    uint32_t block, const QsaStagedBlocks* stage_orig_blocks, uint32_t block_size, uint32_t limit
) {
    if (block == 0xFFFFFFFFu) return limit;
    return (stage_orig_blocks ? stage_orig_blocks->blocks()[block] : block) * block_size;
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
    QsaStagedBlocks* stage,
    const uint32_t* stage_count,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    uint32_t start_pos_val,
    uint32_t rows,
    uint32_t prefix_only,
    uint32_t block_size,
    uint32_t kv_row_bytes,
    uint32_t scale_row_bytes,
    const void* cold_src_k,
    const void* cold_src_v,
    const void* cold_src_k_scales,
    const void* cold_src_v_scales,
    uint32_t hot_vram_tokens
) {
    const bool direct_hot = prefix_only && cold_src_k != nullptr;
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        *stage = {direct_hot ? src_k : nullptr, src_v, src_k_scales, src_v_scales,
                  block_table, hot_vram_tokens};
    }
    const uint32_t* unique_blocks = stage->blocks();
    uint32_t num_unique = stage_count[0];
    if (num_unique == 0u || block_size == 0u) return;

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
    const uint8_t* csk = reinterpret_cast<const uint8_t*>(cold_src_k);
    const uint8_t* csv = reinterpret_cast<const uint8_t*>(cold_src_v);
    const uint8_t* csks = reinterpret_cast<const uint8_t*>(cold_src_k_scales);
    const uint8_t* csvs = reinterpret_cast<const uint8_t*>(cold_src_v_scales);
    uint8_t* dk = reinterpret_cast<uint8_t*>(dst_k);
    uint8_t* dv = reinterpret_cast<uint8_t*>(dst_v);
    uint8_t* dks = reinterpret_cast<uint8_t*>(dst_k_scales);
    uint8_t* dvs = reinterpret_cast<uint8_t*>(dst_v_scales);

    bool vec_kv = (kv_row_bytes & 15u) == 0u;
    bool vec_sc = (scale_row_bytes & 15u) == 0u;
    uint32_t kv_u4 = kv_row_bytes >> 4;
    uint32_t sc_u4 = scale_row_bytes >> 4;
    const bool in_one_page = (64u % block_size) == 0u;

    for (uint32_t u = g_warp; u < num_unique; u += total_warps) {
        uint32_t orig_blk = unique_blocks[u];
        uint32_t s0 = orig_blk * block_size;
        if (s0 >= max_seq) continue;
        uint32_t dst_base = u * block_size;
        const uint32_t valid = min(block_size, max_seq - s0);
        const uint32_t copies = in_one_page ? 1u : valid;
        const uint32_t rows_per_copy = in_one_page ? valid : 1u;
        for (uint32_t j = 0u; j < copies; ++j) {
            uint32_t orig_pos = s0 + j;
            uint32_t raw_phys = map_kv_slot(block_table, orig_pos);
            bool cold = csk != nullptr && raw_phys >= hot_vram_tokens;
            if (direct_hot && !cold) continue;
            uint32_t src_phys = cold ? (raw_phys - hot_vram_tokens) : raw_phys;
            const uint8_t* bk = cold ? csk : sk;
            const uint8_t* bv = cold ? csv : sv;
            const uint8_t* bks = cold ? csks : sks;
            const uint8_t* bvs = cold ? csvs : svs;
            uint32_t dst_phys = dst_base + j;
            uint64_t src_off = static_cast<uint64_t>(src_phys) * kv_row_bytes;
            uint64_t dst_off = static_cast<uint64_t>(dst_phys) * kv_row_bytes;
            if (vec_kv) {
                const uint4* sk4 = reinterpret_cast<const uint4*>(bk + src_off);
                const uint4* sv4 = reinterpret_cast<const uint4*>(bv + src_off);
                uint4* dk4 = reinterpret_cast<uint4*>(dk + dst_off);
                uint4* dv4 = reinterpret_cast<uint4*>(dv + dst_off);
                for (uint32_t i = lane; i < kv_u4 * rows_per_copy; i += 32u) {
                    dk4[i] = sk4[i];
                    dv4[i] = sv4[i];
                }
            } else {
                for (uint32_t i = lane; i < kv_row_bytes * rows_per_copy; i += 32u) {
                    dk[dst_off + i] = bk[src_off + i];
                    dv[dst_off + i] = bv[src_off + i];
                }
            }
            if (scale_row_bytes > 0u && bks != nullptr && bvs != nullptr) {
                uint64_t ss_off = static_cast<uint64_t>(src_phys) * scale_row_bytes;
                uint64_t ds_off = static_cast<uint64_t>(dst_phys) * scale_row_bytes;
                if (vec_sc) {
                    const uint4* sks4 = reinterpret_cast<const uint4*>(bks + ss_off);
                    const uint4* svs4 = reinterpret_cast<const uint4*>(bvs + ss_off);
                    uint4* dks4 = reinterpret_cast<uint4*>(dks + ds_off);
                    uint4* dvs4 = reinterpret_cast<uint4*>(dvs + ds_off);
                    for (uint32_t i = lane; i < sc_u4 * rows_per_copy; i += 32u) {
                        dks4[i] = sks4[i];
                        dvs4[i] = svs4[i];
                    }
                } else {
                    for (uint32_t i = lane; i < scale_row_bytes * rows_per_copy; i += 32u) {
                        dks[ds_off + i] = bks[ss_off + i];
                        dvs[ds_off + i] = bvs[ss_off + i];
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
    const QsaStagedBlocks* stage_orig_blocks,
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
        uint32_t s0 = qsa_block_start(blk, stage_orig_blocks, block_size, seq_len);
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

__device__ __forceinline__ float2 qsa_fp4_pair_to_f32(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __half2_raw pair = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return __half22float2(__half2(pair));
#else
    return make_float2(qsa_fp4_to_f32(packed & 0xFu), qsa_fp4_to_f32(packed >> 4));
#endif
}

// Qwen4 NVFP4 prefill: eight warps per row and head, each processing its own
// selected blocks. Lanes read adjacent packed bytes and reduce each key within
// a warp. The CTA only synchronizes to combine the eight softmax accumulators.
extern "C" __global__ __launch_bounds__(256) void ion_qsa_sparse_attn_nvfp4_prefill(
    const __nv_bfloat16* q,
    const uint32_t* k_cache,
    const uint32_t* v_cache,
    const uint8_t* k_scales,
    const uint8_t* v_scales,
    const uint32_t* selected_blocks,
    const uint32_t* selected_counts,
    __nv_bfloat16* out,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    const QsaStagedBlocks* stage_orig_blocks,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t topk_blocks,
    uint32_t kv_mode
) {
    constexpr uint32_t WARPS = 8;
    constexpr uint32_t DIMS_PER_LANE = 8;
    constexpr uint32_t HEAD_DIM = 256;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    uint32_t t = blockIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t seq_len = load_start_pos(pos_ptr, start_pos_val) + t + 1u;
    uint32_t kv_head = head / 8u;
    uint64_t row = (static_cast<uint64_t>(t) * 16u + head) * HEAD_DIM;
    const uint32_t* sel = selected_blocks + static_cast<uint64_t>(t) * topk_blocks;
    uint32_t num_sel = selected_counts[t];
    float query[DIMS_PER_LANE];
    float acc[DIMS_PER_LANE] = {};
    {
        const uint4 q_pack = reinterpret_cast<const uint4*>(q + row)[lane];
        const __nv_bfloat162* q_pairs = reinterpret_cast<const __nv_bfloat162*>(&q_pack);
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float2 qf = __bfloat1622float2(q_pairs[p]);
            query[p * 2u] = qf.x;
            query[p * 2u + 1u] = qf.y;
        }
    }
    float max_score = -1.0e30f;
    float sum = 0.0f;

    for (uint32_t bi = warp; bi < num_sel; bi += WARPS) {
        uint32_t blk = sel[bi];
        uint32_t first = qsa_block_start(blk, stage_orig_blocks, 4u, seq_len);
        uint32_t valid = first < seq_len ? min(4u, seq_len - first) : 0u;
        for (uint32_t j = 0; j < valid; ++j) {
            uint32_t phys = stage_orig_blocks ? blk * 4u + j : map_kv_slot(block_table, first + j);
            uint64_t head_slot = static_cast<uint64_t>(phys) * 2u + kv_head;
            uint64_t packed_offset = head_slot * 32u + lane;
            uint64_t scale_offset = head_slot * 16u + (lane >> 1);
            uint32_t k = k_cache[packed_offset];
            float k_scale = qsa_fp8_to_f32(k_scales[scale_offset]);
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t pair = 0; pair < 4u; ++pair) {
                float2 values = qsa_fp4_pair_to_f32(static_cast<uint8_t>(k >> (pair * 8u)));
                dot = fmaf(query[pair * 2u], values.x * k_scale, dot);
                dot = fmaf(query[pair * 2u + 1u], values.y * k_scale, dot);
            }
            #pragma unroll
            for (uint32_t offset = 16u; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            float score = dot * (1.0f / 16.0f);
            float next_max = score > max_score ? score : max_score;
            float old_weight = expf(max_score - next_max);
            float weight = expf(score - next_max);
            sum = sum * old_weight + weight;
            max_score = next_max;

            uint32_t v = v_cache[packed_offset];
            float v_scale = qsa_fp8_to_f32(v_scales[scale_offset]);
            #pragma unroll
            for (uint32_t pair = 0; pair < 4u; ++pair) {
                float2 values = qsa_fp4_pair_to_f32(static_cast<uint8_t>(v >> (pair * 8u)));
                acc[pair * 2u] = acc[pair * 2u] * old_weight + weight * (values.x * v_scale);
                acc[pair * 2u + 1u] = acc[pair * 2u + 1u] * old_weight + weight * (values.y * v_scale);
            }
        }
    }

    __shared__ float s_acc[WARPS][DIMS_PER_LANE][32];
    __shared__ float s_max[WARPS];
    __shared__ float s_sum[WARPS];
    __shared__ float s_weight[WARPS];
    #pragma unroll
    for (uint32_t d = 0; d < DIMS_PER_LANE; ++d) s_acc[warp][d][lane] = acc[d];
    if (lane == 0u) {
        s_max[warp] = max_score;
        s_sum[warp] = sum;
    }
    __syncthreads();

    if (tid < WARPS) {
        float global_max = s_max[0];
        #pragma unroll
        for (uint32_t w = 1; w < WARPS; ++w) global_max = fmaxf(global_max, s_max[w]);
        s_weight[tid] = expf(s_max[tid] - global_max);
    }
    __syncthreads();

    float value = 0.0f;
    float total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < WARPS; ++w) {
        value += s_acc[w][warp][lane] * s_weight[w];
        total += s_sum[w] * s_weight[w];
    }
    out[row + lane * DIMS_PER_LANE + warp] = __float2bfloat16(value / total);
}

// Qwen4 GQA-8 shared-KV NVFP4 prefill: one CTA owns `(token, kv_head)` and its 8 warps own
// all 8 Q heads for that KV head. Each selected 4-token KV block is cooperatively loaded once
// into shared memory (1,152 bytes) and attended by all 8 Q heads in parallel (8x less KV traffic).
// Grid: (tokens, 2, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void ion_qsa_sparse_attn_nvfp4_prefill_gqa8(
    const __nv_bfloat16* q,
    const uint32_t* k_cache,
    const uint32_t* v_cache,
    const uint8_t* k_scales,
    const uint8_t* v_scales,
    const uint32_t* selected_blocks,
    const uint32_t* selected_counts,
    __nv_bfloat16* out,
    const uint32_t* pos_ptr,
    const uint32_t* block_table,
    const QsaStagedBlocks* stage_orig_blocks,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t topk_blocks,
    uint32_t kv_mode
) {
    constexpr uint32_t DIMS_PER_LANE = 8;
    constexpr uint32_t HEAD_DIM = 256;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t t = blockIdx.x;
    const uint32_t kv_head = blockIdx.y;
    const uint32_t head = kv_head * 8u + warp;
    const uint32_t seq_len = load_start_pos(pos_ptr, start_pos_val) + t + 1u;
    const uint64_t row = (static_cast<uint64_t>(t) * 16u + head) * HEAD_DIM;
    const uint32_t* sel = selected_blocks + static_cast<uint64_t>(t) * topk_blocks;
    const uint32_t num_sel = selected_counts[t];

    float query[DIMS_PER_LANE];
    float acc[DIMS_PER_LANE] = {};
    {
        const uint4 q_pack = reinterpret_cast<const uint4*>(q + row)[lane];
        const __nv_bfloat162* q_pairs = reinterpret_cast<const __nv_bfloat162*>(&q_pack);
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float2 qf = __bfloat1622float2(q_pairs[p]);
            query[p * 2u] = qf.x;
            query[p * 2u + 1u] = qf.y;
        }
    }
    float max_score = -1.0e30f;
    float sum = 0.0f;

    __shared__ uint32_t s_k[4][32];
    __shared__ uint32_t s_v[4][32];
    __shared__ float s_ks[4][16];
    __shared__ float s_vs[4][16];

    for (uint32_t bi = 0u; bi < num_sel; ++bi) {
        const uint32_t blk = sel[bi];
        const uint32_t first = qsa_block_start(blk, stage_orig_blocks, 4u, seq_len);
        const uint32_t valid = first < seq_len ? min(4u, seq_len - first) : 0u;

        const uint32_t j_load = warp & 3u;
        if (j_load < valid) {
            const uint32_t phys =
                stage_orig_blocks ? (blk * 4u + j_load) : map_kv_slot(block_table, first + j_load);
            const uint64_t head_slot = static_cast<uint64_t>(phys) * 2u + kv_head;
            const uint64_t packed_offset = head_slot * 32u + lane;
            const uint64_t scale_offset = head_slot * 16u + lane;
            if (warp < 4u) {
                s_k[j_load][lane] = k_cache[packed_offset];
                if (lane < 16u) s_ks[j_load][lane] = qsa_fp8_to_f32(k_scales[scale_offset]);
            } else {
                s_v[j_load][lane] = v_cache[packed_offset];
                if (lane < 16u) s_vs[j_load][lane] = qsa_fp8_to_f32(v_scales[scale_offset]);
            }
        }
        __syncthreads();

        for (uint32_t j = 0u; j < valid; ++j) {
            const uint32_t k = s_k[j][lane];
            const float k_scale = s_ks[j][lane >> 1];
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t pair = 0u; pair < 4u; ++pair) {
                float2 values = qsa_fp4_pair_to_f32(static_cast<uint8_t>(k >> (pair * 8u)));
                dot = fmaf(query[pair * 2u], values.x * k_scale, dot);
                dot = fmaf(query[pair * 2u + 1u], values.y * k_scale, dot);
            }
            #pragma unroll
            for (uint32_t offset = 16u; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            const float score = dot * (1.0f / 16.0f);
            const float next_max = score > max_score ? score : max_score;
            const float old_weight = expf(max_score - next_max);
            const float weight = expf(score - next_max);
            sum = sum * old_weight + weight;
            max_score = next_max;

            const uint32_t v = s_v[j][lane];
            const float v_scale = s_vs[j][lane >> 1];
            #pragma unroll
            for (uint32_t pair = 0u; pair < 4u; ++pair) {
                float2 values = qsa_fp4_pair_to_f32(static_cast<uint8_t>(v >> (pair * 8u)));
                acc[pair * 2u] = acc[pair * 2u] * old_weight + weight * (values.x * v_scale);
                acc[pair * 2u + 1u] = acc[pair * 2u + 1u] * old_weight + weight * (values.y * v_scale);
            }
        }
        __syncthreads();
    }

    const float inv_sum = 1.0f / sum;
    uint4 out_pack;
    __nv_bfloat162* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_pack);
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        out_pairs[p] = __floats2bfloat162_rn(acc[p * 2u] * inv_sum, acc[p * 2u + 1u] * inv_sum);
    }
    reinterpret_cast<uint4*>(out + row)[lane] = out_pack;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qsa_mma_bf16_16x8(
    float sum[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Tensor-Core FlashAttention-2 causal NVFP4 dense prefill for Qwen4 GQA-8 (`head_dim == 256`).
// Each 128-thread CTA owns 8 Q tokens x 8 Q heads (64 Q rows: 4 warps x 16 rows/warp) and tiles
// 16 contiguous KV tokens per iteration, sharing each NVFP4 dequant across all 64 Q rows and
// computing both `Q @ K^T` and `P @ V` on BF16 `m16n8k16` Tensor Cores with zero SMEM round-trip for P.
// Grid: (ceil(tokens / 8), 2, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void ion_qsa_dense_attn_nvfp4_prefill_tc(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_scales,
    const uint32_t* /*selected_blocks*/,
    const uint32_t* /*selected_counts*/,
    __nv_bfloat16* __restrict__ out,
    const uint32_t* pos_ptr,
    const uint32_t* __restrict__ block_table,
    const QsaStagedBlocks* /*stage_orig_blocks*/,
    uint32_t tokens,
    uint32_t start_pos_val,
    uint32_t /*q_heads*/,
    uint32_t /*kv_heads*/,
    uint32_t /*head_dim*/,
    uint32_t /*block_size*/,
    uint32_t /*topk_blocks*/,
    uint32_t /*kv_mode*/
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t group = lane >> 2;
    const uint32_t pair = lane & 3u;
    const uint32_t t_base = blockIdx.x * 8u;
    const uint32_t kv_head = blockIdx.y;
    if (t_base >= tokens) return;

    const uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    const uint32_t valid_toks = (t_base + 8u < tokens) ? 8u : (tokens - t_base);
    const uint32_t max_kv_len = start_pos + t_base + valid_toks;

    // 33.0 KiB (s_q) + 12.0 KiB (s_kv union) = 45.0 KiB static SMEM -> 2 CTAs/SM on Blackwell.
    __shared__ __align__(16) __nv_bfloat16 s_q[64][264];
    union KvTileSmem {
        __nv_bfloat16 k[16][264];
        __nv_bfloat16 v_t[256][24];
    };
    __shared__ __align__(16) KvTileSmem s_kv;

    #pragma unroll
    for (uint32_t r = warp; r < 64u; r += 4u) {
        const uint32_t dt = r >> 3;
        const uint32_t h = r & 7u;
        const uint32_t tok = t_base + dt;
        if (tok < tokens) {
            const uint64_t q_off = (static_cast<uint64_t>(tok) * 16u + kv_head * 8u + h) * 256u;
            reinterpret_cast<uint4*>(&s_q[r][0])[lane] = reinterpret_cast<const uint4*>(q + q_off)[lane];
        } else {
            reinterpret_cast<uint4*>(&s_q[r][0])[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const uint32_t t_lo = t_base + warp * 2u;
    const uint32_t t_hi = t_lo + 1u;
    const uint32_t q_pos_lo = start_pos + t_lo;
    const uint32_t q_pos_hi = start_pos + t_hi;
    const uint32_t row_lo = warp * 16u + group;
    const uint32_t row_hi = row_lo + 8u;
    const uint32_t* q_lo_u32 = reinterpret_cast<const uint32_t*>(&s_q[row_lo][0]);
    const uint32_t* q_hi_u32 = reinterpret_cast<const uint32_t*>(&s_q[row_hi][0]);

    float max_lo = -1.0e30f;
    float sum_lo = 0.0f;
    float max_hi = -1.0e30f;
    float sum_hi = 0.0f;
    float o[32][4] = {};

    for (uint32_t kv0 = 0u; kv0 < max_kv_len; kv0 += 16u) {
        // kv0 is a multiple of 16 and KV_PAGE_TOKENS == 64, so kv0..kv0+15 share one physical page.
        const uint32_t phys0 = map_kv_slot(block_table, kv0);

        #pragma unroll
        for (uint32_t j = warp; j < 16u; j += 4u) {
            uint4 k_out = make_uint4(0u, 0u, 0u, 0u);
            if (kv0 + j < max_kv_len) {
                const uint64_t head_slot = static_cast<uint64_t>(phys0 + j) * 2u + kv_head;
                const uint32_t kw = k_cache[head_slot * 32u + lane];
                const float ks = qsa_fp8_to_f32(k_scales[head_slot * 16u + (lane >> 1)]);
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&k_out);
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const float2 v = qsa_fp4_pair_to_f32(static_cast<uint8_t>(kw >> (p * 8u)));
                    dst2[p] = __floats2bfloat162_rn(v.x * ks, v.y * ks);
                }
            }
            reinterpret_cast<uint4*>(&s_kv.k[j][0])[lane] = k_out;
        }
        __syncthreads();

        const bool active_lo = (t_lo < tokens) && (kv0 <= q_pos_lo);
        const bool active_hi = (t_hi < tokens) && (kv0 <= q_pos_hi);

        float s0[4] = {};
        float s1[4] = {};
        if (active_lo || active_hi) {
            const uint32_t* k_lo_u32 = reinterpret_cast<const uint32_t*>(&s_kv.k[group][0]);
            const uint32_t* k_hi_u32 = reinterpret_cast<const uint32_t*>(&s_kv.k[group + 8u][0]);
            #pragma unroll
            for (uint32_t dk = 0u; dk < 128u; dk += 8u) {
                const uint32_t a0 = q_lo_u32[dk + pair];
                const uint32_t a1 = q_hi_u32[dk + pair];
                const uint32_t a2 = q_lo_u32[dk + 4u + pair];
                const uint32_t a3 = q_hi_u32[dk + 4u + pair];
                const uint32_t b00 = k_lo_u32[dk + pair];
                const uint32_t b01 = k_lo_u32[dk + 4u + pair];
                qsa_mma_bf16_16x8(s0, a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = k_hi_u32[dk + pair];
                const uint32_t b11 = k_hi_u32[dk + 4u + pair];
                qsa_mma_bf16_16x8(s1, a0, a1, a2, a3, b10, b11);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t j = warp; j < 16u; j += 4u) {
            __nv_bfloat16 vals[8];
            if (kv0 + j < max_kv_len) {
                const uint64_t head_slot = static_cast<uint64_t>(phys0 + j) * 2u + kv_head;
                const uint32_t vw = v_cache[head_slot * 32u + lane];
                const float vs = qsa_fp8_to_f32(v_scales[head_slot * 16u + (lane >> 1)]);
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const float2 v = qsa_fp4_pair_to_f32(static_cast<uint8_t>(vw >> (p * 8u)));
                    vals[p * 2u] = __float2bfloat16(v.x * vs);
                    vals[p * 2u + 1u] = __float2bfloat16(v.y * vs);
                }
            } else {
                #pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) vals[d] = __float2bfloat16(0.0f);
            }
            const uint32_t d0 = lane * 8u;
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                s_kv.v_t[d0 + d][j] = vals[d];
            }
        }

        uint32_t p_a0 = 0u;
        uint32_t p_a1 = 0u;
        uint32_t p_a2 = 0u;
        uint32_t p_a3 = 0u;
        if (active_lo || active_hi) {
            constexpr float NEG_INF = -1.0e30f;
            constexpr float SCALE = 1.0f / 16.0f;
            const uint32_t c0 = kv0 + 2u * pair;
            const uint32_t c1 = c0 + 1u;
            const uint32_t c2 = kv0 + 8u + 2u * pair;
            const uint32_t c3 = c2 + 1u;

            float alpha_lo = 1.0f;
            float p_lo0 = 0.0f, p_lo1 = 0.0f, p_lo2 = 0.0f, p_lo3 = 0.0f;
            if (active_lo) {
                const float sc0 = (c0 <= q_pos_lo) ? (s0[0] * SCALE) : NEG_INF;
                const float sc1 = (c1 <= q_pos_lo) ? (s0[1] * SCALE) : NEG_INF;
                const float sc2 = (c2 <= q_pos_lo) ? (s1[0] * SCALE) : NEG_INF;
                const float sc3 = (c3 <= q_pos_lo) ? (s1[1] * SCALE) : NEG_INF;
                float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
                const float new_max = fmaxf(max_lo, tmax);
                alpha_lo = expf(max_lo - new_max);
                p_lo0 = (c0 <= q_pos_lo) ? expf(sc0 - new_max) : 0.0f;
                p_lo1 = (c1 <= q_pos_lo) ? expf(sc1 - new_max) : 0.0f;
                p_lo2 = (c2 <= q_pos_lo) ? expf(sc2 - new_max) : 0.0f;
                p_lo3 = (c3 <= q_pos_lo) ? expf(sc3 - new_max) : 0.0f;
                float tsum = (p_lo0 + p_lo1) + (p_lo2 + p_lo3);
                tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
                tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
                sum_lo = sum_lo * alpha_lo + tsum;
                max_lo = new_max;
            }

            float alpha_hi = 1.0f;
            float p_hi0 = 0.0f, p_hi1 = 0.0f, p_hi2 = 0.0f, p_hi3 = 0.0f;
            if (active_hi) {
                const float sc0 = (c0 <= q_pos_hi) ? (s0[2] * SCALE) : NEG_INF;
                const float sc1 = (c1 <= q_pos_hi) ? (s0[3] * SCALE) : NEG_INF;
                const float sc2 = (c2 <= q_pos_hi) ? (s1[2] * SCALE) : NEG_INF;
                const float sc3 = (c3 <= q_pos_hi) ? (s1[3] * SCALE) : NEG_INF;
                float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
                const float new_max = fmaxf(max_hi, tmax);
                alpha_hi = expf(max_hi - new_max);
                p_hi0 = (c0 <= q_pos_hi) ? expf(sc0 - new_max) : 0.0f;
                p_hi1 = (c1 <= q_pos_hi) ? expf(sc1 - new_max) : 0.0f;
                p_hi2 = (c2 <= q_pos_hi) ? expf(sc2 - new_max) : 0.0f;
                p_hi3 = (c3 <= q_pos_hi) ? expf(sc3 - new_max) : 0.0f;
                float tsum = (p_hi0 + p_hi1) + (p_hi2 + p_hi3);
                tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
                tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
                sum_hi = sum_hi * alpha_hi + tsum;
                max_hi = new_max;
            }

            #pragma unroll
            for (uint32_t dn = 0u; dn < 32u; ++dn) {
                o[dn][0] *= alpha_lo;
                o[dn][1] *= alpha_lo;
                o[dn][2] *= alpha_hi;
                o[dn][3] *= alpha_hi;
            }
            const __nv_bfloat162 p01_lo = __floats2bfloat162_rn(p_lo0, p_lo1);
            const __nv_bfloat162 p23_lo = __floats2bfloat162_rn(p_lo2, p_lo3);
            const __nv_bfloat162 p01_hi = __floats2bfloat162_rn(p_hi0, p_hi1);
            const __nv_bfloat162 p23_hi = __floats2bfloat162_rn(p_hi2, p_hi3);
            p_a0 = *reinterpret_cast<const uint32_t*>(&p01_lo);
            p_a1 = *reinterpret_cast<const uint32_t*>(&p01_hi);
            p_a2 = *reinterpret_cast<const uint32_t*>(&p23_lo);
            p_a3 = *reinterpret_cast<const uint32_t*>(&p23_hi);
        }
        __syncthreads();

        if (active_lo || active_hi) {
            #pragma unroll
            for (uint32_t dn = 0u; dn < 32u; ++dn) {
                const uint32_t* vr = reinterpret_cast<const uint32_t*>(&s_kv.v_t[dn * 8u + group][0]);
                const uint32_t vb0 = vr[pair];
                const uint32_t vb1 = vr[pair + 4u];
                qsa_mma_bf16_16x8(o[dn], p_a0, p_a1, p_a2, p_a3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (t_lo < tokens) {
        const float inv_lo = 1.0f / sum_lo;
        __nv_bfloat162* dst_lo = reinterpret_cast<__nv_bfloat162*>(
            out + (static_cast<uint64_t>(t_lo) * 16u + kv_head * 8u + group) * 256u
        );
        #pragma unroll
        for (uint32_t dn = 0u; dn < 32u; ++dn) {
            dst_lo[dn * 4u + pair] = __floats2bfloat162_rn(o[dn][0] * inv_lo, o[dn][1] * inv_lo);
        }
    }
    if (t_hi < tokens) {
        const float inv_hi = 1.0f / sum_hi;
        __nv_bfloat162* dst_hi = reinterpret_cast<__nv_bfloat162*>(
            out + (static_cast<uint64_t>(t_hi) * 16u + kv_head * 8u + group) * 256u
        );
        #pragma unroll
        for (uint32_t dn = 0u; dn < 32u; ++dn) {
            dst_hi[dn * 4u + pair] = __floats2bfloat162_rn(o[dn][2] * inv_hi, o[dn][3] * inv_hi);
        }
    }
#endif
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
    const QsaStagedBlocks* stage_orig_blocks,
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
        uint32_t s0 = qsa_block_start(blk, stage_orig_blocks, block_size, seq_len);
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
    const uint32_t* block_table, const QsaStagedBlocks* stage_orig_blocks,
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
                uint32_t pos = qsa_block_start(blk, stage_orig_blocks, block_size, seq_len)
                    + sub_in_blk;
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
    const QsaStagedBlocks* stage_orig_blocks,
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
    const uint32_t* block_table, const QsaStagedBlocks* stage_orig_blocks,
    uint32_t first_block, uint32_t end_block,
    uint32_t block_size, uint32_t prefix_len, uint32_t kv_head, uint32_t kv_heads,
    const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v, uint32_t ancestor_mask,
    uint32_t tree_nodes, bool do_tree,
    float* partial_m, float* partial_l, float* partial_o
) {
    constexpr uint32_t tile = 64u;
    constexpr uint32_t hot_bit = 0x80000000u;
    const bool direct_hot = stage_orig_blocks && stage_orig_blocks->hot_k;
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
                uint32_t pos = qsa_block_start(blk, stage_orig_blocks, block_size, prefix_len)
                    + sub_in_blk;
                if (pos < prefix_len) {
                    phys = (stage_orig_blocks != nullptr)
                        ? (blk * block_size + sub_in_blk)
                        : map_kv_slot(block_table, pos);
                    bool hot = false;
                    if (direct_hot) {
                        const uint32_t raw = map_kv_slot(stage_orig_blocks->block_table, pos);
                        hot = raw < stage_orig_blocks->hot_vram_tokens;
                        if (hot) phys = raw;
                    }
                    const void* keys = hot ? stage_orig_blocks->hot_k : k_cache;
                    const void* scales = hot ? stage_orig_blocks->hot_k_scales : k_scales;
                    float p[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float k = load_kv_elem(keys, scales, Mode, phys, kv_head,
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
                    if (hot) phys |= hot_bit;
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
            const bool hot = (phys & hot_bit) != 0u;
            const void* values = hot ? stage_orig_blocks->hot_v : v_cache;
            const void* scales = hot ? stage_orig_blocks->hot_v_scales : v_scales;
            float v = load_kv_elem(values, scales, Mode, phys & ~hot_bit, kv_head, tid, kv_heads, 256);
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
    const QsaStagedBlocks* stage_orig_blocks,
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

// Qwen4 GQA-8 shared-KV NVFP4 split-K FlashDecoding (`q_heads=16, kv_heads=2, head_dim=256, block_size=4`).
// One CTA owns `(kv_head, split, row)` and its 8 warps own all 8 Q heads for that KV head, cutting
// CTA count and KV cache memory traffic by 8x while loading 8 FP4 elements per 32-bit transaction.
// Grid: (2, num_splits, rows), Block: (256, 1, 1).
template<bool TreeMode, bool ReadHot = false>
__device__ __forceinline__ void qsa_flash_split_256_nvfp4_gqa8_impl(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_scales,
    const uint32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ block_table,
    const QsaStagedBlocks* __restrict__ stage_orig_blocks,
    const __nv_bfloat16* __restrict__ tree_k,
    const __nv_bfloat16* __restrict__ tree_v,
    const uint32_t* __restrict__ ancestor_masks,
    uint32_t start_pos_val,
    uint32_t tree_nodes,
    uint32_t num_splits,
    uint32_t selected_stride
) {
    const uint32_t kv_head = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t row = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t head = kv_head * 8u + warp;
    const uint64_t row_head = static_cast<uint64_t>(row) * 16u + head;
    const uint64_t slot = row_head * num_splits + split;

    const uint32_t n = selected_counts[row];
    const uint32_t per_split = (n + num_splits - 1u) / num_splits;
    const uint32_t first = min(n, split * per_split);
    const uint32_t end = min(n, first + per_split);
    const bool do_tree = TreeMode && (split == 0u);

    if (first >= end && !do_tree) {
        if (lane == 0u) {
            partial_m[slot] = -1.0e30f;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    const uint32_t start_pos = load_start_pos(pos_ptr, start_pos_val);
    const uint32_t seq_limit = TreeMode ? start_pos : (start_pos + row + 1u);
    const uint32_t* sel = selected_blocks + static_cast<size_t>(row) * selected_stride;

    // Load 8 query elements per lane via one 128-bit transaction, pre-scaled by 1/sqrt(256).
    const uint4 q_pack = reinterpret_cast<const uint4*>(q + row_head * 256u)[lane];
    const __nv_bfloat162* q_pairs = reinterpret_cast<const __nv_bfloat162*>(&q_pack);
    float query[8];
    float acc[8] = {};
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        float2 qf = __bfloat1622float2(q_pairs[p]);
        query[p * 2u] = qf.x * (1.0f / 16.0f);
        query[p * 2u + 1u] = qf.y * (1.0f / 16.0f);
    }

    float max_score = -1.0e30f;
    float sum = 0.0f;

    __shared__ uint32_t s_k[16][32];
    __shared__ uint32_t s_v[16][32];
    __shared__ float s_ks[16][16];
    __shared__ float s_vs[16][16];
    __shared__ uint32_t s_valid[4];

    // Batch 4 blocks (16 tokens) per barrier: warps 0..3 load K, warps 4..7 load V in parallel,
    // cutting __syncthreads() 4x and rescaling `acc[0..7]` once per 4-token block instead of per token.
    for (uint32_t bi = first; bi < end; bi += 4u) {
        const uint32_t bc = min(4u, end - bi);
        const uint32_t b_load = warp & 3u;
        if (b_load < bc) {
            const uint32_t blk = __ldg(sel + bi + b_load);
            const uint32_t pos0 = qsa_block_start(blk, stage_orig_blocks, 4u, seq_limit);
            const uint32_t valid = pos0 < seq_limit ? min(4u, seq_limit - pos0) : 0u;
            if (warp < 4u && lane == 0u) s_valid[b_load] = valid;
            uint32_t phys_base = 0u;
            bool hot = false;
            if (valid != 0u) {
                phys_base = stage_orig_blocks ? blk * 4u : map_kv_slot(block_table, pos0);
                if constexpr (ReadHot) {
                    if (stage_orig_blocks && stage_orig_blocks->hot_k) {
                        const uint32_t raw = map_kv_slot(stage_orig_blocks->block_table, pos0);
                        hot = raw < stage_orig_blocks->hot_vram_tokens;
                        if (hot) phys_base = raw;
                    }
                }
            }
            const uint32_t* keys = hot ? static_cast<const uint32_t*>(stage_orig_blocks->hot_k) : k_cache;
            const uint32_t* values = hot ? static_cast<const uint32_t*>(stage_orig_blocks->hot_v) : v_cache;
            const uint8_t* key_scales = hot ? static_cast<const uint8_t*>(stage_orig_blocks->hot_k_scales) : k_scales;
            const uint8_t* value_scales = hot ? static_cast<const uint8_t*>(stage_orig_blocks->hot_v_scales) : v_scales;
            for (uint32_t j = 0u; j < valid; ++j) {
                const uint32_t phys = phys_base + j;
                const uint64_t head_slot = static_cast<uint64_t>(phys) * 2u + kv_head;
                const uint64_t packed_offset = head_slot * 32u + lane;
                const uint32_t t_slot = b_load * 4u + j;
                if (warp < 4u) {
                    s_k[t_slot][lane] = __ldg(keys + packed_offset);
                    if (lane < 8u) {
                        const uint16_t sc2 = __ldg(
                            reinterpret_cast<const uint16_t*>(key_scales + head_slot * 16u) + lane
                        );
                        const float2 sf = qsa_fp8x2_to_f32x2(sc2);
                        s_ks[t_slot][lane * 2u] = sf.x;
                        s_ks[t_slot][lane * 2u + 1u] = sf.y;
                    }
                } else {
                    s_v[t_slot][lane] = __ldg(values + packed_offset);
                    if (lane < 8u) {
                        const uint16_t sc2 = __ldg(
                            reinterpret_cast<const uint16_t*>(value_scales + head_slot * 16u) + lane
                        );
                        const float2 sf = qsa_fp8x2_to_f32x2(sc2);
                        s_vs[t_slot][lane * 2u] = sf.x;
                        s_vs[t_slot][lane * 2u + 1u] = sf.y;
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t b = 0u; b < bc; ++b) {
            const uint32_t valid = s_valid[b];
            if (valid == 0u) continue;
            const uint32_t base_slot = b * 4u;
            float scores[4];
            float blk_max = max_score;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < valid) {
                    const uint32_t k = s_k[base_slot + j][lane];
                    const float k_scale = s_ks[base_slot + j][lane >> 1];
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint32_t pair = 0u; pair < 4u; ++pair) {
                        const float2 values = qsa_fp4_pair_to_f32(static_cast<uint8_t>(k >> (pair * 8u)));
                        dot = fmaf(query[pair * 2u], values.x, dot);
                        dot = fmaf(query[pair * 2u + 1u], values.y, dot);
                    }
                    dot *= k_scale;
                    #pragma unroll
                    for (uint32_t offset = 16u; offset > 0u; offset >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                    }
                    scores[j] = dot;
                    blk_max = fmaxf(blk_max, dot);
                } else {
                    scores[j] = -1.0e30f;
                }
            }
            const float old_weight = __expf(max_score - blk_max);
            sum *= old_weight;
            max_score = blk_max;
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                acc[d] *= old_weight;
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < valid) {
                    const float weight = __expf(scores[j] - blk_max);
                    sum += weight;
                    const uint32_t v = s_v[base_slot + j][lane];
                    const float wv = weight * s_vs[base_slot + j][lane >> 1];
                    #pragma unroll
                    for (uint32_t pair = 0u; pair < 4u; ++pair) {
                        const float2 values = qsa_fp4_pair_to_f32(static_cast<uint8_t>(v >> (pair * 8u)));
                        acc[pair * 2u] = fmaf(wv, values.x, acc[pair * 2u]);
                        acc[pair * 2u + 1u] = fmaf(wv, values.y, acc[pair * 2u + 1u]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (TreeMode) {
        if (do_tree) {
            const uint32_t node_mask = (tree_nodes >= 32u) ? 0xffffffffu : ((1u << tree_nodes) - 1u);
            uint32_t mask = ancestor_masks[row] & node_mask;
            while (mask != 0u) {
                const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= mask - 1u;
                const uint64_t kv_off = (static_cast<uint64_t>(a) * 2u + kv_head) * 256u;
                const uint4 k_pack = reinterpret_cast<const uint4*>(tree_k + kv_off)[lane];
                const __nv_bfloat162* k_pairs = reinterpret_cast<const __nv_bfloat162*>(&k_pack);
                float dot = 0.0f;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    float2 kf = __bfloat1622float2(k_pairs[p]);
                    dot = fmaf(query[p * 2u], kf.x, dot);
                    dot = fmaf(query[p * 2u + 1u], kf.y, dot);
                }
                #pragma unroll
                for (uint32_t offset = 16u; offset > 0u; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                const float next_max = fmaxf(dot, max_score);
                const float old_weight = __expf(max_score - next_max);
                const float weight = __expf(dot - next_max);
                sum = fmaf(sum, old_weight, weight);
                max_score = next_max;

                const uint4 v_pack = reinterpret_cast<const uint4*>(tree_v + kv_off)[lane];
                const __nv_bfloat162* v_pairs = reinterpret_cast<const __nv_bfloat162*>(&v_pack);
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    float2 vf = __bfloat1622float2(v_pairs[p]);
                    acc[p * 2u] = fmaf(acc[p * 2u], old_weight, weight * vf.x);
                    acc[p * 2u + 1u] = fmaf(acc[p * 2u + 1u], old_weight, weight * vf.y);
                }
            }
        }
    }

    if (lane == 0u) {
        partial_m[slot] = max_score;
        partial_l[slot] = sum;
    }
    float4* dst4 = reinterpret_cast<float4*>(partial_o + slot * 256u + lane * 8u);
    dst4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

extern "C" __global__ __launch_bounds__(256) void ion_qsa_flash_decode_split_256_nvfp4_gqa8(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* selected_blocks,
    const uint32_t* selected_counts, float* partial_m, float* partial_l,
    float* partial_o, const uint32_t* pos_ptr, const uint32_t* block_table,
    const QsaStagedBlocks* stage_orig_blocks,
    uint32_t start_pos_val, uint32_t /*q_heads*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/,
    uint32_t /*block_size*/, uint32_t num_splits, uint32_t /*kv_mode*/, uint32_t selected_stride
) {
    qsa_flash_split_256_nvfp4_gqa8_impl<false>(
        q,
        static_cast<const uint32_t*>(k_cache),
        static_cast<const uint32_t*>(v_cache),
        static_cast<const uint8_t*>(k_scales),
        static_cast<const uint8_t*>(v_scales),
        selected_blocks, selected_counts, partial_m, partial_l, partial_o,
        pos_ptr, block_table, stage_orig_blocks,
        nullptr, nullptr, nullptr,
        start_pos_val, 0u, num_splits, selected_stride
    );
}

extern "C" __global__ __launch_bounds__(256) void ion_qsa_flash_decode_split_256_tree_nvfp4_gqa8(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* selected_blocks,
    const uint32_t* selected_counts, float* partial_m, float* partial_l,
    float* partial_o, const uint32_t* pos_ptr, const uint32_t* block_table,
    const QsaStagedBlocks* stage_orig_blocks,
    const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v, const uint32_t* ancestor_masks,
    uint32_t start_pos_val, uint32_t tree_nodes, uint32_t /*q_heads*/, uint32_t /*kv_heads*/,
    uint32_t /*head_dim*/, uint32_t /*block_size*/, uint32_t num_splits, uint32_t /*kv_mode*/,
    uint32_t selected_stride
) {
    qsa_flash_split_256_nvfp4_gqa8_impl<true>(
        q,
        static_cast<const uint32_t*>(k_cache),
        static_cast<const uint32_t*>(v_cache),
        static_cast<const uint8_t*>(k_scales),
        static_cast<const uint8_t*>(v_scales),
        selected_blocks, selected_counts, partial_m, partial_l, partial_o,
        pos_ptr, block_table, stage_orig_blocks,
        tree_k, tree_v, ancestor_masks,
        start_pos_val, tree_nodes, num_splits, selected_stride
    );
}

extern "C" __global__ __launch_bounds__(256) void ion_qsa_flash_decode_split_256_tree_nvfp4_gqa8_staged(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const void* k_scales, const void* v_scales, const uint32_t* selected_blocks,
    const uint32_t* selected_counts, float* partial_m, float* partial_l,
    float* partial_o, const uint32_t* pos_ptr, const uint32_t* block_table,
    const QsaStagedBlocks* stage_orig_blocks,
    const __nv_bfloat16* tree_k, const __nv_bfloat16* tree_v, const uint32_t* ancestor_masks,
    uint32_t start_pos_val, uint32_t tree_nodes, uint32_t /*q_heads*/, uint32_t /*kv_heads*/,
    uint32_t /*head_dim*/, uint32_t /*block_size*/, uint32_t num_splits, uint32_t /*kv_mode*/,
    uint32_t selected_stride
) {
    qsa_flash_split_256_nvfp4_gqa8_impl<true, true>(
        q,
        static_cast<const uint32_t*>(k_cache),
        static_cast<const uint32_t*>(v_cache),
        static_cast<const uint8_t*>(k_scales),
        static_cast<const uint8_t*>(v_scales),
        selected_blocks, selected_counts, partial_m, partial_l, partial_o,
        pos_ptr, block_table, stage_orig_blocks,
        tree_k, tree_v, ancestor_masks,
        start_pos_val, tree_nodes, num_splits, selected_stride
    );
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
