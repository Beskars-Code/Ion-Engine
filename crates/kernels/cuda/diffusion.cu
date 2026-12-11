// Dense bidirectional / block-causal FlashAttention (SDPA), LayerNorm, AdaLN,
// GeLU-tanh, SwiGLU, general multi-axis RoPE, Philox RNG, and FlowMatch kernels.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f; // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

// LayerNorm with optional affine weight and bias (`weight` / `bias` may be null).
template <bool Rms, bool Modulate>
__device__ __forceinline__ void norm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t dim,
    float eps,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ float smem[];
    float* s_sum = smem;
    float* s_sq = Rms ? smem : smem + blockDim.x;

    const __nv_bfloat16* r_in = x + static_cast<uint64_t>(row) * dim;
    __nv_bfloat16* r_out = out + static_cast<uint64_t>(row) * dim;

    float mean = 0.0f;
    if constexpr (!Rms) {
        float sum = 0.0f;
        for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
            sum += __bfloat162float(r_in[i]);
        }
        s_sum[threadIdx.x] = sum;
        __syncthreads();

        for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            }
            __syncthreads();
        }

        mean = s_sum[0] / static_cast<float>(dim);
    }
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float centered = __bfloat162float(r_in[i]) - mean;
        sq += centered * centered;
    }
    s_sq[threadIdx.x] = sq;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float var = s_sq[0] / static_cast<float>(dim);
    float inv_std = Rms ? 1.0f / sqrtf(var + eps) : rsqrtf(var + eps);

    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float y = (__bfloat162float(r_in[i]) - mean) * inv_std;
        if (weight) y *= __bfloat162float(weight[i]);
        if (bias)   y += __bfloat162float(bias[i]);
        if constexpr (Modulate) {
            float rounded = __bfloat162float(__float2bfloat16(y));
            float s = __bfloat162float(scale[i]);
            float sh = shift ? __bfloat162float(shift[i]) : 0.0f;
            y = rounded * (1.0f + s) + sh;
        }
        r_out[i] = __float2bfloat16(y);
    }
}

extern "C" __global__ void ion_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    norm_bf16<false, false>(x, weight, bias, out, rows, dim, eps, nullptr, nullptr);
}

extern "C" __global__ void ion_norm_adaln_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t dim,
    float eps,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    uint32_t rms
) {
    if (rms) {
        norm_bf16<true, true>(x, weight, bias, out, rows, dim, eps, scale, shift);
    } else {
        norm_bf16<false, true>(x, weight, bias, out, rows, dim, eps, scale, shift);
    }
}

// AdaLN modulation: `out[t, d] = x_norm[t, d] * (1 + scale[idx, d]) + shift[idx, d]`.
// `shift` may be null (scale-only modulation such as Qwen-Image-2.1).
// `mod_indices` may be null (uses row 0 for every token) or maps each token `t`
// to a modulation row (for example 0=t_sample, 1=t_zero, or video/audio/text).
extern "C" __global__ void ion_adaln_modulate_bf16(
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    const uint32_t* mod_indices,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t dim,
    uint32_t mod_stride
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * dim;
    if (idx >= total) return;
    uint32_t t = static_cast<uint32_t>(idx / dim);
    uint32_t d = static_cast<uint32_t>(idx % dim);
    uint32_t m = mod_indices ? mod_indices[t] : 0;
    uint64_t m_off = static_cast<uint64_t>(m) * mod_stride + d;
    float s = __bfloat162float(scale[m_off]);
    float sh = shift ? __bfloat162float(shift[m_off]) : 0.0f;
    float y = __bfloat162float(x_norm[idx]) * (1.0f + s) + sh;
    out[idx] = __float2bfloat16(y);
}

// Gated residual update: `residual[t, d] += gate_fn(gate[idx, d]) * sublayer[t, d]`,
// where `use_tanh != 0` applies `tanhf(gate)` (Qwen-Image-2.1) and `use_tanh == 0`
// applies linear `gate` (MiniMax-H3 / standard DiT AdaLN-Zero).
extern "C" __global__ void ion_adaln_gate_add_bf16(
    __nv_bfloat16* residual,
    const __nv_bfloat16* sublayer,
    const __nv_bfloat16* gate,
    const uint32_t* mod_indices,
    uint32_t tokens,
    uint32_t dim,
    uint32_t mod_stride,
    uint32_t use_tanh
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * dim;
    if (idx >= total) return;
    uint32_t t = static_cast<uint32_t>(idx / dim);
    uint32_t d = static_cast<uint32_t>(idx % dim);
    uint32_t m = mod_indices ? mod_indices[t] : 0;
    float g = __bfloat162float(gate[static_cast<uint64_t>(m) * mod_stride + d]);
    if (use_tanh) g = tanhf(g);
    float r = __bfloat162float(residual[idx]) + g * __bfloat162float(sublayer[idx]);
    residual[idx] = __float2bfloat16(r);
}

// In-place `gelu_pytorch_tanh` activation for Qwen3-VL vision transformer MLPs.
extern "C" __global__ void ion_gelu_tanh_inplace_bf16(__nv_bfloat16* x, uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] = __float2bfloat16(gelu_tanh_f32(__bfloat162float(x[idx])));
}

// Fused SwiGLU on a `[tokens, 2 * hidden]` matrix.
// `gate_first != 0`: `[gate; up]`, `gate_first == 0`: `[up; gate]`.
extern "C" __global__ void ion_swiglu_fused_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t hidden,
    uint32_t gate_first
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * hidden;
    if (idx >= total) return;
    uint32_t t = static_cast<uint32_t>(idx / hidden);
    uint32_t h = static_cast<uint32_t>(idx % hidden);
    uint64_t row = static_cast<uint64_t>(t) * (2u * hidden);
    float a = __bfloat162float(gate_up[row + h]);
    float b = __bfloat162float(gate_up[row + hidden + h]);
    float y = gate_first ? (silu_f32(a) * b) : (silu_f32(b) * a);
    out[idx] = __float2bfloat16(y);
}

// Separate-buffer SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
extern "C" __global__ void ion_swiglu_pair_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16(silu_f32(__bfloat162float(gate[idx])) * __bfloat162float(up[idx]));
}

// Adds a 1D BF16 or F32 bias vector `bias[cols]` to every row of `x[rows, cols]`.
extern "C" __global__ void ion_bias_add_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias_bf16,
    const float* bias_f32,
    uint32_t rows,
    uint32_t cols
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(rows) * cols;
    if (idx >= total) return;
    uint32_t c = static_cast<uint32_t>(idx % cols);
    float b = bias_f32 ? bias_f32[c] : __bfloat162float(bias_bf16[c]);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + b);
}

// Applies precomputed per-token RoPE `(cos, sin)` tables `[tokens, rot_half]`
// to `x[tokens, heads, head_dim]` in-place.
// `interleaved != 0`: pairs are `(2*i, 2*i + 1)` (complex/Qwen-Image/MiniMax).
// `interleaved == 0`: rotate-half pairs `(i, i + rot_half)` (Qwen3-VL / NeoX).
extern "C" __global__ void ion_rope_table_bf16(
    __nv_bfloat16* x,
    const float* cos_table,
    const float* sin_table,
    uint32_t tokens,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rot_half,
    uint32_t interleaved
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * heads * rot_half;
    if (idx >= total) return;

    uint32_t i = static_cast<uint32_t>(idx % rot_half);
    uint64_t th = idx / rot_half;
    uint32_t h = static_cast<uint32_t>(th % heads);
    uint32_t t = static_cast<uint32_t>(th / heads);

    float c = cos_table[static_cast<uint64_t>(t) * rot_half + i];
    float s = sin_table[static_cast<uint64_t>(t) * rot_half + i];

    uint64_t base = (static_cast<uint64_t>(t) * heads + h) * head_dim;
    uint32_t idx0 = interleaved ? (2u * i) : i;
    uint32_t idx1 = interleaved ? (2u * i + 1u) : (i + rot_half);

    float x0 = __bfloat162float(x[base + idx0]);
    float x1 = __bfloat162float(x[base + idx1]);
    x[base + idx0] = __float2bfloat16(x0 * c - x1 * s);
    x[base + idx1] = __float2bfloat16(x0 * s + x1 * c);
}

// Per-head RMSNorm (optional affine `weight[head_dim]`) on `[tokens, heads, head_dim]`.
template <uint32_t Segments>
__device__ __forceinline__ float head_rms_sum(
    const __nv_bfloat16* row, uint32_t lane, uint32_t dim
) {
    float sums[Segments] = {};
    #pragma unroll
    for (uint32_t segment = 0; segment < Segments; ++segment) {
        for (uint32_t i = segment * 32u + lane; i < dim; i += Segments * 32u) {
            float value = __bfloat162float(row[i]);
            sums[segment] += value * value;
        }
    }
    #pragma unroll
    for (uint32_t stride = Segments >> 1; stride > 0; stride >>= 1) {
        #pragma unroll
        for (uint32_t i = 0; i < stride; ++i) sums[i] += sums[i + stride];
    }
    float sum = sums[0];
    #pragma unroll
    for (uint32_t stride = 16; stride > 0; stride >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, stride);
    }
    return __shfl_sync(0xffffffffu, sum, 0);
}

extern "C" __global__ void ion_head_rmsnorm_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    uint32_t tokens,
    uint32_t heads,
    uint32_t head_dim,
    float eps
) {
    uint32_t head = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (head >= tokens * heads) return;
    uint32_t lane = threadIdx.x & 31u;
    __nv_bfloat16* row = x + static_cast<uint64_t>(head) * head_dim;

    float ss;
    if (head_dim <= 32u) {
        ss = head_rms_sum<1>(row, lane, head_dim);
    } else if (head_dim <= 64u) {
        ss = head_rms_sum<2>(row, lane, head_dim);
    } else if (head_dim <= 128u) {
        ss = head_rms_sum<4>(row, lane, head_dim);
    } else {
        ss = head_rms_sum<8>(row, lane, head_dim);
    }
    float inv_rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    for (uint32_t i = lane; i < head_dim; i += 32u) {
        float y = __bfloat162float(row[i]) * inv_rms;
        if (weight) y *= __bfloat162float(weight[i]);
        row[i] = __float2bfloat16(y);
    }
}

// Tiled online-softmax FlashAttention / SDPA (BF16 I/O, FP32 accumulation).
// Layout: Q[q_len, q_heads, head_dim], K/V[kv_len, kv_heads, head_dim], O[q_len, q_heads, head_dim].
// Supports:
//   - mask_mode = 0: full bidirectional
//   - mask_mode = 1: strictly causal (q_pos = q_offset + q_idx >= k_idx)
//   - mask_mode = 2: block-causal prefix (`q_idx < prefix_len` attends only to `k_idx < prefix_len`;
//                    `q_idx >= prefix_len` attends to all `k_idx < kv_len`)
// Tile shape: BQ = 16 queries/CTA (8 warps x 2 queries/warp), BK = 32 keys/tile in shared memory
// (16 KB SMEM), register-resident Q & O, supports head_dim <= 128.
extern "C" __global__ void ion_dense_sdpa_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    float scale,
    uint32_t mask_mode,
    uint32_t q_offset_or_prefix
) {
    uint32_t q_base = blockIdx.x * 16u;
    uint32_t q_head = blockIdx.y;
    if (q_base >= q_len || q_head >= q_heads) return;

    uint32_t kv_head = q_head / (q_heads / kv_heads);
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t q_idx0 = q_base + warp_id * 2u;
    uint32_t q_idx1 = q_idx0 + 1u;

    auto kv_lim_for = [&](uint32_t qi) -> uint32_t {
        if (qi >= q_len) return 0u;
        if (mask_mode == 1u) {
            uint64_t end = static_cast<uint64_t>(q_offset_or_prefix) + qi + 1ull;
            return (end < kv_len) ? static_cast<uint32_t>(end) : kv_len;
        }
        if (mask_mode == 2u && qi < q_offset_or_prefix) {
            return (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
        }
        return kv_len;
    };

    uint32_t lim0 = kv_lim_for(q_idx0);
    uint32_t lim1 = kv_lim_for(q_idx1);
    uint32_t last_q = (q_base + 15u < q_len) ? (q_base + 15u) : (q_len - 1u);
    uint32_t cta_kv_limit = kv_len;
    if (mask_mode == 1u) {
        cta_kv_limit = kv_lim_for(last_q);
    } else if (mask_mode == 2u && last_q < q_offset_or_prefix) {
        cta_kv_limit = (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
    }

    uint64_t q_stride = static_cast<uint64_t>(q_heads) * head_dim;
    uint64_t q_head_off = static_cast<uint64_t>(q_head) * head_dim;
    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * head_dim;
    uint64_t kv_head_off = static_cast<uint64_t>(kv_head) * head_dim;

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_idx0 < q_len) {
        const __nv_bfloat16* qp = q + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < head_dim) q0[c] = __bfloat162float(qp[d]) * scale;
        }
    }
    if (q_idx1 < q_len) {
        const __nv_bfloat16* qp = q + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < head_dim) q1[c] = __bfloat162float(qp[d]) * scale;
        }
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ __nv_bfloat16 s_k[32][128];
    __shared__ __nv_bfloat16 s_v[32][128];

    for (uint32_t k_base = 0; k_base < cta_kv_limit; k_base += 32u) {
        uint32_t tile_k = cta_kv_limit - k_base;
        if (tile_k > 32u) tile_k = 32u;

        // Cooperative coalesced load of K and V tiles into shared memory.
        for (uint32_t r = warp_id; r < tile_k; r += 8u) {
            const __nv_bfloat16* kr = k + static_cast<uint64_t>(k_base + r) * kv_stride + kv_head_off;
            const __nv_bfloat16* vr = v + static_cast<uint64_t>(k_base + r) * kv_stride + kv_head_off;
            #pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                uint32_t d = lane + c * 32u;
                s_k[r][d] = (d < head_dim) ? kr[d] : __float2bfloat16(0.0f);
                s_v[r][d] = (d < head_dim) ? vr[d] : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        uint32_t warp_lim = (lim0 > lim1) ? lim0 : lim1;
        if (k_base < warp_lim) {
            uint32_t local_end = warp_lim - k_base;
            if (local_end > tile_k) local_end = tile_k;

            for (uint32_t j = 0; j < local_end; ++j) {
                float kv_k0 = __bfloat162float(s_k[j][lane]);
                float kv_k1 = __bfloat162float(s_k[j][lane + 32u]);
                float kv_k2 = __bfloat162float(s_k[j][lane + 64u]);
                float kv_k3 = __bfloat162float(s_k[j][lane + 96u]);

                float dot0 = q0[0] * kv_k0 + q0[1] * kv_k1 + q0[2] * kv_k2 + q0[3] * kv_k3;
                float dot1 = q1[0] * kv_k0 + q1[1] * kv_k1 + q1[2] * kv_k2 + q1[3] * kv_k3;
                #pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    dot0 += __shfl_xor_sync(0xFFFFFFFFu, dot0, off);
                    dot1 += __shfl_xor_sync(0xFFFFFFFFu, dot1, off);
                }

                float kv_v0 = __bfloat162float(s_v[j][lane]);
                float kv_v1 = __bfloat162float(s_v[j][lane + 32u]);
                float kv_v2 = __bfloat162float(s_v[j][lane + 64u]);
                float kv_v3 = __bfloat162float(s_v[j][lane + 96u]);

                uint32_t kj = k_base + j;
                if (kj < lim0) {
                    float m_new = fmaxf(m0, dot0);
                    float alpha = expf(m0 - m_new);
                    float p = expf(dot0 - m_new);
                    l0 = l0 * alpha + p;
                    acc0[0] = acc0[0] * alpha + p * kv_v0;
                    acc0[1] = acc0[1] * alpha + p * kv_v1;
                    acc0[2] = acc0[2] * alpha + p * kv_v2;
                    acc0[3] = acc0[3] * alpha + p * kv_v3;
                    m0 = m_new;
                }
                if (kj < lim1) {
                    float m_new = fmaxf(m1, dot1);
                    float alpha = expf(m1 - m_new);
                    float p = expf(dot1 - m_new);
                    l1 = l1 * alpha + p;
                    acc1[0] = acc1[0] * alpha + p * kv_v0;
                    acc1[1] = acc1[1] * alpha + p * kv_v1;
                    acc1[2] = acc1[2] * alpha + p * kv_v2;
                    acc1[3] = acc1[3] * alpha + p * kv_v3;
                    m1 = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_idx0 < q_len) {
        float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < head_dim) op[d] = __float2bfloat16(acc0[c] * inv_l);
        }
    }
    if (q_idx1 < q_len) {
        float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < head_dim) op[d] = __float2bfloat16(acc1[c] * inv_l);
        }
    }
}

__device__ __forceinline__ uint32_t load_bf16x2_u32(const __nv_bfloat16* ptr) {
    uint16_t lo = *reinterpret_cast<const uint16_t*>(ptr);
    uint16_t hi = *reinterpret_cast<const uint16_t*>(ptr + 1);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16_pair_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    uint16_t u0 = *reinterpret_cast<const uint16_t*>(&lo);
    uint16_t u1 = *reinterpret_cast<const uint16_t*>(&hi);
    return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(glob_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Pipelined Tensor-Core BF16 FlashAttention-2 (mma.sync.aligned.m16n8k16, FP32 accumulation & softmax).
// Tile shape: BQ = 128 queries/CTA (8 warps x 16 queries/warp, blockDim.x = 256), BK = 32 keys/tile,
// 2-stage cp.async double-buffering, XOR bank-conflict-free SMEM swizzle, ldmatrix.x4 / ldmatrix.x4.trans,
// and base-2 exp2f softmax. Supports HEAD_DIM = 128 and HEAD_DIM = 64.
template <uint32_t HEAD_DIM>
__device__ void flash_attn_mma_bf16_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    float scale,
    uint32_t mask_mode,
    uint32_t q_offset_or_prefix
) {
    constexpr uint32_t BQ = 128u;
    constexpr uint32_t BK = 32u;
    constexpr uint32_t K_STEPS = HEAD_DIM / 16u;
    constexpr uint32_t N_BLOCKS_O = HEAD_DIM / 8u;
    constexpr uint32_t VEC_PER_ROW = HEAD_DIM / 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    uint32_t q_base = blockIdx.x * BQ;
    uint32_t q_head = blockIdx.y;
    if (q_base >= q_len || q_head >= q_heads) return;

    uint32_t kv_head = q_head / (q_heads / kv_heads);
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid4 = lane & 3u;
    uint32_t m_id = lane >> 3;
    uint32_t sub_r = lane & 7u;

    uint32_t q_warp_base = q_base + warp_id * 16u;
    uint32_t q_idx0 = q_warp_base + group;
    uint32_t q_idx1 = q_warp_base + group + 8u;

    auto kv_lim_for = [&](uint32_t qi) -> uint32_t {
        if (qi >= q_len) return 0u;
        if (mask_mode == 1u) {
            uint64_t end = static_cast<uint64_t>(q_offset_or_prefix) + qi + 1ull;
            return (end < kv_len) ? static_cast<uint32_t>(end) : kv_len;
        }
        if (mask_mode == 2u && qi < q_offset_or_prefix) {
            return (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
        }
        return kv_len;
    };

    uint32_t lim0 = kv_lim_for(q_idx0);
    uint32_t lim1 = kv_lim_for(q_idx1);
    uint32_t last_q = (q_base + BQ - 1u < q_len) ? (q_base + BQ - 1u) : (q_len - 1u);
    uint32_t cta_kv_limit = kv_len;
    if (mask_mode == 1u) {
        cta_kv_limit = kv_lim_for(last_q);
    } else if (mask_mode == 2u && last_q < q_offset_or_prefix) {
        cta_kv_limit = (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
    }

    uint64_t q_stride = static_cast<uint64_t>(q_heads) * HEAD_DIM;
    uint64_t q_head_off = static_cast<uint64_t>(q_head) * HEAD_DIM;
    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * HEAD_DIM;
    uint64_t kv_head_off = static_cast<uint64_t>(kv_head) * HEAD_DIM;

    uint32_t q_frag[K_STEPS][4];
    const __nv_bfloat16* qp0 = (q_idx0 < q_len) ? (q + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off) : nullptr;
    const __nv_bfloat16* qp1 = (q_idx1 < q_len) ? (q + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off) : nullptr;
    #pragma unroll
    for (uint32_t ks = 0u; ks < K_STEPS; ++ks) {
        uint32_t k0 = ks * 16u + tid4 * 2u;
        uint32_t k1 = k0 + 8u;
        q_frag[ks][0] = qp0 ? load_bf16x2_u32(qp0 + k0) : 0u;
        q_frag[ks][1] = qp1 ? load_bf16x2_u32(qp1 + k0) : 0u;
        q_frag[ks][2] = qp0 ? load_bf16x2_u32(qp0 + k1) : 0u;
        q_frag[ks][3] = qp1 ? load_bf16x2_u32(qp1 + k1) : 0u;
    }

    float scale_log2 = scale * LOG2E;
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[N_BLOCKS_O][4];
    #pragma unroll
    for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }

    // 2-stage XOR-swizzled shared memory (32 KB for D=128, 16 KB for D=64).
    __shared__ __align__(16) __nv_bfloat16 s_k[2][BK][HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 s_v[2][BK][HEAD_DIM];

    bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u)
        && (((kv_stride * sizeof(__nv_bfloat16)) & 15u) == 0u)
        && (((kv_head_off * sizeof(__nv_bfloat16)) & 15u) == 0u);

    auto load_kv_tile = [&](uint32_t stage, uint32_t kb) {
        #pragma unroll
        for (uint32_t idx = tid; idx < BK * VEC_PER_ROW; idx += 256u) {
            uint32_t r = idx / VEC_PER_ROW;
            uint32_t vec_col = idx % VEC_PER_ROW;
            uint32_t d = vec_col * 8u;
            uint32_t phys_d = (vec_col ^ (r & 7u)) * 8u;
            __nv_bfloat16* sk_dst = &s_k[stage][r][phys_d];
            __nv_bfloat16* sv_dst = &s_v[stage][r][phys_d];
            if (kb + r < cta_kv_limit) {
                const __nv_bfloat16* kr = k + static_cast<uint64_t>(kb + r) * kv_stride + kv_head_off + d;
                const __nv_bfloat16* vr = v + static_cast<uint64_t>(kb + r) * kv_stride + kv_head_off + d;
                if (kv_aligned16) {
                    cp_async_cg_16(sk_dst, kr);
                    cp_async_cg_16(sv_dst, vr);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        sk_dst[j] = kr[j];
                        sv_dst[j] = vr[j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(sk_dst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sv_dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint32_t num_tiles = (cta_kv_limit + BK - 1u) / BK;
    if (num_tiles > 0u) {
        load_kv_tile(0u, 0u);
        if (kv_aligned16) cp_async_commit();
    }

    uint32_t warp_lim = (lim0 > lim1) ? lim0 : lim1;

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        uint32_t cur = tile & 1u;
        uint32_t nxt = cur ^ 1u;
        uint32_t k_base = tile * BK;
        bool has_next = (tile + 1u < num_tiles);

        if (has_next) {
            load_kv_tile(nxt, k_base + BK);
            if (kv_aligned16) cp_async_commit();
        }
        if (kv_aligned16) {
            if (has_next) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        }
        __syncthreads();

        // Uniform warp predicate: all 32 lanes enter/skip MMA + ldmatrix + shuffles together.
        if (__any_sync(0xFFFFFFFFu, k_base < warp_lim)) {
            // 1. S[16, 32] = scale_log2 * (Q[16, D] @ K[32, D]^T) via ldmatrix.x4 + mma.m16n8k16.
            float s_acc[4][4];
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                uint32_t nb0 = p * 2u;
                uint32_t nb1 = nb0 + 1u;
                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                uint32_t k_row = (nb0 + (m_id >> 1)) * 8u + sub_r;
                uint32_t row_swiz = k_row & 7u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < K_STEPS; ++ks) {
                    uint32_t vec_col = ks * 2u + (m_id & 1u);
                    uint32_t phys_col = (vec_col ^ row_swiz) * 8u;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_k[cur][k_row][phys_col]);
                    mma_m16n8k16_bf16(
                        s00, s01, s02, s03,
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0_0, b1_0
                    );
                    mma_m16n8k16_bf16(
                        s10, s11, s12, s13,
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0_1, b1_1
                    );
                }
                uint32_t c0 = k_base + nb0 * 8u + tid4 * 2u;
                s_acc[nb0][0] = (c0 < lim0) ? (s00 * scale_log2) : -1e30f;
                s_acc[nb0][1] = (c0 + 1u < lim0) ? (s01 * scale_log2) : -1e30f;
                s_acc[nb0][2] = (c0 < lim1) ? (s02 * scale_log2) : -1e30f;
                s_acc[nb0][3] = (c0 + 1u < lim1) ? (s03 * scale_log2) : -1e30f;

                uint32_t c2 = k_base + nb1 * 8u + tid4 * 2u;
                s_acc[nb1][0] = (c2 < lim0) ? (s10 * scale_log2) : -1e30f;
                s_acc[nb1][1] = (c2 + 1u < lim0) ? (s11 * scale_log2) : -1e30f;
                s_acc[nb1][2] = (c2 < lim1) ? (s12 * scale_log2) : -1e30f;
                s_acc[nb1][3] = (c2 + 1u < lim1) ? (s13 * scale_log2) : -1e30f;
            }

            // 2. Online base-2 softmax overwriting s_acc in-place (keeps register count tight).
            float m0_tile = -1e30f;
            float m1_tile = -1e30f;
            #pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                m0_tile = fmaxf(m0_tile, fmaxf(s_acc[nb][0], s_acc[nb][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(s_acc[nb][2], s_acc[nb][3]));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            bool active0 = (m0_tile > -1e29f);
            float m0_new = active0 ? fmaxf(m0, m0_tile) : m0;
            float l0_tile = 0.0f;
            if (active0) {
                float alpha0 = (l0 > 0.0f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                l0 *= alpha0;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
                    o_acc[db][0] *= alpha0;
                    o_acc[db][1] *= alpha0;
                }
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    uint32_t c0 = k_base + nb * 8u + tid4 * 2u;
                    float p0 = (c0 < lim0) ? fast_exp2f(s_acc[nb][0] - m0_new) : 0.0f;
                    float p1 = (c0 + 1u < lim0) ? fast_exp2f(s_acc[nb][1] - m0_new) : 0.0f;
                    s_acc[nb][0] = p0;
                    s_acc[nb][1] = p1;
                    l0_tile += p0 + p1;
                }
            } else {
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    s_acc[nb][0] = 0.0f;
                    s_acc[nb][1] = 0.0f;
                }
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            if (active0) {
                l0 += l0_tile;
                m0 = m0_new;
            }

            bool active1 = (m1_tile > -1e29f);
            float m1_new = active1 ? fmaxf(m1, m1_tile) : m1;
            float l1_tile = 0.0f;
            if (active1) {
                float alpha1 = (l1 > 0.0f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                l1 *= alpha1;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
                    o_acc[db][2] *= alpha1;
                    o_acc[db][3] *= alpha1;
                }
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    uint32_t c0 = k_base + nb * 8u + tid4 * 2u;
                    float p2 = (c0 < lim1) ? fast_exp2f(s_acc[nb][2] - m1_new) : 0.0f;
                    float p3 = (c0 + 1u < lim1) ? fast_exp2f(s_acc[nb][3] - m1_new) : 0.0f;
                    s_acc[nb][2] = p2;
                    s_acc[nb][3] = p3;
                    l1_tile += p2 + p3;
                }
            } else {
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    s_acc[nb][2] = 0.0f;
                    s_acc[nb][3] = 0.0f;
                }
            }
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);
            if (active1) {
                l1 += l1_tile;
                m1 = m1_new;
            }

            // 3. O[16, D] += P[16, 32] @ V[32, D] via ldmatrix.x4.trans + mma.m16n8k16.
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t nb0 = ks * 2u;
                uint32_t nb1 = nb0 + 1u;
                uint32_t pa0 = pack_f32x2_to_bf16x2_u32(s_acc[nb0][0], s_acc[nb0][1]);
                uint32_t pa1 = pack_f32x2_to_bf16x2_u32(s_acc[nb0][2], s_acc[nb0][3]);
                uint32_t pa2 = pack_f32x2_to_bf16x2_u32(s_acc[nb1][0], s_acc[nb1][1]);
                uint32_t pa3 = pack_f32x2_to_bf16x2_u32(s_acc[nb1][2], s_acc[nb1][3]);
                uint32_t v_row = ks * 16u + (m_id & 1u) * 8u + sub_r;
                uint32_t v_swiz = v_row & 7u;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; db += 2u) {
                    uint32_t vec_col = db + (m_id >> 1);
                    uint32_t phys_col = (vec_col ^ v_swiz) * 8u;
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, &s_v[cur][v_row][phys_col]);
                    mma_m16n8k16_bf16(
                        o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                        pa0, pa1, pa2, pa3,
                        vb0_0, vb1_0
                    );
                    mma_m16n8k16_bf16(
                        o_acc[db + 1u][0], o_acc[db + 1u][1], o_acc[db + 1u][2], o_acc[db + 1u][3],
                        pa0, pa1, pa2, pa3,
                        vb0_1, vb1_1
                    );
                }
            }
        }
        __syncthreads();
    }

    if (q_idx0 < q_len) {
        float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
            uint32_t d0 = db * 8u + tid4 * 2u;
            op[d0]     = __float2bfloat16_rn(o_acc[db][0] * inv_l);
            op[d0 + 1] = __float2bfloat16_rn(o_acc[db][1] * inv_l);
        }
    }
    if (q_idx1 < q_len) {
        float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
            uint32_t d0 = db * 8u + tid4 * 2u;
            op[d0]     = __float2bfloat16_rn(o_acc[db][2] * inv_l);
            op[d0 + 1] = __float2bfloat16_rn(o_acc[db][3] * inv_l);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void ion_flash_attn_mma_d128_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    float scale,
    uint32_t mask_mode,
    uint32_t q_offset_or_prefix
) {
    flash_attn_mma_bf16_impl<128u>(
        q, k, v, out, q_len, kv_len, q_heads, kv_heads, scale, mask_mode, q_offset_or_prefix
    );
}

extern "C" __global__ __launch_bounds__(256) void ion_flash_attn_mma_d64_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    float scale,
    uint32_t mask_mode,
    uint32_t q_offset_or_prefix
) {
    flash_attn_mma_bf16_impl<64u>(
        q, k, v, out, q_len, kv_len, q_heads, kv_heads, scale, mask_mode, q_offset_or_prefix
    );
}

// Tensor-Core BF16 FlashAttention-2 specialized for HEAD_DIM = 256 (Ideogram 4.6 dev).
// Keeps Q[64, 256] (32 KB) and a shared K/V[32, 256] (16 KB) tile in 48 KB static SMEM so
// 4 warps (blockDim.x = 128) run full mma.m16n8k16 without spilling Q fragments.
extern "C" __global__ __launch_bounds__(128) void ion_flash_attn_mma_d256_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    float scale,
    uint32_t mask_mode,
    uint32_t q_offset_or_prefix
) {
    constexpr uint32_t HEAD_DIM = 256u;
    constexpr uint32_t BQ = 64u;
    constexpr uint32_t BK = 32u;
    constexpr uint32_t K_STEPS = HEAD_DIM / 16u;
    constexpr uint32_t N_BLOCKS_O = HEAD_DIM / 8u;
    constexpr uint32_t VEC_PER_ROW = HEAD_DIM / 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    uint32_t q_base = blockIdx.x * BQ;
    uint32_t q_head = blockIdx.y;
    if (q_base >= q_len || q_head >= q_heads) return;

    uint32_t kv_head = q_head / (q_heads / kv_heads);
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid4 = lane & 3u;
    uint32_t m_id = lane >> 3;
    uint32_t sub_r = lane & 7u;

    uint32_t q_warp_base = q_base + warp_id * 16u;
    uint32_t q_idx0 = q_warp_base + group;
    uint32_t q_idx1 = q_warp_base + group + 8u;

    auto kv_lim_for = [&](uint32_t qi) -> uint32_t {
        if (qi >= q_len) return 0u;
        if (mask_mode == 1u) {
            uint64_t end = static_cast<uint64_t>(q_offset_or_prefix) + qi + 1ull;
            return (end < kv_len) ? static_cast<uint32_t>(end) : kv_len;
        }
        if (mask_mode == 2u && qi < q_offset_or_prefix) {
            return (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
        }
        return kv_len;
    };

    uint32_t lim0 = kv_lim_for(q_idx0);
    uint32_t lim1 = kv_lim_for(q_idx1);
    uint32_t last_q = (q_base + BQ - 1u < q_len) ? (q_base + BQ - 1u) : (q_len - 1u);
    uint32_t cta_kv_limit = kv_len;
    if (mask_mode == 1u) {
        cta_kv_limit = kv_lim_for(last_q);
    } else if (mask_mode == 2u && last_q < q_offset_or_prefix) {
        cta_kv_limit = (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
    }

    uint64_t q_stride = static_cast<uint64_t>(q_heads) * HEAD_DIM;
    uint64_t q_head_off = static_cast<uint64_t>(q_head) * HEAD_DIM;
    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * HEAD_DIM;
    uint64_t kv_head_off = static_cast<uint64_t>(kv_head) * HEAD_DIM;

    __shared__ __align__(16) __nv_bfloat16 s_k[BK][HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 s_v[BK][HEAD_DIM];

    bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
    const __nv_bfloat16* q0 = q_idx0 < q_len ? q + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off : nullptr;
    const __nv_bfloat16* q1 = q_idx1 < q_len ? q + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off : nullptr;
    uint32_t q_frag[K_STEPS][4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < K_STEPS; ++ks) {
        uint32_t d0 = ks * 16u + tid4 * 2u;
        uint32_t d1 = d0 + 8u;
        q_frag[ks][0] = q0 ? load_bf16x2_u32(q0 + d0) : 0u;
        q_frag[ks][1] = q1 ? load_bf16x2_u32(q1 + d0) : 0u;
        q_frag[ks][2] = q0 ? load_bf16x2_u32(q0 + d1) : 0u;
        q_frag[ks][3] = q1 ? load_bf16x2_u32(q1 + d1) : 0u;
    }

    float scale_log2 = scale * LOG2E;
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[N_BLOCKS_O][4];
    #pragma unroll
    for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }

    auto load_swizzled_tile = [&](const __nv_bfloat16* base_ptr, uint32_t kb, __nv_bfloat16 tile[][HEAD_DIM]) {
        #pragma unroll
        for (uint32_t idx = tid; idx < BK * VEC_PER_ROW; idx += 128u) {
            uint32_t r = idx / VEC_PER_ROW;
            uint32_t vec_col = idx % VEC_PER_ROW;
            uint32_t d = vec_col * 8u;
            uint32_t phys_d = (vec_col ^ (r & 7u)) * 8u;
            __nv_bfloat16* dst = &tile[r][phys_d];
            if (kb + r < cta_kv_limit) {
                const __nv_bfloat16* src = base_ptr + static_cast<uint64_t>(kb + r) * kv_stride + kv_head_off + d;
                if (kv_aligned16) {
                    cp_async_cg_16(dst, src);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dst[j] = src[j];
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (kv_aligned16) cp_async_commit();
    };

    uint32_t warp_lim = (lim0 > lim1) ? lim0 : lim1;
    uint32_t num_tiles = (cta_kv_limit + BK - 1u) / BK;

    if (num_tiles != 0u) load_swizzled_tile(k, 0u, s_k);
    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        uint32_t k_base = tile * BK;
        load_swizzled_tile(v, k_base, s_v);
        if (kv_aligned16) cp_async_wait<1>();
        __syncthreads();

        float s_acc[4][4];
        bool warp_active = __any_sync(0xFFFFFFFFu, k_base < warp_lim);
        if (warp_active) {
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                uint32_t nb0 = p * 2u;
                uint32_t nb1 = nb0 + 1u;
                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                uint32_t k_row = (nb0 + (m_id >> 1)) * 8u + sub_r;
                uint32_t row_swiz = k_row & 7u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < K_STEPS; ++ks) {
                    uint32_t qa0 = q_frag[ks][0];
                    uint32_t qa1 = q_frag[ks][1];
                    uint32_t qa2 = q_frag[ks][2];
                    uint32_t qa3 = q_frag[ks][3];

                    uint32_t vec_col = ks * 2u + (m_id & 1u);
                    uint32_t phys_col = (vec_col ^ row_swiz) * 8u;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_k[k_row][phys_col]);
                    mma_m16n8k16_bf16(s00, s01, s02, s03, qa0, qa1, qa2, qa3, b0_0, b1_0);
                    mma_m16n8k16_bf16(s10, s11, s12, s13, qa0, qa1, qa2, qa3, b0_1, b1_1);
                }
                uint32_t c0 = k_base + nb0 * 8u + tid4 * 2u;
                s_acc[nb0][0] = (c0 < lim0) ? (s00 * scale_log2) : -1e30f;
                s_acc[nb0][1] = (c0 + 1u < lim0) ? (s01 * scale_log2) : -1e30f;
                s_acc[nb0][2] = (c0 < lim1) ? (s02 * scale_log2) : -1e30f;
                s_acc[nb0][3] = (c0 + 1u < lim1) ? (s03 * scale_log2) : -1e30f;

                uint32_t c2 = k_base + nb1 * 8u + tid4 * 2u;
                s_acc[nb1][0] = (c2 < lim0) ? (s10 * scale_log2) : -1e30f;
                s_acc[nb1][1] = (c2 + 1u < lim0) ? (s11 * scale_log2) : -1e30f;
                s_acc[nb1][2] = (c2 < lim1) ? (s12 * scale_log2) : -1e30f;
                s_acc[nb1][3] = (c2 + 1u < lim1) ? (s13 * scale_log2) : -1e30f;
            }

            float m0_tile = -1e30f;
            float m1_tile = -1e30f;
            #pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                m0_tile = fmaxf(m0_tile, fmaxf(s_acc[nb][0], s_acc[nb][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(s_acc[nb][2], s_acc[nb][3]));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            bool active0 = (m0_tile > -1e29f);
            float m0_new = active0 ? fmaxf(m0, m0_tile) : m0;
            float l0_tile = 0.0f;
            if (active0) {
                float alpha0 = (l0 > 0.0f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                l0 *= alpha0;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
                    o_acc[db][0] *= alpha0;
                    o_acc[db][1] *= alpha0;
                }
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    uint32_t c0 = k_base + nb * 8u + tid4 * 2u;
                    float p0 = (c0 < lim0) ? fast_exp2f(s_acc[nb][0] - m0_new) : 0.0f;
                    float p1 = (c0 + 1u < lim0) ? fast_exp2f(s_acc[nb][1] - m0_new) : 0.0f;
                    s_acc[nb][0] = p0;
                    s_acc[nb][1] = p1;
                    l0_tile += p0 + p1;
                }
            } else {
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    s_acc[nb][0] = 0.0f;
                    s_acc[nb][1] = 0.0f;
                }
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            if (active0) {
                l0 += l0_tile;
                m0 = m0_new;
            }

            bool active1 = (m1_tile > -1e29f);
            float m1_new = active1 ? fmaxf(m1, m1_tile) : m1;
            float l1_tile = 0.0f;
            if (active1) {
                float alpha1 = (l1 > 0.0f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                l1 *= alpha1;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
                    o_acc[db][2] *= alpha1;
                    o_acc[db][3] *= alpha1;
                }
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    uint32_t c0 = k_base + nb * 8u + tid4 * 2u;
                    float p2 = (c0 < lim1) ? fast_exp2f(s_acc[nb][2] - m1_new) : 0.0f;
                    float p3 = (c0 + 1u < lim1) ? fast_exp2f(s_acc[nb][3] - m1_new) : 0.0f;
                    s_acc[nb][2] = p2;
                    s_acc[nb][3] = p3;
                    l1_tile += p2 + p3;
                }
            } else {
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    s_acc[nb][2] = 0.0f;
                    s_acc[nb][3] = 0.0f;
                }
            }
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);
            if (active1) {
                l1 += l1_tile;
                m1 = m1_new;
            }
        }

        if (kv_aligned16) cp_async_wait<0>();
        __syncthreads();
        if (tile + 1u < num_tiles) load_swizzled_tile(k, k_base + BK, s_k);

        if (warp_active) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t nb0 = ks * 2u;
                uint32_t nb1 = nb0 + 1u;
                uint32_t pa0 = pack_f32x2_to_bf16x2_u32(s_acc[nb0][0], s_acc[nb0][1]);
                uint32_t pa1 = pack_f32x2_to_bf16x2_u32(s_acc[nb0][2], s_acc[nb0][3]);
                uint32_t pa2 = pack_f32x2_to_bf16x2_u32(s_acc[nb1][0], s_acc[nb1][1]);
                uint32_t pa3 = pack_f32x2_to_bf16x2_u32(s_acc[nb1][2], s_acc[nb1][3]);
                uint32_t v_row = ks * 16u + (m_id & 1u) * 8u + sub_r;
                uint32_t v_swiz = v_row & 7u;
                for (uint32_t db = 0u; db < N_BLOCKS_O; db += 2u) {
                    uint32_t vec_col = db + (m_id >> 1);
                    uint32_t phys_col = (vec_col ^ v_swiz) * 8u;
                    uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                    ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, &s_v[v_row][phys_col]);
                    mma_m16n8k16_bf16(
                        o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                        pa0, pa1, pa2, pa3,
                        vb0_0, vb1_0
                    );
                    mma_m16n8k16_bf16(
                        o_acc[db + 1u][0], o_acc[db + 1u][1], o_acc[db + 1u][2], o_acc[db + 1u][3],
                        pa0, pa1, pa2, pa3,
                        vb0_1, vb1_1
                    );
                }
            }
        }
        __syncthreads();
    }

    if (q_idx0 < q_len) {
        float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
            uint32_t d0 = db * 8u + tid4 * 2u;
            op[d0]     = __float2bfloat16_rn(o_acc[db][0] * inv_l);
            op[d0 + 1] = __float2bfloat16_rn(o_acc[db][1] * inv_l);
        }
    }
    if (q_idx1 < q_len) {
        float inv_l = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
            uint32_t d0 = db * 8u + tid4 * 2u;
            op[d0]     = __float2bfloat16_rn(o_acc[db][2] * inv_l);
            op[d0 + 1] = __float2bfloat16_rn(o_acc[db][3] * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------
// Blackwell / Ada FP8 Tensor-Core FlashAttention (SageAttention2-style):
//   1. K-mean smoothing + per-32-key-tile FP8 E4M3 quantization (`ion_sage_k_*`)
//   2. Per-channel V amax + tile-transposed FP8 E4M3 quantization (`ion_sage_v_*`)
//   3. Pipelined mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 for BOTH
//      Q@K^T and P@V with per-query-row Q FP8 scaling and base-2 online softmax.
// ---------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint16_t pack_f32x2_to_fp8x2_u16(float a, float b) {
    __nv_fp8x2_storage_t v = __nv_cvt_float2_to_fp8x2(
        make_float2(a, b),
        __NV_SATFINITE,
        __NV_E4M3
    );
    return static_cast<uint16_t>(v);
}

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8x4_u32(float a, float b, float c, float d) {
    uint32_t lo = static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(a, b));
    uint32_t hi = static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(c, d));
    return lo | (hi << 16);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Pass 1a: Per-head channel mean of K[kv_len, kv_heads, 128] into pre-zeroed `k_mean[kv_heads, 128]`.
// Grid: (kv_heads, num_chunks, 1), blockDim: 128.
extern "C" __global__ void ion_sage_k_mean_d128(
    const __nv_bfloat16* __restrict__ k,
    float* __restrict__ k_mean,
    uint32_t kv_len,
    uint32_t kv_heads
) {
    uint32_t h = blockIdx.x;
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
    uint32_t d = threadIdx.x;
    if (h >= kv_heads || d >= 128u || kv_len == 0u) return;

    uint32_t rows_per_chunk = (kv_len + num_chunks - 1u) / num_chunks;
    uint32_t r0 = chunk * rows_per_chunk;
    uint32_t r1 = r0 + rows_per_chunk;
    if (r1 > kv_len) r1 = kv_len;

    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * 128ull;
    uint64_t col_off = static_cast<uint64_t>(h) * 128ull + d;
    float sum = 0.0f;
    for (uint32_t r = r0; r < r1; ++r) {
        sum += __bfloat162float(k[static_cast<uint64_t>(r) * kv_stride + col_off]);
    }
    if (r0 < r1) {
        atomicAdd(&k_mean[col_off], sum / static_cast<float>(kv_len));
    }
}

// Pass 1b: Smooth K by subtracting `k_mean[h, d]` and quantize each 32-key tile to FP8 E4M3
// in head-contiguous layout `k_fp8[kv_heads, num_tiles, 32, 128]` with `k_scales[kv_heads, num_tiles]`.
// Grid: (num_tiles, kv_heads, 1), blockDim: 256.
extern "C" __global__ void ion_sage_quantize_k_fp8_d128(
    const __nv_bfloat16* __restrict__ k,
    const float* __restrict__ k_mean,
    uint8_t* __restrict__ k_fp8,
    float* __restrict__ k_scales,
    uint32_t kv_len,
    uint32_t kv_heads,
    uint32_t num_tiles
) {
    uint32_t tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (tile >= num_tiles || h >= kv_heads) return;

    __shared__ float s_mean[128];
    __shared__ float s_warp_max[8];
    if (tid < 128u) {
        s_mean[tid] = k_mean[static_cast<uint64_t>(h) * 128ull + tid];
    }
    __syncthreads();

    uint32_t r_base = tile * 32u;
    uint32_t r_sub = tid >> 4;        // 0..15
    uint32_t c_base = (tid & 15u) * 8u; // 0..120 step 8
    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * 128ull;
    uint64_t head_off = static_cast<uint64_t>(h) * 128ull;

    float vals0[8];
    float vals1[8];
    float local_max = 0.0f;

    uint32_t r0 = r_base + r_sub;
    if (r0 < kv_len) {
        const __nv_bfloat16* src = k + static_cast<uint64_t>(r0) * kv_stride + head_off + c_base;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = __bfloat162float(src[i]) - s_mean[c_base + i];
            vals0[i] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) vals0[i] = 0.0f;
    }

    uint32_t r1 = r0 + 16u;
    if (r1 < kv_len) {
        const __nv_bfloat16* src = k + static_cast<uint64_t>(r1) * kv_stride + head_off + c_base;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = __bfloat162float(src[i]) - s_mean[c_base + i];
            vals1[i] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) vals1[i] = 0.0f;
    }

    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;
    if (lane == 0u) s_warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0u) {
        float wv = (lane < 8u) ? s_warp_max[lane] : 0.0f;
        #pragma unroll
        for (uint32_t off = 4u; off > 0u; off >>= 1u) {
            wv = fmaxf(wv, __shfl_down_sync(0xFFFFFFFFu, wv, off));
        }
        if (lane == 0u) s_warp_max[0] = wv;
    }
    __syncthreads();

    float amax = s_warp_max[0];
    float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    float inv = 1.0f / sc;
    if (tid == 0u) {
        k_scales[static_cast<uint64_t>(h) * num_tiles + tile] = sc;
    }

    uint64_t tile_off = (static_cast<uint64_t>(h) * num_tiles + tile) * 4096ull;
    uint8_t* dst0 = k_fp8 + tile_off + static_cast<uint64_t>(r_sub) * 128ull + c_base;
    uint8_t* dst1 = dst0 + 16ull * 128ull;

    uint2 q0;
    q0.x = pack_f32x4_to_fp8x4_u32(vals0[0] * inv, vals0[1] * inv, vals0[2] * inv, vals0[3] * inv);
    q0.y = pack_f32x4_to_fp8x4_u32(vals0[4] * inv, vals0[5] * inv, vals0[6] * inv, vals0[7] * inv);
    *reinterpret_cast<uint2*>(dst0) = q0;

    uint2 q1;
    q1.x = pack_f32x4_to_fp8x4_u32(vals1[0] * inv, vals1[1] * inv, vals1[2] * inv, vals1[3] * inv);
    q1.y = pack_f32x4_to_fp8x4_u32(vals1[4] * inv, vals1[5] * inv, vals1[6] * inv, vals1[7] * inv);
    *reinterpret_cast<uint2*>(dst1) = q1;
}

// Pass 2a: Per-head channel amax of V[kv_len, kv_heads, 128] into pre-zeroed `v_amax[kv_heads, 128]`.
// Grid: (kv_heads, num_chunks, 1), blockDim: 128.
extern "C" __global__ void ion_sage_v_amax_d128(
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ v_amax,
    uint32_t kv_len,
    uint32_t kv_heads
) {
    uint32_t h = blockIdx.x;
    uint32_t chunk = blockIdx.y;
    uint32_t num_chunks = gridDim.y;
    uint32_t d = threadIdx.x;
    if (h >= kv_heads || d >= 128u || kv_len == 0u) return;

    uint32_t rows_per_chunk = (kv_len + num_chunks - 1u) / num_chunks;
    uint32_t r0 = chunk * rows_per_chunk;
    uint32_t r1 = r0 + rows_per_chunk;
    if (r1 > kv_len) r1 = kv_len;

    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * 128ull;
    uint64_t col_off = static_cast<uint64_t>(h) * 128ull + d;
    float mx = 0.0f;
    for (uint32_t r = r0; r < r1; ++r) {
        mx = fmaxf(mx, fabsf(__bfloat162float(v[static_cast<uint64_t>(r) * kv_stride + col_off])));
    }
    if (mx > 0.0f) {
        atomicMax(reinterpret_cast<unsigned int*>(&v_amax[col_off]), __float_as_uint(mx));
    }
}

// Pass 2b: Quantize V per channel using `v_amax[h, d]` and transpose each 32-key tile into
// `v_fp8_t[kv_heads, num_tiles, 128, 32]` for non-transposed `ldmatrix.x4` + FP8 `m16n8k32` P@V.
// Grid: (num_tiles, kv_heads, 1), blockDim: 256.
extern "C" __global__ void ion_sage_quantize_v_trans_fp8_d128(
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ v_amax,
    uint8_t* __restrict__ v_fp8_t,
    uint32_t kv_len,
    uint32_t kv_heads,
    uint32_t num_tiles
) {
    uint32_t tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (tile >= num_tiles || h >= kv_heads) return;

    __shared__ float s_inv[128];
    __shared__ uint8_t s_v[32][132];

    if (tid < 128u) {
        float amax = v_amax[static_cast<uint64_t>(h) * 128ull + tid];
        s_inv[tid] = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    }
    __syncthreads();

    uint32_t r_base = tile * 32u;
    uint32_t r_sub = tid >> 4;        // 0..15
    uint32_t c_base = (tid & 15u) * 8u; // 0..120 step 8
    uint64_t kv_stride = static_cast<uint64_t>(kv_heads) * 128ull;
    uint64_t head_off = static_cast<uint64_t>(h) * 128ull;

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t lr = r_sub + pass * 16u;
        uint32_t gr = r_base + lr;
        if (gr < kv_len) {
            const __nv_bfloat16* src = v + static_cast<uint64_t>(gr) * kv_stride + head_off + c_base;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                float val = __bfloat162float(src[i]) * s_inv[c_base + i];
                s_v[lr][c_base + i] = __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                s_v[lr][c_base + i] = 0u;
            }
        }
    }
    __syncthreads();

    // Coalesced 16-byte transposed store: 256 threads cover 128 channels x 2 halves of 16 keys.
    uint32_t d = tid >> 1;
    uint32_t half = tid & 1u;
    uint32_t r0 = half * 16u;
    uint32_t w0 = static_cast<uint32_t>(s_v[r0 + 0u][d])
        | (static_cast<uint32_t>(s_v[r0 + 1u][d]) << 8)
        | (static_cast<uint32_t>(s_v[r0 + 2u][d]) << 16)
        | (static_cast<uint32_t>(s_v[r0 + 3u][d]) << 24);
    uint32_t w1 = static_cast<uint32_t>(s_v[r0 + 4u][d])
        | (static_cast<uint32_t>(s_v[r0 + 5u][d]) << 8)
        | (static_cast<uint32_t>(s_v[r0 + 6u][d]) << 16)
        | (static_cast<uint32_t>(s_v[r0 + 7u][d]) << 24);
    uint32_t w2 = static_cast<uint32_t>(s_v[r0 + 8u][d])
        | (static_cast<uint32_t>(s_v[r0 + 9u][d]) << 8)
        | (static_cast<uint32_t>(s_v[r0 + 10u][d]) << 16)
        | (static_cast<uint32_t>(s_v[r0 + 11u][d]) << 24);
    uint32_t w3 = static_cast<uint32_t>(s_v[r0 + 12u][d])
        | (static_cast<uint32_t>(s_v[r0 + 13u][d]) << 8)
        | (static_cast<uint32_t>(s_v[r0 + 14u][d]) << 16)
        | (static_cast<uint32_t>(s_v[r0 + 15u][d]) << 24);

    uint64_t tile_off = (static_cast<uint64_t>(h) * num_tiles + tile) * 4096ull;
    uint8_t* dst = v_fp8_t + tile_off + static_cast<uint64_t>(d) * 32ull + r0;
    *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
}

// Pipelined FP8 Tensor-Core FlashAttention (`mma.m16n8k32.e4m3`, HEAD_DIM = 128, BQ = 128, BK = 32).
// Consumes BF16 Q, pre-smoothed/quantized FP8 K (`[kv_heads, num_tiles, 32, 128]`), and
// tile-transposed FP8 V (`[kv_heads, num_tiles, 128, 32]`), writing BF16 O.
extern "C" __global__ __launch_bounds__(256) void ion_flash_attn_fp8_d128(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_fp8_t,
    const float* __restrict__ v_amax,
    __nv_bfloat16* __restrict__ out,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    float scale,
    uint32_t mask_mode,
    uint32_t q_offset_or_prefix
) {
    constexpr uint32_t HEAD_DIM = 128u;
    constexpr uint32_t BQ = 128u;
    constexpr uint32_t BK = 32u;
    constexpr uint32_t K_STEPS_FP8 = HEAD_DIM / 32u; // 4
    constexpr uint32_t N_BLOCKS_O = HEAD_DIM / 8u;   // 16
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float INV_448_SQ = 1.0f / (448.0f * 448.0f);

    uint32_t q_base = blockIdx.x * BQ;
    uint32_t q_head = blockIdx.y;
    if (q_base >= q_len || q_head >= q_heads) return;

    uint32_t kv_head = q_head / (q_heads / kv_heads);
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid4 = lane & 3u;
    uint32_t base_lane = lane & ~3u;
    uint32_t m_id = lane >> 3;
    uint32_t sub_r = lane & 7u;

    uint32_t q_warp_base = q_base + warp_id * 16u;
    uint32_t q_idx0 = q_warp_base + group;
    uint32_t q_idx1 = q_warp_base + group + 8u;

    auto kv_lim_for = [&](uint32_t qi) -> uint32_t {
        if (qi >= q_len) return 0u;
        if (mask_mode == 1u) {
            uint64_t end = static_cast<uint64_t>(q_offset_or_prefix) + qi + 1ull;
            return (end < kv_len) ? static_cast<uint32_t>(end) : kv_len;
        }
        if (mask_mode == 2u && qi < q_offset_or_prefix) {
            return (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
        }
        return kv_len;
    };

    uint32_t lim0 = kv_lim_for(q_idx0);
    uint32_t lim1 = kv_lim_for(q_idx1);
    uint32_t last_q = (q_base + BQ - 1u < q_len) ? (q_base + BQ - 1u) : (q_len - 1u);
    uint32_t cta_kv_limit = kv_len;
    if (mask_mode == 1u) {
        cta_kv_limit = kv_lim_for(last_q);
    } else if (mask_mode == 2u && last_q < q_offset_or_prefix) {
        cta_kv_limit = (kv_len < q_offset_or_prefix) ? kv_len : q_offset_or_prefix;
    }

    // 0. Load Q rows [q_idx0, q_idx1], compute per-row amax, and quantize into FP8 fragments.
    uint64_t q_stride = static_cast<uint64_t>(q_heads) * HEAD_DIM;
    uint64_t q_head_off = static_cast<uint64_t>(q_head) * HEAD_DIM;
    const __nv_bfloat16* qp0 = (q_idx0 < q_len) ? (q + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off) : nullptr;
    const __nv_bfloat16* qp1 = (q_idx1 < q_len) ? (q + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off) : nullptr;

    float q0_f[K_STEPS_FP8][8];
    float q1_f[K_STEPS_FP8][8];
    float q0_amax = 0.0f;
    float q1_amax = 0.0f;
    #pragma unroll
    for (uint32_t ks = 0u; ks < K_STEPS_FP8; ++ks) {
        uint32_t k0 = ks * 32u + tid4 * 4u;
        uint32_t k1 = k0 + 16u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float v0a = qp0 ? __bfloat162float(qp0[k0 + i]) : 0.0f;
            float v0b = qp0 ? __bfloat162float(qp0[k1 + i]) : 0.0f;
            float v1a = qp1 ? __bfloat162float(qp1[k0 + i]) : 0.0f;
            float v1b = qp1 ? __bfloat162float(qp1[k1 + i]) : 0.0f;
            q0_f[ks][i] = v0a;
            q0_f[ks][i + 4u] = v0b;
            q1_f[ks][i] = v1a;
            q1_f[ks][i + 4u] = v1b;
            q0_amax = fmaxf(q0_amax, fmaxf(fabsf(v0a), fabsf(v0b)));
            q1_amax = fmaxf(q1_amax, fmaxf(fabsf(v1a), fabsf(v1b)));
        }
    }
    q0_amax = fmaxf(q0_amax, __shfl_xor_sync(0xFFFFFFFFu, q0_amax, 1));
    q0_amax = fmaxf(q0_amax, __shfl_xor_sync(0xFFFFFFFFu, q0_amax, 2));
    q1_amax = fmaxf(q1_amax, __shfl_xor_sync(0xFFFFFFFFu, q1_amax, 1));
    q1_amax = fmaxf(q1_amax, __shfl_xor_sync(0xFFFFFFFFu, q1_amax, 2));

    float q0_sc = (q0_amax > 1e-12f) ? (q0_amax * (1.0f / 448.0f)) : 1.0f;
    float q1_sc = (q1_amax > 1e-12f) ? (q1_amax * (1.0f / 448.0f)) : 1.0f;
    float q0_inv = 1.0f / q0_sc;
    float q1_inv = 1.0f / q1_sc;
    float q0_scale_log2 = q0_sc * scale * LOG2E;
    float q1_scale_log2 = q1_sc * scale * LOG2E;

    uint32_t q_frag[K_STEPS_FP8][4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < K_STEPS_FP8; ++ks) {
        q_frag[ks][0] = pack_f32x4_to_fp8x4_u32(
            q0_f[ks][0] * q0_inv, q0_f[ks][1] * q0_inv, q0_f[ks][2] * q0_inv, q0_f[ks][3] * q0_inv
        );
        q_frag[ks][1] = pack_f32x4_to_fp8x4_u32(
            q1_f[ks][0] * q1_inv, q1_f[ks][1] * q1_inv, q1_f[ks][2] * q1_inv, q1_f[ks][3] * q1_inv
        );
        q_frag[ks][2] = pack_f32x4_to_fp8x4_u32(
            q0_f[ks][4] * q0_inv, q0_f[ks][5] * q0_inv, q0_f[ks][6] * q0_inv, q0_f[ks][7] * q0_inv
        );
        q_frag[ks][3] = pack_f32x4_to_fp8x4_u32(
            q1_f[ks][4] * q1_inv, q1_f[ks][5] * q1_inv, q1_f[ks][6] * q1_inv, q1_f[ks][7] * q1_inv
        );
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[N_BLOCKS_O][4];
    #pragma unroll
    for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
        o_acc[db][0] = 0.0f;
        o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f;
        o_acc[db][3] = 0.0f;
    }

    // 2-stage XOR-swizzled FP8 shared memory (16 KB total).
    __shared__ __align__(16) uint8_t s_k[2][BK][HEAD_DIM];
    __shared__ __align__(16) uint8_t s_v[2][HEAD_DIM][BK];

    uint32_t total_tiles = (kv_len + BK - 1u) / BK;
    uint32_t num_tiles = (cta_kv_limit + BK - 1u) / BK;
    uint64_t head_tile_base = static_cast<uint64_t>(kv_head) * total_tiles;

    uint32_t k_load_r = tid >> 3;         // 0..31
    uint32_t k_load_vc = tid & 7u;        // 0..7 (16-byte vectors)
    uint32_t k_load_phys = (k_load_vc ^ (k_load_r & 7u)) * 16u;
    uint32_t v_load_d = tid >> 1;         // 0..127
    uint32_t v_load_half = tid & 1u;      // 0..1 (16-byte halves)
    uint32_t v_load_phys = (v_load_half ^ ((v_load_d >> 2) & 1u)) * 16u;

    auto load_kv_tile = [&](uint32_t stage, uint32_t t_idx) {
        uint64_t tile_off = (head_tile_base + t_idx) * 4096ull;
        const uint8_t* k_src = k_fp8 + tile_off + static_cast<uint64_t>(k_load_r) * 128ull + k_load_vc * 16u;
        const uint8_t* v_src = v_fp8_t + tile_off + static_cast<uint64_t>(v_load_d) * 32ull + v_load_half * 16u;
        cp_async_cg_16(&s_k[stage][k_load_r][k_load_phys], k_src);
        cp_async_cg_16(&s_v[stage][v_load_d][v_load_phys], v_src);
    };

    if (num_tiles > 0u) {
        load_kv_tile(0u, 0u);
        cp_async_commit();
    }

    uint32_t warp_lim = (lim0 > lim1) ? lim0 : lim1;
    uint32_t shfl_lo = base_lane + (tid4 & 1u) * 2u;
    uint32_t shfl_hi = shfl_lo + 1u;
    uint32_t shfl_shift = (tid4 >> 1) * 16u;

    for (uint32_t tile = 0u; tile < num_tiles; ++tile) {
        uint32_t cur = tile & 1u;
        uint32_t nxt = cur ^ 1u;
        uint32_t k_base = tile * BK;
        bool has_next = (tile + 1u < num_tiles);

        if (has_next) {
            load_kv_tile(nxt, tile + 1u);
            cp_async_commit();
        }
        if (has_next) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (__any_sync(0xFFFFFFFFu, k_base < warp_lim)) {
            float k_sc = k_scales[head_tile_base + tile];
            float sc0 = q0_scale_log2 * k_sc;
            float sc1 = q1_scale_log2 * k_sc;

            // 1. S[16, 32] = sc * (Q_fp8[16, 128] @ K_fp8[32, 128]^T) via ldmatrix.x4 + mma.m16n8k32.
            float s_acc[4][4];
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                uint32_t nb0 = p * 2u;
                uint32_t nb1 = nb0 + 1u;
                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                uint32_t k_row = (nb0 + (m_id >> 1)) * 8u + sub_r;
                uint32_t row_swiz = k_row & 7u;
                #pragma unroll
                for (uint32_t ks = 0u; ks < K_STEPS_FP8; ++ks) {
                    uint32_t vec_col = ks * 2u + (m_id & 1u);
                    uint32_t phys_col = (vec_col ^ row_swiz) * 16u;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_k[cur][k_row][phys_col]);
                    mma_m16n8k32_e4m3(
                        s00, s01, s02, s03,
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0_0, b1_0
                    );
                    mma_m16n8k32_e4m3(
                        s10, s11, s12, s13,
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0_1, b1_1
                    );
                }
                uint32_t c0 = k_base + nb0 * 8u + tid4 * 2u;
                s_acc[nb0][0] = (c0 < lim0) ? (s00 * sc0) : -1e30f;
                s_acc[nb0][1] = (c0 + 1u < lim0) ? (s01 * sc0) : -1e30f;
                s_acc[nb0][2] = (c0 < lim1) ? (s02 * sc1) : -1e30f;
                s_acc[nb0][3] = (c0 + 1u < lim1) ? (s03 * sc1) : -1e30f;

                uint32_t c2 = k_base + nb1 * 8u + tid4 * 2u;
                s_acc[nb1][0] = (c2 < lim0) ? (s10 * sc0) : -1e30f;
                s_acc[nb1][1] = (c2 + 1u < lim0) ? (s11 * sc0) : -1e30f;
                s_acc[nb1][2] = (c2 < lim1) ? (s12 * sc1) : -1e30f;
                s_acc[nb1][3] = (c2 + 1u < lim1) ? (s13 * sc1) : -1e30f;
            }

            // 2. Online base-2 softmax -> P in [0, 1].
            float m0_tile = -1e30f;
            float m1_tile = -1e30f;
            #pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                m0_tile = fmaxf(m0_tile, fmaxf(s_acc[nb][0], s_acc[nb][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(s_acc[nb][2], s_acc[nb][3]));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            bool active0 = (m0_tile > -1e29f);
            float m0_new = active0 ? fmaxf(m0, m0_tile) : m0;
            float l0_tile = 0.0f;
            if (active0) {
                float alpha0 = (l0 > 0.0f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                l0 *= alpha0;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
                    o_acc[db][0] *= alpha0;
                    o_acc[db][1] *= alpha0;
                }
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    uint32_t c0 = k_base + nb * 8u + tid4 * 2u;
                    float p0 = (c0 < lim0) ? fast_exp2f(s_acc[nb][0] - m0_new) : 0.0f;
                    float p1 = (c0 + 1u < lim0) ? fast_exp2f(s_acc[nb][1] - m0_new) : 0.0f;
                    s_acc[nb][0] = p0;
                    s_acc[nb][1] = p1;
                    l0_tile += p0 + p1;
                }
            } else {
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    s_acc[nb][0] = 0.0f;
                    s_acc[nb][1] = 0.0f;
                }
            }
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
            l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
            if (active0) {
                l0 += l0_tile;
                m0 = m0_new;
            }

            bool active1 = (m1_tile > -1e29f);
            float m1_new = active1 ? fmaxf(m1, m1_tile) : m1;
            float l1_tile = 0.0f;
            if (active1) {
                float alpha1 = (l1 > 0.0f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                l1 *= alpha1;
                #pragma unroll
                for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
                    o_acc[db][2] *= alpha1;
                    o_acc[db][3] *= alpha1;
                }
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    uint32_t c0 = k_base + nb * 8u + tid4 * 2u;
                    float p2 = (c0 < lim1) ? fast_exp2f(s_acc[nb][2] - m1_new) : 0.0f;
                    float p3 = (c0 + 1u < lim1) ? fast_exp2f(s_acc[nb][3] - m1_new) : 0.0f;
                    s_acc[nb][2] = p2;
                    s_acc[nb][3] = p3;
                    l1_tile += p2 + p3;
                }
            } else {
                #pragma unroll
                for (uint32_t nb = 0u; nb < 4u; ++nb) {
                    s_acc[nb][2] = 0.0f;
                    s_acc[nb][3] = 0.0f;
                }
            }
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
            l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);
            if (active1) {
                l1 += l1_tile;
                m1 = m1_new;
            }

            // 3. Repack P[16, 32] * 448.0 into FP8 A-operand layout via 4-lane warp shuffles.
            uint32_t r0_01 = static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[0][0] * 448.0f, s_acc[0][1] * 448.0f))
                | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[1][0] * 448.0f, s_acc[1][1] * 448.0f)) << 16);
            uint32_t r1_01 = static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[0][2] * 448.0f, s_acc[0][3] * 448.0f))
                | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[1][2] * 448.0f, s_acc[1][3] * 448.0f)) << 16);
            uint32_t r0_23 = static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[2][0] * 448.0f, s_acc[2][1] * 448.0f))
                | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[3][0] * 448.0f, s_acc[3][1] * 448.0f)) << 16);
            uint32_t r1_23 = static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[2][2] * 448.0f, s_acc[2][3] * 448.0f))
                | (static_cast<uint32_t>(pack_f32x2_to_fp8x2_u16(s_acc[3][2] * 448.0f, s_acc[3][3] * 448.0f)) << 16);

            uint32_t pa0 = ((__shfl_sync(0xFFFFFFFFu, r0_01, shfl_lo) >> shfl_shift) & 0xFFFFu)
                | (((__shfl_sync(0xFFFFFFFFu, r0_01, shfl_hi) >> shfl_shift) & 0xFFFFu) << 16);
            uint32_t pa1 = ((__shfl_sync(0xFFFFFFFFu, r1_01, shfl_lo) >> shfl_shift) & 0xFFFFu)
                | (((__shfl_sync(0xFFFFFFFFu, r1_01, shfl_hi) >> shfl_shift) & 0xFFFFu) << 16);
            uint32_t pa2 = ((__shfl_sync(0xFFFFFFFFu, r0_23, shfl_lo) >> shfl_shift) & 0xFFFFu)
                | (((__shfl_sync(0xFFFFFFFFu, r0_23, shfl_hi) >> shfl_shift) & 0xFFFFu) << 16);
            uint32_t pa3 = ((__shfl_sync(0xFFFFFFFFu, r1_23, shfl_lo) >> shfl_shift) & 0xFFFFu)
                | (((__shfl_sync(0xFFFFFFFFu, r1_23, shfl_hi) >> shfl_shift) & 0xFFFFu) << 16);

            // 4. O[16, 128] += P_fp8[16, 32] @ V_fp8_t[128, 32]^T via ldmatrix.x4 + mma.m16n8k32.
            uint32_t v_half = m_id & 1u;
            #pragma unroll
            for (uint32_t db = 0u; db < N_BLOCKS_O; db += 2u) {
                uint32_t v_row = (db + (m_id >> 1)) * 8u + sub_r;
                uint32_t phys_col = (v_half ^ ((v_row >> 2) & 1u)) * 16u;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                ldmatrix_x4(vb0_0, vb1_0, vb0_1, vb1_1, &s_v[cur][v_row][phys_col]);
                mma_m16n8k32_e4m3(
                    o_acc[db][0], o_acc[db][1], o_acc[db][2], o_acc[db][3],
                    pa0, pa1, pa2, pa3,
                    vb0_0, vb1_0
                );
                mma_m16n8k32_e4m3(
                    o_acc[db + 1u][0], o_acc[db + 1u][1], o_acc[db + 1u][2], o_acc[db + 1u][3],
                    pa0, pa1, pa2, pa3,
                    vb0_1, vb1_1
                );
            }
        }
        __syncthreads();
    }

    const float* vh_amax = v_amax + static_cast<uint64_t>(kv_head) * HEAD_DIM;
    if (q_idx0 < q_len) {
        float inv_l = (l0 > 0.0f) ? (INV_448_SQ / l0) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx0) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
            uint32_t d0 = db * 8u + tid4 * 2u;
            op[d0]     = __float2bfloat16_rn(o_acc[db][0] * vh_amax[d0] * inv_l);
            op[d0 + 1] = __float2bfloat16_rn(o_acc[db][1] * vh_amax[d0 + 1] * inv_l);
        }
    }
    if (q_idx1 < q_len) {
        float inv_l = (l1 > 0.0f) ? (INV_448_SQ / l1) : 0.0f;
        __nv_bfloat16* op = out + static_cast<uint64_t>(q_idx1) * q_stride + q_head_off;
        #pragma unroll
        for (uint32_t db = 0u; db < N_BLOCKS_O; ++db) {
            uint32_t d0 = db * 8u + tid4 * 2u;
            op[d0]     = __float2bfloat16_rn(o_acc[db][2] * vh_amax[d0] * inv_l);
            op[d0 + 1] = __float2bfloat16_rn(o_acc[db][3] * vh_amax[d0 + 1] * inv_l);
        }
    }
}

#endif

// Deterministic Philox 4x32-10 + Box-Muller standard normal RNG on GPU.
__device__ __forceinline__ void philox4x32_round(
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t k0, uint32_t k1
) {
    uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
    uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
    uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    uint32_t lo0 = static_cast<uint32_t>(p0);
    uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

extern "C" __global__ void ion_philox_randn_f32(
    float* out,
    uint64_t n,
    uint64_t seed
) {
    uint64_t pair = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t i0 = pair * 2;
    if (i0 >= n) return;

    uint32_t c0 = static_cast<uint32_t>(pair);
    uint32_t c1 = static_cast<uint32_t>(pair >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    for (int r = 0; r < 10; ++r) {
        philox4x32_round(c0, c1, c2, c3, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }

    float u1 = (static_cast<float>(c0) + 1.0f) * (1.0f / 4294967297.0f);
    float u2 = (static_cast<float>(c1) + 0.5f) * (1.0f / 4294967296.0f);
    float mag = sqrtf(-2.0f * logf(u1));
    float theta = 6.2831853071795864769f * u2;
    out[i0] = mag * cosf(theta);
    if (i0 + 1 < n) {
        out[i0 + 1] = mag * sinf(theta);
    }
}

// Rectified-flow Euler update (`sample += dt * v_cond` or CFG blend when `v_uncond != null`).
extern "C" __global__ void ion_flow_euler_step_f32(
    float* sample,
    const float* v_cond,
    const float* v_uncond,
    float guidance_scale,
    float dt,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float vc = v_cond[idx];
    float v = v_uncond ? (v_uncond[idx] + guidance_scale * (vc - v_uncond[idx])) : vc;
    sample[idx] += dt * v;
}

extern "C" __global__ void ion_dit_euler_step(
    float* sample,
    const __nv_bfloat16* velocity,
    const __nv_bfloat16* uncond,
    float guidance,
    float dt,
    float* preview,
    float preview_dt,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(velocity[idx]);
    if (uncond) {
        float u = __bfloat162float(uncond[idx]);
        v = __fadd_rn(u, __fmul_rn(guidance, __fsub_rn(v, u)));
    }
    float x = sample[idx];
    if (preview) preview[idx] = __fadd_rn(x, __fmul_rn(preview_dt, v));
    sample[idx] = __fadd_rn(x, __fmul_rn(dt, v));
}

// Computes `out[i] = a[i] - b[i]` in BF16 (used for First-Block Residual Caching).
extern "C" __global__ void ion_sub_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16_rn(__bfloat162float(a[idx]) - __bfloat162float(b[idx]));
}

// Reduces `sum(|a[i] - b[i]|)` into `sums[0]` and `sum(|b[i]|)` into `sums[1]` (pre-zeroed F32[2]).
extern "C" __global__ void ion_l1_diff_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ sums,
    uint64_t n
) {
    __shared__ float s_diff[8];
    __shared__ float s_ref[8];
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float d_acc = 0.0f;
    float r_acc = 0.0f;

    bool vec2 = ((n & 1u) == 0u)
        && ((reinterpret_cast<uintptr_t>(a) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(b) & 3u) == 0u);
    if (vec2) {
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(b);
        uint64_t n2 = n >> 1;
        for (uint64_t i = tid; i < n2; i += stride) {
            float2 fa = __bfloat1622float2(a2[i]);
            float2 fb = __bfloat1622float2(b2[i]);
            d_acc += fabsf(fa.x - fb.x) + fabsf(fa.y - fb.y);
            r_acc += fabsf(fb.x) + fabsf(fb.y);
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            float fa = __bfloat162float(a[i]);
            float fb = __bfloat162float(b[i]);
            d_acc += fabsf(fa - fb);
            r_acc += fabsf(fb);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_acc += __shfl_down_sync(0xFFFFFFFFu, d_acc, off);
        r_acc += __shfl_down_sync(0xFFFFFFFFu, r_acc, off);
    }
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        s_diff[warp] = d_acc;
        s_ref[warp] = r_acc;
    }
    __syncthreads();
    if (warp == 0u) {
        float dv = (lane < (blockDim.x >> 5)) ? s_diff[lane] : 0.0f;
        float rv = (lane < (blockDim.x >> 5)) ? s_ref[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            dv += __shfl_down_sync(0xFFFFFFFFu, dv, off);
            rv += __shfl_down_sync(0xFFFFFFFFu, rv, off);
        }
        if (lane == 0u) {
            atomicAdd(&sums[0], dv);
            atomicAdd(&sums[1], rv);
        }
    }
}

// In-place row softmax on `x[rows, cols]` BF16 with pre-scale (used for Tensor-Core VAE mid-attention).
// Grid: (rows, 1, 1), blockDim: 256.
extern "C" __global__ void ion_softmax_rows_bf16(
    __nv_bfloat16* __restrict__ x,
    uint32_t rows,
    uint32_t cols,
    float scale
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    __nv_bfloat16* r = x + static_cast<uint64_t>(row) * cols;

    __shared__ float s_buf[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5;

    float mx = -1e30f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        mx = fmaxf(mx, __bfloat162float(r[c]) * scale);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    }
    if (lane == 0u) s_buf[warp] = mx;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_buf[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) s_buf[0] = v;
    }
    __syncthreads();
    float row_max = s_buf[0];

    float sum = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        sum += expf(__bfloat162float(r[c]) * scale - row_max);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0u) s_buf[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0u) s_buf[0] = v;
    }
    __syncthreads();
    float inv_sum = (s_buf[0] > 0.0f) ? (1.0f / s_buf[0]) : 0.0f;

    for (uint32_t c = tid; c < cols; c += 256u) {
        float p = expf(__bfloat162float(r[c]) * scale - row_max) * inv_sum;
        r[c] = __float2bfloat16_rn(p);
    }
}

// Elementwise SiLU `out[i] = silu(x[i])` in BF16 (`out` may alias `x`).
extern "C" __global__ void ion_silu_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16_rn(silu_f32(__bfloat162float(x[idx])));
}

// Concatenates `a[rows, cols_a]` and `b[rows, cols_b]` along columns into
// `out[rows, cols_a + cols_b]` in BF16 (used by FLUX.2 single-stream `to_out`).
extern "C" __global__ void ion_concat_cols_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows,
    uint32_t cols_a,
    uint32_t cols_b
) {
    uint32_t total_cols = cols_a + cols_b;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(rows) * total_cols;
    if (idx >= total) return;
    uint32_t r = static_cast<uint32_t>(idx / total_cols);
    uint32_t c = static_cast<uint32_t>(idx % total_cols);
    out[idx] = (c < cols_a)
        ? a[static_cast<uint64_t>(r) * cols_a + c]
        : b[static_cast<uint64_t>(r) * cols_b + (c - cols_a)];
}
