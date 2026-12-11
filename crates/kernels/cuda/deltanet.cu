// Gated DeltaNet kernels: causal depthwise conv1d + SiLU and gated delta recurrence (M0).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

// One thread per QKV channel processes all `tokens` steps in order, updating `conv_tail` in place.
extern "C" __global__ void ion_gdn_conv1d_silu(
    const __nv_bfloat16* qkv_in,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_tail,
    __nv_bfloat16* qkv_out,
    uint32_t tokens,
    uint32_t qkv_dim,
    uint32_t conv_k,
    uint8_t* snapshots,
    uint64_t snapshot_stride_bytes
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim || tokens == 0u) return;

    uint32_t tail_len = conv_k - 1;
    __nv_bfloat16* tail = conv_tail + static_cast<uint64_t>(c) * tail_len;
    const __nv_bfloat16* w = conv_w + static_cast<uint64_t>(c) * conv_k;

    if (conv_k == 4u && snapshots == nullptr) {
        const float w0 = __bfloat162float(w[0]);
        const float w1 = __bfloat162float(w[1]);
        const float w2 = __bfloat162float(w[2]);
        const float w3 = __bfloat162float(w[3]);

        __nv_bfloat16 t0 = tail[0];
        __nv_bfloat16 t1 = tail[1];
        __nv_bfloat16 t2 = tail[2];
        float f0 = __bfloat162float(t0);
        float f1 = __bfloat162float(t1);
        float f2 = __bfloat162float(t2);

        const uint64_t stride = qkv_dim;
        const __nv_bfloat16* in_p = qkv_in + c;
        __nv_bfloat16* out_p = qkv_out + c;

        uint32_t t = 0u;
        for (; t + 3u < tokens; t += 4u) {
            const __nv_bfloat16 x0 = in_p[0];
            const __nv_bfloat16 x1 = in_p[stride];
            const __nv_bfloat16 x2 = in_p[2u * stride];
            const __nv_bfloat16 x3 = in_p[3u * stride];
            const float fx0 = __bfloat162float(x0);
            const float fx1 = __bfloat162float(x1);
            const float fx2 = __bfloat162float(x2);
            const float fx3 = __bfloat162float(x3);
            out_p[0] = __float2bfloat16(silu_f32(((f0 * w0 + f1 * w1) + f2 * w2) + fx0 * w3));
            out_p[stride] = __float2bfloat16(silu_f32(((f1 * w0 + f2 * w1) + fx0 * w2) + fx1 * w3));
            out_p[2u * stride] = __float2bfloat16(silu_f32(((f2 * w0 + fx0 * w1) + fx1 * w2) + fx2 * w3));
            out_p[3u * stride] = __float2bfloat16(silu_f32(((fx0 * w0 + fx1 * w1) + fx2 * w2) + fx3 * w3));
            t0 = x1;
            t1 = x2;
            t2 = x3;
            f0 = fx1;
            f1 = fx2;
            f2 = fx3;
            in_p += 4u * stride;
            out_p += 4u * stride;
        }
        for (; t < tokens; ++t) {
            const __nv_bfloat16 x_bf = *in_p;
            const float fx = __bfloat162float(x_bf);
            *out_p = __float2bfloat16(silu_f32(((f0 * w0 + f1 * w1) + f2 * w2) + fx * w3));
            t0 = t1;
            t1 = t2;
            t2 = x_bf;
            f0 = f1;
            f1 = f2;
            f2 = fx;
            in_p += stride;
            out_p += stride;
        }
        tail[0] = t0;
        tail[1] = t1;
        tail[2] = t2;
        return;
    }

    for (uint32_t t = 0; t < tokens; ++t) {
        __nv_bfloat16 x_t = qkv_in[static_cast<uint64_t>(t) * qkv_dim + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < tail_len; ++j) {
            acc += __bfloat162float(tail[j]) * __bfloat162float(w[j]);
        }
        acc += __bfloat162float(x_t) * __bfloat162float(w[tail_len]);
        qkv_out[static_cast<uint64_t>(t) * qkv_dim + c] = __float2bfloat16(silu_f32(acc));

        for (uint32_t j = 0; j + 1 < tail_len; ++j) {
            tail[j] = tail[j + 1];
        }
        if (tail_len > 0) {
            tail[tail_len - 1] = x_t;
        }
        if (snapshots != nullptr) {
            auto* saved = reinterpret_cast<__nv_bfloat16*>(snapshots + t * snapshot_stride_bytes)
                + static_cast<uint64_t>(c) * tail_len;
            for (uint32_t j = 0; j < tail_len; ++j) saved[j] = tail[j];
        }
    }
}

extern "C" __global__ void ion_gdn_conv1d_silu_prefill(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_tail,
    __nv_bfloat16* __restrict__ qkv_out,
    uint32_t tokens,
    uint32_t qkv_dim
) {
    constexpr uint32_t tile = 16u;
    const uint32_t channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= qkv_dim) return;

    const uint32_t start = blockIdx.y * tile;
    const uint32_t count = min(tile, tokens - start);
    const uint64_t stride = qkv_dim;
    const auto* in = qkv_in + start * stride + channel;
    auto* out = qkv_out + start * stride + channel;
    auto* tail = conv_tail + 3ull * channel;
    const auto* weight = conv_w + 4ull * channel;
    const float w0 = __bfloat162float(weight[0]);
    const float w1 = __bfloat162float(weight[1]);
    const float w2 = __bfloat162float(weight[2]);
    const float w3 = __bfloat162float(weight[3]);
    float x0 = __bfloat162float(start == 0u ? tail[0] : in[-3ll * qkv_dim]);
    float x1 = __bfloat162float(start == 0u ? tail[1] : in[-2ll * qkv_dim]);
    float x2 = __bfloat162float(start == 0u ? tail[2] : in[-1ll * qkv_dim]);

    #pragma unroll 4
    for (uint32_t t = 0u; t < count; ++t) {
        const float x3 = __bfloat162float(in[t * stride]);
        out[t * stride] = __float2bfloat16(silu_f32(((x0 * w0 + x1 * w1) + x2 * w2) + x3 * w3));
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    if (start == 0u) {
        const auto* last = qkv_in + (tokens - 3u) * stride + channel;
        tail[0] = last[0];
        tail[1] = last[stride];
        tail[2] = last[2u * stride];
    }
}

// A speculative tail is the concatenation of the live prefix tail and this layer's
// retained projection rows. The final accepted length is still unknown here.
extern "C" __global__ void ion_gdn_conv_readonly(
    const __nv_bfloat16* raw, const __nv_bfloat16* weight, const __nv_bfloat16* tail,
    __nv_bfloat16* out, uint32_t rows, uint32_t channels, uint32_t kernel
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t history = kernel - 1;
    for (uint32_t t = 0; t < rows; ++t) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < kernel; ++j) {
            const uint32_t pos = t + j;
            const __nv_bfloat16 x = pos < history ? tail[c * history + pos]
                : raw[(pos - history) * channels + c];
            sum += __bfloat162float(x) * __bfloat162float(weight[c * kernel + j]);
        }
        out[t * channels + c] = __float2bfloat16(silu_f32(sum));
    }
}

// One block per V head; blockDim.x == head_dim (power of two or general <= 256).
// Shared memory layout: 4 * head_dim + blockDim.x floats.
extern "C" __global__ void ion_gdn_recurrence(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* z_raw,
    const __nv_bfloat16* ab_raw,
    const float* a_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    float* rec_state,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t qk_heads,
    uint32_t v_heads,
    uint32_t head_dim,
    float eps,
    uint32_t use_sigmoid_gate
) {
    uint32_t v_head = blockIdx.x;
    if (v_head >= v_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t v_per_qk = v_heads / qk_heads;
    uint32_t qk_head = v_head / v_per_qk;
    uint32_t qk_dim = qk_heads * head_dim;
    uint32_t v_dim = v_heads * head_dim;
    uint32_t qkv_dim = 2 * qk_dim + v_dim;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + head_dim;
    float* s_v = s_k + head_dim;
    float* s_o = s_v + head_dim;
    float* s_red = s_o + head_dim;

    float* state_head = rec_state + static_cast<uint64_t>(v_head) * head_dim * head_dim;
    float a_log_h = a_log[v_head];
    float dt_bias_h = dt_bias[v_head];
    float q_scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    for (uint32_t t = 0; t < tokens; ++t) {
        const __nv_bfloat16* step_qkv = qkv_conv + static_cast<uint64_t>(t) * qkv_dim;
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (tid < head_dim) {
            q_raw = __bfloat162float(step_qkv[qk_head * head_dim + tid]);
            k_raw = __bfloat162float(step_qkv[qk_dim + qk_head * head_dim + tid]);
            s_v[tid] = __bfloat162float(step_qkv[2 * qk_dim + v_head * head_dim + tid]);
        }

        // L2 norm for Q
        s_red[tid] = q_raw * q_raw;
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float q_inv = (1.0f / sqrtf(s_red[0] + eps)) * q_scale;
        __syncthreads();

        // L2 norm for K
        s_red[tid] = k_raw * k_raw;
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float k_inv = 1.0f / sqrtf(s_red[0] + eps);
        __syncthreads();

        if (tid < head_dim) {
            s_q[tid] = q_raw * q_inv;
            s_k[tid] = k_raw * k_inv;
        }
        __syncthreads();

        const __nv_bfloat16* ab = ab_raw + static_cast<uint64_t>(t) * (2 * v_heads);
        float a_raw = __bfloat162float(ab[v_head]);
        float b_raw = __bfloat162float(ab[v_heads + v_head]);
        float alpha = expf(-expf(a_log_h) * softplus_f32(a_raw + dt_bias_h));
        float beta = sigmoid_f32(b_raw);

        float o_bf16_f32 = 0.0f;
        if (tid < head_dim) {
            // Coalesced [k_dim (j), v_dim (tid)] layout: adjacent threads read/write
            // contiguous 128-byte cache lines on every iteration of j.
            float v_pred = 0.0f;
            #pragma unroll 4
            for (uint32_t j = 0; j < head_dim; ++j) {
                float s_val = state_head[static_cast<uint64_t>(j) * head_dim + tid];
                v_pred += (alpha * s_val) * s_k[j];
            }
            float delta = beta * (s_v[tid] - v_pred);
            float o_val = 0.0f;
            #pragma unroll 4
            for (uint32_t j = 0; j < head_dim; ++j) {
                uint64_t idx = static_cast<uint64_t>(j) * head_dim + tid;
                float s_new = alpha * state_head[idx] + delta * s_k[j];
                state_head[idx] = s_new;
                o_val += s_new * s_q[j];
            }
            o_bf16_f32 = __bfloat162float(__float2bfloat16(o_val));
            s_o[tid] = o_bf16_f32;
        }

        // Gated RMSNorm on o_t
        s_red[tid] = (tid < head_dim) ? (o_bf16_f32 * o_bf16_f32) : 0.0f;
        __syncthreads();
        for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float inv_rms = 1.0f / sqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
        __syncthreads();

        if (tid < head_dim) {
            uint64_t out_idx = static_cast<uint64_t>(t) * v_dim + v_head * head_dim + tid;
            float norm_val = __bfloat162float(
                __float2bfloat16(s_o[tid] * inv_rms * __bfloat162float(norm_w[tid]))
            );
            float z_val = __bfloat162float(z_raw[out_idx]);
            float gate_val = use_sigmoid_gate ? sigmoid_f32(z_val) : silu_f32(z_val);
            out[out_idx] = __float2bfloat16(norm_val * gate_val);
        }
        __syncthreads();
    }
}

// Chunked (C=16) register-resident 8-way split-V GDN prefill recurrence (`head_dim == 128`).
// Grid: (v_heads, 8, 1) -> 256 CTAs (4 CTAs/SM = single wave on RTX 5080); Block: (16, 8, 1).
// Eliminates 12x per-token barriers by computing S_before @ [K, Q] and the 16-token state
// update as parallel register-tiled matrix ops while resolving the 16x16 intra-chunk WY
// recurrence purely in shared memory (zero division by alpha, full IEEE FP32).
extern "C" __global__ void ion_gdn_recurrence_reg128(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ ab_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ rec_state,
    __nv_bfloat16* __restrict__ out,
    uint32_t tokens,
    uint32_t qk_heads,
    uint32_t v_heads,
    float eps
) {
    constexpr uint32_t dim = 128u;
    const uint32_t v_head = blockIdx.x;
    const uint32_t v_tile = blockIdx.y;
    if (v_head >= v_heads || v_tile >= 8u) return;

    const uint32_t v_sub = threadIdx.x;
    const uint32_t chunk = threadIdx.y;
    const uint32_t tid = chunk * 16u + v_sub;
    const uint32_t warp = tid >> 5;
    const uint32_t wlane = tid & 31u;
    const uint32_t v_col = v_tile * 16u + v_sub;
    const uint32_t row0 = chunk * 16u;

    const uint32_t qk_head = v_head / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * dim;
    const uint32_t v_dim = v_heads * dim;
    const uint32_t qkv_stride = 2u * qk_dim + v_dim;

    float* state_head = rec_state + static_cast<size_t>(v_head) * dim * dim;
    float col_s[16];
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        col_s[j] = state_head[static_cast<size_t>(row0 + j) * dim + v_col];
    }

    __shared__ float s_q[16][dim];
    __shared__ float s_k[16][dim];
    __shared__ float s_v[16][16];
    __shared__ float s_sk[16][16];
    __shared__ float s_sq[16][16];
    __shared__ float s_delta[16][16];
    __shared__ union {
        float part[8][8][16];
        struct {
            float kk[16][16];
            float kq[16][16];
        } gram;
    } u_smem;
    __shared__ float s_alpha[16];
    __shared__ float s_beta[16];
    __shared__ float s_p_full;

    const float a_log_h = a_log[v_head];
    const float dt_bias_h = dt_bias[v_head];

    for (uint32_t t0 = 0u; t0 < tokens; t0 += 16u) {
        const uint32_t len = min(16u, tokens - t0);

        // Stage 1: 4 warps cooperatively load & L2-normalize up to 16 tokens in parallel.
        for (uint32_t c = warp; c < len; c += 4u) {
            const __nv_bfloat16* step_qkv = qkv_conv + static_cast<size_t>(t0 + c) * qkv_stride;
            const __nv_bfloat16* q_src = step_qkv + qk_head * dim;
            const __nv_bfloat16* k_src = step_qkv + qk_dim + qk_head * dim;
            float qr[4], kr[4];
            float q2 = 0.0f, k2 = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t d = wlane + u * 32u;
                qr[u] = __bfloat162float(q_src[d]);
                kr[u] = __bfloat162float(k_src[d]);
                q2 = fmaf(qr[u], qr[u], q2);
                k2 = fmaf(kr[u], kr[u], k2);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q2 += __shfl_xor_sync(0xffffffffu, q2, off);
                k2 += __shfl_xor_sync(0xffffffffu, k2, off);
            }
            const float q_inv = rsqrtf(q2 + eps) * 0.08838834764831845f;
            const float k_inv = rsqrtf(k2 + eps);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t d = wlane + u * 32u;
                s_q[c][d] = qr[u] * q_inv;
                s_k[c][d] = kr[u] * k_inv;
            }
            if (wlane < 16u) {
                s_v[c][wlane] = __bfloat162float(
                    step_qkv[2u * qk_dim + v_head * dim + v_tile * 16u + wlane]
                );
            }
            if (wlane == 0u) {
                const __nv_bfloat16* ab = ab_raw + static_cast<size_t>(t0 + c) * (2u * v_heads);
                const float a_raw = __bfloat162float(ab[v_head]);
                const float b_raw = __bfloat162float(ab[v_heads + v_head]);
                s_alpha[c] = expf(-expf(a_log_h) * softplus_f32(a_raw + dt_bias_h));
                s_beta[c] = sigmoid_f32(b_raw);
            }
        }
        __syncthreads();

        // Stage 2: Parallel register-tiled S @ K and S @ Q across all tokens in chunk.
        float acc_k[16] = {};
        float acc_q[16] = {};
        if (len == 16u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const float sv = col_s[j];
                const uint32_t r = row0 + j;
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    acc_k[c] = fmaf(sv, s_k[c][r], acc_k[c]);
                    acc_q[c] = fmaf(sv, s_q[c][r], acc_q[c]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const float sv = col_s[j];
                const uint32_t r = row0 + j;
                for (uint32_t c = 0u; c < len; ++c) {
                    acc_k[c] = fmaf(sv, s_k[c][r], acc_k[c]);
                    acc_q[c] = fmaf(sv, s_q[c][r], acc_q[c]);
                }
            }
        }
        for (uint32_t b0 = 0u; b0 < len; b0 += 4u) {
            #pragma unroll
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const uint32_t c = b0 + dt;
                if (c < len) {
                    u_smem.part[chunk][dt][v_sub] = acc_k[c];
                    u_smem.part[chunk][4u + dt][v_sub] = acc_q[c];
                }
            }
            __syncthreads();
            const uint32_t c = b0 + (chunk & 3u);
            if (c < len) {
                const float s =
                    ((u_smem.part[0][chunk][v_sub] + u_smem.part[1][chunk][v_sub])
                   + (u_smem.part[2][chunk][v_sub] + u_smem.part[3][chunk][v_sub]))
                  + ((u_smem.part[4][chunk][v_sub] + u_smem.part[5][chunk][v_sub])
                   + (u_smem.part[6][chunk][v_sub] + u_smem.part[7][chunk][v_sub]));
                if (chunk < 4u) s_sk[c][v_sub] = s;
                else s_sq[c][v_sub] = s;
            }
            __syncthreads();
        }

        // Stage 3: Parallel lower-triangular 16x16 Gram matrices (k_a^T k_c, k_a^T q_c).
        for (uint32_t idx = warp; idx < len * len; idx += 4u) {
            const uint32_t c = idx / len;
            const uint32_t a = idx - c * len;
            if (a > c) continue;
            float dkk = 0.0f, dkq = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t d = wlane + u * 32u;
                const float ka = s_k[a][d];
                dkk = fmaf(ka, s_k[c][d], dkk);
                dkq = fmaf(ka, s_q[c][d], dkq);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dkk += __shfl_xor_sync(0xffffffffu, dkk, off);
                dkq += __shfl_xor_sync(0xffffffffu, dkq, off);
            }
            if (wlane == 0u) {
                u_smem.gram.kk[a][c] = dkk;
                u_smem.gram.kq[a][c] = dkq;
            }
        }
        __syncthreads();

        // Stage 4: Intra-chunk scalar-vector WY recurrence (zero division, 1 half-warp).
        if (chunk == 0u) {
            for (uint32_t c = 0u; c < len; ++c) {
                float p = s_alpha[c];
                float v_pred = 0.0f;
                for (int a = static_cast<int>(c) - 1; a >= 0; --a) {
                    v_pred = fmaf(p * u_smem.gram.kk[a][c], s_delta[a][v_sub], v_pred);
                    p *= s_alpha[a];
                }
                v_pred = fmaf(p, s_sk[c][v_sub], v_pred);
                const float delta = s_beta[c] * (s_v[c][v_sub] - v_pred);
                s_delta[c][v_sub] = delta;

                float po = 1.0f;
                float o_val = 0.0f;
                for (int a = static_cast<int>(c); a >= 0; --a) {
                    o_val = fmaf(po * u_smem.gram.kq[a][c], s_delta[a][v_sub], o_val);
                    po *= s_alpha[a];
                }
                o_val = fmaf(po, s_sq[c][v_sub], o_val);
                out[static_cast<size_t>(t0 + c) * v_dim + v_head * dim + v_col] =
                    __float2bfloat16(o_val);
            }
            float p_tail = 1.0f;
            for (int c = static_cast<int>(len) - 1; c >= 0; --c) {
                s_delta[c][v_sub] *= p_tail;
                p_tail *= s_alpha[c];
            }
            if (v_sub == 0u) s_p_full = p_tail;
        }
        __syncthreads();

        // Stage 5: Single chunk-level parallel outer-product state update across all 128 threads.
        const float p_full = s_p_full;
        if (len == 16u) {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                float upd = 0.0f;
                const uint32_t r = row0 + j;
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    upd = fmaf(s_delta[c][v_sub], s_k[c][r], upd);
                }
                col_s[j] = fmaf(p_full, col_s[j], upd);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                float upd = 0.0f;
                const uint32_t r = row0 + j;
                for (uint32_t c = 0u; c < len; ++c) {
                    upd = fmaf(s_delta[c][v_sub], s_k[c][r], upd);
                }
                col_s[j] = fmaf(p_full, col_s[j], upd);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        state_head[static_cast<size_t>(row0 + j) * dim + v_col] = col_s[j];
    }
}

// In-place head RMSNorm + SiLU/Sigmoid output gate for split-V GDN (`head_dim == 128`).
// Grid: (tokens, v_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void ion_gdn_rms_gate128(
    const __nv_bfloat16* __restrict__ z_raw,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t tokens,
    uint32_t v_heads,
    float eps,
    uint32_t use_sigmoid_gate
) {
    const uint32_t t = blockIdx.x;
    const uint32_t v_head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (t >= tokens || v_head >= v_heads) return;

    const size_t idx = (static_cast<size_t>(t) * v_heads + v_head) * 128u + tid;
    const float o_f = __bfloat162float(out[idx]);
    float o2 = o_f * o_f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        o2 += __shfl_xor_sync(0xffffffffu, o2, off);
    }
    __shared__ float s_red[4];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = o2;
    __syncthreads();

    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float inv_rms = rsqrtf(tot * (1.0f / 128.0f) + eps);
    const float norm_val =
        __bfloat162float(__float2bfloat16(o_f * inv_rms * __bfloat162float(norm_w[tid])));
    const float z_val = __bfloat162float(z_raw[idx]);
    const float gate_val = use_sigmoid_gate ? sigmoid_f32(z_val) : silu_f32(z_val);
    out[idx] = __float2bfloat16(norm_val * gate_val);
}

// One CTA owns a V head and one lane owns a complete column of [K,V] state.
// Verify and decode use the same reduction tree, delta update and BF16 rounding.
template <unsigned FixedDim, bool Verify, bool Replay = false>
__device__ __forceinline__ void decode_position(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* z_raw,
    const __nv_bfloat16* ab_raw,
    const float* a_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    float* rec_state,
    __nv_bfloat16* out,
    uint32_t qk_heads,
    uint32_t v_heads,
    uint32_t dynamic_dim,
    float eps,
    uint32_t use_sigmoid_gate,
    float* column, float* snapshot, bool final_position
) {
    const uint32_t head_dim = FixedDim ? FixedDim : dynamic_dim;
    uint32_t v_head = blockIdx.x;
    if (v_head >= v_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t v_per_qk = v_heads / qk_heads;
    uint32_t qk_head = v_head / v_per_qk;
    uint32_t qk_dim = qk_heads * head_dim;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = s_q + head_dim;
    float* s_v = s_k + head_dim;
    float* s_red = s_v + head_dim;

    float q_raw = 0.0f;
    float k_raw = 0.0f;
    if (tid < head_dim) {
        q_raw = __bfloat162float(qkv_conv[qk_head * head_dim + tid]);
        k_raw = __bfloat162float(qkv_conv[qk_dim + qk_head * head_dim + tid]);
        s_v[tid] = __bfloat162float(qkv_conv[2 * qk_dim + v_head * head_dim + tid]);
    }

    s_red[tid] = q_raw * q_raw;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float q_inv = (1.0f / sqrtf(s_red[0] + eps)) * (1.0f / sqrtf(static_cast<float>(head_dim)));
    __syncthreads();

    s_red[tid] = k_raw * k_raw;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float k_inv = 1.0f / sqrtf(s_red[0] + eps);
    __syncthreads();

    if (tid < head_dim) {
        s_q[tid] = q_raw * q_inv;
        s_k[tid] = k_raw * k_inv;
    }
    __syncthreads();

    float a_raw = __bfloat162float(ab_raw[v_head]);
    float b_raw = __bfloat162float(ab_raw[v_heads + v_head]);
    float alpha = expf(-expf(a_log[v_head]) * softplus_f32(a_raw + dt_bias[v_head]));
    float beta = sigmoid_f32(b_raw);

    float* state_head = rec_state + static_cast<uint64_t>(v_head) * head_dim * head_dim;
    float o_bf16_f32 = 0.0f;
    if (tid < head_dim) {
        constexpr int unroll_factor = FixedDim ? FixedDim : 4;
        float v_pred = 0.0f;
        #pragma unroll unroll_factor
        for (uint32_t j = 0; j < head_dim; ++j) {
            const float old = FixedDim ? column[j] : state_head[j * head_dim + tid];
            v_pred = fmaf(__fmul_rn(alpha, old), s_k[j], v_pred);
        }
        float delta = beta * (s_v[tid] - v_pred);
        if constexpr (Replay) {
            snapshot[tid] = s_k[tid];
            snapshot[head_dim + tid] = delta;
            if (tid == 0) snapshot[2 * head_dim] = alpha;
        }
        float o_val = 0.0f;
        #pragma unroll unroll_factor
        for (uint32_t j = 0; j < head_dim; ++j) {
            const uint32_t idx = j * head_dim + tid;
            const float old = FixedDim ? column[j] : state_head[idx];
            // Preserve the decode kernel's FP32 contraction order when the
            // compiler can also reuse alpha * old from the prediction.
            const float s_new = fmaf(alpha, old, __fmul_rn(delta, s_k[j]));
            if constexpr (Verify && !Replay) snapshot[idx] = s_new;
            if constexpr (FixedDim) column[j] = s_new;
            if constexpr (!Replay) {
                if (!FixedDim || final_position) state_head[idx] = s_new;
            }
            o_val = fmaf(s_new, s_q[j], o_val);
        }
        o_bf16_f32 = __bfloat162float(__float2bfloat16(o_val));
    }

    s_red[tid] = (tid < head_dim) ? (o_bf16_f32 * o_bf16_f32) : 0.0f;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
    __syncthreads();

    if (tid < head_dim) {
        uint64_t out_idx = static_cast<uint64_t>(v_head) * head_dim + tid;
        float norm_val = __bfloat162float(
            __float2bfloat16(o_bf16_f32 * inv_rms * __bfloat162float(norm_w[tid]))
        );
        float z_val = __bfloat162float(z_raw[out_idx]);
        float gate_val = use_sigmoid_gate ? sigmoid_f32(z_val) : silu_f32(z_val);
        out[out_idx] = __float2bfloat16(norm_val * gate_val);
    }
}

extern "C" __global__ void ion_gdn_decode_step(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* z_raw,
    const __nv_bfloat16* ab_raw,
    const float* a_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    float* rec_state,
    __nv_bfloat16* out,
    uint32_t qk_heads,
    uint32_t v_heads,
    uint32_t head_dim,
    float eps,
    uint32_t use_sigmoid_gate
) {
    decode_position<0, false>(qkv_conv, z_raw, ab_raw, a_log, dt_bias, norm_w, rec_state, out,
                              qk_heads, v_heads, head_dim, eps, use_sigmoid_gate,
                              nullptr, nullptr, true);
}

template <unsigned FixedDim, bool Replay = false>
__device__ __forceinline__ void verify_positions(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* z_raw, const __nv_bfloat16* ab_raw,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    float* rec_state, __nv_bfloat16* out, uint32_t tokens, uint32_t qk_heads,
    uint32_t v_heads, uint32_t dynamic_dim, float eps, uint32_t use_sigmoid_gate,
    uint8_t* snapshots, uint64_t snapshot_stride_bytes
) {
    const uint32_t dim = FixedDim ? FixedDim : dynamic_dim;
    const size_t head_offset = static_cast<size_t>(blockIdx.x) * dim * dim;
    // For Qwen4's 128-dimensional heads, retain the evolving FP32 column in
    // registers across positions. The dynamic path also supports smaller models.
    float column[FixedDim ? FixedDim : 1];
    if constexpr (FixedDim) {
        #pragma unroll
        for (uint32_t j = 0; j < FixedDim; ++j)
            column[j] = rec_state[head_offset + j * FixedDim + threadIdx.x];
    }
    for (uint32_t t = 0; t < tokens; ++t) {
        const size_t save_offset = Replay ? blockIdx.x * (2 * dim + 1) : head_offset;
        float* saved = reinterpret_cast<float*>(snapshots + t * snapshot_stride_bytes) + save_offset;
        decode_position<FixedDim, true, Replay>(
            qkv_conv + static_cast<size_t>(t) * (2 * qk_heads + v_heads) * dim,
            z_raw + static_cast<size_t>(t) * v_heads * dim,
            ab_raw + static_cast<size_t>(t) * 2 * v_heads, a_log, dt_bias, norm_w, rec_state,
            out + static_cast<size_t>(t) * v_heads * dim, qk_heads, v_heads, dim, eps,
            use_sigmoid_gate, column, saved, t + 1 == tokens);
        __syncthreads();
    }
}

extern "C" __global__ void ion_gdn_verify(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* z_raw, const __nv_bfloat16* ab_raw,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    float* rec_state, __nv_bfloat16* out, uint32_t tokens, uint32_t qk_heads,
    uint32_t v_heads, uint32_t head_dim, float eps, uint32_t use_sigmoid_gate,
    uint8_t* snapshots, uint64_t snapshot_stride_bytes
) {
    if (head_dim == 128) {
        verify_positions<128>(qkv_conv, z_raw, ab_raw, a_log, dt_bias, norm_w, rec_state, out,
                              tokens, qk_heads, v_heads, head_dim, eps, use_sigmoid_gate,
                              snapshots, snapshot_stride_bytes);
    } else {
        verify_positions<0>(qkv_conv, z_raw, ab_raw, a_log, dt_bias, norm_w, rec_state, out,
                            tokens, qk_heads, v_heads, head_dim, eps, use_sigmoid_gate,
                            snapshots, snapshot_stride_bytes);
    }
}


// 4x-parallel read-only GDN verification for 128-dim heads (`block = [128, 4, 1]`).
// Splitting each 128-row state column across 4 threads (`col_s[32]` vs `column[128]`)
// drops register pressure from 255 to ~60 regs/thread and increases state MLP and
// inner-product parallelism 4x while recording the exact same FP32 replay updates.
extern "C" __global__ void ion_gdn_verify_readonly128(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* z_raw, const __nv_bfloat16* ab_raw,
    const float* a_log, const float* dt_bias, const __nv_bfloat16* norm_w,
    float* rec_state, __nv_bfloat16* out, uint32_t tokens, uint32_t qk_heads,
    uint32_t v_heads, uint32_t /*dim*/, float eps, uint32_t sigmoid_gate,
    uint8_t* updates, uint64_t update_stride
) {
    constexpr uint32_t dim = 128u;
    const uint32_t v_head = blockIdx.x;
    if (v_head >= v_heads) return;

    const uint32_t col = threadIdx.x;
    const uint32_t chunk = threadIdx.y;
    const uint32_t row0 = chunk * 32u;
    const uint32_t qk_head = v_head / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * dim;
    const uint32_t qkv_stride = (2u * qk_heads + v_heads) * dim;

    const size_t head_offset = static_cast<size_t>(v_head) * dim * dim;
    float col_s[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        col_s[j] = rec_state[head_offset + static_cast<size_t>(row0 + j) * dim + col];
    }

    __shared__ float s_q[dim];
    __shared__ float s_k[dim];
    __shared__ float s_v[dim];
    __shared__ float s_part[4][dim];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red_o[4];
    __shared__ float s_alpha;
    __shared__ float s_beta;

    const float a_log_h = a_log[v_head];
    const float dt_bias_h = dt_bias[v_head];
    const float norm_w_c = (chunk == 0u) ? __bfloat162float(norm_w[col]) : 0.0f;

    for (uint32_t t = 0u; t < tokens; ++t) {
        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (chunk == 0u) {
            q_raw = __bfloat162float(qkv_t[qk_head * dim + col]);
            k_raw = __bfloat162float(qkv_t[qk_dim + qk_head * dim + col]);
            s_v[col] = __bfloat162float(qkv_t[2u * qk_dim + v_head * dim + col]);
            float q2 = q_raw * q_raw;
            float k2 = k_raw * k_raw;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q2 += __shfl_xor_sync(0xffffffffu, q2, off);
                k2 += __shfl_xor_sync(0xffffffffu, k2, off);
            }
            if ((col & 31u) == 0u) {
                s_red_q[col >> 5] = q2;
                s_red_k[col >> 5] = k2;
            }
            if (col == 0u) {
                const __nv_bfloat16* ab_t = ab_raw + static_cast<size_t>(t) * 2u * v_heads;
                float a_raw = __bfloat162float(ab_t[v_head]);
                float b_raw = __bfloat162float(ab_t[v_heads + v_head]);
                s_alpha = expf(-expf(a_log_h) * softplus_f32(a_raw + dt_bias_h));
                s_beta = sigmoid_f32(b_raw);
            }
        }
        __syncthreads();

        if (chunk == 0u) {
            float q_tot = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
            float k_tot = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
            float q_inv = (1.0f / sqrtf(q_tot + eps)) * 0.08838834764831845f;
            float k_inv = 1.0f / sqrtf(k_tot + eps);
            s_q[col] = q_raw * q_inv;
            s_k[col] = k_raw * k_inv;
        }
        __syncthreads();

        const float alpha = s_alpha;
        const float beta = s_beta;
        float vp = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            vp = fmaf(__fmul_rn(alpha, col_s[j]), s_k[row0 + j], vp);
        }
        s_part[chunk][col] = vp;
        __syncthreads();

        const float v_pred =
            (s_part[0][col] + s_part[1][col]) + (s_part[2][col] + s_part[3][col]);
        const float delta = beta * (s_v[col] - v_pred);

        if (chunk == 0u) {
            float* saved = reinterpret_cast<float*>(updates + static_cast<size_t>(t) * update_stride)
                + static_cast<size_t>(v_head) * (2u * dim + 1u);
            saved[col] = s_k[col];
            saved[dim + col] = delta;
            if (col == 0u) saved[2u * dim] = alpha;
        }

        float ov = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float s_new = fmaf(alpha, col_s[j], __fmul_rn(delta, s_k[row0 + j]));
            col_s[j] = s_new;
            ov = fmaf(s_new, s_q[row0 + j], ov);
        }
        s_part[chunk][col] = ov;
        __syncthreads();

        float o_bf16_f32 = 0.0f;
        if (chunk == 0u) {
            float o_val =
                (s_part[0][col] + s_part[1][col]) + (s_part[2][col] + s_part[3][col]);
            o_bf16_f32 = __bfloat162float(__float2bfloat16(o_val));
            float o2 = o_bf16_f32 * o_bf16_f32;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                o2 += __shfl_xor_sync(0xffffffffu, o2, off);
            }
            if ((col & 31u) == 0u) s_red_o[col >> 5] = o2;
        }
        __syncthreads();

        if (chunk == 0u) {
            float o_tot = (s_red_o[0] + s_red_o[1]) + (s_red_o[2] + s_red_o[3]);
            float inv_rms = rsqrtf(o_tot * (1.0f / 128.0f) + eps);
            uint64_t out_idx = static_cast<uint64_t>(t) * v_heads * dim + v_head * dim + col;
            float norm_val = __bfloat162float(__float2bfloat16(o_bf16_f32 * inv_rms * norm_w_c));
            float z_val = __bfloat162float(z_raw[out_idx]);
            float gate_val = sigmoid_gate ? sigmoid_f32(z_val) : silu_f32(z_val);
            out[out_idx] = __float2bfloat16(norm_val * gate_val);
        }
        __syncthreads();
    }
}

// Replay the exact FP32 update factors observed by read-only verification. Each
// thread updates four consecutive value cells (`float4`, 16-byte coalesced) so
// state read/write bandwidth approaches peak DRAM throughput.
static __device__ __forceinline__ void commit_gdn_layer(float* state, __nv_bfloat16* tail,
    const float* updates, const __nv_bfloat16* raw, uint32_t rows, uint32_t heads,
    uint32_t channels, uint32_t kernel) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < heads * 128u * 32u) {
        const uint32_t head = i >> 12;
        const uint32_t key = (i >> 5) & 127u;
        const uint32_t val4 = (i & 31u) << 2;
        float4* state4 = reinterpret_cast<float4*>(state);
        float4 cell = state4[i];
        for (uint32_t t = 0u; t < rows; ++t) {
            const float* record = updates + (t * heads + head) * 257u;
            const float alpha = __ldg(&record[256]);
            const float kv = __ldg(&record[key]);
            cell.x = fmaf(alpha, cell.x, __fmul_rn(__ldg(&record[128u + val4 + 0u]), kv));
            cell.y = fmaf(alpha, cell.y, __fmul_rn(__ldg(&record[128u + val4 + 1u]), kv));
            cell.z = fmaf(alpha, cell.z, __fmul_rn(__ldg(&record[128u + val4 + 2u]), kv));
            cell.w = fmaf(alpha, cell.w, __fmul_rn(__ldg(&record[128u + val4 + 3u]), kv));
        }
        state4[i] = cell;
    }
    if (i < channels) {
        const uint32_t history = kernel - 1u;
        __nv_bfloat16* dst = tail + i * history;
        for (uint32_t j = 0u; j < history; ++j) {
            const uint32_t pos = rows + j;
            dst[j] = pos < history ? dst[pos] : raw[(pos - history) * channels + i];
        }
    }
}

extern "C" __global__ void ion_gdn_commit128(float* state, __nv_bfloat16* tail,
    const float* updates, const __nv_bfloat16* raw, uint32_t rows, uint32_t heads,
    uint32_t channels, uint32_t kernel) {
    commit_gdn_layer(state, tail, updates, raw, rows, heads, channels, kernel);
}

struct GdnCommitLayer {
    float* state;
    __nv_bfloat16* tail;
    const float* updates;
    const __nv_bfloat16* raw;
    uint32_t heads, channels, kernel, reserved;
};
static_assert(sizeof(GdnCommitLayer) == 48);
struct GdnCommitBatch { GdnCommitLayer layers[32]; };

extern "C" __global__ void ion_gdn_commit_layers(const __grid_constant__ GdnCommitBatch batch,
                                                 uint32_t rows) {
    const GdnCommitLayer& layer = batch.layers[blockIdx.y];
    commit_gdn_layer(layer.state, layer.tail, layer.updates, layer.raw, rows,
                     layer.heads, layer.channels, layer.kernel);
}

// Read-only tree causal conv1d + SiLU (`M <= 16`, `kernel <= 4`).
// `conv_anc[t * 3 + j]` gives the source node index >= 0 or negative offset into `tail`.
// Broadcasts `conv_anc[48]` via shared memory and keeps conv weights + tail history in
// registers (zero local-memory spills) across 128 CTAs filling all 84 SMs.
extern "C" __global__ void ion_gdn_conv_readonly_tree(
    const __nv_bfloat16* __restrict__ raw,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ tail,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ conv_anc,
    uint32_t rows,
    uint32_t channels,
    uint32_t kernel
) {
    __shared__ int32_t s_anc[48];
    __shared__ __nv_bfloat16 s_raw[16][64];
    const uint32_t tx = threadIdx.x;
    const uint32_t c = blockIdx.x * blockDim.x + tx;
    if (rows <= 16u && kernel == 4u && blockDim.x == 64u) {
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
            out[static_cast<uint64_t>(t) * channels + c] = __float2bfloat16(silu_f32(sum));
        }
        return;
    }
    if (c >= channels) return;
    const uint32_t history = kernel - 1u;
    for (uint32_t t = 0u; t < rows; ++t) {
        float sum = 0.0f;
        for (uint32_t j = 0u; j < history; ++j) {
            const int32_t src = conv_anc[t * 3u + j];
            const __nv_bfloat16 x = src < 0
                ? tail[c * history + static_cast<uint32_t>(static_cast<int32_t>(history) + src)]
                : raw[static_cast<uint64_t>(src) * channels + c];
            sum += __bfloat162float(x) * __bfloat162float(weight[c * kernel + j]);
        }
        sum += __bfloat162float(raw[static_cast<uint64_t>(t) * channels + c])
            * __bfloat162float(weight[c * kernel + history]);
        out[static_cast<uint64_t>(t) * channels + c] = __float2bfloat16(silu_f32(sum));
    }
}

// Immutable-state zero-checkpoint GDN tree verification (`head_dim == 128`, `M <= 16`).
// Grid: (v_heads, 8, 1) -> 256 CTAs (4 CTAs/SM = 1 wave on RTX 5080); Block: (16, 8, 1).
// Reads `rec_state` ONCE into an immutable matmul `S_init @ [K_0..M-1, Q_0..M-1]` (zero
// global checkpoint writes/reloads regardless of tree branching!), then resolves the exact
// ancestor-path recurrence purely in shared memory and emits `updates` for tree commit.
extern "C" __global__ __launch_bounds__(256, 3) void ion_gdn_verify_readonly128_tree(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ ab_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ rec_state,
    __nv_bfloat16* __restrict__ out,
    uint32_t tokens,
    uint32_t qk_heads,
    uint32_t v_heads,
    float eps,
    uint8_t* __restrict__ updates,
    uint64_t update_stride,
    const int32_t* __restrict__ gdn_parent
) {
    constexpr uint32_t dim = 128u;
    const uint32_t v_head = blockIdx.x;
    const uint32_t v_tile = blockIdx.y;
    if (v_head >= v_heads || v_tile >= 4u || tokens == 0u || tokens > 16u) return;

    const uint32_t v_sub = threadIdx.x;
    const uint32_t chunk = threadIdx.y & 7u;
    const uint32_t tid = threadIdx.y * 16u + v_sub;
    const uint32_t warp = tid >> 5;
    const uint32_t wlane = tid & 31u;
    const uint32_t v_local = (threadIdx.y >> 3u) * 16u + v_sub;
    const uint32_t v_col = v_tile * 32u + v_local;
    const uint32_t row0 = chunk * 16u;
    const uint32_t qk_head = v_head / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * dim;
    const uint32_t qkv_stride = (2u * qk_heads + v_heads) * dim;

    const size_t head_offset = static_cast<size_t>(v_head) * dim * dim;

    __shared__ float s_q[16][dim];
    __shared__ float s_k[16][dim];
    __shared__ float s_v[16][32];
    __shared__ float s_sk[16][32];
    __shared__ float s_sq[16][32];
    __shared__ float s_delta[16][32];
    __shared__ union {
        float part[4][16][32];
        struct {
            float kk[16][16];
            float kq[16][16];
        } gram;
    } u_smem;
    __shared__ float s_alpha[16];
    __shared__ float s_beta[16];
    __shared__ int32_t s_par[16];

    const float a_log_h = __ldg(&a_log[v_head]);
    const float dt_bias_h = __ldg(&dt_bias[v_head]);

    for (uint32_t t = warp; t < tokens; t += 8u) {
        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        const __nv_bfloat16* q_src = qkv_t + qk_head * dim;
        const __nv_bfloat16* k_src = qkv_t + qk_dim + qk_head * dim;
        float qr[4], kr[4];
        float q2 = 0.0f, k2 = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t d = wlane + u * 32u;
            qr[u] = __bfloat162float(__ldg(&q_src[d]));
            kr[u] = __bfloat162float(__ldg(&k_src[d]));
            q2 = fmaf(qr[u], qr[u], q2);
            k2 = fmaf(kr[u], kr[u], k2);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        const float q_inv = rsqrtf(q2 + eps) * 0.08838834764831845f;
        const float k_inv = rsqrtf(k2 + eps);
        float* saved = (v_tile == 0u)
            ? (reinterpret_cast<float*>(updates + static_cast<size_t>(t) * update_stride)
               + static_cast<size_t>(v_head) * (2u * dim + 1u))
            : nullptr;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t d = wlane + u * 32u;
            const float kn = kr[u] * k_inv;
            s_q[t][d] = qr[u] * q_inv;
            s_k[t][d] = kn;
            if (saved) saved[d] = kn;
        }
        s_v[t][wlane] = __bfloat162float(
            __ldg(&qkv_t[2u * qk_dim + v_head * dim + v_tile * 32u + wlane])
        );
        if (wlane == 0u) {
            const __nv_bfloat16* ab_t = ab_raw + static_cast<size_t>(t) * 2u * v_heads;
            const float a_raw = __bfloat162float(__ldg(&ab_t[v_head]));
            const float b_raw = __bfloat162float(__ldg(&ab_t[v_heads + v_head]));
            const float alpha = expf(-expf(a_log_h) * softplus_f32(a_raw + dt_bias_h));
            s_alpha[t] = alpha;
            s_beta[t] = sigmoid_f32(b_raw);
            s_par[t] = __ldg(&gdn_parent[t]);
            if (saved) saved[2u * dim] = alpha;
        }
    }
    __syncthreads();

    float acc_k[16] = {};
    float acc_q[16] = {};
    const float* state_col = rec_state + head_offset + static_cast<size_t>(row0) * dim + v_col;
    if (tokens == 16u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float sv = __ldg(state_col + static_cast<size_t>(j) * dim);
            const uint32_t r = row0 + j;
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                acc_k[t] = fmaf(sv, s_k[t][r], acc_k[t]);
                acc_q[t] = fmaf(sv, s_q[t][r], acc_q[t]);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float sv = __ldg(state_col + static_cast<size_t>(j) * dim);
            const uint32_t r = row0 + j;
            for (uint32_t t = 0u; t < tokens; ++t) {
                acc_k[t] = fmaf(sv, s_k[t][r], acc_k[t]);
                acc_q[t] = fmaf(sv, s_q[t][r], acc_q[t]);
            }
        }
    }
    if (tokens == 16u) {
        #pragma unroll
        for (uint32_t t = 0u; t < 16u; ++t) {
            const float pk = acc_k[t] + __shfl_xor_sync(0xffffffffu, acc_k[t], 16);
            if ((chunk & 1u) == 0u) u_smem.part[warp & 3u][t][v_local] = pk;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t t = chunk + step * 8u;
            s_sk[t][v_local] =
                (u_smem.part[0][t][v_local] + u_smem.part[1][t][v_local])
              + (u_smem.part[2][t][v_local] + u_smem.part[3][t][v_local]);
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t t = 0u; t < 16u; ++t) {
            const float pq = acc_q[t] + __shfl_xor_sync(0xffffffffu, acc_q[t], 16);
            if ((chunk & 1u) == 0u) u_smem.part[warp & 3u][t][v_local] = pq;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t t = chunk + step * 8u;
            s_sq[t][v_local] =
                (u_smem.part[0][t][v_local] + u_smem.part[1][t][v_local])
              + (u_smem.part[2][t][v_local] + u_smem.part[3][t][v_local]);
        }
        __syncthreads();
    } else {
        for (uint32_t t = 0u; t < tokens; ++t) {
            const float pk = acc_k[t] + __shfl_xor_sync(0xffffffffu, acc_k[t], 16);
            if ((chunk & 1u) == 0u) u_smem.part[warp & 3u][t][v_local] = pk;
        }
        __syncthreads();
        for (uint32_t t = chunk; t < tokens; t += 8u) {
            s_sk[t][v_local] =
                (u_smem.part[0][t][v_local] + u_smem.part[1][t][v_local])
              + (u_smem.part[2][t][v_local] + u_smem.part[3][t][v_local]);
        }
        __syncthreads();
        for (uint32_t t = 0u; t < tokens; ++t) {
            const float pq = acc_q[t] + __shfl_xor_sync(0xffffffffu, acc_q[t], 16);
            if ((chunk & 1u) == 0u) u_smem.part[warp & 3u][t][v_local] = pq;
        }
        __syncthreads();
        for (uint32_t t = chunk; t < tokens; t += 8u) {
            s_sq[t][v_local] =
                (u_smem.part[0][t][v_local] + u_smem.part[1][t][v_local])
              + (u_smem.part[2][t][v_local] + u_smem.part[3][t][v_local]);
        }
        __syncthreads();
    }

    for (uint32_t t = warp; t < tokens; t += 8u) {
        int32_t a = static_cast<int32_t>(t);
        for (uint32_t depth = 0u; a >= 0 && depth < 16u; ++depth, a = s_par[a]) {
            float dkk = 0.0f, dkq = 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t d = wlane + u * 32u;
                const float ka = s_k[a][d];
                dkk = fmaf(ka, s_k[t][d], dkk);
                dkq = fmaf(ka, s_q[t][d], dkq);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dkk += __shfl_xor_sync(0xffffffffu, dkk, off);
                dkq += __shfl_xor_sync(0xffffffffu, dkq, off);
            }
            if (wlane == 0u) {
                u_smem.gram.kk[a][t] = dkk;
                u_smem.gram.kq[a][t] = dkq;
            }
        }
    }
    __syncthreads();

    if (tid < 32u) {
        const uint32_t output_col = v_tile * 32u + tid;
        for (uint32_t t = 0u; t < tokens; ++t) {
            const float alpha_t = s_alpha[t];
            const int32_t par_t = s_par[t];
            float p = alpha_t;
            float v_pred = 0.0f;
            int32_t a = par_t;
            uint32_t steps = 0u;
            while (a >= 0 && steps < 15u) {
                v_pred = fmaf(p * u_smem.gram.kk[a][t], s_delta[a][tid], v_pred);
                p *= s_alpha[a];
                a = s_par[a];
                ++steps;
            }
            v_pred = fmaf(p, s_sk[t][tid], v_pred);
            const float delta = s_beta[t] * (s_v[t][tid] - v_pred);
            s_delta[t][tid] = delta;

            float* saved = reinterpret_cast<float*>(updates + static_cast<size_t>(t) * update_stride)
                + static_cast<size_t>(v_head) * (2u * dim + 1u);
            saved[dim + output_col] = delta;

            float o_val = u_smem.gram.kq[t][t] * delta;
            float po = alpha_t;
            int32_t ao = par_t;
            uint32_t osteps = 0u;
            while (ao >= 0 && osteps < 15u) {
                o_val = fmaf(po * u_smem.gram.kq[ao][t], s_delta[ao][tid], o_val);
                po *= s_alpha[ao];
                ao = s_par[ao];
                ++osteps;
            }
            o_val = fmaf(po, s_sq[t][tid], o_val);
            const uint64_t out_idx = static_cast<uint64_t>(t) * v_heads * dim + v_head * dim + output_col;
            out[out_idx] = __float2bfloat16(o_val);
        }
    }
}

struct GdnAcceptedPath {
    uint32_t nodes[8];
    uint32_t len;
};

// Replays ONLY the winning root-to-leaf accepted path into GDN state and conv tail,
// using 128-bit `float4` state transactions (4x fewer memory transactions and CTAs).
extern "C" __global__ void ion_gdn_commit_layers_tree(
    const __grid_constant__ GdnCommitBatch batch, GdnAcceptedPath path
) {
    const GdnCommitLayer& layer = batch.layers[blockIdx.y];
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t rows = path.len;
    if (i < layer.heads * 128u * 32u) {
        const uint32_t head = i >> 12;
        const uint32_t key = (i >> 5) & 127u;
        const uint32_t val4 = (i & 31u) << 2;
        float4* state4 = reinterpret_cast<float4*>(layer.state);
        float4 cell = state4[i];
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t node = path.nodes[r];
            const float* record = layer.updates + (node * layer.heads + head) * 257u;
            const float alpha = __ldg(&record[256]);
            const float kv = __ldg(&record[key]);
            cell.x = fmaf(alpha, cell.x, __fmul_rn(__ldg(&record[128u + val4 + 0u]), kv));
            cell.y = fmaf(alpha, cell.y, __fmul_rn(__ldg(&record[128u + val4 + 1u]), kv));
            cell.z = fmaf(alpha, cell.z, __fmul_rn(__ldg(&record[128u + val4 + 2u]), kv));
            cell.w = fmaf(alpha, cell.w, __fmul_rn(__ldg(&record[128u + val4 + 3u]), kv));
        }
        state4[i] = cell;
    }
    if (i < layer.channels) {
        const uint32_t history = layer.kernel - 1u;
        __nv_bfloat16* dst = layer.tail + i * history;
        for (uint32_t j = 0u; j < history; ++j) {
            const uint32_t pos = rows + j;
            if (pos < history) {
                dst[j] = dst[pos];
            } else {
                const uint32_t node = path.nodes[pos - history];
                dst[j] = layer.raw[static_cast<uint64_t>(node) * layer.channels + i];
            }
        }
    }
}
