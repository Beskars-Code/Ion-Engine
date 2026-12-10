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

// Register-resident 8-way split-V GDN prefill recurrence (`head_dim == 128`).
// Grid: (v_heads, 8, 1) -> 256 CTAs (3.05 waves on 84 SMs); Block: (16, 8, 1) -> each thread
// holds 16 contiguous K rows of one V column (`col_s[16]`), halving register pressure while
// eliminating all per-token global state reads/writes. Writes BF16 pre-norm `o_t` to `out`
// for `ion_gdn_rms_gate128` to apply RMSNorm + output gate in-place.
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

    __shared__ float s_q_raw[2][dim];
    __shared__ float s_k_raw[2][dim];
    __shared__ float s_v[2][16];
    __shared__ float s_part_vp[8][16];
    __shared__ float s_part_ov[2][8][16];
    __shared__ float s_red_q[2][4];
    __shared__ float s_red_k[2][4];
    __shared__ float s_alpha[2];
    __shared__ float s_beta[2];

    const float a_log_h = a_log[v_head];
    const float dt_bias_h = dt_bias[v_head];

    for (uint32_t t = 0u; t < tokens; ++t) {
        const uint32_t b = t & 1u;
        const __nv_bfloat16* step_qkv = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        float a_raw = 0.0f;
        float b_raw = 0.0f;
        if (tid == 0u) {
            const __nv_bfloat16* ab = ab_raw + static_cast<size_t>(t) * (2u * v_heads);
            a_raw = __bfloat162float(ab[v_head]);
            b_raw = __bfloat162float(ab[v_heads + v_head]);
        }
        const float q_raw = __bfloat162float(step_qkv[qk_head * dim + tid]);
        const float k_raw = __bfloat162float(step_qkv[qk_dim + qk_head * dim + tid]);
        s_q_raw[b][tid] = q_raw;
        s_k_raw[b][tid] = k_raw;
        if (chunk == 0u) {
            s_v[b][v_sub] = __bfloat162float(step_qkv[2u * qk_dim + v_head * dim + v_col]);
        }

        float q2 = q_raw * q_raw;
        float k2 = k_raw * k_raw;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        if (wlane == 0u) {
            s_red_q[b][warp] = q2;
            s_red_k[b][warp] = k2;
        }
        if (tid == 0u) {
            s_alpha[b] = expf(-expf(a_log_h) * softplus_f32(a_raw + dt_bias_h));
            s_beta[b] = sigmoid_f32(b_raw);
        }
        __syncthreads();

        const float q_tot = (s_red_q[b][0] + s_red_q[b][1]) + (s_red_q[b][2] + s_red_q[b][3]);
        const float k_tot = (s_red_k[b][0] + s_red_k[b][1]) + (s_red_k[b][2] + s_red_k[b][3]);
        const float q_inv = rsqrtf(q_tot + eps) * 0.08838834764831845f;
        const float k_inv = rsqrtf(k_tot + eps);
        const float alpha = s_alpha[b];
        const float beta = s_beta[b];

        float rk[16];
        float vp = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            rk[j] = s_k_raw[b][row0 + j] * k_inv;
            vp = fmaf(__fmul_rn(alpha, col_s[j]), rk[j], vp);
        }
        s_part_vp[chunk][v_sub] = vp;
        __syncthreads();

        const float v_pred =
            ((s_part_vp[0][v_sub] + s_part_vp[1][v_sub]) + (s_part_vp[2][v_sub] + s_part_vp[3][v_sub]))
            + ((s_part_vp[4][v_sub] + s_part_vp[5][v_sub]) + (s_part_vp[6][v_sub] + s_part_vp[7][v_sub]));
        const float delta = beta * (s_v[b][v_sub] - v_pred);

        float ov = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float s_new = fmaf(alpha, col_s[j], __fmul_rn(delta, rk[j]));
            col_s[j] = s_new;
            ov = fmaf(s_new, s_q_raw[b][row0 + j] * q_inv, ov);
        }
        s_part_ov[b][chunk][v_sub] = ov;
        __syncthreads();

        if (chunk == 0u) {
            const float o_val =
                ((s_part_ov[b][0][v_sub] + s_part_ov[b][1][v_sub]) + (s_part_ov[b][2][v_sub] + s_part_ov[b][3][v_sub]))
                + ((s_part_ov[b][4][v_sub] + s_part_ov[b][5][v_sub]) + (s_part_ov[b][6][v_sub] + s_part_ov[b][7][v_sub]));
            out[static_cast<size_t>(t) * v_dim + v_head * dim + v_col] = __float2bfloat16(o_val);
        }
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
    if (rows <= 16u && kernel == 4u) {
        if (threadIdx.x < 48u) {
            s_anc[threadIdx.x] = conv_anc[threadIdx.x];
        }
        __syncthreads();
    }
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t history = kernel - 1u;
    if (rows <= 16u && kernel == 4u) {
        const uint2 w_pack = *reinterpret_cast<const uint2*>(weight + static_cast<size_t>(c) * 4u);
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_pack.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_pack.y));
        const float th0 = __bfloat162float(tail[static_cast<size_t>(c) * 3u + 0u]);
        const float th1 = __bfloat162float(tail[static_cast<size_t>(c) * 3u + 1u]);
        const float th2 = __bfloat162float(tail[static_cast<size_t>(c) * 3u + 2u]);
        for (uint32_t t = 0u; t < rows; ++t) {
            const int32_t a0 = s_anc[t * 3u + 0u];
            const int32_t a1 = s_anc[t * 3u + 1u];
            const int32_t a2 = s_anc[t * 3u + 2u];
            const float x0 = (a0 < 0)
                ? (a0 == -3 ? th0 : (a0 == -2 ? th1 : th2))
                : __bfloat162float(raw[static_cast<uint64_t>(a0) * channels + c]);
            const float x1 = (a1 < 0)
                ? (a1 == -3 ? th0 : (a1 == -2 ? th1 : th2))
                : __bfloat162float(raw[static_cast<uint64_t>(a1) * channels + c]);
            const float x2 = (a2 < 0)
                ? (a2 == -3 ? th0 : (a2 == -2 ? th1 : th2))
                : __bfloat162float(raw[static_cast<uint64_t>(a2) * channels + c]);
            const float x3 = __bfloat162float(raw[static_cast<uint64_t>(t) * channels + c]);
            float sum = fmaf(x0, w01.x, fmaf(x1, w01.y, fmaf(x2, w23.x, x3 * w23.y)));
            out[static_cast<uint64_t>(t) * channels + c] = __float2bfloat16(silu_f32(sum));
        }
        return;
    }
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

// 8-way split-V x 8-way split-K read-only GDN tree verification (`grid = [v_heads, 8, 1]`,
// `block = [16, 8, 1]`, `M <= 16`). Launches 256 CTAs (3.05 full waves on 84 RTX 5080 SMs)
// with half the register footprint (`col_s[16]`) and writes BF16 pre-norm `o_t` for
// `ion_gdn_rms_gate128`.
extern "C" __global__ void ion_gdn_verify_readonly128_tree(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ ab_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ rec_state,
    __nv_bfloat16* __restrict__ out,
    uint32_t tokens,
    uint32_t qk_heads,
    uint32_t v_heads,
    float eps,
    uint8_t* __restrict__ updates,
    uint64_t update_stride,
    float* __restrict__ tree_checkpoints,
    const int32_t* __restrict__ load_slots,
    const int32_t* __restrict__ save_slots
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
    const uint32_t qkv_stride = (2u * qk_heads + v_heads) * dim;

    const size_t head_elems = static_cast<size_t>(dim) * dim;
    const size_t ckpt_stride = static_cast<size_t>(v_heads) * head_elems;
    const size_t head_offset = static_cast<size_t>(v_head) * head_elems;
    float col_s[16];
    #pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        col_s[j] = rec_state[head_offset + static_cast<size_t>(row0 + j) * dim + v_col];
    }

    __shared__ float s_q[dim];
    __shared__ float s_k[dim];
    __shared__ float s_v[16];
    __shared__ float s_part[8][16];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_alpha;
    __shared__ float s_beta;

    const float a_log_h = a_log[v_head];
    const float dt_bias_h = dt_bias[v_head];

    for (uint32_t t = 0u; t < tokens; ++t) {
        const int32_t ld = load_slots[t];
        if (ld >= 0) {
            const float* src = tree_checkpoints + static_cast<size_t>(ld) * ckpt_stride + head_offset;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                col_s[j] = src[static_cast<size_t>(row0 + j) * dim + v_col];
            }
        }

        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<size_t>(t) * qkv_stride;
        const float q_raw = __bfloat162float(qkv_t[qk_head * dim + tid]);
        const float k_raw = __bfloat162float(qkv_t[qk_dim + qk_head * dim + tid]);
        if (chunk == 0u) {
            s_v[v_sub] = __bfloat162float(qkv_t[2u * qk_dim + v_head * dim + v_col]);
        }
        float q2 = q_raw * q_raw;
        float k2 = k_raw * k_raw;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        if (wlane == 0u) {
            s_red_q[warp] = q2;
            s_red_k[warp] = k2;
        }
        if (tid == 0u) {
            const __nv_bfloat16* ab_t = ab_raw + static_cast<size_t>(t) * 2u * v_heads;
            float a_raw = __bfloat162float(ab_t[v_head]);
            float b_raw = __bfloat162float(ab_t[v_heads + v_head]);
            s_alpha = expf(-expf(a_log_h) * softplus_f32(a_raw + dt_bias_h));
            s_beta = sigmoid_f32(b_raw);
        }
        __syncthreads();

        const float q_tot = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
        const float k_tot = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
        s_q[tid] = q_raw * (rsqrtf(q_tot + eps) * 0.08838834764831845f);
        s_k[tid] = k_raw * rsqrtf(k_tot + eps);
        __syncthreads();

        const float alpha = s_alpha;
        const float beta = s_beta;
        float vp = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            vp = fmaf(__fmul_rn(alpha, col_s[j]), s_k[row0 + j], vp);
        }
        s_part[chunk][v_sub] = vp;
        __syncthreads();

        const float v_pred =
            ((s_part[0][v_sub] + s_part[1][v_sub]) + (s_part[2][v_sub] + s_part[3][v_sub]))
            + ((s_part[4][v_sub] + s_part[5][v_sub]) + (s_part[6][v_sub] + s_part[7][v_sub]));
        const float delta = beta * (s_v[v_sub] - v_pred);

        if (chunk == 0u) {
            float* saved = reinterpret_cast<float*>(updates + static_cast<size_t>(t) * update_stride)
                + static_cast<size_t>(v_head) * (2u * dim + 1u);
            saved[v_col] = s_k[v_col];
            saved[dim + v_col] = delta;
            if (v_tile == 0u && v_sub == 0u) saved[2u * dim] = alpha;
        }

        float ov = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float s_new = fmaf(alpha, col_s[j], __fmul_rn(delta, s_k[row0 + j]));
            col_s[j] = s_new;
            ov = fmaf(s_new, s_q[row0 + j], ov);
        }
        s_part[chunk][v_sub] = ov;
        __syncthreads();

        if (chunk == 0u) {
            const float o_val =
                ((s_part[0][v_sub] + s_part[1][v_sub]) + (s_part[2][v_sub] + s_part[3][v_sub]))
                + ((s_part[4][v_sub] + s_part[5][v_sub]) + (s_part[6][v_sub] + s_part[7][v_sub]));
            const uint64_t out_idx = static_cast<uint64_t>(t) * v_heads * dim + v_head * dim + v_col;
            out[out_idx] = __float2bfloat16(o_val);
        }

        const int32_t sv = save_slots[t];
        if (sv >= 0) {
            float* dst = tree_checkpoints + static_cast<size_t>(sv) * ckpt_stride + head_offset;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[static_cast<size_t>(row0 + j) * dim + v_col] = col_s[j];
            }
        }
        __syncthreads();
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
