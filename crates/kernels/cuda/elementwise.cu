// Core BF16 elementwise, normalization, HyperConnections, and activation kernels (M0).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void ion_embed_gather(
    const __nv_bfloat16* table,
    const uint32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * hidden;
    if (idx >= total) return;
    uint32_t t = idx / hidden;
    uint32_t h = idx % hidden;
    uint32_t tid = token_ids[t];
    out[idx] = table[static_cast<uint64_t>(tid) * hidden + h];
}

extern "C" __global__ void ion_expand_branches(
    const __nv_bfloat16* x,
    __nv_bfloat16* stream,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * branches * hidden;
    if (idx >= total) return;
    uint32_t t = idx / (branches * hidden);
    uint32_t h = idx % hidden;
    stream[idx] = x[t * hidden + h];
}

extern "C" __global__ void ion_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ float smem[];
    const __nv_bfloat16* row_in = x + static_cast<uint64_t>(row) * dim;
    __nv_bfloat16* row_out = out + static_cast<uint64_t>(row) * dim;

    float local_ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]);
        local_ss += v * v;
    }
    smem[threadIdx.x] = local_ss;
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            smem[threadIdx.x] += smem[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_rms = 1.0f / sqrtf(smem[0] / static_cast<float>(dim) + eps);
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]) * inv_rms * __bfloat162float(weight[i]);
        row_out[i] = __float2bfloat16(v);
    }
}

extern "C" __global__ void ion_silu_inplace(__nv_bfloat16* x, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] = __float2bfloat16(silu_f32(__bfloat162float(x[idx])));
}

extern "C" __global__ void ion_hyperconn_mix(
    const __nv_bfloat16* stream,
    const __nv_bfloat16* logits,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * hidden;
    if (idx >= total) return;
    uint32_t t = idx / hidden;
    uint32_t h = idx % hidden;

    const __nv_bfloat16* tok_logits = logits + static_cast<uint64_t>(t) * branches;
    float max_l = __bfloat162float(tok_logits[0]);
    for (uint32_t b = 1; b < branches; ++b) {
        float v = __bfloat162float(tok_logits[b]);
        if (v > max_l) max_l = v;
    }
    float sum_e = 0.0f;
    for (uint32_t b = 0; b < branches; ++b) {
        sum_e += expf(__bfloat162float(tok_logits[b]) - max_l);
    }
    float inv_sum = 1.0f / sum_e;

    float acc = 0.0f;
    uint64_t base = static_cast<uint64_t>(t) * branches * hidden + h;
    for (uint32_t b = 0; b < branches; ++b) {
        float alpha = expf(__bfloat162float(tok_logits[b]) - max_l) * inv_sum;
        acc += alpha * __bfloat162float(stream[base + static_cast<uint64_t>(b) * hidden]);
    }
    out[idx] = __float2bfloat16(acc);
}

// Fused HyperConnections branch mix + RMSNorm (M2): eliminates `x_mixed` DRAM round-trip.
// Grid: (tokens, 1, 1), Block: power-of-two in 32..=256.
// Shared memory: (branches + blockDim.x) * sizeof(float).
extern "C" __global__ void ion_rmsnorm_hyperconn_in(
    const __nv_bfloat16* stream,
    const __nv_bfloat16* logits,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden,
    float eps
) {
    uint32_t t = blockIdx.x;
    if (t >= tokens) return;

    extern __shared__ float smem[];
    float* s_alpha = smem;
    float* s_red = s_alpha + branches;
    uint32_t tid = threadIdx.x;

    if (tid == 0) {
        const __nv_bfloat16* tok_logits = logits + static_cast<uint64_t>(t) * branches;
        float max_l = __bfloat162float(tok_logits[0]);
        for (uint32_t b = 1; b < branches; ++b) {
            float v = __bfloat162float(tok_logits[b]);
            if (v > max_l) max_l = v;
        }
        float sum_e = 0.0f;
        for (uint32_t b = 0; b < branches; ++b) {
            float e = expf(__bfloat162float(tok_logits[b]) - max_l);
            s_alpha[b] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (uint32_t b = 0; b < branches; ++b) {
            s_alpha[b] *= inv_sum;
        }
    }
    __syncthreads();

    uint64_t tok_base = static_cast<uint64_t>(t) * branches * hidden;
    float local_ss = 0.0f;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < branches; ++b) {
            acc += s_alpha[b] * __bfloat162float(stream[tok_base + static_cast<uint64_t>(b) * hidden + i]);
        }
        float v = __bfloat162float(__float2bfloat16(acc));
        local_ss += v * v;
    }

    s_red[tid] = local_ss;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(s_red[0] / static_cast<float>(hidden) + eps);
    __syncthreads();

    __nv_bfloat16* row_out = out + static_cast<uint64_t>(t) * hidden;
    for (uint32_t i = tid; i < hidden; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < branches; ++b) {
            acc += s_alpha[b] * __bfloat162float(stream[tok_base + static_cast<uint64_t>(b) * hidden + i]);
        }
        float v = __bfloat162float(__float2bfloat16(acc));
        row_out[i] = __float2bfloat16(v * inv_rms * __bfloat162float(weight[i]));
    }
}

extern "C" __global__ void ion_hyperconn_add(
    __nv_bfloat16* stream,
    const __nv_bfloat16* y,
    const __nv_bfloat16* logits,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * branches * hidden;
    if (idx >= total) return;
    uint32_t t = idx / (branches * hidden);
    uint32_t rem = idx % (branches * hidden);
    uint32_t b = rem / hidden;
    uint32_t h = rem % hidden;

    float beta = 2.0f * sigmoid_f32(__bfloat162float(logits[static_cast<uint64_t>(t) * branches + b]));
    float cur = __bfloat162float(stream[idx]);
    float add = __bfloat162float(y[static_cast<uint64_t>(t) * hidden + h]);
    stream[idx] = __float2bfloat16(cur + beta * add);
}

extern "C" __global__ void ion_branch_mean(
    const __nv_bfloat16* stream,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * hidden;
    if (idx >= total) return;
    uint32_t t = idx / hidden;
    uint32_t h = idx % hidden;

    float acc = 0.0f;
    uint64_t base = static_cast<uint64_t>(t) * branches * hidden + h;
    for (uint32_t b = 0; b < branches; ++b) {
        acc += __bfloat162float(stream[base + static_cast<uint64_t>(b) * hidden]);
    }
    out[idx] = __float2bfloat16(acc / static_cast<float>(branches));
}

extern "C" __global__ void ion_add_inplace(
    __nv_bfloat16* a,
    const __nv_bfloat16* b,
    uint32_t n
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

extern "C" __global__ void ion_swiglu(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t inter
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * inter;
    if (idx >= total) return;
    uint32_t t = idx / inter;
    uint32_t i = idx % inter;
    uint64_t row = static_cast<uint64_t>(t) * (2 * inter);
    float g = __bfloat162float(gate_up[row + i]);
    float u = __bfloat162float(gate_up[row + inter + i]);
    out[idx] = __float2bfloat16(silu_f32(g) * u);
}

// Grouped RMSNorm over `[tokens, groups, group_dim]` with weight `[groups, group_dim]` (F18).
// Grid: (tokens, groups), Block: power-of-two in 32..=256.
extern "C" __global__ void ion_grouped_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t groups,
    uint32_t group_dim,
    float eps
) {
    uint32_t t = blockIdx.x;
    uint32_t g = blockIdx.y;
    if (t >= tokens || g >= groups) return;

    extern __shared__ float smem[];
    uint64_t row_off = (static_cast<uint64_t>(t) * groups + g) * group_dim;
    const __nv_bfloat16* row_in = x + row_off;
    __nv_bfloat16* row_out = out + row_off;
    const __nv_bfloat16* w_g = weight + static_cast<uint64_t>(g) * group_dim;

    float local_ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]);
        local_ss += v * v;
    }
    smem[threadIdx.x] = local_ss;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_rms = 1.0f / sqrtf(smem[0] / static_cast<float>(group_dim) + eps);
    for (uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]) * inv_rms * __bfloat162float(w_g[i]);
        row_out[i] = __float2bfloat16(v);
    }
}

extern "C" __global__ void ion_silu_scale_inplace(__nv_bfloat16* x, uint32_t n, float scale) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] = __float2bfloat16(silu_f32(__bfloat162float(x[idx]) * scale));
}

// Official Qwen4MoeTextGatedResidual mix: mean_b(sigmoid(mix_up[t,b,h]) * h_norm[t,b,h]) (F18).
extern "C" __global__ void ion_gated_residual_mix(
    const __nv_bfloat16* h_norm,
    const __nv_bfloat16* mix_up,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * hidden;
    if (idx >= total) return;
    uint32_t t = idx / hidden;
    uint32_t h = idx % hidden;
    uint64_t base = static_cast<uint64_t>(t) * branches * hidden + h;
    float acc = 0.0f;
    for (uint32_t b = 0; b < branches; ++b) {
        uint64_t off = base + static_cast<uint64_t>(b) * hidden;
        float w = sigmoid_f32(__bfloat162float(mix_up[off]));
        acc += w * __bfloat162float(h_norm[off]);
    }
    out[idx] = __float2bfloat16(acc / static_cast<float>(branches));
}

// Official Qwen4MoeTextGatedResidual write-back: stream[t,b,h] += y[t,h] * 2*sigmoid(inj[t,b]/B).
extern "C" __global__ void ion_gated_residual_inject(
    __nv_bfloat16* stream,
    const __nv_bfloat16* y,
    const __nv_bfloat16* inject_logits,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * branches * hidden;
    if (idx >= total) return;
    uint32_t t = idx / (branches * hidden);
    uint32_t rem = idx % (branches * hidden);
    uint32_t b = rem / hidden;
    uint32_t h = rem % hidden;
    float inv_b = 1.0f / static_cast<float>(branches);
    float beta = 2.0f * sigmoid_f32(__bfloat162float(inject_logits[static_cast<uint64_t>(t) * branches + b]) * inv_b);
    float cur = __bfloat162float(stream[idx]);
    float add = __bfloat162float(y[static_cast<uint64_t>(t) * hidden + h]);
    stream[idx] = __float2bfloat16(cur + beta * add);
}

// Splits official QSA interleaved `q_proj` output `[t, q_heads, 2, head_dim]` into `q` and `gate`.
extern "C" __global__ void ion_split_q_gate(
    const __nv_bfloat16* qg,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    uint32_t tokens,
    uint32_t q_heads,
    uint32_t head_dim
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * q_heads * head_dim;
    if (idx >= total) return;
    uint32_t hd = idx % head_dim;
    uint32_t th = idx / head_dim;
    uint64_t src_base = static_cast<uint64_t>(th) * (2 * head_dim);
    q_out[idx] = qg[src_base + hd];
    gate_out[idx] = qg[src_base + head_dim + hd];
}

extern "C" __global__ void ion_mul_sigmoid_inplace(
    __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    uint32_t n
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]) * sigmoid_f32(__bfloat162float(gate[idx]));
    x[idx] = __float2bfloat16(v);
}

// Official Qwen4MoeTextPLELayer gated value:
// gate = dot(key_norm[t,b], query_norm[t,b]) / sqrt(H), signed sqrt, sigmoid(gate) * value[t,h].
// Grid: (tokens, branches), Block: power-of-two in 32..=256.
extern "C" __global__ void ion_ple_gated_value(
    const __nv_bfloat16* key_normed,
    const __nv_bfloat16* query_normed,
    const __nv_bfloat16* value,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t t = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (t >= tokens || b >= branches) return;

    extern __shared__ float smem[];
    uint64_t off = (static_cast<uint64_t>(t) * branches + b) * hidden;
    const __nv_bfloat16* k_row = key_normed + off;
    const __nv_bfloat16* q_row = query_normed + off;
    const __nv_bfloat16* v_row = value + static_cast<uint64_t>(t) * hidden;
    __nv_bfloat16* o_row = out + off;

    float local = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        local += __bfloat162float(k_row[i]) * __bfloat162float(q_row[i]);
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    float g = smem[0] / sqrtf(static_cast<float>(hidden));
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float g_scaled = sqrtf(fmaxf(fabsf(g), 1.0e-6f)) * sgn;
    float sig = sigmoid_f32(g_scaled);
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        o_row[i] = __float2bfloat16(sig * __bfloat162float(v_row[i]));
    }
}

// Dilated causal depthwise Conv1D + SiLU with rolling tail buffer `[state_len, channels]`,
// where `state_len = (conv_k - 1) * dilation` (official Qwen4 PLE short conv, F17).
extern "C" __global__ void ion_dilated_conv1d_silu(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_tail,
    __nv_bfloat16* x_out,
    uint32_t tokens,
    uint32_t channels,
    uint32_t conv_k,
    uint32_t dilation
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;

    uint32_t state_len = (conv_k > 1 ? (conv_k - 1) : 0) * dilation;
    const __nv_bfloat16* w_ch = conv_w + static_cast<uint64_t>(ch) * conv_k;

    for (uint32_t t = 0; t < tokens; ++t) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < conv_k; ++k) {
            uint32_t lag = (conv_k - 1 - k) * dilation;
            float xv = 0.0f;
            if (t >= lag) {
                xv = __bfloat162float(x_in[static_cast<uint64_t>(t - lag) * channels + ch]);
            } else if (state_len > 0) {
                uint32_t from_tail = lag - t;
                if (from_tail <= state_len) {
                    uint32_t tail_idx = state_len - from_tail;
                    xv = __bfloat162float(conv_tail[static_cast<uint64_t>(tail_idx) * channels + ch]);
                }
            }
            acc += xv * __bfloat162float(w_ch[k]);
        }
        x_out[static_cast<uint64_t>(t) * channels + ch] = __float2bfloat16(silu_f32(acc));
    }

    if (state_len > 0) {
        if (tokens >= state_len) {
            uint32_t start = tokens - state_len;
            for (uint32_t s = 0; s < state_len; ++s) {
                conv_tail[static_cast<uint64_t>(s) * channels + ch] =
                    x_in[static_cast<uint64_t>(start + s) * channels + ch];
            }
        } else {
            uint32_t keep = state_len - tokens;
            for (uint32_t s = 0; s < keep; ++s) {
                conv_tail[static_cast<uint64_t>(s) * channels + ch] =
                    conv_tail[static_cast<uint64_t>(s + tokens) * channels + ch];
            }
            for (uint32_t s = 0; s < tokens; ++s) {
                conv_tail[static_cast<uint64_t>(keep + s) * channels + ch] =
                    x_in[static_cast<uint64_t>(s) * channels + ch];
            }
        }
    }
}

// Read-only tree dilated causal Conv1D + SiLU for speculative trees (`M <= 16`).
// `ple_anc[t * 4 + k]` gives node index >= 0 or negative lag into `conv_tail`.
extern "C" __global__ void ion_dilated_conv1d_silu_tree(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_w,
    const __nv_bfloat16* conv_tail,
    __nv_bfloat16* x_out,
    const int32_t* ple_anc,
    uint32_t tokens,
    uint32_t channels,
    uint32_t conv_k,
    uint32_t dilation
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;

    uint32_t state_len = (conv_k > 1 ? (conv_k - 1) : 0) * dilation;
    const __nv_bfloat16* w_ch = conv_w + static_cast<uint64_t>(ch) * conv_k;

    for (uint32_t t = 0; t < tokens; ++t) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < conv_k; ++k) {
            int32_t src = ple_anc[t * 4u + k];
            float xv = 0.0f;
            if (src >= 0) {
                xv = __bfloat162float(x_in[static_cast<uint64_t>(src) * channels + ch]);
            } else if (state_len > 0) {
                int32_t tail_idx = static_cast<int32_t>(state_len) + src;
                if (tail_idx >= 0 && static_cast<uint32_t>(tail_idx) < state_len) {
                    xv = __bfloat162float(conv_tail[static_cast<uint64_t>(tail_idx) * channels + ch]);
                }
            }
            acc += xv * __bfloat162float(w_ch[k]);
        }
        x_out[static_cast<uint64_t>(t) * channels + ch] = __float2bfloat16(silu_f32(acc));
    }
}

struct PleAcceptedPath {
    uint32_t nodes[8];
    uint32_t len;
};

// Commits the winning accepted path into `conv_tail` after speculative tree verification.
extern "C" __global__ void ion_dilated_conv1d_commit_tree(
    const __nv_bfloat16* x_in,
    __nv_bfloat16* conv_tail,
    PleAcceptedPath path,
    uint32_t channels,
    uint32_t state_len
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels || state_len == 0 || path.len == 0) return;

    uint32_t n = path.len;
    if (n >= state_len) {
        uint32_t start = n - state_len;
        for (uint32_t s = 0; s < state_len; ++s) {
            uint32_t node = path.nodes[start + s];
            conv_tail[static_cast<uint64_t>(s) * channels + ch] =
                x_in[static_cast<uint64_t>(node) * channels + ch];
        }
    } else {
        uint32_t keep = state_len - n;
        for (uint32_t s = 0; s < keep; ++s) {
            conv_tail[static_cast<uint64_t>(s) * channels + ch] =
                conv_tail[static_cast<uint64_t>(s + n) * channels + ch];
        }
        for (uint32_t s = 0; s < n; ++s) {
            uint32_t node = path.nodes[s];
            conv_tail[static_cast<uint64_t>(keep + s) * channels + ch] =
                x_in[static_cast<uint64_t>(node) * channels + ch];
        }
    }
}

// Gathers `path.len` BF16 rows of width `row_elems` indexed by `path.nodes[0..path.len]`.
extern "C" __global__ void ion_gather_rows_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    PleAcceptedPath path,
    uint32_t row_elems
) {
    uint32_t r = blockIdx.y;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= path.len || i >= row_elems) return;
    uint32_t src_row = path.nodes[r];
    dst[static_cast<uint64_t>(r) * row_elems + i] =
        src[static_cast<uint64_t>(src_row) * row_elems + i];
}

// Broadcast-adds `vec [tokens, hidden]` into `dst [tokens, branches, hidden]` (official MTP, F20).
extern "C" __global__ void ion_broadcast_add(
    __nv_bfloat16* dst,
    const __nv_bfloat16* vec,
    uint32_t tokens,
    uint32_t branches,
    uint32_t hidden
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = tokens * branches * hidden;
    if (idx >= total) return;
    uint32_t t = idx / (branches * hidden);
    uint32_t h = idx % hidden;
    float v = __bfloat162float(dst[idx]) + __bfloat162float(vec[static_cast<uint64_t>(t) * hidden + h]);
    dst[idx] = __float2bfloat16(v);
}

// Official Qwen4 HC normalizes four 2048-element rows per token. Vectorized
// 128-bit (`uint4`) loads/stores and 8-warp shuffle reduction (2 barriers vs 5).
extern "C" __global__ void ion_hc_norm2048(
    const __nv_bfloat16* input, const __nv_bfloat16* weights, __nv_bfloat16* output, float eps
) {
    const unsigned lane = threadIdx.x;
    const unsigned branch = blockIdx.y;
    const unsigned offset = (blockIdx.x * 4u + branch) * 2048u;
    const uint4 iv = reinterpret_cast<const uint4*>(input + offset)[lane];
    const __nv_bfloat162* ip = reinterpret_cast<const __nv_bfloat162*>(&iv);
    float2 v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat1622float2(ip[j]);
        sum = fmaf(v[j].x, v[j].x, fmaf(v[j].y, v[j].y, sum));
    }

    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, stride);
    }
    __shared__ float warp_sums[8];
    if ((lane & 31u) == 0u) warp_sums[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32u) {
        float total = (lane < 8u) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int stride = 4; stride > 0; stride >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, stride);
        }
        if (lane == 0u) warp_sums[0] = rsqrtf(total * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    const uint4 wv = reinterpret_cast<const uint4*>(weights + branch * 2048u)[lane];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wp[j]);
        op[j] = __floats2bfloat162_rn(v[j].x * inv_rms * wf.x, v[j].y * inv_rms * wf.y);
    }
    reinterpret_cast<uint4*>(output + offset)[lane] = ov;
}

// Vectorized 4-branch, 2048-hidden gated residual inject (`uint4` loads/stores, single `expf`/CTA).
// Grid: [tokens, 4, 1], Block: [256, 1, 1].
extern "C" __global__ void ion_hc_inject2048(
    __nv_bfloat16* __restrict__ stream,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ inject_logits
) {
    const unsigned lane = threadIdx.x;
    const unsigned t = blockIdx.x;
    const unsigned branch = blockIdx.y;
    __shared__ float s_beta;
    if (lane == 0u) {
        s_beta = 2.0f * sigmoid_f32(
            __bfloat162float(inject_logits[static_cast<size_t>(t) * 4u + branch]) * 0.25f
        );
    }
    __syncthreads();
    const float beta = s_beta;
    const size_t stream_off = (static_cast<size_t>(t) * 4u + branch) * 2048u;
    const uint4 sv = reinterpret_cast<const uint4*>(stream + stream_off)[lane];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<size_t>(t) * 2048u)[lane];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 sf = __bfloat1622float2(sp[j]);
        const float2 yf = __bfloat1622float2(yp[j]);
        op[j] = __floats2bfloat162_rn(sf.x + beta * yf.x, sf.y + beta * yf.y);
    }
    reinterpret_cast<uint4*>(stream + stream_off)[lane] = ov;
}

// Fused HyperConn residual inject + next sub-layer grouped RMSNorm (`branches == 4, hidden == 2048`):
// updates `stream` in-place and produces BF16-parity RMSNormed `output` in a single pass.
// Grid: [tokens, 4, 1], Block: [256, 1, 1].
extern "C" __global__ void ion_hc_inject_norm2048(
    __nv_bfloat16* __restrict__ stream,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ inject_logits,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ output,
    float eps
) {
    const unsigned lane = threadIdx.x;
    const unsigned t = blockIdx.x;
    const unsigned branch = blockIdx.y;
    __shared__ float warp_sums[8];
    __shared__ float s_beta;
    if (lane == 0u) {
        s_beta = 2.0f * sigmoid_f32(
            __bfloat162float(inject_logits[static_cast<size_t>(t) * 4u + branch]) * 0.25f
        );
    }
    __syncthreads();
    const float beta = s_beta;
    const size_t stream_off = (static_cast<size_t>(t) * 4u + branch) * 2048u;
    const uint4 sv = reinterpret_cast<const uint4*>(stream + stream_off)[lane];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<size_t>(t) * 2048u)[lane];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    uint4 updated;
    __nv_bfloat162* up = reinterpret_cast<__nv_bfloat162*>(&updated);
    float2 v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 sf = __bfloat1622float2(sp[j]);
        const float2 yf = __bfloat1622float2(yp[j]);
        up[j] = __floats2bfloat162_rn(sf.x + beta * yf.x, sf.y + beta * yf.y);
        v[j] = __bfloat1622float2(up[j]);
        sum = fmaf(v[j].x, v[j].x, fmaf(v[j].y, v[j].y, sum));
    }
    reinterpret_cast<uint4*>(stream + stream_off)[lane] = updated;

    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, stride);
    }
    if ((lane & 31u) == 0u) warp_sums[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32u) {
        float total = (lane < 8u) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int stride = 4; stride > 0; stride >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, stride);
        }
        if (lane == 0u) warp_sums[0] = rsqrtf(total * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    const uint4 wv = reinterpret_cast<const uint4*>(weights + static_cast<size_t>(branch) * 2048u)[lane];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(wp[j]);
        op[j] = __floats2bfloat162_rn(v[j].x * inv_rms * wf.x, v[j].y * inv_rms * wf.y);
    }
    reinterpret_cast<uint4*>(output + stream_off)[lane] = ov;
}

// Compute all four branch gates for 16 hidden features and eight tokens per `blockIdx.y` tile.
// Grid: [128, rows / 8, 1] (`rows` = 8 or 16). Four warps independently multiply a (16,256)
// weight tile by eight rank-256 inputs. The branch mix consumes their BF16-rounded outputs in shared memory.
extern "C" __global__ void ion_hc_upmix8(
    const __nv_bfloat16* weights, const __nv_bfloat16* input,
    const __nv_bfloat16* normalized, __nv_bfloat16* output
) {
    const unsigned row_base = blockIdx.y * 8u;
    const unsigned feature = blockIdx.x * 16u + threadIdx.x % 16u;
    const unsigned local_row = threadIdx.x / 16u;
    const unsigned row = row_base + local_row;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x % 32u, branch = threadIdx.x / 32u;
    const unsigned group = lane / 4u, pair = lane % 4u;
    const auto* tile = weights + (branch * 2048u + blockIdx.x * 16u + group) * 256u;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll
    for (unsigned k = 0; k < 256u; k += 16u) {
        const unsigned offset = k + 2u * pair;
        const unsigned a0 = *reinterpret_cast<const unsigned*>(tile + offset);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(tile + 8u * 256u + offset);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(tile + offset + 8u);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(tile + 8u * 256u + offset + 8u);
        const unsigned b0 = *reinterpret_cast<const unsigned*>(input + (row_base + group) * 256u + offset);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(input + (row_base + group) * 256u + offset + 8u);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __shared__ __nv_bfloat16 gates[4][16][10];
    gates[branch][group][2u * pair] = __float2bfloat16(d0);
    gates[branch][group][2u * pair + 1u] = __float2bfloat16(d1);
    gates[branch][group + 8u][2u * pair] = __float2bfloat16(d2);
    gates[branch][group + 8u][2u * pair + 1u] = __float2bfloat16(d3);
    __syncthreads();
#endif
    float sum = 0.0f;
    #pragma unroll
    for (unsigned b = 0; b < 4u; ++b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const float gate = __bfloat162float(gates[b][threadIdx.x % 16u][local_row]);
#else
        float dot = 0.0f;
        for (unsigned k = 0; k < 256u; ++k)
            dot = fmaf(__bfloat162float(weights[(b * 2048u + feature) * 256u + k]),
                       __bfloat162float(input[row * 256u + k]), dot);
        const float gate = __bfloat162float(__float2bfloat16(dot));
#endif
        sum = fmaf(sigmoid_f32(gate), __bfloat162float(normalized[(row * 4u + b) * 2048u + feature]), sum);
    }
    output[row * 2048u + feature] = __float2bfloat16(sum * 0.25f);
}

// Single-wave 16-row branch gate projection + residual mix (`rows == 16`, `gridY = 1`):
// reads the `[4, 2048, 256]` BF16 up-projection weights ONCE across all 16 tree nodes.
// Grid: [128, 1, 1], Block: [128, 1, 1].
extern "C" __global__ void ion_hc_upmix16(
    const __nv_bfloat16* weights, const __nv_bfloat16* input,
    const __nv_bfloat16* normalized, __nv_bfloat16* output
) {
    const unsigned feature = blockIdx.x * 16u + threadIdx.x % 16u;
    const unsigned local_row = threadIdx.x / 16u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x % 32u, branch = threadIdx.x / 32u;
    const unsigned group = lane / 4u, pair = lane % 4u;
    const auto* tile = weights + (branch * 2048u + blockIdx.x * 16u + group) * 256u;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    float e0 = 0, e1 = 0, e2 = 0, e3 = 0;
    #pragma unroll
    for (unsigned k = 0; k < 256u; k += 16u) {
        const unsigned offset = k + 2u * pair;
        const unsigned a0 = *reinterpret_cast<const unsigned*>(tile + offset);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(tile + 8u * 256u + offset);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(tile + offset + 8u);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(tile + 8u * 256u + offset + 8u);
        const unsigned b0_lo = *reinterpret_cast<const unsigned*>(input + group * 256u + offset);
        const unsigned b1_lo = *reinterpret_cast<const unsigned*>(input + group * 256u + offset + 8u);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
        const unsigned b0_hi = *reinterpret_cast<const unsigned*>(input + (8u + group) * 256u + offset);
        const unsigned b1_hi = *reinterpret_cast<const unsigned*>(input + (8u + group) * 256u + offset + 8u);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
    }
    __shared__ __nv_bfloat16 gates[4][16][18];
    gates[branch][group][2u * pair] = __float2bfloat16(d0);
    gates[branch][group][2u * pair + 1u] = __float2bfloat16(d1);
    gates[branch][group + 8u][2u * pair] = __float2bfloat16(d2);
    gates[branch][group + 8u][2u * pair + 1u] = __float2bfloat16(d3);
    gates[branch][group][8u + 2u * pair] = __float2bfloat16(e0);
    gates[branch][group][8u + 2u * pair + 1u] = __float2bfloat16(e1);
    gates[branch][group + 8u][8u + 2u * pair] = __float2bfloat16(e2);
    gates[branch][group + 8u][8u + 2u * pair + 1u] = __float2bfloat16(e3);
    __syncthreads();
#endif
    #pragma unroll
    for (unsigned half = 0u; half < 2u; ++half) {
        const unsigned row = half * 8u + local_row;
        float sum = 0.0f;
        #pragma unroll
        for (unsigned b = 0; b < 4u; ++b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const float gate = __bfloat162float(gates[b][threadIdx.x % 16u][row]);
#else
            float dot = 0.0f;
            for (unsigned k = 0; k < 256u; ++k)
                dot = fmaf(__bfloat162float(weights[(b * 2048u + feature) * 256u + k]),
                           __bfloat162float(input[row * 256u + k]), dot);
            const float gate = __bfloat162float(__float2bfloat16(dot));
#endif
            sum = fmaf(sigmoid_f32(gate), __bfloat162float(normalized[(row * 4u + b) * 2048u + feature]), sum);
        }
        output[row * 2048u + feature] = __float2bfloat16(sum * 0.25f);
    }
}

static __device__ __forceinline__ unsigned hc_fp8_pair(unsigned fp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(fp8 & 0xFFFFu), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 pair = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned*>(&pair);
#else
    __nv_fp8_e4m3 v0, v1;
    v0.__x = static_cast<uint8_t>(fp8);
    v1.__x = static_cast<uint8_t>(fp8 >> 8);
    const __nv_bfloat162 pair = __floats2bfloat162_rn(static_cast<float>(v0), static_cast<float>(v1));
    return *reinterpret_cast<const unsigned*>(&pair);
#endif
}

// Single-wave FP8 Block-128 HyperConnections branch-gate projection + residual mix (`M = 16`):
// reads half the weight bytes (167.8 MB/step vs 335.5 MB/step BF16) via 64-bit `uint2` weight
// loads and 128-bit `uint4` input loads with hardware FP8->BF16 conversion (zero SMEM LUT).
// Grid: [128, 1, 1], Block: [128, 1, 1].
extern "C" __global__ void ion_hc_upmix16_fp8(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ normalized,
    __nv_bfloat16* __restrict__ output
) {
    const unsigned feature = blockIdx.x * 16u + (threadIdx.x & 15u);
    const unsigned local_row = threadIdx.x >> 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x & 31u, branch = threadIdx.x >> 5;
    const unsigned group = lane >> 2, pair = lane & 3u;
    const uint8_t* tile = weights + (branch * 2048u + blockIdx.x * 16u + group) * 256u;
    const unsigned scale_row = branch * 16u + (blockIdx.x >> 3);
    const float sc0 = scales[scale_row * 2u];
    const float sc1 = scales[scale_row * 2u + 1u];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    #pragma unroll
    for (unsigned blk = 0u; blk < 2u; ++blk) {
        float td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
        float te0 = 0.0f, te1 = 0.0f, te2 = 0.0f, te3 = 0.0f;
        const unsigned k0 = blk * 128u;
        #pragma unroll
        for (unsigned k = 0u; k < 128u; k += 32u) {
            const unsigned offset = k0 + k + pair * 8u;
            const uint2 wa = *reinterpret_cast<const uint2*>(tile + offset);
            const uint2 wb = *reinterpret_cast<const uint2*>(tile + 8u * 256u + offset);
            const unsigned p0 = hc_fp8_pair(wa.x), q0 = hc_fp8_pair(wb.x);
            const unsigned p1 = hc_fp8_pair(wa.x >> 16), q1 = hc_fp8_pair(wb.x >> 16);
            const unsigned p2 = hc_fp8_pair(wa.y), q2 = hc_fp8_pair(wb.y);
            const unsigned p3 = hc_fp8_pair(wa.y >> 16), q3 = hc_fp8_pair(wb.y >> 16);
            const uint4 b_lo = *reinterpret_cast<const uint4*>(input + group * 256u + offset);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(td0), "+f"(td1), "+f"(td2), "+f"(td3)
                : "r"(p0), "r"(q0), "r"(p1), "r"(q1), "r"(b_lo.x), "r"(b_lo.y));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(td0), "+f"(td1), "+f"(td2), "+f"(td3)
                : "r"(p2), "r"(q2), "r"(p3), "r"(q3), "r"(b_lo.z), "r"(b_lo.w));
            const uint4 b_hi = *reinterpret_cast<const uint4*>(input + (8u + group) * 256u + offset);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(te0), "+f"(te1), "+f"(te2), "+f"(te3)
                : "r"(p0), "r"(q0), "r"(p1), "r"(q1), "r"(b_hi.x), "r"(b_hi.y));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(te0), "+f"(te1), "+f"(te2), "+f"(te3)
                : "r"(p2), "r"(q2), "r"(p3), "r"(q3), "r"(b_hi.z), "r"(b_hi.w));
        }
        const float sc = (blk == 0u) ? sc0 : sc1;
        d0 = fmaf(td0, sc, d0);
        d1 = fmaf(td1, sc, d1);
        d2 = fmaf(td2, sc, d2);
        d3 = fmaf(td3, sc, d3);
        e0 = fmaf(te0, sc, e0);
        e1 = fmaf(te1, sc, e1);
        e2 = fmaf(te2, sc, e2);
        e3 = fmaf(te3, sc, e3);
    }
    __shared__ __nv_bfloat16 gates[4][16][18];
    gates[branch][group][2u * pair] = __float2bfloat16(d0);
    gates[branch][group][2u * pair + 1u] = __float2bfloat16(d1);
    gates[branch][group + 8u][2u * pair] = __float2bfloat16(d2);
    gates[branch][group + 8u][2u * pair + 1u] = __float2bfloat16(d3);
    gates[branch][group][8u + 2u * pair] = __float2bfloat16(e0);
    gates[branch][group][8u + 2u * pair + 1u] = __float2bfloat16(e1);
    gates[branch][group + 8u][8u + 2u * pair] = __float2bfloat16(e2);
    gates[branch][group + 8u][8u + 2u * pair + 1u] = __float2bfloat16(e3);
    __syncthreads();
#endif
    #pragma unroll
    for (unsigned half = 0u; half < 2u; ++half) {
        const unsigned row = half * 8u + local_row;
        float sum = 0.0f;
        #pragma unroll
        for (unsigned b = 0u; b < 4u; ++b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const float gate = __bfloat162float(gates[b][threadIdx.x & 15u][row]);
#else
            const unsigned r = b * 2048u + feature;
            const unsigned srow = r >> 7;
            float d_lo = 0.0f, d_hi = 0.0f;
            for (unsigned k = 0u; k < 128u; ++k) {
                __nv_fp8_e4m3 v; v.__x = weights[r * 256u + k];
                d_lo = fmaf(static_cast<float>(v), __bfloat162float(input[row * 256u + k]), d_lo);
            }
            for (unsigned k = 128u; k < 256u; ++k) {
                __nv_fp8_e4m3 v; v.__x = weights[r * 256u + k];
                d_hi = fmaf(static_cast<float>(v), __bfloat162float(input[row * 256u + k]), d_hi);
            }
            const float gate = __bfloat162float(
                __float2bfloat16(d_lo * scales[srow * 2u] + d_hi * scales[srow * 2u + 1u])
            );
#endif
            sum = fmaf(sigmoid_f32(gate), __bfloat162float(normalized[(row * 4u + b) * 2048u + feature]), sum);
        }
        output[row * 2048u + feature] = __float2bfloat16(sum * 0.25f);
    }
}

// 8-row FP8 Block-128 HyperConnections branch-gate projection + residual mix (`M = 8`).
// Grid: [128, 1, 1], Block: [128, 1, 1].
extern "C" __global__ void ion_hc_upmix8_fp8(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ normalized,
    __nv_bfloat16* __restrict__ output
) {
    const unsigned feature = blockIdx.x * 16u + (threadIdx.x & 15u);
    const unsigned row = threadIdx.x >> 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x & 31u, branch = threadIdx.x >> 5;
    const unsigned group = lane >> 2, pair = lane & 3u;
    const uint8_t* tile = weights + (branch * 2048u + blockIdx.x * 16u + group) * 256u;
    const unsigned scale_row = branch * 16u + (blockIdx.x >> 3);
    const float sc0 = scales[scale_row * 2u];
    const float sc1 = scales[scale_row * 2u + 1u];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (unsigned blk = 0u; blk < 2u; ++blk) {
        float td0 = 0.0f, td1 = 0.0f, td2 = 0.0f, td3 = 0.0f;
        const unsigned k0 = blk * 128u;
        #pragma unroll
        for (unsigned k = 0u; k < 128u; k += 32u) {
            const unsigned offset = k0 + k + pair * 8u;
            const uint2 wa = *reinterpret_cast<const uint2*>(tile + offset);
            const uint2 wb = *reinterpret_cast<const uint2*>(tile + 8u * 256u + offset);
            const unsigned p0 = hc_fp8_pair(wa.x), q0 = hc_fp8_pair(wb.x);
            const unsigned p1 = hc_fp8_pair(wa.x >> 16), q1 = hc_fp8_pair(wb.x >> 16);
            const unsigned p2 = hc_fp8_pair(wa.y), q2 = hc_fp8_pair(wb.y);
            const unsigned p3 = hc_fp8_pair(wa.y >> 16), q3 = hc_fp8_pair(wb.y >> 16);
            const uint4 b = *reinterpret_cast<const uint4*>(input + group * 256u + offset);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(td0), "+f"(td1), "+f"(td2), "+f"(td3)
                : "r"(p0), "r"(q0), "r"(p1), "r"(q1), "r"(b.x), "r"(b.y));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(td0), "+f"(td1), "+f"(td2), "+f"(td3)
                : "r"(p2), "r"(q2), "r"(p3), "r"(q3), "r"(b.z), "r"(b.w));
        }
        const float sc = (blk == 0u) ? sc0 : sc1;
        d0 = fmaf(td0, sc, d0);
        d1 = fmaf(td1, sc, d1);
        d2 = fmaf(td2, sc, d2);
        d3 = fmaf(td3, sc, d3);
    }
    __shared__ __nv_bfloat16 gates[4][16][10];
    gates[branch][group][2u * pair] = __float2bfloat16(d0);
    gates[branch][group][2u * pair + 1u] = __float2bfloat16(d1);
    gates[branch][group + 8u][2u * pair] = __float2bfloat16(d2);
    gates[branch][group + 8u][2u * pair + 1u] = __float2bfloat16(d3);
    __syncthreads();
#endif
    float sum = 0.0f;
    #pragma unroll
    for (unsigned b = 0u; b < 4u; ++b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const float gate = __bfloat162float(gates[b][threadIdx.x & 15u][row]);
#else
        const unsigned r = b * 2048u + feature;
        const unsigned srow = r >> 7;
        float d_lo = 0.0f, d_hi = 0.0f;
        for (unsigned k = 0u; k < 128u; ++k) {
            __nv_fp8_e4m3 v; v.__x = weights[r * 256u + k];
            d_lo = fmaf(static_cast<float>(v), __bfloat162float(input[row * 256u + k]), d_lo);
        }
        for (unsigned k = 128u; k < 256u; ++k) {
            __nv_fp8_e4m3 v; v.__x = weights[r * 256u + k];
            d_hi = fmaf(static_cast<float>(v), __bfloat162float(input[row * 256u + k]), d_hi);
        }
        const float gate = __bfloat162float(
            __float2bfloat16(d_lo * scales[srow * 2u] + d_hi * scales[srow * 2u + 1u])
        );
#endif
        sum = fmaf(sigmoid_f32(gate), __bfloat162float(normalized[(row * 4u + b) * 2048u + feature]), sum);
    }
    output[row * 2048u + feature] = __float2bfloat16(sum * 0.25f);
}
