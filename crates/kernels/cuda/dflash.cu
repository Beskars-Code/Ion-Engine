// BF16 DFlash2 for RadixArk/Qwen4-35B-A3B-Dflash2.
// Equations follow chenwainuo/qwen4_fast, csrc/kernels_dflash2.cuh and
// csrc/engine_iq.cu (Apache-2.0). All buffers here use Ion's native layouts.
// The stochastic walk follows CandidateSelector.sample_path in SGLang's
// python/sglang/srt/models/dflash.py, conditioning on the realized predecessor.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int width = 2048;
constexpr int head = 128;
constexpr int kv_width = 256;
constexpr int qkv_width = width + 2 * kv_width;
constexpr int window = 2048;
constexpr int block_rows = 8;
constexpr int selector_rank = 256;
constexpr int candidates = 16;
constexpr int tile_size = 1024;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

// Each CTA owns a single 128-element head. Round the normalized values to
// BF16 before full-dimensional NeoX RoPE, as in the trained draft model.
__device__ __forceinline__ void rotate_head(
    const bf16* input, const bf16* weight, bf16* output, uint32_t pos
) {
    const int d = threadIdx.x;
    const float x = __bfloat162float(input[d]);
    const float squares = warp_sum(x * x);
    __shared__ float sums[4];
    __shared__ float normalized[head];
    if ((d & 31) == 0) sums[d >> 5] = squares;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / head + 1e-6f);
    normalized[d] = __bfloat162float(__float2bfloat16_rn(x * inv * __bfloat162float(weight[d])));
    __syncthreads();
    const float freq = exp2f(-float(d & 63) * (23.253496664211536f / 64.0f));
    float sine, cosine;
    __sincosf(float(pos) * freq, &sine, &cosine);
    const float partner = d < head / 2 ? -normalized[d + head / 2] : normalized[d - head / 2];
    output[d] = __float2bfloat16_rn(normalized[d] * cosine + partner * sine);
}

// A sortable key keeps tied BF16 logits in ascending vocabulary-id order.
// Reserve zero for padding even when the real logit is minus infinity.
__device__ __forceinline__ unsigned long long ranked(float score, uint32_t id) {
    const uint32_t bits = __float_as_uint(score == 0.0f ? 0.0f : score);
    const uint32_t ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    return (static_cast<unsigned long long>(ordered) << 32) | ~id;
}

__device__ __forceinline__ unsigned long long warp_max(unsigned long long value) {
    for (int offset = 16; offset; offset >>= 1) {
        const auto other = __shfl_xor_sync(0xffffffffu, value, offset);
        if (other > value) value = other;
    }
    return value;
}

__device__ __forceinline__ unsigned long long block_max(unsigned long long value) {
    __shared__ unsigned long long maxima[8];
    value = warp_max(value);
    const int lane = threadIdx.x & 31;
    if (lane == 0) maxima[threadIdx.x >> 5] = value;
    __syncthreads();
    value = lane < 8 ? maxima[lane] : 0;
    value = warp_max(value);
    __syncthreads();
    return value;
}

__device__ __forceinline__ uint32_t warp_max_key(uint32_t value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, value);
#else
    return static_cast<uint32_t>(warp_max(value));
#endif
}
} // namespace

extern "C" __global__ void ion_dflash_copy_tap(
    const bf16* x, bf16* taps, uint32_t hidden, uint32_t tap_index
) {
    const size_t row = blockIdx.x;
    const uint32_t d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d < hidden) taps[(row * 5 + tap_index) * hidden + d] = x[row * hidden + d];
}

// The driver copies scalar launch arguments immediately. Graphs consume this
// stream-ordered device buffer without retaining any caller-owned host pointer.
extern "C" __global__ void ion_dflash_set_params(uint32_t* params, uint32_t pos, uint32_t anchor) {
    params[0] = pos;
    params[1] = anchor;
}

struct DflashTreeParams {
    uint32_t pos;
    uint32_t anchor;
    uint32_t sam_len;
    uint32_t conv_k;
    uint32_t ple_k;
    uint32_t ple_dilation;
    float tree_temp;
    uint16_t root_width;
    uint16_t branch_width;
    uint64_t sample_seed;
    uint32_t sam_tokens[8];
};
static_assert(sizeof(DflashTreeParams) == 72);

struct DflashTreeVerifyMeta {
    uint32_t node_depths[16];
    uint32_t ancestor_masks[16];
    int32_t gdn_parent[16];
    int32_t gdn_save_slot[16];
    int32_t gdn_load_slot[16];
    int32_t conv_anc[16][3];
    int32_t ple_anc[16][4];
};
static_assert(sizeof(DflashTreeVerifyMeta) == 768);

extern "C" __global__ void ion_dflash_set_tree_params(
    DflashTreeParams* dst, DflashTreeParams val
) {
    *dst = val;
}

struct DflashSampleParams {
    uint32_t pos, anchor;
    float temperature;
    uint32_t padding;
    uint64_t seed, draws;
};

struct DflashProposal {
    uint32_t token, ids[16];
    float probs[16];
};
static_assert(sizeof(DflashSampleParams) == 32 && sizeof(DflashProposal) == 132);

extern "C" __global__ void ion_dflash_proposal_params(
    DflashSampleParams* p, uint32_t pos, uint32_t anchor, float temperature, uint64_t seed, uint64_t draws
) {
    *p = {pos, anchor, temperature, 0, seed, draws};
}

// One independent proposal uniform per generated position, in a domain
// separate from the target accept, residual and ordinary sampling draws.
__device__ double dflash_uniform(uint64_t seed, uint64_t draw) {
    uint64_t x = (seed + draw * 0xBF58476D1CE4E5B9ULL) ^ 0xDA24B49168C30E57ULL;
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return (static_cast<double>((x ^ (x >> 31)) >> 12) + 0.5) * 0x1p-52;
}

extern "C" __global__ void ion_dflash_embed(
    uint32_t anchor, const uint32_t* dynamic_anchor, const bf16* embedding, bf16* out
) {
    const int row = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    const uint32_t token = row == 0 ? (dynamic_anchor ? *dynamic_anchor : anchor) : 248077;
    out[row * width + d] = embedding[size_t(token) * width + d];
}

extern "C" __global__ void ion_dflash_conv(
    const bf16* x, const bf16* coeffs, const bf16* base, bf16* out, uint32_t side
) {
    const int row = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    constexpr int groups = width / 16;
    const bf16* delta = coeffs + row * 4 * groups + side * 2 * groups + d / 16;
    const bf16* weights = base + side * 2 * width + d;
    float value = (__bfloat162float(weights[0]) + __bfloat162float(delta[0]))
        * __bfloat162float(x[row * width + d]);
    if (row > 0) {
        value = fmaf(__bfloat162float(weights[width]) + __bfloat162float(delta[groups]),
                     __bfloat162float(x[(row - 1) * width + d]), value);
    }
    out[row * width + d] = __float2bfloat16_rn(value);
}

extern "C" __global__ void ion_dflash_ctx_store(
    const bf16* kv, const bf16* norm, bf16* keys, bf16* values, uint32_t pos, const uint32_t* dynamic_pos
) {
    if (dynamic_pos) pos += *dynamic_pos;
    // When a single commit covers more than one window only its last window
    // survives. Launching one CTA per surviving row avoids aliased writes.
    const size_t row = blockIdx.x;
    const int h = blockIdx.y, d = threadIdx.x;
    const size_t slot = (pos + row) % window;
    const bf16* source = kv + row * (2 * kv_width) + h * head;
    const size_t dest = slot * kv_width + h * head;
    rotate_head(source, norm, keys + dest, pos + static_cast<uint32_t>(row));
    values[dest + d] = source[kv_width + d];
}

extern "C" __global__ void ion_dflash_qk_rope(
    bf16* qkv, const bf16* q_norm, const bf16* k_norm, uint32_t pos, const uint32_t* dynamic_pos
) {
    if (dynamic_pos) pos = *dynamic_pos;
    const int row = blockIdx.x, h = blockIdx.y;
    bf16* data = qkv + row * qkv_width + h * head;
    rotate_head(data, h < 16 ? q_norm : k_norm, data, pos + row);
}

__device__ __forceinline__ void load_bf16x4(const bf16* ptr, float (&dst)[4]) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 a = __bfloat1622float2(p[0]);
    float2 b = __bfloat1622float2(p[1]);
    dst[0] = a.x;
    dst[1] = a.y;
    dst[2] = b.x;
    dst[3] = b.y;
}

__device__ __forceinline__ void dflash_attn_accum(
    const float (&q)[4], const float (&k)[4], const float (&v)[4],
    float (&val)[4], float& maximum, float& mass
) {
    float dot = fmaf(q[0], k[0], fmaf(q[1], k[1], fmaf(q[2], k[2], q[3] * k[3])));
    const float score = warp_sum(dot);
    const float next_max = fmaxf(maximum, score);
    const float keep = __expf(maximum - next_max);
    const float add = __expf(score - next_max);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        val[j] = fmaf(keep, val[j], add * v[j]);
    mass = fmaf(keep, mass, add);
    maximum = next_max;
}

// GQA-8 shared + 16-way split-KV causal attention for DFlash2.
// Grid: [2_kv_heads, 4_row_pairs, 16_splits] (128 CTAs), Block: [256, 1, 1] (8 warps = 8 Q heads).
// Each warp handles one Q head of `kh` for `(row0, row1)`, sharing SMEM loads of 8 K/V tokens
// across all 8 Q heads (8x fewer KV DRAM reads + 16x split-KV parallelism).
constexpr int DFLASH_ATTN_SPLITS = 16;

__device__ __forceinline__ void unpack_uint2_bf16x4(uint2 raw, float (&dst)[4]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 a = __bfloat1622float2(p[0]);
    float2 b = __bfloat1622float2(p[1]);
    dst[0] = a.x;
    dst[1] = a.y;
    dst[2] = b.x;
    dst[3] = b.y;
}

extern "C" __global__ __launch_bounds__(256) void ion_dflash_attn_split(
    const bf16* qkv, const bf16* keys, const bf16* values, float* partial, uint32_t pos, const uint32_t* dynamic_pos
) {
    if (dynamic_pos) pos = *dynamic_pos;
    constexpr int num_heads = 16;
    constexpr int num_rows = 8;
    const int kh = blockIdx.x;
    const int row0 = blockIdx.y * 2, row1 = row0 + 1;
    const int split = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = kh * 8 + warp;
    const int dim0 = lane * 4;

    const int committed0 = min(pos, uint32_t(window - row0 - 1));
    const int committed1 = min(pos, uint32_t(window - row1 - 1));
    const int per_split = (committed1 + DFLASH_ATTN_SPLITS - 1) / DFLASH_ATTN_SPLITS;
    const int first = min(committed1, split * per_split);
    const int end = min(committed1, first + per_split);

    constexpr size_t o_total = size_t(num_rows) * num_heads * DFLASH_ATTN_SPLITS * head;
    constexpr size_t ml_total = size_t(num_rows) * num_heads * DFLASH_ATTN_SPLITS;
    float* partial_o = partial;
    float* partial_m = partial + o_total;
    float* partial_l = partial_m + ml_total;

    if (first >= end && split != 0) {
        if (lane == 0) {
            const size_t s0 = (size_t(row0) * num_heads + qh) * DFLASH_ATTN_SPLITS + split;
            const size_t s1 = (size_t(row1) * num_heads + qh) * DFLASH_ATTN_SPLITS + split;
            partial_m[s0] = -CUDART_INF_F;
            partial_l[s0] = 0.0f;
            partial_m[s1] = -CUDART_INF_F;
            partial_l[s1] = 0.0f;
        }
        return;
    }

    float q0[4], q1[4];
    load_bf16x4(qkv + row0 * qkv_width + qh * head + dim0, q0);
    load_bf16x4(qkv + row1 * qkv_width + qh * head + dim0, q1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] *= 0.08838834765f;
        q1[i] *= 0.08838834765f;
    }

    float val0[4] = {}, val1[4] = {};
    float max0 = -CUDART_INF_F, mass0 = 0.0f;
    float max1 = -CUDART_INF_F, mass1 = 0.0f;

    __shared__ uint2 s_k[8][32];
    __shared__ uint2 s_v[8][32];

    const uint32_t ring_base = pos - uint32_t(committed1);
    for (int base = first; base < end; base += 8) {
        const int cnt = min(8, end - base);
        if (warp < cnt) {
            const int slot = int((ring_base + uint32_t(base + warp)) & uint32_t(window - 1));
            s_k[warp][lane] = __ldg(reinterpret_cast<const uint2*>(keys + slot * kv_width + kh * head) + lane);
            s_v[warp][lane] = __ldg(reinterpret_cast<const uint2*>(values + slot * kv_width + kh * head) + lane);
        }
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            float kv[4], vv[4];
            unpack_uint2_bf16x4(s_k[t][lane], kv);
            unpack_uint2_bf16x4(s_v[t][lane], vv);
            dflash_attn_accum(q0, kv, vv, val0, max0, mass0);
            dflash_attn_accum(q1, kv, vv, val1, max1, mass1);
        }
        __syncthreads();
    }

    if (split == 0) {
        if (committed0 > committed1) {
            const int slot = (pos - committed0) & (window - 1);
            float kv[4], vv[4];
            load_bf16x4(keys + slot * kv_width + kh * head + dim0, kv);
            load_bf16x4(values + slot * kv_width + kh * head + dim0, vv);
            dflash_attn_accum(q0, kv, vv, val0, max0, mass0);
        }
        for (int r = 0; r <= row1; ++r) {
            const bf16* k_ptr = qkv + r * qkv_width + width + kh * head + dim0;
            float kv[4], vv[4];
            load_bf16x4(k_ptr, kv);
            load_bf16x4(k_ptr + kv_width, vv);
            if (r <= row0) {
                dflash_attn_accum(q0, kv, vv, val0, max0, mass0);
            }
            dflash_attn_accum(q1, kv, vv, val1, max1, mass1);
        }
    }

    const size_t s0 = (size_t(row0) * num_heads + qh) * DFLASH_ATTN_SPLITS + split;
    const size_t s1 = (size_t(row1) * num_heads + qh) * DFLASH_ATTN_SPLITS + split;
    if (lane == 0) {
        partial_m[s0] = max0;
        partial_l[s0] = mass0;
        partial_m[s1] = max1;
        partial_l[s1] = mass1;
    }
    *reinterpret_cast<float4*>(partial_o + s0 * head + dim0) = make_float4(val0[0], val0[1], val0[2], val0[3]);
    *reinterpret_cast<float4*>(partial_o + s1 * head + dim0) = make_float4(val1[0], val1[1], val1[2], val1[3]);
}

// Grid: [8_rows, 16_q_heads, 1], Block: [128, 1, 1].
extern "C" __global__ __launch_bounds__(128) void ion_dflash_attn_combine(
    const float* partial, bf16* out
) {
    constexpr int num_heads = 16;
    constexpr int num_rows = 8;
    constexpr size_t o_total = size_t(num_rows) * num_heads * DFLASH_ATTN_SPLITS * head;
    constexpr size_t ml_total = size_t(num_rows) * num_heads * DFLASH_ATTN_SPLITS;
    const float* partial_o = partial;
    const float* partial_m = partial + o_total;
    const float* partial_l = partial_m + ml_total;

    const int row = blockIdx.x;
    const int qh = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = (size_t(row) * num_heads + qh) * DFLASH_ATTN_SPLITS;

    float m_max = -CUDART_INF_F;
    float l_sum = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < DFLASH_ATTN_SPLITS; ++s) {
        const float l_s = partial_l[base + s];
        if (l_s <= 0.0f) continue;
        const float m_s = partial_m[base + s];
        const float o_s = partial_o[(base + s) * head + d];
        const float next_max = fmaxf(m_max, m_s);
        const float keep = (l_sum > 0.0f) ? __expf(m_max - next_max) : 0.0f;
        const float add = __expf(m_s - next_max);
        acc = fmaf(keep, acc, add * o_s);
        l_sum = fmaf(keep, l_sum, add * l_s);
        m_max = next_max;
    }
    out[row * width + qh * head + d] = __float2bfloat16_rn(acc / l_sum);
}

extern "C" __global__ void ion_dflash_top16_tiles(
    const bf16* logits, uint32_t vocab, uint32_t* ids, float* scores
) {
    const int row = blockIdx.y, tile = blockIdx.x;
    logits += size_t(row) * vocab;
    const uint32_t start = tile * tile_size;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t keys[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t offset = threadIdx.x + i * blockDim.x;
        const uint32_t token = start + offset;
        keys[i] = token < vocab
            ? (uint32_t(ranked(__bfloat162float(logits[token]), token) >> 48) << 10)
                + tile_size - offset
            : 0;
    }

    __shared__ uint32_t warp_keys[8][candidates];
    for (int rank = 0; rank < candidates; ++rank) {
        uint32_t best = keys[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) best = max(best, keys[i]);
        const uint32_t winner = warp_max_key(best);
        if (lane == 0) warp_keys[warp][rank] = winner;
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (keys[i] == winner) keys[i] = 0;
    }
    __syncthreads();

    if (warp != 0) return;
    const size_t dest = (row * gridDim.x + tile) * candidates;
    int rank = 0;
    uint32_t key = lane < 8 ? warp_keys[lane][0] : 0;
    for (int i = 0; i < candidates; ++i) {
        const uint32_t winner = warp_max_key(key);
        if (lane == 0) {
            const uint32_t id = start + (tile_size - 1) - ((winner - 1) & (tile_size - 1));
            ids[dest + i] = winner ? id : UINT32_MAX;
            scores[dest + i] = winner ? __bfloat162float(logits[id]) : -CUDART_INF_F;
        }
        if (winner != 0 && key == winner && i + 1 < candidates) {
            key = warp_keys[lane][++rank];
        }
    }
}

// Merge sorted per-tile lists. Each of the 243 tiles in the checkpoint's
// vocabulary has its own thread. Only the winning list advances each round.
extern "C" __global__ void ion_dflash_top16_merge(
    const uint32_t* tile_ids, const float* tile_scores, uint32_t tiles, uint32_t* ids, float* scores
) {
    const int row = blockIdx.x, tile = threadIdx.x;
    const size_t start = (size_t(row) * tiles + tile) * candidates;
    int rank = 0;
    for (int i = 0; i < candidates; ++i) {
        unsigned long long key = 0;
        if (tile < tiles && tile_ids[start + rank] != UINT32_MAX)
            key = ranked(tile_scores[start + rank], tile_ids[start + rank]);
        const auto winner = block_max(key);
        if (key == winner && key != 0) {
            ids[row * candidates + i] = tile_ids[start + rank];
            scores[row * candidates + i] = tile_scores[start + rank];
            ++rank;
        }
    }
}

template<bool sampled>
__device__ __forceinline__ void dflash_select_path(
    uint32_t anchor, const uint32_t* dynamic_anchor, const uint32_t* ids, const float* unary, const bf16* projected,
    const bf16* predecessor, const bf16* successor, uint32_t* block,
    const DflashSampleParams* params, DflashProposal* proposals
) {
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float conditioned[selector_rank], scores[candidates];
    __shared__ uint32_t previous;
    if (threadIdx.x == 0) block[0] = previous = dynamic_anchor ? *dynamic_anchor : anchor;
    __syncthreads();
    for (int row = 0; row < block_rows - 1; ++row) {
        if (threadIdx.x < selector_rank) {
            const int d = threadIdx.x;
            conditioned[d] = __bfloat162float(predecessor[size_t(previous) * selector_rank + d])
                * __bfloat162float(projected[row * selector_rank + d]);
        }
        __syncthreads();
        const int i = row * candidates + c;
        const bf16* code = successor + size_t(ids[i]) * selector_rank;
        float sum = 0.0f;
        #pragma unroll
        for (int d = lane; d < selector_rank; d += 32)
            sum = fmaf(conditioned[d], __bfloat162float(code[d]), sum);
        sum = warp_sum(sum);
        if (lane == 0) scores[c] = unary[i] + sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int j = 1; j < candidates; ++j) if (scores[j] > scores[best]) best = j;
            if constexpr (sampled) {
                auto& q = proposals[row];
                const float peak = scores[best];
                const float temperature = fmaxf(params->temperature, 1.e-5f);
                float total = 0.f;
                for (int j = 0; j < candidates; ++j) {
                    q.ids[j] = ids[row * candidates + j];
                    scores[j] = expf((scores[j] - peak) / temperature);
                    total += scores[j];
                }
                double mass = 0.0;
                for (int j = 0; j < candidates; ++j) {
                    q.probs[j] = scores[j] / total;
                    mass += q.probs[j];
                }
                // Sample the FP32 masses actually passed to target verification.
                const double u = fmin(dflash_uniform(params->seed, params->draws + row + 1) * mass, nextafter(mass, 0.0));
                double cumulative = 0.0;
                for (int j = 0; j < candidates; ++j) {
                    cumulative += q.probs[j];
                    if (u < cumulative) { best = j; break; }
                }
                q.token = q.ids[best];
            }
            block[row + 1] = previous = ids[row * candidates + best];
        }
        __syncthreads();
    }
}

extern "C" __global__ void ion_dflash_select(
    uint32_t anchor, const uint32_t* dynamic_anchor, const uint32_t* ids, const float* unary,
    const bf16* projected, const bf16* predecessor, const bf16* successor, uint32_t* block
) {
    dflash_select_path<false>(anchor, dynamic_anchor, ids, unary, projected, predecessor, successor,
                              block, nullptr, nullptr);
}

extern "C" __global__ void ion_dflash_select_sample(
    uint32_t anchor, const uint32_t* dynamic_anchor, const uint32_t* ids, const float* unary,
    const bf16* projected, const bf16* predecessor, const bf16* successor, uint32_t* block,
    const DflashSampleParams* params, DflashProposal* proposals
) {
    dflash_select_path<true>(anchor, dynamic_anchor, ids, unary, projected, predecessor, successor,
                             block, params, proposals);
}

// Dynamic 16-node best-first speculative tree selector over DFlash2's already-computed
// top-16 unary logits and bigram selector tables (Stage 2b, ~25 us inside the draft graph).
// Allocates deeper spines on high-confidence tokens and wider branching on uncertain tokens.
// Grid: [1, 1, 1], Block: [512, 1, 1] (16 warps, one per top-16 candidate).
extern "C" __global__ void ion_dflash_select_tree(
    uint32_t anchor, const uint32_t* dynamic_anchor, const uint32_t* ids, const float* unary,
    const bf16* projected, const bf16* predecessor, const bf16* successor,
    uint32_t* out_tokens, int32_t* out_parents, float tree_temp
) {
    constexpr int max_nodes = 16;
    constexpr int max_frontier = 64;
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;

    __shared__ float conditioned[selector_rank], scores[candidates];
    __shared__ uint32_t node_tok[max_nodes], node_depth[max_nodes];
    __shared__ int32_t node_parent[max_nodes];
    __shared__ float node_logp[max_nodes];
    __shared__ uint32_t f_tok[max_frontier];
    __shared__ int32_t f_parent[max_frontier];
    __shared__ float f_logp[max_frontier];
    __shared__ int f_size, expand_idx;

    if (threadIdx.x == 0) {
        node_tok[0] = dynamic_anchor ? *dynamic_anchor : anchor;
        node_parent[0] = -1;
        node_depth[0] = 0;
        node_logp[0] = 0.0f;
        f_size = 0;
        expand_idx = 0;
    }
    __syncthreads();

    const float inv_temp = 1.0f / fmaxf(tree_temp, 0x1p-126f);

    for (int step = 0; step < max_nodes - 1; ++step) {
        const int u = expand_idx;
        if (u >= 0) {
            const uint32_t row = node_depth[u];
            const uint32_t prev_tok = node_tok[u];
            if (threadIdx.x < selector_rank) {
                const int d = threadIdx.x;
                conditioned[d] = __bfloat162float(predecessor[size_t(prev_tok) * selector_rank + d])
                    * __bfloat162float(projected[size_t(row) * selector_rank + d]);
            }
            __syncthreads();

            const int i = int(row) * candidates + c;
            const bf16* code = successor + size_t(ids[i]) * selector_rank;
            float sum = 0.0f;
            #pragma unroll
            for (int d = lane; d < selector_rank; d += 32) {
                sum = fmaf(conditioned[d], __bfloat162float(code[d]), sum);
            }
            sum = warp_sum(sum);
            if (lane == 0) scores[c] = unary[i] + sum;
            __syncthreads();

            if (threadIdx.x == 0) {
                float peak = scores[0];
                for (int j = 1; j < candidates; ++j) peak = fmaxf(peak, scores[j]);
                float total = 0.0f;
                for (int j = 0; j < candidates; ++j) {
                    total += expf((scores[j] - peak) * inv_temp);
                }
                const float lse = peak + logf(fmaxf(total, 1e-30f)) / inv_temp;
                const int branch_cap = (u == 0) ? 6 : 4;
                const float base_lp = node_logp[u];
                bool picked[candidates] = {};
                for (int b = 0; b < branch_cap && f_size < max_frontier; ++b) {
                    int best = -1;
                    float best_s = -CUDART_INF_F;
                    for (int j = 0; j < candidates; ++j) {
                        if (!picked[j] && scores[j] > best_s) {
                            best_s = scores[j];
                            best = j;
                        }
                    }
                    if (best < 0) break;
                    picked[best] = true;
                    const float lp = base_lp + (best_s - lse) * inv_temp;
                    f_tok[f_size] = ids[int(row) * candidates + best];
                    f_parent[f_size] = u;
                    f_logp[f_size] = lp;
                    ++f_size;
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            int best_f = 0;
            for (int f = 1; f < f_size; ++f) {
                if (f_logp[f] > f_logp[best_f]) best_f = f;
            }
            const int dst = step + 1;
            const int32_t p = f_parent[best_f];
            node_tok[dst] = f_tok[best_f];
            node_parent[dst] = p;
            node_depth[dst] = node_depth[p] + 1;
            node_logp[dst] = f_logp[best_f];
            // Swap-remove popped frontier entry.
            --f_size;
            if (best_f < f_size) {
                f_tok[best_f] = f_tok[f_size];
                f_parent[best_f] = f_parent[f_size];
                f_logp[best_f] = f_logp[f_size];
            }
            expand_idx = (dst < max_nodes - 1 && node_depth[dst] < (block_rows - 1)) ? dst : -1;
        }
        __syncthreads();
    }

    if (threadIdx.x < max_nodes) {
        out_tokens[threadIdx.x] = node_tok[threadIdx.x];
        out_parents[threadIdx.x] = node_parent[threadIdx.x];
    }
}

namespace {
__device__ __forceinline__ void dfs_order_tree16(
    const uint32_t* raw_tok, const int32_t* raw_par, int n,
    uint32_t* dfs_tok, int32_t* dfs_par, uint32_t* dfs_dep, uint32_t* dfs_mask
) {
    uint8_t children[16][16];
    uint8_t child_cnt[16];
    for (int i = 0; i < 16; ++i) child_cnt[i] = 0;
    for (int i = 1; i < n; ++i) {
        int p = raw_par[i];
        children[p][child_cnt[p]++] = static_cast<uint8_t>(i);
    }
    int stack_raw[16];
    int32_t stack_par[16];
    uint32_t stack_dep[16];
    uint32_t stack_mask[16];
    int sp = 0;
    stack_raw[sp] = 0;
    stack_par[sp] = -1;
    stack_dep[sp] = 0u;
    stack_mask[sp] = 0u;
    ++sp;
    int out_n = 0;
    while (sp > 0) {
        --sp;
        int r = stack_raw[sp];
        int32_t np = stack_par[sp];
        uint32_t dep = stack_dep[sp];
        uint32_t pmask = stack_mask[sp];
        int ni = out_n++;
        dfs_tok[ni] = raw_tok[r];
        dfs_par[ni] = np;
        dfs_dep[ni] = dep;
        uint32_t mask = pmask | (1u << ni);
        dfs_mask[ni] = mask;
        for (int k = static_cast<int>(child_cnt[r]) - 1; k >= 0; --k) {
            stack_raw[sp] = static_cast<int>(children[r][k]);
            stack_par[sp] = ni;
            stack_dep[sp] = dep + 1u;
            stack_mask[sp] = mask;
            ++sp;
        }
    }
}
} // namespace

// Zero-sync fused DFlash2 tree selector + optional SAM branch merge + DFS ordering +
// direct target `TreeVerifyMeta` / `token_ids` / `decode_pos` / `sample_seed` population.
// Eliminates the mid-step host roundtrip so target Layers 0..ple_split launch immediately.
// Grid: [1, 1, 1], Block: [512, 1, 1].
extern "C" __global__ void ion_dflash_select_tree_verify(
    const DflashTreeParams* tparams, const uint32_t* ids, const float* unary,
    const bf16* projected, const bf16* predecessor, const bf16* successor,
    uint32_t* out_tokens, int32_t* out_parents,
    uint32_t* target_token_ids, uint32_t* target_decode_pos,
    DflashTreeVerifyMeta* target_meta, uint64_t* target_sample_seed
) {
    constexpr int max_nodes = 16;
    constexpr int max_frontier = 64;
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;

    __shared__ float conditioned[selector_rank], scores[candidates];
    __shared__ uint4 s_succ[candidates][selector_rank / 8];
    __shared__ int cached_succ_row;
    __shared__ uint32_t node_tok[max_nodes], node_depth[max_nodes];
    __shared__ int32_t node_parent[max_nodes];
    __shared__ float node_logp[max_nodes];
    __shared__ uint32_t f_tok[max_frontier];
    __shared__ int32_t f_parent[max_frontier];
    __shared__ float f_logp[max_frontier];
    __shared__ int f_size, expand_idx;

    if (threadIdx.x == 0) {
        node_tok[0] = tparams->anchor;
        node_parent[0] = -1;
        node_depth[0] = 0;
        node_logp[0] = 0.0f;
        f_size = 0;
        expand_idx = 0;
        cached_succ_row = -1;
    }
    __syncthreads();

    const float inv_temp = 1.0f / fmaxf(tparams->tree_temp, 0x1p-126f);

    for (int step = 0; step < max_nodes - 1; ++step) {
        const int u = expand_idx;
        if (u >= 0) {
            const uint32_t row = node_depth[u];
            const uint32_t prev_tok = node_tok[u];
            // Coalesced 128-bit load of `predecessor[prev_tok]` (32 lanes x 8 BF16 = 256).
            if (c == 0) {
                const uint4 p4 = reinterpret_cast<const uint4*>(
                    predecessor + size_t(prev_tok) * selector_rank
                )[lane];
                const uint4 pr4 = reinterpret_cast<const uint4*>(
                    projected + size_t(row) * selector_rank
                )[lane];
                const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&p4);
                const __nv_bfloat162* prp = reinterpret_cast<const __nv_bfloat162*>(&pr4);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 a = __bfloat1622float2(pp[k]);
                    float2 b = __bfloat1622float2(prp[k]);
                    conditioned[lane * 8 + k * 2] = a.x * b.x;
                    conditioned[lane * 8 + k * 2 + 1] = a.y * b.y;
                }
            }
            // Cache this depth's 16 successor rows in SMEM using coalesced 128-bit loads.
            if (int(row) != cached_succ_row) {
                const int i = int(row) * candidates + c;
                s_succ[c][lane] = reinterpret_cast<const uint4*>(
                    successor + size_t(ids[i]) * selector_rank
                )[lane];
            }
            __syncthreads();
            if (threadIdx.x == 0) cached_succ_row = int(row);

            const int i = int(row) * candidates + c;
            const uint4 sc4 = s_succ[c][lane];
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sc4);
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 sv = __bfloat1622float2(sp[k]);
                sum = fmaf(conditioned[lane * 8 + k * 2], sv.x, sum);
                sum = fmaf(conditioned[lane * 8 + k * 2 + 1], sv.y, sum);
            }
            sum = warp_sum(sum);
            if (lane == 0) scores[c] = unary[i] + sum;
            __syncthreads();

            if (threadIdx.x == 0) {
                float peak = scores[0];
                for (int j = 1; j < candidates; ++j) peak = fmaxf(peak, scores[j]);
                float total = 0.0f;
                for (int j = 0; j < candidates; ++j) {
                    total += expf((scores[j] - peak) * inv_temp);
                }
                const float lse = peak + logf(fmaxf(total, 1e-30f)) / inv_temp;
                const int branch_cap = (u == 0) ? tparams->root_width : tparams->branch_width;
                const float base_lp = node_logp[u];
                bool picked[candidates] = {};
                for (int b = 0; b < branch_cap && f_size < max_frontier; ++b) {
                    int best = -1;
                    float best_s = -CUDART_INF_F;
                    for (int j = 0; j < candidates; ++j) {
                        if (!picked[j] && scores[j] > best_s) {
                            best_s = scores[j];
                            best = j;
                        }
                    }
                    if (best < 0) break;
                    picked[best] = true;
                    const float lp = base_lp + (best_s - lse) * inv_temp;
                    f_tok[f_size] = ids[int(row) * candidates + best];
                    f_parent[f_size] = u;
                    f_logp[f_size] = lp;
                    ++f_size;
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            int best_f = 0;
            for (int f = 1; f < f_size; ++f) {
                if (f_logp[f] > f_logp[best_f]) best_f = f;
            }
            const int dst = step + 1;
            const int32_t p = f_parent[best_f];
            node_tok[dst] = f_tok[best_f];
            node_parent[dst] = p;
            node_depth[dst] = node_depth[p] + 1;
            node_logp[dst] = f_logp[best_f];
            --f_size;
            if (best_f < f_size) {
                f_tok[best_f] = f_tok[f_size];
                f_parent[best_f] = f_parent[f_size];
                f_logp[best_f] = f_logp[f_size];
            }
            expand_idx = (dst < max_nodes - 1 && node_depth[dst] < (block_rows - 1)) ? dst : -1;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Merge SAM branch directly on best-first (descending `node_logp`, topological) order
        // BEFORE DFS ordering so high-probability depth-1 root siblings are never evicted.
        uint32_t raw_tok[max_nodes];
        int32_t raw_par[max_nodes];
        int raw_n = max_nodes;
        for (int i = 0; i < max_nodes; ++i) {
            raw_tok[i] = node_tok[i];
            raw_par[i] = node_parent[i];
        }

        const uint32_t sam_n = min(tparams->sam_len, 7u);
        if (sam_n > 0u) {
            int cur = 0;
            uint32_t matched = 0u;
            for (uint32_t s = 0u; s < sam_n; ++s) {
                const uint32_t want = tparams->sam_tokens[s];
                int found = -1;
                for (int i = cur + 1; i < max_nodes; ++i) {
                    if (node_parent[i] == cur && node_tok[i] == want) {
                        found = i;
                        break;
                    }
                }
                if (found < 0) break;
                cur = found;
                ++matched;
            }
            const uint32_t max_add = (node_depth[cur] < 7u) ? (7u - node_depth[cur]) : 0u;
            const uint32_t rem_len = min(sam_n - matched, max_add);
            if (rem_len > 0u) {
                const uint32_t budget = static_cast<uint32_t>(max_nodes) - rem_len;
                bool keep[max_nodes] = {};
                uint32_t kept = 0u;
                for (int a = cur; a >= 0; a = node_parent[a]) {
                    if (!keep[a]) {
                        keep[a] = true;
                        ++kept;
                    }
                }
                // `node_tok[0..max_nodes]` is already in descending `node_logp` topological order.
                for (int i = 0; i < max_nodes && kept < budget; ++i) {
                    if (!keep[i] && (node_parent[i] < 0 || keep[node_parent[i]])) {
                        keep[i] = true;
                        ++kept;
                    }
                }
                int remap[max_nodes];
                int mn = 0;
                for (int i = 0; i < max_nodes; ++i) {
                    if (keep[i]) {
                        remap[i] = mn;
                        raw_tok[mn] = node_tok[i];
                        raw_par[mn] = (node_parent[i] < 0) ? -1 : remap[node_parent[i]];
                        ++mn;
                    }
                }
                int32_t parent = remap[cur];
                for (uint32_t r = 0u; r < rem_len; ++r) {
                    raw_tok[mn] = tparams->sam_tokens[matched + r];
                    raw_par[mn] = parent;
                    parent = mn;
                    ++mn;
                }
                raw_n = mn;
            }
        }

        uint32_t dfs_tok[max_nodes];
        int32_t dfs_par[max_nodes];
        uint32_t dfs_dep[max_nodes];
        uint32_t dfs_mask[max_nodes];
        dfs_order_tree16(raw_tok, raw_par, raw_n, dfs_tok, dfs_par, dfs_dep, dfs_mask);

        const int gdn_hist = min(tparams->conv_k > 0u ? static_cast<int>(tparams->conv_k - 1u) : 0, 3);
        const int ple_taps = min(static_cast<int>(tparams->ple_k), 4);
        const int ple_dil = max(static_cast<int>(tparams->ple_dilation), 1);

        auto walk_back = [&](int node, int lag) -> int32_t {
            int cur = node;
            for (int st = 0; st < lag; ++st) {
                int32_t p = dfs_par[cur];
                if (p < 0) return -(lag - st);
                cur = p;
            }
            return cur;
        };

        *target_decode_pos = tparams->pos;
        if (target_sample_seed) *target_sample_seed = tparams->sample_seed;

        for (int i = 0; i < max_nodes; ++i) {
            out_tokens[i] = dfs_tok[i];
            out_parents[i] = dfs_par[i];
            target_token_ids[i] = dfs_tok[i];
            target_meta->node_depths[i] = dfs_dep[i];
            target_meta->ancestor_masks[i] = dfs_mask[i];
            target_meta->gdn_parent[i] = dfs_par[i];
            target_meta->gdn_save_slot[i] = -1;
            target_meta->gdn_load_slot[i] = -1;
            for (int j = 0; j < 3; ++j) {
                target_meta->conv_anc[i][j] = (j < gdn_hist) ? walk_back(i, gdn_hist - j) : -1;
            }
            for (int k = 0; k < 4; ++k) {
                target_meta->ple_anc[i][k] =
                    (k < ple_taps) ? walk_back(i, (ple_taps - 1 - k) * ple_dil) : -1;
            }
        }
    }
}
