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

// Vectorized 8-warp, 2-row-shared causal attention for DFlash2.
// Grid: [4, 16, 1] (4 row pairs x 16 Q heads), Block: [256, 1, 1] (8 warps).
extern "C" __global__ void ion_dflash_attn(
    const bf16* qkv, const bf16* keys, const bf16* values, bf16* out, uint32_t pos, const uint32_t* dynamic_pos
) {
    if (dynamic_pos) pos = *dynamic_pos;
    constexpr int warps = 8;
    const int row0 = blockIdx.x * 2, row1 = row0 + 1;
    const int qh = blockIdx.y, kh = qh >> 3;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int dim0 = lane * 4;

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

    const int committed0 = min(pos, uint32_t(window - row0 - 1));
    const int committed1 = min(pos, uint32_t(window - row1 - 1));
    if (committed0 > committed1 && warp == 0) {
        const int slot = (pos - committed0) & (window - 1);
        float kv[4], vv[4];
        load_bf16x4(keys + slot * kv_width + kh * head + dim0, kv);
        load_bf16x4(values + slot * kv_width + kh * head + dim0, vv);
        dflash_attn_accum(q0, kv, vv, val0, max0, mass0);
    }
    const uint32_t ring_base = pos - uint32_t(committed1);
    for (int i = warp; i < committed1; i += warps) {
        const int slot = int((ring_base + uint32_t(i)) & uint32_t(window - 1));
        float kv[4], vv[4];
        load_bf16x4(keys + slot * kv_width + kh * head + dim0, kv);
        load_bf16x4(values + slot * kv_width + kh * head + dim0, vv);
        dflash_attn_accum(q0, kv, vv, val0, max0, mass0);
        dflash_attn_accum(q1, kv, vv, val1, max1, mass1);
    }
    for (int r = warp; r <= row1; r += warps) {
        const bf16* k_ptr = qkv + r * qkv_width + width + kh * head + dim0;
        float kv[4], vv[4];
        load_bf16x4(k_ptr, kv);
        load_bf16x4(k_ptr + kv_width, vv);
        if (r <= row0) {
            dflash_attn_accum(q0, kv, vv, val0, max0, mass0);
        }
        dflash_attn_accum(q1, kv, vv, val1, max1, mass1);
    }

    __shared__ float partial[warps][head], maxima[warps], masses[warps];
    auto write_row = [&](int row, const float (&val)[4], float maximum, float mass) {
        if (lane == 0) {
            maxima[warp] = maximum;
            masses[warp] = mass;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) partial[warp][dim0 + j] = val[j];
        __syncthreads();
        if (tid < head) {
            float max_all = maxima[0];
            #pragma unroll
            for (int w = 1; w < warps; ++w) max_all = fmaxf(max_all, maxima[w]);
            float numerator = 0.0f, denominator = 0.0f;
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                const float scale = __expf(maxima[w] - max_all);
                numerator = fmaf(scale, partial[w][tid], numerator);
                denominator = fmaf(scale, masses[w], denominator);
            }
            out[row * width + qh * head + tid] = __float2bfloat16_rn(numerator / denominator);
        }
        __syncthreads();
    };
    write_row(row0, val0, max0, mass0);
    write_row(row1, val1, max1, mass1);
}

extern "C" __global__ void ion_dflash_top16_tiles(
    const bf16* logits, uint32_t vocab, uint32_t* ids, float* scores
) {
    const int row = blockIdx.y, tile = blockIdx.x;
    logits += size_t(row) * vocab;
    const uint32_t start = tile * tile_size + threadIdx.x;
    unsigned long long keys[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t token = start + i * blockDim.x;
        keys[i] = token < vocab ? ranked(__bfloat162float(logits[token]), token) : 0;
    }
    const size_t dest = (row * gridDim.x + tile) * candidates;
    for (int rank = 0; rank < candidates; ++rank) {
        auto best = keys[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) if (keys[i] > best) best = keys[i];
        const auto winner = block_max(best);
        if (threadIdx.x == 0) {
            const uint32_t id = ~uint32_t(winner);
            ids[dest + rank] = id;
            scores[dest + rank] = winner ? __bfloat162float(logits[id]) : -CUDART_INF_F;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (keys[i] == winner) keys[i] = 0;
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

    const float inv_temp = 1.0f / fmaxf(tree_temp, 0.25f);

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
