
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "sample_rng.cuh"

__device__ __forceinline__ float block_reduce_sum(float val, float* s_sum, uint32_t tid) {
    s_sum[tid] = val;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    float total = s_sum[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ uint32_t block_reduce_u32(uint32_t val, uint32_t* s_cnt, uint32_t tid) {
    s_cnt[tid] = val;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_cnt[tid] += s_cnt[tid + stride];
        __syncthreads();
    }
    uint32_t total = s_cnt[0];
    __syncthreads();
    return total;
}

struct SparseProposal {
    uint32_t token, ids[16];
    float probs[16];
};

__device__ __forceinline__ double sparse_uniform(uint64_t seed, uint64_t domain) {
    return (static_cast<double>(splitmix64(seed ^ domain) >> 12) + 0.5) * 0x1p-52;
}

__device__ __forceinline__ double proposal_mass(const SparseProposal& q, uint32_t id) {
    double sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) if (q.ids[j] == id) sum += q.probs[j];
    return sum;
}

__device__ __forceinline__ void verify_sparse_row(const SparseProposal& q,
    const uint32_t* ids, const float* weights, uint32_t n, uint32_t greedy,
    uint64_t seed, uint32_t* out) {
    __shared__ double lane_mass[256], total_p, q_sum, threshold;
    __shared__ uint32_t owner;
    __shared__ int accepted;
    uint32_t t = threadIdx.x;
    double local = 0;
    for (uint32_t i = t; i < n; i += 256)
        if (weights[i] > 0) local += weights[i];
    lane_mass[t] = local;
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (t < stride) lane_mass[t] += lane_mass[t + stride];
        __syncthreads();
    }
    if (t == 0) {
        total_p = lane_mass[0];
        q_sum = 0;
        for (int j = 0; j < 16; ++j) q_sum += q.probs[j];
        double proposed_weight = 0;
        if (ids) {
            for (uint32_t j = 0; j < n; ++j) if (ids[j] == q.token) proposed_weight = weights[j];
        } else if (q.token < n) proposed_weight = weights[q.token];
        accepted = !(total_p > 0) || !isfinite(total_p) || !(q_sum > 0)
            ? 2 : sparse_uniform(seed, 0xA914F50C63D27B81ULL) * proposal_mass(q, q.token) * total_p
                < proposed_weight * q_sum;
        if (accepted) *out = accepted == 2 ? greedy : q.token;
    }
    __syncthreads();
    if (accepted) return;
    auto residual = [&](uint32_t i) {
        return fmax(0., static_cast<double>(weights[i]) * q_sum -
            proposal_mass(q, ids ? ids[i] : i) * total_p);
    };
    local = 0;
    for (uint32_t i = t; i < n; i += 256) if (weights[i] > 0) local += residual(i);
    lane_mass[t] = local;
    __syncthreads();
    if (t == 0) {
        double sum = 0;
        for (int j = 0; j < 256; ++j) sum += lane_mass[j];
        threshold = fmin(sparse_uniform(seed, 0x38AD5EC1B704962FULL) * sum, nextafter(sum, 0.));
        owner = 0;
        double before = 0;
        for (int j = 0; j < 256; ++j) {
            if (lane_mass[j] > 0) owner = j;
            if (threshold < before + lane_mass[j]) break;
            before += lane_mass[j];
        }
        threshold -= before;
    }
    __syncthreads();
    if (t == owner) {
        double prefix = 0;
        uint32_t token = greedy;
        for (uint32_t i = t; i < n; i += 256) if (weights[i] > 0) {
            double r = residual(i);
            if (r > 0) token = ids ? ids[i] : i;
            prefix += r;
            if (threshold < prefix) break;
        }
        *out = token;
    }
}

struct AdjustedSampling {
    uint64_t seed;
    const uint64_t* seed_ptr;
    const uint32_t* depths;
    uint64_t seed_stride;
    const float* bias;
    double log_min_p;
    const uint32_t* history_counts;
    float repetition;
    float presence;
    float frequency;
    uint32_t padding;

    __device__ uint64_t row_seed(size_t row) const {
        return (seed_ptr ? *seed_ptr : seed) + (depths ? depths[row] : row) * seed_stride;
    }

    __device__ float logit(const __nv_bfloat16* logits, uint32_t id) const {
        float x = __bfloat162float(logits[id]);
        if (history_counts) {
            const uint32_t seen = history_counts[id];
            if (seen) x = x < 0.0f ? x * repetition : x / repetition;
            const uint32_t count = seen & 0x7fffffffu;
            if (count) x -= presence + float(count) * frequency;
        }
        return x + (bias ? bias[id] : 0.0f);
    }
};

template <bool Adjusted = false>
__device__ __forceinline__ void sample_full_vocab(
    const __nv_bfloat16* logits,
    float* scratch_probs,
    uint32_t* out_token,
    uint32_t vocab_size,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint64_t seed, const SparseProposal* proposal = nullptr,
    const AdjustedSampling* options = nullptr
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float s_sum[256];
    __shared__ uint32_t s_cnt[256];

    uint32_t tid = threadIdx.x;

    float best_v = -1.0e30f;
    uint32_t best_i = 0;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float v = Adjusted ? options->logit(logits, i) : __bfloat162float(logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }

    float max_logit = s_val[0];
    uint32_t greedy_id = s_idx[0];
    __syncthreads();

    if (temperature <= 0.0f || top_k == 1) {
        if (tid == 0) *out_token = greedy_id;
        return;
    }

    float inv_temp = 1.0f / temperature;

    float local_sum = 0.0f;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        const float x = Adjusted ? options->logit(logits, i) : __bfloat162float(logits[i]);
        float p = Adjusted
            ? float(exp((double(x) - double(max_logit)) / double(temperature)))
            : expf((x - max_logit) * inv_temp);
        scratch_probs[i] = p;
        local_sum += p;
    }
    float inv_z = 1.0f / block_reduce_sum(local_sum, s_sum, tid);
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        scratch_probs[i] *= inv_z;
    }
    __syncthreads();

    if (top_k > 0 && top_k < vocab_size) {
        uint32_t lo = 0u;
        uint32_t hi = 0x3F800000u;
        for (int iter = 0; iter < 32; ++iter) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            uint32_t cnt = 0u;
            for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
                if (__float_as_uint(scratch_probs[i]) >= mid) ++cnt;
            }
            if (block_reduce_u32(cnt, s_cnt, tid) >= top_k) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        uint32_t tau_bits = lo;

        uint32_t strict_local = 0u;
        for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
            if (__float_as_uint(scratch_probs[i]) > tau_bits) ++strict_local;
        }
        uint32_t strict_cnt = block_reduce_u32(strict_local, s_cnt, tid);
        uint32_t tie_budget = top_k - strict_cnt;

        uint32_t lo_id = 0u;
        uint32_t hi_id = vocab_size - 1u;
        for (int iter = 0; iter < 24 && lo_id < hi_id; ++iter) {
            uint32_t mid_id = lo_id + ((hi_id - lo_id) >> 1);
            uint32_t cnt = 0u;
            for (uint32_t i = tid; i <= mid_id; i += blockDim.x) {
                if (__float_as_uint(scratch_probs[i]) == tau_bits) ++cnt;
            }
            if (block_reduce_u32(cnt, s_cnt, tid) >= tie_budget) {
                hi_id = mid_id;
            } else {
                lo_id = mid_id + 1u;
            }
        }
        uint32_t tie_id_cutoff = lo_id;

        for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
            uint32_t b = __float_as_uint(scratch_probs[i]);
            bool keep = (b > tau_bits) || (b == tau_bits && i <= tie_id_cutoff);
            if (!keep) scratch_probs[i] = 0.0f;
        }
        __syncthreads();
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        float mass_local = 0.0f;
        for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
            mass_local += scratch_probs[i];
        }
        float target_mass = block_reduce_sum(mass_local, s_sum, tid) * top_p;

        uint32_t lo = 0u;
        uint32_t hi = 0x3F800000u;
        for (int iter = 0; iter < 32; ++iter) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            float above = 0.0f;
            for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
                float p = scratch_probs[i];
                if (p > 0.0f && __float_as_uint(p) >= mid) above += p;
            }
            if (block_reduce_sum(above, s_sum, tid) >= target_mass) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        uint32_t p_bits = lo;

        float strict_mass_local = 0.0f;
        for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
            float p = scratch_probs[i];
            if (p > 0.0f && __float_as_uint(p) > p_bits) strict_mass_local += p;
        }
        float strict_mass = block_reduce_sum(strict_mass_local, s_sum, tid);

        if (strict_mass >= target_mass) {
            for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
                float p = scratch_probs[i];
                if (p > 0.0f && __float_as_uint(p) <= p_bits) scratch_probs[i] = 0.0f;
            }
        } else {
            uint32_t lo_id = 0u;
            uint32_t hi_id = vocab_size - 1u;
            for (int iter = 0; iter < 24 && lo_id < hi_id; ++iter) {
                uint32_t mid_id = lo_id + ((hi_id - lo_id) >> 1);
                float tie_mass = 0.0f;
                for (uint32_t i = tid; i <= mid_id; i += blockDim.x) {
                    float p = scratch_probs[i];
                    if (p > 0.0f && __float_as_uint(p) == p_bits) tie_mass += p;
                }
                if (strict_mass + block_reduce_sum(tie_mass, s_sum, tid) >= target_mass) {
                    hi_id = mid_id;
                } else {
                    lo_id = mid_id + 1u;
                }
            }
            uint32_t tie_id_cutoff = lo_id;
            for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
                float p = scratch_probs[i];
                if (p > 0.0f) {
                    uint32_t b = __float_as_uint(p);
                    bool keep = (b > p_bits) || (b == p_bits && i <= tie_id_cutoff);
                    if (!keep) scratch_probs[i] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (proposal) {
        verify_sparse_row(*proposal, nullptr, scratch_probs, vocab_size, greedy_id, seed, out_token);
        return;
    }

    float g_best = -1.0e30f;
    uint32_t g_idx = greedy_id;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float p = scratch_probs[i];
        if constexpr (Adjusted) {
            const double gap = double(options->logit(logits, i)) - double(max_logit);
            if (gap < options->log_min_p * double(temperature)) continue;
        }
        if (p > 0.0f) {
            float u = uniform_open01(seed, i);
            float g = logf(p) - logf(-logf(u));
            if (g > g_best || (g == g_best && i < g_idx)) {
                g_best = g;
                g_idx = i;
            }
        }
    }
    s_val[tid] = g_best;
    s_idx[tid] = g_idx;
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_token = s_idx[0];
}

extern "C" __global__ void ion_sample_logits(
    const __nv_bfloat16* logits, float* scratch, uint32_t* out, uint32_t vocab,
    float temperature, uint32_t top_k, float top_p, uint64_t seed
) {
    sample_full_vocab(logits, scratch, out, vocab, temperature, top_k, top_p, seed);
}

extern "C" __global__ void ion_verify_sparse_logits(
    const __nv_bfloat16* logits, float* scratch, uint32_t* out, uint32_t vocab,
    float temperature, uint32_t top_k, float top_p, uint64_t seed, SparseProposal proposal
) {
    sample_full_vocab(logits, scratch, out, vocab, temperature, top_k, top_p, seed, &proposal);
}

__device__ __forceinline__ size_t sample_row_words(uint32_t vocab) {
    return (static_cast<size_t>(vocab) + 1) & ~size_t(1);
}

extern "C" __global__ void ion_sample_normalizer(const __nv_bfloat16* logits, float* stats,
    uint32_t vocab, float temperature) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    stats += blockIdx.y * sample_row_words(vocab);
    __shared__ float values[256];
    __shared__ uint32_t ids[256];
    const uint32_t lane = threadIdx.x;
    float best = -1.0e30f;
    uint32_t id = 0;
    for (uint32_t i = lane; i < vocab; i += 256) {
        float x = __bfloat162float(logits[i]);
        if (x > best || (x == best && i < id)) { best = x; id = i; }
    }
    values[lane] = best;
    ids[lane] = id;
    __syncthreads();
    for (uint32_t s = 128; s; s >>= 1) {
        if (lane < s && (values[lane+s] > values[lane] ||
            (values[lane+s] == values[lane] && ids[lane+s] < ids[lane]))) {
            values[lane] = values[lane+s];
            ids[lane] = ids[lane+s];
        }
        __syncthreads();
    }
    float max_logit = values[0], scale = 1.0f / temperature, sum = 0.0f;
    __syncthreads();
    for (uint32_t i = lane; i < vocab; i += 256)
        sum += expf((__bfloat162float(logits[i]) - max_logit) * scale);
    float inv = 1.0f / block_reduce_sum(sum, values, lane);
    if (lane == 0) {
        stats[0] = max_logit;
        stats[1] = inv;
        stats[2] = __uint_as_float(ids[0]);
    }
}

constexpr uint32_t NORM_SPLITS = 16u;

extern "C" __global__ void ion_sample_norm_max_split(
    const __nv_bfloat16* logits, float* stats, uint32_t vocab
) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    stats += blockIdx.y * sample_row_words(vocab);
    __shared__ float values[256];
    __shared__ uint32_t ids[256];
    const uint32_t split = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t stride = NORM_SPLITS * 256u;
    float best = -1.0e30f;
    uint32_t id = 0u;
    for (uint32_t i = split * 256u + lane; i < vocab; i += stride) {
        float x = __bfloat162float(logits[i]);
        if (x > best || (x == best && i < id)) { best = x; id = i; }
    }
    values[lane] = best;
    ids[lane] = id;
    __syncthreads();
    for (uint32_t s = 128u; s; s >>= 1) {
        if (lane < s && (values[lane + s] > values[lane] ||
            (values[lane + s] == values[lane] && ids[lane + s] < ids[lane]))) {
            values[lane] = values[lane + s];
            ids[lane] = ids[lane + s];
        }
        __syncthreads();
    }
    if (lane == 0u) {
        stats[4u + split] = values[0];
        stats[20u + split] = __uint_as_float(ids[0]);
    }
}

extern "C" __global__ void ion_sample_norm_sum_split(
    const __nv_bfloat16* logits, float* stats, uint32_t vocab, float temperature
) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    stats += blockIdx.y * sample_row_words(vocab);
    __shared__ float values[256];
    const uint32_t split = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    float max_logit = stats[4u];
    for (uint32_t s = 1u; s < NORM_SPLITS; ++s) {
        float v = stats[4u + s];
        if (v > max_logit) max_logit = v;
    }
    const float scale = 1.0f / temperature;
    const float cutoff = max_logit - 25.0f * temperature;
    const uint32_t stride = NORM_SPLITS * 256u;
    float sum = 0.0f;
    for (uint32_t i = split * 256u + lane; i < vocab; i += stride) {
        float x = __bfloat162float(logits[i]);
        if (x >= cutoff) {
            sum += expf((x - max_logit) * scale);
        }
    }
    float total = block_reduce_sum(sum, values, lane);
    if (lane == 0u) {
        stats[36u + split] = total;
    }
}

extern "C" __global__ void ion_sample_norm_finish(float* stats, uint32_t vocab) {
    stats += blockIdx.y * sample_row_words(vocab);
    if (threadIdx.x == 0u) {
        float best = stats[4u];
        uint32_t best_id = __float_as_uint(stats[20u]);
        float sum = stats[36u];
        for (uint32_t s = 1u; s < NORM_SPLITS; ++s) {
            float v = stats[4u + s];
            uint32_t id = __float_as_uint(stats[20u + s]);
            if (v > best || (v == best && id < best_id)) { best = v; best_id = id; }
            sum += stats[36u + s];
        }
        stats[0] = best;
        stats[1] = 1.0f / sum;
        stats[2] = __uint_as_float(best_id);
    }
}

using SampleKey = unsigned long long;
constexpr unsigned SAMPLE_THREADS = 128, SAMPLE_ITEMS = 8, SAMPLE_TILE = SAMPLE_THREADS * SAMPLE_ITEMS;

struct alignas(16) GumbelChoice {
    double log_weight;
    uint32_t token;
    float noise;
};

__device__ __forceinline__ GumbelChoice choose_gumbel(
    GumbelChoice a, GumbelChoice b, float noise_scale
) {
    const double weight_gap = (b.log_weight == a.log_weight) ? 0.0 : b.log_weight - a.log_weight;
    const double gap = fma(double(noise_scale), double(b.noise) - double(a.noise), weight_gap);
    return gap > 0.0 || (gap == 0.0 && b.token < a.token) ? b : a;
}

__device__ __forceinline__ GumbelChoice warp_choose_gumbel(GumbelChoice best, float scale) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double weight = __shfl_down_sync(0xffffffffu, best.log_weight, offset);
        const uint32_t token = __shfl_down_sync(0xffffffffu, best.token, offset);
        const float noise = __shfl_down_sync(0xffffffffu, best.noise, offset);
        best = choose_gumbel(best, {weight, token, noise}, scale);
    }
    return best;
}

__device__ __forceinline__ GumbelChoice block_choose_gumbel(GumbelChoice best, float scale) {
    __shared__ GumbelChoice warps[4];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    best = warp_choose_gumbel(best, scale);
    if (lane == 0) warps[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = lane < (blockDim.x >> 5) ? warps[lane] : GumbelChoice{-INFINITY, UINT32_MAX, 0.0f};
        best = warp_choose_gumbel(best, scale);
    }
    return best;
}

template <bool Adjusted = false>
__device__ __forceinline__ void sample_gumbel_tiles(
    const __nv_bfloat16* logits, GumbelChoice* partial, uint32_t vocab,
    float temperature, uint64_t seed, const AdjustedSampling* options = nullptr,
    const uint32_t* peak_ids = nullptr
) {
    const size_t row = blockIdx.y;
    logits += row * vocab;
    double peak = 0.0;
    double cutoff = -INFINITY;
    if constexpr (Adjusted) {
        if (peak_ids) {
            peak = options->logit(logits, peak_ids[row]);
            cutoff = options->log_min_p * double(temperature);
        }
    }
    GumbelChoice best{-INFINITY, UINT32_MAX, 0.0f};
    const unsigned base = blockIdx.x * SAMPLE_TILE + threadIdx.x;
    #pragma unroll
    for (unsigned i = 0; i < SAMPLE_ITEMS; ++i) {
        const unsigned id = base + i * SAMPLE_THREADS;
        if (id < vocab) {
            const float x = Adjusted ? options->logit(logits, id) : __bfloat162float(logits[id]);
            if constexpr (Adjusted) {
                if (!isfinite(x) || double(x) - peak < cutoff) continue;
            }
            const float noise = (!Adjusted || temperature > 0.0f) && isfinite(x)
                ? gumbel_noise(seed, id) : 0.0f;
            best = choose_gumbel(best, {double(x), id, noise}, temperature);
        }
    }
    best = block_choose_gumbel(best, temperature);
    if (threadIdx.x == 0) partial[row * gridDim.x + blockIdx.x] = best;
}

extern "C" __global__ void ion_sample_gumbel_tiles(
    const __nv_bfloat16* logits, GumbelChoice* partial, uint32_t vocab,
    float temperature, const uint32_t* depths, const uint64_t* seed_ptr, uint64_t stride
) {
    sample_gumbel_tiles(logits, partial, vocab, temperature, *seed_ptr + depths[blockIdx.y] * stride);
}

extern "C" __global__ void ion_sample_adjusted_tiles(
    const __nv_bfloat16* logits, GumbelChoice* partial, uint32_t vocab,
    float temperature, AdjustedSampling options, const uint32_t* peak_ids
) {
    sample_gumbel_tiles<true>(logits, partial, vocab, temperature, options.row_seed(blockIdx.y),
        &options, peak_ids);
}

extern "C" __global__ void ion_sample_gumbel_finish(
    const GumbelChoice* partial, uint32_t* out, uint32_t tiles, float temperature
) {
    const size_t row = blockIdx.y;
    partial += row * tiles;
    GumbelChoice best{-INFINITY, UINT32_MAX, 0.0f};
    for (unsigned i = threadIdx.x; i < tiles; i += blockDim.x) {
        best = choose_gumbel(best, partial[i], temperature);
    }
    best = block_choose_gumbel(best, temperature);
    if (threadIdx.x == 0) out[row] = best.token == UINT32_MAX ? 0u : best.token;
}

extern "C" __global__ void ion_sample_dense_tree(
    const __nv_bfloat16* logits, float* scratch, uint32_t* out, uint32_t vocab,
    float temperature, uint32_t k, float p, const uint32_t* depths,
    const uint64_t* seed_ptr, uint64_t stride
) {
    const size_t row = blockIdx.y;
    sample_full_vocab(logits + row * vocab, scratch + row * vocab, out + row,
        vocab, temperature, k, p, *seed_ptr + depths[row] * stride);
}

extern "C" __global__ void ion_sample_adjusted_dense(
    const __nv_bfloat16* logits, float* scratch, uint32_t* out, uint32_t vocab,
    float temperature, uint32_t k, float p, AdjustedSampling options
) {
    const size_t row = blockIdx.y;
    sample_full_vocab<true>(logits + row * vocab, scratch + row * vocab, out + row,
        vocab, temperature, k, p, options.row_seed(row), nullptr, &options);
}

__device__ __forceinline__ SampleKey bitonic_warp_step(
    SampleKey key, unsigned index, unsigned width, unsigned gap
) {
    const SampleKey other = __shfl_xor_sync(0xffffffffu, key, gap);
    const bool larger = ((index & width) == 0) == ((index & gap) == 0);
    return larger ? max(key, other) : min(key, other);
}

__device__ __forceinline__ void sort_sample_tile(SampleKey* keys) {
    __syncthreads();
    #pragma unroll
    for (unsigned j = 0; j < SAMPLE_ITEMS; ++j) {
        const unsigned index = threadIdx.x + j * SAMPLE_THREADS;
        SampleKey key = keys[index];
        #pragma unroll
        for (unsigned width = 2; width <= 32; width <<= 1) {
            #pragma unroll
            for (unsigned gap = width >> 1; gap; gap >>= 1) {
                key = bitonic_warp_step(key, index, width, gap);
            }
        }
        keys[index] = key;
    }
    __syncthreads();
    for (unsigned width = 64; width <= SAMPLE_TILE; width <<= 1) {
        for (unsigned gap = width >> 1; gap >= 32; gap >>= 1) {
            #pragma unroll
            for (unsigned j = 0; j < SAMPLE_ITEMS / 2; ++j) {
                const unsigned pair = j * SAMPLE_THREADS + threadIdx.x;
                const unsigned a = (pair / gap) * (2 * gap) + pair % gap;
                const unsigned b = a + gap;
                const SampleKey x = keys[a], y = keys[b];
                if ((a & width) ? x > y : x < y) {
                    keys[a] = y;
                    keys[b] = x;
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned j = 0; j < SAMPLE_ITEMS; ++j) {
            const unsigned index = threadIdx.x + j * SAMPLE_THREADS;
            SampleKey key = keys[index];
            #pragma unroll
            for (unsigned gap = 16; gap; gap >>= 1) {
                key = bitonic_warp_step(key, index, width, gap);
            }
            keys[index] = key;
        }
        __syncthreads();
    }
}

template <bool Merge>
__device__ __forceinline__ void sample_tile(const __nv_bfloat16* logits, const float* stats,
    const SampleKey* candidates, SampleKey* output, uint32_t n, float inv_temp, uint32_t k) {
    __shared__ SampleKey keys[SAMPLE_TILE];
    #pragma unroll
    for (unsigned j = 0; j < SAMPLE_ITEMS; ++j) {
        uint32_t i = blockIdx.x * SAMPLE_TILE + j * SAMPLE_THREADS + threadIdx.x;
        const unsigned local = j * SAMPLE_THREADS + threadIdx.x;
        keys[local] = 0;
        if (i < n) {
            if constexpr (Merge) keys[local] = candidates[i];
            else {
                float x = __bfloat162float(logits[i]);
                float d = (x - stats[0]) * inv_temp;
                float p = (d < -25.0f) ? 0.0f : (expf(d) * stats[1]);
                keys[local] = (static_cast<SampleKey>(__float_as_uint(p)) << 32) | ~i;
            }
        }
    }
    sort_sample_tile(keys);
    if (threadIdx.x < k) output[blockIdx.x * k + threadIdx.x] = keys[threadIdx.x];
}

extern "C" __global__ void ion_sample_topk_tiles(const __nv_bfloat16* logits, const float* stats,
    SampleKey* output, uint32_t vocab, float temperature, uint32_t k) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    stats += blockIdx.y * sample_row_words(vocab);
    output += blockIdx.y * (sample_row_words(vocab) / 2);
    sample_tile<false>(logits, stats, nullptr, output, vocab, 1.0f / temperature, k);
}

extern "C" __global__ void ion_sample_topk_merge_rows(const SampleKey* input, SampleKey* output,
    uint32_t n, uint32_t k, uint32_t vocab) {
    size_t offset = blockIdx.y * (sample_row_words(vocab) / 2);
    sample_tile<true>(nullptr, nullptr, input + offset, output + offset, n, 0, k);
}

__device__ __forceinline__ uint32_t bf16_to_sort_ord(uint16_t raw) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
    const uint32_t r = (raw == 0x8000u) ? 0u : static_cast<uint32_t>(raw);
    return (r & 0x8000u) ? (~r & 0xFFFFu) : (r | 0x8000u);
}

__device__ __forceinline__ float sort_ord_to_f32(uint32_t ord) {
    const uint16_t bits = static_cast<uint16_t>(
        (ord & 0x8000u) ? (ord & 0x7FFFu) : (~ord & 0xFFFFu)
    );
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

extern "C" __global__ void ion_sample_raw_topk_tiles(
    const __nv_bfloat16* __restrict__ logits,
    SampleKey* __restrict__ output,
    uint32_t vocab,
    uint32_t k,
    uint32_t row_keys
) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    output += static_cast<size_t>(blockIdx.y) * row_keys;
    __shared__ SampleKey keys[SAMPLE_TILE];
    const uint32_t tile_base = blockIdx.x * SAMPLE_TILE;
    const bool vec8 = ((vocab & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
    if (vec8) {
        const uint32_t base_i = tile_base + threadIdx.x * SAMPLE_ITEMS;
        const uint32_t local_base = threadIdx.x * SAMPLE_ITEMS;
        if (base_i + 7u < vocab) {
            const uint4 pack = __ldg(reinterpret_cast<const uint4*>(logits + base_i));
            const uint16_t* raw = reinterpret_cast<const uint16_t*>(&pack);
            #pragma unroll
            for (unsigned j = 0u; j < SAMPLE_ITEMS; ++j) {
                const uint32_t i = base_i + j;
                const uint32_t ord = bf16_to_sort_ord(raw[j]);
                keys[local_base + j] = (static_cast<SampleKey>(ord) << 32) | static_cast<SampleKey>(~i);
            }
        } else {
            #pragma unroll
            for (unsigned j = 0u; j < SAMPLE_ITEMS; ++j) {
                const uint32_t i = base_i + j;
                if (i < vocab) {
                    const uint32_t ord = bf16_to_sort_ord(__bfloat16_as_ushort(__ldg(logits + i)));
                    keys[local_base + j] = (static_cast<SampleKey>(ord) << 32) | static_cast<SampleKey>(~i);
                } else {
                    keys[local_base + j] = 0ULL;
                }
            }
        }
    } else {
        #pragma unroll
        for (unsigned j = 0u; j < SAMPLE_ITEMS; ++j) {
            const uint32_t i = tile_base + j * SAMPLE_THREADS + threadIdx.x;
            const unsigned local = j * SAMPLE_THREADS + threadIdx.x;
            if (i < vocab) {
                const uint32_t ord = bf16_to_sort_ord(__bfloat16_as_ushort(__ldg(logits + i)));
                keys[local] = (static_cast<SampleKey>(ord) << 32) | static_cast<SampleKey>(~i);
            } else {
                keys[local] = 0ULL;
            }
        }
    }
    sort_sample_tile(keys);
    if (threadIdx.x < k) output[blockIdx.x * k + threadIdx.x] = keys[threadIdx.x];
}

extern "C" __global__ void ion_sample_raw_topk_merge_rows(
    const SampleKey* input,
    SampleKey* output,
    uint32_t n,
    uint32_t k,
    uint32_t row_keys
) {
    const size_t offset = static_cast<size_t>(blockIdx.y) * row_keys;
    sample_tile<true>(nullptr, nullptr, input + offset, output + offset, n, 0.0f, k);
}

__device__ __forceinline__ float adjusted_ord_to_f32(uint32_t ord) {
    const uint32_t bits = ord ^ ((ord & 0x80000000u) ? 0x80000000u : UINT32_MAX);
    return __uint_as_float(bits);
}

extern "C" __global__ void ion_sample_adjusted_topk_tiles(
    const __nv_bfloat16* logits, SampleKey* output, uint32_t vocab, uint32_t k,
    uint32_t row_keys, AdjustedSampling options
) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    output += static_cast<size_t>(blockIdx.y) * row_keys;
    __shared__ SampleKey keys[SAMPLE_TILE];
    #pragma unroll
    for (unsigned j = 0; j < SAMPLE_ITEMS; ++j) {
        const uint32_t local = j * SAMPLE_THREADS + threadIdx.x;
        const uint32_t id = blockIdx.x * SAMPLE_TILE + local;
        const float x = id < vocab ? options.logit(logits, id) : -INFINITY;
        const uint32_t bits = x == 0.0f ? 0u : __float_as_uint(x);
        const uint32_t ord = bits ^ ((bits & 0x80000000u) ? UINT32_MAX : 0x80000000u);
        keys[local] = isfinite(x) ? (static_cast<SampleKey>(ord) << 32) | ~id : 0ULL;
    }
    sort_sample_tile(keys);
    if (threadIdx.x < k) output[blockIdx.x * k + threadIdx.x] = keys[threadIdx.x];
}

template <bool Adjusted = false>
__device__ __forceinline__ void finish_raw_shortlist(
    const SampleKey* shortlist,
    uint32_t* out,
    float temperature,
    uint32_t k,
    float top_p,
    uint64_t seed,
    double log_min_p = -INFINITY
) {
    const uint32_t t = threadIdx.x;
    const uint32_t greedy = ~static_cast<uint32_t>(shortlist[0]);
    const uint32_t peak_ord = static_cast<uint32_t>(shortlist[0] >> 32);
    const float peak = Adjusted ? adjusted_ord_to_f32(peak_ord) : sort_ord_to_f32(peak_ord);
    if (!isfinite(peak)) {
        if (t == 0) *out = Adjusted ? 0u : greedy;
        return;
    }

    double scaled = -INFINITY;
    uint32_t id = UINT32_MAX;
    if (t < k) {
        const SampleKey key = shortlist[t];
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        const float logit = ord == 0 ? -INFINITY
            : (Adjusted ? adjusted_ord_to_f32(ord) : sort_ord_to_f32(ord));
        id = ~static_cast<uint32_t>(key);
        scaled = (double(logit) - double(peak)) / temperature;
    }
    bool keep = t < k;
    if (top_p > 0.0f && top_p < 1.0f) {
        __shared__ double totals[2];
        const unsigned lane = t & 31, warp = t >> 5;
        double prefix = exp(scaled);
        for (unsigned offset = 1; offset < 32; offset <<= 1) {
            const double other = __shfl_up_sync(0xffffffffu, prefix, offset);
            if (lane >= offset) prefix += other;
        }
        if (lane == 31) totals[warp] = prefix;
        __syncthreads();
        const double prior = __shfl_up_sync(0xffffffffu, prefix, 1);
        const double before = (lane == 0 ? 0.0 : prior) + (warp == 0 ? 0.0 : totals[0]);
        keep = keep && (t == 0 || before < (totals[0] + totals[1]) * top_p);
    }
    if constexpr (Adjusted) keep = keep && id != UINT32_MAX && scaled >= log_min_p;

    GumbelChoice best{-INFINITY, UINT32_MAX, 0.0f};
    if (keep) {
        const float noise = -logf(-logf(uniform_open01(seed, id)));
        best = {scaled, id, noise};
    }
    best = block_choose_gumbel(best, 1.0f);
    if (t == 0) *out = best.token;
}

extern "C" __global__ void ion_sample_adjusted_topk_finish(
    const SampleKey* shortlist, uint32_t* out, float temperature, uint32_t k, float top_p,
    uint32_t row_keys, AdjustedSampling options
) {
    const size_t row = blockIdx.y;
    finish_raw_shortlist<true>(shortlist + row * row_keys, out + row, temperature, k, top_p,
        options.row_seed(row), options.log_min_p);
}

extern "C" __global__ void ion_sample_raw_topk_finish(
    const SampleKey* shortlist, uint32_t* out, float temperature, uint32_t k, float top_p, uint64_t seed
) {
    finish_raw_shortlist(shortlist, out, temperature, k, top_p, seed);
}

extern "C" __global__ void ion_sample_raw_topk_finish_rows(
    const SampleKey* shortlist, uint32_t* out, float temperature, uint32_t k, float top_p,
    uint64_t seed, uint64_t seed_stride, uint32_t row_keys
) {
    const size_t row = blockIdx.y;
    finish_raw_shortlist(shortlist + row * row_keys, out + row, temperature, k, top_p,
        seed + row * seed_stride);
}

extern "C" __global__ void ion_sample_raw_topk_finish_tree(
    const SampleKey* shortlist, uint32_t* out, float temperature, uint32_t k, float top_p,
    uint64_t seed, uint64_t seed_stride, const uint32_t* node_depths, uint32_t row_keys
) {
    const size_t row = blockIdx.y;
    const uint64_t depth = static_cast<uint64_t>(node_depths[row]);
    finish_raw_shortlist(shortlist + row * row_keys, out + row, temperature, k, top_p,
        seed + depth * seed_stride);
}

extern "C" __global__ void ion_sample_raw_topk_finish_tree_dynseed(
    const SampleKey* shortlist, uint32_t* out, float temperature, uint32_t k, float top_p,
    const uint64_t* seed_ptr, uint64_t seed_stride, const uint32_t* node_depths, uint32_t row_keys
) {
    const size_t row = blockIdx.y;
    const uint64_t depth = static_cast<uint64_t>(node_depths[row]);
    finish_raw_shortlist(shortlist + row * row_keys, out + row, temperature, k, top_p,
        *seed_ptr + depth * seed_stride);
}

template <bool TiesOnly>
__device__ __forceinline__ float shortlist_mass(const uint32_t* id, const float* prob,
    const unsigned char* next, unsigned first, float p_min, uint32_t id_max, float* shared) {
    float sum = 0;
    for (unsigned i = first; i < 64; i = next[i]) {
        float p = prob[i];
        if (p > 0 && (TiesOnly ? (p == p_min && id[i] <= id_max) : (p >= p_min))) sum += p;
    }
    return block_reduce_sum(sum, shared, threadIdx.x);
}

__device__ __forceinline__ void finish_shortlist(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist, const SparseProposal* proposal) {
    __shared__ int fallback;
    if (threadIdx.x == 0) fallback = !(stats[1] > 0 && isfinite(stats[1]));
    __syncthreads();
    if (fallback) {
        sample_full_vocab(logits, stats, out, vocab, temperature, k, top_p, seed, proposal);
        return;
    }
    __shared__ uint32_t id[64], final_id[256];
    __shared__ float p[64], sums[256];
    __shared__ unsigned char next[64];
    const unsigned t = threadIdx.x;
    if (t < k) {
        SampleKey key = shortlist[t];
        id[t] = ~static_cast<uint32_t>(key);
        p[t] = __uint_as_float(static_cast<uint32_t>(key >> 32));
    }
    __syncthreads();
    unsigned first = 64, after = 64;
    uint32_t first_id = UINT32_MAX, after_id = UINT32_MAX;
    for (unsigned j = 0; j < k; ++j) {
        uint32_t x = id[j];
        if ((x & 255u) == t && x < first_id) { first = j; first_id = x; }
        if (t < k && (x & 255u) == (id[t] & 255u) && x > id[t] && x < after_id) {
            after = j; after_id = x;
        }
    }
    if (t < k) next[t] = after;
    __syncthreads();

    float cutoff = 0;
    uint32_t last_id = UINT32_MAX;
    if (top_p > 0 && top_p < 1) {
        float target = shortlist_mass<false>(id, p, next, first, 0, 0, sums) * top_p;
        unsigned lo = 0, hi = k - 1;
        while (lo < hi) {
            unsigned mid = (lo + hi) / 2;
            if (shortlist_mass<false>(id, p, next, first, p[mid], 0, sums) >= target) hi = mid;
            else lo = mid + 1;
        }
        cutoff = target == 0 ? 1.0f : p[lo];
        float above = shortlist_mass<false>(id, p, next, first, nextafterf(cutoff, INFINITY), 0, sums);
        if (above >= target) {
            cutoff = nextafterf(cutoff, INFINITY);
        } else {
            unsigned begin = lo, end = lo;
            while (begin && p[begin-1] == cutoff) --begin;
            while (end+1 < k && p[end+1] == cutoff) ++end;
            while (begin < end) {
                unsigned mid = (begin + end) / 2;
                float tied = shortlist_mass<true>(id, p, next, first, cutoff, id[mid], sums);
                if (above + tied >= target) end = mid;
                else begin = mid + 1;
            }
            last_id = id[begin];
        }
    }
    if (proposal) {
        __syncthreads();
        if (t < k && !(p[t] > cutoff || (p[t] == cutoff && id[t] <= last_id))) p[t] = 0;
        __syncthreads();
        verify_sparse_row(*proposal, id, p, k, __float_as_uint(stats[2]), seed, out);
        return;
    }
    float best = -1.0e30f;
    uint32_t token = __float_as_uint(stats[2]);
    if (t < k && p[t] > 0 && (p[t] > cutoff || (p[t] == cutoff && id[t] <= last_id))) {
        best = logf(p[t]) - logf(-logf(uniform_open01(seed, id[t])));
        token = id[t];
    }
    sums[t] = best;
    final_id[t] = token;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (t < s && (sums[t+s] > sums[t] ||
            (sums[t+s] == sums[t] && final_id[t+s] < final_id[t]))) {
            sums[t] = sums[t+s]; final_id[t] = final_id[t+s];
        }
        __syncthreads();
    }
    if (t == 0) *out = final_id[0];
}

extern "C" __global__ void ion_sample_topk_finish(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist) {
    finish_shortlist(logits, stats, out, vocab, temperature, k, top_p, seed, shortlist, nullptr);
}

extern "C" __global__ void ion_sample_topk_finish_rows(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist, uint64_t seed_stride) {
    size_t row = blockIdx.y, offset = row * sample_row_words(vocab);
    finish_shortlist(logits + row * vocab, stats + offset, out + row, vocab, temperature, k,
        top_p, seed + row * seed_stride, shortlist + offset / 2, nullptr);
}

extern "C" __global__ void ion_sample_topk_finish_tree(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist, uint64_t seed_stride, const uint32_t* node_depths) {
    size_t row = blockIdx.y, offset = row * sample_row_words(vocab);
    uint64_t depth = static_cast<uint64_t>(node_depths[row]);
    finish_shortlist(logits + row * vocab, stats + offset, out + row, vocab, temperature, k,
        top_p, seed + depth * seed_stride, shortlist + offset / 2, nullptr);
}

extern "C" __global__ void ion_sample_topk_finish_tree_dynseed(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p,
    const uint64_t* seed_ptr, const SampleKey* shortlist, uint64_t seed_stride,
    const uint32_t* node_depths) {
    size_t row = blockIdx.y, offset = row * sample_row_words(vocab);
    uint64_t depth = static_cast<uint64_t>(node_depths[row]);
    finish_shortlist(logits + row * vocab, stats + offset, out + row, vocab, temperature, k,
        top_p, *seed_ptr + depth * seed_stride, shortlist + offset / 2, nullptr);
}

struct SparseProposalBatch {
    SparseProposal records[7];
};
static_assert(sizeof(SparseProposalBatch) == 924);

extern "C" __global__ void ion_verify_sparse_topk_rows(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist, uint64_t seed_stride, const __grid_constant__ SparseProposalBatch drafts) {
    const size_t row = blockIdx.y, offset = row * sample_row_words(vocab);
    const SparseProposal* proposal = row + 1 < gridDim.y ? &drafts.records[row] : nullptr;
    finish_shortlist(logits + row * vocab, stats + offset, out + row, vocab, temperature, k,
        top_p, seed + row * seed_stride, shortlist + offset / 2, proposal);
}

extern "C" __global__ void ion_verify_sparse_topk(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist, SparseProposal proposal) {
    finish_shortlist(logits, stats, out, vocab, temperature, k, top_p, seed, shortlist, &proposal);
}

extern "C" __global__ void ion_tree_edge_logits(
    const __nv_bfloat16* logits,
    const uint32_t* tree_tokens,
    const int32_t* parents,
    const uint32_t* target_tokens,
    float* out_logits,
    uint32_t n,
    uint32_t vocab
) {
    const uint32_t tid = threadIdx.x;
    if (tid < 16u) {
        if (tid < n) {
            uint32_t tgt = target_tokens[tid];
            out_logits[tid] = (tgt < vocab)
                ? __bfloat162float(logits[static_cast<size_t>(tid) * vocab + tgt])
                : -1.0e30f;
            int32_t p = parents[tid];
            uint32_t tok = tree_tokens[tid];
            out_logits[16u + tid] = (p >= 0 && static_cast<uint32_t>(p) < n && tok < vocab)
                ? __bfloat162float(logits[static_cast<size_t>(p) * vocab + tok])
                : -1.0e30f;
        } else {
            out_logits[tid] = -1.0e30f;
            out_logits[16u + tid] = -1.0e30f;
        }
    }
}
