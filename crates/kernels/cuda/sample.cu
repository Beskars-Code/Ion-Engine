// GPU token sampling kernel: greedy argmax or temperature / exact ranked top-k
// / exact nucleus top-p with deterministic smaller-id tie-break and seeded Gumbel-max.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Strictly inside (0, 1) in IEEE-754 FP32 (23-bit significand + 0.5 -> [2^-24, 1 - 2^-24]).
__device__ __forceinline__ float uniform_open01(uint64_t seed, uint32_t idx) {
    uint64_t h = splitmix64(seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL));
    uint32_t mant = static_cast<uint32_t>(h >> 41);
    return (static_cast<float>(mant) + 0.5f) / 8388608.0f;
}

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

// Passed by value as CUDA kernel parameters. Entries with zero mass are padding.
struct SparseProposal {
    uint32_t token, ids[16];
    float probs[16];
};

__device__ __forceinline__ double sparse_uniform(uint64_t seed, uint64_t domain) {
    // 52 random bits and a midpoint keep both endpoints strictly outside the draw.
    return (static_cast<double>(splitmix64(seed ^ domain) >> 12) + 0.5) * 0x1p-52;
}

__device__ __forceinline__ double proposal_mass(const SparseProposal& q, uint32_t id) {
    double sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) if (q.ids[j] == id) sum += q.probs[j];
    return sum;
}

// After top-k/nucleus filtering, ids==nullptr addresses a dense target row.
// Each accepted or corrected row writes a single id for the host prefix check.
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
    // All reductions here concern probabilities after the legacy cutoff. FP64
    // preserves very small residual masses when the distributions nearly match.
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
        // Keep error-prone input logits consistent with the target's greedy fallback.
        accepted = !(total_p > 0) || !isfinite(total_p) || !(q_sum > 0)
            ? 2 : sparse_uniform(seed, 0xA914F50C63D27B81ULL) * proposal_mass(q, q.token) * total_p
                < proposed_weight * q_sum;
        if (accepted) *out = accepted == 2 ? greedy : q.token;
    }
    __syncthreads();
    if (accepted) return;
    // Multiplying both distributions by total_p*q_sum avoids two divisions.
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

// Single-block kernel (blockDim.x == 256) sampling one token from `logits[vocab_size]`.
// `scratch_probs` must hold at least `vocab_size` floats when temperature > 0.
__device__ __forceinline__ void sample_full_vocab(
    const __nv_bfloat16* logits,
    float* scratch_probs,
    uint32_t* out_token,
    uint32_t vocab_size,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint64_t seed, const SparseProposal* proposal = nullptr
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float s_sum[256];
    __shared__ uint32_t s_cnt[256];

    uint32_t tid = threadIdx.x;

    // 1. Find global max logit and greedy argmax (smaller id breaks ties).
    float best_v = -1.0e30f;
    uint32_t best_i = 0;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float v = __bfloat162float(logits[i]);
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

    // 2. Normalized softmax probabilities in scratch_probs.
    float local_sum = 0.0f;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float p = expf((__bfloat162float(logits[i]) - max_logit) * inv_temp);
        scratch_probs[i] = p;
        local_sum += p;
    }
    float inv_z = 1.0f / block_reduce_sum(local_sum, s_sum, tid);
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        scratch_probs[i] *= inv_z;
    }
    __syncthreads();

    // 3. Exact ranked top-k with deterministic smaller-id tie-breaking.
    if (top_k > 0 && top_k < vocab_size) {
        uint32_t lo = 0u;
        uint32_t hi = 0x3F800000u; // IEEE-754 bits of 1.0f; monotonic for non-negative floats.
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

    // 4. Exact nucleus top-p on the ranked surviving prefix with smaller-id tie-break.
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

    // 5. Exact Gumbel-max over surviving tokens (tie-break smaller id).
    float g_best = -1.0e30f;
    uint32_t g_idx = greedy_id;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float p = scratch_probs[i];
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

// Full-vocabulary reference and fallback for large/disabled top-k.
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

// Align each row of FP32 scratch for the 64-bit shortlist keys it also holds.
__device__ __forceinline__ size_t sample_row_words(uint32_t vocab) {
    return (static_cast<size_t>(vocab) + 1) & ~size_t(1);
}

// Preserve the original 256 lane sums and reduction tree. Using a different
// denominator can shift a nucleus cutoff by one rounded FP32 probability.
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

// 16-way split parallel normalizer for large vocabularies (e.g. 248K Qwen4 across 8-16 tree rows):
// saturates all SMs instead of running 1 block/row serially, cutting sampled tree latency by ~2 ms/step.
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

// Lexicographic key (positive normalized FP32 probability, inverted token id).
// This ranks ties arising in softmax and in BF16 logits exactly like the reference.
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
    __syncthreads();
    for (unsigned width = 2; width <= SAMPLE_TILE; width <<= 1) {
        for (unsigned gap = width >> 1; gap; gap >>= 1) {
            #pragma unroll
            for (unsigned j = 0; j < SAMPLE_ITEMS / 2; ++j) {
                const unsigned pair = j * SAMPLE_THREADS + threadIdx.x;
                const unsigned a = (pair / gap) * (2 * gap) + pair % gap;
                const unsigned b = a + gap;
                SampleKey x = keys[a], y = keys[b];
                if ((a & width) ? x > y : x < y) { keys[a] = y; keys[b] = x; }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < k) output[blockIdx.x * k + threadIdx.x] = keys[threadIdx.x];
}

extern "C" __global__ void ion_sample_topk_tiles(const __nv_bfloat16* logits, const float* stats,
    SampleKey* output, uint32_t vocab, float temperature, uint32_t k) {
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    stats += blockIdx.y * sample_row_words(vocab);
    output += blockIdx.y * (sample_row_words(vocab) / 2);
    sample_tile<false>(logits, stats, nullptr, output, vocab, 1.0f / temperature, k);
}

extern "C" __global__ void ion_sample_topk_merge(const SampleKey* input, SampleKey* output,
    uint32_t n, uint32_t k) {
    sample_tile<true>(nullptr, nullptr, input, output, n, 0, k);
}

extern "C" __global__ void ion_sample_topk_merge_rows(const SampleKey* input, SampleKey* output,
    uint32_t n, uint32_t k, uint32_t vocab) {
    size_t offset = blockIdx.y * (sample_row_words(vocab) / 2);
    sample_tile<true>(nullptr, nullptr, input + offset, output + offset, n, 0, k);
}

// Traverse each lane's surviving tokens in ascending token ID, exactly as in
// the full-vocab kernel. Only k records, spread over 256 lanes, contribute.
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
    // Scan at most 64 IDs once to build the sparse map of the original lanes.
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
        // The reference binary-searches FP32 bit patterns. Its boundary is one
        // of these probabilities whenever the requested target mass is positive.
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
            // Tied probability records already occur in ascending token ID.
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
        // Finish all shared p[] reads used to find the cutoff before applying it.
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

// Depth-indexed tree sampler: every node at depth `d` uses `seed + d * seed_stride`,
// matching standard autoregressive decode bit-for-bit along any accepted root-to-leaf path.
extern "C" __global__ void ion_sample_topk_finish_tree(const __nv_bfloat16* logits, float* stats,
    uint32_t* out, uint32_t vocab, float temperature, uint32_t k, float top_p, uint64_t seed,
    const SampleKey* shortlist, uint64_t seed_stride, const uint32_t* node_depths) {
    size_t row = blockIdx.y, offset = row * sample_row_words(vocab);
    uint64_t depth = static_cast<uint64_t>(node_depths[row]);
    finish_shortlist(logits + row * vocab, stats + offset, out + row, vocab, temperature, k,
        top_p, seed + depth * seed_stride, shortlist + offset / 2, nullptr);
}

struct SparseProposalBatch {
    SparseProposal records[7];
};
static_assert(sizeof(SparseProposalBatch) == 924);

// One conditional draft distribution per proposed row. The last target row
// produces an ordinary bonus sample, using its original position in the RNG stream.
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

// Extracts target-token logits and parent->child draft-token logits for <=16 tree nodes
// into `out_logits[0..16]` (target) and `out_logits[16..32]` (child) for opt-in typical acceptance.
// Grid: [1, 1, 1], Block: [32, 1, 1].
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
