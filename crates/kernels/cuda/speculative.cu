// M5 speculative decoding & unified zero-copy kernels:
//   - ion_tree_attention_mask : applies speculative draft-tree visibility mask
//   - ion_gdn_rollback        : copies GDN recurrent state + conv tail snapshot
//   - ion_mtp_combine         : fused dual RMSNorm + concat for Qwen4 MTP head
//   - ion_ple_gather_gpu      : GPU-side PLE gather for UnifiedCoherentArena (DGX Spark)

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

static __device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16(x);
}

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0u && mant == 0u) return sign ? -0.0f : 0.0f;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val;
    if (exp == 0u) {
        val = ldexpf((float)mant, -9);
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

static __device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static __device__ __forceinline__ uint64_t ple_row_id(
    uint32_t t0,
    uint32_t t1,
    uint32_t t2,
    uint32_t row_idx,
    uint64_t num_entries
) {
    uint64_t h = splitmix64((uint64_t)t0);
    h = splitmix64(h ^ ((uint64_t)t1 + 0x517CC1B727220A95ULL));
    h = splitmix64(h ^ ((uint64_t)t2 + 0x94D049BB133111EBULL));
    h = splitmix64(h ^ (uint64_t)row_idx);
    return h % num_entries;
}

// Applies a speculative draft-tree visibility mask to attention score logits
// `scores[heads, tree_size, tree_size]`.
// Node `key_idx` is visible to `query_idx` iff `key_idx` is `query_idx` or an
// ancestor of `query_idx` via `parent_idx` (`parent_idx[root] = -1`).
extern "C" __global__ void ion_tree_attention_mask(
    float* __restrict__ scores,
    const int32_t* __restrict__ parent_idx,
    uint32_t heads,
    uint32_t tree_size
) {
    uint32_t h = blockIdx.y;
    uint32_t q = blockIdx.x;
    uint32_t k = threadIdx.x;
    if (h >= heads || q >= tree_size || k >= tree_size) return;

    bool visible = false;
    int32_t cur = (int32_t)q;
    for (uint32_t depth = 0; depth <= tree_size && cur >= 0 && cur < (int32_t)tree_size; ++depth) {
        if (cur == (int32_t)k) {
            visible = true;
            break;
        }
        int32_t next = parent_idx[cur];
        if (next == cur || next >= (int32_t)tree_size) break;
        cur = next;
    }

    if (!visible) {
        scores[((size_t)h * tree_size + q) * tree_size + k] = -1.0e30f;
    }
}

// Vectorized GPU copy restoring (or snapshotting) one Gated DeltaNet layer's
// recurrent state matrix (FP32) and causal conv tail (BF16).
extern "C" __global__ void ion_gdn_rollback(
    float* __restrict__ dst_rec_state,
    const float* __restrict__ src_rec_state,
    uint32_t rec_f32_count,
    __nv_bfloat16* __restrict__ dst_conv_tail,
    const __nv_bfloat16* __restrict__ src_conv_tail,
    uint32_t conv_bf16_count
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    uint32_t rec_vec4 = rec_f32_count / 4;
    float4* dst4 = reinterpret_cast<float4*>(dst_rec_state);
    const float4* src4 = reinterpret_cast<const float4*>(src_rec_state);
    for (uint32_t i = tid; i < rec_vec4; i += stride) {
        dst4[i] = src4[i];
    }
    for (uint32_t i = rec_vec4 * 4 + tid; i < rec_f32_count; i += stride) {
        dst_rec_state[i] = src_rec_state[i];
    }

    for (uint32_t i = tid; i < conv_bf16_count; i += stride) {
        dst_conv_tail[i] = src_conv_tail[i];
    }
}

// Fused Qwen4 MTP input combination:
//   out[0..hidden]          = RMSNorm(embed, embed_norm_w)
//   out[hidden..2*hidden]   = RMSNorm(hidden_state, hidden_norm_w)
// One block of 256 threads computes both norms and writes `out[2 * hidden]`.
extern "C" __global__ void ion_mtp_combine(
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ hidden_state,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    const __nv_bfloat16* __restrict__ hidden_norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t hidden,
    float eps
) {
    __shared__ float smem_e[256];
    __shared__ float smem_h[256];
    uint32_t tid = threadIdx.x;

    float sum_e = 0.0f;
    float sum_h = 0.0f;
    for (uint32_t c = tid; c < hidden; c += blockDim.x) {
        float ve = bf16_to_f32(embed[c]);
        float vh = bf16_to_f32(hidden_state[c]);
        sum_e += ve * ve;
        sum_h += vh * vh;
    }
    smem_e[tid] = sum_e;
    smem_h[tid] = sum_h;
    __syncthreads();

    for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            smem_e[tid] += smem_e[tid + off];
            smem_h[tid] += smem_h[tid + off];
        }
        __syncthreads();
    }

    float inv_e = rsqrtf(smem_e[0] / (float)hidden + eps);
    float inv_h = rsqrtf(smem_h[0] / (float)hidden + eps);

    for (uint32_t c = tid; c < hidden; c += blockDim.x) {
        float ve = bf16_to_f32(embed[c]) * inv_e * bf16_to_f32(embed_norm_w[c]);
        float vh = bf16_to_f32(hidden_state[c]) * inv_h * bf16_to_f32(hidden_norm_w[c]);
        out[c] = f32_to_bf16(ve);
        out[hidden + c] = f32_to_bf16(vh);
    }
}

// GPU-side PLE n-gram gather directly from UnifiedCoherentArena (DGX Spark zero-copy).
// `triples[tokens * 3]` holds `(t0, t1, t2)` for each token to gather.
// Supports BF16 (`is_fp8 == 0`) and FP8 E4M3fn + optional block-128 FP32 `scale_inv` (`is_fp8 == 1`).
extern "C" __global__ void ion_ple_gather_gpu(
    const uint8_t* __restrict__ table,
    const float* __restrict__ scale_inv,
    const uint32_t* __restrict__ triples,
    __nv_bfloat16* __restrict__ out,
    uint32_t tokens,
    uint32_t row_dim,
    uint64_t num_entries,
    uint32_t rows_per_token,
    uint32_t is_fp8
) {
    uint32_t tok = blockIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= tokens || col >= row_dim) return;

    uint32_t t0 = triples[tok * 3 + 0];
    uint32_t t1 = triples[tok * 3 + 1];
    uint32_t t2 = triples[tok * 3 + 2];

    float acc = 0.0f;
    if (is_fp8) {
        uint32_t scale_cols = (row_dim + 127u) / 128u;
        uint32_t sc = col / 128u;
        for (uint32_t r = 0; r < rows_per_token; ++r) {
            uint64_t row_id = ple_row_id(t0, t1, t2, r, num_entries);
            uint8_t byte = table[row_id * (uint64_t)row_dim + col];
            float scale = 1.0f;
            if (scale_inv != nullptr) {
                scale = scale_inv[(row_id / 128ULL) * (uint64_t)scale_cols + sc];
            }
            acc += fp8_e4m3_to_f32(byte) * scale;
        }
    } else {
        const __nv_bfloat16* tbl = reinterpret_cast<const __nv_bfloat16*>(table);
        for (uint32_t r = 0; r < rows_per_token; ++r) {
            uint64_t row_id = ple_row_id(t0, t1, t2, r, num_entries);
            acc += bf16_to_f32(tbl[row_id * (uint64_t)row_dim + col]);
        }
    }
    out[(size_t)tok * row_dim + col] = f32_to_bf16(acc / (float)rows_per_token);
}

struct OfficialPleTreeMetadata {
    int64_t multipliers[3];
    uint64_t heads_per_ngram;
    uint64_t eos;
    uint64_t head_dim;
    uint64_t total_rows;
    uint64_t shards;
};

extern "C" __global__ void ion_ple_gather_official_tree(
    const OfficialPleTreeMetadata* meta, const uint16_t* lookup,
    const uint32_t* tokens, const int32_t* parents, uint16_t* out,
    uint64_t prefix, uint32_t heads
) {
    const uint32_t node = blockIdx.y;
    const uint32_t head = blockIdx.x * 4 + threadIdx.x / 32;
    if (head >= heads) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t head_dim = meta->head_dim;
    uint64_t row_ptr = 0;
    if (lane == 0) {
        const int32_t parent = parents[node];
        const uint32_t eos = meta->eos;
        const uint32_t previous = parent >= 0 ? tokens[parent] : uint32_t(prefix);
        uint64_t hash = uint64_t(tokens[node]) * uint64_t(meta->multipliers[0]);
        hash ^= uint64_t(previous) * uint64_t(meta->multipliers[1]);
        if (head >= meta->heads_per_ngram) {
            const int32_t grandparent = parent >= 0 ? parents[parent] : -1;
            const uint32_t older = previous == eos ? eos : grandparent >= 0
                ? tokens[grandparent] : parent >= 0 ? uint32_t(prefix) : uint32_t(prefix >> 32);
            hash ^= uint64_t(older) * uint64_t(meta->multipliers[2]);
        }
        const auto* offsets = reinterpret_cast<const int64_t*>(meta + 1);
        const auto* vocabs = offsets + heads;
        const auto* starts = reinterpret_cast<const uint64_t*>(vocabs + heads);
        const auto* shard_ptrs = starts + meta->shards;
        const int64_t vocab = vocabs[head];
        const int64_t remainder = int64_t(hash) % vocab;
        const uint64_t row_id = uint64_t(remainder >= 0 ? remainder : remainder + vocab) + uint64_t(offsets[head]);
        const uint64_t row = min(row_id, meta->total_rows - 1);
        uint32_t lo = 0, hi = meta->shards;
        while (lo + 1 < hi) {
            const uint32_t mid = (hi + lo) / 2;
            if (row < starts[mid]) hi = mid;
            else lo = mid;
        }
        row_ptr = shard_ptrs[lo] + (row - starts[lo]) * head_dim;
    }
    row_ptr = __shfl_sync(0xffffffffu, row_ptr, 0);
    const auto* source = reinterpret_cast<const uint8_t*>(row_ptr);
    const size_t output = (size_t(node) * heads + head) * head_dim;
    for (uint32_t i = lane; i < head_dim / 4; i += 32) {
        const auto* bytes = source + 4 * i;
        const uint32_t codes = (row_ptr & 3)
            ? uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8)
                | (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24)
            : reinterpret_cast<const uint32_t*>(bytes)[0];
        const ushort4 values = make_ushort4(
            lookup[codes & 255], lookup[(codes >> 8) & 255],
            lookup[(codes >> 16) & 255], lookup[codes >> 24]
        );
        reinterpret_cast<ushort4*>(out + output)[i] = values;
    }
}
