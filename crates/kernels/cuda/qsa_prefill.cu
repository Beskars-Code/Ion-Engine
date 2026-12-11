#include "qsa_common.cuh"

#include <mma.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
struct QsaPrefillBlock {
    uint32_t physical;
    uint32_t valid[2];
};

__device__ __forceinline__ QsaPrefillBlock next_sparse_block(
    uint32_t lookahead_id,
    uint32_t lookahead_original,
    uint32_t& cursor_lo,
    uint32_t& cursor_hi,
    uint32_t seq_lo,
    uint32_t seq_hi,
    const uint32_t* block_table,
    const QsaStagedBlocks* staged
) {
    const uint32_t lo = __shfl_sync(0xffffffffu, lookahead_original, cursor_lo);
    const uint32_t hi = __shfl_sync(0xffffffffu, lookahead_original, 4u + cursor_hi);
    const uint32_t source = lo <= hi ? cursor_lo : 4u + cursor_hi;
    cursor_lo += lo <= hi;
    cursor_hi += hi <= lo;
    const uint32_t original = min(lo, hi);
    if (original == 0xffffffffu) return {0u, {0u, 0u}};

    const uint32_t pos = original * 4u;
    const uint32_t valid_lo = lo == original && pos < seq_lo ? min(4u, seq_lo - pos) : 0u;
    const uint32_t valid_hi = hi == original && pos < seq_hi ? min(4u, seq_hi - pos) : 0u;
    const uint32_t physical = staged
        ? __shfl_sync(0xffffffffu, lookahead_id, source) * 4u
        : map_kv_slot(block_table, pos);
    return {physical, {valid_lo, valid_hi}};
}

__device__ __forceinline__ uint4 qsa_load_matrix_x4(const uint4* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint4 words;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(words.x), "=r"(words.y), "=r"(words.z), "=r"(words.w) : "r"(addr) : "memory");
    return words;
}

__device__ __forceinline__ uint2 qsa_load_matrix_x2(const uint4* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint2 words;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(words.x), "=r"(words.y) : "r"(addr) : "memory");
    return words;
}

__device__ __forceinline__ uint2 qsa_load_matrix_x2_trans(const uint4* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint2 words;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(words.x), "=r"(words.y) : "r"(addr) : "memory");
    return words;
}

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    const __nv_bfloat162 packed = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ float2 unpack_bf16(uint32_t packed) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed));
}

__device__ __forceinline__ uint4 load_nvfp4_vector(
    const uint32_t* cache,
    const uint8_t* scales,
    uint32_t token,
    uint32_t kv_head,
    uint32_t lane
) {
    const uint64_t slot = static_cast<uint64_t>(token) * 2u + kv_head;
    const uint32_t packed = cache[slot * 32u + lane];
    const __nv_bfloat162 scale = __float2bfloat162_rn(qsa_fp8_to_f32(scales[slot * 16u + lane / 2u]));
    uint4 value;
    auto* words = reinterpret_cast<uint32_t*>(&value);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t raw = packed >> (i * 8u);
        const uint32_t lo = raw & 7u;
        const uint32_t hi = (raw >> 4) & 7u;
        constexpr uint32_t low_bytes_0_to_3 = 0xc0800000u;
        constexpr uint32_t low_bytes_4_to_7 = 0xc0804000u;
        constexpr uint32_t high_bytes_0_to_3 = 0x3f3f3f00u;
        constexpr uint32_t high_bytes_4_to_7 = 0x40404040u;
        const uint32_t low_bytes = __byte_perm(low_bytes_0_to_3, low_bytes_4_to_7, (hi << 8) | lo);
        const uint32_t high_bytes = __byte_perm(high_bytes_0_to_3, high_bytes_4_to_7, (hi << 12) | (lo << 4));
        const uint32_t sign_bits = ((raw & 8u) << 12) | ((raw & 128u) << 24);
        const uint32_t bf16 = low_bytes | high_bytes | sign_bits;
        const __nv_bfloat162 scaled = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&bf16), scale);
        words[i] = *reinterpret_cast<const uint32_t*>(&scaled);
    }
    return value;
}

struct QsaPrefillSoftmax {
    float max_score = -1.0e30f;
    float sum = 0.0f;

    __device__ __forceinline__ float update(
        const float (&score)[4], const bool (&active)[4], float (&prob)[4]
    ) {
        float tile_max = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
        const float new_max = fmaxf(max_score, tile_max);
        const float alpha = __expf(max_score - new_max);
        max_score = new_max;

        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            prob[i] = active[i] ? __expf(score[i] - new_max) : 0.0f;
        }
        float tile_sum = (prob[0] + prob[1]) + (prob[2] + prob[3]);
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1);
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 2);
        sum = fmaf(sum, alpha, tile_sum);
        return alpha;
    }
};
#endif

extern "C" __global__ __launch_bounds__(128) void ion_qsa_sparse_attn_nvfp4_prefill_tc(
    const __nv_bfloat16* __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const uint32_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_scales,
    const uint32_t* __restrict__ selected_blocks,
    const uint32_t* __restrict__ selected_counts,
    __nv_bfloat16* __restrict__ out,
    const uint32_t*,
    const uint32_t* __restrict__ block_table,
    const QsaStagedBlocks* __restrict__ staged,
    uint32_t tokens,
    uint32_t start_pos,
    uint32_t,
    uint32_t,
    uint32_t,
    uint32_t,
    uint32_t selected_stride,
    uint32_t
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t pair = lane & 3u;
    const uint32_t head = lane >> 2;
    const uint32_t matrix_row = lane & 7u;
    const uint32_t matrix_id = lane >> 3;
    const uint32_t row = blockIdx.x * 2u;
    const uint32_t kv_head = blockIdx.y;
    const bool has_second = row + 1u < tokens;
    const uint32_t count_lo = selected_counts[row];
    const uint32_t count_hi = has_second ? selected_counts[row + 1u] : 0u;
    const uint32_t seq_lo = start_pos + row + 1u;
    const uint32_t seq_hi = has_second ? seq_lo + 1u : 0u;
    const uint32_t* selected = selected_blocks + static_cast<uint64_t>(row) * selected_stride;
    constexpr uint32_t HEAD_DIM = 256u;
    constexpr uint32_t Q_HEADS = 16u;
    constexpr uint32_t Q_HEADS_PER_KV = 8u;
    constexpr uint32_t Q_ROW_WIDTH = Q_HEADS * HEAD_DIM;
    const uint64_t q_row = (static_cast<uint64_t>(row) * Q_HEADS + kv_head * Q_HEADS_PER_KV) * HEAD_DIM;

    union QueryKeyStorage {
        uint4 queries[16][32];
        uint4 keys[16][32];
    };
    __shared__ QueryKeyStorage storage;
    __shared__ uint4 values[16][32];
    __shared__ float logits[4][4][32];

    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const uint32_t query_head = warp * 4u + h;
        const uint32_t token_index = query_head / Q_HEADS_PER_KV;
        const uint32_t head_index = query_head % Q_HEADS_PER_KV;
        const auto* src = reinterpret_cast<const uint4*>(q + q_row + token_index * Q_ROW_WIDTH + head_index * HEAD_DIM);
        storage.queries[query_head][lane ^ head_index] = token_index == 0u || has_second
            ? src[lane] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const uint32_t q_index = matrix_row + (matrix_id & 1u) * 8u;
    const uint32_t k_index = matrix_row + (warp / 2u) * 8u;
    const uint32_t dot_column_base = (warp & 1u) * 16u;
    uint4 query_fragments[8];
    #pragma unroll
    for (uint32_t d = 0u; d < 8u; ++d) {
        const uint32_t column = (dot_column_base + d * 2u + matrix_id / 2u) ^ matrix_row;
        query_fragments[d] = qsa_load_matrix_x4(&storage.queries[q_index][column]);
    }
    __syncthreads();

    uint32_t next_lo = 0u, next_hi = 0u;
    QsaPrefillSoftmax softmax[2];
    float acc[8][4] = {};

    while (next_lo < count_lo || next_hi < count_hi) {
        uint32_t lookahead = 0xffffffffu;
        const uint32_t ahead = lane & 3u;
        if (lane < 4u && next_lo + ahead < count_lo) {
            lookahead = selected[next_lo + ahead];
        }
        if (lane >= 4u && lane < 8u && next_hi + ahead < count_hi) {
            lookahead = selected[selected_stride + next_hi + ahead];
        }
        const uint32_t original = staged && lookahead != 0xffffffffu
            ? staged->blocks()[lookahead] : lookahead;

        QsaPrefillBlock tiles[4];
        uint32_t lo = 0u, hi = 0u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            tiles[b] = next_sparse_block(lookahead, original, lo, hi, seq_lo, seq_hi, block_table, staged);
        }
        next_lo = min(count_lo, next_lo + lo);
        next_hi = min(count_hi, next_hi + hi);

        uint32_t active_masks[2] = {};
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            active_masks[0] |= ((1u << tiles[b].valid[0]) - 1u) << (b * 4u);
            active_masks[1] |= ((1u << tiles[b].valid[1]) - 1u) << (b * 4u);
        }
        auto& tile_data = warp < 2u ? storage.keys : values;
        const uint32_t* cache = warp < 2u ? k_cache : v_cache;
        const uint8_t* scales = warp < 2u ? k_scales : v_scales;
        const bool second_half = (warp & 1u) != 0u;
        const QsaPrefillBlock warp_blocks[2] = {
            second_half ? tiles[2] : tiles[0],
            second_half ? tiles[3] : tiles[1],
        };
        #pragma unroll
        for (uint32_t b = 0u; b < 2u; ++b) {
            const auto& block = warp_blocks[b];
            const uint32_t valid = max(block.valid[0], block.valid[1]);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (j < valid) {
                    packed = load_nvfp4_vector(cache, scales, block.physical + j, kv_head, lane);
                }
                const uint32_t tile_row = (warp & 1u) * 8u + b * 4u + j;
                tile_data[tile_row][lane ^ (tile_row & 7u)] = packed;
            }
        }
        __syncthreads();

        float scores[4] = {};
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; d += 2u) {
            const uint4 a = query_fragments[d / 2u];
            const uint2 b = qsa_load_matrix_x2(&storage.keys[k_index][(dot_column_base + d + (matrix_id & 1u)) ^ matrix_row]);
            qsa_mma_bf16_16x8(scores, a.x, a.y, a.z, a.w, b.x, b.y);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) logits[warp][i][lane] = scores[i];
        __syncthreads();

        uint32_t p[4], p_err[4];
        float alpha[2];
        #pragma unroll
        for (uint32_t t = 0u; t < 2u; ++t) {
            float score[4], prob[4];
            bool active[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t k = (i / 2u) * 8u + pair * 2u + (i & 1u);
                active[i] = ((active_masks[t] >> k) & 1u) != 0u;
                const uint32_t score_component = t * 2u + (i & 1u);
                const uint32_t score_warp = i & 2u;
                score[i] = active[i]
                    ? (logits[score_warp][score_component][lane] +
                       logits[score_warp + 1u][score_component][lane]) * (1.0f / 16.0f)
                    : -1.0e30f;
            }
            alpha[t] = softmax[t].update(score, active, prob);
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                p[i * 2u + t] = pack_bf16(prob[i * 2u], prob[i * 2u + 1u]);
                const float2 main = unpack_bf16(p[i * 2u + t]);
                p_err[i * 2u + t] = pack_bf16(prob[i * 2u] - main.x, prob[i * 2u + 1u] - main.y);
            }
        }
        #pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) {
            const uint32_t v_index = lane & 15u;
            const uint2 v = qsa_load_matrix_x2_trans(&values[v_index][(warp * 8u + d) ^ matrix_row]);
            acc[d][0] *= alpha[0];
            acc[d][1] *= alpha[0];
            acc[d][2] *= alpha[1];
            acc[d][3] *= alpha[1];
            qsa_mma_bf16_16x8(acc[d], p_err[0], p_err[1], p_err[2], p_err[3], v.x, v.y);
            qsa_mma_bf16_16x8(acc[d], p[0], p[1], p[2], p[3], v.x, v.y);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
        if (t == 1u && !has_second) break;
        const float inv = 1.0f / softmax[t].sum;
        auto* dst = reinterpret_cast<__nv_bfloat162*>(out + q_row + t * Q_ROW_WIDTH + head * HEAD_DIM);
        #pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) {
            dst[(warp * 8u + d) * 4u + pair] =
                __floats2bfloat162_rn(acc[d][t * 2u] * inv, acc[d][t * 2u + 1u] * inv);
        }
    }
#endif
}

extern "C" __global__ void ion_qsa_block_scores_compressed_prefill(
    const __nv_bfloat16* __restrict__ idx_q,
    const uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ block_scores,
    const uint32_t*,
    const uint32_t* __restrict__ block_table,
    uint32_t,
    uint32_t start_pos,
    uint32_t,
    uint32_t,
    uint32_t,
    uint32_t scores_stride,
    uint32_t
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda::wmma;
    constexpr uint32_t tile = 16u;
    constexpr uint32_t head_dim = 128u;
    constexpr uint32_t key_stride = head_dim + tile;
    constexpr uint32_t heads = 4u;
    constexpr uint32_t group_tokens = 4u;
    constexpr uint32_t vectors_per_group = head_dim / 8u;
    const uint32_t first_group = blockIdx.x * (2u * tile);
    const uint32_t first_token = blockIdx.y * tile;
    const uint32_t group_end = min((start_pos + first_token + tile) / group_tokens, scores_stride);
    if (first_group >= group_end) return;

    __shared__ __align__(32) __nv_bfloat16 keys[2][tile * key_stride];
    __shared__ __align__(32) float dots[4][tile * tile];
    auto* target = reinterpret_cast<uint4*>(keys);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x / 32u;
    const uint32_t v_col = threadIdx.x % vectors_per_group;
    const uint32_t first_key = threadIdx.x / vectors_per_group;
    uint32_t physical_group[2] = {first_group, first_group + tile};
    if (block_table) {
        physical_group[0] = block_table[first_group / tile] * tile;
        if (first_group + tile < group_end) {
            physical_group[1] = block_table[first_group / tile + 1u] * tile;
        }
    }
    #pragma unroll
    for (uint32_t list = 0u; list < 2u; ++list) {
        const auto* source = reinterpret_cast<const uint2*>(
            idx_k_cache + static_cast<uint64_t>(physical_group[list]) * head_dim
        );
        #pragma unroll
        for (uint32_t key = first_key; key < tile; key += 8u) {
            uint4 dst = make_uint4(0u, 0u, 0u, 0u);
            if (first_group + list * tile + key < group_end) {
                const uint2 raw = source[key * vectors_per_group + v_col];
                dst.x = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.x));
                dst.y = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.x >> 16));
                dst.z = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.y));
                dst.w = qsa_fp8x2_to_bf162_bits(static_cast<uint16_t>(raw.y >> 16));
            }
            target[(list * tile + key) * (key_stride / 8u) + v_col] = dst;
        }
    }
    __syncthreads();

    const uint32_t warp_token = first_token + warp * (tile / heads);
    const auto* query = idx_q + static_cast<uint64_t>(warp_token) * heads * head_dim;
    fragment<matrix_a, tile, tile, tile, __nv_bfloat16, row_major> a;
    fragment<matrix_b, tile, tile, tile, __nv_bfloat16, col_major> b;
    fragment<accumulator, tile, tile, tile, float> acc[2];
    const bool both = first_group + tile < group_end;
    fill_fragment(acc[0], 0.0f);
    fill_fragment(acc[1], 0.0f);
    #pragma unroll
    for (uint32_t d = 0u; d < head_dim; d += tile) {
        load_matrix_sync(a, query + d, head_dim);
        load_matrix_sync(b, keys[0] + d, key_stride);
        mma_sync(acc[0], a, b, acc[0]);
        if (both) {
            load_matrix_sync(b, keys[1] + d, key_stride);
            mma_sync(acc[1], a, b, acc[1]);
        }
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    #pragma unroll
    for (uint32_t list = 0u; list < 2u; ++list) {
        if (list == 1u && !both) break;
        store_matrix_sync(dots[warp], acc[list], tile, mem_row_major);
        __syncwarp();
        #pragma unroll
        for (uint32_t cell = lane; cell < (tile / heads) * tile; cell += 32u) {
            const uint32_t token_in_warp = cell / tile;
            const uint32_t token = warp_token + token_in_warp;
            const uint32_t col = cell % tile;
            const uint32_t group = first_group + list * tile + col;
            const uint32_t row_group_end = (start_pos + token + 1u) / group_tokens;
            if (group >= row_group_end || group >= scores_stride) continue;
            float score = 0.0f;
            #pragma unroll
            for (uint32_t h = 0; h < heads; ++h) {
                const float dot = dots[warp][(token_in_warp * heads + h) * tile + col];
                if (dot > 0.0f) score += dot * inv_sqrt_d;
            }
            block_scores[static_cast<uint64_t>(token) * scores_stride + group] = score;
        }
        __syncwarp();
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void ion_qsa_select_topk_prefill(
    const float* __restrict__ block_scores,
    uint32_t* __restrict__ selected_blocks,
    uint32_t* __restrict__ selected_counts,
    const uint32_t*,
    uint32_t,
    uint32_t start_pos,
    uint32_t block_size,
    uint32_t scores_stride,
    uint32_t want
) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t seq_len = start_pos + row + 1u;
    const uint32_t n = min(seq_len / block_size, scores_stride);
    const uint32_t has_tail = seq_len % block_size != 0u;
    const uint32_t selected = min(n, want);
    auto* out = selected_blocks + static_cast<uint64_t>(row) * (want + 1u);
    if (tid == 0u) {
        if (has_tail) out[selected] = n;
        selected_counts[row] = selected + has_tail;
    }
    if (n <= want) {
        for (uint32_t b = tid; b < n; b += 256u) out[b] = b;
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_counts[8];
    __shared__ uint32_t cutoff[3];
    const float* scores = block_scores + static_cast<uint64_t>(row) * scores_stride;
    uint32_t prefix = 0u, prefix_mask = 0u, remaining = want;
    bool take_bucket = false;

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t base = 0u; base < n; base += 256u) {
            const uint32_t i = base + tid;
            const uint32_t key = i < n ? float_to_ordered_u32(scores[i]) : 0u;
            const bool active = i < n && (key & prefix_mask) == prefix;
            const uint32_t valid = __ballot_sync(0xffffffffu, active);
            if (active) {
                const uint32_t digit = (key >> shift) & 255u;
                const uint32_t voters = __match_any_sync(valid, digit);
                if (lane == static_cast<uint32_t>(__ffs(voters) - 1)) {
                    atomicAdd(&hist[digit], __popc(voters));
                }
            }
        }
        __syncthreads();

        const uint32_t bin_count = hist[tid];
        uint32_t inclusive = bin_count;
        #pragma unroll
        for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
            const uint32_t next = __shfl_down_sync(0xffffffffu, inclusive, offset);
            if (lane + offset < 32u) inclusive += next;
        }
        if (lane == 0u) warp_counts[warp] = inclusive;
        __syncthreads();

        uint32_t above = inclusive - bin_count;
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (w > warp) above += warp_counts[w];
        }
        if (above < remaining && remaining <= above + bin_count) {
            cutoff[0] = tid;
            cutoff[1] = remaining - above;
            cutoff[2] = bin_count;
        }
        __syncthreads();
        prefix |= cutoff[0] << shift;
        prefix_mask |= 255u << shift;
        remaining = cutoff[1];
        take_bucket = remaining == cutoff[2];
        __syncthreads();
        if (take_bucket) break;
    }

    const uint32_t below_lane = (1u << lane) - 1u;
    uint32_t emitted = 0u, used_ties = 0u;
    for (uint32_t base = 0u; base < n && emitted < want; base += 1024u) {
        uint32_t picked[4], ties[4];
        const uint32_t warp_start = base + warp * 128u;
        const bool needs_ties = !take_bucket && used_ties < remaining;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t at = warp_start + i * 32u + lane;
            const uint32_t key = at < n ? float_to_ordered_u32(scores[at]) : 0u;
            picked[i] = __ballot_sync(0xffffffffu, at < n && (key > prefix || (take_bucket && key == prefix)));
            ties[i] = needs_ties ? __ballot_sync(0xffffffffu, at < n && key == prefix) : 0u;
        }
        if (needs_ties) {
            if (lane == 0u) {
                warp_counts[warp] = __popc(ties[0]) + __popc(ties[1]) + __popc(ties[2]) + __popc(ties[3]);
            }
            __syncthreads();
            uint32_t earlier = used_ties;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t count = warp_counts[w];
                if (w < warp) earlier += count;
                used_ties += count;
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const bool take = (ties[i] & (1u << lane)) && earlier + __popc(ties[i] & below_lane) < remaining;
                picked[i] |= __ballot_sync(0xffffffffu, take);
                earlier += __popc(ties[i]);
            }
            __syncthreads();
        }

        if (lane == 0u) {
            warp_counts[warp] = __popc(picked[0]) + __popc(picked[1]) + __popc(picked[2]) + __popc(picked[3]);
        }
        __syncthreads();
        uint32_t write_at = emitted;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t count = warp_counts[w];
            if (w < warp) write_at += count;
            emitted += count;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (picked[i] & (1u << lane)) {
                out[write_at + __popc(picked[i] & below_lane)] = warp_start + i * 32u + lane;
            }
            write_at += __popc(picked[i]);
        }
        __syncthreads();
    }
}
