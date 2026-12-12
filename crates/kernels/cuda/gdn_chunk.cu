#include <cuda_bf16.h>
#include <stdint.h>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

namespace {

using Bf16 = __nv_bfloat16;
constexpr int Tile = 16;
constexpr int Dim = 128;
constexpr int Groups = Dim / Tile;
constexpr int Threads = 128;
constexpr float QueryScale = 0.08838834764831845f;
constexpr float ProjectionErrorScale = QueryScale * 0x1p-13f;

struct alignas(32) GdnVectors {
    float key[Tile * Dim];
    alignas(32) Bf16 query[Tile * Dim];
    float query_norm[Tile];
};

struct GdnWeights {
    float predict[Tile * Tile];
    float read[Tile * Tile];
    float entering[Tile];
    float tail[Tile];
    float beta[Tile];
    float decay;
};

static_assert(sizeof(GdnVectors) == 12352);
static_assert(sizeof(GdnWeights) == 2244);

struct alignas(32) ProjectionScratch {
    float key_products[Groups][Tile * Tile];
    float query_products[3][Tile * Tile];
};

__device__ __forceinline__ float group_sum(const float (&x)[Groups]) {
    return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
}

__device__ __forceinline__ uint32_t packed_bf16(Bf16 a, Bf16 b) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(a))
           | (static_cast<uint32_t>(__bfloat16_as_ushort(b)) << 16);
}

__device__ __forceinline__ void query_mma(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void state_pair(
    const float* state, int row, int col, uint32_t& high, uint32_t& low
) {
    const float a = state[row * Tile + col], b = state[(row + 1) * Tile + col];
    const Bf16 ah = __float2bfloat16_rn(a), bh = __float2bfloat16_rn(b);
    high = packed_bf16(ah, bh);
    low = packed_bf16(__float2bfloat16_rn(a - __bfloat162float(ah)),
                      __float2bfloat16_rn(b - __bfloat162float(bh)));
}

__device__ __forceinline__ void query_product(
    float* out, const float* state, const Bf16* query, int split, int lane
) {
    const int group = lane / 4;
    const int pair = lane % 4 * 2;
    float products[2][4] = {};
    for (int k = split * Tile; k < Dim; k += 3 * Tile) {
        const int d = k + pair;
        const auto* q0 = reinterpret_cast<const uint32_t*>(query + group * Dim + d);
        const auto* q1 = reinterpret_cast<const uint32_t*>(query + (group + 8) * Dim + d);
        const uint32_t a0 = q0[0], a1 = q1[0], a2 = q0[4], a3 = q1[4];
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            uint32_t high0, high1, low0, low1;
            state_pair(state, d, group + 8 * v, high0, low0);
            state_pair(state, d + 8, group + 8 * v, high1, low1);
            query_mma(products[v], a0, a1, a2, a3, high0, high1);
            query_mma(products[v], a0, a1, a2, a3, low0, low1);
        }
    }
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        float* column = out + group * Tile + pair + 8 * v;
        column[0] = products[v][0];
        column[1] = products[v][1];
        column[8 * Tile] = products[v][2];
        column[8 * Tile + 1] = products[v][3];
    }
}

}

extern "C" __global__ __launch_bounds__(Threads) void ion_gdn_chunk_prepare(
    const Bf16* __restrict__ qkv, const Bf16* __restrict__ ab,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    GdnVectors* __restrict__ workspace, uint32_t tokens, uint32_t qk_heads,
    uint32_t v_heads, float eps
) {
    __shared__ float query[Tile][Dim], key[Tile][Dim];
    __shared__ float alpha[Tile], mask[Tile][Tile];
    __shared__ float gram_key[Tile][Tile], gram_query[Tile][Tile];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const uint32_t qk_head = blockIdx.x;
    if (qk_head >= qk_heads) return;
    const uint32_t start = blockIdx.y * Tile;
    const int len = min(static_cast<uint32_t>(Tile), tokens - start);
    const uint32_t qk_dim = qk_heads * Dim;
    const uint32_t stride = 2 * qk_dim + v_heads * Dim;
    GdnVectors& vectors = workspace[static_cast<size_t>(qk_head) * gridDim.y + blockIdx.y];
    GdnWeights* weights = reinterpret_cast<GdnWeights*>(workspace + static_cast<size_t>(qk_heads) * gridDim.y);

    for (int row = warp; row < Tile; row += 4) {
        const size_t token = start + row;
        const Bf16* src = qkv + token * stride + qk_head * Dim;
        float q[4], k[4], q2 = 0.0f, k2 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            q[u] = row < len ? __bfloat162float(src[d]) : 0.0f;
            k[u] = row < len ? __bfloat162float(src[qk_dim + d]) : 0.0f;
            q2 = fmaf(q[u], q[u], q2);
            k2 = fmaf(k[u], k[u], k2);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, offset);
            k2 += __shfl_xor_sync(0xffffffffu, k2, offset);
        }
        const float q_norm = rsqrtf(q2 + eps) * QueryScale;
        const float k_norm = rsqrtf(k2 + eps);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            const float qd = q[u] * q_norm, kd = k[u] * k_norm;
            query[row][d] = qd;
            key[row][d] = kd;
            vectors.query[row * Dim + d] = __float2bfloat16_rn(q[u]);
            vectors.key[row * Dim + d] = kd;
        }
        if (lane == 0) vectors.query_norm[row] = q_norm;
    }
    __syncthreads();

    for (int pair = warp; pair < len * len; pair += 4) {
        const int row = pair / len, col = pair % len;
        if (col > row) continue;
        float kk = 0.0f, kq = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            const float k = key[col][d];
            kk = fmaf(k, key[row][d], kk);
            kq = fmaf(k, query[row][d], kq);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            kk += __shfl_xor_sync(0xffffffffu, kk, offset);
            kq += __shfl_xor_sync(0xffffffffu, kq, offset);
        }
        if (lane == 0) {
            gram_key[row][col] = kk;
            gram_query[row][col] = kq;
        }
    }
    __syncthreads();

    const uint32_t heads_per_key = v_heads / qk_heads;
    for (uint32_t v = 0; v < heads_per_key; ++v) {
        const uint32_t head = qk_head * heads_per_key + v;
        GdnWeights& tile = weights[static_cast<size_t>(head) * gridDim.y + blockIdx.y];
        if (tid < Tile) {
            float decay = 1.0f, beta = 0.0f;
            if (tid < len) {
                const size_t token = start + tid;
                const Bf16* gates = ab + token * (2 * v_heads) + head;
                const float a = __bfloat162float(gates[0]) + dt_bias[head];
                const float dt = a > 20.0f ? a : log1pf(expf(a));
                decay = expf(-expf(a_log[head]) * dt);
                beta = 1.0f / (1.0f + expf(-__bfloat162float(gates[v_heads])));
            }
            alpha[tid] = decay;
            tile.beta[tid] = beta;
        }
        __syncthreads();

        if (tid < Tile) {
            float p = 1.0f;
            for (int i = tid; i >= 0; --i) {
                mask[tid][i] = p;
                p *= alpha[i];
            }
            tile.entering[tid] = p;
        }
        if (tid == Tile) {
            float p = 1.0f;
            for (int i = len - 1; i >= 0; --i) {
                tile.tail[i] = p;
                p *= alpha[i];
            }
            tile.decay = p;
        }
        __syncthreads();

        for (int i = tid; i < Tile * Tile; i += Threads) {
            const int row = i / Tile, col = i % Tile;
            if (row < len && col <= row) {
                const float p = mask[row][col];
                tile.predict[i] = p * gram_key[row][col];
                tile.read[i] = p * gram_query[row][col];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(Threads) void ion_gdn_chunk_recur(
    const Bf16* __restrict__ qkv, const GdnVectors* __restrict__ workspace,
    float* __restrict__ rec_state, Bf16* __restrict__ out,
    uint32_t tokens, uint32_t qk_heads, uint32_t v_heads
) {
    __shared__ ProjectionScratch scratch;
    __shared__ float key[Tile * Dim], state[Dim * Tile];
    __shared__ float carry[Tile * Tile], delta[Tile * Tile];
    __shared__ float predict_gram[Tile * Tile], read_gram[Tile * Tile];
    __shared__ float norm_partial[Groups][Tile], state_norm[Tile];
    __shared__ uint16_t repairs[Tile * Tile];
    __shared__ int repair_count;

    const int tid = threadIdx.x;
    const int group = tid / Tile;
    const int col = tid % Tile;
    const uint32_t head = blockIdx.x;
    const uint32_t value_offset = head * Dim + blockIdx.y * Tile;
    const uint32_t qk_dim = qk_heads * Dim;
    const uint32_t v_dim = v_heads * Dim;
    const uint32_t stride = 2 * qk_dim + v_dim;
    const uint32_t tiles = (tokens + Tile - 1) / Tile;
    const GdnWeights* weights = reinterpret_cast<const GdnWeights*>(workspace + static_cast<size_t>(qk_heads) * tiles);
    weights += static_cast<size_t>(head) * tiles;
    const uint32_t qk_head = head / (v_heads / qk_heads);
    workspace += static_cast<size_t>(qk_head) * tiles;
    float* global_state = rec_state + static_cast<size_t>(head) * Dim * Dim + blockIdx.y * Tile;
    const int row0 = group * Tile;
    float columns[Tile];
    #pragma unroll
    for (int j = 0; j < Tile; ++j) columns[j] = global_state[(row0 + j) * Dim + col];

    for (uint32_t index = 0; index < tiles; ++index) {
        if (tid == 0) repair_count = 0;
        const GdnWeights& tile = weights[index];
        const GdnVectors& vectors = workspace[index];
        const uint32_t start = index * Tile;
        const int len = min(static_cast<uint32_t>(Tile), tokens - start);
        const Bf16* input = qkv + static_cast<size_t>(start) * stride + 2 * qk_dim + value_offset;

        for (int i = tid; i < Tile * Dim; i += Threads) key[i] = vectors.key[i];
        for (int i = tid; i < Tile * Tile; i += Threads) {
            const int t = i / Tile, a = i % Tile;
            if (t < len && a <= t) {
                predict_gram[i] = tile.predict[i];
                read_gram[i] = tile.read[i];
            }
        }
        float s2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < Tile; ++j) {
            const float s = columns[j];
            state[(row0 + j) * Tile + col] = s;
            s2 = fmaf(s, s, s2);
        }
        norm_partial[group][col] = s2;
        __syncthreads();

        float predict[Tile] = {};
        #pragma unroll
        for (int j = 0; j < Tile; ++j) {
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                predict[t] = fmaf(columns[j], key[t * Dim + row0 + j], predict[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < Tile; ++t) scratch.key_products[group][t * Tile + col] = predict[t];
        __syncthreads();

        if (tid < Tile) {
            float n[Groups];
            #pragma unroll
            for (int g = 0; g < Groups; ++g) n[g] = norm_partial[g][tid];
            state_norm[tid] = sqrtf(group_sum(n));
            float history[Tile] = {};
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < len) {
                    float residual = 0.0f;
                    #pragma unroll
                    for (int a = t - 1; a >= 0; --a) {
                        residual = fmaf(predict_gram[t * Tile + a], history[a], residual);
                    }
                    float partial[Groups];
                    #pragma unroll
                    for (int g = 0; g < Groups; ++g) partial[g] = scratch.key_products[g][t * Tile + tid];
                    const float prediction = fmaf(tile.entering[t], group_sum(partial), residual);
                    const float v = __bfloat162float(input[static_cast<size_t>(t) * stride + tid]);
                    history[t] = tile.beta[t] * (v - prediction);
                }
                delta[t * Tile + tid] = history[t];
            }
        }
        const int warp = tid / 32;
        if (warp > 0) {
            const int split = warp - 1;
            query_product(scratch.query_products[split], state, vectors.query, split, tid % 32);
        }
        __syncthreads();

        for (int i = tid; i < len * Tile; i += Threads) {
            const int t = i / Tile;
            float local = 0.0f;
            for (int a = t; a >= 0; --a) {
                local = fmaf(read_gram[t * Tile + a], delta[a * Tile + col], local);
            }
            const float projection = (scratch.query_products[0][i] + scratch.query_products[1][i])
                                   + scratch.query_products[2][i];
            const float decay = tile.entering[t];
            const float value = fmaf(decay, projection * vectors.query_norm[t], local);
            const float error = decay * state_norm[col] * ProjectionErrorScale;
            const Bf16 lower = __float2bfloat16_rn(__fsub_rd(value, error));
            const Bf16 upper = __float2bfloat16_rn(__fadd_ru(value, error));
            const bool ambiguous = !isfinite(value) || __bfloat16_as_ushort(lower) != __bfloat16_as_ushort(upper);
            const unsigned lanes = __activemask();
            const unsigned needs_repair = __ballot_sync(lanes, ambiguous);
            if (needs_repair) {
                const int leader = __ffs(needs_repair) - 1;
                const int lane = tid % 32;
                const int local_base = lane == leader ? atomicAdd(&repair_count, __popc(needs_repair)) : 0;
                const int base = __shfl_sync(lanes, local_base, leader);
                if (ambiguous) {
                    repairs[base + __popc(needs_repair & ((1u << lane) - 1u))] = i;
                    carry[i] = local;
                }
            }
            if (!ambiguous) out[static_cast<size_t>(start + t) * v_dim + value_offset + col] = lower;
        }

        float update[Tile] = {};
        #pragma unroll
        for (int a = 0; a < Tile; ++a) {
            const float d = a < len ? delta[a * Tile + col] * tile.tail[a] : 0.0f;
            #pragma unroll
            for (int j = 0; j < Tile; ++j) update[j] = fmaf(d, key[a * Dim + row0 + j], update[j]);
        }
        #pragma unroll
        for (int j = 0; j < Tile; ++j) columns[j] = fmaf(tile.decay, columns[j], update[j]);
        __syncthreads();

        for (int repair = tid / Groups; repair < repair_count; repair += Threads / Groups) {
            const int i = repairs[repair];
            const int t = i / Tile;
            const int value_col = i % Tile;
            const int partial = tid % Groups;
            const int d0 = partial * Tile;
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < Tile; ++j) {
                const int d = d0 + j;
                const float q = __bfloat162float(vectors.query[t * Dim + d]) * vectors.query_norm[t];
                dot = fmaf(state[d * Tile + value_col], q, dot);
            }
            const unsigned lanes = __activemask();
            #pragma unroll
            for (int offset = 1; offset < Groups; offset *= 2) dot += __shfl_xor_sync(lanes, dot, offset, Groups);
            if (partial == 0) {
                out[static_cast<size_t>(start + t) * v_dim + value_offset + value_col] =
                    __float2bfloat16_rn(fmaf(tile.entering[t], dot, carry[i]));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < Tile; ++j) global_state[(row0 + j) * Dim + col] = columns[j];
}

#endif
