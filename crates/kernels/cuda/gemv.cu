// High-bandwidth vectorized BF16 decode GEMV and fused LM-head argmax kernels (M2).

#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// Vectorized 128-bit (`uint4`) warp GEMV/small-M GEMM: y[m, n] = x[m, k] @ W[n, k]^T.
// Processes up to 4 tokens per warp, reading each weight row from DRAM once.
// Grid: (ceil(n / warps_per_block), ceil(m / 4), 1), Block: (warps_per_block * 32, 1, 1).
extern "C" __global__ void ion_bf16_gemv(
    const __nv_bfloat16* w,
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t warps_per_block = blockDim.x >> 5;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * warps_per_block + warp_id;
    uint32_t tok0 = blockIdx.y * 4u;
    if (row >= n || tok0 >= m) return;
    uint32_t tile_m = (m - tok0 < 4u) ? (m - tok0) : 4u;

    const __nv_bfloat16* w_row = w + static_cast<uint64_t>(row) * k;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    bool aligned16 = (k >= 8u) && ((k & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x + static_cast<uint64_t>(tok0) * k) & 15u) == 0u);
    if (aligned16) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        uint32_t k8 = k >> 3;
        const uint4* x4_0 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0) * k);
        const uint4* x4_1 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + (tile_m > 1u ? 1u : 0u)) * k);
        const uint4* x4_2 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + (tile_m > 2u ? 2u : 0u)) * k);
        const uint4* x4_3 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0 + (tile_m > 3u ? 3u : 0u)) * k);
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 wv = w4[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[j] = __bfloat1622float2(wp[j]);
            }
            {
                uint4 xv = x4_0[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[0] += wf[j].x * xf.x + wf[j].y * xf.y;
                }
            }
            if (tile_m > 1u) {
                uint4 xv = x4_1[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[1] += wf[j].x * xf.x + wf[j].y * xf.y;
                }
            }
            if (tile_m > 2u) {
                uint4 xv = x4_2[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[2] += wf[j].x * xf.x + wf[j].y * xf.y;
                }
            }
            if (tile_m > 3u) {
                uint4 xv = x4_3[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[3] += wf[j].x * xf.x + wf[j].y * xf.y;
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < k; i += 32u) {
            float wv = __bfloat162float(w_row[i]);
            #pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                if (t < tile_m) {
                    acc[t] += wv * __bfloat162float(x[static_cast<uint64_t>(tok0 + t) * k + i]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        if (t < tile_m) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0u) {
                y[static_cast<uint64_t>(tok0 + t) * n + row] = __float2bfloat16(sum);
            }
        }
    }
}

// Verify up to eight positions per weight read. The packed pair FMA and warp
// reduction match the single-token greedy head, including BF16 rounding.
extern "C" __global__ void ion_lm_head_verify(
    const __nv_bfloat16* w, const __nv_bfloat16* input, __nv_bfloat16* logits,
    uint32_t rows, uint32_t vocab, uint32_t hidden
) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t start = blockIdx.y * 8;
    const uint32_t count = min(8u, rows - start);
    const uint32_t packs = hidden / 8;
    const auto* x = reinterpret_cast<const uint4*>(input) + static_cast<size_t>(start) * packs;
    extern __shared__ uint4 cached_x[];
    if (count * hidden <= 16384u) {
        for (uint32_t i = threadIdx.x; i < count * packs; i += blockDim.x) cached_x[i] = x[i];
        __syncthreads();
        x = cached_x;
    }
    for (uint32_t word = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
         word < vocab; word += gridDim.x * (blockDim.x / 32)) {
        const auto* weights = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(word) * packs;
        float acc[8] = {};
        for (uint32_t i = lane; i < packs; i += 32u) {
            const uint4 weight = weights[i];
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&weight);
            #pragma unroll
            for (uint32_t r = 0; r < 8; ++r) {
                if (r < count) {
                    const uint4 activation = x[r * packs + i];
                    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&activation);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __bfloat1622float2(wp[j]);
                        float2 xf = __bfloat1622float2(xp[j]);
                        acc[r] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[r]));
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < 8; ++r) {
            if (r < count) {
                const float sum = warp_reduce_sum(acc[r]);
                if (lane == 0) logits[static_cast<size_t>(start + r) * vocab + word] = __float2bfloat16(sum);
            }
        }
    }
}

// Fused LM-head GEMV + block argmax Stage 1 (M2): eliminates full-vocab logits DRAM round-trip
// during greedy batch-1 decode.
// Grid: (num_blocks, 1, 1), Block: (128, 1, 1) -> 4 warps/block, grid-striding over vocab rows.
extern "C" __global__ void ion_lm_head_argmax_stage1(
    const __nv_bfloat16* w,
    const __nv_bfloat16* x,
    float* partial_val,
    uint32_t* partial_idx,
    uint32_t vocab,
    uint32_t k
) {
    extern __shared__ __nv_bfloat16 s_x[];
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    const __nv_bfloat16* x_src = x;
    if (k <= 4096u) {
        if ((k & 7u) == 0u && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const uint4* src4 = reinterpret_cast<const uint4*>(x);
            uint4* dst4 = reinterpret_cast<uint4*>(s_x);
            uint32_t k8 = k >> 3;
            for (uint32_t i = threadIdx.x; i < k8; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
                s_x[i] = x[i];
            }
        }
        __syncthreads();
        x_src = s_x;
    }

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 8u + warp_id;
    uint32_t total_warps = gridDim.x * 8u;

    float best_v = -1.0e30f;
    uint32_t best_i = 0u;
    bool k_aligned16 = (k >= 8u) && ((k & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u);

    for (uint32_t row = global_warp; row < vocab; row += total_warps) {
        const __nv_bfloat16* w_row = w + static_cast<uint64_t>(row) * k;
        float acc = 0.0f;
        if (k_aligned16 && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
            const uint4* x4 = reinterpret_cast<const uint4*>(x_src);
            uint32_t k8 = k >> 3;
            for (uint32_t i = lane; i < k8; i += 32u) {
                uint4 wv = w4[i];
                uint4 xv = x4[i];
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wp[j]);
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                }
            }
        } else {
            for (uint32_t i = lane; i < k; i += 32u) {
                acc = fmaf(__bfloat162float(w_row[i]), __bfloat162float(x_src[i]), acc);
            }
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            float v = __bfloat162float(__float2bfloat16(sum));
            if (v > best_v || (v == best_v && row < best_i)) {
                best_v = v;
                best_i = row;
            }
        }
    }

    if (lane == 0u) {
        s_val[warp_id] = best_v;
        s_idx[warp_id] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float bv = s_val[0];
        uint32_t bi = s_idx[0];
        for (uint32_t w_idx = 1u; w_idx < 8u; ++w_idx) {
            if (s_val[w_idx] > bv || (s_val[w_idx] == bv && s_idx[w_idx] < bi)) {
                bv = s_val[w_idx];
                bi = s_idx[w_idx];
            }
        }
        partial_val[blockIdx.x] = bv;
        partial_idx[blockIdx.x] = bi;
    }
}

// Cooperative small-M BF16 GEMM row core (`M <= 16`, `K % 8 == 0`, 16B-aligned W & X).
template<uint32_t TileM>
static __device__ __forceinline__ void bf16_gemm_small_m_row(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t row,
    uint32_t tok0,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t tile_m = (m - tok0 < TileM) ? (m - tok0) : TileM;
    uint32_t k8 = k >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(tok0) * k);

    float acc[TileM];
    #pragma unroll
    for (uint32_t t = 0u; t < TileM; ++t) acc[t] = 0.0f;
    if (tile_m == TileM) {
        for (uint32_t i = threadIdx.x; i < k8; i += blockDim.x) {
            uint4 wv = w4[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[j] = __bfloat1622float2(wp[j]);
            }
            #pragma unroll
            for (uint32_t t = 0u; t < TileM; ++t) {
                uint4 xv = x4[static_cast<uint64_t>(t) * k8 + i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float local = acc[t];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    local = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, local));
                }
                acc[t] = local;
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < k8; i += blockDim.x) {
            uint4 wv = w4[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[j] = __bfloat1622float2(wp[j]);
            }
            for (uint32_t t = 0u; t < tile_m; ++t) {
                uint4 xv = x4[static_cast<uint64_t>(t) * k8 + i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float local = acc[t];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    local = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, local));
                }
                acc[t] = local;
            }
        }
    }

    __shared__ float s_acc[16][TileM + 1];
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warps = blockDim.x >> 5;
    for (uint32_t t = 0u; t < tile_m; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0u) {
            s_acc[warp_id][t] = ws;
        }
    }
    __syncthreads();

    if (threadIdx.x < tile_m) {
        uint32_t t = threadIdx.x;
        float sum = 0.0f;
        for (uint32_t w_i = 0u; w_i < warps; ++w_i) {
            sum += s_acc[w_i][t];
        }
        y[static_cast<uint64_t>(tok0 + t) * n + row] = __float2bfloat16(sum);
    }
}

// Single-launch cooperative small-M BF16 GEMM (`M <= 16`, `N <= 512`, `K % 8 == 0`):
// eliminates cuBLASLt split-K launch + `splitKreduce_kernel` overhead on narrow
// decode/verification projections across all models and GPUs without workspace or atomics.
// Grid: (n, ceil(m / 8), 1), Block: (128, 256, or 512, 1, 1).
extern "C" __global__ void ion_bf16_gemm_small_m(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k
) {
    uint32_t row = blockIdx.x;
    uint32_t tok0 = blockIdx.y * 8u;
    if (row >= n || tok0 >= m) return;
    bf16_gemm_small_m_row<8u>(w, x, y, row, tok0, m, n, k);
}

// Co-launched pair of small-M BF16 projections sharing input `x`: executes narrow
// projections (e.g. `hc_block_inject` N=4 or `shared.gate` N=1) concurrently in the
// same wave as their wider sibling (`hc_in_down` or `moe.router`), hiding tail launches.
// Grid: (n1 + n2, ceil(m / 8), 1).
extern "C" __global__ void ion_bf16_gemm_small_m_pair(
    const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    uint32_t n1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    uint32_t n2,
    const __nv_bfloat16* __restrict__ x,
    uint32_t m,
    uint32_t k
) {
    uint32_t bid = blockIdx.x;
    uint32_t tok0 = blockIdx.y * 8u;
    if (bid >= n1 + n2 || tok0 >= m) return;
    if (bid < n1) {
        bf16_gemm_small_m_row<8u>(w1, x, y1, bid, tok0, m, n1, k);
    } else {
        bf16_gemm_small_m_row<8u>(w2, x, y2, bid - n1, tok0, m, n2, k);
    }
}

// One partial per (row, vocabulary tile), using the same ID tie-break as sampling.
extern "C" __global__ void ion_logits_argmax_tiles(
    const __nv_bfloat16* logits, float* values, uint32_t* ids, uint32_t vocab
) {
    __shared__ float warp_values[8];
    __shared__ uint32_t warp_ids[8];
    const uint32_t tid = threadIdx.x;
    logits += static_cast<size_t>(blockIdx.y) * vocab;
    float best = -1.e30f;
    uint32_t id = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < vocab; i += gridDim.x * blockDim.x) {
        float value = __bfloat162float(logits[i]);
        if (value > best || (value == best && i < id)) { best = value; id = i; }
    }
    for (int offset = 16; offset; offset >>= 1) {
        const float v = __shfl_down_sync(0xffffffff, best, offset);
        const uint32_t j = __shfl_down_sync(0xffffffff, id, offset);
        if (v > best || (v == best && j < id)) { best = v; id = j; }
    }
    if (!(tid & 31)) { warp_values[tid >> 5] = best; warp_ids[tid >> 5] = id; }
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < 8; ++i) {
            if (warp_values[i] > best || (warp_values[i] == best && warp_ids[i] < id)) {
                best = warp_values[i]; id = warp_ids[i];
            }
        }
        size_t tile = static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        values[tile] = best; ids[tile] = id;
    }
}

// Stage 2: reduces `num_blocks` partial argmax candidates to one token id.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ion_lm_head_argmax_stage2(
    const float* partial_val,
    const uint32_t* partial_idx,
    uint32_t* out_token,
    uint32_t num_blocks
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    uint32_t tid = threadIdx.x;
    float best_v = -1.0e30f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < num_blocks; i += blockDim.x) {
        size_t tile = static_cast<size_t>(blockIdx.y) * num_blocks + i;
        float v = partial_val[tile];
        uint32_t idx = partial_idx[tile];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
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
    if (tid == 0u) out_token[blockIdx.y] = s_idx[0];
}
