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

// Single-wave BF16 Tensor-Core GEMM (`M in 5..=16`, `K % 16 == 0`, 16B-aligned W & X)
// with lock-free self-zeroing split-K so narrow matrices (`hc_down` N=256, `router` N=256,
// `in_proj_ab` N=64) saturate all 84 RTX 5080 SMs in one CUDA-Graph-safe launch.
// Grid: (n_tiles, split_k, 1), Block: (128, 1, 1) (4 warps/CTA).
static __device__ __forceinline__ void bf16_mma16_tile(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t row0,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t split_k,
    float* __restrict__ splitk_buf,
    uint32_t* __restrict__ splitk_cnt
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slice = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t pair = lane & 3u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t k32 = k >> 5;
    const uint32_t tiles_per_split = (k32 + split_k - 1u) / split_k;
    const uint32_t kt_start = blockIdx.y * tiles_per_split;
    const uint32_t kt_end = (kt_start + tiles_per_split < k32) ? (kt_start + tiles_per_split) : k32;

    const uint32_t w_row = row0 + grp;
    const bool valid_w = w_row < n;
    const bool valid_m0 = grp < m;
    const bool valid_m1 = (grp + 8u) < m;

    const __nv_bfloat16* w_ptr = valid_w ? (w + static_cast<size_t>(w_row) * k) : nullptr;
    const __nv_bfloat16* x_ptr0 = valid_m0 ? (x + static_cast<size_t>(grp) * k) : nullptr;
    const __nv_bfloat16* x_ptr1 = valid_m1 ? (x + static_cast<size_t>(grp + 8u) * k) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint32_t kt = kt_start + slice; kt < kt_end; kt += 4u) {
        const uint32_t col = (kt << 5) + (pair << 3);
        const uint4 x0 = valid_m0
            ? *reinterpret_cast<const uint4*>(x_ptr0 + col)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1 = valid_m1
            ? *reinterpret_cast<const uint4*>(x_ptr1 + col)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w0 = valid_w
            ? *reinterpret_cast<const uint4*>(w_ptr + col)
            : make_uint4(0u, 0u, 0u, 0u);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(x0.x), "r"(x1.x), "r"(x0.y), "r"(x1.y), "r"(w0.x), "r"(w0.y)
        );
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(x0.z), "r"(x1.z), "r"(x0.w), "r"(x1.w), "r"(w0.z), "r"(w0.w)
        );
    }

    __shared__ float s_part[4][4][32];
    if (slice != 0u) {
        s_part[slice][0][lane] = d0;
        s_part[slice][1][lane] = d1;
        s_part[slice][2][lane] = d2;
        s_part[slice][3][lane] = d3;
    }
    __syncthreads();
    if (slice != 0u) return;

    d0 += s_part[1][0][lane] + s_part[2][0][lane] + s_part[3][0][lane];
    d1 += s_part[1][1][lane] + s_part[2][1][lane] + s_part[3][1][lane];
    d2 += s_part[1][2][lane] + s_part[2][2][lane] + s_part[3][2][lane];
    d3 += s_part[1][3][lane] + s_part[2][3][lane] + s_part[3][3][lane];

    if (split_k > 1u) {
        // Deterministic lock-free split-K: each split writes one coalesced 128-bit `float4`
        // per lane into its dedicated slot (zero float atomicAdd contention and zero buffer
        // zeroing), fences to L2, increments the tile arrival counter with GPU acq_rel
        // semantics, and the last CTA sums splits in exact 0..split_k-1 order via `__ldcg`.
        float4* tile_base = reinterpret_cast<float4*>(splitk_buf)
            + static_cast<size_t>(blockIdx.x) * 512u;
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(&tile_base[static_cast<size_t>(blockIdx.y) * 32u + lane]),
                        "f"(d0), "f"(d1), "f"(d2), "f"(d3)
                     : "memory");
        __threadfence();
        __syncwarp();
        uint32_t is_last = 0u;
        if (lane == 0u) {
            uint32_t prev;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev)
                         : "l"(&splitk_cnt[blockIdx.x])
                         : "memory");
            is_last = (prev + 1u == split_k) ? 1u : 0u;
        }
        is_last = __shfl_sync(0xffffffffu, is_last, 0);
        if (!is_last) return;
        __threadfence();
        d0 = 0.0f;
        d1 = 0.0f;
        d2 = 0.0f;
        d3 = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            const float4 v = __ldcg(&tile_base[static_cast<size_t>(s) * 32u + lane]);
            d0 += v.x;
            d1 += v.y;
            d2 += v.z;
            d3 += v.w;
        }
        __syncwarp();
        if (lane == 0u) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;"
                         :: "l"(&splitk_cnt[blockIdx.x])
                         : "memory");
        }
    }

    const uint32_t col0 = row0 + (pair << 1);
    const uint32_t col1 = col0 + 1u;
    if (valid_m0) {
        if (col0 < n) y[static_cast<size_t>(grp) * n + col0] = __float2bfloat16(d0);
        if (col1 < n) y[static_cast<size_t>(grp) * n + col1] = __float2bfloat16(d1);
    }
    if (valid_m1) {
        if (col0 < n) y[static_cast<size_t>(grp + 8u) * n + col0] = __float2bfloat16(d2);
        if (col1 < n) y[static_cast<size_t>(grp + 8u) * n + col1] = __float2bfloat16(d3);
    }
#else
    if (blockIdx.y != 0u) return;
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t row = row0 + r;
        if (row < n) {
            bf16_gemm_small_m_row<16u>(w, x, y, row, 0u, m, n, k);
        }
    }
#endif
}

extern "C" __global__ void ion_bf16_mma16(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t split_k,
    float* __restrict__ splitk_buf,
    uint32_t* __restrict__ splitk_cnt
) {
    const uint32_t row0 = blockIdx.x * 8u;
    if (row0 >= n) return;
    bf16_mma16_tile(w, x, y, row0, m, n, k, split_k, splitk_buf, splitk_cnt);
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

// Tensor-core co-launched pair (`M in 5..=16`, `K % 16 == 0`, self-zeroing split-K).
// Grid: (ceil(n1 / 8) + ceil(n2 / 8), split_k, 1), Block: (128, 1, 1).
extern "C" __global__ void ion_bf16_mma16_pair(
    const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    uint32_t n1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    uint32_t n2,
    const __nv_bfloat16* __restrict__ x,
    uint32_t m,
    uint32_t k,
    uint32_t split_k,
    float* __restrict__ splitk_buf,
    uint32_t* __restrict__ splitk_cnt
) {
    const uint32_t n1_tiles = (n1 + 7u) >> 3;
    const uint32_t n2_tiles = (n2 + 7u) >> 3;
    const uint32_t tile = blockIdx.x;
    if (tile >= n1_tiles + n2_tiles) return;
    if (tile < n1_tiles) {
        bf16_mma16_tile(w1, x, y1, tile * 8u, m, n1, k, split_k, splitk_buf, splitk_cnt);
    } else {
        bf16_mma16_tile(w2, x, y2, (tile - n1_tiles) * 8u, m, n2, k, split_k, splitk_buf, splitk_cnt);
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
