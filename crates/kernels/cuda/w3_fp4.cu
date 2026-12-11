#include "pack_a4.cuh"
#include "w3_palette.cuh"

// Map a verified source token to its selected route for this expert.
static __device__ __forceinline__ int route_for(unsigned token, unsigned low, unsigned high) {
    unsigned bits = ((token < 4 ? low : high) >> ((token & 3) * 8)) & 255;
    return bits ? int(token * 8 + __ffs(bits) - 1) : -1;
}

template <bool GateUp>
static __device__ __forceinline__ bool skip_fp4_route(
    unsigned expert, unsigned route, __nv_bfloat16* result
) {
    if (expert != 0xFFFFFFFFu) return false;
    if constexpr (GateUp) {
        if (threadIdx.x < 16u) {
            result[route * 1024u + blockIdx.x * 16u + threadIdx.x] = __float2bfloat16_rn(0.0f);
        }
    }
    return true;
}

template <bool GateUp, bool V2>
static __device__ __forceinline__ void routed(const unsigned long long *data, const unsigned *x,
                                              const unsigned *xs, const float *xt,
                                              const unsigned *ids, __nv_bfloat16 *result) {
    constexpr unsigned K = GateUp ? 2048 : 512, N = GateUp ? 1024 : 2048, M = GateUp ? 8 : 64;
    constexpr unsigned chunks = K / 64, kw = K / 8;
    unsigned leader = blockIdx.y, lane = threadIdx.x % 32, slice = threadIdx.x / 32,
             warps = blockDim.x / 32;
    unsigned expert = ids[leader];
    if (skip_fp4_route<GateUp>(expert, leader, result)) return;
    unsigned low = __ballot_sync(0xffffffff, ids[lane] == expert);
    unsigned high = __ballot_sync(0xffffffff, ids[lane + 32] == expert);
    if ((low ? __ffs(low) - 1 : 32 + __ffs(high) - 1) != leader)
        return;
    unsigned grp = lane / 4, part = lane % 4, row0 = blockIdx.x * 16 + grp, row1 = row0 + 8;
    auto *w = reinterpret_cast<const unsigned *>(data[expert]);
    // Gate and up are separate compressed projection blobs. Each is a bank
    // of 384-byte tiles followed by its 16-byte scale/palette tiles.
    constexpr unsigned per = GateUp ? 512 : 2048;
    constexpr unsigned tiles_per = (per / 16) * chunks;
    unsigned side = blockIdx.x / (per / 16);
    w += side * tiles_per * 100;
    auto *sc = reinterpret_cast<const unsigned char *>(w + tiles_per * 96);
    int source = route_for(grp, low, high);
    if (GateUp && source >= 0)
        source = grp;
    float sums[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        unsigned tile = j * 8 + part;
        unsigned ti = (blockIdx.x % (per / 16)) * chunks + j;
        auto *lane_words = w + ti * 96 + lane;
        unsigned p0 = lane_words[0], p1 = lane_words[32], p2 = lane_words[64];
        const unsigned m0 = sc[ti * 16 + grp], m1 = sc[ti * 16 + grp + 8];
        const unsigned pal0 = (m0 >> 7) * 0x11111111u, pal1 = (m1 >> 7) * 0x11111111u;
        const unsigned a = w3_expand<V2>(p0 & 0xeeeeeeeeu, pal0);
        const unsigned b = w3_expand<V2>(p1 & 0xeeeeeeeeu, pal1);
        const unsigned c = w3_expand<V2>(p2 & 0xeeeeeeeeu, pal0);
        const unsigned d = w3_expand<V2>(((p0 & 0x11111111u) << 1) | ((p1 & 0x11111111u) << 2) |
                                             ((p2 & 0x11111111u) << 3),
                                         pal1);
        unsigned sa = ((part == 0 ? m0 : m1) & 127u) * 0x01010101u;
#pragma unroll
        for (unsigned pass = 0; pass < 2; ++pass) {
            unsigned base = (pass * M + max(source, 0)) * kw + tile;
            unsigned b0 = source >= 0 ? x[base] : 0, b1 = source >= 0 ? x[base + 4] : 0;
            unsigned sb = (source >= 0 && part == 0) ? xs[(pass * M + source) * chunks + j] : 0;
            dot(sums, a, b, c, d, b0, b1, sa, sb);
        }
    }
    extern __shared__ float partial[];
    if (warps > 1) {
        if (slice)
            for (unsigned i = 0; i < 4; ++i)
                partial[(slice * 4 + i) * 32 + lane] = sums[i];
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1; j < warps; ++j)
            for (unsigned i = 0; i < 4; ++i)
                sums[i] += partial[(j * 4 + i) * 32 + lane];
    }
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        unsigned token = part * 2 + i;
        int route = route_for(token, low, high);
        if (route >= 0) {
            float f = xt[GateUp ? int(token) : route] * (1.f / 512.f);
            result[route * N + row0] = __float2bfloat16_rn(sums[i] * f);
            result[route * N + row1] = __float2bfloat16_rn(sums[2 + i] * f);
        }
    }
}
// 16-token tree routed expert kernel: reads each active W3 expert ONCE across all 16 tree
// nodes (128 routes) using a 128-bit route ballot, amortizing expert bandwidth across sibling
// branches that share experts.
template <bool GateUp, bool V2>
static __device__ __forceinline__ void routed_m16(const unsigned long long *__restrict__ data,
                                                  const unsigned *__restrict__ x,
                                                  const unsigned *__restrict__ xs,
                                                  const float *__restrict__ xt,
                                                  const unsigned *__restrict__ ids,
                                                  __nv_bfloat16 *__restrict__ result) {
    constexpr unsigned K = GateUp ? 2048 : 512, N = GateUp ? 1024 : 2048, M = GateUp ? 16 : 128;
    constexpr unsigned chunks = K / 64, kw = K / 8;
    const unsigned leader = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned slice = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned expert = ids[leader];
    if (skip_fp4_route<GateUp>(expert, leader, result)) return;
    const unsigned m0 = __ballot_sync(0xffffffffu, ids[lane] == expert);
    const unsigned m1 = __ballot_sync(0xffffffffu, ids[lane + 32u] == expert);
    const unsigned m2 = __ballot_sync(0xffffffffu, ids[lane + 64u] == expert);
    const unsigned m3 = __ballot_sync(0xffffffffu, ids[lane + 96u] == expert);
    const unsigned first = m0 ? (__ffs(m0) - 1u)
                         : m1 ? (32u + __ffs(m1) - 1u)
                         : m2 ? (64u + __ffs(m2) - 1u)
                              : (96u + __ffs(m3) - 1u);
    if (first != leader)
        return;

    const bool has_lo = (m0 | m1) != 0u;
    const bool has_hi = (m2 | m3) != 0u;
    const unsigned grp = lane >> 2, part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp, row1 = row0 + 8u;
    const unsigned *__restrict__ w = reinterpret_cast<const unsigned *>(data[expert]);
    constexpr unsigned per = GateUp ? 512u : 2048u;
    constexpr unsigned tiles_per = (per / 16u) * chunks;
    const unsigned side = blockIdx.x / (per / 16u);
    w += side * tiles_per * 100u;
    const unsigned char *__restrict__ sc = reinterpret_cast<const unsigned char *>(w + tiles_per * 96u);
    const unsigned ti_base = (blockIdx.x % (per / 16u)) * chunks;

    int src_lo = has_lo ? route_for(grp, m0, m1) : -1;
    if (GateUp && src_lo >= 0)
        src_lo = int(grp);
    int src_hi = has_hi ? route_for(grp, m2, m3) : -1;
    if (src_hi >= 0)
        src_hi = GateUp ? int(8u + grp) : (64 + src_hi);

    float sums_lo[4] = {};
    float sums_hi[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned tile = j * 8u + part;
        const unsigned ti = ti_base + j;
        const unsigned *lane_words = w + ti * 96u + lane;
        const unsigned p0 = lane_words[0], p1 = lane_words[32], p2 = lane_words[64];
        const unsigned sc0 = sc[ti * 16u + grp], sc1 = sc[ti * 16u + grp + 8u];
        const unsigned pal0 = (sc0 >> 7) * 0x11111111u, pal1 = (sc1 >> 7) * 0x11111111u;
        const unsigned a = w3_expand<V2>(p0 & 0xeeeeeeeeu, pal0);
        const unsigned b = w3_expand<V2>(p1 & 0xeeeeeeeeu, pal1);
        const unsigned c = w3_expand<V2>(p2 & 0xeeeeeeeeu, pal0);
        const unsigned d = w3_expand<V2>(((p0 & 0x11111111u) << 1) | ((p1 & 0x11111111u) << 2) |
                                             ((p2 & 0x11111111u) << 3),
                                         pal1);
        const unsigned sa = ((part == 0u ? sc0 : sc1) & 127u) * 0x01010101u;
        if (has_lo) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_lo, 0))) * kw + tile;
                const unsigned b0 = src_lo >= 0 ? x[base] : 0u;
                const unsigned b1 = src_lo >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_lo >= 0 && part == 0u) ? xs[(pass * M + unsigned(src_lo)) * chunks + j] : 0u;
                dot(sums_lo, a, b, c, d, b0, b1, sa, sb);
            }
        }
        if (has_hi) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_hi, 0))) * kw + tile;
                const unsigned b0 = src_hi >= 0 ? x[base] : 0u;
                const unsigned b1 = src_hi >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_hi >= 0 && part == 0u) ? xs[(pass * M + unsigned(src_hi)) * chunks + j] : 0u;
                dot(sums_hi, a, b, c, d, b0, b1, sa, sb);
            }
        }
    }

    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
            if (has_lo) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + i) * 32u + lane] = sums_lo[i];
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + 4u + i) * 32u + lane] = sums_hi[i];
            }
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
            if (has_lo) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_lo[i] += partial[(j * 8u + i) * 32u + lane];
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_hi[i] += partial[(j * 8u + 4u + i) * 32u + lane];
            }
        }
    }

    if (has_lo) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            unsigned token = part * 2u + i;
            int route = route_for(token, m0, m1);
            if (route >= 0) {
                float f = xt[GateUp ? int(token) : route] * (1.f / 512.f);
                result[route * N + row0] = __float2bfloat16_rn(sums_lo[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_lo[2u + i] * f);
            }
        }
    }
    if (has_hi) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            unsigned token = part * 2u + i;
            int local_route = route_for(token, m2, m3);
            if (local_route >= 0) {
                int route = 64 + local_route;
                float f = xt[GateUp ? int(8u + token) : route] * (1.f / 512.f);
                result[route * N + row0] = __float2bfloat16_rn(sums_hi[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_hi[2u + i] * f);
            }
        }
    }
}

// 2-bit signed E2M1 routed expert kernels (ION_W2_E2M1_G64, 272 bytes / 16x64 tile:
// 2 data planes of 32 u32s + 16 scale/palette bytes = 68 u32s per tile, 32% less bandwidth than W3).
template <bool GateUp>
static __device__ __forceinline__ void routed_w2(const unsigned long long *data, const unsigned *x,
                                                 const unsigned *xs, const float *xt,
                                                 const unsigned *ids, __nv_bfloat16 *result) {
    constexpr unsigned K = GateUp ? 2048 : 512, N = GateUp ? 1024 : 2048, M = GateUp ? 8 : 64;
    constexpr unsigned chunks = K / 64, kw = K / 8;
    unsigned leader = blockIdx.y, lane = threadIdx.x % 32, slice = threadIdx.x / 32,
             warps = blockDim.x / 32;
    unsigned expert = ids[leader];
    if (skip_fp4_route<GateUp>(expert, leader, result)) return;
    unsigned low = __ballot_sync(0xffffffff, ids[lane] == expert);
    unsigned high = __ballot_sync(0xffffffff, ids[lane + 32] == expert);
    if ((low ? __ffs(low) - 1 : 32 + __ffs(high) - 1) != leader)
        return;
    unsigned grp = lane / 4, part = lane % 4, row0 = blockIdx.x * 16 + grp, row1 = row0 + 8;
    auto *w = reinterpret_cast<const unsigned *>(data[expert]);
    constexpr unsigned per = GateUp ? 512 : 2048;
    constexpr unsigned tiles_per = (per / 16) * chunks;
    unsigned side = blockIdx.x / (per / 16);
    w += side * tiles_per * 68;
    auto *sc = reinterpret_cast<const unsigned char *>(w + tiles_per * 64);
    int source = route_for(grp, low, high);
    if (GateUp && source >= 0)
        source = grp;
    float sums[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        unsigned tile = j * 8 + part;
        unsigned ti = (blockIdx.x % (per / 16)) * chunks + j;
        auto *lane_words = w + ti * 64 + lane;
        unsigned p0 = lane_words[0], p1 = lane_words[32];
        const unsigned m0 = sc[ti * 16 + grp], m1 = sc[ti * 16 + grp + 8];
        const unsigned pal0 = (m0 >> 7) * 0x11111111u, pal1 = (m1 >> 7) * 0x11111111u;
        const unsigned a = w2_expand(p0 & 0x33333333u, pal0);
        const unsigned b = w2_expand(p1 & 0x33333333u, pal1);
        const unsigned c = w2_expand((p0 >> 2) & 0x33333333u, pal0);
        const unsigned d = w2_expand((p1 >> 2) & 0x33333333u, pal1);
        unsigned sa = ((part == 0 ? m0 : m1) & 127u) * 0x01010101u;
#pragma unroll
        for (unsigned pass = 0; pass < 2; ++pass) {
            unsigned base = (pass * M + max(source, 0)) * kw + tile;
            unsigned b0 = source >= 0 ? x[base] : 0, b1 = source >= 0 ? x[base + 4] : 0;
            unsigned sb = (source >= 0 && part == 0) ? xs[(pass * M + source) * chunks + j] : 0;
            dot(sums, a, b, c, d, b0, b1, sa, sb);
        }
    }
    extern __shared__ float partial[];
    if (warps > 1) {
        if (slice)
            for (unsigned i = 0; i < 4; ++i)
                partial[(slice * 4 + i) * 32 + lane] = sums[i];
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1; j < warps; ++j)
            for (unsigned i = 0; i < 4; ++i)
                sums[i] += partial[(j * 4 + i) * 32 + lane];
    }
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        unsigned token = part * 2 + i;
        int route = route_for(token, low, high);
        if (route >= 0) {
            float f = xt[GateUp ? int(token) : route] * (1.f / 512.f);
            result[route * N + row0] = __float2bfloat16_rn(sums[i] * f);
            result[route * N + row1] = __float2bfloat16_rn(sums[2 + i] * f);
        }
    }
}

template <bool GateUp>
static __device__ __forceinline__ void routed_w2_m16(const unsigned long long *__restrict__ data,
                                                     const unsigned *__restrict__ x,
                                                     const unsigned *__restrict__ xs,
                                                     const float *__restrict__ xt,
                                                     const unsigned *__restrict__ ids,
                                                     __nv_bfloat16 *__restrict__ result) {
    constexpr unsigned K = GateUp ? 2048 : 512, N = GateUp ? 1024 : 2048, M = GateUp ? 16 : 128;
    constexpr unsigned chunks = K / 64, kw = K / 8;
    const unsigned leader = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned slice = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned expert = ids[leader];
    if (skip_fp4_route<GateUp>(expert, leader, result)) return;
    const unsigned m0 = __ballot_sync(0xffffffffu, ids[lane] == expert);
    const unsigned m1 = __ballot_sync(0xffffffffu, ids[lane + 32u] == expert);
    const unsigned m2 = __ballot_sync(0xffffffffu, ids[lane + 64u] == expert);
    const unsigned m3 = __ballot_sync(0xffffffffu, ids[lane + 96u] == expert);
    const unsigned first = m0 ? (__ffs(m0) - 1u)
                         : m1 ? (32u + __ffs(m1) - 1u)
                         : m2 ? (64u + __ffs(m2) - 1u)
                              : (96u + __ffs(m3) - 1u);
    if (first != leader)
        return;

    const bool has_lo = (m0 | m1) != 0u;
    const bool has_hi = (m2 | m3) != 0u;
    const unsigned grp = lane >> 2, part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp, row1 = row0 + 8u;
    const unsigned *__restrict__ w = reinterpret_cast<const unsigned *>(data[expert]);
    constexpr unsigned per = GateUp ? 512u : 2048u;
    constexpr unsigned tiles_per = (per / 16u) * chunks;
    const unsigned side = blockIdx.x / (per / 16u);
    w += side * tiles_per * 68u;
    const unsigned char *__restrict__ sc = reinterpret_cast<const unsigned char *>(w + tiles_per * 64u);
    const unsigned ti_base = (blockIdx.x % (per / 16u)) * chunks;

    int src_lo = has_lo ? route_for(grp, m0, m1) : -1;
    if (GateUp && src_lo >= 0)
        src_lo = int(grp);
    int src_hi = has_hi ? route_for(grp, m2, m3) : -1;
    if (src_hi >= 0)
        src_hi = GateUp ? int(8u + grp) : (64 + src_hi);

    float sums_lo[4] = {};
    float sums_hi[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned tile = j * 8u + part;
        const unsigned ti = ti_base + j;
        const unsigned *lane_words = w + ti * 64u + lane;
        const unsigned p0 = lane_words[0], p1 = lane_words[32];
        const unsigned sc0 = sc[ti * 16u + grp], sc1 = sc[ti * 16u + grp + 8u];
        const unsigned pal0 = (sc0 >> 7) * 0x11111111u, pal1 = (sc1 >> 7) * 0x11111111u;
        const unsigned a = w2_expand(p0 & 0x33333333u, pal0);
        const unsigned b = w2_expand(p1 & 0x33333333u, pal1);
        const unsigned c = w2_expand((p0 >> 2) & 0x33333333u, pal0);
        const unsigned d = w2_expand((p1 >> 2) & 0x33333333u, pal1);
        const unsigned sa = ((part == 0u ? sc0 : sc1) & 127u) * 0x01010101u;
        if (has_lo) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_lo, 0))) * kw + tile;
                const unsigned b0 = src_lo >= 0 ? x[base] : 0u;
                const unsigned b1 = src_lo >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_lo >= 0 && part == 0u) ? xs[(pass * M + unsigned(src_lo)) * chunks + j] : 0u;
                dot(sums_lo, a, b, c, d, b0, b1, sa, sb);
            }
        }
        if (has_hi) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_hi, 0))) * kw + tile;
                const unsigned b0 = src_hi >= 0 ? x[base] : 0u;
                const unsigned b1 = src_hi >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_hi >= 0 && part == 0u) ? xs[(pass * M + unsigned(src_hi)) * chunks + j] : 0u;
                dot(sums_hi, a, b, c, d, b0, b1, sa, sb);
            }
        }
    }

    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
            if (has_lo) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + i) * 32u + lane] = sums_lo[i];
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + 4u + i) * 32u + lane] = sums_hi[i];
            }
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
            if (has_lo) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_lo[i] += partial[(j * 8u + i) * 32u + lane];
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_hi[i] += partial[(j * 8u + 4u + i) * 32u + lane];
            }
        }
    }

    if (has_lo) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            unsigned token = part * 2u + i;
            int route = route_for(token, m0, m1);
            if (route >= 0) {
                float f = xt[GateUp ? int(token) : route] * (1.f / 512.f);
                result[route * N + row0] = __float2bfloat16_rn(sums_lo[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_lo[2u + i] * f);
            }
        }
    }
    if (has_hi) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            unsigned token = part * 2u + i;
            int local_route = route_for(token, m2, m3);
            if (local_route >= 0) {
                int route = 64 + local_route;
                float f = xt[GateUp ? int(8u + token) : route] * (1.f / 512.f);
                result[route * N + row0] = __float2bfloat16_rn(sums_hi[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_hi[2u + i] * f);
            }
        }
    }
}

#define ARGS                                                                                       \
    const unsigned long long *data, const unsigned *x, const unsigned *xs, const float *xt,        \
        const unsigned *ids, __nv_bfloat16 *result
extern "C" __global__ void tc_gate_r(ARGS) { routed<true, false>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_gate_r_v2(ARGS) { routed<true, true>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_down_r(ARGS) { routed<false, false>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_down_r_v2(ARGS) { routed<false, true>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_gate_r_m16(ARGS) { routed_m16<true, false>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_gate_r_v2_m16(ARGS) { routed_m16<true, true>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_down_r_m16(ARGS) { routed_m16<false, false>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_down_r_v2_m16(ARGS) { routed_m16<false, true>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_gate_w2(ARGS) { routed_w2<true>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_down_w2(ARGS) { routed_w2<false>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_gate_w2_m16(ARGS) { routed_w2_m16<true>(data, x, xs, xt, ids, result); }
extern "C" __global__ void tc_down_w2_m16(ARGS) { routed_w2_m16<false>(data, x, xs, xt, ids, result); }

// Expert-grouped FP4 Tensor-Core prefill for W3 v1 (`Mode=0`), W3 v2 (`Mode=1`), and W2 (`Mode=2`).
// Consumes `moe_build_expert_tiles` output (`<= 8` routes per tile, all targeting the same expert)
// so each active expert weight matrix is read ONCE per 8-route tile instead of once per token.
// Grid: (N / 16, max_tiles, 1), Block: (128, 1, 1), Shared: 16 * 128 bytes.
template <bool GateUp, int Mode>
static __device__ __forceinline__ void routed_tiled(
    const unsigned long long *data,
    const unsigned *x,
    const unsigned *xs,
    const float *xt,
    const unsigned *sorted_routes,
    const unsigned *tile_experts,
    const unsigned *tile_starts,
    const unsigned *tile_lens,
    const unsigned *tile_count,
    __nv_bfloat16 *out_bf16,
    unsigned num_tokens,
    unsigned num_routes
) {
    const unsigned tile_idx = blockIdx.y;
    if (tile_idx >= *tile_count)
        return;

    constexpr unsigned K = GateUp ? 2048u : 512u;
    constexpr unsigned N = GateUp ? 1024u : 2048u;
    constexpr unsigned chunks = K / 64u;
    constexpr unsigned kw = K / 8u;
    constexpr unsigned per = GateUp ? 512u : 2048u;
    constexpr unsigned tiles_per = (per / 16u) * chunks;
    const size_t M = GateUp ? static_cast<size_t>(num_tokens) : static_cast<size_t>(num_routes);

    const unsigned lane = threadIdx.x & 31u;
    const unsigned slice = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned grp = lane >> 2;
    const unsigned part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp;
    const unsigned row1 = row0 + 8u;

    const unsigned expert = tile_experts[tile_idx];
    const unsigned start = tile_starts[tile_idx];
    const unsigned len = tile_lens[tile_idx];

    const int route_grp = (grp < len) ? static_cast<int>(sorted_routes[start + grp]) : -1;
    const int source = (route_grp >= 0) ? (GateUp ? (route_grp >> 3) : route_grp) : -1;

    auto *w = reinterpret_cast<const unsigned *>(data[expert]);
    const unsigned side = blockIdx.x / (per / 16u);
    constexpr unsigned tile_stride_u32 = (Mode == 2) ? 68u : 100u;
    constexpr unsigned plane_u32 = (Mode == 2) ? 64u : 96u;
    w += static_cast<size_t>(side) * tiles_per * tile_stride_u32;
    auto *sc = reinterpret_cast<const unsigned char *>(w + static_cast<size_t>(tiles_per) * plane_u32);

    float sums[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned tile_k = j * 8u + part;
        const unsigned ti = (blockIdx.x % (per / 16u)) * chunks + j;
        const unsigned m0 = sc[ti * 16u + grp];
        const unsigned m1 = sc[ti * 16u + grp + 8u];
        const unsigned pal0 = (m0 >> 7) * 0x11111111u;
        const unsigned pal1 = (m1 >> 7) * 0x11111111u;
        unsigned a, b, c, d;
        if constexpr (Mode == 2) {
            auto *lane_words = w + static_cast<size_t>(ti) * 64u + lane;
            const unsigned p0 = lane_words[0], p1 = lane_words[32];
            a = w2_expand(p0 & 0x33333333u, pal0);
            b = w2_expand(p1 & 0x33333333u, pal1);
            c = w2_expand((p0 >> 2) & 0x33333333u, pal0);
            d = w2_expand((p1 >> 2) & 0x33333333u, pal1);
        } else {
            auto *lane_words = w + static_cast<size_t>(ti) * 96u + lane;
            const unsigned p0 = lane_words[0], p1 = lane_words[32], p2 = lane_words[64];
            a = w3_expand<Mode == 1>(p0 & 0xeeeeeeeeu, pal0);
            b = w3_expand<Mode == 1>(p1 & 0xeeeeeeeeu, pal1);
            c = w3_expand<Mode == 1>(p2 & 0xeeeeeeeeu, pal0);
            d = w3_expand<Mode == 1>(((p0 & 0x11111111u) << 1) | ((p1 & 0x11111111u) << 2) |
                                         ((p2 & 0x11111111u) << 3),
                                     pal1);
        }
        const unsigned sa = ((part == 0u ? m0 : m1) & 127u) * 0x01010101u;
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const size_t row_idx = pass * M + static_cast<size_t>(max(source, 0));
            const size_t base = row_idx * kw + tile_k;
            const unsigned b0 = source >= 0 ? x[base] : 0u;
            const unsigned b1 = source >= 0 ? x[base + 4u] : 0u;
            const unsigned sb = (source >= 0 && part == 0u) ? xs[row_idx * chunks + j] : 0u;
            dot(sums, a, b, c, d, b0, b1, sa, sb);
        }
    }

    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                partial[(slice * 4u + i) * 32u + lane] = sums[i];
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                sums[i] += partial[(j * 4u + i) * 32u + lane];
        }
    }

#pragma unroll
    for (unsigned i = 0u; i < 2u; ++i) {
        const unsigned slot = part * 2u + i;
        if (slot < len) {
            const unsigned route = sorted_routes[start + slot];
            const unsigned tok = route >> 3;
            const float f = xt[GateUp ? tok : route] * (1.f / 512.f);
            out_bf16[static_cast<size_t>(route) * N + row0] = __float2bfloat16_rn(sums[i] * f);
            out_bf16[static_cast<size_t>(route) * N + row1] = __float2bfloat16_rn(sums[2u + i] * f);
        }
    }
}

#define TILED_ARGS                                                                                 \
    const unsigned long long *data, const unsigned *x, const unsigned *xs, const float *xt,        \
        const unsigned *sorted_routes, const unsigned *tile_experts, const unsigned *tile_starts,  \
        const unsigned *tile_lens, const unsigned *tile_count, __nv_bfloat16 *out_bf16,            \
        unsigned num_tokens, unsigned num_routes
extern "C" __global__ void tc_gate_r_tiled(TILED_ARGS) {
    routed_tiled<true, 0>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts, tile_lens,
                          tile_count, out_bf16, num_tokens, num_routes);
}
extern "C" __global__ void tc_gate_r_v2_tiled(TILED_ARGS) {
    routed_tiled<true, 1>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts, tile_lens,
                          tile_count, out_bf16, num_tokens, num_routes);
}
extern "C" __global__ void tc_gate_w2_tiled(TILED_ARGS) {
    routed_tiled<true, 2>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts, tile_lens,
                          tile_count, out_bf16, num_tokens, num_routes);
}
extern "C" __global__ void tc_down_r_tiled(TILED_ARGS) {
    routed_tiled<false, 0>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts, tile_lens,
                           tile_count, out_bf16, num_tokens, num_routes);
}
extern "C" __global__ void tc_down_r_v2_tiled(TILED_ARGS) {
    routed_tiled<false, 1>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts, tile_lens,
                           tile_count, out_bf16, num_tokens, num_routes);
}
extern "C" __global__ void tc_down_w2_tiled(TILED_ARGS) {
    routed_tiled<false, 2>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts, tile_lens,
                           tile_count, out_bf16, num_tokens, num_routes);
}

// Compacted M=16 verify kernel for uniform W3/W3v2/W2 experts: early-exits inactive CTAs via
// `*tile_count` and packs routes contiguously so experts hit by <=8 tokens run ONE MMA pass.
template <bool GateUp, int Mode>
static __device__ __forceinline__ void routed_m16_compact(
    const unsigned long long *__restrict__ data,
    const unsigned *__restrict__ x,
    const unsigned *__restrict__ xs,
    const float *__restrict__ xt,
    const unsigned *__restrict__ sorted_routes,
    const unsigned *__restrict__ tile_experts,
    const unsigned *__restrict__ tile_starts,
    const unsigned *__restrict__ tile_lens,
    const unsigned *__restrict__ tile_count,
    __nv_bfloat16 *__restrict__ result
) {
    const unsigned tile_idx = blockIdx.y;
    if (tile_idx >= *tile_count)
        return;

    constexpr unsigned K = GateUp ? 2048u : 512u;
    constexpr unsigned N = GateUp ? 1024u : 2048u;
    constexpr unsigned M = GateUp ? 16u : 128u;
    constexpr unsigned chunks = K / 64u;
    constexpr unsigned kw = K / 8u;
    constexpr unsigned bank_words = Mode == 2 ? 69632u : 102400u;
    constexpr unsigned scale_words = Mode == 2 ? 65536u : 98304u;

    const unsigned lane = threadIdx.x & 31u;
    const unsigned slice = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned grp = lane >> 2;
    const unsigned part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp;
    const unsigned row1 = row0 + 8u;

    const unsigned expert = tile_experts[tile_idx];
    const unsigned start = tile_starts[tile_idx];
    const unsigned len = tile_lens[tile_idx];
    const bool has_hi = len > 8u;

    const int route_lo = (grp < len) ? static_cast<int>(sorted_routes[start + grp]) : -1;
    const int src_lo = (route_lo >= 0) ? (GateUp ? (route_lo >> 3) : route_lo) : -1;
    const int route_hi =
        (has_hi && (8u + grp) < len) ? static_cast<int>(sorted_routes[start + 8u + grp]) : -1;
    const int src_hi = (route_hi >= 0) ? (GateUp ? (route_hi >> 3) : route_hi) : -1;

    const unsigned *__restrict__ w = reinterpret_cast<const unsigned *>(data[expert]);
    if constexpr (GateUp)
        w += (blockIdx.x >> 5) * bank_words;
    const unsigned char *__restrict__ sc = reinterpret_cast<const unsigned char *>(w + scale_words);
    const unsigned rt = GateUp ? (blockIdx.x & 31u) : blockIdx.x;

    float sums_lo[4] = {};
    float sums_hi[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned ti = rt * chunks + j;
        const unsigned tile_k = j * 8u + part;
        const unsigned m0 = sc[static_cast<size_t>(ti) * 16u + grp];
        const unsigned m1 = sc[static_cast<size_t>(ti) * 16u + grp + 8u];
        const unsigned pal0 = (m0 >> 7) * 0x11111111u;
        const unsigned pal1 = (m1 >> 7) * 0x11111111u;
        unsigned a, b, c, d;
        if constexpr (Mode == 2) {
            auto *lane_words = w + static_cast<size_t>(ti) * 64u + lane;
            const unsigned p0 = lane_words[0], p1 = lane_words[32];
            a = w2_expand(p0 & 0x33333333u, pal0);
            b = w2_expand(p1 & 0x33333333u, pal1);
            c = w2_expand((p0 >> 2) & 0x33333333u, pal0);
            d = w2_expand((p1 >> 2) & 0x33333333u, pal1);
        } else {
            auto *lane_words = w + static_cast<size_t>(ti) * 96u + lane;
            const unsigned p0 = lane_words[0], p1 = lane_words[32], p2 = lane_words[64];
            a = w3_expand<Mode == 1>(p0 & 0xeeeeeeeeu, pal0);
            b = w3_expand<Mode == 1>(p1 & 0xeeeeeeeeu, pal1);
            c = w3_expand<Mode == 1>(p2 & 0xeeeeeeeeu, pal0);
            d = w3_expand<Mode == 1>(((p0 & 0x11111111u) << 1) | ((p1 & 0x11111111u) << 2) |
                                         ((p2 & 0x11111111u) << 3),
                                     pal1);
        }
        const unsigned sa = ((part == 0u ? m0 : m1) & 127u) * 0x01010101u;
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const unsigned base = (pass * M + unsigned(max(src_lo, 0))) * kw + tile_k;
            const unsigned b0 = src_lo >= 0 ? x[base] : 0u;
            const unsigned b1 = src_lo >= 0 ? x[base + 4u] : 0u;
            const unsigned sb = (src_lo >= 0 && part == 0u)
                                    ? xs[(pass * M + unsigned(src_lo)) * chunks + j]
                                    : 0u;
            dot(sums_lo, a, b, c, d, b0, b1, sa, sb);
        }
        if (has_hi) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_hi, 0))) * kw + tile_k;
                const unsigned b0 = src_hi >= 0 ? x[base] : 0u;
                const unsigned b1 = src_hi >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_hi >= 0 && part == 0u)
                                        ? xs[(pass * M + unsigned(src_hi)) * chunks + j]
                                        : 0u;
                dot(sums_hi, a, b, c, d, b0, b1, sa, sb);
            }
        }
    }

    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                partial[(slice * 8u + i) * 32u + lane] = sums_lo[i];
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + 4u + i) * 32u + lane] = sums_hi[i];
            }
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                sums_lo[i] += partial[(j * 8u + i) * 32u + lane];
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_hi[i] += partial[(j * 8u + 4u + i) * 32u + lane];
            }
        }
    }

#pragma unroll
    for (unsigned i = 0u; i < 2u; ++i) {
        const unsigned slot = part * 2u + i;
        if (slot < len) {
            const unsigned route = sorted_routes[start + slot];
            const unsigned tok = route >> 3;
            const float f = xt[GateUp ? tok : route] * (1.f / 512.f);
            result[route * N + row0] = __float2bfloat16_rn(sums_lo[i] * f);
            result[route * N + row1] = __float2bfloat16_rn(sums_lo[2u + i] * f);
        }
    }
    if (has_hi) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            const unsigned slot = 8u + part * 2u + i;
            if (slot < len) {
                const unsigned route = sorted_routes[start + slot];
                const unsigned tok = route >> 3;
                const float f = xt[GateUp ? tok : route] * (1.f / 512.f);
                result[route * N + row0] = __float2bfloat16_rn(sums_hi[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_hi[2u + i] * f);
            }
        }
    }
}

#define COMPACT_M16_ARGS                                                                           \
    const unsigned long long *data, const unsigned *x, const unsigned *xs, const float *xt,        \
        const unsigned *sorted_routes, const unsigned *tile_experts, const unsigned *tile_starts,  \
        const unsigned *tile_lens, const unsigned *tile_count, __nv_bfloat16 *result
extern "C" __global__ void tc_gate_r_m16_compact(COMPACT_M16_ARGS) {
    routed_m16_compact<true, 0>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts,
                                tile_lens, tile_count, result);
}
extern "C" __global__ void tc_gate_r_v2_m16_compact(COMPACT_M16_ARGS) {
    routed_m16_compact<true, 1>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts,
                                tile_lens, tile_count, result);
}
extern "C" __global__ void tc_gate_w2_m16_compact(COMPACT_M16_ARGS) {
    routed_m16_compact<true, 2>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts,
                                tile_lens, tile_count, result);
}
extern "C" __global__ void tc_down_r_m16_compact(COMPACT_M16_ARGS) {
    routed_m16_compact<false, 0>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts,
                                 tile_lens, tile_count, result);
}
extern "C" __global__ void tc_down_r_v2_m16_compact(COMPACT_M16_ARGS) {
    routed_m16_compact<false, 1>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts,
                                 tile_lens, tile_count, result);
}
extern "C" __global__ void tc_down_w2_m16_compact(COMPACT_M16_ARGS) {
    routed_m16_compact<false, 2>(data, x, xs, xt, sorted_routes, tile_experts, tile_starts,
                                 tile_lens, tile_count, result);
}

// Per-expert neuron-sorted W2/W3 mixed-precision routed kernels (`ION_W2_W3_NEURON_SPLIT`).
// `splits[expert]` in `0..=8` gives the number of 64-neuron W3 v2 chunks; remaining `8 - s`
// chunks are W2. In `gate_up`, each CTA owns 16 rows (`rt = blockIdx.x & 31`), so the entire CTA
// is uniformly W3 (`rt < 4*s`) or W2 (`rt >= 4*s`). In `down`, each warp iterates K-chunks
// `j in 0..7` uniformly across all 32 lanes (`j < s` -> W3 v2, `j >= s` -> W2). Zero divergence.
static __device__ __forceinline__ void load_w3v2_tile(const unsigned *__restrict__ w3,
                                                      const unsigned char *__restrict__ sc3,
                                                      unsigned ti, unsigned lane, unsigned grp,
                                                      unsigned part, unsigned &a, unsigned &b,
                                                      unsigned &c, unsigned &d, unsigned &sa) {
    const unsigned *lw = w3 + static_cast<size_t>(ti) * 96u + lane;
    const unsigned p0 = __ldg(lw), p1 = __ldg(lw + 32), p2 = __ldg(lw + 64);
    const unsigned m0 = __ldg(sc3 + static_cast<size_t>(ti) * 16u + grp);
    const unsigned m1 = __ldg(sc3 + static_cast<size_t>(ti) * 16u + grp + 8u);
    const unsigned pal0 = (m0 >> 7) * 0x11111111u;
    const unsigned pal1 = (m1 >> 7) * 0x11111111u;
    a = w3_expand<true>(p0 & 0xeeeeeeeeu, pal0);
    b = w3_expand<true>(p1 & 0xeeeeeeeeu, pal1);
    c = w3_expand<true>(p2 & 0xeeeeeeeeu, pal0);
    d = w3_expand<true>(((p0 & 0x11111111u) << 1) | ((p1 & 0x11111111u) << 2) |
                            ((p2 & 0x11111111u) << 3),
                        pal1);
    sa = ((part == 0u ? m0 : m1) & 127u) * 0x01010101u;
}

static __device__ __forceinline__ void load_w2_tile(const unsigned *__restrict__ w2,
                                                    const unsigned char *__restrict__ sc2,
                                                    unsigned ti, unsigned lane, unsigned grp,
                                                    unsigned part, unsigned &a, unsigned &b,
                                                    unsigned &c, unsigned &d, unsigned &sa) {
    const unsigned *lw = w2 + static_cast<size_t>(ti) * 64u + lane;
    const unsigned p0 = __ldg(lw), p1 = __ldg(lw + 32);
    const unsigned m0 = __ldg(sc2 + static_cast<size_t>(ti) * 16u + grp);
    const unsigned m1 = __ldg(sc2 + static_cast<size_t>(ti) * 16u + grp + 8u);
    const unsigned pal0 = (m0 >> 7) * 0x11111111u;
    const unsigned pal1 = (m1 >> 7) * 0x11111111u;
    a = w2_expand(p0 & 0x33333333u, pal0);
    b = w2_expand(p1 & 0x33333333u, pal1);
    c = w2_expand((p0 >> 2) & 0x33333333u, pal0);
    d = w2_expand((p1 >> 2) & 0x33333333u, pal1);
    sa = ((part == 0u ? m0 : m1) & 127u) * 0x01010101u;
}

template <bool GateUp, bool V3 = false>
static __device__ __forceinline__ void routed_ns(const unsigned long long *__restrict__ data,
                                                 const unsigned char *__restrict__ splits,
                                                 const float *__restrict__ bank_scales,
                                                 const unsigned *__restrict__ x,
                                                 const unsigned *__restrict__ xs,
                                                 const float *__restrict__ xt,
                                                 const unsigned *__restrict__ ids,
                                                 __nv_bfloat16 *__restrict__ result) {
    constexpr unsigned K = GateUp ? 2048u : 512u, N = GateUp ? 1024u : 2048u,
                       M = GateUp ? 8u : 64u;
    constexpr unsigned chunks = K / 64u, kw = K / 8u;
    const unsigned leader = blockIdx.y, lane = threadIdx.x & 31u, slice = threadIdx.x >> 5,
                   warps = blockDim.x >> 5;
    const unsigned expert = ids[leader];
    if (skip_fp4_route<GateUp>(expert, leader, result)) return;
    const unsigned low = __ballot_sync(0xffffffffu, ids[lane] == expert);
    const unsigned high = __ballot_sync(0xffffffffu, ids[lane + 32u] == expert);
    if ((low ? __ffs(low) - 1u : 32u + __ffs(high) - 1u) != leader)
        return;
    const unsigned grp = lane >> 2, part = lane & 3u, row0 = blockIdx.x * 16u + grp,
                   row1 = row0 + 8u;
    const unsigned *__restrict__ w = reinterpret_cast<const unsigned *>(data[expert]);
    unsigned s;
    float b_scale = 1.f / 512.f;
    if constexpr (GateUp) {
        const unsigned side = blockIdx.x >> 5;
        if constexpr (V3) {
            const unsigned s_gate = splits[2u * expert];
            s = side ? splits[2u * expert + 1u] : s_gate;
            if (side)
                w += static_cast<size_t>(69632u + s_gate * 4096u);
            b_scale = bank_scales[2u * expert + side];
        } else {
            s = splits[expert];
            w += static_cast<size_t>(side) * (69632u + s * 4096u);
        }
    } else {
        s = splits[expert];
        if constexpr (V3)
            b_scale = bank_scales[expert];
    }
    const unsigned *__restrict__ w3_b = w;
    const unsigned char *__restrict__ sc3 = reinterpret_cast<const unsigned char *>(w + s * 12288u);
    const unsigned *__restrict__ w2_b = w + s * 12800u;
    const unsigned char *__restrict__ sc2 =
        reinterpret_cast<const unsigned char *>(w2_b + (8u - s) * 8192u);
    const unsigned rt = GateUp ? (blockIdx.x & 31u) : blockIdx.x;
    const bool gu_is_w3 = GateUp && (rt < s * 4u);

    int source = route_for(grp, low, high);
    if (GateUp && source >= 0)
        source = int(grp);
    float sums[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned tile = j * 8u + part;
        unsigned a, b, c, d, sa;
        if constexpr (GateUp) {
            if (gu_is_w3) {
                load_w3v2_tile(w3_b, sc3, rt * 32u + j, lane, grp, part, a, b, c, d, sa);
            } else {
                load_w2_tile(w2_b, sc2, (rt - s * 4u) * 32u + j, lane, grp, part, a, b, c, d, sa);
            }
        } else {
            if (j < s) {
                load_w3v2_tile(w3_b, sc3, rt * s + j, lane, grp, part, a, b, c, d, sa);
            } else {
                load_w2_tile(w2_b, sc2, rt * (8u - s) + (j - s), lane, grp, part, a, b, c, d, sa);
            }
        }
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const unsigned base = (pass * M + unsigned(max(source, 0))) * kw + tile;
            const unsigned b0 = source >= 0 ? x[base] : 0u;
            const unsigned b1 = source >= 0 ? x[base + 4u] : 0u;
            const unsigned sb =
                (source >= 0 && part == 0u) ? xs[(pass * M + unsigned(source)) * chunks + j] : 0u;
            dot(sums, a, b, c, d, b0, b1, sa, sb);
        }
    }
    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                partial[(slice * 4u + i) * 32u + lane] = sums[i];
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                sums[i] += partial[(j * 4u + i) * 32u + lane];
        }
    }
#pragma unroll
    for (unsigned i = 0u; i < 2u; ++i) {
        const unsigned token = part * 2u + i;
        const int route = route_for(token, low, high);
        if (route >= 0) {
            const float f = xt[GateUp ? int(token) : route] * b_scale;
            result[route * N + row0] = __float2bfloat16_rn(sums[i] * f);
            result[route * N + row1] = __float2bfloat16_rn(sums[2u + i] * f);
        }
    }
}

template <bool GateUp, bool V3 = false>
static __device__ __forceinline__ void routed_ns_m16(const unsigned long long *__restrict__ data,
                                                     const unsigned char *__restrict__ splits,
                                                     const float *__restrict__ bank_scales,
                                                     const unsigned *__restrict__ x,
                                                     const unsigned *__restrict__ xs,
                                                     const float *__restrict__ xt,
                                                     const unsigned *__restrict__ ids,
                                                     __nv_bfloat16 *__restrict__ result) {
    constexpr unsigned K = GateUp ? 2048u : 512u, N = GateUp ? 1024u : 2048u,
                       M = GateUp ? 16u : 128u;
    constexpr unsigned chunks = K / 64u, kw = K / 8u;
    const unsigned leader = blockIdx.y, lane = threadIdx.x & 31u, slice = threadIdx.x >> 5,
                   warps = blockDim.x >> 5;
    const unsigned expert = ids[leader];
    if (skip_fp4_route<GateUp>(expert, leader, result)) return;
    const unsigned m0 = __ballot_sync(0xffffffffu, ids[lane] == expert);
    const unsigned m1 = __ballot_sync(0xffffffffu, ids[lane + 32u] == expert);
    const unsigned m2 = __ballot_sync(0xffffffffu, ids[lane + 64u] == expert);
    const unsigned m3 = __ballot_sync(0xffffffffu, ids[lane + 96u] == expert);
    const unsigned first = m0 ? (__ffs(m0) - 1u)
                         : m1 ? (32u + __ffs(m1) - 1u)
                         : m2 ? (64u + __ffs(m2) - 1u)
                              : (96u + __ffs(m3) - 1u);
    if (first != leader)
        return;

    const bool has_lo = (m0 | m1) != 0u;
    const bool has_hi = (m2 | m3) != 0u;
    const unsigned grp = lane >> 2, part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp, row1 = row0 + 8u;
    const unsigned *__restrict__ w = reinterpret_cast<const unsigned *>(data[expert]);
    unsigned s;
    float b_scale = 1.f / 512.f;
    if constexpr (GateUp) {
        const unsigned side = blockIdx.x >> 5;
        if constexpr (V3) {
            const unsigned s_gate = splits[2u * expert];
            s = side ? splits[2u * expert + 1u] : s_gate;
            if (side)
                w += static_cast<size_t>(69632u + s_gate * 4096u);
            b_scale = bank_scales[2u * expert + side];
        } else {
            s = splits[expert];
            w += static_cast<size_t>(side) * (69632u + s * 4096u);
        }
    } else {
        s = splits[expert];
        if constexpr (V3)
            b_scale = bank_scales[expert];
    }
    const unsigned *__restrict__ w3_b = w;
    const unsigned char *__restrict__ sc3 = reinterpret_cast<const unsigned char *>(w + s * 12288u);
    const unsigned *__restrict__ w2_b = w + s * 12800u;
    const unsigned char *__restrict__ sc2 =
        reinterpret_cast<const unsigned char *>(w2_b + (8u - s) * 8192u);
    const unsigned rt = GateUp ? (blockIdx.x & 31u) : blockIdx.x;
    const bool gu_is_w3 = GateUp && (rt < s * 4u);

    int src_lo = has_lo ? route_for(grp, m0, m1) : -1;
    if (GateUp && src_lo >= 0)
        src_lo = int(grp);
    int src_hi = has_hi ? route_for(grp, m2, m3) : -1;
    if (src_hi >= 0)
        src_hi = GateUp ? int(8u + grp) : (64 + src_hi);

    float sums_lo[4] = {};
    float sums_hi[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned tile = j * 8u + part;
        unsigned a, b, c, d, sa;
        if constexpr (GateUp) {
            if (gu_is_w3) {
                load_w3v2_tile(w3_b, sc3, rt * 32u + j, lane, grp, part, a, b, c, d, sa);
            } else {
                load_w2_tile(w2_b, sc2, (rt - s * 4u) * 32u + j, lane, grp, part, a, b, c, d, sa);
            }
        } else {
            if (j < s) {
                load_w3v2_tile(w3_b, sc3, rt * s + j, lane, grp, part, a, b, c, d, sa);
            } else {
                load_w2_tile(w2_b, sc2, rt * (8u - s) + (j - s), lane, grp, part, a, b, c, d, sa);
            }
        }
        if (has_lo) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_lo, 0))) * kw + tile;
                const unsigned b0 = src_lo >= 0 ? x[base] : 0u;
                const unsigned b1 = src_lo >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_lo >= 0 && part == 0u)
                                        ? xs[(pass * M + unsigned(src_lo)) * chunks + j]
                                        : 0u;
                dot(sums_lo, a, b, c, d, b0, b1, sa, sb);
            }
        }
        if (has_hi) {
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_hi, 0))) * kw + tile;
                const unsigned b0 = src_hi >= 0 ? x[base] : 0u;
                const unsigned b1 = src_hi >= 0 ? x[base + 4u] : 0u;
                const unsigned sb = (src_hi >= 0 && part == 0u)
                                        ? xs[(pass * M + unsigned(src_hi)) * chunks + j]
                                        : 0u;
                dot(sums_hi, a, b, c, d, b0, b1, sa, sb);
            }
        }
    }

    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
            if (has_lo) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + i) * 32u + lane] = sums_lo[i];
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + 4u + i) * 32u + lane] = sums_hi[i];
            }
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
            if (has_lo) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_lo[i] += partial[(j * 8u + i) * 32u + lane];
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    sums_hi[i] += partial[(j * 8u + 4u + i) * 32u + lane];
            }
        }
    }

    if (has_lo) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            const unsigned token = part * 2u + i;
            const int route = route_for(token, m0, m1);
            if (route >= 0) {
                const float f = xt[GateUp ? int(token) : route] * b_scale;
                result[route * N + row0] = __float2bfloat16_rn(sums_lo[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_lo[2u + i] * f);
            }
        }
    }
    if (has_hi) {
#pragma unroll
        for (unsigned i = 0u; i < 2u; ++i) {
            const unsigned token = part * 2u + i;
            const int local_route = route_for(token, m2, m3);
            if (local_route >= 0) {
                const int route = 64 + local_route;
                const float f = xt[GateUp ? int(8u + token) : route] * b_scale;
                result[route * N + row0] = __float2bfloat16_rn(sums_hi[i] * f);
                result[route * N + row1] = __float2bfloat16_rn(sums_hi[2u + i] * f);
            }
        }
    }
}

template <bool GateUp, bool V3 = false>
static __device__ __forceinline__ void routed_ns_tiled(
    const unsigned long long *__restrict__ data,
    const unsigned char *__restrict__ splits,
    const float *__restrict__ bank_scales,
    const unsigned *__restrict__ x,
    const unsigned *__restrict__ xs,
    const float *__restrict__ xt,
    const unsigned *__restrict__ sorted_routes,
    const unsigned *__restrict__ tile_experts,
    const unsigned *__restrict__ tile_starts,
    const unsigned *__restrict__ tile_lens,
    const unsigned *__restrict__ tile_count,
    __nv_bfloat16 *__restrict__ out_bf16,
    unsigned num_tokens,
    unsigned num_routes
) {
    const unsigned tile_idx = blockIdx.y;
    if (tile_idx >= *tile_count)
        return;

    constexpr unsigned K = GateUp ? 2048u : 512u;
    constexpr unsigned N = GateUp ? 1024u : 2048u;
    constexpr unsigned chunks = K / 64u;
    constexpr unsigned kw = K / 8u;
    const size_t M = GateUp ? static_cast<size_t>(num_tokens) : static_cast<size_t>(num_routes);

    const unsigned lane = threadIdx.x & 31u;
    const unsigned slice = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned grp = lane >> 2;
    const unsigned part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp;
    const unsigned row1 = row0 + 8u;

    const unsigned expert = tile_experts[tile_idx];
    const unsigned start = tile_starts[tile_idx];
    const unsigned len = tile_lens[tile_idx];

    const int route_grp = (grp < len) ? static_cast<int>(sorted_routes[start + grp]) : -1;
    const int source = (route_grp >= 0) ? (GateUp ? (route_grp >> 3) : route_grp) : -1;

    const unsigned *__restrict__ w = reinterpret_cast<const unsigned *>(data[expert]);
    unsigned s;
    float b_scale = 1.f / 512.f;
    if constexpr (GateUp) {
        const unsigned side = blockIdx.x >> 5;
        if constexpr (V3) {
            const unsigned s_gate = splits[2u * expert];
            s = side ? splits[2u * expert + 1u] : s_gate;
            if (side)
                w += static_cast<size_t>(69632u + s_gate * 4096u);
            b_scale = bank_scales[2u * expert + side];
        } else {
            s = splits[expert];
            w += static_cast<size_t>(side) * (69632u + s * 4096u);
        }
    } else {
        s = splits[expert];
        if constexpr (V3)
            b_scale = bank_scales[expert];
    }
    const unsigned *__restrict__ w3_b = w;
    const unsigned char *__restrict__ sc3 = reinterpret_cast<const unsigned char *>(w + s * 12288u);
    const unsigned *__restrict__ w2_b = w + s * 12800u;
    const unsigned char *__restrict__ sc2 =
        reinterpret_cast<const unsigned char *>(w2_b + (8u - s) * 8192u);
    const unsigned rt = GateUp ? (blockIdx.x & 31u) : blockIdx.x;
    const bool gu_is_w3 = GateUp && (rt < s * 4u);

    float sums[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned tile_k = j * 8u + part;
        unsigned a, b, c, d, sa;
        if constexpr (GateUp) {
            if (gu_is_w3) {
                load_w3v2_tile(w3_b, sc3, rt * 32u + j, lane, grp, part, a, b, c, d, sa);
            } else {
                load_w2_tile(w2_b, sc2, (rt - s * 4u) * 32u + j, lane, grp, part, a, b, c, d, sa);
            }
        } else {
            if (j < s) {
                load_w3v2_tile(w3_b, sc3, rt * s + j, lane, grp, part, a, b, c, d, sa);
            } else {
                load_w2_tile(w2_b, sc2, rt * (8u - s) + (j - s), lane, grp, part, a, b, c, d, sa);
            }
        }
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const size_t row_idx = pass * M + static_cast<size_t>(max(source, 0));
            const size_t base = row_idx * kw + tile_k;
            const unsigned b0 = source >= 0 ? x[base] : 0u;
            const unsigned b1 = source >= 0 ? x[base + 4u] : 0u;
            const unsigned sb = (source >= 0 && part == 0u) ? xs[row_idx * chunks + j] : 0u;
            dot(sums, a, b, c, d, b0, b1, sa, sb);
        }
    }

    extern __shared__ float partial[];
    if (warps > 1u) {
        if (slice) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                partial[(slice * 4u + i) * 32u + lane] = sums[i];
        }
        __syncthreads();
        if (slice)
            return;
        for (unsigned j = 1u; j < warps; ++j) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
                sums[i] += partial[(j * 4u + i) * 32u + lane];
        }
    }

#pragma unroll
    for (unsigned i = 0u; i < 2u; ++i) {
        const unsigned slot = part * 2u + i;
        if (slot < len) {
            const unsigned route = sorted_routes[start + slot];
            const unsigned tok = route >> 3;
            const float f = xt[GateUp ? tok : route] * b_scale;
            out_bf16[static_cast<size_t>(route) * N + row0] = __float2bfloat16_rn(sums[i] * f);
            out_bf16[static_cast<size_t>(route) * N + row1] = __float2bfloat16_rn(sums[2u + i] * f);
        }
    }
}

#define NS_ARGS                                                                                    \
    const unsigned long long *data, const unsigned char *splits, const unsigned *x,                \
        const unsigned *xs, const float *xt, const unsigned *ids, __nv_bfloat16 *result
#define NS_V3_ARGS                                                                                 \
    const unsigned long long *data, const unsigned char *splits, const float *bank_scales,         \
        const unsigned *x, const unsigned *xs, const float *xt, const unsigned *ids,               \
        __nv_bfloat16 *result
#define NS_TILED_ARGS                                                                              \
    const unsigned long long *data, const unsigned char *splits, const unsigned *x,                \
        const unsigned *xs, const float *xt, const unsigned *sorted_routes,                        \
        const unsigned *tile_experts, const unsigned *tile_starts, const unsigned *tile_lens,      \
        const unsigned *tile_count, __nv_bfloat16 *out_bf16, unsigned num_tokens,                  \
        unsigned num_routes
#define NS_V3_TILED_ARGS                                                                           \
    const unsigned long long *data, const unsigned char *splits, const float *bank_scales,         \
        const unsigned *x, const unsigned *xs, const float *xt, const unsigned *sorted_routes,     \
        const unsigned *tile_experts, const unsigned *tile_starts, const unsigned *tile_lens,      \
        const unsigned *tile_count, __nv_bfloat16 *out_bf16, unsigned num_tokens,                  \
        unsigned num_routes

extern "C" __global__ void tc_gate_ns(NS_ARGS) {
    routed_ns<true, false>(data, splits, nullptr, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_down_ns(NS_ARGS) {
    routed_ns<false, false>(data, splits, nullptr, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_gate_ns_v3(NS_V3_ARGS) {
    routed_ns<true, true>(data, splits, bank_scales, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_down_ns_v3(NS_V3_ARGS) {
    routed_ns<false, true>(data, splits, bank_scales, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_gate_ns_m16(NS_ARGS) {
    routed_ns_m16<true, false>(data, splits, nullptr, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_down_ns_m16(NS_ARGS) {
    routed_ns_m16<false, false>(data, splits, nullptr, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_gate_ns_v3_m16(NS_V3_ARGS) {
    routed_ns_m16<true, true>(data, splits, bank_scales, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_down_ns_v3_m16(NS_V3_ARGS) {
    routed_ns_m16<false, true>(data, splits, bank_scales, x, xs, xt, ids, result);
}
extern "C" __global__ void tc_gate_ns_tiled(NS_TILED_ARGS) {
    routed_ns_tiled<true, false>(data, splits, nullptr, x, xs, xt, sorted_routes, tile_experts,
                                 tile_starts, tile_lens, tile_count, out_bf16, num_tokens,
                                 num_routes);
}
extern "C" __global__ void tc_down_ns_tiled(NS_TILED_ARGS) {
    routed_ns_tiled<false, false>(data, splits, nullptr, x, xs, xt, sorted_routes, tile_experts,
                                  tile_starts, tile_lens, tile_count, out_bf16, num_tokens,
                                  num_routes);
}
extern "C" __global__ void tc_gate_ns_v3_tiled(NS_V3_TILED_ARGS) {
    routed_ns_tiled<true, true>(data, splits, bank_scales, x, xs, xt, sorted_routes, tile_experts,
                                tile_starts, tile_lens, tile_count, out_bf16, num_tokens,
                                num_routes);
}
extern "C" __global__ void tc_down_ns_v3_tiled(NS_V3_TILED_ARGS) {
    routed_ns_tiled<false, true>(data, splits, bank_scales, x, xs, xt, sorted_routes, tile_experts,
                                 tile_starts, tile_lens, tile_count, out_bf16, num_tokens,
                                 num_routes);
}

// Compacted M=16 verify kernel for neuron-split W2/W3 experts: 4-warp K-split keeps
// register pressure <= 48 regs/thread for full Blackwell occupancy while halving empty
// CTAs via a bounded Y-grid stride loop (`grid.y = 64`) and `__ldg` read-only loads.
template <bool GateUp, bool V3 = false>
static __device__ __forceinline__ void routed_ns_m16_compact(
    const unsigned long long *__restrict__ data,
    const unsigned char *__restrict__ splits,
    const float *__restrict__ bank_scales,
    const unsigned *__restrict__ x,
    const unsigned *__restrict__ xs,
    const float *__restrict__ xt,
    const unsigned *__restrict__ sorted_routes,
    const unsigned *__restrict__ tile_experts,
    const unsigned *__restrict__ tile_starts,
    const unsigned *__restrict__ tile_lens,
    const unsigned *__restrict__ tile_count,
    __nv_bfloat16 *__restrict__ result
) {
    const unsigned num_tiles = __ldg(tile_count);
    if (blockIdx.y >= num_tiles)
        return;

    constexpr unsigned K = GateUp ? 2048u : 512u;
    constexpr unsigned N = GateUp ? 1024u : 2048u;
    constexpr unsigned M = GateUp ? 16u : 128u;
    constexpr unsigned chunks = K / 64u;
    constexpr unsigned kw = K / 8u;

    const unsigned lane = threadIdx.x & 31u;
    const unsigned slice = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned grp = lane >> 2;
    const unsigned part = lane & 3u;
    const unsigned row0 = blockIdx.x * 16u + grp;
    const unsigned row1 = row0 + 8u;
    const unsigned rt = GateUp ? (blockIdx.x & 31u) : blockIdx.x;
    extern __shared__ float partial[];

    for (unsigned tile_idx = blockIdx.y; tile_idx < num_tiles; tile_idx += gridDim.y) {
        const unsigned expert = __ldg(tile_experts + tile_idx);
        const unsigned start = __ldg(tile_starts + tile_idx);
        const unsigned len = __ldg(tile_lens + tile_idx);
        const bool has_hi = len > 8u;

        const int route_lo =
            (grp < len) ? static_cast<int>(__ldg(sorted_routes + start + grp)) : -1;
        const int src_lo = (route_lo >= 0) ? (GateUp ? (route_lo >> 3) : route_lo) : -1;
        const int route_hi = (has_hi && (8u + grp) < len)
            ? static_cast<int>(__ldg(sorted_routes + start + 8u + grp))
            : -1;
        const int src_hi = (route_hi >= 0) ? (GateUp ? (route_hi >> 3) : route_hi) : -1;

        const unsigned *__restrict__ w =
            reinterpret_cast<const unsigned *>(__ldg(data + expert));
        unsigned s;
        float b_scale = 1.f / 512.f;
        if constexpr (GateUp) {
            const unsigned side = blockIdx.x >> 5;
            if constexpr (V3) {
                const unsigned s_gate = __ldg(splits + 2u * expert);
                s = side ? __ldg(splits + 2u * expert + 1u) : s_gate;
                if (side)
                    w += static_cast<size_t>(69632u + s_gate * 4096u);
                b_scale = __ldg(bank_scales + 2u * expert + side);
            } else {
                s = __ldg(splits + expert);
                w += static_cast<size_t>(side) * (69632u + s * 4096u);
            }
        } else {
            s = __ldg(splits + expert);
            if constexpr (V3)
                b_scale = __ldg(bank_scales + expert);
        }
        const unsigned *__restrict__ w3_b = w;
        const unsigned char *__restrict__ sc3 =
            reinterpret_cast<const unsigned char *>(w + s * 12288u);
        const unsigned *__restrict__ w2_b = w + s * 12800u;
        const unsigned char *__restrict__ sc2 =
            reinterpret_cast<const unsigned char *>(w2_b + (8u - s) * 8192u);
        const bool gu_is_w3 = GateUp && (rt < s * 4u);

        float sums_lo[4] = {};
        float sums_hi[4] = {};
        for (unsigned j = slice; j < chunks; j += warps) {
            const unsigned tile_k = j * 8u + part;
            unsigned a, b, c, d, sa;
            if constexpr (GateUp) {
                if (gu_is_w3) {
                    load_w3v2_tile(w3_b, sc3, rt * 32u + j, lane, grp, part, a, b, c, d, sa);
                } else {
                    load_w2_tile(w2_b, sc2, (rt - s * 4u) * 32u + j, lane, grp, part, a, b, c, d,
                                 sa);
                }
            } else {
                if (j < s) {
                    load_w3v2_tile(w3_b, sc3, rt * s + j, lane, grp, part, a, b, c, d, sa);
                } else {
                    load_w2_tile(w2_b, sc2, rt * (8u - s) + (j - s), lane, grp, part, a, b, c, d,
                                 sa);
                }
            }
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned base = (pass * M + unsigned(max(src_lo, 0))) * kw + tile_k;
                const unsigned b0 = src_lo >= 0 ? __ldg(x + base) : 0u;
                const unsigned b1 = src_lo >= 0 ? __ldg(x + base + 4u) : 0u;
                const unsigned sb = (src_lo >= 0 && part == 0u)
                                        ? __ldg(xs + (pass * M + unsigned(src_lo)) * chunks + j)
                                        : 0u;
                dot(sums_lo, a, b, c, d, b0, b1, sa, sb);
            }
            if (has_hi) {
#pragma unroll
                for (unsigned pass = 0u; pass < 2u; ++pass) {
                    const unsigned base = (pass * M + unsigned(max(src_hi, 0))) * kw + tile_k;
                    const unsigned b0 = src_hi >= 0 ? __ldg(x + base) : 0u;
                    const unsigned b1 = src_hi >= 0 ? __ldg(x + base + 4u) : 0u;
                    const unsigned sb =
                        (src_hi >= 0 && part == 0u)
                            ? __ldg(xs + (pass * M + unsigned(src_hi)) * chunks + j)
                            : 0u;
                    dot(sums_hi, a, b, c, d, b0, b1, sa, sb);
                }
            }
        }

        if (warps > 1u) {
            if (slice) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i)
                    partial[(slice * 8u + i) * 32u + lane] = sums_lo[i];
                if (has_hi) {
#pragma unroll
                    for (unsigned i = 0u; i < 4u; ++i)
                        partial[(slice * 8u + 4u + i) * 32u + lane] = sums_hi[i];
                }
            }
            __syncthreads();
            if (slice == 0u) {
                for (unsigned j = 1u; j < warps; ++j) {
#pragma unroll
                    for (unsigned i = 0u; i < 4u; ++i)
                        sums_lo[i] += partial[(j * 8u + i) * 32u + lane];
                    if (has_hi) {
#pragma unroll
                        for (unsigned i = 0u; i < 4u; ++i)
                            sums_hi[i] += partial[(j * 8u + 4u + i) * 32u + lane];
                    }
                }
            }
        }

        if (slice == 0u) {
#pragma unroll
            for (unsigned i = 0u; i < 2u; ++i) {
                const unsigned slot = part * 2u + i;
                if (slot < len) {
                    const unsigned route = __ldg(sorted_routes + start + slot);
                    const unsigned tok = route >> 3;
                    const float f = __ldg(xt + (GateUp ? tok : route)) * b_scale;
                    result[route * N + row0] = __float2bfloat16_rn(sums_lo[i] * f);
                    result[route * N + row1] = __float2bfloat16_rn(sums_lo[2u + i] * f);
                }
            }
            if (has_hi) {
#pragma unroll
                for (unsigned i = 0u; i < 2u; ++i) {
                    const unsigned slot = 8u + part * 2u + i;
                    if (slot < len) {
                        const unsigned route = __ldg(sorted_routes + start + slot);
                        const unsigned tok = route >> 3;
                        const float f = __ldg(xt + (GateUp ? tok : route)) * b_scale;
                        result[route * N + row0] = __float2bfloat16_rn(sums_hi[i] * f);
                        result[route * N + row1] = __float2bfloat16_rn(sums_hi[2u + i] * f);
                    }
                }
            }
        }
        if (tile_idx + gridDim.y < num_tiles) {
            __syncthreads();
        }
    }
}

#define NS_COMPACT_M16_ARGS                                                                        \
    const unsigned long long *data, const unsigned char *splits, const unsigned *x,                \
        const unsigned *xs, const float *xt, const unsigned *sorted_routes,                        \
        const unsigned *tile_experts, const unsigned *tile_starts, const unsigned *tile_lens,      \
        const unsigned *tile_count, __nv_bfloat16 *result
#define NS_V3_COMPACT_M16_ARGS                                                                     \
    const unsigned long long *data, const unsigned char *splits, const float *bank_scales,         \
        const unsigned *x, const unsigned *xs, const float *xt, const unsigned *sorted_routes,     \
        const unsigned *tile_experts, const unsigned *tile_starts, const unsigned *tile_lens,      \
        const unsigned *tile_count, __nv_bfloat16 *result
extern "C" __global__ void tc_gate_ns_m16_compact(NS_COMPACT_M16_ARGS) {
    routed_ns_m16_compact<true, false>(data, splits, nullptr, x, xs, xt, sorted_routes,
                                       tile_experts, tile_starts, tile_lens, tile_count, result);
}
extern "C" __global__ void tc_down_ns_m16_compact(NS_COMPACT_M16_ARGS) {
    routed_ns_m16_compact<false, false>(data, splits, nullptr, x, xs, xt, sorted_routes,
                                        tile_experts, tile_starts, tile_lens, tile_count, result);
}
extern "C" __global__ void tc_gate_ns_v3_m16_compact(NS_V3_COMPACT_M16_ARGS) {
    routed_ns_m16_compact<true, true>(data, splits, bank_scales, x, xs, xt, sorted_routes,
                                      tile_experts, tile_starts, tile_lens, tile_count, result);
}
extern "C" __global__ void tc_down_ns_v3_m16_compact(NS_V3_COMPACT_M16_ARGS) {
    routed_ns_m16_compact<false, true>(data, splits, bank_scales, x, xs, xt, sorted_routes,
                                       tile_experts, tile_starts, tile_lens, tile_count, result);
}
extern "C" __global__ void tc_swiglu(const __nv_bfloat16 *z, __nv_bfloat16 *y) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, r = i / 512, c = i % 512;
    float gate = __bfloat162float(z[r * 1024 + c]), up = __bfloat162float(z[r * 1024 + c + 512]);
    y[i] = __float2bfloat16_rn((gate / (1 + expf(-gate))) * up);
}

// Fused SwiGLU + optional chunk-local Q_64 + 2-pass FP4 residual activation pack for `[m, 512]`.
// Grid: (m, 1, 1), Block: (256, 1, 1) -> each warp owns one complete 64-neuron chunk (zero SMEM).
template <bool Hadamard64>
static __device__ __forceinline__ void swiglu_pack_a4r_impl(const __nv_bfloat16 *z,
                                                            unsigned *values, unsigned char *scales,
                                                            float *row_scale, unsigned m) {
    __shared__ float warp_max[8];
    unsigned row = blockIdx.x, t = threadIdx.x, lane = t & 31u, group = t >> 5;
    unsigned col = t * 2u;
    const __nv_bfloat16 *z_row = z + (size_t)row * 1024u;
    float g0 = __bfloat162float(z_row[col]), u0 = __bfloat162float(z_row[col + 512u]);
    float g1 = __bfloat162float(z_row[col + 1u]), u1 = __bfloat162float(z_row[col + 513u]);
    // Round to BF16 to match exact `tc_swiglu` + `ion_pack_a4r` numerical parity.
    float2 v = make_float2(
        __bfloat162float(__float2bfloat16_rn((g0 / (1.0f + expf(-g0))) * u0)),
        __bfloat162float(__float2bfloat16_rn((g1 / (1.0f + expf(-g1))) * u1)));
    if constexpr (Hadamard64) {
        ion_hadamard_64_warp(v, lane);
    }

    float max_abs = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (unsigned w = 16u; w; w >>= 1)
        max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, w));
    if (lane == 0u)
        warp_max[group] = max_abs;
    __syncthreads();
    if (group == 0u) {
        max_abs = lane < 8u ? warp_max[lane] : 0.0f;
#pragma unroll
        for (unsigned w = 4u; w; w >>= 1)
            max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, w));
        if (lane == 0u) {
            float scale = max_abs == 0.0f ? 1.0f : fmaxf(max_abs * (1.0f / 2688.0f), 1e-35f);
            row_scale[row] = scale;
            warp_max[0] = 1.0f / scale;
        }
    }
    __syncthreads();
    float inv = warp_max[0];
    v.x *= inv;
    v.y *= inv;

    constexpr unsigned k = 512u;
    values += (size_t)row * (k / 8u);
    scales += (size_t)row * (k / 16u);
#pragma unroll
    for (unsigned pass = 0u; pass < 2u; ++pass) {
        float mx = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
        for (unsigned w = 4u; w; w >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w, 8));
        unsigned char sb = __nv_fp8_e4m3(mx * (1.0f / 6.0f)).__x;
        float sf = positive_scale(sb);
        float ri = sf > 0.0f ? 1.0f / sf : 0.0f;
        unsigned a = __nv_cvt_float2_to_fp4x2(make_float2(v.x * ri, v.y * ri), __NV_E2M1,
                                              cudaRoundNearest);
        if (pass == 0u) {
            __half2_raw dq = __nv_cvt_fp4x2_to_halfraw2(a, __NV_E2M1);
            float2 f = __half22float2(*reinterpret_cast<__half2 *>(&dq));
            v.x -= sf * f.x;
            v.y -= sf * f.y;
        }
        unsigned shift = (lane & 3u) * 8u;
        unsigned p = a << shift;
        p |= __shfl_xor_sync(0xffffffffu, p, 1, 4);
        p |= __shfl_xor_sync(0xffffffffu, p, 2, 4);
        if ((lane & 3u) == 0u)
            values[pass * (size_t)m * (k / 8u) + (t >> 2)] = p;
        if ((lane & 7u) == 0u)
            scales[pass * (size_t)m * (k / 16u) + (t >> 3)] = sb;
    }
}

extern "C" __global__ void tc_swiglu_pack_a4r(const __nv_bfloat16 *z, unsigned *values,
                                              unsigned char *scales, float *row_scale, unsigned m) {
    swiglu_pack_a4r_impl<false>(z, values, scales, row_scale, m);
}
extern "C" __global__ void tc_swiglu_pack_a4r_h64(const __nv_bfloat16 *z, unsigned *values,
                                                  unsigned char *scales, float *row_scale,
                                                  unsigned m) {
    swiglu_pack_a4r_impl<true>(z, values, scales, row_scale, m);
}
