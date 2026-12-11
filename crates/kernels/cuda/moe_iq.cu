// GGML importance-quantized expert blocks. Dequantization equations are
// adapted from ggml-org/llama.cpp, ggml/src/ggml-quants.c at
// d2640767401fd480bd939b18209b460b57a648a4. See iq_codebooks.cuh for MIT notice.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "iq_codebooks.cuh"

namespace ion_iq {
using bf16 = __nv_bfloat16;

enum Format : uint32_t {
    RUNTIME_FORMAT = 0, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19,
    IQ3_S = 21, IQ2_S = 22, IQ1_M = 29
};

__device__ __forceinline__ unsigned block_bytes(uint32_t format) {
    switch (format) {
        case IQ2_XXS: return 66;
        case IQ2_XS: return 74;
        case IQ3_XXS: return 98;
        case IQ1_S: return 50;
        case IQ3_S: return 110;
        case IQ2_S: return 82;
        case IQ1_M: return 56;
        default: return 0;
    }
}

__device__ __forceinline__ uint16_t word(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// All blocks are 2-byte aligned. The auxiliary word can cross a 4-byte boundary.
__device__ __forceinline__ uint32_t word_pair(const uint8_t* p) {
    return word(p) | (uint32_t(word(p + 2)) << 16);
}

__device__ __forceinline__ uint64_t join(uint32_t lo, uint32_t hi) {
    return uint64_t(lo) | (uint64_t(hi) << 32);
}

__device__ __forceinline__ unsigned parity_signs(unsigned index) {
    return index | ((__popc(index) & 1u) << 7);
}

// A warp decodes 256 weights; each lane owns eight consecutive values.
// GGML stores separate 32-value sub-block scales, codebook indices and signs.
struct IqGroup {
    uint64_t grid;
    unsigned signs;
    float bias;
    float scale;
};

__device__ __forceinline__ IqGroup decode_group(uint32_t format, const uint8_t* block, unsigned lane) {
    const unsigned group = lane / 4, part = lane % 4;
    unsigned signs = 0;
    uint64_t grid = 0;
    float bias = 0, scale;
    if (format == IQ1_M) {
        const uint8_t* scales = block + 48;
        const uint16_t scale_bits = (word(scales) >> 12) | ((word(scales + 2) >> 8) & 0xf0)
            | ((word(scales + 4) >> 4) & 0xf00) | (word(scales + 6) & 0xf000);
        const unsigned hi = block[32 + lane / 2] >> (4 * (lane % 2));
        grid = iq1s_grid[block[lane] | ((hi & 7) << 8)];
        bias = hi & 8 ? -0.125f : 0.125f;
        const unsigned mult = (word(scales + 2 * (group / 2)) >> (6 * (group % 2) + 3 * (part / 2))) & 7;
        scale = __half2float(__ushort_as_half(scale_bits)) * float(2 * mult + 1);
    } else {
        const uint8_t* qs = block + 2;
        const float d = __half2float(__ushort_as_half(word(block)));
        switch (format) {
            case IQ1_S: {
                const unsigned hi = word(qs + 32 + 2 * group);
                grid = iq1s_grid[qs[lane] | (((hi >> (3 * part)) & 7) << 8)];
                bias = hi & 0x8000 ? -0.125f : 0.125f;
                scale = d * float(2 * ((hi >> 12) & 7) + 1);
                break;
            }
            case IQ2_XXS: {
                const uint8_t* sub = qs + 8 * group;
                const uint32_t aux = word_pair(sub + 4);
                grid = iq2xxs_grid[sub[part]];
                signs = parity_signs((aux >> (7 * part)) & 127);
                scale = d * (0.5f + float(aux >> 28)) * 0.25f;
                break;
            }
            case IQ2_XS: {
                const uint16_t bits = word(qs + 2 * lane);
                grid = iq2xs_grid[bits & 511];
                signs = parity_signs(bits >> 9);
                scale = d * (0.5f + float((qs[64 + group] >> (4 * (part / 2))) & 15)) * 0.25f;
                break;
            }
            case IQ2_S: {
                const unsigned hi = (qs[64 + group] >> (2 * part)) & 3;
                grid = iq2s_grid[qs[lane] | (hi << 8)];
                signs = qs[32 + lane];
                scale = d * (0.5f + float((qs[72 + group] >> (4 * (part / 2))) & 15)) * 0.25f;
                break;
            }
            case IQ3_XXS: {
                const uint32_t aux = word_pair(qs + 64 + 4 * group);
                grid = join(iq3xxs_grid[qs[2 * lane]], iq3xxs_grid[qs[2 * lane + 1]]);
                signs = parity_signs((aux >> (7 * part)) & 127);
                scale = d * (0.5f + float(aux >> 28)) * 0.5f;
                break;
            }
            case IQ3_S: {
                const unsigned hi = qs[64 + group] >> (2 * part);
                grid = join(iq3s_grid[qs[2 * lane] | ((hi & 1) << 8)],
                            iq3s_grid[qs[2 * lane + 1] | ((hi & 2) << 7)]);
                signs = qs[72 + lane];
                const unsigned mult = (qs[104 + group / 2] >> (4 * (group % 2))) & 15;
                scale = d * float(2 * mult + 1);
                break;
            }
            default: return {};
        }
    }
    return {grid, signs, bias, scale};
}

__device__ __forceinline__ void expand_group(IqGroup group, float weights[8]) {
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const float value = float(static_cast<int8_t>(group.grid >> (8 * j))) + group.bias;
        weights[j] = (group.signs & (1u << j)) ? -group.scale * value : group.scale * value;
    }
}

template <unsigned Batch>
__device__ __forceinline__ void project_row(
    const uint8_t* expert, unsigned row, uint32_t format, unsigned k,
    const bf16* const (&x)[Batch], unsigned count, float (&values)[Batch]
) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned blocks = k / 256, bytes = block_bytes(format);
    const uint8_t* base = expert + size_t(row) * blocks * bytes;
    #pragma unroll
    for (unsigned m = 0; m < Batch; ++m) values[m] = 0;
    for (unsigned b = 0; b < blocks; ++b) {
        float w[8];
        expand_group(decode_group(format, base + b * bytes, lane), w);
        #pragma unroll
        for (unsigned m = 0; m < Batch; ++m) {
            if (m >= count) break;
            const uint4 packed = reinterpret_cast<const uint4*>(x[m])[32 * b + lane];
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float2 pair = __bfloat1622float2(pairs[j]);
                values[m] = fmaf(w[2 * j], pair.x, values[m]);
                values[m] = fmaf(w[2 * j + 1], pair.y, values[m]);
            }
        }
    }
    #pragma unroll
    for (unsigned m = 0; m < Batch; ++m) {
        if (m >= count) break;
        for (unsigned stride = 16; stride; stride >>= 1)
            values[m] += __shfl_down_sync(0xffffffffu, values[m], stride);
    }
}

template <unsigned Batch>
__device__ __forceinline__ void gate_up(
    const uint8_t* expert, const bf16* x, const unsigned (&routes)[Batch], unsigned count,
    bf16* activations, unsigned row, unsigned topk, unsigned hidden, unsigned inter, unsigned format
) {
    const bf16* inputs[Batch];
    #pragma unroll
    for (unsigned m = 0; m < Batch; ++m) {
        if (m >= count) break;
        inputs[m] = x + size_t(routes[m] / topk) * hidden;
    }
    float gate[Batch], up[Batch];
    const unsigned gate_format = format & 0xffu, up_format = format >> 8;
    project_row(expert, row, gate_format, hidden, inputs, count, gate);
    if (up_format) {
        const size_t gate_bytes = size_t(inter) * (hidden / 256) * block_bytes(gate_format);
        project_row(expert + gate_bytes, row, up_format, hidden, inputs, count, up);
    } else {
        project_row(expert, inter + row, gate_format, hidden, inputs, count, up);
    }
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (unsigned m = 0; m < Batch; ++m) {
            if (m >= count) break;
            const float g = __bfloat162float(__float2bfloat16(gate[m]));
            const float u = __bfloat162float(__float2bfloat16(up[m]));
            activations[size_t(routes[m]) * inter + row] = __float2bfloat16((g / (1.f + expf(-g))) * u);
        }
    }
}

__device__ __forceinline__ unsigned output_row() {
    return blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
}
} // namespace ion_iq

// These entry points share the existing grouped and tiled launch ABI. The
// block carries all quantization metadata, so external scale tables are unused.
using namespace ion_iq;

extern "C" __global__ void ion_moe_grouped_gate_up_swiglu_quant(
    const uint8_t* const* experts, const void*, const void*, const void*,
    const bf16* x, const unsigned* ids, bf16* activations, unsigned tokens,
    unsigned topk, unsigned hidden, unsigned inter, unsigned format
) {
    const unsigned row = output_row();
    if (row >= inter || blockIdx.z >= tokens) return;
    const unsigned routes[1] = {blockIdx.z * topk + blockIdx.y};
    const unsigned expert = ids[routes[0]];
    if (expert == 0xFFFFFFFFu) {
        if (threadIdx.x % 32 == 0) activations[size_t(routes[0]) * inter + row] =
            __float2bfloat16(0.0f);
        return;
    }
    gate_up(experts[expert], x, routes, 1, activations, row, topk, hidden, inter, format);
}

extern "C" __global__ void ion_moe_grouped_down_accum_quant(
    const uint8_t* const* experts, const void*, const void*, const void*,
    const bf16* activations, const unsigned* ids, const float* weights,
    const bf16* shared, const bf16* shared_gate, bf16* out, unsigned tokens,
    unsigned topk, unsigned hidden, unsigned inter, unsigned has_shared, unsigned format
) {
    const unsigned row = output_row(), token = blockIdx.y;
    if (row >= hidden || token >= tokens) return;
    float sum = 0;
    for (unsigned rank = 0; rank < topk; ++rank) {
        const unsigned route = token * topk + rank;
        const unsigned expert = ids[route];
        if (expert == 0xFFFFFFFFu) continue;
        const bf16* input[1] = {activations + size_t(route) * inter};
        float dot[1];
        project_row(experts[expert], row, format, inter, input, 1, dot);
        if (threadIdx.x % 32 == 0)
            sum = fmaf(weights[route], __bfloat162float(__float2bfloat16(dot[0])), sum);
    }
    if (threadIdx.x % 32 == 0) {
        const size_t idx = size_t(token) * hidden + row;
        if (has_shared)
            sum = fmaf(1.f / (1.f + expf(-__bfloat162float(shared_gate[token]))),
                       __bfloat162float(shared[idx]), sum);
        out[idx] = __float2bfloat16(sum);
    }
}

extern "C" __global__ void ion_moe_tiled_gate_up_swiglu_quant(
    const uint8_t* const* experts, const void*, const void*, const void*,
    const bf16* x, const unsigned* sorted, const unsigned* expert_ids,
    const unsigned* starts, const unsigned* lengths, const unsigned* tile_count,
    bf16* activations, unsigned topk, unsigned hidden, unsigned inter, unsigned format
) {
    const unsigned tile = blockIdx.y, row = output_row();
    if (tile >= *tile_count || row >= inter) return;
    unsigned routes[8];
    const unsigned count = lengths[tile];
    #pragma unroll
    for (unsigned m = 0; m < 8; ++m) {
        if (m >= count) break;
        routes[m] = sorted[starts[tile] + m];
    }
    gate_up(experts[expert_ids[tile]], x, routes, count, activations, row, topk, hidden, inter, format);
}

extern "C" __global__ void ion_moe_tiled_down_accum_quant(
    const uint8_t* const* experts, const void*, const void*, const void*,
    const bf16* activations, const float* weights, const unsigned* sorted, const unsigned* expert_ids,
    const unsigned* starts, const unsigned* lengths, const unsigned* tile_count,
    float* accum, unsigned topk, unsigned hidden, unsigned inter, unsigned format
) {
    const unsigned tile = blockIdx.y, row = output_row();
    if (tile >= *tile_count || row >= hidden) return;
    const unsigned count = lengths[tile];
    const bf16* inputs[8];
    unsigned routes[8];
    #pragma unroll
    for (unsigned m = 0; m < 8; ++m) {
        if (m >= count) break;
        routes[m] = sorted[starts[tile] + m];
        inputs[m] = activations + size_t(routes[m]) * inter;
    }
    float dots[8];
    project_row(experts[expert_ids[tile]], row, format, inter, inputs, count, dots);
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (unsigned m = 0; m < 8; ++m) {
            if (m >= count) break;
            const unsigned route = routes[m];
            const float weighted = weights[route] * __bfloat162float(__float2bfloat16(dots[m]));
            atomicAdd(accum + size_t(route / topk) * hidden + row, weighted);
        }
    }
}

namespace ion_iq {
// The short Q8 path uses the same integer-dot decomposition as qwen4_fast
// csrc/ggml_iq_common.cuh (Apache-2.0, revision 19858204b4f018a0c97e6d4078afcffe730aa13a).
// Ion stores FP32 activation scales alongside 32 signed Q8 codes.
struct Q8Group {
    float scale;
    int8_t quants[32];
};
static_assert(sizeof(Q8Group) == 36);

extern "C" __global__ void ion_iq_pack_q8(const bf16* x, Q8Group* packed, unsigned groups) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= groups) return;
    const float value = __bfloat162float(x[group * 32 + lane]);
    float maximum = fabsf(value);
    #pragma unroll
    for (unsigned stride = 16; stride; stride >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, stride));
    const float scale = maximum / 127.f;
    const int code = maximum == 0.f ? 0 : __float2int_rn(value / scale);
    packed[group].quants[lane] = static_cast<int8_t>(max(-127, min(127, code)));
    if (lane == 0) packed[group].scale = scale;
}

__device__ __forceinline__ int signed_four(uint32_t bits, unsigned signs) {
    const uint32_t ones = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t mask = ones * 255u;
    return static_cast<int>(__vsub4(bits ^ mask, mask));
}

// At eight tokens and eight experts per token, reuse one route's Q8 inputs
// across four adjacent IQ3_S down rows. Each row retains its own FP32 sum
// and the same ordered 32-lane reduction as short_projection.
extern "C" __global__ void ion_iq3s_q8_down_four_rows(
    const uint8_t* const* experts, const Q8Group* x, const unsigned* ids,
    bf16* out, unsigned, unsigned, unsigned
) {
    constexpr unsigned K = 512, Out = 2048, Rows = 4;
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = output_row() * Rows;
    const unsigned route = blockIdx.y;
    const unsigned expert_id = ids[route];
    if (expert_id == 0xFFFFFFFFu) return;
    const uint8_t* expert = experts[expert_id];
    float sums[Rows] = {};
    #pragma unroll
    for (unsigned b = 0; b < K / 256; ++b) {
        const Q8Group& a = x[route * (K / 32) + b * 8 + lane / 4];
        const int* codes = reinterpret_cast<const int*>(a.quants) + (lane % 4) * 2;
        const int q0 = codes[0], q1 = codes[1];
        #pragma unroll
        for (unsigned i = 0; i < Rows; ++i) {
            const unsigned block = (row + i) * (K / 256) + b;
            const auto g = decode_group(IQ3_S, expert + block * block_bytes(IQ3_S), lane);
            const int w0 = signed_four(uint32_t(g.grid), g.signs);
            const int w1 = signed_four(uint32_t(g.grid >> 32), g.signs >> 4);
            const float dot = float(__dp4a(w1, q1, __dp4a(w0, q0, 0)));
            sums[i] = fmaf(g.scale * a.scale, dot, sums[i]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < Rows; ++i) {
        float v = sums[i];
        #pragma unroll
        for (unsigned stride = 16; stride; stride >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, stride);
        if (lane == 0) out[route * Out + row + i] = __float2bfloat16(v);
    }
}

__device__ __forceinline__ unsigned pop_route(unsigned& lo, unsigned& hi) {
    if (lo) {
        const unsigned route = __ffs(lo) - 1;
        lo &= lo - 1;
        return route;
    }
    const unsigned route = 32 + __ffs(hi) - 1;
    hi &= hi - 1;
    return route;
}

// One warp owns an output row. Decode each packed group once and use it for
// every route to the expert. Switching GGML type outside both hot loops keeps
// block strides and format-specific decode math compile-time constants.
template <Format Gate, bool GateUp, bool Q8, Format Up = Gate>
__device__ __forceinline__ void short_projection(
    const uint8_t* const* experts, const void* x, const unsigned* ids, bf16* out,
    unsigned routes, unsigned topk, unsigned formats = 0
) {
    constexpr unsigned K = GateUp ? 2048 : 512;
    constexpr unsigned Out = GateUp ? 512 : 2048;
    const unsigned lane = threadIdx.x % 32, row = output_row();
    const unsigned first = blockIdx.y, expert = ids[first];
    if (expert == 0xFFFFFFFFu) {
        if constexpr (GateUp) {
            if (lane == 0) out[first * Out + row] = __float2bfloat16(0.0f);
        }
        return;
    }
    const unsigned low = __ballot_sync(0xffffffffu, lane < routes && ids[lane] == expert);
    const unsigned high = __ballot_sync(0xffffffffu, lane + 32 < routes && ids[lane + 32] == expert);
    if (first != (low ? __ffs(low) - 1 : 32 + __ffs(high) - 1)) return;
    const unsigned gate_format = Gate == RUNTIME_FORMAT ? formats & 0xffu : Gate;
    const unsigned up_format = Up == RUNTIME_FORMAT ? formats >> 8 : Up;
    const unsigned gate_stride = block_bytes(gate_format), up_stride = block_bytes(up_format);
    const uint8_t* data = experts[expert] + row * (K / 256) * gate_stride;
    [[maybe_unused]] const uint8_t* up_data =
        experts[expert] + (Out * gate_stride + row * up_stride) * (K / 256);
    float sums[8] = {};
    [[maybe_unused]] float ups[8] = {};
    for (unsigned b = 0; b < K / 256; ++b) {
        const auto g = decode_group(gate_format, data + b * gate_stride, lane);
        [[maybe_unused]] IqGroup u;
        if constexpr (GateUp) u = decode_group(up_format, up_data + b * up_stride, lane);
        [[maybe_unused]] float wf[8], wu[8];
        [[maybe_unused]] int g0, g1, u0, u1;
        if constexpr (Q8) {
            g0 = signed_four(uint32_t(g.grid), g.signs);
            g1 = signed_four(uint32_t(g.grid >> 32), g.signs >> 4);
            if constexpr (GateUp) {
                u0 = signed_four(uint32_t(u.grid), u.signs);
                u1 = signed_four(uint32_t(u.grid >> 32), u.signs >> 4);
            }
        } else {
            expand_group(g, wf);
            if constexpr (GateUp) expand_group(u, wu);
        }
        unsigned lo = low, hi = high;
        #pragma unroll
        for (unsigned m = 0; m < 8; ++m) {
            if (!(lo || hi)) break;
            const unsigned route = pop_route(lo, hi);
            const unsigned token = GateUp ? route / topk : route;
            if constexpr (Q8) {
                const Q8Group& a = static_cast<const Q8Group*>(x)[token * (K / 32) + b * 8 + lane / 4];
                const int* q = reinterpret_cast<const int*>(a.quants) + (lane % 4) * 2;
                const int q0 = q[0], q1 = q[1];
                float dp = float(__dp4a(g1, q1, __dp4a(g0, q0, 0)));
                [[maybe_unused]] float up;
                if constexpr (GateUp) up = float(__dp4a(u1, q1, __dp4a(u0, q0, 0)));
                if constexpr (Gate == IQ1_M || Gate == IQ1_S || Gate == RUNTIME_FORMAT ||
                              (GateUp && (Up == IQ1_M || Up == IQ1_S || Up == RUNTIME_FORMAT))) {
                    const float sum = float(__dp4a(0x01010101, q1, __dp4a(0x01010101, q0, 0)));
                    dp += g.bias * sum;
                    if constexpr (GateUp) up += u.bias * sum;
                }
                sums[m] = fmaf(g.scale * a.scale, dp, sums[m]);
                if constexpr (GateUp) ups[m] = fmaf(u.scale * a.scale, up, ups[m]);
            } else {
                const uint4 packed = static_cast<const uint4*>(x)[token * (K / 8) + b * 32 + lane];
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float2 a = __bfloat1622float2(pairs[j]);
                    sums[m] = fmaf(wf[2*j], a.x, sums[m]);
                    sums[m] = fmaf(wf[2*j+1], a.y, sums[m]);
                    if constexpr (GateUp) {
                        ups[m] = fmaf(wu[2*j], a.x, ups[m]);
                        ups[m] = fmaf(wu[2*j+1], a.y, ups[m]);
                    }
                }
            }
        }
    }
    unsigned lo = low, hi = high;
    #pragma unroll
    for (unsigned m = 0; m < 8; ++m) {
        if (!(lo || hi)) break;
        const unsigned route = pop_route(lo, hi);
        #pragma unroll
        for (unsigned s = 16; s; s >>= 1) {
            sums[m] += __shfl_down_sync(0xffffffffu, sums[m], s);
            if constexpr (GateUp) ups[m] += __shfl_down_sync(0xffffffffu, ups[m], s);
        }
        if (lane == 0) {
            auto value = __float2bfloat16(sums[m]);
            if constexpr (GateUp) {
                const float g = __bfloat162float(value);
                const float up = __bfloat162float(__float2bfloat16(ups[m]));
                value = __float2bfloat16((g / (1.f + expf(-g))) * up);
            }
            out[route * Out + row] = value;
        }
    }
}

template<bool GateUp, bool Q8>
__device__ __forceinline__ void dispatch_short(
    const uint8_t* const* experts, const void* x, const unsigned* ids, bf16* out,
    unsigned routes, unsigned topk, unsigned format
) {
    #define ION_IQ_PROJECTION(F) case F: short_projection<F, GateUp, Q8>(experts, x, ids, out, routes, topk); break
    switch (format) {
        ION_IQ_PROJECTION(IQ2_XXS);
        ION_IQ_PROJECTION(IQ2_XS);
        ION_IQ_PROJECTION(IQ2_S);
        ION_IQ_PROJECTION(IQ3_XXS);
        ION_IQ_PROJECTION(IQ1_S);
        ION_IQ_PROJECTION(IQ3_S);
        ION_IQ_PROJECTION(IQ1_M);
    }
    #undef ION_IQ_PROJECTION
}
} // namespace ion_iq

#define ION_IQ_ENTRY(name, gate_up, q8) \
extern "C" __global__ void name(const uint8_t* const* experts, const void* x, const unsigned* ids, \
                                bf16* out, unsigned routes, unsigned topk, unsigned format) { \
    dispatch_short<gate_up, q8>(experts, x, ids, out, routes, topk, format); \
}
ION_IQ_ENTRY(ion_iq_exact_gate_up, true, false)
ION_IQ_ENTRY(ion_iq_exact_down, false, false)
ION_IQ_ENTRY(ion_iq_q8_gate_up, true, true)
ION_IQ_ENTRY(ion_iq_q8_down, false, true)
#undef ION_IQ_ENTRY

extern "C" __global__ void ion_iq_exact_gate_up_mixed(
    const uint8_t* const* experts, const void* x, const unsigned* ids,
    bf16* out, unsigned routes, unsigned topk, unsigned formats
) {
    short_projection<RUNTIME_FORMAT, true, false>(experts, x, ids, out, routes, topk, formats);
}

extern "C" __global__ void ion_iq_q8_gate_up_mixed(
    const uint8_t* const* experts, const void* x, const unsigned* ids,
    bf16* out, unsigned routes, unsigned topk, unsigned formats
) {
    short_projection<RUNTIME_FORMAT, true, true>(experts, x, ids, out, routes, topk, formats);
}
