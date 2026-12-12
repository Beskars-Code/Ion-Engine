#include "pack_a4.cuh"
#include "w3_tiles.cuh"

struct Fp4WeightFragment {
    unsigned a, b, c, d, scale;
};

struct W3Bank {
    const unsigned* w3;
    const unsigned char* sc3;
    const unsigned* w2;
    const unsigned char* sc2;
    unsigned split;

    __device__ W3Bank(const unsigned* data, unsigned split)
        : w3(data), sc3(reinterpret_cast<const unsigned char*>(data + split * 12288u)),
          w2(data + split * 12800u),
          sc2(reinterpret_cast<const unsigned char*>(w2 + (8u - split) * 8192u)), split(split) {}

    template <bool Gate>
    __device__ __forceinline__ Fp4WeightFragment load(unsigned tile, unsigned chunk, unsigned lane) const {
        const unsigned group = lane / 4, part = lane % 4;
        const bool use_w3 = Gate ? tile < split * 4 : chunk < split;
        Fp4WeightFragment result;
        if (use_w3) {
            const unsigned idx = Gate ? tile * 32 + chunk : tile * split + chunk;
            load_w3v2_tile(w3, sc3, idx, lane, group, part,
                           result.a, result.b, result.c, result.d, result.scale);
        } else {
            const unsigned idx = Gate ? (tile - split * 4) * 32 + chunk
                                      : tile * (8 - split) + chunk - split;
            load_w2_tile(w2, sc2, idx, lane, group, part,
                         result.a, result.b, result.c, result.d, result.scale);
        }
        return result;
    }
};

struct W3Routes {
    const unsigned* routes;
    unsigned expert;
    unsigned len;

    __device__ __forceinline__ unsigned operator[](unsigned slot) const {
        return slot < len ? routes[slot] : 0xffffffffu;
    }
};

struct PackedInputs {
    const unsigned* values;
    const unsigned* scales;
    const float* row_scales;
    unsigned rows;

    template <unsigned Width>
    __device__ __forceinline__ uint3 load(unsigned row, unsigned chunk, unsigned part, unsigned pass) const {
        if (row == 0xffffffffu) return make_uint3(0, 0, 0);
        const size_t r = static_cast<size_t>(pass) * rows + row;
        const unsigned* x = values + r * (Width / 8) + chunk * 8 + part;
        const unsigned s = part == 0 ? scales[r * (Width / 64) + chunk] : 0;
        return make_uint3(x[0], x[4], s);
    }
};

static __device__ __forceinline__ void accumulate(
    float (&sum)[4], const Fp4WeightFragment& w, uint3 x
) {
    dot(sum, w.a, w.b, w.c, w.d, x.x, x.y, w.scale, x.z);
}

#define W3_PREFILL_ARGS \
    const unsigned long long* data, const unsigned char* splits, const float* bank_scales, \
    const unsigned* values, const unsigned* scales, const float* row_scales, \
    const unsigned* sorted_routes, const unsigned* experts, const unsigned* starts, \
    const unsigned* lengths, const unsigned* count, const float* weights

extern "C" __global__ void ion_w3_prefill_gate(
    W3_PREFILL_ARGS, __nv_bfloat16* activated, unsigned tokens
) {
    const unsigned tile = blockIdx.y;
    if (tile >= *count) return;

    const W3Routes routes{sorted_routes + starts[tile], experts[tile], lengths[tile]};
    const unsigned expert = routes.expert;
    const unsigned gate_split = splits[2 * expert];
    const auto* record = reinterpret_cast<const unsigned*>(data[expert]);
    const W3Bank gate(record, gate_split);
    const W3Bank up(record + 69632u + gate_split * 4096u, splits[2 * expert + 1]);
    const PackedInputs input{values, scales, row_scales, tokens};
    const unsigned tile_n = blockIdx.x;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned group = lane / 4, part = lane % 4;
    unsigned source[2];
#pragma unroll
    for (unsigned g = 0; g < 2; ++g) {
        const unsigned route = routes[8 * g + group];
        source[g] = route == 0xffffffffu ? route : route / 8;
    }

    float gate_sum[2][4] = {}, up_sum[2][4] = {};
    for (unsigned chunk = warp; chunk < 32; chunk += 4) {
        const auto wg = gate.load<true>(tile_n, chunk, lane);
        const auto wu = up.load<true>(tile_n, chunk, lane);
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
            if (g == 0 || routes.len > 8) {
#pragma unroll
                for (unsigned pass = 0; pass < 2; ++pass) {
                    const uint3 x = input.load<2048>(source[g], chunk, part, pass);
                    accumulate(gate_sum[g], wg, x);
                    accumulate(up_sum[g], wu, x);
                }
            }
        }
    }

    __shared__ float partial[3][2][2][4][32];
    if (warp != 0) {
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                partial[warp - 1][0][g][i][lane] = gate_sum[g][i];
                partial[warp - 1][1][g][i][lane] = up_sum[g][i];
            }
        }
    }
    __syncthreads();
    if (warp != 0) return;

#pragma unroll
    for (unsigned g = 0; g < 2; ++g) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned route = routes[8 * g + 2 * part + i % 2];
            if (route != 0xffffffffu) {
#pragma unroll
                for (unsigned s = 0; s < 3; ++s) {
                    gate_sum[g][i] += partial[s][0][g][i][lane];
                    up_sum[g][i] += partial[s][1][g][i][lane];
                }
                const float scale = input.row_scales[route / 8];
                const float a = __bfloat162float(__float2bfloat16_rn(gate_sum[g][i] * (scale * bank_scales[2 * expert])));
                const float b = __bfloat162float(__float2bfloat16_rn(up_sum[g][i] * (scale * bank_scales[2 * expert + 1])));
                const unsigned n = tile_n * 16 + group + (i / 2) * 8;
                activated[route * 512 + n] = __float2bfloat16_rn((a / (1.0f + expf(-a))) * b);
            }
        }
    }
}

extern "C" __global__ void ion_w3_prefill_pack_down(
    const __nv_bfloat162* activated, const float* weights, unsigned* values,
    unsigned char* scales, float* row_scales, unsigned routes
) {
    __shared__ float warp_max[8];
    const unsigned route = blockIdx.x, t = threadIdx.x, lane = t % 32;
    if (weights[route] == 0.0f) return;
    float2 x = __bfloat1622float2(activated[route * 256 + t]);
    ion_hadamard_64_warp(x, lane);
    pack_a4r_512(x, values, scales, row_scales, routes, route, t, lane, t / 32, warp_max);
}

extern "C" __global__ void ion_w3_prefill_down(
    W3_PREFILL_ARGS, __nv_bfloat16* down_rows, unsigned tokens
) {
    const unsigned tile = blockIdx.y;
    if (tile >= *count) return;

    const W3Routes routes{sorted_routes + starts[tile], experts[tile], lengths[tile]};
    const W3Bank bank(reinterpret_cast<const unsigned*>(data[routes.expert]), splits[routes.expert]);
    const PackedInputs input{values, scales, row_scales, 8 * tokens};
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned group = lane / 4, part = lane % 4;
    const unsigned tile_n = 4 * blockIdx.x + warp;
    unsigned source[2];
#pragma unroll
    for (unsigned g = 0; g < 2; ++g) {
        const unsigned route = routes[8 * g + group];
        source[g] = route != 0xffffffffu && weights[route] != 0.0f ? route : 0xffffffffu;
    }

    float sum[2][4] = {};
#pragma unroll
    for (unsigned s = 0; s < 4; ++s) {
        float partial[2][4] = {};
#pragma unroll
        for (unsigned j = s; j < 8; j += 4) {
            const auto w = bank.load<false>(tile_n, j, lane);
#pragma unroll
            for (unsigned g = 0; g < 2; ++g) {
                if (g == 0 || routes.len > 8) {
#pragma unroll
                    for (unsigned pass = 0; pass < 2; ++pass) {
                        accumulate(partial[g], w, input.load<512>(source[g], j, part, pass));
                    }
                }
            }
        }
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) sum[g][i] += partial[g][i];
        }
    }

#pragma unroll
    for (unsigned g = 0; g < 2; ++g) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned route = routes[8 * g + 2 * part + i % 2];
            if (route != 0xffffffffu && weights[route] != 0.0f) {
                const unsigned n = tile_n * 16 + group + (i / 2) * 8;
                const float f = row_scales[route] * bank_scales[routes.expert];
                down_rows[route * 2048 + n] = __float2bfloat16_rn(sum[g][i] * f);
            }
        }
    }
}
