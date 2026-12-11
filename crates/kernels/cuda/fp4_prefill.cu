#include "pack_a4.cuh"

extern "C" __global__ void ion_fp4_prefill_pack(
    const __nv_bfloat16* x, unsigned* values, unsigned char* scales, float* row_scales,
    unsigned m, unsigned k
) {
    pack_impl<true, 2, true>(x, values, scales, row_scales, m, k);
}

extern "C" __global__ void ion_fp4_prefill_swizzle(
    const unsigned char* scales, unsigned char* tiled, unsigned rows, unsigned cols
) {
    const unsigned row = blockIdx.y;
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) {
        const size_t offset = nvfp4_scale_offset(row, col, cols);
        tiled[offset] = row < rows ? scales[static_cast<size_t>(row) * cols + col] : 0;
    }
}

extern "C" __global__ void ion_fp4_prefill_repack(
    const unsigned* values, const unsigned char* scales, unsigned* row_values,
    unsigned char* tiled_scales, unsigned k
) {
    const unsigned tile_k = blockIdx.x * 4 + threadIdx.x / 32;
    if (tile_k >= k / 32) return;
    const unsigned tile_n = blockIdx.y;
    const unsigned lane = threadIdx.x % 32;
    const unsigned part = lane % 4;
    const size_t tile = static_cast<size_t>(tile_n) * (k / 32) + tile_k;
    const unsigned* words = values + tile * (scales ? 64 : 72);
    const auto* scale_bytes = scales ? scales + tile * 32
                                    : reinterpret_cast<const unsigned char*>(words + 64);
    const uint2 packed = reinterpret_cast<const uint2*>(words)[lane];
    const unsigned lo = tile_n * 16 + lane / 4;
    const unsigned hi = lo + 8;
    const unsigned col = tile_k * 4 + part;
    row_values[static_cast<size_t>(lo) * (k / 8) + col] = packed.x;
    row_values[static_cast<size_t>(hi) * (k / 8) + col] = packed.y;
    if (part % 2 == 0) {
        const unsigned scale_col = tile_k * 2 + part / 2;
        const unsigned short pair = reinterpret_cast<const unsigned short*>(scale_bytes)[lane / 2];
        tiled_scales[nvfp4_scale_offset(lo, scale_col, k / 16)] = static_cast<unsigned char>(pair);
        tiled_scales[nvfp4_scale_offset(hi, scale_col, k / 16)] = static_cast<unsigned char>(pair >> 8);
    }
}

extern "C" __global__ void ion_fp4_prefill_epilogue(
    const float2* accum, const float* row_scales, float tensor_scale,
    __nv_bfloat162* out, unsigned n
) {
    const unsigned row = blockIdx.y;
    const unsigned col_pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_pair >= n / 2) return;
    const size_t idx = static_cast<size_t>(row) * (n / 2) + col_pair;
    const float scale = tensor_scale * row_scales[row];
    const float2 x = accum[idx];
    out[idx] = __floats2bfloat162_rn(x.x * scale, x.y * scale);
}
