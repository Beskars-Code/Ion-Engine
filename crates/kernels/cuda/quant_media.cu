// Quantized linear dequantization, format conversion, SmoothQuant/AWQ channel
// scaling, and Walsh-Hadamard convrot kernels for image, video, and VLM models.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float decode_e2m1(uint8_t nibble) {
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[nibble & 0xFu];
}

// Decode a packed byte (low nibble = even, high nibble = odd) into float2.
// Uses Blackwell hardware FP4 conversion intrinsics on `sm_120a`/`sm_121a`,
// with portable LUT fallback on non-`a` targets in the same fatbin.
__device__ __forceinline__ float2 fp4x2_to_float2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed),
        __NV_E2M1
    );
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    return __half22float2(hh);
#else
    return make_float2(decode_e2m1(packed & 0xFu), decode_e2m1(packed >> 4));
#endif
}

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

// Dequantizes `rows` rows starting at `row_offset` of an FP8 E4M3 matrix into
// BF16 (`out[r, c] = fp8(w[row_offset + r, c]) * scale`).
// Processes 4 elements per thread using coalesced 32-bit loads / 64-bit stores when aligned.
extern "C" __global__ void ion_fp8_tensorwise_dequant_rows_bf16(
    const uint8_t* __restrict__ w,
    float scale,
    __nv_bfloat16* __restrict__ out,
    uint32_t row_offset,
    uint32_t rows,
    uint32_t cols
) {
    uint64_t total = static_cast<uint64_t>(rows) * cols;
    const uint8_t* src_base = w + static_cast<uint64_t>(row_offset) * cols;
    bool vec4 = ((cols & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src_base) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    if (vec4) {
        uint64_t vec_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (vec_idx >= (total >> 2)) return;
        uint32_t packed = reinterpret_cast<const uint32_t*>(src_base)[vec_idx];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(
            decode_fp8_e4m3(packed & 0xFFu) * scale,
            decode_fp8_e4m3((packed >> 8) & 0xFFu) * scale
        );
        __nv_bfloat162 b1 = __floats2bfloat162_rn(
            decode_fp8_e4m3((packed >> 16) & 0xFFu) * scale,
            decode_fp8_e4m3((packed >> 24) & 0xFFu) * scale
        );
        uint2 dst;
        dst.x = *reinterpret_cast<uint32_t*>(&b0);
        dst.y = *reinterpret_cast<uint32_t*>(&b1);
        reinterpret_cast<uint2*>(out)[vec_idx] = dst;
        return;
    }
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = __float2bfloat16(decode_fp8_e4m3(src_base[idx]) * scale);
}

// Dequantizes `rows` rows starting at `row_offset` of an INT8 per-channel matrix
// (`w[out, in]` I8, `scales[out]` F32) into BF16 (4 elements/thread when row-aligned).
extern "C" __global__ void ion_int8_channelwise_dequant_rows_bf16(
    const int8_t* __restrict__ w,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    uint32_t row_offset,
    uint32_t rows,
    uint32_t cols
) {
    uint64_t total = static_cast<uint64_t>(rows) * cols;
    const int8_t* src_base = w + static_cast<uint64_t>(row_offset) * cols;
    bool vec4 = ((cols & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src_base) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    if (vec4) {
        uint64_t vec_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (vec_idx >= (total >> 2)) return;
        uint32_t vec_cols = cols >> 2;
        uint32_t r = static_cast<uint32_t>(vec_idx / vec_cols);
        float s = scales[row_offset + r];
        uint32_t packed = reinterpret_cast<const uint32_t*>(src_base)[vec_idx];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(
            static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * s,
            static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * s
        );
        __nv_bfloat162 b1 = __floats2bfloat162_rn(
            static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * s,
            static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) * s
        );
        uint2 dst;
        dst.x = *reinterpret_cast<uint32_t*>(&b0);
        dst.y = *reinterpret_cast<uint32_t*>(&b1);
        reinterpret_cast<uint2*>(out)[vec_idx] = dst;
        return;
    }
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t r = static_cast<uint32_t>(idx / cols);
    float s = scales[row_offset + r];
    out[idx] = __float2bfloat16(static_cast<float>(src_base[idx]) * s);
}

// Dequantizes `rows` rows starting at `row_offset` of a packed NVFP4 matrix
// (`w[out, in/2]` U8, `scales[out, in/16]` FP8 E4M3) into BF16.
// One thread decodes one full 16-element NVFP4 block (1 scale load, 64-bit weight load,
// two 128-bit BF16 stores). When `nibble_swap != 0`, swaps high/low nibbles in-register
// for ComfyUI NVFP4-AWQ layout without any CPU preprocessing.
extern "C" __global__ void ion_nvfp4_dequant_rows_bf16(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    float tensor_scale,
    __nv_bfloat16* __restrict__ out,
    uint32_t row_offset,
    uint32_t rows,
    uint32_t cols,
    uint32_t nibble_swap
) {
    uint32_t blocks_per_row = cols >> 4;
    uint64_t blk_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total_blocks = static_cast<uint64_t>(rows) * blocks_per_row;
    if (blk_idx >= total_blocks) return;

    uint32_t local_r = static_cast<uint32_t>(blk_idx / blocks_per_row);
    uint32_t blk_c = static_cast<uint32_t>(blk_idx % blocks_per_row);
    uint32_t global_r = row_offset + local_r;

    uint8_t s_bits = scales[static_cast<uint64_t>(global_r) * blocks_per_row + blk_c];
    float s = decode_fp8_e4m3(s_bits) * tensor_scale;

    const uint8_t* w_ptr = w + (static_cast<uint64_t>(global_r) * blocks_per_row + blk_c) * 8u;
    uint2 packed = *reinterpret_cast<const uint2*>(w_ptr);
    uint32_t lo_w = packed.x;
    uint32_t hi_w = packed.y;
    if (nibble_swap) {
        lo_w = ((lo_w & 0x0F0F0F0Fu) << 4) | ((lo_w >> 4) & 0x0F0F0F0Fu);
        hi_w = ((hi_w & 0x0F0F0F0Fu) << 4) | ((hi_w >> 4) & 0x0F0F0F0Fu);
    }

    uint4 out0, out1;
    __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = fp4x2_to_float2(static_cast<uint8_t>((lo_w >> (i * 8)) & 0xFFu));
        o0[i] = __floats2bfloat162_rn(f.x * s, f.y * s);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = fp4x2_to_float2(static_cast<uint8_t>((hi_w >> (i * 8)) & 0xFFu));
        o1[i] = __floats2bfloat162_rn(f.x * s, f.y * s);
    }

    uint4* dst = reinterpret_cast<uint4*>(out + (static_cast<uint64_t>(local_r) * cols + (blk_c << 4)));
    dst[0] = out0;
    dst[1] = out1;
}

// Gathers rows from an INT8 per-row quantized embedding table into BF16.
extern "C" __global__ void ion_int8_embed_gather_bf16(
    const int8_t* table,
    const float* scales,
    const uint32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t hidden
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * hidden;
    if (idx >= total) return;
    uint32_t t = static_cast<uint32_t>(idx / hidden);
    uint32_t h = static_cast<uint32_t>(idx % hidden);
    uint32_t tid = token_ids[t];
    float s = scales[tid];
    int8_t q = table[static_cast<uint64_t>(tid) * hidden + h];
    out[idx] = __float2bfloat16(static_cast<float>(q) * s);
}

// Elementwise channel scale: `out[t, c] = x[t, c] * scale[c]` (or `/ scale[c]` if invert != 0).
extern "C" __global__ void ion_channel_scale_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* scale,
    __nv_bfloat16* out,
    uint32_t tokens,
    uint32_t cols,
    uint32_t invert
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * cols;
    if (idx >= total) return;
    uint32_t c = static_cast<uint32_t>(idx % cols);
    float xv = __bfloat162float(x[idx]);
    float sv = __bfloat162float(scale[c]);
    float yv = invert ? (xv / sv) : (xv * sv);
    out[idx] = __float2bfloat16(yv);
}

// Normalized Regular Hadamard Transform (`ConvRot`) in blocks of 256 along the
// last dim: `H_256 = (H_4 / 2)^{\otimes 4}` where
// `H_4 = [[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]]` (symmetric, self-inverse,
// matching `comfy_kitchen/tensor/int8_utils.py::_build_hadamard(256)`).
// Launch with blockDim.x = 256, grid.x = tokens * (cols / 256).
extern "C" __global__ void ion_fwht_256_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    uint32_t num_blocks
) {
    uint32_t b = blockIdx.x;
    if (b >= num_blocks) return;
    uint32_t tid = threadIdx.x;

    __shared__ float buf[256];
    uint64_t base = static_cast<uint64_t>(b) * 256;
    buf[tid] = __bfloat162float(x[base + tid]);
    __syncthreads();

    for (uint32_t stride = 1; stride < 256; stride <<= 2) {
        uint32_t d = (tid / stride) & 3u;
        uint32_t gbase = tid - d * stride;
        float v0 = buf[gbase];
        float v1 = buf[gbase + stride];
        float v2 = buf[gbase + 2u * stride];
        float v3 = buf[gbase + 3u * stride];
        float sum = v0 + v1 + v2 + v3;
        float flip = buf[gbase + (3u - d) * stride];
        __syncthreads();
        buf[tid] = sum - 2.0f * flip;
        __syncthreads();
    }

    out[base + tid] = __float2bfloat16(buf[tid] * 0.0625f);
}

// Type conversions between F32, FP16, and BF16.
extern "C" __global__ void ion_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2bfloat16(src[idx]);
}

extern "C" __global__ void ion_bf16_to_f32(const __nv_bfloat16* src, float* dst, uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __bfloat162float(src[idx]);
}

extern "C" __global__ void ion_fp16_to_bf16(const __half* src, __nv_bfloat16* dst, uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2bfloat16(__half2float(src[idx]));
}

extern "C" __global__ void ion_fp16_to_f32(const __half* src, float* dst, uint64_t n) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __half2float(src[idx]);
}

// Dynamic tensorwise BF16 absolute-maximum reduction into a pre-zeroed device float.
extern "C" __global__ void ion_bf16_amax_f32(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ amax_out,
    uint64_t n
) {
    __shared__ float warp_max[8];
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    float local_max = 0.0f;

    bool vec2 = ((n & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u);
    if (vec2) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        uint64_t n2 = n >> 1;
        for (uint64_t i = tid; i < n2; i += stride) {
            float2 v = __bfloat1622float2(x2[i]);
            local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, offset));
    }
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        warp_max[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
        }
        if (lane == 0u && val > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(amax_out), __float_as_uint(val));
        }
    }
}

// Quantizes BF16 activations into FP8 E4M3fn using device-side `amax_in`, writing
// `scale_out = max(amax / 448.0, 1e-12)` for cuBLASLt FP8 GEMM without any host sync.
extern "C" __global__ void ion_bf16_to_fp8_e4m3_tensorwise(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    const float* __restrict__ amax_in,
    float* __restrict__ scale_out,
    uint64_t n
) {
    float amax = *amax_in;
    float scale = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        *scale_out = scale;
    }

    bool vec4 = ((n & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_fp8) & 3u) == 0u);
    if (vec4) {
        uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= (n >> 2)) return;
        uint2 raw = reinterpret_cast<const uint2*>(x)[idx];
        __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
        __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        uint32_t q0 = __nv_fp8_e4m3(fminf(fmaxf(f0.x * inv_scale, -448.0f), 448.0f)).__x;
        uint32_t q1 = __nv_fp8_e4m3(fminf(fmaxf(f0.y * inv_scale, -448.0f), 448.0f)).__x;
        uint32_t q2 = __nv_fp8_e4m3(fminf(fmaxf(f1.x * inv_scale, -448.0f), 448.0f)).__x;
        uint32_t q3 = __nv_fp8_e4m3(fminf(fmaxf(f1.y * inv_scale, -448.0f), 448.0f)).__x;
        reinterpret_cast<uint32_t*>(out_fp8)[idx] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        return;
    }

    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fminf(fmaxf(__bfloat162float(x[idx]) * inv_scale, -448.0f), 448.0f);
    out_fp8[idx] = __nv_fp8_e4m3(v).__x;
}
