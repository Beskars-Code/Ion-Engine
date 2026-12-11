#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

__device__ __forceinline__ float qsa_fp8_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint32_t map_kv_slot(const uint32_t* block_table, uint32_t pos) {
    return block_table ? ((block_table[pos >> 6] << 6) | (pos & 63u)) : pos;
}

__device__ __forceinline__ float2 qsa_fp8x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2),
        __NV_E4M3
    );
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(qsa_fp8_to_f32(raw2 & 0xFFu), qsa_fp8_to_f32(raw2 >> 8));
#endif
}

__device__ __forceinline__ uint32_t qsa_fp8x2_to_bf162_bits(uint16_t raw2) {
    __nv_bfloat162 b2 = __float22bfloat162_rn(qsa_fp8x2_to_f32x2(raw2));
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct QsaStagedBlocks {
    const void* hot_k;
    const void* hot_v;
    const void* hot_k_scales;
    const void* hot_v_scales;
    const uint32_t* block_table;
    uint32_t hot_vram_tokens;

    __device__ uint32_t* blocks() { return reinterpret_cast<uint32_t*>(this + 1); }
    __device__ const uint32_t* blocks() const { return reinterpret_cast<const uint32_t*>(this + 1); }
};

static_assert(sizeof(QsaStagedBlocks) == 48u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qsa_mma_bf16_16x8(
    float sum[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
