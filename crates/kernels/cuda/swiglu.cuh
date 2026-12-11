#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ void swiglu_element(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    uint32_t tokens, uint32_t inter, uint32_t idx
) {
    if (idx >= tokens * inter) return;
    const uint32_t t = idx / inter;
    const uint32_t i = idx % inter;
    const uint64_t row = static_cast<uint64_t>(t) * (2 * inter);
    const float g = __bfloat162float(gate_up[row + i]);
    const float u = __bfloat162float(gate_up[row + inter + i]);
    out[idx] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}
