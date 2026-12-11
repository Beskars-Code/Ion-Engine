#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

struct Nvfp4Projection {
    const uint8_t* weights;
    const uint8_t* scales;
    __nv_bfloat16* out;
    float tensor_scale;
    float tensor_scale_hi;
    unsigned outputs;
    unsigned planes;
};

static_assert(sizeof(Nvfp4Projection) == 40);
