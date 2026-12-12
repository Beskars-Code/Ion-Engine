// Row kernels on IEEE half precision features `[rows, dim]`, for models whose
// checkpoint and reference arithmetic are FP16. Sums and norms compute in FP32.

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint64_t global_index() {
    return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

extern "C" __global__ void ion_f32_to_f16(const float* src, __half* dst, uint64_t n) {
    uint64_t idx = global_index();
    if (idx >= n) return;
    dst[idx] = __float2half(src[idx]);
}

// LayerNorm over each row with optional affine weight and bias (either may be
// null). One block per row; `out` may alias `x`.
extern "C" __global__ void ion_f16_layernorm(
    const __half* x,
    const __half* weight,
    const __half* bias,
    __half* out,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ float smem[];
    float* s_sum = smem;
    float* s_sq = smem + blockDim.x;
    const __half* r_in = x + static_cast<uint64_t>(row) * dim;
    __half* r_out = out + static_cast<uint64_t>(row) * dim;

    float sum = 0.0f;
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(r_in[i]);
        sum += v;
        sq += v * v;
    }
    s_sum[threadIdx.x] = sum;
    s_sq[threadIdx.x] = sq;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float mean = s_sum[0] / static_cast<float>(dim);
    float var = fmaxf(s_sq[0] / static_cast<float>(dim) - mean * mean, 0.0f);
    float inv_std = rsqrtf(var + eps);
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float y = (__half2float(r_in[i]) - mean) * inv_std;
        if (weight) y *= __half2float(weight[i]);
        if (bias) y += __half2float(bias[i]);
        r_out[i] = __float2half(y);
    }
}

extern "C" __global__ void ion_f16_silu_inplace(__half* x, uint64_t n) {
    uint64_t idx = global_index();
    if (idx >= n) return;
    float v = __half2float(x[idx]);
    x[idx] = __float2half(v / (1.0f + expf(-v)));
}

// `x[row, c] = bias[c]`.
extern "C" __global__ void ion_f16_fill_rows(__half* x, const __half* bias, uint64_t n, uint32_t cols) {
    uint64_t idx = global_index();
    if (idx >= n) return;
    x[idx] = bias[idx % cols];
}

// `acc += delta`.
extern "C" __global__ void ion_f16_add_inplace(__half* acc, const __half* delta, uint64_t n) {
    uint64_t idx = global_index();
    if (idx >= n) return;
    acc[idx] = __float2half(__half2float(acc[idx]) + __half2float(delta[idx]));
}
