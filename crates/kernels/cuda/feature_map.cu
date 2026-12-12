// F32 feature maps stored pixel-major `[height * width, channels]`: the row
// kernels convolution, resize, normalization and attention layers run on. A destination
// with row stride `ld` larger than its width is a slot of a wider map, which
// is how channel concatenation is written in place.

#include <math.h>
#include <stdint.h>

#define ACT_NONE 0u
#define ACT_RELU 1u
#define ACT_GELU 2u
#define ACT_GELU_TANH 3u

__device__ __forceinline__ uint64_t global_index() {
    return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Block-wide sum; every thread gets the total. `scratch` holds blockDim.x floats.
__device__ float block_sum(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    float total = scratch[0];
    __syncthreads();
    return total;
}

// Block-wide maximum; every thread gets it. `scratch` holds blockDim.x floats.
__device__ float block_max(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        __syncthreads();
    }
    float peak = scratch[0];
    __syncthreads();
    return peak;
}

// LayerNorm of each row with optional affine weight and bias (either may be
// null), mean and variance in two passes. One block per row; `out` may alias `x`.
extern "C" __global__ void ion_fm_layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t rows,
    uint32_t dim,
    float eps
) {
    extern __shared__ float scratch[];
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float* r_in = x + static_cast<uint64_t>(row) * dim;
    float* r_out = out + static_cast<uint64_t>(row) * dim;

    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) sum += r_in[i];
    float mean = block_sum(sum, scratch) / static_cast<float>(dim);
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = r_in[i] - mean;
        sq += d * d;
    }
    float inv_std = rsqrtf(block_sum(sq, scratch) / static_cast<float>(dim) + eps);
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float y = (r_in[i] - mean) * inv_std;
        if (weight) y *= weight[i];
        if (bias) y += bias[i];
        r_out[i] = y;
    }
}

// `x[r, c] = act(x[r, c] + bias[c])` over `rows` rows of `cols` values at row
// stride `ld`; `bias` may be null.
extern "C" __global__ void ion_fm_bias_act_f32(
    float* x,
    const float* bias,
    uint32_t rows,
    uint32_t cols,
    uint32_t ld,
    uint32_t act
) {
    uint64_t idx = global_index();
    if (idx >= static_cast<uint64_t>(rows) * cols) return;
    uint64_t row = idx / cols;
    uint32_t col = static_cast<uint32_t>(idx % cols);
    float* value = x + row * ld + col;
    float v = *value + (bias ? bias[col] : 0.0f);
    if (act == ACT_RELU) v = fmaxf(v, 0.0f);
    if (act == ACT_GELU) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    if (act == ACT_GELU_TANH) v = 0.5f * v * (1.0f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    *value = v;
}

// Columns of a stride 1 convolution with `k / 2` zero padding, for the output
// pixels `[pix_offset, pix_offset + pix_count)`. Column `(ky * k + kx) * channels + c`
// of a pixel row is the input at tap `(ky, kx)`, channel `c`.
extern "C" __global__ void ion_fm_im2col_f32(
    const float* x,
    float* col,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t k,
    uint32_t pix_offset,
    uint32_t pix_count
) {
    uint64_t idx = global_index();
    uint64_t row_len = static_cast<uint64_t>(k) * k * channels;
    if (idx >= row_len * pix_count) return;
    uint32_t c = static_cast<uint32_t>(idx % channels);
    uint32_t tap = static_cast<uint32_t>((idx / channels) % (k * k));
    uint32_t pixel = pix_offset + static_cast<uint32_t>(idx / row_len);
    int32_t pad = static_cast<int32_t>(k / 2);
    int32_t y = static_cast<int32_t>(pixel / width) + static_cast<int32_t>(tap / k) - pad;
    int32_t xx = static_cast<int32_t>(pixel % width) + static_cast<int32_t>(tap % k) - pad;
    bool inside = y >= 0 && y < static_cast<int32_t>(height) && xx >= 0 && xx < static_cast<int32_t>(width);
    col[idx] = inside ? x[(static_cast<uint64_t>(y) * width + xx) * channels + c] : 0.0f;
}

// Bilinear resize with aligned corners, PyTorch's `align_corners=True`. `src` is
// a whole map; `dst` has row stride `dst_ld`. With `accumulate` the result is
// added to `dst`.
extern "C" __global__ void ion_fm_resize_f32(
    const float* src,
    uint32_t in_h,
    uint32_t in_w,
    uint32_t channels,
    float* dst,
    uint32_t out_h,
    uint32_t out_w,
    uint32_t dst_ld,
    uint32_t accumulate
) {
    uint64_t idx = global_index();
    if (idx >= static_cast<uint64_t>(out_h) * out_w * channels) return;
    uint32_t c = static_cast<uint32_t>(idx % channels);
    uint64_t pixel = idx / channels;
    uint32_t oy = static_cast<uint32_t>(pixel / out_w);
    uint32_t ox = static_cast<uint32_t>(pixel % out_w);
    float scale_h = out_h > 1 ? static_cast<float>(in_h - 1) / static_cast<float>(out_h - 1) : 0.0f;
    float scale_w = out_w > 1 ? static_cast<float>(in_w - 1) / static_cast<float>(out_w - 1) : 0.0f;
    float hr = scale_h * oy;
    float wr = scale_w * ox;
    uint32_t h0 = static_cast<uint32_t>(hr);
    uint32_t w0 = static_cast<uint32_t>(wr);
    uint32_t h1 = h0 + (h0 < in_h - 1 ? 1 : 0);
    uint32_t w1 = w0 + (w0 < in_w - 1 ? 1 : 0);
    float lh = hr - h0;
    float lw = wr - w0;
    auto at = [&](uint32_t y, uint32_t x) {
        return src[(static_cast<uint64_t>(y) * in_w + x) * channels + c];
    };
    float v = (1.0f - lh) * ((1.0f - lw) * at(h0, w0) + lw * at(h0, w1))
        + lh * ((1.0f - lw) * at(h1, w0) + lw * at(h1, w1));
    float* out = dst + pixel * dst_ld + c;
    *out = accumulate ? *out + v : v;
}

// Mean of every column of `[rows, cols]`. One block per column.
extern "C" __global__ void ion_fm_column_mean_f32(
    const float* x,
    float* out,
    uint32_t rows,
    uint32_t cols
) {
    extern __shared__ float scratch[];
    uint32_t col = blockIdx.x;
    if (col >= cols) return;
    float sum = 0.0f;
    for (uint32_t row = threadIdx.x; row < rows; row += blockDim.x) {
        sum += x[static_cast<uint64_t>(row) * cols + col];
    }
    float total = block_sum(sum, scratch);
    if (threadIdx.x == 0) out[col] = total / static_cast<float>(rows);
}

// `x[r, :] *= sigmoid(gate[r])` over `rows` rows of `cols` values.
extern "C" __global__ void ion_fm_gate_f32(float* x, const float* gate, uint32_t rows, uint32_t cols) {
    uint64_t idx = global_index();
    if (idx >= static_cast<uint64_t>(rows) * cols) return;
    x[idx] *= 1.0f / (1.0f + expf(-gate[idx / cols]));
}

// Softmax attention of every query row over all `kv_len` key rows, per head.
// Rows are `[len, heads * head_dim]`; query head `h` reads key and value head
// `h * kv_heads / q_heads`. One block per (query, head), a multiple of 32
// threads: each warp scores one key at a time, then each thread sums the values
// of its channels. Dynamic shared memory: `head_dim + kv_len + blockDim.x` floats.
extern "C" __global__ void ion_fm_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    uint32_t kv_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    float scale
) {
    extern __shared__ float smem[];
    float* query = smem;
    float* scores = query + head_dim;
    float* scratch = scores + kv_len;
    uint32_t head = blockIdx.y;
    uint64_t q_width = static_cast<uint64_t>(q_heads) * head_dim;
    uint64_t kv_width = static_cast<uint64_t>(kv_heads) * head_dim;
    uint64_t kv_offset = static_cast<uint64_t>(head * kv_heads / q_heads) * head_dim;
    const float* q_row = q + blockIdx.x * q_width + head * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) query[d] = q_row[d];
    __syncthreads();

    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t j = threadIdx.x >> 5; j < kv_len; j += blockDim.x >> 5) {
        const float* key = k + j * kv_width + kv_offset;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32) dot += query[d] * key[d];
        for (uint32_t step = 16; step > 0; step >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, step);
        if (lane == 0) scores[j] = dot * scale;
    }
    __syncthreads();
    float peak = -INFINITY;
    for (uint32_t j = threadIdx.x; j < kv_len; j += blockDim.x) peak = fmaxf(peak, scores[j]);
    peak = block_max(peak, scratch);
    float sum = 0.0f;
    for (uint32_t j = threadIdx.x; j < kv_len; j += blockDim.x) {
        scores[j] = expf(scores[j] - peak);
        sum += scores[j];
    }
    float total = block_sum(sum, scratch);

    float* o_row = out + blockIdx.x * q_width + head * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float* value = v + kv_offset + d;
        float acc = 0.0f;
        for (uint32_t j = 0; j < kv_len; ++j) acc += scores[j] * value[j * kv_width];
        o_row[d] = acc / total;
    }
}
