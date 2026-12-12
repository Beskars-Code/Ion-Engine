// Swin Transformer kernels on F32 token rows `[height * width, channels]`:
// shifted window attention with relative position bias, and patch merging.

#include <math.h>
#include <stdint.h>

#define WINDOW 12
#define WINDOW_TOKENS (WINDOW * WINDOW)
#define HEAD_DIM 32

// Region of a padded, shifted grid coordinate for the shifted-window mask:
// the last `WINDOW` rows split into those that wrapped around and those that did not.
__device__ __forceinline__ uint32_t shift_region(uint32_t coord, uint32_t padded, uint32_t shift) {
    if (coord < padded - WINDOW) return 0;
    return coord < padded - shift ? 1 : 2;
}

// One block per (window, head), one thread per window token. The grid is padded
// up to whole windows and rolled by `-shift`; a padded token has the bias of
// `qkv` as its key and value, as a zero row after the norm would. Tokens of
// different regions of a shifted grid see each other through a -100 bias.
// `qkv` rows are `[q | k | v]`, each `[heads, HEAD_DIM]`; `table` is
// `[(2 * WINDOW - 1)^2, heads]`.
extern "C" __global__ void ion_swin_window_attention_f32(
    const float* qkv,
    const float* qkv_bias,
    const float* table,
    float* out,
    uint32_t height,
    uint32_t width,
    uint32_t heads,
    uint32_t shift
) {
    __shared__ float keys[WINDOW_TOKENS][HEAD_DIM + 1];
    __shared__ float values[WINDOW_TOKENS][HEAD_DIM];
    __shared__ uint32_t regions[WINDOW_TOKENS];

    uint32_t padded_h = (height + WINDOW - 1) / WINDOW * WINDOW;
    uint32_t padded_w = (width + WINDOW - 1) / WINDOW * WINDOW;
    uint32_t windows_x = padded_w / WINDOW;
    uint32_t head = blockIdx.y;
    uint32_t dim = heads * HEAD_DIM;
    uint32_t t = threadIdx.x;
    uint32_t sy = blockIdx.x / windows_x * WINDOW + t / WINDOW;
    uint32_t sx = blockIdx.x % windows_x * WINDOW + t % WINDOW;
    uint32_t oy = (sy + shift) % padded_h;
    uint32_t ox = (sx + shift) % padded_w;
    bool real = oy < height && ox < width;
    uint64_t token = static_cast<uint64_t>(oy) * width + ox;

    const float* row = real ? qkv + token * 3 * dim : qkv_bias;
    for (uint32_t d = 0; d < HEAD_DIM; ++d) {
        keys[t][d] = row[dim + head * HEAD_DIM + d];
        values[t][d] = row[2 * dim + head * HEAD_DIM + d];
    }
    regions[t] = shift_region(sy, padded_h, shift) * 3 + shift_region(sx, padded_w, shift);
    __syncthreads();
    if (!real) return;

    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    float q[HEAD_DIM];
    for (uint32_t d = 0; d < HEAD_DIM; ++d) q[d] = row[head * HEAD_DIM + d] * scale;
    int32_t ty = static_cast<int32_t>(t / WINDOW);
    int32_t tx = static_cast<int32_t>(t % WINDOW);
    auto score = [&](uint32_t j) {
        float s = 0.0f;
        for (uint32_t d = 0; d < HEAD_DIM; ++d) s += q[d] * keys[j][d];
        int32_t dy = ty - static_cast<int32_t>(j / WINDOW) + WINDOW - 1;
        int32_t dx = tx - static_cast<int32_t>(j % WINDOW) + WINDOW - 1;
        s += table[(dy * (2 * WINDOW - 1) + dx) * heads + head];
        if (shift > 0 && regions[t] != regions[j]) s -= 100.0f;
        return s;
    };

    float peak = -INFINITY;
    for (uint32_t j = 0; j < WINDOW_TOKENS; ++j) peak = fmaxf(peak, score(j));
    float total = 0.0f;
    float acc[HEAD_DIM] = {};
    for (uint32_t j = 0; j < WINDOW_TOKENS; ++j) {
        float p = expf(score(j) - peak);
        total += p;
        for (uint32_t d = 0; d < HEAD_DIM; ++d) acc[d] += p * values[j][d];
    }
    float* dst = out + token * dim + head * HEAD_DIM;
    for (uint32_t d = 0; d < HEAD_DIM; ++d) dst[d] = acc[d] / total;
}

// `[height * width, channels]` to `[(height / 2) * (width / 2), 4 * channels]`:
// each output row holds the 2x2 block at `(2y, 2x)` in the order (0, 0), (1, 0),
// (0, 1), (1, 1) as (row, column) offsets. Height and width are even.
extern "C" __global__ void ion_swin_patch_merge_f32(
    const float* x,
    float* out,
    uint32_t height,
    uint32_t width,
    uint32_t channels
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t half_w = width / 2;
    uint64_t row_len = 4ull * channels;
    if (idx >= static_cast<uint64_t>(height / 2) * half_w * row_len) return;
    uint32_t c = static_cast<uint32_t>(idx % channels);
    uint32_t part = static_cast<uint32_t>((idx / channels) % 4);
    uint64_t pixel = idx / row_len;
    uint64_t y = (pixel / half_w) * 2 + (part & 1);
    uint64_t xx = (pixel % half_w) * 2 + (part >> 1);
    out[idx] = x[(y * width + xx) * channels + c];
}
