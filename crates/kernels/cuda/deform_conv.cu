// Modulated deformable convolution (DCNv2) on F32 maps `[height * width, channels]`,
// sampled the way torchvision's `deform_conv2d` samples: stride 1, dilation 1,
// one offset group, `k / 2` padding.

#include <math.h>
#include <stdint.h>

// Bilinear sample of channel `c` at `(h, w)`; each corner outside the map reads zero.
__device__ float sample(const float* x, uint32_t height, uint32_t width, uint32_t channels,
                        uint32_t c, float h, float w) {
    if (h <= -1.0f || h >= height || w <= -1.0f || w >= width) return 0.0f;
    int32_t h_low = static_cast<int32_t>(floorf(h));
    int32_t w_low = static_cast<int32_t>(floorf(w));
    int32_t h_high = h_low + 1;
    int32_t w_high = w_low + 1;
    float lh = h - h_low;
    float lw = w - w_low;
    float hh = 1.0f - lh;
    float hw = 1.0f - lw;
    auto at = [&](int32_t y, int32_t xx) {
        bool inside = y >= 0 && xx >= 0 && y < static_cast<int32_t>(height) && xx < static_cast<int32_t>(width);
        return inside ? x[(static_cast<uint64_t>(y) * width + xx) * channels + c] : 0.0f;
    };
    return hh * hw * at(h_low, w_low) + hh * lw * at(h_low, w_high)
        + lh * hw * at(h_high, w_low) + lh * lw * at(h_high, w_high);
}

// Columns of a deformable convolution for the output pixels
// `[pix_offset, pix_offset + pix_count)`, laid out like `ion_fm_im2col_f32`.
// Row `p` of `offset_mask` holds `3 * k * k` values: the `(dy, dx)` offset of
// every tap, then every tap's modulator logit, scaled to `2 * sigmoid`.
extern "C" __global__ void ion_deform_im2col_f32(
    const float* x,
    const float* offset_mask,
    float* col,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t k,
    uint32_t pix_offset,
    uint32_t pix_count
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t taps = k * k;
    uint64_t row_len = static_cast<uint64_t>(taps) * channels;
    if (idx >= row_len * pix_count) return;
    uint32_t c = static_cast<uint32_t>(idx % channels);
    uint32_t tap = static_cast<uint32_t>((idx / channels) % taps);
    uint32_t pixel = pix_offset + static_cast<uint32_t>(idx / row_len);
    const float* om = offset_mask + static_cast<uint64_t>(pixel) * 3 * taps;
    int32_t pad = static_cast<int32_t>(k / 2);
    float h = static_cast<float>(static_cast<int32_t>(pixel / width) - pad + static_cast<int32_t>(tap / k)) + om[2 * tap];
    float w = static_cast<float>(static_cast<int32_t>(pixel % width) - pad + static_cast<int32_t>(tap % k)) + om[2 * tap + 1];
    float modulator = 2.0f / (1.0f + expf(-om[2 * taps + tap]));
    col[idx] = modulator * sample(x, height, width, channels, c, h, w);
}
