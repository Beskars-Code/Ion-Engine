// CPU encoder for ION_W3_E2M1_G64 v1. Consecutive groups contain 64 weights.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define W3_EXPORT __declspec(dllexport)
#else
#define W3_EXPORT
#endif

namespace {
constexpr float palettes[2][4] = {{0, 1, 2, 4}, {.5f, 1.5f, 3, 6}};

unsigned nearest(float magnitude, const float *palette, float scale) {
    return (magnitude > (palette[0] + palette[1]) * scale * .5f)
         + (magnitude > (palette[1] + palette[2]) * scale * .5f)
         + (magnitude > (palette[2] + palette[3]) * scale * .5f);
}
}

extern "C" W3_EXPORT void encode_w3_groups(const float *weights, unsigned groups,
        const float *e4m3, uint8_t *codes, uint8_t *metadata) {
    for (unsigned group = 0; group < groups; ++group) {
        const auto *row = weights + group * 64;
        float magnitude[64], maximum = 0;
        for (int k = 0; k < 64; ++k) {
            magnitude[k] = std::abs(row[k]);
            maximum = std::max(maximum, magnitude[k]);
        }
        float best_error = std::numeric_limits<float>::infinity();
        unsigned best_palette = 0, best_scale = 0;
        for (unsigned side = 0; side < 2; ++side) {
            const auto *palette = palettes[side];
            for (float fraction : {.64f, .85f, 1.f}) {
                float scale = maximum * fraction / palette[3];
                for (int it = 0; it < 4; ++it) {
                    float xy = 0, yy = 0;
                    for (float value : magnitude) {
                        float q = palette[nearest(value, palette, scale)];
                        xy = std::fma(q, value, xy);
                        yy += q * q;
                    }
                    if (yy > 0) scale = xy / yy;
                }
                int upper = int(std::lower_bound(e4m3, e4m3 + 127, scale * 512) - e4m3);
                for (int byte = std::max(0, upper - 1); byte <= std::min(126, upper); ++byte) {
                    float candidate = e4m3[byte] / 512, error = 0;
                    for (float value : magnitude) {
                        float delta = std::fma(-candidate, palette[nearest(value, palette, candidate)], value);
                        error = std::fma(delta, delta, error);
                    }
                    if (error < best_error) {
                        best_error = error;
                        best_scale = byte;
                        best_palette = side;
                    }
                }
            }
        }
        metadata[group] = uint8_t(best_scale | (best_palette << 7));
        for (int k = 0; k < 64; ++k) {
            unsigned code = nearest(magnitude[k], palettes[best_palette], e4m3[best_scale] / 512);
            codes[group * 64 + k] = uint8_t(code | ((row[k] < 0) << 2));
        }
    }
}
