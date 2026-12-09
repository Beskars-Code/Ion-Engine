// Groups of 64 signed weights share an E4M3 scale and one palette bit (ION_W2_E2M1_G64).
// Palette 0: {+-1.0, +-3.0}; Palette 1: {+-1.0, +-4.0} (9.304 dB SNR on Qwen4 MoE weights).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr int width = 64;
constexpr float palettes[2][2] = {{1.f, 3.f}, {1.f, 4.f}};

struct Fit {
    float loss;
    unsigned scale;
};

Fit fit_palette(const double *sorted, const double *prefix, double energy,
                const float *p, const float *scales) {
    double best = energy;
    unsigned winner = 0;
    if (energy == 0) return {0, 0};
    const double p0 = p[0], p1 = p[1], mid = 0.5 * (p0 + p1);
    const double p0_2 = p0 * p0, p1_2 = p1 * p1;
    int cut = 0;
    for (int code = 1; code < 127; ++code) {
        const double s = scales[code];
        const double threshold = s * mid;
        while (cut < width && sorted[cut] <= threshold) ++cut;
        const double xy = (p0 - p1) * prefix[cut] + p1 * prefix[width];
        const double yy = cut * p0_2 + (width - cut) * p1_2;
        const double loss = energy + s * (s * yy - 2.0 * xy);
        if (loss < best) {
            best = loss;
            winner = unsigned(code);
        }
    }
    return {float(std::max(0.0, best)), winner};
}
struct Pair {
    double w;
    double h;
};

Fit fit_palette_weighted(const Pair *sorted, const double *pref_hw, const double *pref_h,
                         double energy, const float *p, const float *scales) {
    double best = energy;
    unsigned winner = 0;
    if (energy == 0) return {0, 0};
    const double p0 = p[0], p1 = p[1], mid = 0.5 * (p0 + p1);
    const double p0_2 = p0 * p0, p1_2 = p1 * p1;
    const double total_hw = pref_hw[width];
    const double total_h = pref_h[width];
    int cut = 0;
    for (int code = 1; code < 127; ++code) {
        const double s = scales[code];
        const double threshold = s * mid;
        while (cut < width && sorted[cut].w <= threshold) ++cut;
        const double xy = (p0 - p1) * pref_hw[cut] + p1 * total_hw;
        const double yy = pref_h[cut] * p0_2 + (total_h - pref_h[cut]) * p1_2;
        const double loss = energy + s * (s * yy - 2.0 * xy);
        if (loss < best) {
            best = loss;
            winner = unsigned(code);
        }
    }
    return {float(std::max(0.0, best)), winner};
}
}

#ifdef _WIN32
#define W2_EXPORT __declspec(dllexport)
#else
#define W2_EXPORT
#endif

extern "C" W2_EXPORT void encode_w2_groups(const float *weights, unsigned groups,
        const float *e4m3, uint8_t *codes, uint8_t *metadata) {
    float scales[127];
    for (int j = 0; j < 127; ++j) scales[j] = e4m3[j] / 512.f;
    for (unsigned g = 0; g < groups; ++g) {
        const float *row = weights + g * width;
        double sorted[width], prefix[width + 1] = {}, energy = 0.0;
        for (int k = 0; k < width; ++k) {
            sorted[k] = std::abs(row[k]);
            energy += sorted[k] * sorted[k];
        }
        std::sort(sorted, sorted + width);
        for (int k = 0; k < width; ++k) prefix[k + 1] = prefix[k] + sorted[k];
        const Fit a = fit_palette(sorted, prefix, energy, palettes[0], scales);
        const Fit b = fit_palette(sorted, prefix, energy, palettes[1], scales);
        const unsigned side = b.loss < a.loss;
        const unsigned scale = side ? b.scale : a.scale;
        const double threshold = double(scales[scale]) * 0.5 * (palettes[side][0] + palettes[side][1]);
        metadata[g] = uint8_t(scale | (side << 7));
        for (int k = 0; k < width; ++k) {
            unsigned mag = std::abs(row[k]) > threshold ? 1u : 0u;
            unsigned sign = row[k] < 0.f ? 1u : 0u;
            codes[g * width + k] = uint8_t((sign << 1) | mag);
        }
    }
}

extern "C" W2_EXPORT void encode_w2_groups_weighted(const float *weights, const float *col_weights,
        unsigned groups, unsigned cols, const float *e4m3, uint8_t *codes, uint8_t *metadata) {
    float scales[127];
    for (int j = 0; j < 127; ++j) scales[j] = e4m3[j] / 512.f;
    const unsigned groups_per_row = cols / width;
    for (unsigned g = 0; g < groups; ++g) {
        const float *row = weights + g * width;
        const float *hw = col_weights + (g % groups_per_row) * width;
        Pair sorted[width];
        double pref_hw[width + 1] = {}, pref_h[width + 1] = {}, energy = 0.0;
        for (int k = 0; k < width; ++k) {
            const double aw = std::abs(double(row[k]));
            const double hk = double(hw[k]);
            sorted[k] = {aw, hk};
            energy += hk * aw * aw;
        }
        std::sort(sorted, sorted + width, [](const Pair &x, const Pair &y) { return x.w < y.w; });
        for (int k = 0; k < width; ++k) {
            pref_hw[k + 1] = pref_hw[k] + sorted[k].h * sorted[k].w;
            pref_h[k + 1] = pref_h[k] + sorted[k].h;
        }
        const Fit a = fit_palette_weighted(sorted, pref_hw, pref_h, energy, palettes[0], scales);
        const Fit b = fit_palette_weighted(sorted, pref_hw, pref_h, energy, palettes[1], scales);
        const unsigned side = b.loss < a.loss;
        const unsigned scale = side ? b.scale : a.scale;
        const double threshold = double(scales[scale]) * 0.5 * (palettes[side][0] + palettes[side][1]);
        metadata[g] = uint8_t(scale | (side << 7));
        for (int k = 0; k < width; ++k) {
            unsigned mag = std::abs(row[k]) > threshold ? 1u : 0u;
            unsigned sign = row[k] < 0.f ? 1u : 0u;
            codes[g * width + k] = uint8_t((sign << 1) | mag);
        }
    }
}
