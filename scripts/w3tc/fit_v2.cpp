// Groups of 64 signed weights share an E4M3 scale and one palette bit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr int width = 64;
constexpr float palettes[2][4] = {{.5f, 1.5f, 3.f, 6.f}, {.5f, 2.f, 4.f, 6.f}};
constexpr unsigned stored_codes[2][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}};

unsigned nearest(double value, const float *p, double scale) {
    return (value > (p[0] + p[1]) * scale / 2)
         + (value > (p[1] + p[2]) * scale / 2)
         + (value > (p[2] + p[3]) * scale / 2);
}

struct Fit {
    float loss;
    unsigned scale;
};

Fit fit_palette(const double *sorted, const double *prefix, double energy,
                const float *p, const float *scales) {
    double best = energy;
    unsigned winner = 0;
    if (energy == 0) return {0, 0};
    const float guess = float(sorted[width - 1] * .85 / p[3]);
    int seed = std::min(126, int(std::lower_bound(scales, scales + 127, guess) - scales));
    double seed_loss = 0;
    for (int k = 0; k < width; ++k) {
        double delta = sorted[k] - double(scales[seed]) * p[nearest(sorted[k], p, scales[seed])];
        seed_loss += delta * delta;
    }
    // Reverse triangle inequality excludes scales that cannot improve on the seed.
    const double rms = std::sqrt(energy / width), noise = std::sqrt(seed_loss / width);
    const int first = std::max(1, int(std::lower_bound(scales, scales + 127, (rms - noise) / p[3]) - scales) - 1);
    const int last = std::min(126, int(std::upper_bound(scales, scales + 127, (rms + noise) / p[0]) - scales) + 1);
    int cut[3] = {};
    for (int code = first; code <= last; ++code) {
        const double s = scales[code];
        for (int j = 0; j < 3; ++j) {
            const double threshold = s * (p[j] + p[j + 1]) / 2;
            while (cut[j] < width && sorted[cut[j]] <= threshold) ++cut[j];
        }
        const int l = cut[0], m = cut[1], h = cut[2];
        const double xy = (p[0]-p[1])*prefix[l] + (p[1]-p[2])*prefix[m]
                        + (p[2]-p[3])*prefix[h] + p[3]*prefix[width];
        const double yy = l*p[0]*p[0] + (m-l)*p[1]*p[1] + (h-m)*p[2]*p[2] + (width-h)*p[3]*p[3];
        const double loss = energy + s * (s * yy - 2 * xy);
        if (loss < best) {
            best = loss;
            winner = code;
        }
    }
    // Palette comparison uses the reference encoder's FP32 loss. Ties select palette zero.
    return {float(std::max(0., best)), winner};
}
}

#ifdef _WIN32
#define W3_EXPORT __declspec(dllexport)
#else
#define W3_EXPORT
#endif

extern "C" W3_EXPORT void encode_w3_groups(const float *weights, unsigned groups,
        const float *e4m3, uint8_t *codes, uint8_t *metadata) {
    float scales[127];
    for (int j = 0; j < 127; ++j) scales[j] = e4m3[j] / 512;
    for (unsigned g = 0; g < groups; ++g) {
        const float *row = weights + g * width;
        double sorted[width], prefix[width + 1] = {}, energy = 0;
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
        metadata[g] = uint8_t(scale | (side << 7));
        for (int k = 0; k < width; ++k) {
            unsigned level = nearest(std::abs(row[k]), palettes[side], scales[scale]);
            codes[g * width + k] = uint8_t(stored_codes[side][level] | ((row[k] < 0) << 2));
        }
    }
}
