#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void ion_media_step(
    float* sample, const float* velocity, float* previous, float* preview,
    uint64_t count, float dt, float ratio, float preview_sigma
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = sample[i];
    const float v = velocity[i];
    if (preview) preview[i] = __fadd_rn(x, __fmul_rn(preview_sigma, v));
    const float update = ratio > 0.0f
        ? __fadd_rn(__fmul_rn(1.0f + ratio, v), __fmul_rn(-ratio, previous[i]))
        : v;
    if (previous) previous[i] = v;
    sample[i] = __fadd_rn(x, __fmul_rn(dt, update));
}

extern "C" __global__ void ion_media_true_cfg(
    float* positive, const float* negative, uint64_t tokens, uint32_t channels, float guidance
) {
    const uint64_t token = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    float* p = positive + token * channels;
    const float* n = negative + token * channels;
    double positive_sq = 0.0;
    double combined_sq = 0.0;
    for (uint32_t c = 0; c < channels; ++c) {
        const float original = p[c];
        const float combined = __fadd_rn(n[c], __fmul_rn(guidance, __fsub_rn(original, n[c])));
        p[c] = combined;
        positive_sq = __dadd_rn(positive_sq, __dmul_rn(original, original));
        combined_sq = __dadd_rn(combined_sq, __dmul_rn(combined, combined));
    }
    if (combined_sq > 1e-16) {
        const float scale = __double2float_rn(__ddiv_rn(__dsqrt_rn(positive_sq), __dsqrt_rn(combined_sq)));
        for (uint32_t c = 0; c < channels; ++c) p[c] *= scale;
    }
}

extern "C" __global__ void ion_media_audio_input(
    const float* sample, __nv_bfloat16* input, uint64_t count, float carry
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) input[i] = __float2bfloat16(sample[i] * carry);
}

extern "C" __global__ void ion_media_audio_step(
    float* sample, const float* velocity, uint64_t count,
    float dt, float carry, float audio_scale, float sigma
) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = sample[i];
    const float raw = -velocity[i];
    float update = raw;
    if (audio_scale != 1.0f) {
        const float vel_scale = __fadd_rn(1.0f, __fmul_rn(audio_scale - 1.0f, sigma));
        update = __fadd_rn(__fmul_rn(1.0f - audio_scale, __fmul_rn(x, carry)), __fmul_rn(vel_scale, raw));
    }
    sample[i] = __fsub_rn(x, __fmul_rn(dt, update));
}
