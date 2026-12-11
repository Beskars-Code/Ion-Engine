#pragma once

#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static __device__ __forceinline__ float uniform_open01(uint64_t seed, uint32_t idx) {
    uint64_t h = splitmix64(seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL));
    uint32_t mant = static_cast<uint32_t>(h >> 41);
    return (static_cast<float>(mant) + 0.5f) / 8388608.0f;
}

static __device__ __forceinline__ float gumbel_noise(uint64_t seed, uint32_t token) {
    return -logf(-logf(uniform_open01(seed, token)));
}
