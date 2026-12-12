#pragma once
template <bool V2> static __device__ __forceinline__ unsigned w3_expand(unsigned u, unsigned flag) {
    if constexpr (V2)
        return (u | 0x11111111u | ((u << 1) & (flag << 2))) ^ (((u >> 1) ^ (u >> 2)) & flag);
    return u | flag;
}

static __device__ __forceinline__ unsigned w2_expand(unsigned raw2, unsigned pal) {
    unsigned s = (raw2 & 0x22222222u) << 2;
    unsigned m = raw2 & 0x11111111u;
    return s | (m << 2) | (((~m | pal) & 0x11111111u) << 1) | (m & ~pal);
}
