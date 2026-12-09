#pragma once
// Each nibble has the sign and a two-bit magnitude index in its three high bits.
// The per-row palette flag is broadcast into bit zero of every nibble.
template <bool V2> static __device__ __forceinline__ unsigned w3_expand(unsigned u, unsigned flag) {
    if constexpr (V2)
        return (u | 0x11111111u | ((u << 1) & (flag << 2))) ^ (((u >> 1) ^ (u >> 2)) & flag);
    return u | flag;
}

// Two-bit signed E2M1 expansion (`raw2` holds `(sign << 1) | mag` in the low 2 bits of each nibble).
// Palette 0 (`pal == 0`): {+-1.0, +-3.0} (codes 2, 5); Palette 1 (`pal == 0x11111111u`): {+-1.0, +-4.0} (codes 2, 6).
static __device__ __forceinline__ unsigned w2_expand(unsigned raw2, unsigned pal) {
    unsigned s = (raw2 & 0x22222222u) << 2;
    unsigned m = raw2 & 0x11111111u;
    return s | (m << 2) | (((~m | pal) & 0x11111111u) << 1) | (m & ~pal);
}
