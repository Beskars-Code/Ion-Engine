#pragma once
#include "w3_palette.cuh"

static __device__ __forceinline__ void load_w3v2_tile(const unsigned *__restrict__ w3,
                                                      const unsigned char *__restrict__ sc3,
                                                      unsigned ti, unsigned lane, unsigned grp,
                                                      unsigned part, unsigned &a, unsigned &b,
                                                      unsigned &c, unsigned &d, unsigned &sa) {
    const unsigned *lw = w3 + static_cast<size_t>(ti) * 96u + lane;
    const unsigned p0 = __ldg(lw), p1 = __ldg(lw + 32), p2 = __ldg(lw + 64);
    const unsigned m0 = __ldg(sc3 + static_cast<size_t>(ti) * 16u + grp);
    const unsigned m1 = __ldg(sc3 + static_cast<size_t>(ti) * 16u + grp + 8u);
    const unsigned pal0 = (m0 >> 7) * 0x11111111u;
    const unsigned pal1 = (m1 >> 7) * 0x11111111u;
    a = w3_expand<true>(p0 & 0xeeeeeeeeu, pal0);
    b = w3_expand<true>(p1 & 0xeeeeeeeeu, pal1);
    c = w3_expand<true>(p2 & 0xeeeeeeeeu, pal0);
    d = w3_expand<true>(((p0 & 0x11111111u) << 1) | ((p1 & 0x11111111u) << 2) |
                            ((p2 & 0x11111111u) << 3),
                        pal1);
    sa = ((part == 0u ? m0 : m1) & 127u) * 0x01010101u;
}

static __device__ __forceinline__ void load_w2_tile(const unsigned *__restrict__ w2,
                                                    const unsigned char *__restrict__ sc2,
                                                    unsigned ti, unsigned lane, unsigned grp,
                                                    unsigned part, unsigned &a, unsigned &b,
                                                    unsigned &c, unsigned &d, unsigned &sa) {
    const unsigned *lw = w2 + static_cast<size_t>(ti) * 64u + lane;
    const unsigned p0 = __ldg(lw), p1 = __ldg(lw + 32);
    const unsigned m0 = __ldg(sc2 + static_cast<size_t>(ti) * 16u + grp);
    const unsigned m1 = __ldg(sc2 + static_cast<size_t>(ti) * 16u + grp + 8u);
    const unsigned pal0 = (m0 >> 7) * 0x11111111u;
    const unsigned pal1 = (m1 >> 7) * 0x11111111u;
    a = w2_expand(p0 & 0x33333333u, pal0);
    b = w2_expand(p1 & 0x33333333u, pal1);
    c = w2_expand((p0 >> 2) & 0x33333333u, pal0);
    d = w2_expand((p1 >> 2) & 0x33333333u, pal1);
    sa = ((part == 0u ? m0 : m1) & 127u) * 0x01010101u;
}
