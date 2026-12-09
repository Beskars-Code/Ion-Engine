// Address a logical row without changing production GEMV/dequant arithmetic.
// For a tiled weight, a null scale plane means each 288-byte tile interleaves
// its 32 scale bytes after 256 value bytes. All tiles cover 16 rows by K32.
template<bool Tiled>
struct Nvfp4Row {
    const uint8_t *weights,*scales;
    unsigned row,k;

    __device__ __forceinline__ size_t tile(unsigned group16) const {
        return size_t(row/16)*(k/32)+group16/2;
    }
    __device__ __forceinline__ float scale(unsigned g) const {
        if constexpr(!Tiled) return fp8_e4m3_to_f32(scales[size_t(row)*((k+15)/16)+g]);
        const auto t=tile(g);
        const uint8_t* base=scales?scales+t*32:weights+t*288+256;
        return fp8_e4m3_to_f32(base[((row&7)*2+(g&1))*2+((row&15)/8)]);
    }
    __device__ __forceinline__ uint2 pair(unsigned g) const {
        if constexpr(!Tiled) {
            auto* bytes=weights+size_t(row)*((k+1)/2);
            return reinterpret_cast<const uint2*>(bytes)[g];
        }
        const auto t=tile(g);
        auto* words=reinterpret_cast<const uint32_t*>(weights+t*(scales?256:288));
        const unsigned lane=(row&7)*4+2*(g&1), offset=2*lane+((row&15)/8);
        return make_uint2(words[offset],words[offset+2]);
    }
    __device__ __forceinline__ uint8_t byte(unsigned col) const {
        if constexpr(!Tiled) return weights[size_t(row)*((k+1)/2)+col];
        const auto t=tile(col/8);
        const unsigned lane=(row&7)*4+(col/4)%4;
        const auto* base=weights+t*(scales?256:288);
        return base[(lane*2+((row&15)/8))*4+(col&3)];
    }
};
