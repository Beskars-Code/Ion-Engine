#include "pack_a4.cuh"

static __device__ __forceinline__ void dense_a4_tiled_weight(
    const unsigned* w, const unsigned* sc, unsigned tile, unsigned j, unsigned chunks,
    unsigned lane, unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned& sa) {
    const size_t pair = (size_t(tile) * chunks + j) * 2u;
    const auto* values = reinterpret_cast<const uint2*>(w) + pair * 32u + lane;
    const uint2 first = __ldg(values);
    const uint2 second = __ldg(values + 32u);
    a = first.x;
    b = first.y;
    c = second.x;
    d = second.y;
    const unsigned part = lane & 3u;
    const unsigned* scales = sc + pair * 8u + (lane >> 2);
    sa = part < 2u
        ? __byte_perm(__ldg(scales), __ldg(scales + 8u), 0x6420u + part * 0x1111u)
        : 0u;
}

template<bool Tiled>
static __device__ __forceinline__ void project(const unsigned* w,const unsigned* sc,float tlo,float thi,
    const unsigned* x, const unsigned* xs,const float* xt,__nv_bfloat16* y,unsigned m,unsigned n,unsigned k){
    unsigned tok0=blockIdx.y*8u;
    if(tok0>=m)return;
    unsigned tile_m=(m-tok0<8u)?(m-tok0):8u;
    unsigned lane=threadIdx.x%32,slice=threadIdx.x/32,warps=blockDim.x/32;
    unsigned grp=lane/4,part=lane%4,lo=blockIdx.x*16+grp,hi=lo+8;
    unsigned chunks=k/64,kw=k/8;
    const unsigned* wl=w+(size_t)lo*kw;const unsigned* wh=w+(size_t)hi*kw;
    const unsigned* ws=sc+(size_t)(part==0?lo:hi)*chunks;
    unsigned x_row=tok0+grp;
    const unsigned* xb=x+(size_t)x_row*kw; const unsigned* sb=xs+(size_t)x_row*chunks;
    bool active_grp=grp<tile_m;
    float sums[4]={};
    for(unsigned j=slice;j<chunks;j+=warps){
        unsigned index=j*8+part;
        unsigned a,b,c,d,sa;
        if constexpr (Tiled) {
            dense_a4_tiled_weight(w,sc,blockIdx.x,j,chunks,lane,a,b,c,d,sa);
        } else {
            a=wl[index]; b=wh[index]; c=wl[index+4]; d=wh[index+4];
            sa=part<2?ws[j]:0;
        }
        #pragma unroll
        for(unsigned pass=0;pass<2;++pass){
            unsigned off=pass*m*kw+index;
            unsigned b0=active_grp?xb[off]:0,b1=active_grp?xb[off+4]:0;
            unsigned sx=part==0 && active_grp?sb[pass*m*chunks+j]:0;
            dot(sums,a,b,c,d,b0,b1,sa,sx);
        }
    }
    extern __shared__ float partial[];
    if(warps>1){
        if(slice){
            #pragma unroll
            for(unsigned i=0;i<4;++i)partial[(slice*4+i)*32+lane]=sums[i];
        }
        __syncthreads();
        if(slice)return;
        for(unsigned j=1;j<warps;++j){
            #pragma unroll
            for(unsigned i=0;i<4;++i)sums[i]+=partial[(j*4+i)*32+lane];
        }
    }
    for(unsigned i=0;i<2;++i){
        unsigned row=tok0+part*2+i;
        if(row<m){
            y[(size_t)row*n+lo]=__float2bfloat16_rn(sums[i]*((lo<n/2?tlo:thi)*xt[row]));
            y[(size_t)row*n+hi]=__float2bfloat16_rn(sums[2+i]*((hi<n/2?tlo:thi)*xt[row]));
        }
    }
}
// Single-pass weight-reusing dense FP4xFP4 projection for 9..=16 rows (`gridY = 1`):
// reads each NVFP4 weight tile ONCE from DRAM and computes both 8-row halves in registers.
template<bool Tiled>
static __device__ __forceinline__ void project_m16(
    const unsigned* __restrict__ w, const unsigned* __restrict__ sc, float tlo, float thi,
    const unsigned* __restrict__ x, const unsigned* __restrict__ xs, const float* __restrict__ xt,
    __nv_bfloat16* __restrict__ y, unsigned m, unsigned n, unsigned k) {
    const unsigned lane = threadIdx.x & 31u, slice = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const unsigned grp = lane >> 2, part = lane & 3u, lo = blockIdx.x * 16u + grp, hi = lo + 8u;
    const unsigned chunks = k >> 6, kw = k >> 3;
    const unsigned* __restrict__ wl = w + (size_t)lo * kw;
    const unsigned* __restrict__ wh = w + (size_t)hi * kw;
    const unsigned* __restrict__ ws = sc + (size_t)(part == 0u ? lo : hi) * chunks;
    const unsigned* __restrict__ xb0 = x + (size_t)grp * kw;
    const unsigned* __restrict__ sb0 = xs + (size_t)grp * chunks;
    const unsigned hi_row = 8u + grp;
    const bool active_hi = hi_row < m;
    const unsigned* __restrict__ xb1 = x + (size_t)hi_row * kw;
    const unsigned* __restrict__ sb1 = xs + (size_t)hi_row * chunks;
    float sums0[4] = {};
    float sums1[4] = {};
    for (unsigned j = slice; j < chunks; j += warps) {
        const unsigned index = j * 8u + part;
        unsigned a, b, c, d, sa;
        if constexpr (Tiled) {
            dense_a4_tiled_weight(w, sc, blockIdx.x, j, chunks, lane, a, b, c, d, sa);
        } else {
            a = __ldg(wl + index);
            b = __ldg(wh + index);
            c = __ldg(wl + index + 4u);
            d = __ldg(wh + index + 4u);
            sa = (part < 2u) ? __ldg(ws + j) : 0u;
        }
        #pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const unsigned off = pass * m * kw + index;
            const unsigned soff = pass * m * chunks + j;
            const unsigned b0_lo = __ldg(xb0 + off);
            const unsigned b1_lo = __ldg(xb0 + off + 4u);
            const unsigned sx_lo = (part == 0u) ? __ldg(sb0 + soff) : 0u;
            dot(sums0, a, b, c, d, b0_lo, b1_lo, sa, sx_lo);
            const unsigned b0_hi = active_hi ? __ldg(xb1 + off) : 0u;
            const unsigned b1_hi = active_hi ? __ldg(xb1 + off + 4u) : 0u;
            const unsigned sx_hi = (part == 0u && active_hi) ? __ldg(sb1 + soff) : 0u;
            dot(sums1, a, b, c, d, b0_hi, b1_hi, sa, sx_hi);
        }
    }
    extern __shared__ float partial[];
    if(warps>1){
        if(slice){
            #pragma unroll
            for(unsigned i=0;i<4;++i){
                partial[(slice*8+i)*32+lane]=sums0[i];
                partial[(slice*8+4+i)*32+lane]=sums1[i];
            }
        }
        __syncthreads();
        if(slice)return;
        for(unsigned j=1;j<warps;++j){
            #pragma unroll
            for(unsigned i=0;i<4;++i){
                sums0[i]+=partial[(j*8+i)*32+lane];
                sums1[i]+=partial[(j*8+4+i)*32+lane];
            }
        }
    }
    float slo=lo<n/2?tlo:thi;
    float shi=hi<n/2?tlo:thi;
    #pragma unroll
    for(unsigned i=0;i<2;++i){
        unsigned r0=part*2+i;
        y[(size_t)r0*n+lo]=__float2bfloat16_rn(sums0[i]*(slo*xt[r0]));
        y[(size_t)r0*n+hi]=__float2bfloat16_rn(sums0[2+i]*(shi*xt[r0]));
        unsigned r1=8u+r0;
        if(r1<m){
            y[(size_t)r1*n+lo]=__float2bfloat16_rn(sums1[i]*(slo*xt[r1]));
            y[(size_t)r1*n+hi]=__float2bfloat16_rn(sums1[2+i]*(shi*xt[r1]));
        }
    }
}
#define PROJ_ARGS const unsigned* w,const unsigned* sc,float lo,float hi,const unsigned* x,const unsigned* xs,const float* xt,__nv_bfloat16* y,unsigned m,unsigned n,unsigned k
extern "C" __global__ void ion_dense_a4r(PROJ_ARGS) { project<false>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }
extern "C" __global__ void ion_dense_a4r_m16(PROJ_ARGS) { project_m16<false>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }
extern "C" __global__ void ion_dense_a4r_planes(PROJ_ARGS) { project<true>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }
extern "C" __global__ void ion_dense_a4r_m16_planes(PROJ_ARGS) { project_m16<true>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }

// 2D-tiled shared-memory Blackwell NVFP4 Tensor-Core GEMM (64x64x128 tile, 2-pass residual FP4
// activations from `ion_pack_a4r`, optional hardware nibble swap for ComfyUI NVFP4-AWQ).
// Computes Y[m, n] = tensor_scale * (X[m, k] @ W[n, k]^T) in BF16 with FP32 accumulation.
// Grid: (ceil(n / 64), ceil(m / 64), 1), blockDim: 256 (8 warps: 2 along N x 4 along M).
extern "C" __global__ __launch_bounds__(256) void ion_media_nvfp4_gemm_bf16(
    const unsigned* __restrict__ w,
    const unsigned* __restrict__ sc,
    float tensor_scale,
    const unsigned* __restrict__ x,
    const unsigned* __restrict__ xs,
    const float* __restrict__ xt,
    __nv_bfloat16* __restrict__ y,
    unsigned m,
    unsigned n,
    unsigned k,
    unsigned nibble_swap
) {
    unsigned n_base = blockIdx.x * 64u;
    unsigned m_base = blockIdx.y * 64u;
    if (n_base >= n || m_base >= m) return;

    unsigned tid = threadIdx.x;
    unsigned warp_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned warp_n = warp_id & 1u;   // 0..1 (32 output rows per warp)
    unsigned warp_m = warp_id >> 1;   // 0..3 (16 tokens per warp)
    unsigned grp = lane >> 2;         // 0..7
    unsigned part = lane & 3u;        // 0..3

    unsigned chunks = k >> 6; // k / 64
    unsigned kw = k >> 3;     // k / 8

    __shared__ unsigned s_w[64][16];
    __shared__ unsigned s_ws[64][2];
    __shared__ unsigned s_x[2][64][16];
    __shared__ unsigned s_xs[2][64][2];

    float acc[2][2][4];
    #pragma unroll
    for (unsigned ni = 0u; ni < 2u; ++ni) {
        #pragma unroll
        for (unsigned mi = 0u; mi < 2u; ++mi) {
            acc[ni][mi][0] = 0.0f;
            acc[ni][mi][1] = 0.0f;
            acc[ni][mi][2] = 0.0f;
            acc[ni][mi][3] = 0.0f;
        }
    }

    unsigned load_r = tid >> 2;          // 0..63
    unsigned load_c4 = (tid & 3u) * 4u;  // 0, 4, 8, 12
    unsigned sc_r = tid >> 1;            // 0..63 (for tid < 128)
    unsigned sc_c = tid & 1u;            // 0..1
    size_t x_pass_stride = static_cast<size_t>(m) * kw;
    size_t xs_pass_stride = static_cast<size_t>(m) * chunks;

    for (unsigned j_base = 0u; j_base < chunks; j_base += 2u) {
        unsigned kc_valid = (chunks - j_base >= 2u) ? 2u : 1u;
        unsigned c_chunk = load_c4 >> 3; // 0 for 0..7, 1 for 8..15
        bool k_in_range = (c_chunk < kc_valid);

        // Load W tile [64, 16 u32] (128 FP4 elements per row).
        unsigned w_row = n_base + load_r;
        if (w_row < n && k_in_range) {
            const unsigned* wp = w + static_cast<size_t>(w_row) * kw + j_base * 8u + load_c4;
            uint4 v = *reinterpret_cast<const uint4*>(wp);
            if (nibble_swap) {
                v.x = ((v.x & 0x0F0F0F0Fu) << 4) | ((v.x >> 4) & 0x0F0F0F0Fu);
                v.y = ((v.y & 0x0F0F0F0Fu) << 4) | ((v.y >> 4) & 0x0F0F0F0Fu);
                v.z = ((v.z & 0x0F0F0F0Fu) << 4) | ((v.z >> 4) & 0x0F0F0F0Fu);
                v.w = ((v.w & 0x0F0F0F0Fu) << 4) | ((v.w >> 4) & 0x0F0F0F0Fu);
            }
            s_w[load_r][load_c4 + 0u] = v.x;
            s_w[load_r][load_c4 + 1u] = v.y;
            s_w[load_r][load_c4 + 2u] = v.z;
            s_w[load_r][load_c4 + 3u] = v.w;
        } else {
            s_w[load_r][load_c4 + 0u] = 0u;
            s_w[load_r][load_c4 + 1u] = 0u;
            s_w[load_r][load_c4 + 2u] = 0u;
            s_w[load_r][load_c4 + 3u] = 0u;
        }

        // Load X tiles [2 passes, 64, 16 u32].
        unsigned x_row = m_base + load_r;
        #pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            if (x_row < m && k_in_range) {
                const unsigned* xp = x + pass * x_pass_stride
                    + static_cast<size_t>(x_row) * kw + j_base * 8u + load_c4;
                uint4 v = *reinterpret_cast<const uint4*>(xp);
                s_x[pass][load_r][load_c4 + 0u] = v.x;
                s_x[pass][load_r][load_c4 + 1u] = v.y;
                s_x[pass][load_r][load_c4 + 2u] = v.z;
                s_x[pass][load_r][load_c4 + 3u] = v.w;
            } else {
                s_x[pass][load_r][load_c4 + 0u] = 0u;
                s_x[pass][load_r][load_c4 + 1u] = 0u;
                s_x[pass][load_r][load_c4 + 2u] = 0u;
                s_x[pass][load_r][load_c4 + 3u] = 0u;
            }
        }

        // Load block scales [64, 2 u32] for W and both X passes.
        if (tid < 128u) {
            unsigned ws_row = n_base + sc_r;
            s_ws[sc_r][sc_c] = (ws_row < n && sc_c < kc_valid)
                ? sc[static_cast<size_t>(ws_row) * chunks + j_base + sc_c]
                : 0u;
            unsigned xs_row = m_base + sc_r;
            #pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                s_xs[pass][sc_r][sc_c] = (xs_row < m && sc_c < kc_valid)
                    ? xs[pass * xs_pass_stride + static_cast<size_t>(xs_row) * chunks + j_base + sc_c]
                    : 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned kc = 0u; kc < 2u; ++kc) {
            if (kc >= kc_valid) break;
            unsigned w_off = kc * 8u + part;
            #pragma unroll
            for (unsigned ni = 0u; ni < 2u; ++ni) {
                unsigned row_lo = warp_n * 32u + ni * 16u + grp;
                unsigned row_hi = row_lo + 8u;
                unsigned a = s_w[row_lo][w_off];
                unsigned b = s_w[row_hi][w_off];
                unsigned c = s_w[row_lo][w_off + 4u];
                unsigned d = s_w[row_hi][w_off + 4u];
                unsigned sa = (part == 0u) ? s_ws[row_lo][kc]
                    : ((part == 1u) ? s_ws[row_hi][kc] : 0u);
                #pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
                    unsigned xr = warp_m * 16u + mi * 8u + grp;
                    #pragma unroll
                    for (unsigned pass = 0u; pass < 2u; ++pass) {
                        unsigned b0 = s_x[pass][xr][w_off];
                        unsigned b1 = s_x[pass][xr][w_off + 4u];
                        unsigned sb = (part == 0u) ? s_xs[pass][xr][kc] : 0u;
                        dot(acc[ni][mi], a, b, c, d, b0, b1, sa, sb);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
        unsigned tok0 = m_base + warp_m * 16u + mi * 8u;
        unsigned row0 = tok0 + part * 2u;
        unsigned row1 = row0 + 1u;
        float sc0 = (row0 < m) ? (tensor_scale * xt[row0]) : 0.0f;
        float sc1 = (row1 < m) ? (tensor_scale * xt[row1]) : 0.0f;
        #pragma unroll
        for (unsigned ni = 0u; ni < 2u; ++ni) {
            unsigned col_lo = n_base + warp_n * 32u + ni * 16u + grp;
            unsigned col_hi = col_lo + 8u;
            if (row0 < m && col_lo < n) {
                y[static_cast<size_t>(row0) * n + col_lo] = __float2bfloat16_rn(acc[ni][mi][0] * sc0);
            }
            if (row1 < m && col_lo < n) {
                y[static_cast<size_t>(row1) * n + col_lo] = __float2bfloat16_rn(acc[ni][mi][1] * sc1);
            }
            if (row0 < m && col_hi < n) {
                y[static_cast<size_t>(row0) * n + col_hi] = __float2bfloat16_rn(acc[ni][mi][2] * sc0);
            }
            if (row1 < m && col_hi < n) {
                y[static_cast<size_t>(row1) * n + col_hi] = __float2bfloat16_rn(acc[ni][mi][3] * sc1);
            }
        }
    }
}

__device__ __forceinline__ void cp_async_cg_16_a4(void* smem_ptr, const void* glob_ptr) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(glob_ptr)
    );
}

// High-throughput 2-stage cp.async double-buffered 128x64x128 Blackwell NVFP4 GEMM
// (1-pass W4A4 from `ion_pack_a4` for SmoothQuant+SVDQuant models like MiniMax-H3,
// bank-conflict-free +4 padded SMEM, zero dequant scratch).
// Grid: (ceil(n / 128), ceil(m / 64), 1), blockDim: 256 (4 warps along N x 2 warps along M).
extern "C" __global__ __launch_bounds__(256) void ion_media_nvfp4_gemm_1pass_bf16(
    const unsigned* __restrict__ w,
    const unsigned* __restrict__ sc,
    float tensor_scale,
    const unsigned* __restrict__ x,
    const unsigned* __restrict__ xs,
    const float* __restrict__ xt,
    __nv_bfloat16* __restrict__ y,
    unsigned m,
    unsigned n,
    unsigned k
) {
    unsigned n_base = blockIdx.x * 128u;
    unsigned m_base = blockIdx.y * 64u;
    if (n_base >= n || m_base >= m) return;

    unsigned tid = threadIdx.x;
    unsigned warp_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned warp_n = warp_id & 3u;   // 0..3 (32 output rows per warp)
    unsigned warp_m = warp_id >> 2;   // 0..1 (32 tokens per warp)
    unsigned grp = lane >> 2;         // 0..7
    unsigned part = lane & 3u;        // 0..3

    unsigned chunks = k >> 6; // k / 64
    unsigned kw = k >> 3;     // k / 8
    unsigned num_tiles = (chunks + 1u) >> 1;

    // +4 u32 row padding keeps 16-byte cp.async alignment AND eliminates 32-bank SMEM conflicts.
    __shared__ __align__(16) unsigned s_w[2][128][20];
    __shared__ __align__(16) unsigned s_x[2][64][20];
    __shared__ unsigned s_ws[2][128][2];
    __shared__ unsigned s_xs[2][64][2];

    float acc[2][4][4];
    #pragma unroll
    for (unsigned ni = 0u; ni < 2u; ++ni) {
        #pragma unroll
        for (unsigned mi = 0u; mi < 4u; ++mi) {
            acc[ni][mi][0] = 0.0f;
            acc[ni][mi][1] = 0.0f;
            acc[ni][mi][2] = 0.0f;
            acc[ni][mi][3] = 0.0f;
        }
    }

    unsigned load_r = tid >> 2;          // 0..63
    unsigned load_c4 = (tid & 3u) * 4u;  // 0, 4, 8, 12
    unsigned c_chunk = load_c4 >> 3;     // 0 or 1
    unsigned ws_r = tid >> 1;            // 0..127
    unsigned ws_c = tid & 1u;            // 0..1

    auto load_tile = [&](unsigned stage, unsigned tile_idx) {
        unsigned j_base = tile_idx * 2u;
        unsigned kc_valid = (chunks - j_base >= 2u) ? 2u : 1u;
        bool k_ok = (c_chunk < kc_valid);

        // 2x 16-byte async copies for W [128, 16 u32].
        #pragma unroll
        for (unsigned half = 0u; half < 2u; ++half) {
            unsigned r = load_r + half * 64u;
            unsigned w_row = n_base + r;
            if (w_row < n && k_ok) {
                cp_async_cg_16_a4(
                    &s_w[stage][r][load_c4],
                    w + static_cast<size_t>(w_row) * kw + j_base * 8u + load_c4
                );
            } else {
                *reinterpret_cast<uint4*>(&s_w[stage][r][load_c4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 1x 16-byte async copy for X [64, 16 u32].
        unsigned x_row = m_base + load_r;
        if (x_row < m && k_ok) {
            cp_async_cg_16_a4(
                &s_x[stage][load_r][load_c4],
                x + static_cast<size_t>(x_row) * kw + j_base * 8u + load_c4
            );
        } else {
            *reinterpret_cast<uint4*>(&s_x[stage][load_r][load_c4]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // Scales (tiny: 1 u32/thread for W, 1 u32 for tid < 128 for X).
        unsigned w_srow = n_base + ws_r;
        s_ws[stage][ws_r][ws_c] = (w_srow < n && ws_c < kc_valid)
            ? sc[static_cast<size_t>(w_srow) * chunks + j_base + ws_c]
            : 0u;
        if (tid < 128u) {
            unsigned x_srow = m_base + ws_r;
            s_xs[stage][ws_r][ws_c] = (x_srow < m && ws_c < kc_valid)
                ? xs[static_cast<size_t>(x_srow) * chunks + j_base + ws_c]
                : 0u;
        }
    };

    if (num_tiles > 0u) {
        load_tile(0u, 0u);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    for (unsigned tile = 0u; tile < num_tiles; ++tile) {
        unsigned cur = tile & 1u;
        unsigned nxt = cur ^ 1u;
        bool has_next = (tile + 1u < num_tiles);
        if (has_next) {
            load_tile(nxt, tile + 1u);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        unsigned j_base = tile * 2u;
        unsigned kc_valid = (chunks - j_base >= 2u) ? 2u : 1u;
        #pragma unroll
        for (unsigned kc = 0u; kc < 2u; ++kc) {
            if (kc >= kc_valid) break;
            unsigned w_off = kc * 8u + part;
            unsigned b0[4], b1[4], sb[4];
            #pragma unroll
            for (unsigned mi = 0u; mi < 4u; ++mi) {
                unsigned xr = warp_m * 32u + mi * 8u + grp;
                b0[mi] = s_x[cur][xr][w_off];
                b1[mi] = s_x[cur][xr][w_off + 4u];
                sb[mi] = (part == 0u) ? s_xs[cur][xr][kc] : 0u;
            }
            #pragma unroll
            for (unsigned ni = 0u; ni < 2u; ++ni) {
                unsigned row_lo = warp_n * 32u + ni * 16u + grp;
                unsigned row_hi = row_lo + 8u;
                unsigned a = s_w[cur][row_lo][w_off];
                unsigned b = s_w[cur][row_hi][w_off];
                unsigned c = s_w[cur][row_lo][w_off + 4u];
                unsigned d = s_w[cur][row_hi][w_off + 4u];
                unsigned sa = (part == 0u) ? s_ws[cur][row_lo][kc]
                    : ((part == 1u) ? s_ws[cur][row_hi][kc] : 0u);
                #pragma unroll
                for (unsigned mi = 0u; mi < 4u; ++mi) {
                    dot(acc[ni][mi], a, b, c, d, b0[mi], b1[mi], sa, sb[mi]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned mi = 0u; mi < 4u; ++mi) {
        unsigned tok0 = m_base + warp_m * 32u + mi * 8u;
        unsigned row0 = tok0 + part * 2u;
        unsigned row1 = row0 + 1u;
        float sc0 = (row0 < m) ? (tensor_scale * xt[row0]) : 0.0f;
        float sc1 = (row1 < m) ? (tensor_scale * xt[row1]) : 0.0f;
        #pragma unroll
        for (unsigned ni = 0u; ni < 2u; ++ni) {
            unsigned col_lo = n_base + warp_n * 32u + ni * 16u + grp;
            unsigned col_hi = col_lo + 8u;
            if (row0 < m && col_lo < n) {
                y[static_cast<size_t>(row0) * n + col_lo] = __float2bfloat16_rn(acc[ni][mi][0] * sc0);
            }
            if (row1 < m && col_lo < n) {
                y[static_cast<size_t>(row1) * n + col_lo] = __float2bfloat16_rn(acc[ni][mi][1] * sc1);
            }
            if (row0 < m && col_hi < n) {
                y[static_cast<size_t>(row0) * n + col_hi] = __float2bfloat16_rn(acc[ni][mi][2] * sc0);
            }
            if (row1 < m && col_hi < n) {
                y[static_cast<size_t>(row1) * n + col_hi] = __float2bfloat16_rn(acc[ni][mi][3] * sc1);
            }
        }
    }
}
