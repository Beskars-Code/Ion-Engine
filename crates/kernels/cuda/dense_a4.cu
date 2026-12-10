#include "pack_a4.cuh"

// Apply both FP4 activation components using the original FP4 weights.
// Grid: (n / 16, ceil(m / 8), 1) so both M<=8 linear blocks and M<=16 trees run natively.
template<bool Residual>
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
        unsigned a=wl[index],b=wh[index],c=wl[index+4],d=wh[index+4];
        unsigned sa=part<2?ws[j]:0;
        #pragma unroll
        for(unsigned pass=0;pass<(Residual?2:1);++pass){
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
template<bool Residual>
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
        const unsigned a = __ldg(wl + index);
        const unsigned b = __ldg(wh + index);
        const unsigned c = __ldg(wl + index + 4u);
        const unsigned d = __ldg(wh + index + 4u);
        const unsigned sa = (part < 2u) ? __ldg(ws + j) : 0u;
        #pragma unroll
        for (unsigned pass = 0u; pass < (Residual ? 2u : 1u); ++pass) {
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
extern "C" __global__ void ion_dense_a4r(PROJ_ARGS) { project<true>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }
extern "C" __global__ void ion_dense_a4r_m16(PROJ_ARGS) { project_m16<true>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }
