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
#define PROJ_ARGS const unsigned* w,const unsigned* sc,float lo,float hi,const unsigned* x,const unsigned* xs,const float* xt,__nv_bfloat16* y,unsigned m,unsigned n,unsigned k
extern "C" __global__ void ion_dense_a4r(PROJ_ARGS) { project<true>(w,sc,lo,hi,x,xs,xt,y,m,n,k); }
