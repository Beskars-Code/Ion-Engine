// Vision, 2D/3D Causal VAE, and Audio VAE (Conv1d / BigVGAN SnakeBeta) kernels.

#include <cuda_bf16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float groupnorm_sum(float value, float* partials) {
    uint32_t lane = threadIdx.x % 32;
    uint32_t warp = threadIdx.x / 32;
    for (uint32_t offset = 16; offset != 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < blockDim.x / 32 ? partials[lane] : 0.0f;
        for (uint32_t offset = 16; offset != 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) partials[0] = value;
    }
    __syncthreads();
    return partials[0];
}

// GroupNorm on `[C, T, H, W]` with optional per-frame temporal isolation
// (`t_isolated != 0` matches MiniMax-H3 `use_t_isolated_gn`) and optional fused SiLU.
// One CTA per `(group, t_slice)` when `t_isolated != 0`, or per `group` when `t_isolated == 0`.
extern "C" __global__ void ion_groupnorm_3d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t c,
    uint32_t t_dim,
    uint32_t h,
    uint32_t w,
    uint32_t groups,
    float eps,
    uint32_t t_isolated,
    uint32_t apply_silu
) {
    uint32_t g = blockIdx.x;
    uint32_t t_idx = t_isolated ? blockIdx.y : 0u;
    if (g >= groups) return;

    uint32_t c_per_g = c / groups;
    uint32_t c_start = g * c_per_g;
    uint32_t t_start = t_isolated ? t_idx : 0u;
    uint64_t hw = static_cast<uint64_t>(h) * w;
    uint64_t thw = static_cast<uint64_t>(t_dim) * hw;
    uint64_t channel_span = t_isolated ? hw : thw;
    uint64_t count = static_cast<uint64_t>(c_per_g) * channel_span;
    uint64_t start = static_cast<uint64_t>(c_start) * thw + static_cast<uint64_t>(t_start) * hw;

    extern __shared__ float smem[];
    float* s_sum = smem;
    float* s_sq  = smem + blockDim.x;

    float sum = 0.0f;
    for (uint64_t i = threadIdx.x; i < count; i += blockDim.x) {
        uint64_t pos = start + (i / channel_span) * thw + i % channel_span;
        sum += x[pos];
    }
    s_sum[threadIdx.x] = sum;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float mean = s_sum[0] / static_cast<float>(count);
    float sq = 0.0f;
    for (uint64_t i = threadIdx.x; i < count; i += blockDim.x) {
        uint64_t pos = start + (i / channel_span) * thw + i % channel_span;
        float centered = x[pos] - mean;
        sq += centered * centered;
    }
    s_sq[threadIdx.x] = sq;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sq[threadIdx.x] += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float var = s_sq[0] / static_cast<float>(count);
    float inv_std = rsqrtf(var + eps);

    for (uint64_t i = threadIdx.x; i < count; i += blockDim.x) {
        uint32_t ch = c_start + static_cast<uint32_t>(i / channel_span);
        uint64_t pos = start + (i / channel_span) * thw + i % channel_span;
        float y = (x[pos] - mean) * inv_std;
        if (weight) y *= weight[ch];
        if (bias)   y += bias[ch];
        if (apply_silu) y = silu_f32(y);
        out[pos] = y;
    }
}


extern "C" __global__ void ion_spatial_groupnorm_moments_f32(
    const float* x,
    float2* partials,
    uint32_t group_elements,
    uint32_t chunks,
    uint32_t chunk
) {
    uint32_t group = blockIdx.y;
    uint32_t begin = blockIdx.x * chunk;
    uint32_t size = min(group_elements - begin, chunk);
    x += static_cast<uint64_t>(group) * group_elements + begin;
    __shared__ float means[8];
    __shared__ float variances[8];
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < size; i += blockDim.x) sum += x[i];
    float mean = groupnorm_sum(sum, means) / static_cast<float>(size);
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < size; i += blockDim.x) {
        float value = x[i] - mean;
        sum_sq = fmaf(value, value, sum_sq);
    }
    float var_sum = groupnorm_sum(sum_sq, variances);
    if (threadIdx.x == 0) partials[group * chunks + blockIdx.x] = make_float2(mean, var_sum);
}

extern "C" __global__ void ion_spatial_groupnorm_reduce_f32(
    float2* partials,
    uint32_t group_elements,
    uint32_t chunks,
    uint32_t chunk,
    float eps
) {
    uint32_t group = blockIdx.x;
    uint32_t offset = group * chunks;
    __shared__ float means[8];
    __shared__ float variances[8];
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < chunks; i += blockDim.x) {
        float size = static_cast<float>(min(group_elements - i * chunk, chunk));
        sum += partials[offset + i].x * size;
    }
    float mean = groupnorm_sum(sum, means) / static_cast<float>(group_elements);
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < chunks; i += blockDim.x) {
        float size = static_cast<float>(min(group_elements - i * chunk, chunk));
        float2 partial = partials[offset + i];
        float delta = partial.x - mean;
        sum_sq += fmaf(size, delta * delta, partial.y);
    }
    float variance = groupnorm_sum(sum_sq, variances) / static_cast<float>(group_elements);
    if (threadIdx.x == 0) partials[offset] = make_float2(mean, rsqrtf(variance + eps));
}

extern "C" __global__ void ion_spatial_groupnorm_apply_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    const float2* stats,
    uint32_t hw,
    uint32_t c_per_group,
    uint32_t chunks,
    uint32_t apply_silu
) {
    uint32_t c = blockIdx.y;
    uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= hw) return;
    uint64_t index = static_cast<uint64_t>(c) * hw + pos;
    float2 n = stats[(c / c_per_group) * chunks];
    float value = (x[index] - n.x) * n.y;
    if (weight) value *= weight[c];
    if (bias) value += bias[c];
    if (apply_silu) value = silu_f32(value);
    out[index] = value;
}

// Channel-axis RMSNorm (`AutoencoderKLQwenImage21` `RMS_norm`: `x / rms(x, dim=C) * gamma`).
// Layout `[C, T, H, W]`, one thread per `(t, h, w)` voxel.
extern "C" __global__ void ion_channel_rmsnorm_3d_f32(
    const float* x,
    const float* gamma,
    float* out,
    uint32_t c,
    uint32_t spatial_voxels,
    float eps,
    uint32_t apply_silu
) {
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= spatial_voxels) return;

    float ss = 0.0f;
    for (uint32_t ch = 0; ch < c; ++ch) {
        float val = x[static_cast<uint64_t>(ch) * spatial_voxels + v];
        ss += val * val;
    }
    float scale = rsqrtf(ss / static_cast<float>(c) + eps);
    for (uint32_t ch = 0; ch < c; ++ch) {
        uint64_t pos = static_cast<uint64_t>(ch) * spatial_voxels + v;
        float y = x[pos] * scale * gamma[ch];
        if (apply_silu) y = silu_f32(y);
        out[pos] = y;
    }
}

// General 3D Convolution (covers 2D with kt=1 and causal 3D with causal_t=1).
// Input `[cin, tin, hin, win]`, Weight `[cout, cin, kt, kh, kw]`, Bias `[cout]` (nullable),
// Output `[cout, tout, hout, wout]`.
// `pad_mode`: 0 = zero padding, 1 = spatial reflect padding.
extern "C" __global__ void ion_conv3d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t cin,
    uint32_t cout,
    uint32_t tin,
    uint32_t hin,
    uint32_t win,
    uint32_t tout,
    uint32_t hout,
    uint32_t wout,
    uint32_t kt,
    uint32_t kh,
    uint32_t kw,
    uint32_t st,
    uint32_t sh,
    uint32_t sw,
    uint32_t pt_left,
    uint32_t ph,
    uint32_t pw,
    uint32_t pad_mode
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(cout) * tout * hout * wout;
    if (idx >= total) return;

    uint64_t rem = idx;
    uint32_t ow = static_cast<uint32_t>(rem % wout); rem /= wout;
    uint32_t oh = static_cast<uint32_t>(rem % hout); rem /= hout;
    uint32_t ot = static_cast<uint32_t>(rem % tout); rem /= tout;
    uint32_t oc = static_cast<uint32_t>(rem);

    float acc = bias ? bias[oc] : 0.0f;
    uint64_t w_oc_stride = static_cast<uint64_t>(cin) * kt * kh * kw;
    uint64_t x_c_stride = static_cast<uint64_t>(tin) * hin * win;
    uint64_t x_t_stride = static_cast<uint64_t>(hin) * win;

    for (uint32_t ic = 0; ic < cin; ++ic) {
        const float* x_ic = x + static_cast<uint64_t>(ic) * x_c_stride;
        const float* w_base = weight + static_cast<uint64_t>(oc) * w_oc_stride
                            + static_cast<uint64_t>(ic) * kt * kh * kw;
        for (uint32_t dt = 0; dt < kt; ++dt) {
            int it = static_cast<int>(ot * st + dt) - static_cast<int>(pt_left);
            if (it < 0 || it >= static_cast<int>(tin)) continue;
            for (uint32_t dh = 0; dh < kh; ++dh) {
                int ih = static_cast<int>(oh * sh + dh) - static_cast<int>(ph);
                if (pad_mode == 1) {
                    if (ih < 0) ih = -ih;
                    if (ih >= static_cast<int>(hin)) ih = 2 * static_cast<int>(hin) - 2 - ih;
                }
                if (ih < 0 || ih >= static_cast<int>(hin)) continue;
                for (uint32_t dw = 0; dw < kw; ++dw) {
                    int iw = static_cast<int>(ow * sw + dw) - static_cast<int>(pw);
                    if (pad_mode == 1) {
                        if (iw < 0) iw = -iw;
                        if (iw >= static_cast<int>(win)) iw = 2 * static_cast<int>(win) - 2 - iw;
                    }
                    if (iw < 0 || iw >= static_cast<int>(win)) continue;
                    float xv = x_ic[static_cast<uint64_t>(it) * x_t_stride
                                  + static_cast<uint64_t>(ih) * win + iw];
                    float wv = w_base[(dt * kh + dh) * kw + dw];
                    acc += xv * wv;
                }
            }
        }
    }
    out[idx] = acc;
}

// Nearest-neighbor 3D upsample `[C, T, H, W]` -> `[C, T*ft, H*fh, W*fw]`.
extern "C" __global__ void ion_upsample_nearest_3d_f32(
    const float* x,
    float* out,
    uint32_t c,
    uint32_t tin,
    uint32_t hin,
    uint32_t win,
    uint32_t ft,
    uint32_t fh,
    uint32_t fw
) {
    uint32_t tout = tin * ft;
    uint32_t hout = hin * fh;
    uint32_t wout = win * fw;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(c) * tout * hout * wout;
    if (idx >= total) return;

    uint64_t rem = idx;
    uint32_t ow = static_cast<uint32_t>(rem % wout); rem /= wout;
    uint32_t oh = static_cast<uint32_t>(rem % hout); rem /= hout;
    uint32_t ot = static_cast<uint32_t>(rem % tout); rem /= tout;
    uint32_t ch = static_cast<uint32_t>(rem);

    uint64_t src = ((static_cast<uint64_t>(ch) * tin + (ot / ft)) * hin + (oh / fh)) * win + (ow / fw);
    out[idx] = x[src];
}

// General 1D convolution `[Cin, Lin]` -> `[Cout, Lout]` with dilation (for Audio VAE BigVGAN).
extern "C" __global__ void ion_conv1d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t cin,
    uint32_t cout,
    uint32_t lin,
    uint32_t lout,
    uint32_t k,
    uint32_t stride,
    uint32_t pad,
    uint32_t dilation
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(cout) * lout;
    if (idx >= total) return;
    x += static_cast<uint64_t>(blockIdx.y) * cin * lin;
    out += blockIdx.y * total;

    uint32_t oc = static_cast<uint32_t>(idx / lout);
    uint32_t ol = static_cast<uint32_t>(idx % lout);
    float acc = bias ? bias[oc] : 0.0f;

    for (uint32_t ic = 0; ic < cin; ++ic) {
        const float* x_ic = x + static_cast<uint64_t>(ic) * lin;
        const float* w_base = weight + (static_cast<uint64_t>(oc) * cin + ic) * k;
        for (uint32_t dk = 0; dk < k; ++dk) {
            int il = static_cast<int>(ol * stride + dk * dilation) - static_cast<int>(pad);
            if (il >= 0 && il < static_cast<int>(lin)) {
                acc += x_ic[il] * w_base[dk];
            }
        }
    }
    out[idx] = acc;
}

// General 1D transposed convolution `[Cin, Lin]` -> `[Cout, Lout]` (BigVGAN upsampler).
// Weight layout `[Cin, Cout, K]`.
extern "C" __global__ void ion_conv_transpose1d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t cin,
    uint32_t cout,
    uint32_t lin,
    uint32_t lout,
    uint32_t k,
    uint32_t stride,
    uint32_t pad
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(cout) * lout;
    if (idx >= total) return;
    x += static_cast<uint64_t>(blockIdx.y) * cin * lin;
    out += blockIdx.y * total;

    uint32_t oc = static_cast<uint32_t>(idx / lout);
    uint32_t ol = static_cast<uint32_t>(idx % lout);
    float acc = bias ? bias[oc] : 0.0f;

    uint32_t target = ol + pad;
    for (uint32_t dk = 0; dk < k; ++dk) {
        if (target < dk) continue;
        uint32_t num = target - dk;
        if (num % stride != 0) continue;
        uint32_t il = num / stride;
        if (il >= lin) continue;
        for (uint32_t ic = 0; ic < cin; ++ic) {
            float xv = x[static_cast<uint64_t>(ic) * lin + il];
            float wv = weight[(static_cast<uint64_t>(ic) * cout + oc) * k + dk];
            acc += xv * wv;
        }
    }
    out[idx] = acc;
}


template<bool Transpose>
__device__ void audio_conv1d_gemm(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t cin,
    uint32_t cout,
    uint32_t lin,
    uint32_t lout,
    uint32_t k,
    uint32_t stride,
    uint32_t pad,
    uint32_t dilation
) {
    namespace wmma = nvcuda::wmma;
    constexpr uint32_t tile = 32;
    constexpr uint32_t mma_k = 16;
    uint32_t phase = Transpose ? blockIdx.z % stride : 0;
    uint32_t batch = Transpose ? blockIdx.z / stride : blockIdx.z;
    uint32_t step = Transpose ? stride : 1;
    uint32_t first_row = blockIdx.x * tile;
    uint32_t first_col = blockIdx.y * tile;
    if (first_row * step + phase >= lout) return;
    x += static_cast<uint64_t>(batch) * cin * lin;
    out += static_cast<uint64_t>(batch) * cout * lout;
    uint32_t taps = Transpose ? (k + stride - 1) / stride : k;
    uint32_t phases = Transpose ? (phase + pad) % stride : 0;
    int input_offset = Transpose ? static_cast<int>((phase + pad) / stride) : 0;
    uint32_t reduction = cin * taps;
    uint32_t warp = threadIdx.x / 32;
    uint32_t warp_row = (warp / 2) * 16;
    uint32_t warp_col = (warp % 2) * 16;

    __shared__ __align__(32) __nv_bfloat16 input_hi[tile * tile];
    __shared__ __align__(32) __nv_bfloat16 input_lo[tile * tile];
    __shared__ __align__(32) __nv_bfloat16 weight_hi[tile * tile];
    __shared__ __align__(32) __nv_bfloat16 weight_lo[tile * tile];
    __shared__ __align__(32) float result[tile * tile];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, correction;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fill_fragment(correction, 0.0f);
    for (uint32_t start = 0; start < reduction; start += tile) {
        for (uint32_t i = threadIdx.x; i < tile * tile; i += blockDim.x) {
            uint32_t row = first_row + i % tile;
            uint32_t ki = start + i / tile;
            uint32_t col = first_col + i / tile;
            uint32_t kw = start + i % tile;
            float a = 0.0f;
            float b = 0.0f;
            if (ki < reduction) {
                int il = Transpose
                    ? static_cast<int>(row) + input_offset - static_cast<int>(ki % taps)
                    : static_cast<int>(row * stride + (ki % taps) * dilation) - static_cast<int>(pad);
                if (il >= 0 && il < static_cast<int>(lin)) {
                    a = x[static_cast<uint64_t>(ki / taps) * lin + il];
                }
            }
            if (col < cout && kw < reduction) {
                if (Transpose) {
                    uint32_t dk = phases + (kw % taps) * stride;
                    if (dk < k) b = weight[(static_cast<uint64_t>(kw / taps) * cout + col) * k + dk];
                } else {
                    b = weight[static_cast<uint64_t>(col) * reduction + kw];
                }
            }
            auto ah = __float2bfloat16(a);
            auto bh = __float2bfloat16(b);
            input_hi[i] = ah;
            input_lo[i] = __float2bfloat16(a - __bfloat162float(ah));
            weight_hi[i] = bh;
            weight_lo[i] = __float2bfloat16(b - __bfloat162float(bh));
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0; kk < tile; kk += mma_k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> ah, al;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bh, bl;
            wmma::load_matrix_sync(ah, input_hi + kk * tile + warp_row, tile);
            wmma::load_matrix_sync(al, input_lo + kk * tile + warp_row, tile);
            wmma::load_matrix_sync(bh, weight_hi + warp_col * tile + kk, tile);
            wmma::load_matrix_sync(bl, weight_lo + warp_col * tile + kk, tile);
            wmma::mma_sync(acc, ah, bh, acc);
            wmma::mma_sync(correction, al, bh, correction);
            wmma::mma_sync(correction, ah, bl, correction);
        }
        __syncthreads();
    }
    for (uint32_t i = 0; i < acc.num_elements; ++i) acc.x[i] += correction.x[i];
    wmma::store_matrix_sync(result + warp_col * tile + warp_row, acc, tile, wmma::mem_col_major);
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < tile * tile; i += blockDim.x) {
        uint32_t row = (first_row + i % tile) * step + phase;
        uint32_t col = first_col + i / tile;
        if (row < lout && col < cout) {
            out[static_cast<uint64_t>(col) * lout + row] = result[i] + (bias ? bias[col] : 0.0f);
        }
    }
}

extern "C" __global__ void ion_audio_conv1d_mma_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t cin,
    uint32_t cout,
    uint32_t lin,
    uint32_t lout,
    uint32_t k,
    uint32_t stride,
    uint32_t pad,
    uint32_t dilation,
    uint32_t transpose
) {
    if (transpose) {
        audio_conv1d_gemm<true>(x, weight, bias, out, cin, cout, lin, lout, k, stride, pad, dilation);
    } else {
        audio_conv1d_gemm<false>(x, weight, bias, out, cin, cout, lin, lout, k, stride, pad, dilation);
    }
}

// BigVGAN SnakeBeta log-scale activation: `x + exp(-beta) * sin^2(exp(alpha) * x)`.
extern "C" __global__ void ion_snake_beta_f32(
    const float* x,
    const float* alpha,
    const float* beta,
    float* out,
    uint32_t channels,
    uint32_t length
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(channels) * length;
    if (idx >= total) return;
    uint32_t c = static_cast<uint32_t>(idx / length);
    float a = expf(alpha[c]);
    float inv_b = expf(-beta[c]);
    idx += blockIdx.y * total;
    float xv = x[idx];
    float s = sinf(a * xv);
    out[idx] = xv + inv_b * s * s;
}

// BigVGAN Activation1d stage 1: 2x Kaiser-windowed FIR upsample (12-tap `filter`)
// followed by log-scale SnakeBeta on `[channels, length]` -> `[channels, 2 * length]`.
extern "C" __global__ void ion_upsample_snake_beta_f32(
    const float* x,
    const float* filter,
    const float* alpha,
    const float* beta,
    float* up,
    uint32_t channels,
    uint32_t length
) {
    uint32_t out_len = length * 2u;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(channels) * out_len;
    if (idx >= total) return;

    uint32_t c = static_cast<uint32_t>(idx / out_len);
    int u = static_cast<int>(idx % out_len);
    int q = u >> 1;
    const float* row = x + (static_cast<uint64_t>(blockIdx.y) * channels + c) * length;
    int max_i = static_cast<int>(length) - 1;

    float sum = 0.0f;
    if ((u & 1) == 0) {
        for (int k = 0; k < 6; ++k) {
            int f = 2 * k + 1;
            int src = min(max(q + (5 - f) / 2, 0), max_i);
            sum = fmaf(row[src], filter[f], sum);
        }
    } else {
        for (int k = 0; k < 6; ++k) {
            int src = min(max(q + 3 - k, 0), max_i);
            sum = fmaf(row[src], filter[2 * k], sum);
        }
    }

    float val = sum * 2.0f;
    float a = expf(alpha[c]);
    float inv_b = expf(-beta[c]);
    float s = sinf(a * val);
    up[idx + blockIdx.y * total] = val + inv_b * s * s;
}

// BigVGAN Activation1d stage 2: 2x Kaiser-windowed low-pass FIR downsample (12-tap `filter`)
// on `[channels, 2 * length]` -> `[channels, length]`.
extern "C" __global__ void ion_downsample_1d_f32(
    const float* up,
    const float* filter,
    float* out,
    uint32_t channels,
    uint32_t length
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(channels) * length;
    if (idx >= total) return;

    uint32_t c = static_cast<uint32_t>(idx / length);
    int q = static_cast<int>(idx % length);
    int up_len = static_cast<int>(length * 2u);
    int max_i = up_len - 1;
    const float* row = up + (static_cast<uint64_t>(blockIdx.y) * channels + c) * up_len;

    float sum = 0.0f;
    for (int f = 0; f < 12; ++f) {
        int src = min(max(2 * q + f - 5, 0), max_i);
        sum = fmaf(row[src], filter[f], sum);
    }
    out[idx + blockIdx.y * total] = sum;
}

// Elementwise FP32 vector add `out[i] = a[i] + b[i]` (eliminates host roundtrips in VAE).
extern "C" __global__ void ion_add_f32(
    const float* a,
    const float* b,
    float* out,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

// 2D im2col converting `[cin, hin, win]` F32 into row-major `[pix_count, cin * k * k]` BF16
// for Tensor-Core cuBLASLt convolution over pixels `[pix_offset .. pix_offset + pix_count)`.
extern "C" __global__ void ion_im2col_2d_f32_to_bf16(
    const float* x,
    __nv_bfloat16* col,
    uint32_t cin,
    uint32_t hin,
    uint32_t win,
    uint32_t k,
    uint32_t stride,
    uint32_t pad,
    uint32_t wout,
    uint32_t pix_offset,
    uint32_t pix_count
) {
    uint32_t kk = k * k;
    uint32_t k_dim = cin * kk;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(pix_count) * k_dim;
    if (idx >= total) return;

    uint32_t local_p = static_cast<uint32_t>(idx / k_dim);
    uint32_t col_k = static_cast<uint32_t>(idx % k_dim);
    uint32_t global_p = pix_offset + local_p;
    uint32_t oy = global_p / wout;
    uint32_t ox = global_p % wout;

    uint32_t ic = col_k / kk;
    uint32_t rem = col_k % kk;
    uint32_t dh = rem / k;
    uint32_t dw = rem % k;

    int ih = static_cast<int>(oy * stride + dh) - static_cast<int>(pad);
    int iw = static_cast<int>(ox * stride + dw) - static_cast<int>(pad);
    float val = 0.0f;
    if (ih >= 0 && ih < static_cast<int>(hin) && iw >= 0 && iw < static_cast<int>(win)) {
        val = x[(static_cast<uint64_t>(ic) * hin + ih) * win + iw];
    }
    col[idx] = __float2bfloat16(val);
}

// Scatters row-major `[pix_count, cout]` BF16 GEMM output into `[cout, total_hw]` F32
// at pixel offset `pix_offset`.
extern "C" __global__ void ion_bf16_hwc_to_chw_f32(
    const __nv_bfloat16* src,
    float* dst,
    uint32_t cout,
    uint32_t total_hw,
    uint32_t pix_offset,
    uint32_t pix_count
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(pix_count) * cout;
    if (idx >= total) return;

    uint32_t local_p = static_cast<uint32_t>(idx / cout);
    uint32_t oc = static_cast<uint32_t>(idx % cout);
    uint64_t dst_idx = static_cast<uint64_t>(oc) * total_hw + (pix_offset + local_p);
    dst[dst_idx] = __bfloat162float(src[idx]);
}

extern "C" __global__ void ion_pack_spatial_qkv_bf16(
    const float* qkv,
    __nv_bfloat16* packed,
    uint32_t ch,
    uint32_t hw
) {
    __shared__ __nv_bfloat16 tile[32][33];
    uint64_t plane = static_cast<uint64_t>(ch) * hw;
    uint64_t stride = (plane + 127) & ~127ull;
    const float* src = qkv + blockIdx.z * plane;
    __nv_bfloat16* dst = packed + blockIdx.z * stride;
    uint32_t p = blockIdx.x * 32 + threadIdx.x;
    uint32_t c = blockIdx.y * 32 + threadIdx.y;

    for (uint32_t off = 0; off < 32; off += 8) {
        if (p < hw && c + off < ch) {
            uint64_t index = static_cast<uint64_t>(c + off) * hw + p;
            auto value = __float2bfloat16(src[index]);
            if (blockIdx.z == 2) dst[index] = value;
            else tile[threadIdx.y + off][threadIdx.x] = value;
        }
    }
    if (blockIdx.z == 2) return;
    __syncthreads();

    p = blockIdx.x * 32 + threadIdx.y;
    c = blockIdx.y * 32 + threadIdx.x;
    for (uint32_t off = 0; off < 32; off += 8) {
        if (p + off < hw && c < ch) {
            dst[static_cast<uint64_t>(p + off) * ch + c] = tile[threadIdx.x][threadIdx.y + off];
        }
    }
}

extern "C" __global__ void ion_avg_down_3d_single_frame_f32(
    const float* x,
    float* out,
    uint32_t in_c,
    uint32_t out_c,
    uint32_t h,
    uint32_t w,
    uint32_t factor_t,
    uint32_t factor_s
) {
    uint32_t oh = h / factor_s;
    uint32_t ow = w / factor_s;
    uint64_t spatial = static_cast<uint64_t>(oh) * ow;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= out_c * spatial) return;

    uint32_t c = static_cast<uint32_t>(idx / spatial);
    uint32_t oy = static_cast<uint32_t>(idx % spatial / ow);
    uint32_t ox = static_cast<uint32_t>(idx % ow);
    uint32_t square = factor_s * factor_s;
    uint32_t group = in_c * factor_t * square / out_c;
    float scale = 1.0f / static_cast<float>(group);
    float sum = 0.0f;
    for (uint32_t i = c * group; i < (c + 1) * group; ++i) {
        uint32_t t = i / square;
        if (t % factor_t != factor_t - 1) continue;
        uint32_t ic = t / factor_t;
        uint32_t dy = i / factor_s % factor_s;
        uint32_t dx = i % factor_s;
        uint64_t pos = (static_cast<uint64_t>(ic) * h + oy * factor_s + dy) * w + ox * factor_s + dx;
        sum = __fadd_rn(sum, __fmul_rn(x[pos], scale));
    }
    out[idx] = sum;
}

extern "C" __global__ void ion_pack_vision_qkv_d72_bf16(
    const __nv_bfloat16* qkv,
    const float* cos_table,
    const float* sin_table,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    uint32_t heads
) {
    uint32_t t = blockIdx.x / heads;
    uint32_t head = blockIdx.x % heads;
    uint32_t i = threadIdx.x;
    uint64_t dst = static_cast<uint64_t>(blockIdx.x) * 128;
    if (i >= 36) {
        auto zero = __float2bfloat16(0.0f);
        q[dst + i + 36] = q[dst + i + 64] = zero;
        k[dst + i + 36] = k[dst + i + 64] = zero;
        v[dst + i + 36] = v[dst + i + 64] = zero;
        return;
    }

    uint32_t dim = heads * 72;
    uint64_t src = static_cast<uint64_t>(t) * 3 * dim + head * 72 + i;
    uint64_t pos = static_cast<uint64_t>(t) * 36 + i;
    float c = cos_table[pos];
    float s = sin_table[pos];
    float q0 = __bfloat162float(qkv[src]);
    float q1 = __bfloat162float(qkv[src + 36]);
    float k0 = __bfloat162float(qkv[src + dim]);
    float k1 = __bfloat162float(qkv[src + dim + 36]);
    q[dst + i] = __float2bfloat16(q0 * c - q1 * s);
    q[dst + i + 36] = __float2bfloat16(q0 * s + q1 * c);
    k[dst + i] = __float2bfloat16(k0 * c - k1 * s);
    k[dst + i + 36] = __float2bfloat16(k0 * s + k1 * c);
    v[dst + i] = qkv[src + 2 * dim];
    v[dst + i + 36] = qkv[src + 2 * dim + 36];
}

extern "C" __global__ void ion_unpack_vision_heads_d72_bf16(
    const __nv_bfloat16* padded,
    __nv_bfloat16* out,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = padded[(idx / 72) * 128 + idx % 72];
}

extern "C" __global__ void ion_scaled_residual_add_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* proj,
    const __nv_bfloat16* scale,
    uint32_t dim,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float product = __bfloat162float(proj[idx]) * __bfloat162float(scale[idx % dim]);
    float scaled = __bfloat162float(__float2bfloat16(product));
    hidden[idx] = __float2bfloat16(__bfloat162float(hidden[idx]) + scaled);
}

// Single-head spatial self-attention on `[3 * ch, hw]` F32 -> `[ch, hw]` F32 (online softmax).
// One CTA per query pixel `i`, blockDim.x = 256, supports `ch <= 1280`.
extern "C" __global__ void ion_spatial_attn_f32(
    const float* qkv,
    float* out,
    uint32_t ch,
    uint32_t hw
) {
    uint32_t qi = blockIdx.x;
    if (qi >= hw) return;

    uint32_t tid = threadIdx.x;
    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_q = smem + 256;

    const float* q_ptr = qkv;
    const float* k_ptr = qkv + static_cast<uint64_t>(ch) * hw;
    const float* v_ptr = qkv + static_cast<uint64_t>(2u * ch) * hw;
    float scale = rsqrtf(static_cast<float>(ch));

    for (uint32_t c = tid; c < ch; c += 256u) {
        s_q[c] = q_ptr[static_cast<uint64_t>(c) * hw + qi] * scale;
    }
    __syncthreads();

    float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (uint32_t j = 0; j < hw; ++j) {
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < 5u; ++r) {
            uint32_t c = tid + r * 256u;
            if (c < ch) {
                partial += s_q[c] * k_ptr[static_cast<uint64_t>(c) * hw + j];
            }
        }
        s_red[tid] = partial;
        __syncthreads();
        for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        float score = s_red[0];
        __syncthreads();

        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        #pragma unroll
        for (uint32_t r = 0; r < 5u; ++r) {
            uint32_t c = tid + r * 256u;
            if (c < ch) {
                acc[r] = acc[r] * alpha + p * v_ptr[static_cast<uint64_t>(c) * hw + j];
            }
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < 5u; ++r) {
        uint32_t c = tid + r * 256u;
        if (c < ch) {
            out[static_cast<uint64_t>(c) * hw + qi] = acc[r] * inv_l;
        }
    }
}

// Elementwise FP32 scaled accumulate: `dst[i] += scale * src[i]`.
extern "C" __global__ void ion_scale_add_f32(
    const float* src,
    float* dst,
    float scale,
    uint64_t n
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = fmaf(src[idx], scale, dst[idx]);
    }
}

// GPU `QwenImage21DupUp3D(first_chunk = true)` shortcut for single-image decode.
// Input `[in_c, h, w]`, Output `[out_c, h * factor_s, w * factor_s]`.
extern "C" __global__ void ion_dup_up_3d_first_chunk_f32(
    const float* x,
    float* out,
    uint32_t in_c,
    uint32_t out_c,
    uint32_t h,
    uint32_t w,
    uint32_t factor_t,
    uint32_t factor_s
) {
    uint32_t oh = h * factor_s;
    uint32_t ow = w * factor_s;
    uint64_t total = static_cast<uint64_t>(out_c) * oh * ow;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    uint32_t x_pos = static_cast<uint32_t>(idx % ow);
    uint64_t rem = idx / ow;
    uint32_t y_pos = static_cast<uint32_t>(rem % oh);
    uint32_t oc = static_cast<uint32_t>(rem / oh);

    uint32_t hy = y_pos / factor_s;
    uint32_t dy = y_pos % factor_s;
    uint32_t hx = x_pos / factor_s;
    uint32_t dx = x_pos % factor_s;

    uint32_t factor = factor_t * factor_s * factor_s;
    uint32_t repeats = (out_c * factor) / in_c;
    uint32_t ft = factor_t - 1u;
    uint32_t k = (((oc * factor_t) + ft) * factor_s + dy) * factor_s + dx;
    uint32_t ic = k / repeats;

    out[idx] = x[(static_cast<uint64_t>(ic) * h + hy) * w + hx];
}

// Splits `[tokens, 3 * dim]` BF16 into `q`, `k`, `v` each `[tokens, dim]` BF16 on GPU.
extern "C" __global__ void ion_split_qkv_rows_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    uint32_t tokens,
    uint32_t dim
) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * dim;
    if (idx >= total) return;

    uint32_t t = static_cast<uint32_t>(idx / dim);
    uint32_t d = static_cast<uint32_t>(idx % dim);
    uint64_t base = static_cast<uint64_t>(t) * (3u * dim) + d;
    q[idx] = qkv[base];
    k[idx] = qkv[base + dim];
    v[idx] = qkv[base + 2u * dim];
}

// Splits `[tokens, heads, 3, head_dim]` BF16 into `q`, `k`, `v` each `[tokens, heads * head_dim]` BF16.
extern "C" __global__ void ion_split_qkv_per_head_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    __nv_bfloat16* v,
    uint32_t tokens,
    uint32_t heads,
    uint32_t head_dim
) {
    uint32_t dim = heads * head_dim;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(tokens) * dim;
    if (idx >= total) return;

    uint32_t t = static_cast<uint32_t>(idx / dim);
    uint32_t rem = static_cast<uint32_t>(idx % dim);
    uint32_t h = rem / head_dim;
    uint32_t hd = rem % head_dim;
    uint64_t base = (static_cast<uint64_t>(t) * heads + h) * (3u * head_dim) + hd;
    q[idx] = qkv[base];
    k[idx] = qkv[base + head_dim];
    v[idx] = qkv[base + 2u * head_dim];
}
