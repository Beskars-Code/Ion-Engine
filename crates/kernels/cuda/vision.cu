// Vision, 2D/3D Causal VAE, and Audio VAE (Conv1d / BigVGAN SnakeBeta) kernels.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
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
    uint32_t t_end   = t_isolated ? (t_idx + 1u) : t_dim;
    uint64_t hw = static_cast<uint64_t>(h) * w;
    uint64_t thw = static_cast<uint64_t>(t_dim) * hw;
    uint64_t count = static_cast<uint64_t>(c_per_g) * (t_end - t_start) * hw;

    extern __shared__ float smem[];
    float* s_sum = smem;
    float* s_sq  = smem + blockDim.x;

    float sum = 0.0f;
    float sq  = 0.0f;
    for (uint64_t i = threadIdx.x; i < count; i += blockDim.x) {
        uint64_t rem = i;
        uint32_t loc_c = static_cast<uint32_t>(rem / ((t_end - t_start) * hw));
        rem -= static_cast<uint64_t>(loc_c) * (t_end - t_start) * hw;
        uint32_t loc_t = static_cast<uint32_t>(rem / hw);
        uint64_t pix = rem - static_cast<uint64_t>(loc_t) * hw;
        uint64_t pos = static_cast<uint64_t>(c_start + loc_c) * thw
                     + static_cast<uint64_t>(t_start + loc_t) * hw + pix;
        float v = x[pos];
        sum += v;
        sq  += v * v;
    }
    s_sum[threadIdx.x] = sum;
    s_sq[threadIdx.x]  = sq;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sq[threadIdx.x]  += s_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float mean = s_sum[0] / static_cast<float>(count);
    float var  = fmaxf(s_sq[0] / static_cast<float>(count) - mean * mean, 0.0f);
    float inv_std = rsqrtf(var + eps);

    for (uint64_t i = threadIdx.x; i < count; i += blockDim.x) {
        uint64_t rem = i;
        uint32_t loc_c = static_cast<uint32_t>(rem / ((t_end - t_start) * hw));
        rem -= static_cast<uint64_t>(loc_c) * (t_end - t_start) * hw;
        uint32_t loc_t = static_cast<uint32_t>(rem / hw);
        uint64_t pix = rem - static_cast<uint64_t>(loc_t) * hw;
        uint32_t ch = c_start + loc_c;
        uint64_t pos = static_cast<uint64_t>(ch) * thw
                     + static_cast<uint64_t>(t_start + loc_t) * hw + pix;
        float y = (x[pos] - mean) * inv_std;
        if (weight) y *= weight[ch];
        if (bias)   y += bias[ch];
        if (apply_silu) y = silu_f32(y);
        out[pos] = y;
    }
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

// Channel-axis LayerNorm (TRELLIS `ChannelLayerNorm32`: mean and variance over C per voxel,
// affine `weight[C]` / `bias[C]`). Layout `[C, T, H, W]`, one thread per `(t, h, w)` voxel.
extern "C" __global__ void ion_channel_layernorm_3d_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint32_t c,
    uint32_t spatial_voxels,
    float eps,
    uint32_t apply_silu
) {
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= spatial_voxels) return;

    float sum = 0.0f;
    float sq = 0.0f;
    for (uint32_t ch = 0; ch < c; ++ch) {
        float val = x[static_cast<uint64_t>(ch) * spatial_voxels + v];
        sum += val;
        sq += val * val;
    }
    float mean = sum / static_cast<float>(c);
    float var = fmaxf(sq / static_cast<float>(c) - mean * mean, 0.0f);
    float inv_std = rsqrtf(var + eps);
    for (uint32_t ch = 0; ch < c; ++ch) {
        uint64_t pos = static_cast<uint64_t>(ch) * spatial_voxels + v;
        float y = (x[pos] - mean) * inv_std * weight[ch] + bias[ch];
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
    const float* row = x + static_cast<uint64_t>(c) * length;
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
    up[idx] = val + inv_b * s * s;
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
    const float* row = up + static_cast<uint64_t>(c) * up_len;

    float sum = 0.0f;
    for (int f = 0; f < 12; ++f) {
        int src = min(max(2 * q + f - 5, 0), max_i);
        sum = fmaf(row[src], filter[f], sum);
    }
    out[idx] = sum;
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
