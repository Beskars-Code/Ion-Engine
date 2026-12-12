use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::Conv3dArgs;

use crate::error::{EngineError, Result};
use crate::media::streaming::GpuBuffer;
use crate::media::vae_weights::VaeWeights;

pub(super) struct Conv2d {
    pub channels: [usize; 2],
    pub input: [usize; 2],
    pub output: [usize; 2],
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        weights: &VaeWeights,
        prefix: &str,
        x_ptr: DevicePtr,
        out_ptr: DevicePtr,
        scratch: Option<impl FnOnce(usize, usize) -> Result<(DevicePtr, DevicePtr)>>,
    ) -> Result<()> {
        let [cin, cout] = self.channels;
        let [hin, win] = self.input;
        let [hout, wout] = self.output;
        let (k, stride, pad) = (self.kernel, self.stride, self.padding);
        let k_dim = cin.checked_mul(k).and_then(|n| n.checked_mul(k));
        let (k_dim, expected_w) = k_dim
            .and_then(|n| cout.checked_mul(n).map(|w| (n, w)))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "VAE conv2d weight size overflow".into(),
            })?;
        let bias = weights.optional_f32(&format!("{prefix}.bias"), cout)?;

        if let Some(scratch) = scratch
            && cout >= 8
            && cout % 8 == 0
            && k_dim % 8 == 0
        {
            let wt = weights.bf16(&format!("{prefix}.weight"), expected_w)?;
            let chunk = self.chunk();
            let (col, y) = scratch(chunk * k_dim * 2, chunk * cout * 2)?;
            self.run_bf16(
                ops,
                linear,
                stream,
                x_ptr,
                out_ptr,
                wt.ptr(),
                bias.as_ref().map(|buffer| buffer.ptr()),
                chunk,
                col,
                y,
            )?;
            return Ok(());
        }

        let wt = weights.f32(&format!("{prefix}.weight"), expected_w)?;
        unsafe {
            ops.conv3d_f32(
                stream,
                &Conv3dArgs {
                    x: x_ptr,
                    weight: wt.ptr(),
                    bias: bias.as_ref().map(|b| b.ptr()),
                    out: out_ptr,
                    cin: cin as u32,
                    cout: cout as u32,
                    tin: 1,
                    hin: hin as u32,
                    win: win as u32,
                    tout: 1,
                    hout: hout as u32,
                    wout: wout as u32,
                    kt: 1,
                    kh: k as u32,
                    kw: k as u32,
                    st: 1,
                    sh: stride as u32,
                    sw: stride as u32,
                    pt_left: 0,
                    ph: pad as u32,
                    pw: pad as u32,
                    reflect_spatial: false,
                },
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_bf16_sync(
        self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        input: DevicePtr,
        out: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
    ) -> Result<()> {
        let chunk = self.chunk();
        let col = GpuBuffer::alloc(chunk * self.channels[0] * self.kernel * self.kernel * 2)?;
        let y = GpuBuffer::alloc(chunk * self.channels[1] * 2)?;
        self.run_bf16(
            ops,
            linear,
            stream,
            input,
            out,
            weight,
            Some(bias),
            chunk,
            col.ptr(),
            y.ptr(),
        )?;
        stream.synchronize()?;
        Ok(())
    }

    fn chunk(&self) -> usize {
        let [cin, cout] = self.channels;
        let k_dim = cin * self.kernel * self.kernel;
        let [hout, wout] = self.output;
        ((64usize << 20) / (k_dim.max(cout) * 2)).clamp(1, hout * wout)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bf16(
        self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        x_ptr: DevicePtr,
        out_ptr: DevicePtr,
        weight: DevicePtr,
        bias: Option<DevicePtr>,
        pix_chunk: usize,
        col_ptr: DevicePtr,
        y_ptr: DevicePtr,
    ) -> Result<()> {
        let [cin, cout] = self.channels;
        let [hin, win] = self.input;
        let [hout, wout] = self.output;
        let (k, stride, pad) = (self.kernel, self.stride, self.padding);
        let out_hw = hout * wout;
        let lin_w = MediaLinearWeight {
            out_features: cout,
            in_features: cin * k * k,
            data: weight,
            bias_bf16: None,
            bias_f32: bias,
            encoding: MediaWeightEncoding::Bf16,
        };
        let mut pix_off = 0usize;
        while pix_off < out_hw {
            let count = (out_hw - pix_off).min(pix_chunk);
            unsafe {
                ops.im2col_2d_f32_to_bf16(
                    stream,
                    x_ptr,
                    col_ptr,
                    cin as u32,
                    hin as u32,
                    win as u32,
                    k as u32,
                    stride as u32,
                    pad as u32,
                    wout as u32,
                    pix_off as u32,
                    count as u32,
                )?;
                linear.forward(ops, stream, &lin_w, col_ptr, y_ptr, count, &[])?;
                ops.bf16_hwc_to_chw_f32(
                    stream,
                    y_ptr,
                    out_ptr,
                    cout as u32,
                    out_hw as u32,
                    pix_off as u32,
                    count as u32,
                )?;
            }
            pix_off += count;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spatial_attention_bf16(
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    qkv: DevicePtr,
    out: DevicePtr,
    ch: usize,
    hw: usize,
    rows: usize,
    workspace: impl FnOnce(usize, usize) -> Result<(DevicePtr, DevicePtr)>,
) -> Result<()> {
    let plane_bytes = (hw * ch * 2).next_multiple_of(256);
    let score_bytes = (rows * hw * 2).next_multiple_of(256);
    let (packed, scratch) = workspace(3 * plane_bytes, score_bytes + rows * ch * 2)?;
    let k = packed.offset(plane_bytes);
    let vt = packed.offset(2 * plane_bytes);
    let tile_out = scratch.offset(score_bytes);
    let scale = 1.0 / (ch as f32).sqrt();
    unsafe {
        ops.pack_spatial_qkv_bf16(stream, qkv, packed, ch as u32, hw as u32)?;
        for first in (0..hw).step_by(rows) {
            let count = rows.min(hw - first);
            let q = packed.offset(first * ch * 2);
            linear
                .cublas()
                .gemm_bf16_tn(stream, hw, count, ch, k, q, scratch)?;
            ops.softmax_rows_bf16(stream, scratch, count as u32, hw as u32, scale)?;
            linear
                .cublas()
                .gemm_bf16_tn(stream, ch, count, hw, vt, scratch, tile_out)?;
            ops.bf16_hwc_to_chw_f32(
                stream,
                tile_out,
                out,
                ch as u32,
                hw as u32,
                first as u32,
                count as u32,
            )?;
        }
    }
    Ok(())
}
