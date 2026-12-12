//! Launch wrappers for `vision.cu` (2D/3D GroupNorm, channel RMSNorm, 3D Conv,
//! 3D nearest upsample, 1D Conv / ConvTranspose1d, BigVGAN SnakeBeta).

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::error::Result;

const BLOCK_1D: u32 = 256;

pub struct GroupNorm3dArgs {
    pub x: DevicePtr,
    pub weight: Option<DevicePtr>,
    pub bias: Option<DevicePtr>,
    pub out: DevicePtr,
    pub c: u32,
    pub t: u32,
    pub h: u32,
    pub w: u32,
    pub groups: u32,
    pub eps: f32,
    pub t_isolated: bool,
    pub apply_silu: bool,
}

pub struct Conv3dArgs {
    pub x: DevicePtr,
    pub weight: DevicePtr,
    pub bias: Option<DevicePtr>,
    pub out: DevicePtr,
    pub cin: u32,
    pub cout: u32,
    pub tin: u32,
    pub hin: u32,
    pub win: u32,
    pub tout: u32,
    pub hout: u32,
    pub wout: u32,
    pub kt: u32,
    pub kh: u32,
    pub kw: u32,
    pub st: u32,
    pub sh: u32,
    pub sw: u32,
    pub pt_left: u32,
    pub ph: u32,
    pub pw: u32,
    pub reflect_spatial: bool,
}

pub struct Conv1dArgs {
    pub x: DevicePtr,
    pub weight: DevicePtr,
    pub bias: Option<DevicePtr>,
    pub out: DevicePtr,
    pub cin: u32,
    pub cout: u32,
    pub lin: u32,
    pub lout: u32,
    pub k: u32,
    pub stride: u32,
    pub pad: u32,
    pub dilation: u32,
}

impl KernelOps {
    /// # Safety
    /// Buffers must match `[c, t, h, w]` F32 layout.
    pub unsafe fn groupnorm_3d_f32(&self, stream: &Stream, args: &GroupNorm3dArgs) -> Result<()> {
        let func = self.vision.function(c"ion_groupnorm_3d_f32")?;
        let (mut x, mut w, mut b, mut out) = (
            args.x.0,
            args.weight.map_or(0, |p| p.0),
            args.bias.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut c, mut t, mut h, mut wd, mut g, mut eps, mut ti, mut silu) = (
            args.c,
            args.t,
            args.h,
            args.w,
            args.groups,
            args.eps,
            u32::from(args.t_isolated),
            u32::from(args.apply_silu),
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut b).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut t).cast::<c_void>(),
            (&raw mut h).cast::<c_void>(),
            (&raw mut wd).cast::<c_void>(),
            (&raw mut g).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut ti).cast::<c_void>(),
            (&raw mut silu).cast::<c_void>(),
        ];
        let block = 256u32;
        let cfg = LaunchConfig {
            grid: [args.groups, if args.t_isolated { args.t } else { 1 }, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * 2 * 4,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must hold `[c, spatial_voxels]` F32 and `gamma[c]` F32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn channel_rmsnorm_3d_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        gamma: DevicePtr,
        out: DevicePtr,
        c: u32,
        spatial_voxels: u32,
        eps: f32,
        apply_silu: bool,
    ) -> Result<()> {
        let func = self.vision.function(c"ion_channel_rmsnorm_3d_f32")?;
        let (mut x_p, mut g_p, mut out_p) = (x.0, gamma.0, out.0);
        let (mut c, mut voxels, mut eps, mut silu) =
            (c, spatial_voxels, eps, u32::from(apply_silu));
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut g_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut voxels).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut silu).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [spatial_voxels.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x`/`out` hold `[c, spatial_voxels]` F32 and `weight`/`bias` hold `[c]` F32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn channel_layernorm_3d_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        c: u32,
        spatial_voxels: u32,
        eps: f32,
        apply_silu: bool,
    ) -> Result<()> {
        let func = self.vision.function(c"ion_channel_layernorm_3d_f32")?;
        let (mut x_p, mut w_p, mut b_p, mut out_p) = (x.0, weight.0, bias.0, out.0);
        let (mut c, mut voxels, mut eps, mut silu) =
            (c, spatial_voxels, eps, u32::from(apply_silu));
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut b_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut voxels).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut silu).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [spatial_voxels.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must match the F32 shapes specified in `Conv3dArgs`.
    pub unsafe fn conv3d_f32(&self, stream: &Stream, args: &Conv3dArgs) -> Result<()> {
        let func = self.vision.function(c"ion_conv3d_f32")?;
        let (mut x, mut w, mut b, mut out) = (
            args.x.0,
            args.weight.0,
            args.bias.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut cin, mut cout, mut tin, mut hin, mut win) =
            (args.cin, args.cout, args.tin, args.hin, args.win);
        let (mut tout, mut hout, mut wout) = (args.tout, args.hout, args.wout);
        let (mut kt, mut kh, mut kw) = (args.kt, args.kh, args.kw);
        let (mut st, mut sh, mut sw) = (args.st, args.sh, args.sw);
        let (mut pt, mut ph, mut pw, mut pm) = (
            args.pt_left,
            args.ph,
            args.pw,
            u32::from(args.reflect_spatial),
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut b).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut cin).cast::<c_void>(),
            (&raw mut cout).cast::<c_void>(),
            (&raw mut tin).cast::<c_void>(),
            (&raw mut hin).cast::<c_void>(),
            (&raw mut win).cast::<c_void>(),
            (&raw mut tout).cast::<c_void>(),
            (&raw mut hout).cast::<c_void>(),
            (&raw mut wout).cast::<c_void>(),
            (&raw mut kt).cast::<c_void>(),
            (&raw mut kh).cast::<c_void>(),
            (&raw mut kw).cast::<c_void>(),
            (&raw mut st).cast::<c_void>(),
            (&raw mut sh).cast::<c_void>(),
            (&raw mut sw).cast::<c_void>(),
            (&raw mut pt).cast::<c_void>(),
            (&raw mut ph).cast::<c_void>(),
            (&raw mut pw).cast::<c_void>(),
            (&raw mut pm).cast::<c_void>(),
        ];
        let total =
            (args.cout as u64) * (args.tout as u64) * (args.hout as u64) * (args.wout as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must match `[c, tin, hin, win]` and `[c, tin*ft, hin*fh, win*fw]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn upsample_nearest_3d_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        c: u32,
        tin: u32,
        hin: u32,
        win: u32,
        ft: u32,
        fh: u32,
        fw: u32,
    ) -> Result<()> {
        let func = self.vision.function(c"ion_upsample_nearest_3d_f32")?;
        let (mut x_p, mut out_p) = (x.0, out.0);
        let (mut c, mut tin, mut hin, mut win, mut ft, mut fh, mut fw) =
            (c, tin, hin, win, ft, fh, fw);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut tin).cast::<c_void>(),
            (&raw mut hin).cast::<c_void>(),
            (&raw mut win).cast::<c_void>(),
            (&raw mut ft).cast::<c_void>(),
            (&raw mut fh).cast::<c_void>(),
            (&raw mut fw).cast::<c_void>(),
        ];
        let total = (c as u64)
            * (tin as u64 * ft as u64)
            * (hin as u64 * fh as u64)
            * (win as u64 * fw as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must match `[cin, lin]` / `[cout, cin, k]` / `[cout, lout]`.
    pub unsafe fn conv1d_f32(&self, stream: &Stream, args: &Conv1dArgs) -> Result<()> {
        let func = self.vision.function(c"ion_conv1d_f32")?;
        let (mut x, mut w, mut b, mut out) = (
            args.x.0,
            args.weight.0,
            args.bias.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut cin, mut cout, mut lin, mut lout, mut k, mut s, mut p, mut d) = (
            args.cin,
            args.cout,
            args.lin,
            args.lout,
            args.k,
            args.stride,
            args.pad,
            args.dilation,
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut b).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut cin).cast::<c_void>(),
            (&raw mut cout).cast::<c_void>(),
            (&raw mut lin).cast::<c_void>(),
            (&raw mut lout).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut s).cast::<c_void>(),
            (&raw mut p).cast::<c_void>(),
            (&raw mut d).cast::<c_void>(),
        ];
        let total = (args.cout as u64) * (args.lout as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must match `[cin, lin]` / `[cin, cout, k]` / `[cout, lout]`.
    pub unsafe fn conv_transpose1d_f32(&self, stream: &Stream, args: &Conv1dArgs) -> Result<()> {
        let func = self.vision.function(c"ion_conv_transpose1d_f32")?;
        let (mut x, mut w, mut b, mut out) = (
            args.x.0,
            args.weight.0,
            args.bias.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut cin, mut cout, mut lin, mut lout, mut k, mut s, mut p) = (
            args.cin,
            args.cout,
            args.lin,
            args.lout,
            args.k,
            args.stride,
            args.pad,
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut b).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut cin).cast::<c_void>(),
            (&raw mut cout).cast::<c_void>(),
            (&raw mut lin).cast::<c_void>(),
            (&raw mut lout).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut s).cast::<c_void>(),
            (&raw mut p).cast::<c_void>(),
        ];
        let total = (args.cout as u64) * (args.lout as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x`/`out` hold `[channels, length]` F32; `alpha`/`beta` hold `[channels]` F32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn snake_beta_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        alpha: DevicePtr,
        beta: DevicePtr,
        out: DevicePtr,
        channels: u32,
        length: u32,
    ) -> Result<()> {
        let func = self.vision.function(c"ion_snake_beta_f32")?;
        let (mut x_p, mut a_p, mut b_p, mut out_p) = (x.0, alpha.0, beta.0, out.0);
        let (mut c, mut l) = (channels, length);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut a_p).cast::<c_void>(),
            (&raw mut b_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut l).cast::<c_void>(),
        ];
        let total = (channels as u64) * (length as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Alias-free BigVGAN `Activation1d`: 2x FIR upsample -> SnakeBeta -> 2x FIR downsample.
    ///
    /// # Safety
    /// `x`/`out` hold `[channels, length]` F32, `up_scratch` holds `[channels, 2 * length]` F32,
    /// `up_filter`/`down_filter` hold `[12]` F32, and `alpha`/`beta` hold `[channels]` F32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn antialias_snake_beta_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        up_filter: DevicePtr,
        down_filter: DevicePtr,
        alpha: DevicePtr,
        beta: DevicePtr,
        up_scratch: DevicePtr,
        out: DevicePtr,
        channels: u32,
        length: u32,
    ) -> Result<()> {
        let up_fn = self.vision.function(c"ion_upsample_snake_beta_f32")?;
        let (mut x_p, mut uf_p, mut a_p, mut b_p, mut up_p) =
            (x.0, up_filter.0, alpha.0, beta.0, up_scratch.0);
        let (mut c, mut l) = (channels, length);
        let mut up_params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut uf_p).cast::<c_void>(),
            (&raw mut a_p).cast::<c_void>(),
            (&raw mut b_p).cast::<c_void>(),
            (&raw mut up_p).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut l).cast::<c_void>(),
        ];
        let up_total = (channels as u64) * (length as u64) * 2;
        let up_cfg = LaunchConfig {
            grid: [up_total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { up_fn.launch(stream, up_cfg, &mut up_params)? };

        let dn_fn = self.vision.function(c"ion_downsample_1d_f32")?;
        let (mut up2_p, mut df_p, mut out_p) = (up_scratch.0, down_filter.0, out.0);
        let (mut c2, mut l2) = (channels, length);
        let mut dn_params = [
            (&raw mut up2_p).cast::<c_void>(),
            (&raw mut df_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut c2).cast::<c_void>(),
            (&raw mut l2).cast::<c_void>(),
        ];
        let dn_total = (channels as u64) * (length as u64);
        let dn_cfg = LaunchConfig {
            grid: [dn_total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { dn_fn.launch(stream, dn_cfg, &mut dn_params)? };
        Ok(())
    }

    /// # Safety
    /// `a`, `b`, and `out` hold at least `n` F32 values (`out` may alias `a` or `b`).
    pub unsafe fn add_f32(
        &self,
        stream: &Stream,
        a: DevicePtr,
        b: DevicePtr,
        out: DevicePtr,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_add_f32")?;
        let (mut a_p, mut b_p, mut out_p, mut n_val) = (a.0, b.0, out.0, n);
        let mut params = [
            (&raw mut a_p).cast::<c_void>(),
            (&raw mut b_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` holds `[cin, hin, win]` F32 and `col` holds `[pix_count, cin * k * k]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn im2col_2d_f32_to_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        col: DevicePtr,
        cin: u32,
        hin: u32,
        win: u32,
        k: u32,
        stride: u32,
        pad: u32,
        wout: u32,
        pix_offset: u32,
        pix_count: u32,
    ) -> Result<()> {
        if pix_count == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_im2col_2d_f32_to_bf16")?;
        let (mut x_p, mut col_p) = (x.0, col.0);
        let (
            mut cin,
            mut hin,
            mut win,
            mut k,
            mut stride,
            mut pad,
            mut wout,
            mut pix_offset,
            mut pix_count,
        ) = (
            cin, hin, win, k, stride, pad, wout, pix_offset, pix_count,
        );
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut col_p).cast::<c_void>(),
            (&raw mut cin).cast::<c_void>(),
            (&raw mut hin).cast::<c_void>(),
            (&raw mut win).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut stride).cast::<c_void>(),
            (&raw mut pad).cast::<c_void>(),
            (&raw mut wout).cast::<c_void>(),
            (&raw mut pix_offset).cast::<c_void>(),
            (&raw mut pix_count).cast::<c_void>(),
        ];
        let total = (pix_count as u64) * (cin as u64) * (k as u64) * (k as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `src` holds `[pix_count, cout]` BF16 and `dst` holds `[cout, total_hw]` F32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bf16_hwc_to_chw_f32(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        cout: u32,
        total_hw: u32,
        pix_offset: u32,
        pix_count: u32,
    ) -> Result<()> {
        if pix_count == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_bf16_hwc_to_chw_f32")?;
        let (mut src_p, mut dst_p) = (src.0, dst.0);
        let (mut cout, mut total_hw, mut pix_offset, mut pix_count) =
            (cout, total_hw, pix_offset, pix_count);
        let mut params = [
            (&raw mut src_p).cast::<c_void>(),
            (&raw mut dst_p).cast::<c_void>(),
            (&raw mut cout).cast::<c_void>(),
            (&raw mut total_hw).cast::<c_void>(),
            (&raw mut pix_offset).cast::<c_void>(),
            (&raw mut pix_count).cast::<c_void>(),
        ];
        let total = (pix_count as u64) * (cout as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `qkv` holds `[3 * ch, hw]` F32, `out` holds `[ch, hw]` F32, and `ch <= 1280`.
    pub unsafe fn spatial_attn_f32(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        out: DevicePtr,
        ch: u32,
        hw: u32,
    ) -> Result<()> {
        if hw == 0 || ch == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_spatial_attn_f32")?;
        let (mut qkv_p, mut out_p, mut ch_v, mut hw_v) = (qkv.0, out.0, ch, hw);
        let mut params = [
            (&raw mut qkv_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut ch_v).cast::<c_void>(),
            (&raw mut hw_v).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [hw, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: (BLOCK_1D + ch) * 4,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `src` and `dst` must hold at least `n` F32 values (`dst[i] += scale * src[i]`).
    pub unsafe fn scale_add_f32(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        scale: f32,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_scale_add_f32")?;
        let (mut src_p, mut dst_p, mut sc, mut n_val) = (src.0, dst.0, scale, n);
        let mut params = [
            (&raw mut src_p).cast::<c_void>(),
            (&raw mut dst_p).cast::<c_void>(),
            (&raw mut sc).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` holds `[in_c, h, w]` F32 and `out` holds `[out_c, h * factor_s, w * factor_s]` F32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dup_up_3d_first_chunk_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        in_c: u32,
        out_c: u32,
        h: u32,
        w: u32,
        factor_t: u32,
        factor_s: u32,
    ) -> Result<()> {
        let total = (out_c as u64)
            * ((h as u64) * (factor_s as u64))
            * ((w as u64) * (factor_s as u64));
        if total == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_dup_up_3d_first_chunk_f32")?;
        let (mut x_p, mut out_p) = (x.0, out.0);
        let (mut ic, mut oc, mut hh, mut ww, mut ft, mut fs) =
            (in_c, out_c, h, w, factor_t, factor_s);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut ic).cast::<c_void>(),
            (&raw mut oc).cast::<c_void>(),
            (&raw mut hh).cast::<c_void>(),
            (&raw mut ww).cast::<c_void>(),
            (&raw mut ft).cast::<c_void>(),
            (&raw mut fs).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `qkv` holds `[tokens, 3 * dim]` BF16; `q`/`k`/`v` each hold `[tokens, dim]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_qkv_rows_bf16(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        tokens: u32,
        dim: u32,
    ) -> Result<()> {
        let total = (tokens as u64) * (dim as u64);
        if total == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_split_qkv_rows_bf16")?;
        let (mut qkv_p, mut q_p, mut k_p, mut v_p) = (qkv.0, q.0, k.0, v.0);
        let (mut toks, mut d) = (tokens, dim);
        let mut params = [
            (&raw mut qkv_p).cast::<c_void>(),
            (&raw mut q_p).cast::<c_void>(),
            (&raw mut k_p).cast::<c_void>(),
            (&raw mut v_p).cast::<c_void>(),
            (&raw mut toks).cast::<c_void>(),
            (&raw mut d).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `qkv` holds `[tokens, heads, 3, head_dim]` BF16; `q`/`k`/`v` each hold `[tokens, heads * head_dim]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_qkv_per_head_bf16(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let total = (tokens as u64) * (heads as u64) * (head_dim as u64);
        if total == 0 {
            return Ok(());
        }
        let func = self.vision.function(c"ion_split_qkv_per_head_bf16")?;
        let (mut qkv_p, mut q_p, mut k_p, mut v_p) = (qkv.0, q.0, k.0, v.0);
        let (mut toks, mut h, mut hd) = (tokens, heads, head_dim);
        let mut params = [
            (&raw mut qkv_p).cast::<c_void>(),
            (&raw mut q_p).cast::<c_void>(),
            (&raw mut k_p).cast::<c_void>(),
            (&raw mut v_p).cast::<c_void>(),
            (&raw mut toks).cast::<c_void>(),
            (&raw mut h).cast::<c_void>(),
            (&raw mut hd).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
