//! `MiniMaxH3AudioVAE` BigVGAN 32 kHz stereo decoder (`minimax_h3_audio_vae_fp32.safetensors`).
//!
//! Decodes each of the two 32-channel 40 Hz latent streams through:
//! `dec_in_proj (32->2048)` -> `conv_pre (2048->1024)` -> 7 `ConvTranspose1d`
//! upsample stages (`[5, 5, 2, 2, 2, 2, 2]`, total 800x) with 3 SnakeBeta
//! residual blocks each -> `activation_post` -> `conv_post (8->1)`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use ion_hal::Stream;
use ion_kernels::KernelOps;
use ion_kernels::ops::Conv1dArgs;
use ion_model::{MiniMaxH3AudioVaeConfig, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::AudioBuffer;
use crate::media::streaming::GpuBuffer;

const STEREO_CHANNELS: usize = 2;
const UPSAMPLE_RATES: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
const UPSAMPLE_KERNELS: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
const RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
const RESBLOCK_DILATIONS: [usize; 3] = [1, 3, 5];

pub struct MiniMaxH3AudioVae {
    cfg: MiniMaxH3AudioVaeConfig,
    weights: WeightIndex,
    f32_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
    up_scratch: RefCell<Option<GpuBuffer>>,
}

impl MiniMaxH3AudioVae {
    pub fn open(cfg: MiniMaxH3AudioVaeConfig, weight_paths: &[PathBuf]) -> Result<Self> {
        let weights = WeightIndex::open_files(weight_paths)?;
        Ok(Self {
            cfg,
            weights,
            f32_cache: RefCell::new(HashMap::new()),
            up_scratch: RefCell::new(None),
        })
    }

    fn get_f32(&self, key: &str, expected_elems: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buf) = self.f32_cache.borrow().get(key) {
            return Ok(Rc::clone(buf));
        }
        let buf = Rc::new(load_f32(&self.weights, key, expected_elems)?);
        self.f32_cache
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&buf));
        Ok(buf)
    }

    fn get_optional_f32(&self, key: &str, expected_elems: usize) -> Result<Option<Rc<GpuBuffer>>> {
        if !self.weights.contains(key) {
            return Ok(None);
        }
        Ok(Some(self.get_f32(key, expected_elems)?))
    }

    /// Decodes left and right `[steps, 32]` normalized audio latents into an
    /// interleaved stereo 32 kHz [`AudioBuffer`].
    pub fn decode_stereo(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        left_tc: &[f32],
        right_tc: &[f32],
        steps: usize,
    ) -> Result<AudioBuffer> {
        let planar = self.decode_batch(ops, stream, [left_tc, right_tc], steps)?;
        let (left, right) = planar.split_at(planar.len() / STEREO_CHANNELS);
        let mut samples = Vec::with_capacity(planar.len());
        for (&l, &r) in left.iter().zip(right) {
            samples.extend_from_slice(&[l, r]);
        }
        Ok(AudioBuffer {
            sample_rate: self.cfg.sample_rate,
            channels: self.cfg.output_channel as u16,
            samples,
        })
    }

    fn decode_batch(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        latents_tc: [&[f32]; STEREO_CHANNELS],
        steps: usize,
    ) -> Result<Vec<f32>> {
        let c_lat = self.cfg.latent_channels;
        let mut planar = vec![0f32; STEREO_CHANNELS * c_lat * steps];
        for (input, output) in latents_tc
            .into_iter()
            .zip(planar.chunks_exact_mut(c_lat * steps))
        {
            for t in 0..steps {
                for c in 0..c_lat {
                    output[c * steps + t] =
                        input[t * c_lat + c] * self.cfg.latents_std[c] + self.cfg.latents_mean[c];
                }
            }
        }

        let mut x = GpuBuffer::from_f32(&planar)?;
        let mut ch = c_lat;
        let mut len = steps;
        let mut retired = Vec::new();

        // dec_in_proj: 32 -> 2048 (k=1)
        let next = self.conv1d(ops, stream, &x, "dec_in_proj", ch, 2048, len, 1, 1, 0, 1)?;
        retired.push(x);
        x = next;
        ch = 2048;

        // decoder.conv_pre: 2048 -> 1024 (k=7, pad=3)
        let next = self.conv1d(
            ops,
            stream,
            &x,
            "decoder.conv_pre",
            ch,
            1024,
            len,
            7,
            1,
            3,
            1,
        )?;
        retired.push(x);
        x = next;
        ch = 1024;

        for stage in 0..UPSAMPLE_RATES.len() {
            let stride = UPSAMPLE_RATES[stage];
            let k = UPSAMPLE_KERNELS[stage];
            let out_ch = ch / 2;
            let pad = (k - stride) / 2;
            let new_len = len * stride;
            let up = self.conv_transpose1d(
                ops,
                stream,
                &x,
                &format!("decoder.ups.{stage}.0"),
                ch,
                out_ch,
                len,
                new_len,
                k,
                stride,
                pad,
            )?;
            retired.push(x);
            x = up;
            ch = out_ch;
            len = new_len;

            // Average across the 3 parallel residual blocks entirely on GPU.
            let elems = STEREO_CHANNELS * ch * len;
            let sum_gpu = GpuBuffer::alloc(elems * 4)?;
            unsafe {
                sum_gpu.ptr().zero_async(elems * 4, stream)?;
            }
            for (r, &rk) in RESBLOCK_KERNELS.iter().enumerate() {
                let rb_idx = stage * 3 + r;
                let rb_out =
                    self.run_resblock(ops, stream, &x, rb_idx, ch, len, rk, &mut retired)?;
                unsafe {
                    ops.scale_add_f32(
                        stream,
                        rb_out.ptr(),
                        sum_gpu.ptr(),
                        1.0 / 3.0,
                        elems as u64,
                    )?;
                }
                retired.push(rb_out);
            }
            retired.push(x);
            x = sum_gpu;

            // One sync per upsample stage releases retired stage temporaries safely.
            stream.synchronize()?;
            retired.clear();
        }

        // decoder.activation_post + decoder.conv_post (8 -> 1, k=7, pad=3)
        let post = self.snake_beta(ops, stream, &x, "decoder.activation_post", ch, len)?;
        retired.push(x);
        let out = self.conv1d(
            ops,
            stream,
            &post,
            "decoder.conv_post",
            ch,
            1,
            len,
            7,
            1,
            3,
            1,
        )?;
        retired.push(post);
        stream.synchronize()?;
        retired.clear();
        out.read_f32(STEREO_CHANNELS * len)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_resblock(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x_in: &GpuBuffer,
        rb_idx: usize,
        ch: usize,
        len: usize,
        k: usize,
        retired: &mut Vec<GpuBuffer>,
    ) -> Result<GpuBuffer> {
        let elems = STEREO_CHANNELS * ch * len;
        let cur = GpuBuffer::alloc(elems * 4)?;
        unsafe {
            cur.ptr()
                .copy_from_device_async(x_in.ptr(), elems * 4, stream)?;
        }

        for (d_idx, &dil) in RESBLOCK_DILATIONS.iter().enumerate() {
            let p1 = (k - 1) * dil / 2;
            let p2 = (k - 1) / 2;
            let act1 = format!("decoder.resblocks.{rb_idx}.activations.{}", d_idx * 2);
            let act2 = format!("decoder.resblocks.{rb_idx}.activations.{}", d_idx * 2 + 1);
            let c1 = format!("decoder.resblocks.{rb_idx}.convs1.{d_idx}");
            let c2 = format!("decoder.resblocks.{rb_idx}.convs2.{d_idx}");

            let a1 = self.snake_beta(ops, stream, &cur, &act1, ch, len)?;
            let y1 = self.conv1d(ops, stream, &a1, &c1, ch, ch, len, k, 1, p1, dil)?;
            let a2 = self.snake_beta(ops, stream, &y1, &act2, ch, len)?;
            let y2 = self.conv1d(ops, stream, &a2, &c2, ch, ch, len, k, 1, p2, 1)?;
            unsafe {
                ops.scale_add_f32(stream, y2.ptr(), cur.ptr(), 1.0, elems as u64)?;
            }
            retired.push(a1);
            retired.push(y1);
            retired.push(a2);
            retired.push(y2);
        }
        Ok(cur)
    }

    fn snake_beta(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        ch: usize,
        len: usize,
    ) -> Result<GpuBuffer> {
        let a = self.get_f32(&format!("{prefix}.act.alpha"), ch)?;
        let b = self.get_f32(&format!("{prefix}.act.beta"), ch)?;
        let up_f = self.get_optional_f32(&format!("{prefix}.upsample.filter"), 12)?;
        let dn_f = self.get_optional_f32(&format!("{prefix}.downsample.lowpass.filter"), 12)?;
        let out = GpuBuffer::alloc(STEREO_CHANNELS * ch * len * 4)?;
        unsafe {
            if let (Some(uf), Some(df)) = (&up_f, &dn_f) {
                let needed = STEREO_CHANNELS * ch * len * 2 * 4;
                let mut scratch_ref = self.up_scratch.borrow_mut();
                if scratch_ref.as_ref().is_none_or(|buf| buf.bytes() < needed) {
                    if scratch_ref.is_some() {
                        stream.synchronize()?;
                    }
                    *scratch_ref = Some(GpuBuffer::alloc(needed)?);
                }
                let scratch_ptr = scratch_ref.as_ref().unwrap().ptr();
                ops.antialias_snake_beta_batch_f32(
                    stream,
                    x.ptr(),
                    uf.ptr(),
                    df.ptr(),
                    a.ptr(),
                    b.ptr(),
                    scratch_ptr,
                    out.ptr(),
                    ch as u32,
                    len as u32,
                    STEREO_CHANNELS as u32,
                )?;
            } else {
                ops.snake_beta_batch_f32(
                    stream,
                    x.ptr(),
                    a.ptr(),
                    b.ptr(),
                    out.ptr(),
                    ch as u32,
                    len as u32,
                    STEREO_CHANNELS as u32,
                )?;
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        lin: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Result<GpuBuffer> {
        let expected_w = cout
            .checked_mul(cin)
            .and_then(|n| n.checked_mul(k))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "conv1d weight size overflow".into(),
            })?;
        let w = self.get_f32(&format!("{prefix}.weight"), expected_w)?;
        let b = self.get_optional_f32(&format!("{prefix}.bias"), cout)?;
        let lout = (lin + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
        let out = GpuBuffer::alloc(STEREO_CHANNELS * cout * lout * 4)?;
        unsafe {
            ops.conv1d_batch_f32(
                stream,
                &Conv1dArgs {
                    x: x.ptr(),
                    weight: w.ptr(),
                    bias: b.as_ref().map(|buf| buf.ptr()),
                    out: out.ptr(),
                    cin: cin as u32,
                    cout: cout as u32,
                    lin: lin as u32,
                    lout: lout as u32,
                    k: k as u32,
                    stride: stride as u32,
                    pad: pad as u32,
                    dilation: dilation as u32,
                },
                STEREO_CHANNELS as u32,
            )?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_transpose1d(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: &GpuBuffer,
        prefix: &str,
        cin: usize,
        cout: usize,
        lin: usize,
        lout: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> Result<GpuBuffer> {
        let expected_w = cout
            .checked_mul(cin)
            .and_then(|n| n.checked_mul(k))
            .ok_or_else(|| EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: "conv1d weight size overflow".into(),
            })?;
        let w = self.get_f32(&format!("{prefix}.weight"), expected_w)?;
        let b = self.get_optional_f32(&format!("{prefix}.bias"), cout)?;
        let out = GpuBuffer::alloc(STEREO_CHANNELS * cout * lout * 4)?;
        unsafe {
            ops.conv_transpose1d_batch_f32(
                stream,
                &Conv1dArgs {
                    x: x.ptr(),
                    weight: w.ptr(),
                    bias: b.as_ref().map(|buf| buf.ptr()),
                    out: out.ptr(),
                    cin: cin as u32,
                    cout: cout as u32,
                    lin: lin as u32,
                    lout: lout as u32,
                    k: k as u32,
                    stride: stride as u32,
                    pad: pad as u32,
                    dilation: 1,
                },
                STEREO_CHANNELS as u32,
            )?;
        }
        Ok(out)
    }
}

fn load_f32(weights: &WeightIndex, key: &str, expected_elems: usize) -> Result<GpuBuffer> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let expected_bytes =
        expected_elems
            .checked_mul(4)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: "audio VAE tensor byte size overflow".into(),
            })?;
    let shape_elems: usize = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .unwrap_or(0);
    if info.dtype != ion_model::Dtype::F32
        || shape_elems != expected_elems
        || bytes.len() != expected_bytes
    {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected F32[{expected_elems}] ({expected_bytes} bytes), got {:?} shape {:?} ({} bytes)",
                info.dtype,
                info.shape,
                bytes.len()
            ),
        });
    }
    GpuBuffer::from_bytes(bytes)
}
