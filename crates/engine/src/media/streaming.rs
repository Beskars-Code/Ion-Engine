//! GPU weight staging and pinned-host layer streaming for 16 GB VRAM budgets.
//!
//! Large encoders (`Qwen3-VL-32B`, 15.69 GB) and video DiTs (`MiniMax-H3`,
//! 12.83 GB) exceed desktop free VRAM (~13.6 GiB) when combined with activation
//! buffers. [`LayerStreamer`] keeps layer weights in `PinnedHost` or mmap and
//! double-buffers one layer at a time into a fixed VRAM slot over PCIe 5.0.

use ion_hal::{
    DevicePtr, DiscreteVramArena, Event, MemoryBackend, Region, Stream, TieredHostOffload,
};
use ion_kernels::linear::{LoraBranch, MediaLinearWeight, MediaWeightEncoding};
use ion_model::{Dtype, QuantScheme, WeightIndex, tensor_quant_scheme};

use crate::error::{EngineError, Result};

/// Internal target for uploading validated weight tensors into either standalone
/// resident [`GpuBuffer`]s or a pre-allocated pinned/VRAM [`StagingSlot`].
trait WeightSink {
    fn upload(&mut self, bytes: &[u8]) -> Result<DevicePtr>;
}

impl WeightSink for Vec<GpuBuffer> {
    fn upload(&mut self, bytes: &[u8]) -> Result<DevicePtr> {
        let buf = GpuBuffer::from_bytes(bytes)?;
        let ptr = buf.ptr();
        self.push(buf);
        Ok(ptr)
    }
}

/// One pre-allocated pinned-host + VRAM staging slab for zero-alloc async layer streaming.
pub struct StagingSlot {
    _pinned_arena: TieredHostOffload,
    pinned: Region,
    _vram_arena: DiscreteVramArena,
    vram: Region,
    copy_done: Event,
    compute_done: Event,
    has_copy: bool,
    has_compute: bool,
    used: usize,
    capacity: usize,
}

impl StagingSlot {
    pub fn new(capacity: usize) -> Result<Self> {
        let cap = capacity.max(4096).next_multiple_of(256);
        let mut pinned_arena = TieredHostOffload::new(cap + 256)?;
        let pinned = pinned_arena.reserve(cap, 256)?;
        let mut vram_arena = DiscreteVramArena::new(cap + 256)?;
        let vram = vram_arena.reserve(cap, 256)?;
        Ok(Self {
            _pinned_arena: pinned_arena,
            pinned,
            _vram_arena: vram_arena,
            vram,
            copy_done: Event::new_sync_only()?,
            compute_done: Event::new_sync_only()?,
            has_copy: false,
            has_compute: false,
            used: 0,
            capacity: cap,
        })
    }

    pub fn begin_pack(&mut self) -> Result<()> {
        if self.has_copy {
            self.copy_done.synchronize()?;
        }
        self.used = 0;
        Ok(())
    }

    /// Copies `bytes` into the pinned staging slab at a 256-byte-aligned offset and
    /// returns the matching destination VRAM pointer once committed.
    pub fn stage_bytes(&mut self, bytes: &[u8]) -> Result<DevicePtr> {
        let offset = self.used.next_multiple_of(256);
        let end = offset.checked_add(bytes.len()).ok_or(EngineError::DoesNotFit {
            what: "async staging slot",
            needed: u64::MAX,
            available: self.capacity as u64,
        })?;
        if end > self.capacity {
            return Err(EngineError::DoesNotFit {
                what: "async staging slot",
                needed: end as u64,
                available: self.capacity as u64,
            });
        }
        if !bytes.is_empty() {
            let sub = self.pinned.subregion(offset, bytes.len())?;
            // SAFETY: `begin_pack` synchronized `copy_done`, so no DMA reads `self.pinned`.
            unsafe { sub.write_host_mapped(bytes)? };
        }
        self.used = end;
        Ok(self.vram.device_ptr().offset(offset))
    }

    pub fn stage_bf16_vec_checked(
        &mut self,
        weights: &WeightIndex,
        key: &str,
        expected_len: usize,
    ) -> Result<DevicePtr> {
        let bytes = validate_bf16_vec_tensor(weights, key, expected_len)?;
        self.stage_bytes(bytes)
    }

    pub fn stage_optional_bf16_vec(
        &mut self,
        weights: &WeightIndex,
        key: &str,
        expected_len: usize,
    ) -> Result<Option<DevicePtr>> {
        if weights.tensor(key).is_none() {
            return Ok(None);
        }
        Ok(Some(self.stage_bf16_vec_checked(weights, key, expected_len)?))
    }

    pub fn stage_linear_checked(
        &mut self,
        weights: &WeightIndex,
        prefix: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<MediaLinearWeight> {
        let w = load_linear_into_sink(weights, prefix, self)?;
        if w.out_features != expected_out || w.in_features != expected_in {
            return Err(EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: format!(
                    "expected linear [{expected_out}, {expected_in}], got [{}, {}]",
                    w.out_features, w.in_features
                ),
            });
        }
        Ok(w)
    }
}

impl WeightSink for StagingSlot {
    fn upload(&mut self, bytes: &[u8]) -> Result<DevicePtr> {
        self.stage_bytes(bytes)
    }
}

/// Double-buffered pinned-host -> VRAM streamer with a dedicated copy stream so
/// PCIe HtoD transfers of layer `i + 1` overlap with GPU compute of layer `i`.
pub struct DoubleBufferedStaging {
    copy_stream: Stream,
    slots: [StagingSlot; 2],
}

impl DoubleBufferedStaging {
    pub fn new(slot_capacity: usize) -> Result<Self> {
        Ok(Self {
            copy_stream: Stream::new()?,
            slots: [StagingSlot::new(slot_capacity)?, StagingSlot::new(slot_capacity)?],
        })
    }

    /// Waits for any prior DMA from `slot`'s pinned buffer and returns it ready for packing.
    pub fn begin_pack(&mut self, slot: usize) -> Result<&mut StagingSlot> {
        let s = &mut self.slots[slot & 1];
        s.begin_pack()?;
        Ok(s)
    }

    /// Enqueues one contiguous pinned-host -> VRAM DMA transfer for `slot` on `copy_stream`.
    pub fn commit_copy(&mut self, slot: usize) -> Result<()> {
        let s = &mut self.slots[slot & 1];
        if s.has_compute {
            self.copy_stream.wait_event(&s.compute_done)?;
        }
        if s.used > 0 {
            // SAFETY: `s.pinned` is untouched until `s.copy_done` completes on the next
            // `begin_pack`, and `s.vram` is gated on `s.compute_done` above.
            unsafe {
                s.vram
                    .copy_from_region_async(&s.pinned, s.used, &self.copy_stream)?;
            }
        }
        s.copy_done.record(&self.copy_stream)?;
        s.has_copy = true;
        Ok(())
    }

    /// Makes `compute_stream` wait on the GPU until `slot`'s HtoD transfer completes.
    pub fn begin_compute(&self, slot: usize, compute_stream: &Stream) -> Result<()> {
        let s = &self.slots[slot & 1];
        if s.has_copy {
            compute_stream.wait_event(&s.copy_done)?;
        }
        Ok(())
    }

    /// Records completion of compute kernels reading `slot` so future DMAs can reuse it.
    pub fn end_compute(&mut self, slot: usize, compute_stream: &Stream) -> Result<()> {
        let s = &mut self.slots[slot & 1];
        s.compute_done.record(compute_stream)?;
        s.has_compute = true;
        Ok(())
    }

    /// Synchronizes both copy and compute streams before releasing staging memory.
    pub fn finish(&mut self, compute_stream: &Stream) -> Result<()> {
        self.copy_stream.synchronize()?;
        compute_stream.synchronize()?;
        Ok(())
    }
}

impl Drop for DoubleBufferedStaging {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
        for s in &self.slots {
            if s.has_compute {
                let _ = s.compute_done.synchronize();
            }
        }
    }
}

/// Computes an aligned byte upper bound for staging a list of tensor keys (including
/// scale, bias, smooth/pre-quant scale, and SVDQuant companion tensors for linear prefixes).
pub fn estimate_staged_bytes(
    weights: &WeightIndex,
    linear_prefixes: &[String],
    extra_keys: &[String],
) -> usize {
    let mut total = 0usize;
    let mut add_key = |key: &str| {
        if let Some((_, bytes)) = weights.tensor(key) {
            total = total.saturating_add(bytes.len().next_multiple_of(256) + 256);
        }
    };
    for k in extra_keys {
        add_key(k);
    }
    for p in linear_prefixes {
        for suffix in [
            "weight",
            "bias",
            "weight_scale",
            "smooth_scale",
            "pre_quant_scale",
            "lora_down",
            "lora_up",
        ] {
            let key = format!("{p}.{suffix}");
            if let Some((info, bytes)) = weights.tensor(&key) {
                // F16 bias expands to F32 (2x bytes) on upload.
                let factor = if suffix == "bias" && info.dtype == Dtype::F16 {
                    2
                } else {
                    1
                };
                total = total.saturating_add((bytes.len() * factor).next_multiple_of(256) + 256);
            }
        }
    }
    total.saturating_add(total / 8).max(4 << 20)
}

/// Owned GPU tensor backed by a single [`DiscreteVramArena`] allocation.
pub struct GpuBuffer {
    _arena: DiscreteVramArena,
    region: Region,
}

impl GpuBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(256);
        let mut arena = DiscreteVramArena::new(alloc_bytes + 256)?;
        let region = arena.reserve(alloc_bytes, 256)?;
        Ok(Self {
            _arena: arena,
            region,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let buf = Self::alloc(bytes.len())?;
        if !bytes.is_empty() {
            buf.region.write_from_host(bytes)?;
        }
        Ok(buf)
    }

    pub fn from_f32(vals: &[f32]) -> Result<Self> {
        // SAFETY: `f32` has no padding bytes and aligns cleanly for byte copies.
        let raw = unsafe {
            std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals))
        };
        Self::from_bytes(raw)
    }

    pub fn from_u32(vals: &[u32]) -> Result<Self> {
        let raw = unsafe {
            std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals))
        };
        Self::from_bytes(raw)
    }

    pub fn ptr(&self) -> DevicePtr {
        self.region.device_ptr()
    }

    pub fn bytes(&self) -> usize {
        self.region.bytes()
    }

    /// Stream-ordered copy from pageable host memory into the start of this buffer,
    /// synchronizing `stream` before returning so temporary host slices drop safely.
    pub fn write_from_host_on_stream(&self, stream: &Stream, src: &[u8]) -> Result<()> {
        if src.len() > self.region.bytes() {
            return Err(EngineError::DoesNotFit {
                what: "gpu staging buffer",
                needed: src.len() as u64,
                available: self.region.bytes() as u64,
            });
        }
        self.region.write_from_host_on_stream(src, stream)?;
        Ok(())
    }

    pub fn read_to_vec(&self, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        if len > 0 {
            self.region.read_to_host(&mut out)?;
        }
        Ok(out)
    }

    pub fn read_f32(&self, count: usize) -> Result<Vec<f32>> {
        let raw = self.read_to_vec(count * 4)?;
        let mut out = vec![0f32; count];
        for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(out)
    }
}

/// GPU-resident linear projection plus all its auxiliary scale/SVDQuant/bias buffers.
pub struct LoadedLinear {
    pub weight: MediaLinearWeight,
    _buffers: Vec<GpuBuffer>,
}

impl LoadedLinear {
    pub fn from_parts(weight: MediaLinearWeight, buffers: Vec<GpuBuffer>) -> Self {
        Self {
            weight,
            _buffers: buffers,
        }
    }

    pub fn vram_bytes(&self) -> u64 {
        self._buffers.iter().map(|b| b.bytes() as u64).sum()
    }

    /// Loads one linear projection from `weights` and checks that its logical
    /// `[out_features, in_features]` shape matches the caller's activation buffers.
    pub fn load_checked(
        weights: &WeightIndex,
        prefix: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Self> {
        let loaded = Self::load(weights, prefix)?;
        if loaded.weight.out_features != expected_out || loaded.weight.in_features != expected_in {
            return Err(EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: format!(
                    "expected linear [{expected_out}, {expected_in}], got [{}, {}]",
                    loaded.weight.out_features, loaded.weight.in_features
                ),
            });
        }
        Ok(loaded)
    }

    /// Loads one linear projection from `weights` using its detected [`QuantScheme`].
    /// Handles BF16, FP16, F32, FP8-tensorwise, INT8+convrot, NVFP4-AWQ, and
    /// Sfumato NVFP4 + SmoothQuant + Rank-32 BF16 SVDQuant.
    pub fn load(weights: &WeightIndex, prefix: &str) -> Result<Self> {
        let mut buffers = Vec::new();
        let weight = load_linear_into_sink(weights, prefix, &mut buffers)?;
        Ok(Self {
            weight,
            _buffers: buffers,
        })
    }
}

fn load_linear_into_sink<S: WeightSink>(
    weights: &WeightIndex,
    prefix: &str,
    sink: &mut S,
) -> Result<MediaLinearWeight> {
    let w_key = format!("{prefix}.weight");
    let (w_info, w_bytes) = weights
        .tensor(&w_key)
        .ok_or_else(|| EngineError::MissingWeight(w_key.clone()))?;
    if w_info.shape.len() != 2 {
        return Err(EngineError::InvalidWeight {
            name: w_key,
            detail: format!("expected 2D weight, got {:?}", w_info.shape),
        });
    }

    let scheme = tensor_quant_scheme(weights, prefix);
    let out_features = w_info.shape[0] as usize;
    let in_features = match scheme {
        QuantScheme::Nvfp4SvdQuant { .. } | QuantScheme::Nvfp4Awq { .. } => {
            (w_info.shape[1] as usize)
                .checked_mul(2)
                .ok_or_else(|| EngineError::InvalidWeight {
                    name: w_key.clone(),
                    detail: "NVFP4 in_features overflow".into(),
                })?
        }
        _ => w_info.shape[1] as usize,
    };
    if out_features == 0 || in_features == 0 {
        return Err(EngineError::InvalidWeight {
            name: w_key,
            detail: format!("zero projection dimension ({out_features}x{in_features})"),
        });
    }

    validate_weight_tensor(&w_key, w_info, w_bytes, &scheme, out_features, in_features)?;

    // Upload raw bytes directly; ComfyUI NVFP4-AWQ nibble-swapping happens in-register on GPU.
    let w_ptr = sink.upload(w_bytes)?;
    let (bias_bf16, bias_f32) = load_optional_bias(weights, prefix, out_features, sink)?;
    let encoding = build_encoding(
        weights,
        prefix,
        &w_info.dtype,
        &scheme,
        out_features,
        in_features,
        sink,
    )?;

    Ok(MediaLinearWeight {
        out_features,
        in_features,
        data: w_ptr,
        bias_bf16,
        bias_f32,
        encoding,
    })
}

fn validate_weight_tensor(
    key: &str,
    info: &ion_model::TensorInfo,
    bytes: &[u8],
    scheme: &QuantScheme,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let (expected_dtype, expected_bytes) = match scheme {
        QuantScheme::Fp8Tensorwise => (Dtype::F8E4M3, out_features.checked_mul(in_features)),
        QuantScheme::Int8Tensorwise { convrot_group_size } => {
            if *convrot_group_size == Some(256) && in_features % 256 != 0 {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("convrot_256 requires in_features % 256 == 0, got {in_features}"),
                });
            }
            if let Some(g) = convrot_group_size
                && *g != 256
            {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("unsupported convrot group size {g}"),
                });
            }
            (Dtype::I8, out_features.checked_mul(in_features))
        }
        QuantScheme::Nvfp4SvdQuant { block_size, .. } | QuantScheme::Nvfp4Awq { block_size, .. } => {
            if *block_size != 16 {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("unsupported NVFP4 block_size {block_size} (expected 16)"),
                });
            }
            if in_features % 16 != 0 {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("NVFP4 requires in_features % 16 == 0, got {in_features}"),
                });
            }
            (Dtype::U8, out_features.checked_mul(in_features / 2))
        }
        QuantScheme::Bf16 | QuantScheme::Fp16 | QuantScheme::Fp32 => match info.dtype {
            Dtype::Bf16 | Dtype::F16 => (
                info.dtype.clone(),
                out_features.checked_mul(in_features).and_then(|n| n.checked_mul(2)),
            ),
            Dtype::F32 => (
                Dtype::F32,
                out_features.checked_mul(in_features).and_then(|n| n.checked_mul(4)),
            ),
            ref other => {
                return Err(EngineError::InvalidWeight {
                    name: key.to_owned(),
                    detail: format!("unsupported dense weight dtype {other:?}"),
                });
            }
        },
        other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("unsupported quantization scheme {other:?}"),
            });
        }
    };
    if info.dtype != expected_dtype {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("expected dtype {expected_dtype:?} for {scheme:?}, got {:?}", info.dtype),
        });
    }
    let expected = expected_bytes.ok_or_else(|| EngineError::InvalidWeight {
        name: key.to_owned(),
        detail: "weight byte size overflow".into(),
    })?;
    if bytes.len() != expected {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("weight byte length {} != expected {expected}", bytes.len()),
        });
    }
    Ok(())
}

fn load_optional_bias<S: WeightSink>(
    weights: &WeightIndex,
    prefix: &str,
    out_features: usize,
    sink: &mut S,
) -> Result<(Option<DevicePtr>, Option<DevicePtr>)> {
    let key = format!("{prefix}.bias");
    let Some((info, bytes)) = weights.tensor(&key) else {
        return Ok((None, None));
    };
    let elem_count: usize = info.shape.iter().map(|&d| d as usize).product();
    if elem_count != out_features {
        return Err(EngineError::InvalidWeight {
            name: key,
            detail: format!("bias elements {elem_count} != out_features {out_features}"),
        });
    }
    match info.dtype {
        Dtype::Bf16 => {
            if bytes.len() != out_features * 2 {
                return Err(EngineError::InvalidWeight {
                    name: key,
                    detail: format!("BF16 bias byte length {} != {}", bytes.len(), out_features * 2),
                });
            }
            Ok((Some(sink.upload(bytes)?), None))
        }
        Dtype::F32 => {
            if bytes.len() != out_features * 4 {
                return Err(EngineError::InvalidWeight {
                    name: key,
                    detail: format!("F32 bias byte length {} != {}", bytes.len(), out_features * 4),
                });
            }
            Ok((None, Some(sink.upload(bytes)?)))
        }
        Dtype::F16 => {
            if bytes.len() != out_features * 2 {
                return Err(EngineError::InvalidWeight {
                    name: key,
                    detail: format!("F16 bias byte length {} != {}", bytes.len(), out_features * 2),
                });
            }
            let f32_vals = fp16_bytes_to_f32(bytes);
            // SAFETY: `f32` has no padding bytes and aligns cleanly for byte copies.
            let raw = unsafe {
                std::slice::from_raw_parts(
                    f32_vals.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(f32_vals.as_slice()),
                )
            };
            Ok((None, Some(sink.upload(raw)?)))
        }
        ref other => Err(EngineError::InvalidWeight {
            name: key,
            detail: format!("unsupported bias dtype {other:?}"),
        }),
    }
}

fn build_encoding<S: WeightSink>(
    weights: &WeightIndex,
    prefix: &str,
    weight_dtype: &Dtype,
    scheme: &QuantScheme,
    out_features: usize,
    in_features: usize,
    sink: &mut S,
) -> Result<MediaWeightEncoding> {
    match scheme {
        QuantScheme::Fp8Tensorwise => {
            let scale = read_scalar_f32(weights, &format!("{prefix}.weight_scale")).unwrap_or(1.0);
            Ok(MediaWeightEncoding::Fp8Tensorwise { scale })
        }
        QuantScheme::Int8Tensorwise { convrot_group_size } => {
            let sc_key = format!("{prefix}.weight_scale");
            let (sc_info, sc_bytes) = weights
                .tensor(&sc_key)
                .ok_or_else(|| EngineError::MissingWeight(sc_key.clone()))?;
            if sc_info.dtype != Dtype::F32 || sc_bytes.len() < out_features * 4 {
                return Err(EngineError::InvalidWeight {
                    name: sc_key,
                    detail: format!(
                        "INT8 weight_scale must be F32 with >= {} bytes, got {:?} ({} bytes)",
                        out_features * 4,
                        sc_info.dtype,
                        sc_bytes.len()
                    ),
                });
            }
            let ptr = sink.upload(sc_bytes)?;
            Ok(MediaWeightEncoding::Int8Channelwise {
                scales: ptr,
                convrot_256: *convrot_group_size == Some(256),
            })
        }
        QuantScheme::Nvfp4SvdQuant { .. } => {
            load_nvfp4_encoding(weights, prefix, out_features, in_features, false, sink)
        }
        QuantScheme::Nvfp4Awq { .. } => {
            load_nvfp4_encoding(weights, prefix, out_features, in_features, true, sink)
        }
        QuantScheme::Bf16 | QuantScheme::Fp16 | QuantScheme::Fp32 => match weight_dtype {
            Dtype::Bf16 => Ok(MediaWeightEncoding::Bf16),
            Dtype::F16 => Ok(MediaWeightEncoding::Fp16),
            Dtype::F32 => Ok(MediaWeightEncoding::F32),
            other => Err(EngineError::InvalidWeight {
                name: format!("{prefix}.weight"),
                detail: format!("unsupported dense weight dtype {other:?}"),
            }),
        },
        other => Err(EngineError::InvalidWeight {
            name: format!("{prefix}.weight"),
            detail: format!("unsupported quantization scheme {other:?}"),
        }),
    }
}

fn load_nvfp4_encoding<S: WeightSink>(
    weights: &WeightIndex,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    comfy_swizzled_scales: bool,
    sink: &mut S,
) -> Result<MediaWeightEncoding> {
    let sc_key = format!("{prefix}.weight_scale");
    let (sc_info, sc_bytes) = weights
        .tensor(&sc_key)
        .ok_or_else(|| EngineError::MissingWeight(sc_key.clone()))?;
    if sc_info.dtype != Dtype::F8E4M3 {
        return Err(EngineError::InvalidWeight {
            name: sc_key,
            detail: format!("NVFP4 weight_scale must be F8E4M3, got {:?}", sc_info.dtype),
        });
    }
    let scale_cols = in_features / 16;
    let scales = if comfy_swizzled_scales {
        let linear = unswizzle_comfy_nvfp4_scales(&sc_key, sc_bytes, out_features, in_features)?;
        sink.upload(&linear)?
    } else {
        let expected = out_features * scale_cols;
        if sc_bytes.len() < expected {
            return Err(EngineError::InvalidWeight {
                name: sc_key,
                detail: format!(
                    "NVFP4 weight_scale byte length {} < expected {expected}",
                    sc_bytes.len()
                ),
            });
        }
        sink.upload(sc_bytes)?
    };

    let tensor_scale = read_scalar_f32(weights, &format!("{prefix}.weight_scale_2")).unwrap_or(1.0);

    // Sfumato NVFP4 `smooth_scale` divides input (`x / smooth_scale`, `invert = true`);
    // ComfyUI AWQ `pre_quant_scale` multiplies input (`x * pre_quant_scale`, `invert = false`).
    let input_scale = if let Some((info, bytes)) = weights.tensor(&format!("{prefix}.smooth_scale")) {
        validate_bf16_vec(&format!("{prefix}.smooth_scale"), info, bytes, in_features)?;
        Some((sink.upload(bytes)?, true))
    } else if let Some((info, bytes)) = weights.tensor(&format!("{prefix}.pre_quant_scale")) {
        validate_bf16_vec(&format!("{prefix}.pre_quant_scale"), info, bytes, in_features)?;
        Some((sink.upload(bytes)?, false))
    } else {
        None
    };

    let svd_branch = load_svd_branch(weights, prefix, in_features, out_features, sink)?;
    Ok(MediaWeightEncoding::Nvfp4 {
        scales,
        tensor_scale,
        nibble_swap: comfy_swizzled_scales,
        input_scale,
        svd_branch,
    })
}

fn validate_bf16_vec(
    key: &str,
    info: &ion_model::TensorInfo,
    bytes: &[u8],
    expected_len: usize,
) -> Result<()> {
    let count: usize = info.shape.iter().map(|&d| d as usize).product();
    if info.dtype != Dtype::Bf16 || count != expected_len || bytes.len() != expected_len * 2 {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected BF16[{expected_len}], got {:?} shape {:?} ({} bytes)",
                info.dtype,
                info.shape,
                bytes.len()
            ),
        });
    }
    Ok(())
}

fn load_svd_branch<S: WeightSink>(
    weights: &WeightIndex,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    sink: &mut S,
) -> Result<Option<LoraBranch>> {
    let down_key = format!("{prefix}.lora_down");
    let up_key = format!("{prefix}.lora_up");
    let (Some((d_info, d_bytes)), Some((u_info, u_bytes))) =
        (weights.tensor(&down_key), weights.tensor(&up_key))
    else {
        return Ok(None);
    };
    if d_info.dtype != Dtype::Bf16 || u_info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: down_key,
            detail: format!(
                "SVDQuant branch must be BF16, got down={:?}, up={:?}",
                d_info.dtype, u_info.dtype
            ),
        });
    }
    if d_info.shape.len() != 2 || u_info.shape.len() != 2 {
        return Err(EngineError::InvalidWeight {
            name: down_key,
            detail: format!("SVDQuant branch must be 2D, got {:?} / {:?}", d_info.shape, u_info.shape),
        });
    }
    let rank = d_info.shape[0] as usize;
    if rank == 0
        || d_info.shape[1] as usize != in_features
        || u_info.shape[0] as usize != out_features
        || u_info.shape[1] as usize != rank
        || d_bytes.len() != rank * in_features * 2
        || u_bytes.len() != out_features * rank * 2
    {
        return Err(EngineError::InvalidWeight {
            name: down_key,
            detail: format!(
                "SVDQuant shape mismatch for [{out_features}, {in_features}]: down={:?}, up={:?}",
                d_info.shape, u_info.shape
            ),
        });
    }
    let a = sink.upload(d_bytes)?;
    let b = sink.upload(u_bytes)?;
    Ok(Some(LoraBranch {
        a,
        b,
        rank,
        in_features,
        out_features,
        col_offset: 0,
        scale: 1.0,
    }))
}

/// Unswizzles ComfyUI CUTLASS 128x4 NVFP4 `weight_scale` tiles (`[row_blocks, k64, 512]`)
/// into linear row-major `[out_features, in_features / 16]` FP8 E4M3 scales.
fn unswizzle_comfy_nvfp4_scales(
    key: &str,
    src: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>> {
    if in_features % 64 != 0 {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("ComfyUI NVFP4 requires in_features % 64 == 0, got {in_features}"),
        });
    }
    let scale_cols = in_features / 16;
    let k64 = in_features / 64;
    let row_blocks = out_features.div_ceil(128);
    let required = row_blocks * k64 * 512;
    if src.len() < required {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("ComfyUI NVFP4 swizzled scales {} bytes < required {required}", src.len()),
        });
    }
    let mut dst = vec![0u8; out_features * scale_cols];
    for rb in 0..row_blocks {
        let r_base = rb * 128;
        for k4 in 0..k64 {
            let tile = &src[(rb * k64 + k4) * 512..];
            for r32 in 0..32 {
                for g in 0..4 {
                    let r = r_base + g * 32 + r32;
                    if r < out_features {
                        let s_off = r32 * 16 + g * 4;
                        let d_off = r * scale_cols + k4 * 4;
                        dst[d_off..d_off + 4].copy_from_slice(&tile[s_off..s_off + 4]);
                    }
                }
            }
        }
    }
    Ok(dst)
}

/// Reads a scalar F32 tensor (shape `[]` or `[1]`) from `weights`.
pub fn read_scalar_f32(weights: &WeightIndex, key: &str) -> Option<f32> {
    let (info, bytes) = weights.tensor(key)?;
    match info.dtype {
        Dtype::F32 if bytes.len() >= 4 => Some(f32::from_le_bytes(bytes[..4].try_into().ok()?)),
        Dtype::Bf16 if bytes.len() >= 2 => {
            let bits = u16::from_le_bytes(bytes[..2].try_into().ok()?);
            Some(f32::from_bits((bits as u32) << 16))
        }
        Dtype::F16 if bytes.len() >= 2 => {
            let bits = u16::from_le_bytes(bytes[..2].try_into().ok()?);
            Some(f16_bits_to_f32(bits))
        }
        _ => None,
    }
}

/// Converts IEEE-754 half-precision bits to F32 on the host.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

pub fn fp16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
        out.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
    }
    out
}

fn validate_bf16_vec_tensor<'a>(
    weights: &'a WeightIndex,
    key: &str,
    expected_len: usize,
) -> Result<&'a [u8]> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let expected_bytes = expected_len.checked_mul(2).ok_or_else(|| EngineError::InvalidWeight {
        name: key.to_owned(),
        detail: "BF16 vector byte size overflow".into(),
    })?;
    if info.dtype != Dtype::Bf16 || bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected BF16[{expected_len}] ({expected_bytes} bytes), got {:?} shape {:?} ({} bytes)",
                info.dtype,
                info.shape,
                bytes.len()
            ),
        });
    }
    Ok(bytes)
}

/// Validates and uploads a 1D BF16 vector (e.g. norm weight or bias) with exact
/// length `expected_len`.
pub fn load_bf16_vec_checked(
    weights: &WeightIndex,
    key: &str,
    expected_len: usize,
) -> Result<GpuBuffer> {
    let bytes = validate_bf16_vec_tensor(weights, key, expected_len)?;
    GpuBuffer::from_bytes(bytes)
}

pub fn tensor_to_bf16_bytes(name: &str, dtype: &Dtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        Dtype::Bf16 => Ok(raw.to_vec()),
        Dtype::F16 => Ok(f32_to_bf16_bytes(&fp16_bytes_to_f32(raw))),
        Dtype::F32 => {
            let f32s: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(f32_to_bf16_bytes(&f32s))
        }
        other => Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected BF16, F16, or F32 tensor, got {other:?}"),
        }),
    }
}

/// Reads a BF16, F16, or F32 tensor of exactly `expected_elems` elements as host `f32`.
pub fn read_tensor_f32(weights: &WeightIndex, key: &str, expected_elems: usize) -> Result<Vec<f32>> {
    let (info, raw) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let vals: Vec<f32> = match info.dtype {
        Dtype::Bf16 => bf16_bytes_to_f32(raw),
        Dtype::F16 => fp16_bytes_to_f32(raw),
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("expected BF16, F16, or F32 tensor, got {other:?}"),
            });
        }
    };
    if vals.len() != expected_elems {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("expected {expected_elems} elements, got {}", vals.len()),
        });
    }
    Ok(vals)
}
