use ion_hal::{DevicePtr, Event, MemoryBackend, Region, Stream, TieredHostOffload};
use ion_kernels::KernelOps;
use ion_kernels::linear::LinearWeights;
use ion_kernels::ops::{DilatedConvArgs, GroupedRmsNormArgs, PleGatedValueArgs, PleGatherGpuArgs};
use ion_model::{Dtype, Model, ModelConfig};

use super::super::ple::{
    OfficialPleLookup, append_ple_row_for_token, gather_ple_rows, gather_ple_rows_fp8,
};
use super::super::scratch::ForwardScratch;
use super::super::state::{SequenceState, SpeculativeRollbackRing};
use super::super::weights::resolve_ple_table_name;
use super::linear::LinearDispatcher;
use super::{PLE_ALIGN, Qwen4Runtime};

use crate::error::{EngineError, Result};

#[derive(Clone)]
pub(super) enum PleSource {
    Legacy {
        table_name: String,
        scale_name: String,
        is_fp8: bool,
    },
    Official(OfficialPleLookup),
}

/// Double-buffered pinned-host staging ring + dedicated copy stream that overlaps
/// PLE row transfers with layers 0..ple_layer.
pub(super) struct PleAsyncRing {
    pub(super) source: PleSource,
    pub(super) row_dim: usize,
    pub(super) copy_stream: Stream,
    arena: TieredHostOffload,
    slots: [Region; 2],
    slot_copy_done: [Event; 2],
    slot_in_flight: [bool; 2],
    pub(super) ple_ready: Event,
    pub(super) ple_consumed: Event,
    pub(super) has_consumed: bool,
    next_slot: usize,
}

impl PleAsyncRing {
    pub(super) fn new(source: PleSource, row_dim: usize, max_tokens: usize) -> Result<Self> {
        let slot_bytes = (max_tokens.max(1) * row_dim * 2).max(PLE_ALIGN);
        let aligned = slot_bytes.div_ceil(PLE_ALIGN) * PLE_ALIGN;
        let mut arena = TieredHostOffload::new(aligned * 2 + PLE_ALIGN)?;
        let slot0 = arena.reserve(slot_bytes, PLE_ALIGN)?;
        let slot1 = arena.reserve(slot_bytes, PLE_ALIGN)?;
        Ok(Self {
            source,
            row_dim,
            copy_stream: Stream::new()?,
            arena,
            slots: [slot0, slot1],
            slot_copy_done: [Event::new_sync_only()?, Event::new_sync_only()?],
            slot_in_flight: [false, false],
            ple_ready: Event::new_sync_only()?,
            ple_consumed: Event::new_sync_only()?,
            has_consumed: false,
            next_slot: 0,
        })
    }

    pub(super) fn sync_all(&mut self) -> Result<()> {
        self.copy_stream.synchronize()?;
        self.slot_in_flight = [false, false];
        self.has_consumed = false;
        Ok(())
    }

    pub(super) fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }
}

pub(super) fn validate_ple_table(
    model: &Model,
    config: &ModelConfig,
    prefix: &str,
) -> Result<Option<(PleSource, usize)>> {
    let Some(ple) = &config.ple else {
        return Ok(None);
    };
    let eos_id = config.eos_token_ids.first().copied().unwrap_or(0);
    if let Some(official) = OfficialPleLookup::discover(model, prefix, ple.layer, eos_id)? {
        let dim = official.embed_dim();
        return Ok(Some((PleSource::Official(official), dim)));
    }
    let table_name = resolve_ple_table_name(model, prefix);
    let (info, bytes) = model
        .weights
        .tensor(&table_name)
        .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
    let expected = [ple.rows, u64::from(ple.row_dim)];
    if info.shape.as_slice() != expected {
        return Err(EngineError::InvalidWeight {
            name: table_name,
            detail: format!("expected shape {expected:?}, got {:?}", info.shape),
        });
    }
    let (is_fp8, elem_bytes) = match info.dtype {
        Dtype::Bf16 => (false, 2usize),
        Dtype::F8E4M3 => (true, 1usize),
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: table_name,
                detail: format!("expected BF16 or F8E4M3, got {other:?}"),
            });
        }
    };
    let expected_bytes = usize::try_from(ple.rows)
        .ok()
        .and_then(|r| r.checked_mul(ple.row_dim as usize))
        .and_then(|elems| elems.checked_mul(elem_bytes))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: table_name.clone(),
            detail: "PLE table byte size overflow".to_owned(),
        })?;
    if bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: table_name,
            detail: format!("expected {expected_bytes} bytes, got {}", bytes.len()),
        });
    }
    let scale_name = format!("{table_name}_scale_inv");
    if is_fp8 {
        if let Some((scale_info, scale_bytes)) = model.weights.tensor(&scale_name) {
            let sr = (ple.rows as usize).div_ceil(128);
            let sc = (ple.row_dim as usize).div_ceil(128);
            if scale_info.dtype != Dtype::F32 || scale_bytes.len() != sr * sc * 4 {
                return Err(EngineError::InvalidWeight {
                    name: scale_name,
                    detail: format!("expected {sr}x{sc} F32 scale_inv"),
                });
            }
        }
    }
    Ok(Some((
        PleSource::Legacy {
            table_name,
            scale_name,
            is_fp8,
        },
        ple.row_dim as usize,
    )))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_official_ple_single(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    conv_tail: &Region,
    key_proj: &LinearWeights,
    value_proj: &LinearWeights,
    norm_key: DevicePtr,
    norm_query: DevicePtr,
    norm_conv: DevicePtr,
    conv_w: DevicePtr,
    conv_kernel: u32,
    dilation: u32,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    let h = config.hidden_size;
    let b = config.hyper_branches;
    let bh = b * h;
    // SAFETY: PLE scratch buffers and `conv_tail` stay live on `stream`.
    unsafe {
        linear.forward(
            stream,
            key_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.hc_mix_up.device_ptr(),
            t,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.hc_mix_up.device_ptr(),
                weight: norm_key,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        linear.forward(
            stream,
            value_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.ple_val.device_ptr(),
            t,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.residual_stream.device_ptr(),
                weight: norm_query,
                out: scratch.hc_normed.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        ops.ple_gated_value(
            stream,
            PleGatedValueArgs {
                key_normed: scratch.hc_mix_up.device_ptr(),
                query_normed: scratch.hc_normed.device_ptr(),
                value: scratch.ple_val.device_ptr(),
                out: scratch.ple_conv_in.device_ptr(),
                tokens: t_u32,
                branches: b,
                hidden: h,
            },
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.ple_conv_in.device_ptr(),
                weight: norm_conv,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        ops.dilated_conv1d_silu(
            stream,
            DilatedConvArgs {
                x_in: scratch.hc_mix_up.device_ptr(),
                conv_w,
                conv_tail: conv_tail.device_ptr(),
                x_out: scratch.ple_conv_out.device_ptr(),
                tokens: t_u32,
                channels: bh,
                conv_k: conv_kernel,
                dilation,
            },
        )?;
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_in.device_ptr(),
            t_u32 * bh,
        )?;
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_out.device_ptr(),
            t_u32 * bh,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_official_ple_batch(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    slots: &[SequenceState],
    slot_indices: &[usize],
    spec_ring: Option<&SpeculativeRollbackRing>,
    key_proj: &LinearWeights,
    value_proj: &LinearWeights,
    norm_key: DevicePtr,
    norm_query: DevicePtr,
    norm_conv: DevicePtr,
    conv_w: DevicePtr,
    conv_kernel: u32,
    dilation: u32,
    scratch: &ForwardScratch,
    config: &ModelConfig,
) -> Result<()> {
    let batch = slot_indices.len();
    let t_u32 = batch as u32;
    let h = config.hidden_size;
    let b = config.hyper_branches;
    let bh = b * h;
    // SAFETY: batched PLE scratch buffers and per-slot `ple_conv_tail` stay live on `stream`.
    unsafe {
        linear.forward(
            stream,
            key_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.hc_mix_up.device_ptr(),
            batch,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.hc_mix_up.device_ptr(),
                weight: norm_key,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        linear.forward(
            stream,
            value_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.ple_val.device_ptr(),
            batch,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.residual_stream.device_ptr(),
                weight: norm_query,
                out: scratch.hc_normed.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        ops.ple_gated_value(
            stream,
            PleGatedValueArgs {
                key_normed: scratch.hc_mix_up.device_ptr(),
                query_normed: scratch.hc_normed.device_ptr(),
                value: scratch.ple_val.device_ptr(),
                out: scratch.ple_conv_in.device_ptr(),
                tokens: t_u32,
                branches: b,
                hidden: h,
            },
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.ple_conv_in.device_ptr(),
                weight: norm_conv,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        let row_bytes = bh as usize * 2;
        for (row_idx, &slot) in slot_indices.iter().enumerate() {
            let tail = slots[slot]
                .ple_conv_tail
                .as_ref()
                .expect("PLE conv tail allocated when PLE enabled");
            ops.dilated_conv1d_silu(
                stream,
                DilatedConvArgs {
                    x_in: scratch.hc_mix_up.device_ptr().offset(row_idx * row_bytes),
                    conv_w,
                    conv_tail: tail.device_ptr(),
                    x_out: scratch
                        .ple_conv_out
                        .device_ptr()
                        .offset(row_idx * row_bytes),
                    tokens: 1,
                    channels: bh,
                    conv_k: conv_kernel,
                    dilation,
                },
            )?;
            if let Some(ring) = spec_ring
                && let Some(Some(backup)) = ring.ple_conv_tails.get(row_idx)
            {
                backup.device_ptr().copy_from_device_async(
                    tail.device_ptr(),
                    tail.bytes(),
                    stream,
                )?;
            }
        }
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_in.device_ptr(),
            t_u32 * bh,
        )?;
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_out.device_ptr(),
            t_u32 * bh,
        )?;
    }
    Ok(())
}

impl Qwen4Runtime {
    pub(super) fn enqueue_ple_prefetch_slot(
        &mut self,
        slot: usize,
        t: usize,
        start_pos: usize,
        on_main_stream: bool,
    ) -> Result<()> {
        if let Some(uple) = &self.weights.unified_ple {
            let history = &self.slots[slot].token_history;
            let mut triples = Vec::with_capacity(t * 12);
            for step in 0..t {
                let pos = start_pos + step;
                let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
                let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
                let t2 = history[pos];
                triples.extend_from_slice(&t0.to_le_bytes());
                triples.extend_from_slice(&t1.to_le_bytes());
                triples.extend_from_slice(&t2.to_le_bytes());
            }
            self.scratch
                .ple_triples
                .write_from_host_on_stream(&triples, &self.stream)?;
            // SAFETY: `unified_ple` lives in `UnifiedCoherentArena` and `ple_gathered` holds `t * row_dim`.
            unsafe {
                self.ops.ple_gather_gpu(
                    &self.stream,
                    PleGatherGpuArgs {
                        table: uple.table,
                        scale_inv: uple.scale_inv,
                        triples: self.scratch.ple_triples.device_ptr(),
                        out: self.scratch.ple_gathered.device_ptr(),
                        tokens: t as u32,
                        row_dim: uple.row_dim,
                        num_entries: uple.num_entries,
                        rows_per_token: uple.rows_per_token,
                        is_fp8: uple.is_fp8,
                    },
                )?;
            }
            return Ok(());
        }
        let (Some(ple), Some(ring)) = (&self.config.ple, &mut self.ple_ring) else {
            return Ok(());
        };
        match &ring.source {
            PleSource::Official(official) => {
                self.scratch.host_ple_bf16.clear();
                let history = &self.slots[slot].token_history;
                official.append_prefill_rows(
                    &self.model,
                    history,
                    start_pos,
                    t,
                    &mut self.scratch.host_ple_bf16,
                );
            }
            PleSource::Legacy {
                table_name,
                scale_name,
                is_fp8,
            } => {
                let (_, table_bytes) = self
                    .model
                    .weights
                    .tensor(table_name)
                    .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
                if *is_fp8 {
                    let scale_bytes = self
                        .model
                        .weights
                        .tensor(scale_name)
                        .map(|(_, bytes)| bytes);
                    gather_ple_rows_fp8(
                        table_bytes,
                        scale_bytes,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &self.slots[slot].token_history,
                        start_pos,
                        t,
                        &mut self.scratch.host_ple_bf16,
                    );
                } else {
                    gather_ple_rows(
                        table_bytes,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &self.slots[slot].token_history,
                        start_pos,
                        t,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
        }
        self.submit_ple_staging_copy(on_main_stream)
    }

    pub(super) fn enqueue_ple_prefetch_batch(
        &mut self,
        slot_indices: &[usize],
        start_positions: &[usize],
    ) -> Result<()> {
        if let Some(uple) = &self.weights.unified_ple {
            let t = slot_indices.len();
            let mut triples = Vec::with_capacity(t * 12);
            for (&slot, &pos) in slot_indices.iter().zip(start_positions.iter()) {
                let history = &self.slots[slot].token_history;
                let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
                let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
                let t2 = history[pos];
                triples.extend_from_slice(&t0.to_le_bytes());
                triples.extend_from_slice(&t1.to_le_bytes());
                triples.extend_from_slice(&t2.to_le_bytes());
            }
            self.scratch
                .ple_triples
                .write_from_host_on_stream(&triples, &self.stream)?;
            // SAFETY: `unified_ple` lives in `UnifiedCoherentArena` and `ple_gathered` holds `t * row_dim`.
            unsafe {
                self.ops.ple_gather_gpu(
                    &self.stream,
                    PleGatherGpuArgs {
                        table: uple.table,
                        scale_inv: uple.scale_inv,
                        triples: self.scratch.ple_triples.device_ptr(),
                        out: self.scratch.ple_gathered.device_ptr(),
                        tokens: t as u32,
                        row_dim: uple.row_dim,
                        num_entries: uple.num_entries,
                        rows_per_token: uple.rows_per_token,
                        is_fp8: uple.is_fp8,
                    },
                )?;
            }
            return Ok(());
        }
        let (Some(ple), Some(ring)) = (&self.config.ple, &mut self.ple_ring) else {
            return Ok(());
        };
        self.scratch.host_ple_bf16.clear();
        match &ring.source {
            PleSource::Official(official) => {
                for (&slot, &pos) in slot_indices.iter().zip(start_positions.iter()) {
                    official.append_row_for_token(
                        &self.model,
                        &self.slots[slot].token_history,
                        pos,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
            PleSource::Legacy {
                table_name,
                scale_name,
                is_fp8,
            } => {
                let (_, table_bytes) = self
                    .model
                    .weights
                    .tensor(table_name)
                    .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
                let scale_bytes = if *is_fp8 {
                    self.model
                        .weights
                        .tensor(scale_name)
                        .map(|(_, bytes)| bytes)
                } else {
                    None
                };
                for (&slot, &pos) in slot_indices.iter().zip(start_positions.iter()) {
                    append_ple_row_for_token(
                        table_bytes,
                        scale_bytes,
                        *is_fp8,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &self.slots[slot].token_history,
                        pos,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
        }
        self.submit_ple_staging_copy(false)
    }

    pub(super) fn submit_ple_staging_copy(&mut self, on_main_stream: bool) -> Result<()> {
        let Some(ring) = &mut self.ple_ring else {
            return Ok(());
        };
        let slot = ring.next_slot;
        ring.next_slot ^= 1;
        if ring.slot_in_flight[slot] {
            ring.slot_copy_done[slot].synchronize()?;
            ring.slot_in_flight[slot] = false;
        }
        let copy_bytes = self.scratch.host_ple_bf16.len();
        // SAFETY: `slot_copy_done[slot]` has completed so no DMA reads `ring.slots[slot]`.
        unsafe {
            ring.slots[slot].write_host_mapped(&self.scratch.host_ple_bf16)?;
        }
        if on_main_stream {
            // Same-stream H2D avoids the ~250 us Windows WDDM cross-stream event barrier
            // for small decode/tree PLE batches (<= 64 KiB takes ~1.3 us on PCIe 5.0).
            unsafe {
                self.scratch.ple_gathered.copy_from_region_async(
                    &ring.slots[slot],
                    copy_bytes,
                    &self.stream,
                )?;
            }
            ring.slot_copy_done[slot].record(&self.stream)?;
            ring.slot_in_flight[slot] = true;
            return Ok(());
        }
        if ring.has_consumed {
            ring.copy_stream.wait_event(&ring.ple_consumed)?;
        }
        // SAFETY: `ple_consumed` protects `scratch.ple_gathered` and `slot_copy_done[slot]`
        // protects `ring.slots[slot]` until `copy_stream` finishes this transfer.
        unsafe {
            self.scratch.ple_gathered.copy_from_region_async(
                &ring.slots[slot],
                copy_bytes,
                &ring.copy_stream,
            )?;
        }
        ring.ple_ready.record(&ring.copy_stream)?;
        ring.slot_copy_done[slot].record(&ring.copy_stream)?;
        ring.slot_in_flight[slot] = true;
        Ok(())
    }
}
