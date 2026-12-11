use ion_hal::Region;
use ion_kernels::linear::{LinearWeights, WeightFormat};
use ion_model::arch::{IqFormat, IqProjections, NEURON_SPLIT_MAX_CHUNKS, neuron_split_bank_bytes};
use ion_model::{Dtype, Model};

use super::super::expert_cache::{ColdExpert, LayerExpertTables};
use super::linear::{upload_gate_up_linear, upload_linear};
use super::tensor::check_shape_and_bytes;
use super::{MoeWeights, RoutedFormat, SharedExpertWeights, WeightArenas};

use crate::error::{EngineError, Result};
use crate::plan::Pool;

struct RoutedExpertTables {
    expert_format: RoutedFormat,
    up_format: Option<IqFormat>,
    down_format: RoutedFormat,
    iq_q8_decode: bool,
    has_scales: bool,
    has_meta: bool,
    has_tensor_scales: bool,
    gu_data_ptrs: Vec<u8>,
    gu_scale_ptrs: Vec<u8>,
    gu_meta_ptrs: Vec<u8>,
    gu_tensor_scales: Vec<u8>,
    down_data_ptrs: Vec<u8>,
    down_scale_ptrs: Vec<u8>,
    down_meta_ptrs: Vec<u8>,
    down_tensor_scales: Vec<u8>,
    gu_splits: Vec<u8>,
    down_splits: Vec<u8>,
    cold_experts: Vec<ColdExpert>,
    slot_sizes: [usize; 6],
}

impl RoutedExpertTables {
    fn with_capacity(routed_experts: usize) -> Self {
        Self {
            expert_format: RoutedFormat::Linear(WeightFormat::Bf16),
            up_format: None,
            down_format: RoutedFormat::Linear(WeightFormat::Bf16),
            iq_q8_decode: false,
            has_scales: false,
            has_meta: false,
            has_tensor_scales: false,
            gu_data_ptrs: Vec::with_capacity(routed_experts * 8),
            gu_scale_ptrs: Vec::with_capacity(routed_experts * 8),
            gu_meta_ptrs: Vec::with_capacity(routed_experts * 8),
            gu_tensor_scales: Vec::with_capacity(routed_experts * 8),
            down_data_ptrs: Vec::with_capacity(routed_experts * 8),
            down_scale_ptrs: Vec::with_capacity(routed_experts * 8),
            down_meta_ptrs: Vec::with_capacity(routed_experts * 8),
            down_tensor_scales: Vec::with_capacity(routed_experts * 4),
            gu_splits: Vec::new(),
            down_splits: Vec::new(),
            cold_experts: Vec::new(),
            slot_sizes: [0usize; 6],
        }
    }

    fn push_expert(
        &mut self,
        index: usize,
        name: &str,
        gu: &LinearWeights,
        dn: &LinearWeights,
    ) -> Result<()> {
        if index == 0 {
            self.expert_format = RoutedFormat::Linear(gu.format);
            self.down_format = RoutedFormat::Linear(dn.format);
        }
        if RoutedFormat::Linear(gu.format) != self.expert_format || dn.format != gu.format {
            return Err(EngineError::InvalidWeight {
                name: name.to_owned(),
                detail: "routed experts in a layer must share one weight format".to_owned(),
            });
        }
        self.has_scales |= gu.scales.is_some() || dn.scales.is_some();
        self.has_meta |= gu.zeros_or_meta.is_some() || dn.zeros_or_meta.is_some();
        self.has_tensor_scales |= gu.format == WeightFormat::Nvfp4;

        push_ptr(&mut self.gu_data_ptrs, gu.data.0);
        push_ptr(&mut self.gu_scale_ptrs, gu.scales.map_or(0, |p| p.0));
        push_ptr(&mut self.gu_meta_ptrs, gu.zeros_or_meta.map_or(0, |p| p.0));
        self.gu_tensor_scales
            .extend_from_slice(&gu.tensor_scale.to_le_bytes());
        self.gu_tensor_scales
            .extend_from_slice(&gu.tensor_scale_hi.to_le_bytes());

        push_ptr(&mut self.down_data_ptrs, dn.data.0);
        push_ptr(&mut self.down_scale_ptrs, dn.scales.map_or(0, |p| p.0));
        push_ptr(
            &mut self.down_meta_ptrs,
            dn.zeros_or_meta.map_or(0, |p| p.0),
        );
        self.down_tensor_scales
            .extend_from_slice(&dn.tensor_scale.to_le_bytes());
        Ok(())
    }

    fn record_tiered(&mut self, cold: ColdExpert) {
        let sizes = [
            cold.gu_data.bytes(),
            cold.gu_scales.as_ref().map_or(0, Region::bytes),
            cold.gu_meta.as_ref().map_or(0, Region::bytes),
            cold.down_data.bytes(),
            cold.down_scales.as_ref().map_or(0, Region::bytes),
            cold.down_meta.as_ref().map_or(0, Region::bytes),
        ];
        for (dst, src) in self.slot_sizes.iter_mut().zip(sizes) {
            *dst = (*dst).max(src);
        }
        self.cold_experts.push(cold);
    }
}

fn push_ptr(dst: &mut Vec<u8>, ptr: u64) {
    dst.extend_from_slice(&ptr.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn load_routed_experts(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    h: usize,
    routed_experts: usize,
    expert_inter: usize,
    expert_pool: Pool,
    tiered_experts: bool,
    iq: Option<IqProjections>,
) -> Result<RoutedExpertTables> {
    let fused_gu = format!("{p}.mlp.experts.gate_up_proj");
    if iq.is_some() || model.weights.contains(&fused_gu) {
        return load_fused_routed_experts(
            model,
            arenas,
            p,
            h,
            routed_experts,
            expert_inter,
            expert_pool,
            tiered_experts,
            iq,
        );
    }

    let mut out = RoutedExpertTables::with_capacity(routed_experts);
    for e in 0..routed_experts {
        let ep = format!("{p}.mlp.experts.{e}");
        let (gu_w, gu_data, gu_scales, gu_meta) =
            upload_gate_up_linear(model, arenas, expert_pool, &ep, expert_inter, h)?;
        let (dn_w, down_data, down_scales, down_meta) = upload_linear(
            model,
            arenas,
            expert_pool,
            &format!("{ep}.down_proj.weight"),
            h,
            expert_inter,
        )?;
        out.push_expert(e, &ep, &gu_w, &dn_w)?;
        if tiered_experts {
            out.record_tiered(ColdExpert {
                gu_data,
                gu_scales,
                gu_meta,
                down_data,
                down_scales,
                down_meta,
            });
        }
    }
    Ok(out)
}

/// Uploads each fused tensor once and builds expert pointers from its physical expert stride.
#[allow(clippy::too_many_arguments)]
fn load_fused_routed_experts(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    h: usize,
    routed_experts: usize,
    expert_inter: usize,
    expert_pool: Pool,
    tiered_experts: bool,
    iq: Option<IqProjections>,
) -> Result<RoutedExpertTables> {
    if let Some(formats) = iq
        && formats.gate_up.is_neuron_split()
    {
        return load_neuron_split_routed_experts(
            model,
            arenas,
            p,
            routed_experts,
            expert_pool,
            tiered_experts,
            formats,
        );
    }
    let (keys, dtype, shapes, element_bytes) = match iq {
        Some(formats) => (
            formats.tensor_keys(),
            Dtype::U8,
            formats.shapes(routed_experts as u32, h as u32, expert_inter as u32)?,
            1,
        ),
        None => (
            ["gate_up_proj", "down_proj"],
            Dtype::Bf16,
            [
                vec![routed_experts as u64, (2 * expert_inter) as u64, h as u64],
                vec![routed_experts as u64, h as u64, expert_inter as u64],
            ],
            2,
        ),
    };
    let gu_name = format!("{p}.mlp.experts.{}", keys[0]);
    let dn_name = format!("{p}.mlp.experts.{}", keys[1]);
    let (gu_info, gu_bytes) = model
        .weights
        .tensor(&gu_name)
        .ok_or_else(|| EngineError::MissingWeight(gu_name.clone()))?;
    let (dn_info, dn_bytes) = model
        .weights
        .tensor(&dn_name)
        .ok_or_else(|| EngineError::MissingWeight(dn_name.clone()))?;
    if gu_info.dtype != dtype || dn_info.dtype != dtype {
        return Err(EngineError::InvalidWeight {
            name: gu_name,
            detail: format!(
                "expected {dtype:?} fused experts, got {:?}/{:?}",
                gu_info.dtype, dn_info.dtype
            ),
        });
    }
    check_shape_and_bytes(
        &gu_name,
        &gu_info.shape,
        &shapes[0],
        gu_bytes.len(),
        element_bytes,
    )?;
    check_shape_and_bytes(
        &dn_name,
        &dn_info.shape,
        &shapes[1],
        dn_bytes.len(),
        element_bytes,
    )?;

    let gu_stride = gu_bytes.len() / routed_experts;
    let dn_stride = dn_bytes.len() / routed_experts;
    let gu_reg = arenas.reserve(expert_pool, gu_bytes.len())?;
    gu_reg.write_from_host(gu_bytes)?;
    let dn_reg = arenas.reserve(expert_pool, dn_bytes.len())?;
    dn_reg.write_from_host(dn_bytes)?;

    let mut out = RoutedExpertTables::with_capacity(routed_experts);
    if let Some(formats) = iq {
        out.expert_format = if formats.is_w3() {
            RoutedFormat::W3(formats.gate_up)
        } else {
            RoutedFormat::Ggml(formats.gate_up)
        };
        out.up_format = formats.up;
        out.down_format = if formats.is_w3() {
            RoutedFormat::W3(formats.down)
        } else {
            RoutedFormat::Ggml(formats.down)
        };
        out.iq_q8_decode = formats.q8_decode;
    }
    for e in 0..routed_experts {
        let gu_sub = gu_reg.subregion(e * gu_stride, gu_stride)?;
        let dn_sub = dn_reg.subregion(e * dn_stride, dn_stride)?;
        push_ptr(&mut out.gu_data_ptrs, gu_sub.device_ptr().0);
        push_ptr(&mut out.down_data_ptrs, dn_sub.device_ptr().0);
        if tiered_experts {
            out.record_tiered(ColdExpert {
                gu_data: gu_sub,
                gu_scales: None,
                gu_meta: None,
                down_data: dn_sub,
                down_scales: None,
                down_meta: None,
            });
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn load_neuron_split_routed_experts(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    routed_experts: usize,
    expert_pool: Pool,
    tiered_experts: bool,
    formats: IqProjections,
) -> Result<RoutedExpertTables> {
    let is_v3 = formats.gate_up.is_neuron_split_v3();
    let splits_name = format!("{p}.mlp.experts.ion_splits");
    let gu_name = format!("{p}.mlp.experts.ion_gate_up");
    let dn_name = format!("{p}.mlp.experts.ion_down");
    let (sp_info, sp_bytes) = model
        .weights
        .tensor(&splits_name)
        .ok_or_else(|| EngineError::MissingWeight(splits_name.clone()))?;
    let (gu_info, gu_bytes) = model
        .weights
        .tensor(&gu_name)
        .ok_or_else(|| EngineError::MissingWeight(gu_name.clone()))?;
    let (dn_info, dn_bytes) = model
        .weights
        .tensor(&dn_name)
        .ok_or_else(|| EngineError::MissingWeight(dn_name.clone()))?;
    if sp_info.dtype != Dtype::U8 || gu_info.dtype != Dtype::U8 || dn_info.dtype != Dtype::U8 {
        return Err(EngineError::InvalidWeight {
            name: splits_name,
            detail: "expected U8 tensors for neuron-split routed experts".into(),
        });
    }
    let split_cols = if is_v3 { 3 } else { 2 };
    if sp_bytes.len() != routed_experts * split_cols {
        return Err(EngineError::InvalidWeight {
            name: splits_name,
            detail: format!(
                "expected {} split bytes, got {}",
                routed_experts * split_cols,
                sp_bytes.len()
            ),
        });
    }

    let mut gu_splits = Vec::with_capacity(routed_experts * if is_v3 { 2 } else { 1 });
    let mut dn_splits = Vec::with_capacity(routed_experts);
    let mut gu_offsets = Vec::with_capacity(routed_experts);
    let mut dn_offsets = Vec::with_capacity(routed_experts);
    let mut gu_total = 0usize;
    let mut dn_total = 0usize;
    if is_v3 {
        for (e, triple) in sp_bytes.chunks_exact(3).enumerate() {
            let (s_g, s_u, s_d) = (triple[0], triple[1], triple[2]);
            if s_g > NEURON_SPLIT_MAX_CHUNKS
                || s_u > NEURON_SPLIT_MAX_CHUNKS
                || s_d > NEURON_SPLIT_MAX_CHUNKS
            {
                return Err(EngineError::InvalidWeight {
                    name: splits_name,
                    detail: format!("expert {e} has invalid v3 split ({s_g}, {s_u}, {s_d})"),
                });
            }
            let gu_len = (neuron_split_bank_bytes(s_g) + neuron_split_bank_bytes(s_u)) as usize;
            let dn_len = neuron_split_bank_bytes(s_d) as usize;
            gu_splits.push(s_g);
            gu_splits.push(s_u);
            dn_splits.push(s_d);
            gu_offsets.push((gu_total, gu_len));
            dn_offsets.push((dn_total, dn_len));
            gu_total += gu_len;
            dn_total += dn_len;
        }
    } else {
        for (e, pair) in sp_bytes.chunks_exact(2).enumerate() {
            let s_gu = pair[0];
            let s_dn = pair[1];
            if s_gu > NEURON_SPLIT_MAX_CHUNKS || s_dn > NEURON_SPLIT_MAX_CHUNKS {
                return Err(EngineError::InvalidWeight {
                    name: splits_name,
                    detail: format!("expert {e} has invalid split ({s_gu}, {s_dn})"),
                });
            }
            let gu_len = (2 * neuron_split_bank_bytes(s_gu)) as usize;
            let dn_len = neuron_split_bank_bytes(s_dn) as usize;
            gu_splits.push(s_gu);
            dn_splits.push(s_dn);
            gu_offsets.push((gu_total, gu_len));
            dn_offsets.push((dn_total, dn_len));
            gu_total += gu_len;
            dn_total += dn_len;
        }
    }
    if gu_bytes.len() != gu_total || dn_bytes.len() != dn_total {
        return Err(EngineError::InvalidWeight {
            name: gu_name,
            detail: format!(
                "neuron-split bank size mismatch: expected ({gu_total}, {dn_total}), got ({}, {})",
                gu_bytes.len(),
                dn_bytes.len()
            ),
        });
    }

    let gu_reg = arenas.reserve(expert_pool, gu_bytes.len())?;
    gu_reg.write_from_host(gu_bytes)?;
    let dn_reg = arenas.reserve(expert_pool, dn_bytes.len())?;
    dn_reg.write_from_host(dn_bytes)?;

    let mut out = RoutedExpertTables::with_capacity(routed_experts);
    out.expert_format = RoutedFormat::W3(formats.gate_up);
    out.down_format = RoutedFormat::W3(formats.down);
    out.gu_splits = gu_splits;
    out.down_splits = dn_splits;
    if is_v3 {
        let scales_name = format!("{p}.mlp.experts.ion_bank_scales");
        let (sc_info, sc_bytes) = model
            .weights
            .tensor(&scales_name)
            .ok_or_else(|| EngineError::MissingWeight(scales_name.clone()))?;
        if sc_info.dtype != Dtype::F32 || sc_bytes.len() != routed_experts * 3 * 4 {
            return Err(EngineError::InvalidWeight {
                name: scales_name,
                detail: format!(
                    "expected {} F32 bank scale bytes, got {:?} ({} bytes)",
                    routed_experts * 3 * 4,
                    sc_info.dtype,
                    sc_bytes.len()
                ),
            });
        }
        out.has_tensor_scales = true;
        for triple in sc_bytes.chunks_exact(12) {
            out.gu_tensor_scales.extend_from_slice(&triple[0..8]);
            out.down_tensor_scales.extend_from_slice(&triple[8..12]);
        }
    }
    for e in 0..routed_experts {
        let (gu_off, gu_len) = gu_offsets[e];
        let (dn_off, dn_len) = dn_offsets[e];
        let gu_sub = gu_reg.subregion(gu_off, gu_len)?;
        let dn_sub = dn_reg.subregion(dn_off, dn_len)?;
        push_ptr(&mut out.gu_data_ptrs, gu_sub.device_ptr().0);
        push_ptr(&mut out.down_data_ptrs, dn_sub.device_ptr().0);
        if tiered_experts {
            out.record_tiered(ColdExpert {
                gu_data: gu_sub,
                gu_scales: None,
                gu_meta: None,
                down_data: dn_sub,
                down_scales: None,
                down_meta: None,
            });
        }
    }
    Ok(out)
}

fn load_shared_expert(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    h: usize,
    shared_inter: usize,
    dense_pool: Pool,
) -> Result<Option<SharedExpertWeights>> {
    if shared_inter == 0 {
        return Ok(None);
    }
    let sp = format!("{p}.mlp.shared_expert");
    Ok(Some(SharedExpertWeights {
        gate_up: upload_gate_up_linear(model, arenas, dense_pool, &sp, shared_inter, h)?.0,
        down: upload_linear(
            model,
            arenas,
            dense_pool,
            &format!("{sp}.down_proj.weight"),
            h,
            shared_inter,
        )?
        .0,
        gate: upload_linear(
            model,
            arenas,
            dense_pool,
            &format!("{p}.mlp.shared_expert_gate.weight"),
            1,
            h,
        )?
        .0,
    }))
}

fn upload_optional_table(
    arenas: &mut WeightArenas,
    pool: Pool,
    enabled: bool,
    bytes: &[u8],
) -> Result<Option<Region>> {
    if !enabled {
        return Ok(None);
    }
    let reg = arenas.reserve(pool, bytes.len())?;
    reg.write_from_host(bytes)?;
    Ok(Some(reg))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn load_moe(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    dense_pool: Pool,
    h: usize,
    routed_experts: usize,
    expert_inter: usize,
    shared_inter: usize,
    tiered_experts: bool,
    iq: Option<IqProjections>,
) -> Result<(
    MoeWeights,
    Vec<ColdExpert>,
    Option<LayerExpertTables>,
    [usize; 6],
)> {
    let router = upload_linear(
        model,
        arenas,
        dense_pool,
        &format!("{p}.mlp.gate.weight"),
        routed_experts,
        h,
    )?
    .0;
    let expert_pool = if tiered_experts {
        Pool::PinnedHost
    } else {
        dense_pool
    };
    let routed = load_routed_experts(
        model,
        arenas,
        p,
        h,
        routed_experts,
        expert_inter,
        expert_pool,
        tiered_experts,
        iq,
    )?;
    let shared = load_shared_expert(model, arenas, p, h, shared_inter, dense_pool)?;

    let gu_data_reg = upload_optional_table(arenas, dense_pool, true, &routed.gu_data_ptrs)?
        .expect("always enabled");
    let gu_scale_reg =
        upload_optional_table(arenas, dense_pool, routed.has_scales, &routed.gu_scale_ptrs)?;
    let gu_meta_reg =
        upload_optional_table(arenas, dense_pool, routed.has_meta, &routed.gu_meta_ptrs)?;
    let gu_ts_reg = upload_optional_table(
        arenas,
        dense_pool,
        routed.has_tensor_scales,
        &routed.gu_tensor_scales,
    )?;
    let dn_data_reg = upload_optional_table(arenas, dense_pool, true, &routed.down_data_ptrs)?
        .expect("always enabled");
    let dn_scale_reg = upload_optional_table(
        arenas,
        dense_pool,
        routed.has_scales,
        &routed.down_scale_ptrs,
    )?;
    let dn_meta_reg =
        upload_optional_table(arenas, dense_pool, routed.has_meta, &routed.down_meta_ptrs)?;
    let dn_ts_reg = upload_optional_table(
        arenas,
        dense_pool,
        routed.has_tensor_scales,
        &routed.down_tensor_scales,
    )?;
    let gu_splits_reg = upload_optional_table(
        arenas,
        dense_pool,
        !routed.gu_splits.is_empty(),
        &routed.gu_splits,
    )?;
    let dn_splits_reg = upload_optional_table(
        arenas,
        dense_pool,
        !routed.down_splits.is_empty(),
        &routed.down_splits,
    )?;

    let moe = MoeWeights {
        router,
        expert_format: routed.expert_format,
        up_format: routed.up_format,
        down_format: routed.down_format,
        iq_q8_decode: routed.iq_q8_decode,
        gu_data_ptrs: gu_data_reg.device_ptr(),
        gu_scale_ptrs: gu_scale_reg.as_ref().map(Region::device_ptr),
        gu_meta_ptrs: gu_meta_reg.as_ref().map(Region::device_ptr),
        gu_tensor_scales: gu_ts_reg.as_ref().map(Region::device_ptr),
        down_data_ptrs: dn_data_reg.device_ptr(),
        down_scale_ptrs: dn_scale_reg.as_ref().map(Region::device_ptr),
        down_meta_ptrs: dn_meta_reg.as_ref().map(Region::device_ptr),
        down_tensor_scales: dn_ts_reg.as_ref().map(Region::device_ptr),
        gu_splits: gu_splits_reg.as_ref().map(Region::device_ptr),
        down_splits: dn_splits_reg.as_ref().map(Region::device_ptr),
        shared,
    };

    let tables = tiered_experts.then_some(LayerExpertTables {
        gu_data_ptrs: gu_data_reg,
        gu_scale_ptrs: gu_scale_reg,
        gu_meta_ptrs: gu_meta_reg,
        down_data_ptrs: dn_data_reg,
        down_scale_ptrs: dn_scale_reg,
        down_meta_ptrs: dn_meta_reg,
    });

    Ok((moe, routed.cold_experts, tables, routed.slot_sizes))
}
