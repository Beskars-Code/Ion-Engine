//! Small-batch (`M <= 16`) Blackwell FP4xFP4 projections with a second FP4 pass for the activation residual.
use std::ffi::c_void;

use ion_hal::{DevicePtr, DiscreteVramArena, LaunchConfig, MemoryBackend, Module, Region, Stream};

use super::{LinearLayout, LinearWeights};
use crate::{Result, images};

pub(super) const MAX_ROWS: usize = 16;
pub(super) const MAX_WIDTH: usize = 2048;
// Two passes of half-byte values (total 1 byte/element) and two one-byte scales per group of 16
// (total 1/8 byte/element), plus one FP32 scale per row.
const MAX_CODE_BYTES: usize = MAX_ROWS * MAX_WIDTH;
const MAX_SCALE_BYTES: usize = MAX_CODE_BYTES / 8;
pub const DENSE_RESIDUAL_WORKSPACE_BYTES: usize =
    MAX_CODE_BYTES + MAX_SCALE_BYTES + MAX_ROWS * size_of::<f32>();

pub(super) struct ResidualFp4 {
    module: Module,
    scratch: Region,
}

impl ResidualFp4 {
    pub fn new() -> Result<Self> {
        let module = images::load_embedded("dense_a4")?;
        let scratch = DiscreteVramArena::new(DENSE_RESIDUAL_WORKSPACE_BYTES)?
            .reserve(DENSE_RESIDUAL_WORKSPACE_BYTES, 256)?;
        Ok(Self { module, scratch })
    }

    pub fn supports(weights: &LinearWeights, tokens: usize) -> bool {
        matches!(
            weights.layout,
            LinearLayout::RowMajor | LinearLayout::Nvfp4TilePlanes
        ) && (5..=MAX_ROWS).contains(&tokens)
            && weights.in_features == 2048
            && matches!(weights.out_features, 4096 | 8192)
    }

    /// Both kernels enqueue on the target runtime's stream and reuse the same scratch region.
    pub unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        unsafe {
            self.pack_x(stream, x, tokens as u32, weights.in_features as u32)?;
            self.project_packed(stream, weights, y, tokens as u32)
        }
    }

    /// Packs `x` once into `self.scratch` and projects two weight matrices sharing `x`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_pair(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let rows = tokens as u32;
        unsafe {
            self.pack_x(stream, x, rows, w1.in_features as u32)?;
            self.project_packed(stream, w1, y1, rows)?;
            self.project_packed(stream, w2, y2, rows)
        }
    }

    /// Packs `x` once into `self.scratch` and projects three weight matrices sharing `x`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_triple(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        w3: &LinearWeights,
        y3: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let rows = tokens as u32;
        unsafe {
            self.pack_x(stream, x, rows, w1.in_features as u32)?;
            self.project_packed(stream, w1, y1, rows)?;
            self.project_packed(stream, w2, y2, rows)?;
            self.project_packed(stream, w3, y3, rows)
        }
    }

    unsafe fn pack_x(&self, stream: &Stream, x: DevicePtr, rows: u32, width: u32) -> Result<()> {
        let codes = self.scratch.device_ptr();
        let scales = codes.offset(MAX_CODE_BYTES);
        let row_scales = scales.offset(MAX_SCALE_BYTES);
        let mut pack = [
            (&raw const x.0).cast_mut().cast::<c_void>(),
            (&raw const codes.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const rows).cast_mut().cast(),
            (&raw const width).cast_mut().cast(),
        ];
        unsafe {
            self.module.function(c"ion_pack_a4r")?.launch(
                stream,
                LaunchConfig {
                    grid: [rows, 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut pack,
            )?;
        }
        Ok(())
    }

    unsafe fn project_packed(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        y: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        let codes = self.scratch.device_ptr();
        let scales = codes.offset(MAX_CODE_BYTES);
        let row_scales = scales.offset(MAX_SCALE_BYTES);
        let width = weights.in_features as u32;
        let outputs = weights.out_features as u32;
        let weight_scales = weights.scales.expect("NVFP4 linear requires block scales");
        let block_threads = 128;
        let mut project = [
            (&raw const weights.data.0).cast_mut().cast::<c_void>(),
            (&raw const weight_scales.0).cast_mut().cast(),
            (&raw const weights.tensor_scale).cast_mut().cast(),
            (&raw const weights.tensor_scale_hi).cast_mut().cast(),
            (&raw const codes.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const y.0).cast_mut().cast(),
            (&raw const rows).cast_mut().cast(),
            (&raw const outputs).cast_mut().cast(),
            (&raw const width).cast_mut().cast(),
        ];
        let use_m16 = rows > 8;
        let fn_name = match (use_m16, weights.layout == LinearLayout::Nvfp4TilePlanes) {
            (true, true) => c"ion_dense_a4r_m16_planes",
            (true, false) => c"ion_dense_a4r_m16",
            (false, true) => c"ion_dense_a4r_planes",
            (false, false) => c"ion_dense_a4r",
        };
        unsafe {
            self.module.function(fn_name)?.launch(
                stream,
                LaunchConfig {
                    grid: [outputs / 16, if use_m16 { 1 } else { rows.div_ceil(8) }, 1],
                    block: [block_threads, 1, 1],
                    shared_mem_bytes: block_threads * if use_m16 { 32 } else { 16 },
                },
                &mut project,
            )?;
        }
        Ok(())
    }
}
