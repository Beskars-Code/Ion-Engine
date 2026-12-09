//! Native INT4 AWQ group-128 linear backend (`Int4Awq`, M3) for Ampere+ GPUs.

use std::cell::OnceCell;
use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Module, Stream};

use super::{LinearBackend, LinearWeights, WeightFormat};
use crate::error::Result;
use crate::images;

/// AWQ INT4: groups of 128 along K with FP16 scales and 4-bit zero-points.
#[derive(Default)]
pub struct Int4Awq {
    module: OnceCell<Module>,
}

impl Int4Awq {
    pub fn new() -> Self {
        Self::default()
    }

    fn module(&self) -> Result<&Module> {
        if let Some(m) = self.module.get() {
            return Ok(m);
        }
        let loaded = images::load_embedded("quant_linear")?;
        let _ = self.module.set(loaded);
        Ok(self.module.get().expect("just initialized"))
    }
}

impl LinearBackend for Int4Awq {
    fn name(&self) -> &'static str {
        "Int4Awq"
    }

    fn format(&self) -> WeightFormat {
        WeightFormat::Int4Awq
    }

    fn warmup(&self) -> Result<()> {
        let _ = self.module()?;
        Ok(())
    }

    unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        debug_assert_eq!(weights.format, WeightFormat::Int4Awq);
        let module = self.module()?;
        let func = module.function(c"ion_awq_int4_gemv")?;
        let (mut w_p, mut sc_p, mut zp_p, mut x_p, mut y_p) = (
            weights.data.0,
            weights.scales.map_or(0u64, |p| p.0),
            weights.zeros_or_meta.map_or(0u64, |p| p.0),
            x.0,
            y.0,
        );
        let (mut m, mut n, mut k) = (
            tokens as u32,
            weights.out_features as u32,
            weights.in_features as u32,
        );
        let mut params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut sc_p).cast::<c_void>(),
            (&raw mut zp_p).cast::<c_void>(),
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut m).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(4), m.div_ceil(4), 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: caller provides device pointers sized for `weights` and `tokens`.
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
