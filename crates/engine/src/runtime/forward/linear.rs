use std::collections::HashMap;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::linear::{
    LinearBackend, LinearWeights, SharedDequantGemm, WeightFormat, backend_for_shared,
};
use ion_kernels::ops::{GdnConvArgs, MoeRouteArgs};

use crate::error::Result;

type Backends = HashMap<WeightFormat, Box<dyn LinearBackend>>;

pub(super) struct LinearDispatcher {
    backends: std::cell::RefCell<Backends>,
    pub(super) shared_gemm: SharedDequantGemm,
    autotune:
        std::cell::RefCell<Option<(ion_hal::DeviceProfile, ion_kernels::autotune::AutotuneCache)>>,
}

impl LinearDispatcher {
    pub(super) fn new(dense_fp4_residual_m8: bool) -> Result<Self> {
        let shared_gemm = SharedDequantGemm::new();
        let mut backends = HashMap::<WeightFormat, Box<dyn LinearBackend>>::new();
        if dense_fp4_residual_m8 {
            let nvfp4 = ion_kernels::linear::Nvfp4Gemv::with_residual_fp4(shared_gemm.clone())?;
            nvfp4.warmup()?;
            backends.insert(WeightFormat::Nvfp4, Box::new(nvfp4));
        }
        Ok(Self {
            backends: std::cell::RefCell::new(backends),
            shared_gemm,
            autotune: std::cell::RefCell::new(None),
        })
    }

    pub(super) fn configure_autotune(
        &self,
        device: &ion_hal::DeviceProfile,
        cache: &ion_kernels::autotune::AutotuneCache,
    ) {
        *self.autotune.borrow_mut() = Some((device.clone(), cache.clone()));
        for backend in self.backends.borrow().values() {
            backend.configure_autotune(device, cache);
        }
    }

    fn backend<'a>(
        &self,
        map: &'a mut Backends,
        format: WeightFormat,
    ) -> Result<&'a dyn LinearBackend> {
        if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(format) {
            let backend = backend_for_shared(format, &self.shared_gemm);
            backend.warmup()?;
            if let Some((dev, cache)) = self.autotune.borrow().as_ref() {
                backend.configure_autotune(dev, cache);
            }
            slot.insert(backend);
        }
        Ok(map.get(&format).expect("inserted above").as_ref())
    }

    pub(super) unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let mut map = self.backends.borrow_mut();
        let backend = self.backend(&mut map, weights.format)?;
        unsafe { backend.forward(stream, weights, x, y, tokens)? };
        Ok(())
    }

    pub(super) unsafe fn try_forward_with_gdn_conv(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        conv: &GdnConvArgs,
        ancestors: DevicePtr,
    ) -> Result<bool> {
        let mut map = self.backends.borrow_mut();
        let backend = self.backend(&mut map, weights.format)?;
        unsafe { Ok(backend.try_forward_with_gdn_conv(stream, weights, x, y, conv, ancestors)?) }
    }

    pub(super) unsafe fn try_forward_with_moe_route(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        route: &MoeRouteArgs,
    ) -> Result<bool> {
        let mut map = self.backends.borrow_mut();
        let backend = self.backend(&mut map, weights.format)?;
        unsafe { Ok(backend.try_forward_with_moe_route(stream, weights, x, y, route)?) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn forward_pair(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let _ = unsafe { self.forward_pair_with_silu(stream, w1, y1, w2, y2, x, tokens, 0.0)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn forward_pair_with_silu(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
        silu_scale_y1: f32,
    ) -> Result<bool> {
        if w1.format != w2.format {
            let handled = {
                let mut map = self.backends.borrow_mut();
                let backend = self.backend(&mut map, w1.format)?;
                unsafe {
                    backend.try_forward_mixed_pair(
                        stream,
                        w1,
                        y1,
                        w2,
                        y2,
                        x,
                        tokens,
                        silu_scale_y1,
                    )?
                }
            };
            if handled {
                return Ok(silu_scale_y1 > 0.0);
            }
            unsafe {
                self.forward(stream, w1, x, y1, tokens)?;
                self.forward(stream, w2, x, y2, tokens)?;
            }
            return Ok(false);
        }
        let mut map = self.backends.borrow_mut();
        let backend = self.backend(&mut map, w1.format)?;
        unsafe { backend.forward_pair(stream, w1, y1, w2, y2, x, tokens)? };
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn forward_triple(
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
        if w1.format != w2.format || w1.format != w3.format {
            unsafe {
                self.forward_pair(stream, w1, y1, w2, y2, x, tokens)?;
                return self.forward(stream, w3, x, y3, tokens);
            }
        }
        let mut map = self.backends.borrow_mut();
        let backend = self.backend(&mut map, w1.format)?;
        unsafe { backend.forward_triple(stream, w1, y1, w2, y2, w3, y3, x, tokens)? };
        Ok(())
    }
}
