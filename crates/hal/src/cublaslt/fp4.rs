use super::CublasLt;
use crate::{DevicePtr, Result, Stream};

#[cfg(ion_cublaslt)]
use super::{MatmulDesc, MatmulPreference, MatrixLayout, cublaslt};
#[cfg(ion_cublaslt)]
use crate::error::check_cublas;
#[cfg(ion_cublaslt)]
use std::{collections::hash_map::Entry, ffi::c_void};

#[cfg(ion_cublaslt)]
const CUDA_R_4F_E2M1: i32 = 33;
#[cfg(ion_cublaslt)]
const SCALE_VEC16_UE4M3: i32 = 1;
#[cfg(ion_cublaslt)]
const A_SCALE_MODE: i32 = 31;
#[cfg(ion_cublaslt)]
const B_SCALE_MODE: i32 = 32;
#[cfg(ion_cublaslt)]
const CUBLAS_STATUS_NOT_SUPPORTED: i32 = 15;

impl CublasLt {
    #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
    pub unsafe fn try_gemm_nvfp4_tn(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w: DevicePtr,
        x: DevicePtr,
        w_scales: DevicePtr,
        x_scales: DevicePtr,
        y: DevicePtr,
        accumulate: bool,
    ) -> Result<bool> {
        #[cfg(ion_cublaslt)]
        {
            let mut plans = self.fp4_plans.borrow_mut();
            let key = (out_features, tokens, in_features, out_features);
            let plan = match plans.entry(key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(Fp4MatmulPlan::try_new(
                    self,
                    out_features as u64,
                    tokens as u64,
                    in_features as u64,
                    w_scales,
                    x_scales,
                )?),
            };
            let Some(plan) = plan else {
                return Ok(false);
            };
            plan.desc
                .set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, w_scales)?;
            plan.desc
                .set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x_scales)?;
            let alpha = 1.0f32;
            let beta = f32::from(u8::from(accumulate));
            let workspace_bytes = plan.heuristic.workspace_size;
            let workspace = if workspace_bytes == 0 {
                std::ptr::null_mut()
            } else {
                self.workspace.device_ptr().0 as *mut c_void
            };
            let status = unsafe {
                cublaslt::cublasLtMatmul(
                    self.handle,
                    plan.desc.0,
                    (&raw const alpha).cast(),
                    w.0 as *const c_void,
                    plan.weights.0,
                    x.0 as *const c_void,
                    plan.input.0,
                    (&raw const beta).cast(),
                    y.0 as *const c_void,
                    plan.output.0,
                    y.0 as *mut c_void,
                    plan.output.0,
                    (&raw const plan.heuristic.algo).cast(),
                    workspace,
                    workspace_bytes,
                    stream.as_raw(),
                )
            };
            if status == CUBLAS_STATUS_NOT_SUPPORTED {
                return Ok(false);
            }
            check_cublas("cublasLtMatmul(nvfp4)", status)?;
            Ok(true)
        }
        #[cfg(not(ion_cublaslt))]
        {
            let _ = (
                stream,
                out_features,
                tokens,
                in_features,
                w,
                x,
                w_scales,
                x_scales,
                y,
                accumulate,
            );
            Ok(false)
        }
    }
}

#[cfg(ion_cublaslt)]
pub(super) struct Fp4MatmulPlan {
    desc: MatmulDesc,
    weights: MatrixLayout,
    input: MatrixLayout,
    output: MatrixLayout,
    heuristic: cublaslt::cublasLtMatmulHeuristicResult_t,
}

#[cfg(ion_cublaslt)]
impl Fp4MatmulPlan {
    fn try_new(
        engine: &CublasLt,
        n: u64,
        m: u64,
        k: u64,
        w_scales: DevicePtr,
        x_scales: DevicePtr,
    ) -> Result<Option<Self>> {
        let desc = MatmulDesc::new_tn()?;
        let mode = SCALE_VEC16_UE4M3;
        for attr in [A_SCALE_MODE, B_SCALE_MODE] {
            check_cublas("cublasLtMatmulDescSetAttribute(SCALE_MODE)", unsafe {
                cublaslt::cublasLtMatmulDescSetAttribute(
                    desc.0,
                    attr,
                    (&raw const mode).cast(),
                    size_of::<i32>(),
                )
            })?;
        }
        desc.set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, w_scales)?;
        desc.set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x_scales)?;
        let weights = MatrixLayout::typed_col_strided(CUDA_R_4F_E2M1, k, n, k as i64)?;
        let input = MatrixLayout::typed_col_strided(CUDA_R_4F_E2M1, k, m, k as i64)?;
        let output = MatrixLayout::typed_col_strided(cublaslt::CUDA_R_32F, n, m, n as i64)?;
        let preference = MatmulPreference::new(engine.workspace.bytes())?;
        let mut count = 0;
        let mut heuristic = cublaslt::cublasLtMatmulHeuristicResult_t::default();
        let status = unsafe {
            cublaslt::cublasLtMatmulAlgoGetHeuristic(
                engine.handle,
                desc.0,
                weights.0,
                input.0,
                output.0,
                output.0,
                preference.0,
                1,
                &mut heuristic,
                &mut count,
            )
        };
        if status == CUBLAS_STATUS_NOT_SUPPORTED {
            return Ok(None);
        }
        check_cublas("cublasLtMatmulAlgoGetHeuristic(nvfp4)", status)?;
        Ok(
            (count != 0 && heuristic.state == cublaslt::CUBLAS_STATUS_SUCCESS).then_some(Self {
                desc,
                weights,
                input,
                output,
                heuristic,
            }),
        )
    }
}
