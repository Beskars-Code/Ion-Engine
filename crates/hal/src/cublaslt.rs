//! Safe RAII wrapper around `cuBLASLt` for BF16 matrix multiplications.

#[cfg(ion_cublaslt)]
use std::{
    cell::RefCell,
    collections::{HashMap, hash_map::Entry},
    ffi::c_void,
};

use crate::error::Result;
use crate::memory::DevicePtr;
use crate::stream::Stream;

#[cfg(ion_cublaslt)]
use crate::error::check_cublas;
#[cfg(ion_cublaslt)]
use crate::ffi::cublaslt::{self, cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t};
#[cfg(ion_cublaslt)]
use crate::memory::{DiscreteVramArena, MemoryBackend, Region};

#[cfg(ion_cublaslt)]
const WORKSPACE_BYTES: usize = 4 << 20;

/// Owns a `cuBLASLt` handle and a reusable scratch workspace in VRAM.
pub struct CublasLt {
    #[cfg(ion_cublaslt)]
    handle: cublasLtHandle_t,
    #[cfg(ion_cublaslt)]
    _workspace_arena: DiscreteVramArena,
    #[cfg(ion_cublaslt)]
    workspace: Region,
    #[cfg(ion_cublaslt)]
    plans: RefCell<HashMap<(usize, usize, usize), MatmulPlan>>,
}

impl CublasLt {
    pub fn new() -> Result<Self> {
        #[cfg(ion_cublaslt)]
        {
            let mut arena = DiscreteVramArena::new(WORKSPACE_BYTES)?;
            let workspace = arena.reserve(WORKSPACE_BYTES, 256)?;
            let mut handle = std::ptr::null_mut();
            // SAFETY: out-pointer is valid; requires an active CUDA context.
            check_cublas("cublasLtCreate", unsafe {
                cublaslt::cublasLtCreate(&mut handle)
            })?;
            Ok(Self {
                handle,
                _workspace_arena: arena,
                workspace,
                plans: RefCell::default(),
            })
        }
        #[cfg(not(ion_cublaslt))]
        {
            Err(crate::error::HalError::CublasLtUnavailable)
        }
    }

    /// Computes row-major `Y[tokens, out_features] = X[tokens, in_features] @ W[out_features, in_features]^T`
    /// in BF16 with FP32 accumulation on `stream`.
    ///
    /// # Safety
    /// `w`, `x`, and `y` must point to valid device buffers of at least
    /// `out_features * in_features * 2`, `tokens * in_features * 2`, and
    /// `tokens * out_features * 2` bytes respectively, live until `stream` finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_tn(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<()> {
        // SAFETY: forwarded directly with `alpha = 1.0`.
        unsafe { self.gemm_bf16_tn_scaled(stream, out_features, tokens, in_features, w, x, y, 1.0) }
    }

    /// Computes row-major `Y[tokens, out_features] = alpha * (X[tokens, in_features] @ W[out_features, in_features]^T)`
    /// in BF16 with FP32 accumulation on `stream`.
    ///
    /// # Safety
    /// Same buffer lifetime and extent requirements as [`Self::gemm_bf16_tn`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_tn_scaled(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        alpha: f32,
    ) -> Result<()> {
        if tokens == 0 || out_features == 0 || in_features == 0 {
            return Ok(());
        }
        #[cfg(ion_cublaslt)]
        {
            let mut plans = self.plans.borrow_mut();
            let plan = match plans.entry((out_features, tokens, in_features)) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(MatmulPlan::new(
                    self.handle,
                    self.workspace.bytes(),
                    out_features,
                    tokens,
                    in_features,
                )?),
            };

            let algo_ptr = plan.heuristic.as_ref().map_or(std::ptr::null(), |result| {
                (&raw const result.algo).cast::<c_void>()
            });
            let (ws_ptr, ws_bytes) = if plan
                .heuristic
                .as_ref()
                .is_some_and(|result| result.workspace_size > 0)
            {
                (
                    self.workspace.device_ptr().0 as *mut c_void,
                    self.workspace.bytes(),
                )
            } else {
                (std::ptr::null_mut(), 0)
            };

            let beta: f32 = 0.0;
            // SAFETY: caller guarantees buffer extents and lifetimes; descriptors are valid.
            check_cublas("cublasLtMatmul", unsafe {
                cublaslt::cublasLtMatmul(
                    self.handle,
                    plan.desc.0,
                    (&raw const alpha).cast(),
                    w.0 as *const c_void,
                    plan.a_layout.0,
                    x.0 as *const c_void,
                    plan.b_layout.0,
                    (&raw const beta).cast(),
                    y.0 as *const c_void,
                    plan.c_layout.0,
                    y.0 as *mut c_void,
                    plan.c_layout.0,
                    algo_ptr,
                    ws_ptr,
                    ws_bytes,
                    stream.as_raw(),
                )
            })
        }
        #[cfg(not(ion_cublaslt))]
        {
            let _ = (stream, w, x, y, alpha);
            Err(crate::error::HalError::CublasLtUnavailable)
        }
    }
}

#[cfg(ion_cublaslt)]
impl Drop for CublasLt {
    fn drop(&mut self) {
        self.plans.get_mut().clear();
        // SAFETY: `handle` came from cublasLtCreate and is destroyed once.
        unsafe { cublaslt::cublasLtDestroy(self.handle) };
    }
}

#[cfg(ion_cublaslt)]
struct MatmulPlan {
    desc: MatmulDesc,
    a_layout: MatrixLayout,
    b_layout: MatrixLayout,
    c_layout: MatrixLayout,
    heuristic: Option<cublaslt::cublasLtMatmulHeuristicResult_t>,
}

#[cfg(ion_cublaslt)]
impl MatmulPlan {
    fn new(
        handle: cublasLtHandle_t,
        workspace_bytes: usize,
        out_features: usize,
        tokens: usize,
        in_features: usize,
    ) -> Result<Self> {
        // Column-major view of row-major matrices:
        //   W_row[out, in]  == W_col[in, out]    -> op(A) = T -> [out, in]
        //   X_row[tok, in]  == X_col[in, tok]    -> op(B) = N -> [in, tok]
        //   Y_row[tok, out] == Y_col[out, tok]   -> C/D       -> [out, tok]
        let desc = MatmulDesc::new_tn()?;
        let a_layout = MatrixLayout::bf16_col(in_features as u64, out_features as u64)?;
        let b_layout = MatrixLayout::bf16_col(in_features as u64, tokens as u64)?;
        let c_layout = MatrixLayout::bf16_col(out_features as u64, tokens as u64)?;
        let pref = MatmulPreference::new(workspace_bytes)?;

        let mut heuristic = cublaslt::cublasLtMatmulHeuristicResult_t::default();
        let mut returned = 0;
        // SAFETY: all handles are valid and owned by RAII guards in this scope.
        let heuristic_ok = unsafe {
            cublaslt::cublasLtMatmulAlgoGetHeuristic(
                handle,
                desc.0,
                a_layout.0,
                b_layout.0,
                c_layout.0,
                c_layout.0,
                pref.0,
                1,
                &mut heuristic,
                &mut returned,
            )
        } == cublaslt::CUBLAS_STATUS_SUCCESS
            && returned > 0
            && heuristic.state == cublaslt::CUBLAS_STATUS_SUCCESS;

        Ok(Self {
            desc,
            a_layout,
            b_layout,
            c_layout,
            heuristic: heuristic_ok.then_some(heuristic),
        })
    }
}

#[cfg(ion_cublaslt)]
struct MatmulDesc(cublasLtMatmulDesc_t);

#[cfg(ion_cublaslt)]
impl MatmulDesc {
    fn new_tn() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cublas("cublasLtMatmulDescCreate", unsafe {
            cublaslt::cublasLtMatmulDescCreate(
                &mut raw,
                cublaslt::CUBLAS_COMPUTE_32F,
                cublaslt::CUDA_R_32F,
            )
        })?;
        let guard = Self(raw);
        let trans_a = cublaslt::CUBLAS_OP_T;
        let trans_b = cublaslt::CUBLAS_OP_N;
        check_cublas("cublasLtMatmulDescSetAttribute(TRANSA)", unsafe {
            cublaslt::cublasLtMatmulDescSetAttribute(
                guard.0,
                cublaslt::CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const trans_a).cast(),
                size_of::<i32>(),
            )
        })?;
        check_cublas("cublasLtMatmulDescSetAttribute(TRANSB)", unsafe {
            cublaslt::cublasLtMatmulDescSetAttribute(
                guard.0,
                cublaslt::CUBLASLT_MATMUL_DESC_TRANSB,
                (&raw const trans_b).cast(),
                size_of::<i32>(),
            )
        })?;
        Ok(guard)
    }
}

#[cfg(ion_cublaslt)]
impl Drop for MatmulDesc {
    fn drop(&mut self) {
        unsafe { cublaslt::cublasLtMatmulDescDestroy(self.0) };
    }
}

#[cfg(ion_cublaslt)]
struct MatrixLayout(cublasLtMatrixLayout_t);

#[cfg(ion_cublaslt)]
impl MatrixLayout {
    fn bf16_col(rows: u64, cols: u64) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cublas("cublasLtMatrixLayoutCreate", unsafe {
            cublaslt::cublasLtMatrixLayoutCreate(
                &mut raw,
                cublaslt::CUDA_R_16BF,
                rows,
                cols,
                rows as i64,
            )
        })?;
        Ok(Self(raw))
    }
}

#[cfg(ion_cublaslt)]
impl Drop for MatrixLayout {
    fn drop(&mut self) {
        unsafe { cublaslt::cublasLtMatrixLayoutDestroy(self.0) };
    }
}

#[cfg(ion_cublaslt)]
struct MatmulPreference(cublaslt::cublasLtMatmulPreference_t);

#[cfg(ion_cublaslt)]
impl MatmulPreference {
    fn new(max_workspace: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cublas("cublasLtMatmulPreferenceCreate", unsafe {
            cublaslt::cublasLtMatmulPreferenceCreate(&mut raw)
        })?;
        let guard = Self(raw);
        check_cublas("cublasLtMatmulPreferenceSetAttribute(MAX_WS)", unsafe {
            cublaslt::cublasLtMatmulPreferenceSetAttribute(
                guard.0,
                cublaslt::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&raw const max_workspace).cast(),
                size_of::<usize>(),
            )
        })?;
        Ok(guard)
    }
}

#[cfg(ion_cublaslt)]
impl Drop for MatmulPreference {
    fn drop(&mut self) {
        unsafe { cublaslt::cublasLtMatmulPreferenceDestroy(self.0) };
    }
}
