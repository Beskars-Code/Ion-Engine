//! Safe RAII wrapper around `cuBLASLt` for BF16 and FP16 matrix multiplications.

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
const WORKSPACE_BYTES: usize = 32 << 20;

#[cfg(ion_cublaslt)]
type PlanKey = (usize, usize, usize, usize);
/// A [`PlanKey`] plus the element type of the three matrices.
#[cfg(ion_cublaslt)]
type DensePlanKey = (cublaslt::cudaDataType_t, usize, usize, usize, usize);

/// Owns a `cuBLASLt` handle and a reusable scratch workspace in VRAM.
pub struct CublasLt {
    #[cfg(ion_cublaslt)]
    handle: cublasLtHandle_t,
    #[cfg(ion_cublaslt)]
    _workspace_arena: DiscreteVramArena,
    #[cfg(ion_cublaslt)]
    workspace: Region,
    #[cfg(ion_cublaslt)]
    plans: RefCell<HashMap<DensePlanKey, MatmulPlan>>,
    #[cfg(ion_cublaslt)]
    fp8_plans: RefCell<HashMap<PlanKey, Option<Fp8MatmulPlan>>>,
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
                fp8_plans: RefCell::default(),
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
        unsafe {
            self.gemm_bf16_tn_ex(
                stream,
                out_features,
                tokens,
                in_features,
                w,
                x,
                y,
                out_features,
                alpha,
                0.0,
            )
        }
    }

    /// Computes `Y[:, col_slice] = alpha * (X @ W^T) + beta * Y[:, col_slice]`
    /// where `Y` has row stride `ldy` BF16 elements (`ldy >= out_features`).
    /// Enables row-chunked dequant GEMM and zero-copy LoRA / SVDQuant accumulation.
    ///
    /// # Safety
    /// Caller guarantees valid device extents and lifetimes until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_tn_ex(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        ldy: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        #[cfg(ion_cublaslt)]
        {
            let dims = (out_features, tokens, in_features, ldy);
            // SAFETY: forwarded with the BF16 element type the caller's buffers hold.
            unsafe { self.gemm_tn(cublaslt::CUDA_R_16BF, stream, dims, w, x, y, alpha, beta) }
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
                y,
                ldy,
                alpha,
                beta,
            );
            Err(crate::error::HalError::CublasLtUnavailable)
        }
    }

    /// [`Self::gemm_bf16_tn`] for IEEE half precision: row-major
    /// `Y[tokens, out_features] = X[tokens, in_features] @ W[out_features, in_features]^T + beta * Y`
    /// in FP16 with FP32 accumulation on `stream`, rounded to FP16 once.
    ///
    /// # Safety
    /// Same buffer lifetime and extent requirements as [`Self::gemm_bf16_tn`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_tn(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        beta: f32,
    ) -> Result<()> {
        #[cfg(ion_cublaslt)]
        {
            let dims = (out_features, tokens, in_features, out_features);
            // SAFETY: forwarded with the FP16 element type the caller's buffers hold.
            unsafe { self.gemm_tn(cublaslt::CUDA_R_16F, stream, dims, w, x, y, 1.0, beta) }
        }
        #[cfg(not(ion_cublaslt))]
        {
            let _ = (stream, out_features, tokens, in_features, w, x, y, beta);
            Err(crate::error::HalError::CublasLtUnavailable)
        }
    }

    /// [`Self::gemm_bf16_tn_ex`] for F32 matrices in full FP32 math (no TF32):
    /// `Y[:, :out_features] = X @ W^T + beta * Y` where `Y` has row stride `ldy`.
    ///
    /// # Safety
    /// Caller guarantees valid device extents and lifetimes until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32_tn(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        ldy: usize,
        beta: f32,
    ) -> Result<()> {
        #[cfg(ion_cublaslt)]
        {
            let dims = (out_features, tokens, in_features, ldy);
            // SAFETY: forwarded with the F32 element type the caller's buffers hold.
            unsafe { self.gemm_tn(cublaslt::CUDA_R_32F, stream, dims, w, x, y, 1.0, beta) }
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
                y,
                ldy,
                beta,
            );
            Err(crate::error::HalError::CublasLtUnavailable)
        }
    }

    /// `Y = alpha * (X @ W^T) + beta * Y` for matrices of element type `dtype`,
    /// with `dims = (out_features, tokens, in_features, ldy)`.
    ///
    /// # Safety
    /// Caller guarantees valid device extents and lifetimes until `stream` completes.
    #[cfg(ion_cublaslt)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_tn(
        &self,
        dtype: cublaslt::cudaDataType_t,
        stream: &Stream,
        dims: PlanKey,
        w: DevicePtr,
        x: DevicePtr,
        y: DevicePtr,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let (out_features, tokens, in_features, ldy) = dims;
        if tokens == 0 || out_features == 0 || in_features == 0 {
            return Ok(());
        }
        {
            let mut plans = self.plans.borrow_mut();
            let plan = match plans.entry((dtype, out_features, tokens, in_features, ldy)) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(MatmulPlan::new(
                    self.handle,
                    self.workspace.bytes(),
                    dtype,
                    out_features,
                    tokens,
                    in_features,
                    ldy,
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
    }

    /// Attempts a native Tensor-Core FP8 E4M3 GEMM with FP32 accumulation (fast-accum
    /// disabled for maximum numerical fidelity) and BF16 output:
    /// `Y[:, :out_features] = alpha * ((scale_a * W) @ (scale_b * X)^T)^T + beta * Y`.
    ///
    /// Returns `Ok(true)` when a native FP8 kernel ran, or `Ok(false)` when cuBLASLt
    /// reports no FP8 heuristic for the requested shape so callers can fall back cleanly.
    ///
    /// # Safety
    /// All pointers must be 16-byte aligned and remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_gemm_fp8_e4m3_tn_ex(
        &self,
        stream: &Stream,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        w_fp8: DevicePtr,
        x_fp8: DevicePtr,
        y_bf16: DevicePtr,
        ldy: usize,
        a_scale_dev: DevicePtr,
        b_scale_dev: DevicePtr,
        alpha: f32,
        beta: f32,
    ) -> Result<bool> {
        if tokens == 0 || out_features == 0 || in_features == 0 {
            return Ok(true);
        }
        if out_features % 16 != 0
            || tokens % 16 != 0
            || in_features % 16 != 0
            || ldy % 16 != 0
            || w_fp8.0 % 16 != 0
            || x_fp8.0 % 16 != 0
            || y_bf16.0 % 16 != 0
        {
            return Ok(false);
        }
        #[cfg(ion_cublaslt)]
        {
            let mut plans = self.fp8_plans.borrow_mut();
            let entry = match plans.entry((out_features, tokens, in_features, ldy)) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => e.insert(Fp8MatmulPlan::try_new(
                    self.handle,
                    self.workspace.bytes(),
                    out_features,
                    tokens,
                    in_features,
                    ldy,
                    a_scale_dev,
                    b_scale_dev,
                )?),
            };
            let Some(plan) = entry.as_mut() else {
                return Ok(false);
            };
            plan.update_scales(a_scale_dev, b_scale_dev)?;

            let algo_ptr = (&raw const plan.heuristic.algo).cast::<c_void>();
            let (ws_ptr, ws_bytes) = if plan.heuristic.workspace_size > 0 {
                (
                    self.workspace.device_ptr().0 as *mut c_void,
                    self.workspace.bytes(),
                )
            } else {
                (std::ptr::null_mut(), 0)
            };

            // SAFETY: caller guarantees aligned valid extents; descriptors and heuristic are valid.
            check_cublas("cublasLtMatmul(fp8)", unsafe {
                cublaslt::cublasLtMatmul(
                    self.handle,
                    plan.desc.0,
                    (&raw const alpha).cast(),
                    w_fp8.0 as *const c_void,
                    plan.a_layout.0,
                    x_fp8.0 as *const c_void,
                    plan.b_layout.0,
                    (&raw const beta).cast(),
                    y_bf16.0 as *const c_void,
                    plan.c_layout.0,
                    y_bf16.0 as *mut c_void,
                    plan.c_layout.0,
                    algo_ptr,
                    ws_ptr,
                    ws_bytes,
                    stream.as_raw(),
                )
            })?;
            Ok(true)
        }
        #[cfg(not(ion_cublaslt))]
        {
            let _ = (stream, w_fp8, x_fp8, y_bf16, ldy, a_scale_dev, b_scale_dev, alpha, beta);
            Ok(false)
        }
    }
}

#[cfg(ion_cublaslt)]
impl Drop for CublasLt {
    fn drop(&mut self) {
        self.plans.get_mut().clear();
        self.fp8_plans.get_mut().clear();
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
        dtype: cublaslt::cudaDataType_t,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        ldy: usize,
    ) -> Result<Self> {
        // Column-major view of row-major matrices:
        //   W_row[out, in]  == W_col[in, out]    -> op(A) = T -> [out, in]
        //   X_row[tok, in]  == X_col[in, tok]    -> op(B) = N -> [in, tok]
        //   Y_row[tok, out] == Y_col[out, tok]   -> C/D       -> [out, tok], ld = ldy
        let desc = MatmulDesc::new_tn()?;
        let layout = |rows: usize, cols: usize, ld: usize| {
            MatrixLayout::typed_col_strided(dtype, rows as u64, cols as u64, ld as i64)
        };
        let a_layout = layout(in_features, out_features, in_features)?;
        let b_layout = layout(in_features, tokens, in_features)?;
        let c_layout = layout(out_features, tokens, ldy)?;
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
struct Fp8MatmulPlan {
    desc: MatmulDesc,
    a_layout: MatrixLayout,
    b_layout: MatrixLayout,
    c_layout: MatrixLayout,
    heuristic: cublaslt::cublasLtMatmulHeuristicResult_t,
    a_scale: u64,
    b_scale: u64,
}

#[cfg(ion_cublaslt)]
impl Fp8MatmulPlan {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        handle: cublasLtHandle_t,
        workspace_bytes: usize,
        out_features: usize,
        tokens: usize,
        in_features: usize,
        ldy: usize,
        a_scale_dev: DevicePtr,
        b_scale_dev: DevicePtr,
    ) -> Result<Option<Self>> {
        let desc = MatmulDesc::new_fp8_tn(a_scale_dev, b_scale_dev)?;
        let a_layout = MatrixLayout::typed_col_strided(
            cublaslt::CUDA_R_8F_E4M3,
            in_features as u64,
            out_features as u64,
            in_features as i64,
        )?;
        let b_layout = MatrixLayout::typed_col_strided(
            cublaslt::CUDA_R_8F_E4M3,
            in_features as u64,
            tokens as u64,
            in_features as i64,
        )?;
        let c_layout = MatrixLayout::typed_col_strided(
            cublaslt::CUDA_R_16BF,
            out_features as u64,
            tokens as u64,
            ldy as i64,
        )?;
        let pref = MatmulPreference::new(workspace_bytes)?;

        let mut heuristic = cublaslt::cublasLtMatmulHeuristicResult_t::default();
        let mut returned = 0;
        let ok = unsafe {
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

        if !ok {
            return Ok(None);
        }
        Ok(Some(Self {
            desc,
            a_layout,
            b_layout,
            c_layout,
            heuristic,
            a_scale: a_scale_dev.0,
            b_scale: b_scale_dev.0,
        }))
    }

    fn update_scales(&mut self, a_scale_dev: DevicePtr, b_scale_dev: DevicePtr) -> Result<()> {
        if self.a_scale != a_scale_dev.0 {
            self.desc.set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, a_scale_dev)?;
            self.a_scale = a_scale_dev.0;
        }
        if self.b_scale != b_scale_dev.0 {
            self.desc.set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, b_scale_dev)?;
            self.b_scale = b_scale_dev.0;
        }
        Ok(())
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

    fn new_fp8_tn(a_scale_dev: DevicePtr, b_scale_dev: DevicePtr) -> Result<Self> {
        let guard = Self::new_tn()?;
        let fast_accum: i8 = 0;
        check_cublas("cublasLtMatmulDescSetAttribute(FAST_ACCUM)", unsafe {
            cublaslt::cublasLtMatmulDescSetAttribute(
                guard.0,
                cublaslt::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                (&raw const fast_accum).cast(),
                size_of::<i8>(),
            )
        })?;
        guard.set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, a_scale_dev)?;
        guard.set_scale_ptr(cublaslt::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, b_scale_dev)?;
        Ok(guard)
    }

    fn set_scale_ptr(
        &self,
        attr: cublaslt::cublasLtMatmulDescAttributes_t,
        dev_ptr: DevicePtr,
    ) -> Result<()> {
        let raw_ptr = dev_ptr.0 as *const c_void;
        check_cublas("cublasLtMatmulDescSetAttribute(SCALE_PTR)", unsafe {
            cublaslt::cublasLtMatmulDescSetAttribute(
                self.0,
                attr,
                (&raw const raw_ptr).cast(),
                size_of::<*const c_void>(),
            )
        })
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
    fn typed_col_strided(
        dtype: cublaslt::cudaDataType_t,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cublas("cublasLtMatrixLayoutCreate", unsafe {
            cublaslt::cublasLtMatrixLayoutCreate(&mut raw, dtype, rows, cols, ld)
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
