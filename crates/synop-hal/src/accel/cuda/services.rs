//! Module `058`: Runtime-loaded `libcublasLt.so.12` Tensor Core GEMM (`F32`/`F16`/`BF16`/`FP8 E4M3FN`)
//! and CUDA Graph Capture/Replay (`CudaGraphService`, `CudaGraphExec`).

use core::ffi::{c_int, c_void};
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use synop_dtype::ScalarDType;

use crate::accel::cuda::driver::{
    CudaDevice, CudaDriverApiVTable, CudaError, CudaPrimaryContext, CudaStream,
};
use crate::core::{
    AllocHint, DeviceBuffer, DeviceHandle, ExecutionStream, HalError, HalResult, HardwareDevice,
};
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, LibrarySearchPolicy};

// CUDA 12.x cuBLASLt C ABI constants (verified against /usr/local/cuda/include/{cublasLt,library_types}.h)
const CUBLAS_STATUS_SUCCESS: c_int = 0;
const CUDA_R_32F: c_int = 0;
const CUDA_R_16F: c_int = 2;
const CUDA_R_16BF: c_int = 14;
const CUDA_R_8F_E4M3: c_int = 28;
const CUDA_R_8F_E5M2: c_int = 29;
const CUDA_R_8F_UE8M0: c_int = 30;
const CUDA_R_4F_E2M1: c_int = 33;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

/// Scaling mode for `cuBLASLt` FP8 / NVFP4 / MXFP4 Tensor Core GEMMs (CUDA 12.8+ ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CublasLtScaleMode {
    /// Per-tensor `f32` scalar scale (`CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0`).
    Scalar32F = 0,
    /// Blackwell NVFP4 block-16 `UE4M3` vector scale (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`).
    Vec16Ue4m3 = 1,
    /// OCP MXFP4 / MXFP8 block-32 `UE8M0` vector scale (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2`).
    Vec32Ue8m0 = 2,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

const _: () = {
    assert!(core::mem::size_of::<CublasLtMatmulAlgo>() == 64);
    assert!(core::mem::size_of::<CublasLtMatmulHeuristicResult>() == 96);
};

type CublasLtCreateFn = unsafe extern "C" fn(*mut usize) -> c_int;
type CublasLtDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtGetVersionFn = unsafe extern "C" fn() -> usize;
type CublasLtMatmulDescCreateFn = unsafe extern "C" fn(*mut usize, c_int, c_int) -> c_int;
type CublasLtMatmulDescDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulDescSetAttributeFn =
    unsafe extern "C" fn(usize, c_int, *const c_void, usize) -> c_int;
type CublasLtMatrixLayoutCreateFn =
    unsafe extern "C" fn(*mut usize, c_int, u64, u64, i64) -> c_int;
type CublasLtMatrixLayoutDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulPreferenceCreateFn = unsafe extern "C" fn(*mut usize) -> c_int;
type CublasLtMatmulPreferenceDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CublasLtMatmulPreferenceSetAttributeFn =
    unsafe extern "C" fn(usize, c_int, *const c_void, usize) -> c_int;
type CublasLtMatmulAlgoGetHeuristicFn = unsafe extern "C" fn(
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    c_int,
    *mut CublasLtMatmulHeuristicResult,
    *mut c_int,
) -> c_int;
type CublasLtMatmulFn = unsafe extern "C" fn(
    usize,
    usize,
    *const c_void,
    *const c_void,
    usize,
    *const c_void,
    usize,
    *const c_void,
    *const c_void,
    usize,
    *mut c_void,
    usize,
    *const CublasLtMatmulAlgo,
    *mut c_void,
    usize,
    usize,
) -> c_int;

// ============================================================================
// CublasLtApiVTable (Dynamic libcublasLt.so.12, RFC 1857 _lib LAST)
// ============================================================================

pub struct CublasLtApiVTable {
    pub cublas_lt_version: usize,
    create: CublasLtCreateFn,
    destroy: CublasLtDestroyFn,
    matmul_desc_create: CublasLtMatmulDescCreateFn,
    matmul_desc_destroy: CublasLtMatmulDescDestroyFn,
    matmul_desc_set_attr: CublasLtMatmulDescSetAttributeFn,
    matrix_layout_create: CublasLtMatrixLayoutCreateFn,
    matrix_layout_destroy: CublasLtMatrixLayoutDestroyFn,
    pref_create: CublasLtMatmulPreferenceCreateFn,
    pref_destroy: CublasLtMatmulPreferenceDestroyFn,
    pref_set_attr: CublasLtMatmulPreferenceSetAttributeFn,
    algo_get_heuristic: CublasLtMatmulAlgoGetHeuristicFn,
    matmul: CublasLtMatmulFn,
    _lib: Arc<DynamicLib>,
}

// SAFETY: cuBLASLt API entry points are immutable process-global function pointers.
unsafe impl Send for CublasLtApiVTable {}
unsafe impl Sync for CublasLtApiVTable {}

impl CublasLtApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "cublasLt",
        linux_candidates: &[
            "libcublasLt.so.12",
            "/usr/local/cuda/lib64/libcublasLt.so.12",
            "/usr/local/cuda-12.4/targets/x86_64-linux/lib/libcublasLt.so.12",
            "libcublasLt.so",
        ],
        windows_candidates: &["cublasLt64_12.dll"],
        macos_candidates: &[],
        required_symbols: &[
            c"cublasLtCreate",
            c"cublasLtDestroy",
            c"cublasLtMatmul",
            c"cublasLtMatmulAlgoGetHeuristic",
        ],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Result<Option<Arc<Self>>, CudaError> {
        static CACHED: std::sync::OnceLock<Option<Arc<CublasLtApiVTable>>> =
            std::sync::OnceLock::new();
        if let Some(cached) = CACHED.get() {
            return Ok(cached.clone());
        }
        let loaded = Self::probe_and_load_uncached()?;
        let _ = CACHED.set(loaded.clone());
        Ok(loaded)
    }

    fn probe_and_load_uncached() -> Result<Option<Arc<Self>>, CudaError> {
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            DriverProbeResult::NotInstalled { .. } => return Ok(None),
            DriverProbeResult::IncompatibleAbi { .. } => return Ok(None),
        };
        let r = lib.resolver();
        // SAFETY: exact NVIDIA cuBLASLt 12.x C ABI signatures.
        unsafe {
            let get_ver: Option<CublasLtGetVersionFn> = r.resolve_optional_fn(c"cublasLtGetVersion");
            let cublas_lt_version = get_ver.map(|f| f()).unwrap_or(120000);
            Ok(Some(Arc::new(Self {
                cublas_lt_version,
                create: r.resolve_fn(c"cublasLtCreate").map_err(CudaError::DriverNotFound)?,
                destroy: r.resolve_fn(c"cublasLtDestroy").map_err(CudaError::DriverNotFound)?,
                matmul_desc_create: r
                    .resolve_fn(c"cublasLtMatmulDescCreate")
                    .map_err(CudaError::DriverNotFound)?,
                matmul_desc_destroy: r
                    .resolve_fn(c"cublasLtMatmulDescDestroy")
                    .map_err(CudaError::DriverNotFound)?,
                matmul_desc_set_attr: r
                    .resolve_fn(c"cublasLtMatmulDescSetAttribute")
                    .map_err(CudaError::DriverNotFound)?,
                matrix_layout_create: r
                    .resolve_fn(c"cublasLtMatrixLayoutCreate")
                    .map_err(CudaError::DriverNotFound)?,
                matrix_layout_destroy: r
                    .resolve_fn(c"cublasLtMatrixLayoutDestroy")
                    .map_err(CudaError::DriverNotFound)?,
                pref_create: r
                    .resolve_fn(c"cublasLtMatmulPreferenceCreate")
                    .map_err(CudaError::DriverNotFound)?,
                pref_destroy: r
                    .resolve_fn(c"cublasLtMatmulPreferenceDestroy")
                    .map_err(CudaError::DriverNotFound)?,
                pref_set_attr: r
                    .resolve_fn(c"cublasLtMatmulPreferenceSetAttribute")
                    .map_err(CudaError::DriverNotFound)?,
                algo_get_heuristic: r
                    .resolve_fn(c"cublasLtMatmulAlgoGetHeuristic")
                    .map_err(CudaError::DriverNotFound)?,
                matmul: r.resolve_fn(c"cublasLtMatmul").map_err(CudaError::DriverNotFound)?,
                _lib: lib,
            })))
        }
    }

    pub fn check_status(&self, status: c_int, op: &'static str) -> Result<(), CudaError> {
        if status == CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::ApiError {
                op,
                code: status,
                name: format!("CUBLAS_STATUS_{status}").into_boxed_str(),
            })
        }
    }
}

fn scalar_dtype_to_cuda_data_type(dt: ScalarDType) -> Result<c_int, HalError> {
    match dt {
        ScalarDType::F32 => Ok(CUDA_R_32F),
        ScalarDType::F16 => Ok(CUDA_R_16F),
        ScalarDType::BF16 => Ok(CUDA_R_16BF),
        ScalarDType::F8E4M3FN => Ok(CUDA_R_8F_E4M3),
        ScalarDType::F8E5M2 => Ok(CUDA_R_8F_E5M2),
        ScalarDType::F8E8M0FNU => Ok(CUDA_R_8F_UE8M0),
        _ => Err(HalError::InvalidArgument {
            op: "CudaBlasService",
            reason: "unsupported ScalarDType for cuBLASLt GEMM",
        }),
    }
}

// ============================================================================
// CudaBlasService (cuBLASLt Tensor Core GEMM with 256-entry Heuristic LRU)
// ============================================================================

/// High-performance runtime-loaded cuBLASLt GEMM service (F32/TF32/F16/BF16/FP8 E4M3FN).
pub struct CudaBlasService {
    device: DeviceHandle,
    sm_arch: u32,
    lt_handle: usize,
    workspace: Box<dyn DeviceBuffer>,
    algo_lru: Mutex<VecDeque<(u64, CublasLtMatmulAlgo)>>,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    _driver_vtable: Arc<CudaDriverApiVTable>,
    lt_vtable: Arc<CublasLtApiVTable>,
}

// SAFETY: `lt_handle` and `workspace` are synchronized via `CudaPrimaryContext` + CUDA stream ordering.
unsafe impl Send for CudaBlasService {}
unsafe impl Sync for CudaBlasService {}

impl CudaBlasService {
    /// Creates a `CudaBlasService` with an explicit lightweight workspace (default 2 MiB to minimize VRAM footprint).
    pub fn new(dev: &CudaDevice, workspace_bytes: usize) -> HalResult<Option<Arc<Self>>> {
        let Some(lt_vtable) =
            CublasLtApiVTable::probe_and_load().map_err(|e| e.into_hal(dev.handle()))?
        else {
            return Ok(None);
        };
        let primary_ctx = dev.primary_ctx();
        primary_ctx.bind_current().map_err(|e| e.into_hal(dev.handle()))?;
        let mut lt_handle: usize = 0;
        // SAFETY: primary context is bound.
        let st = unsafe { (lt_vtable.create)(&mut lt_handle) };
        lt_vtable
            .check_status(st, "cublasLtCreate")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let ws_len = workspace_bytes.max(1024 * 1024);
        let workspace = dev.allocate(ws_len, 256, AllocHint::device_local())?;

        Ok(Some(Arc::new(Self {
            device: dev.handle(),
            sm_arch: dev.sm_arch(),
            lt_handle,
            workspace,
            algo_lru: Mutex::new(VecDeque::with_capacity(64)),
            fork_epoch: dev.fork_epoch(),
            primary_ctx,
            _driver_vtable: dev.driver_vtable(),
            lt_vtable,
        })))
    }

    pub const fn supports_fp8(&self) -> bool {
        self.sm_arch >= 89
    }

    pub fn version(&self) -> usize {
        self.lt_vtable.cublas_lt_version
    }

    /// Executes row-major GEMM `D[M, N] = alpha * A[M, K] * B_mat + beta * D[M, N]` via cuBLASLt.
    ///
    /// - When `b_row_major_transposed == false`: `B_mat = B[K, N]` (row-major).
    /// - When `b_row_major_transposed == true`: `B_mat = B_t[N, K]^T` (required for Ada/Hopper/Blackwell FP8 `TN` Tensor Cores!).
    /// - Optional `a_scale_dev` & `b_scale_dev`: single `f32` device pointers for FP8 per-tensor scaling.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: ScalarDType,
        b_dtype: ScalarDType,
        d_dtype: ScalarDType,
        b_row_major_transposed: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b: &dyn DeviceBuffer,
        beta: f32,
        d: &dyn DeviceBuffer,
        a_scale_dev: Option<&dyn DeviceBuffer>,
        b_scale_dev: Option<&dyn DeviceBuffer>,
    ) -> HalResult<()> {
        self.gemm_row_major_ex(
            stream,
            m,
            n,
            k,
            scalar_dtype_to_cuda_data_type(a_dtype)?,
            scalar_dtype_to_cuda_data_type(b_dtype)?,
            scalar_dtype_to_cuda_data_type(d_dtype)?,
            b_row_major_transposed,
            allow_tf32 && a_dtype == ScalarDType::F32 && b_dtype == ScalarDType::F32,
            false,
            alpha,
            a,
            b,
            beta,
            d,
            a_scale_dev,
            b_scale_dev,
            CublasLtScaleMode::Scalar32F,
            CublasLtScaleMode::Scalar32F,
        )
    }

    /// Extended row-major cuBLASLt GEMM supporting Hopper/Blackwell FP8 `FAST_ACCUM` and
    /// Blackwell `VEC16_UE4M3` (NVFP4) / `VEC32_UE8M0` (MXFP4/MXFP8) block-scaled Tensor Cores.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major_fp8(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: ScalarDType,
        b_dtype: ScalarDType,
        d_dtype: ScalarDType,
        fast_accum: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b_t: &dyn DeviceBuffer,
        beta: f32,
        d: &dyn DeviceBuffer,
        a_scale_dev: Option<&dyn DeviceBuffer>,
        b_scale_dev: Option<&dyn DeviceBuffer>,
    ) -> HalResult<()> {
        self.gemm_row_major_ex(
            stream,
            m,
            n,
            k,
            scalar_dtype_to_cuda_data_type(a_dtype)?,
            scalar_dtype_to_cuda_data_type(b_dtype)?,
            scalar_dtype_to_cuda_data_type(d_dtype)?,
            true, // TN layout required for FP8 Tensor Core GEMM
            false,
            fast_accum,
            alpha,
            a,
            b_t,
            beta,
            d,
            a_scale_dev,
            b_scale_dev,
            CublasLtScaleMode::Scalar32F,
            CublasLtScaleMode::Scalar32F,
        )
    }

    /// Blackwell (SM100a / SM120a) packed FP4 `E2M1` (`CUDA_R_4F_E2M1`) block-scaled Tensor Core GEMM
    /// via `cuBLASLt` (CUDA 12.8+): `D[M, N] = A_fp4[M, K] * B_fp4[N, K]^T` with `Vec16Ue4m3` (NVFP4)
    /// or `Vec32Ue8m0` (MXFP4) scale factors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major_fp4(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        d_dtype: ScalarDType,
        scale_mode: CublasLtScaleMode,
        alpha: f32,
        a_fp4: &dyn DeviceBuffer,
        b_fp4_t: &dyn DeviceBuffer,
        beta: f32,
        d: &dyn DeviceBuffer,
        a_scale_dev: &dyn DeviceBuffer,
        b_scale_dev: &dyn DeviceBuffer,
    ) -> HalResult<()> {
        self.gemm_row_major_ex(
            stream,
            m,
            n,
            k,
            CUDA_R_4F_E2M1,
            CUDA_R_4F_E2M1,
            scalar_dtype_to_cuda_data_type(d_dtype)?,
            true,
            false,
            false,
            alpha,
            a_fp4,
            b_fp4_t,
            beta,
            d,
            Some(a_scale_dev),
            Some(b_scale_dev),
            scale_mode,
            scale_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_row_major_ex(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        ta: c_int,
        tb: c_int,
        td: c_int,
        b_row_major_transposed: bool,
        use_fast_tf32: bool,
        fast_accum: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b: &dyn DeviceBuffer,
        beta: f32,
        d: &dyn DeviceBuffer,
        a_scale_dev: Option<&dyn DeviceBuffer>,
        b_scale_dev: Option<&dyn DeviceBuffer>,
        a_scale_mode: CublasLtScaleMode,
        b_scale_mode: CublasLtScaleMode,
    ) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaBlasService::gemm_row_major",
                reason: "stream is not a CudaStream",
            })?;

        let compute_type = if use_fast_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };

        // Row-major identity: D_row[M, N] = A_row[M, K] * B_eff[K, N]
        //   <=> D_col[N, M] = op(B_col) * op(A_col)
        // Here cuBLASLt A-operand = B_col, cuBLASLt B-operand = A_col, C/D-operand = D_col[N, M].
        let (op_lt_a, lt_a_rows, lt_a_cols, lt_a_ld) = if b_row_major_transposed {
            // B stored row-major [N, K] == col-major [K, N]; op = T -> [N, K]
            (CUBLAS_OP_T, k as u64, n as u64, k as i64)
        } else {
            // B stored row-major [K, N] == col-major [N, K]; op = N -> [N, K]
            (CUBLAS_OP_N, n as u64, k as u64, n as i64)
        };
        // A stored row-major [M, K] == col-major [K, M]; op = N -> [K, M]
        let op_lt_b = CUBLAS_OP_N;
        let (lt_b_rows, lt_b_cols, lt_b_ld) = (k as u64, m as u64, k as i64);
        let (lt_d_rows, lt_d_cols, lt_d_ld) = (n as u64, m as u64, n as i64);

        let mut op_desc: usize = 0;
        let mut lay_a: usize = 0;
        let mut lay_b: usize = 0;
        let mut lay_d: usize = 0;
        let mut pref: usize = 0;

        // SAFETY: exact cuBLASLt C ABI descriptor creation & destruction in all exit paths.
        unsafe {
            let st = (self.lt_vtable.matmul_desc_create)(&mut op_desc, compute_type, CUDA_R_32F);
            self.lt_vtable
                .check_status(st, "cublasLtMatmulDescCreate")
                .map_err(|e| e.into_hal(self.device))?;

            let res: Result<(), CudaError> = (|| {
                self.lt_vtable.check_status(
                    (self.lt_vtable.matmul_desc_set_attr)(
                        op_desc,
                        CUBLASLT_MATMUL_DESC_TRANSA,
                        (&op_lt_a as *const i32) as *const c_void,
                        core::mem::size_of::<i32>(),
                    ),
                    "SetAttr(TRANSA)",
                )?;
                self.lt_vtable.check_status(
                    (self.lt_vtable.matmul_desc_set_attr)(
                        op_desc,
                        CUBLASLT_MATMUL_DESC_TRANSB,
                        (&op_lt_b as *const i32) as *const c_void,
                        core::mem::size_of::<i32>(),
                    ),
                    "SetAttr(TRANSB)",
                )?;

                if fast_accum {
                    let fa_flag: i8 = 1;
                    self.lt_vtable.check_status(
                        (self.lt_vtable.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                            (&fa_flag as *const i8) as *const c_void,
                            core::mem::size_of::<i8>(),
                        ),
                        "SetAttr(FAST_ACCUM)",
                    )?;
                }

                // Note: cuBLASLt's A is our B, cuBLASLt's B is our A!
                if let Some(sb) = b_scale_dev {
                    let p = sb.raw_ptr() as *const c_void;
                    self.lt_vtable.check_status(
                        (self.lt_vtable.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            (&p as *const *const c_void) as *const c_void,
                            core::mem::size_of::<*const c_void>(),
                        ),
                        "SetAttr(A_SCALE_POINTER)",
                    )?;
                    if b_scale_mode != CublasLtScaleMode::Scalar32F {
                        let mode_i32 = b_scale_mode as i32;
                        self.lt_vtable.check_status(
                            (self.lt_vtable.matmul_desc_set_attr)(
                                op_desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                (&mode_i32 as *const i32) as *const c_void,
                                core::mem::size_of::<i32>(),
                            ),
                            "SetAttr(A_SCALE_MODE)",
                        )?;
                    }
                }
                if let Some(sa) = a_scale_dev {
                    let p = sa.raw_ptr() as *const c_void;
                    self.lt_vtable.check_status(
                        (self.lt_vtable.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            (&p as *const *const c_void) as *const c_void,
                            core::mem::size_of::<*const c_void>(),
                        ),
                        "SetAttr(B_SCALE_POINTER)",
                    )?;
                    if a_scale_mode != CublasLtScaleMode::Scalar32F {
                        let mode_i32 = a_scale_mode as i32;
                        self.lt_vtable.check_status(
                            (self.lt_vtable.matmul_desc_set_attr)(
                                op_desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                (&mode_i32 as *const i32) as *const c_void,
                                core::mem::size_of::<i32>(),
                            ),
                            "SetAttr(B_SCALE_MODE)",
                        )?;
                    }
                }

                self.lt_vtable.check_status(
                    (self.lt_vtable.matrix_layout_create)(
                        &mut lay_a, tb, lt_a_rows, lt_a_cols, lt_a_ld,
                    ),
                    "MatrixLayoutCreate(A)",
                )?;
                self.lt_vtable.check_status(
                    (self.lt_vtable.matrix_layout_create)(
                        &mut lay_b, ta, lt_b_rows, lt_b_cols, lt_b_ld,
                    ),
                    "MatrixLayoutCreate(B)",
                )?;
                self.lt_vtable.check_status(
                    (self.lt_vtable.matrix_layout_create)(
                        &mut lay_d, td, lt_d_rows, lt_d_cols, lt_d_ld,
                    ),
                    "MatrixLayoutCreate(D)",
                )?;

                // Lookup cached heuristic algorithm key.
                let key = ((m as u64) << 42)
                    ^ ((n as u64) << 21)
                    ^ (k as u64)
                    ^ ((ta as u64) << 56)
                    ^ ((tb as u64) << 51)
                    ^ ((td as u64) << 46)
                    ^ ((b_row_major_transposed as u64) << 63)
                    ^ ((fast_accum as u64) << 62)
                    ^ (((a_scale_mode as u64) & 3) << 60)
                    ^ (((b_scale_mode as u64) & 3) << 58)
                    ^ ((compute_type as u64) << 36);

                let algo = {
                    let lru = self.algo_lru.lock().expect("algo_lru poisoned");
                    lru.iter().find(|(kk, _)| *kk == key).map(|(_, a)| *a)
                };

                let chosen_algo = match algo {
                    Some(a) => a,
                    None => {
                        self.lt_vtable.check_status(
                            (self.lt_vtable.pref_create)(&mut pref),
                            "MatmulPreferenceCreate",
                        )?;
                        let ws_sz = self.workspace.byte_len();
                        self.lt_vtable.check_status(
                            (self.lt_vtable.pref_set_attr)(
                                pref,
                                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                (&ws_sz as *const usize) as *const c_void,
                                core::mem::size_of::<usize>(),
                            ),
                            "SetAttr(MAX_WORKSPACE)",
                        )?;
                        let mut heur = CublasLtMatmulHeuristicResult {
                            algo: CublasLtMatmulAlgo { data: [0; 8] },
                            workspace_size: 0,
                            state: 0,
                            waves_count: 0.0,
                            reserved: [0; 4],
                        };
                        let mut returned: c_int = 0;
                        self.lt_vtable.check_status(
                            (self.lt_vtable.algo_get_heuristic)(
                                self.lt_handle,
                                op_desc,
                                lay_a,
                                lay_b,
                                lay_d,
                                lay_d,
                                pref,
                                1,
                                &mut heur,
                                &mut returned,
                            ),
                            "MatmulAlgoGetHeuristic",
                        )?;
                        if returned == 0 || heur.state != CUBLAS_STATUS_SUCCESS {
                            return Err(CudaError::ApiError {
                                op: "cublasLtMatmulAlgoGetHeuristic",
                                code: heur.state,
                                name: Box::from("NO_HEURISTIC_ALGO_FOUND"),
                            });
                        }
                        let mut lru = self.algo_lru.lock().expect("algo_lru poisoned");
                        if lru.len() >= 256 {
                            lru.pop_front();
                        }
                        lru.push_back((key, heur.algo));
                        heur.algo
                    }
                };

                self.lt_vtable.check_status(
                    (self.lt_vtable.matmul)(
                        self.lt_handle,
                        op_desc,
                        (&alpha as *const f32) as *const c_void,
                        b.raw_ptr() as *const c_void,
                        lay_a,
                        a.raw_ptr() as *const c_void,
                        lay_b,
                        (&beta as *const f32) as *const c_void,
                        d.raw_ptr() as *const c_void,
                        lay_d,
                        d.raw_ptr() as *mut c_void,
                        lay_d,
                        &chosen_algo,
                        self.workspace.raw_ptr() as *mut c_void,
                        self.workspace.byte_len(),
                        cu_stream.raw_stream(),
                    ),
                    "cublasLtMatmul",
                )
            })();

            if pref != 0 {
                let _ = (self.lt_vtable.pref_destroy)(pref);
            }
            if lay_d != 0 {
                let _ = (self.lt_vtable.matrix_layout_destroy)(lay_d);
            }
            if lay_b != 0 {
                let _ = (self.lt_vtable.matrix_layout_destroy)(lay_b);
            }
            if lay_a != 0 {
                let _ = (self.lt_vtable.matrix_layout_destroy)(lay_a);
            }
            if op_desc != 0 {
                let _ = (self.lt_vtable.matmul_desc_destroy)(op_desc);
            }
            res.map_err(|e| e.into_hal(self.device))
        }
    }
}

impl Drop for CudaBlasService {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() || self.lt_handle == 0 {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            // SAFETY: destroying cuBLASLt handle before `primary_ctx` and `lt_vtable` drop.
            let _ = unsafe { (self.lt_vtable.destroy)(self.lt_handle) };
        }
    }
}

// ============================================================================
// CudaGraphService & CudaGraphExec (Stream Capture & Zero-Overhead Replay)
// ============================================================================

/// Executable instantiated CUDA Graph handle (`RAII`, `Send + Sync`).
pub struct CudaGraphExec {
    device: DeviceHandle,
    raw_graph: usize,
    raw_exec: usize,
    replay_count: AtomicU64,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUgraphExec is thread-safe to launch on any CUDA stream in the same context.
unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn replay_count(&self) -> u64 {
        self.replay_count.load(Ordering::Relaxed)
    }

    pub fn launch_on(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaGraphExec::launch_on",
                reason: "stream is not a CudaStream",
            })?;
        // SAFETY: `self.raw_exec` is an instantiated CUgraphExec and `cu_stream` is live.
        let rc = unsafe { (self.vtable.cu_graph_launch)(self.raw_exec, cu_stream.raw_stream()) };
        self.vtable
            .check_rc(rc, "cuGraphLaunch")
            .map_err(|e| e.into_hal(self.device))?;
        self.replay_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            if self.raw_exec != 0 {
                // SAFETY: destroying owned CUgraphExec.
                let _ = unsafe { (self.vtable.cu_graph_exec_destroy)(self.raw_exec) };
            }
            if self.raw_graph != 0 {
                // SAFETY: destroying owned template CUgraph.
                let _ = unsafe { (self.vtable.cu_graph_destroy)(self.raw_graph) };
            }
        }
    }
}

/// CUDA Graph stream capture service (`058`).
pub struct CudaGraphService {
    device: DeviceHandle,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

impl CudaGraphService {
    pub fn new(dev: &CudaDevice) -> Arc<Self> {
        Arc::new(Self {
            device: dev.handle(),
            fork_epoch: dev.fork_epoch(),
            primary_ctx: dev.primary_ctx(),
            vtable: dev.driver_vtable(),
        })
    }

    /// Captures all CUDA launches/copies enqueued by `f` on `stream` into an executable [`CudaGraphExec`].
    pub fn capture<F>(&self, stream: &dyn ExecutionStream, f: F) -> HalResult<CudaGraphExec>
    where
        F: FnOnce() -> HalResult<()>,
    {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaGraphService::capture",
                reason: "stream is not a CudaStream",
            })?;
        // SAFETY: begins thread-local stream capture on a non-blocking stream.
        let b_rc = unsafe {
            (self.vtable.cu_stream_begin_capture_v2)(
                cu_stream.raw_stream(),
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        self.vtable
            .check_rc(b_rc, "cuStreamBeginCapture_v2")
            .map_err(|e| e.into_hal(self.device))?;

        let body_res = f();
        let mut raw_graph: usize = 0;
        // SAFETY: always end capture even if `f` returned an error so stream is not left capturing.
        let e_rc = unsafe { (self.vtable.cu_stream_end_capture)(cu_stream.raw_stream(), &mut raw_graph) };
        body_res?;
        self.vtable
            .check_rc(e_rc, "cuStreamEndCapture")
            .map_err(|e| e.into_hal(self.device))?;

        let mut raw_exec: usize = 0;
        // SAFETY: instantiating captured CUgraph into CUgraphExec.
        let i_rc = unsafe { (self.vtable.cu_graph_instantiate_with_flags)(&mut raw_exec, raw_graph, 0) };
        if i_rc != 0 {
            let _ = unsafe { (self.vtable.cu_graph_destroy)(raw_graph) };
            return Err(self
                .vtable
                .check_rc(i_rc, "cuGraphInstantiateWithFlags")
                .unwrap_err()
                .into_hal(self.device));
        }
        Ok(CudaGraphExec {
            device: self.device,
            raw_graph,
            raw_exec,
            replay_count: AtomicU64::new(0),
            fork_epoch: self.fork_epoch,
            primary_ctx: Arc::clone(&self.primary_ctx),
            vtable: Arc::clone(&self.vtable),
        })
    }
}

// ============================================================================
// CudaVmmService (PyTorch expandable_segments equivalent via cuMem* VMM API)
// ============================================================================

const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemLocation {
    type_: c_int,
    id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAllocFlags {
    compression_type: u8,
    gpu_direct_rdma_capable: u8,
    usage: u16,
    reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAllocationProp {
    type_: c_int,
    requested_handle_types: c_int,
    location: CuMemLocation,
    win32_handle_metadata: *mut c_void,
    alloc_flags: CuMemAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAccessDesc {
    location: CuMemLocation,
    flags: c_int,
}

/// Reserved virtual address range on GPU (zero physical VRAM consumed until mapped).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmVaRange {
    pub base_va: u64,
    pub len: usize,
}

/// Physical GPU memory allocation handle (`CUmemGenericAllocationHandle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmPhysHandle {
    pub raw_handle: u64,
    pub len: usize,
}

/// CUDA Virtual Memory Management service (`058`, powers PyTorch-style expandable VRAM segments).
pub struct CudaVmmService {
    device: DeviceHandle,
    cu_device: c_int,
    min_granularity: usize,
    rec_granularity: usize,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

impl CudaVmmService {
    pub fn new(dev: &CudaDevice) -> HalResult<Arc<Self>> {
        let primary_ctx = dev.primary_ctx();
        let vtable = dev.driver_vtable();
        primary_ctx.bind_current().map_err(|e| e.into_hal(dev.handle()))?;

        let prop = Self::make_prop(dev.cu_device());
        let mut min_g: usize = 0;
        let mut rec_g: usize = 0;
        // SAFETY: exact `CUmemAllocationProp` ABI layout verified against CUDA 12.4 `cuda.h`.
        let rc1 = unsafe {
            (vtable.cu_mem_get_alloc_granularity)(
                &mut min_g,
                (&prop as *const CuMemAllocationProp) as *const c_void,
                CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        };
        vtable
            .check_rc(rc1, "cuMemGetAllocationGranularity(MIN)")
            .map_err(|e| e.into_hal(dev.handle()))?;
        let rc2 = unsafe {
            (vtable.cu_mem_get_alloc_granularity)(
                &mut rec_g,
                (&prop as *const CuMemAllocationProp) as *const c_void,
                CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        };
        vtable
            .check_rc(rc2, "cuMemGetAllocationGranularity(REC)")
            .map_err(|e| e.into_hal(dev.handle()))?;

        Ok(Arc::new(Self {
            device: dev.handle(),
            cu_device: dev.cu_device(),
            min_granularity: min_g,
            rec_granularity: rec_g,
            primary_ctx,
            vtable,
        }))
    }

    const fn make_prop(cu_device: c_int) -> CuMemAllocationProp {
        CuMemAllocationProp {
            type_: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CuMemLocation {
                type_: CU_MEM_LOCATION_TYPE_DEVICE,
                id: cu_device,
            },
            win32_handle_metadata: core::ptr::null_mut(),
            alloc_flags: CuMemAllocFlags {
                compression_type: 0,
                gpu_direct_rdma_capable: 0,
                usage: 0,
                reserved: [0; 4],
            },
        }
    }

    pub const fn min_granularity_bytes(&self) -> usize {
        self.min_granularity
    }

    pub const fn recommended_granularity_bytes(&self) -> usize {
        self.rec_granularity
    }

    pub fn reserve_va(&self, len: usize, align: usize, hint_va: u64) -> HalResult<VmmVaRange> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let mut base_va: u64 = 0;
        let rc = unsafe { (self.vtable.cu_mem_address_reserve)(&mut base_va, len, align, hint_va, 0) };
        self.vtable
            .check_rc(rc, "cuMemAddressReserve")
            .map_err(|e| e.into_hal(self.device))?;
        Ok(VmmVaRange { base_va, len })
    }

    pub fn release_va(&self, range: VmmVaRange) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_address_free)(range.base_va, range.len) };
        self.vtable
            .check_rc(rc, "cuMemAddressFree")
            .map_err(|e| e.into_hal(self.device))
    }

    pub fn create_physical(&self, len: usize) -> HalResult<VmmPhysHandle> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let prop = Self::make_prop(self.cu_device);
        let mut raw_handle: u64 = 0;
        let rc = unsafe {
            (self.vtable.cu_mem_create)(
                &mut raw_handle,
                len,
                (&prop as *const CuMemAllocationProp) as *const c_void,
                0,
            )
        };
        self.vtable
            .check_rc(rc, "cuMemCreate")
            .map_err(|e| e.into_hal(self.device))?;
        Ok(VmmPhysHandle { raw_handle, len })
    }

    pub fn release_physical(&self, handle: VmmPhysHandle) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_release)(handle.raw_handle) };
        self.vtable
            .check_rc(rc, "cuMemRelease")
            .map_err(|e| e.into_hal(self.device))
    }

    pub fn map_and_enable_rw(&self, va: u64, len: usize, phys: VmmPhysHandle) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_map)(va, len, 0, phys.raw_handle, 0) };
        self.vtable
            .check_rc(rc, "cuMemMap")
            .map_err(|e| e.into_hal(self.device))?;

        let access = CuMemAccessDesc {
            location: CuMemLocation {
                type_: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.cu_device,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let a_rc = unsafe {
            (self.vtable.cu_mem_set_access)(
                va,
                len,
                (&access as *const CuMemAccessDesc) as *const c_void,
                1,
            )
        };
        self.vtable
            .check_rc(a_rc, "cuMemSetAccess")
            .map_err(|e| e.into_hal(self.device))
    }

    pub fn unmap(&self, va: u64, len: usize) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let rc = unsafe { (self.vtable.cu_mem_unmap)(va, len) };
        self.vtable
            .check_rc(rc, "cuMemUnmap")
            .map_err(|e| e.into_hal(self.device))
    }
}

// ============================================================================
// CufftApiVTable & CudaFftService (Runtime-loaded libcufft.so.11)
// ============================================================================

const CUFFT_SUCCESS: c_int = 0;
const CUFFT_C2C: c_int = 0x29;
const CUFFT_FORWARD: c_int = -1;
const CUFFT_INVERSE: c_int = 1;

type CufftPlan1dFn = unsafe extern "C" fn(*mut c_int, c_int, c_int, c_int) -> c_int;
type CufftDestroyFn = unsafe extern "C" fn(c_int) -> c_int;
type CufftSetStreamFn = unsafe extern "C" fn(c_int, usize) -> c_int;
type CufftExecC2CFn = unsafe extern "C" fn(c_int, *mut c_void, *mut c_void, c_int) -> c_int;
type CufftGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;

pub struct CufftApiVTable {
    pub cufft_version: c_int,
    plan_1d: CufftPlan1dFn,
    destroy: CufftDestroyFn,
    set_stream: CufftSetStreamFn,
    exec_c2c: CufftExecC2CFn,
    _lib: Arc<DynamicLib>,
}

// SAFETY: cuFFT library symbols are immutable process-global pointers.
unsafe impl Send for CufftApiVTable {}
unsafe impl Sync for CufftApiVTable {}

impl CufftApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "cufft",
        linux_candidates: &[
            "libcufft.so.11",
            "/usr/local/cuda/lib64/libcufft.so.11",
            "/usr/local/cuda-12.4/targets/x86_64-linux/lib/libcufft.so.11",
            "libcufft.so",
        ],
        windows_candidates: &["cufft64_11.dll"],
        macos_candidates: &[],
        required_symbols: &[
            c"cufftPlan1d",
            c"cufftDestroy",
            c"cufftSetStream",
            c"cufftExecC2C",
        ],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Result<Option<Arc<Self>>, CudaError> {
        static CACHED: std::sync::OnceLock<Option<Arc<CufftApiVTable>>> =
            std::sync::OnceLock::new();
        if let Some(cached) = CACHED.get() {
            return Ok(cached.clone());
        }
        let loaded = Self::probe_and_load_uncached()?;
        let _ = CACHED.set(loaded.clone());
        Ok(loaded)
    }

    fn probe_and_load_uncached() -> Result<Option<Arc<Self>>, CudaError> {
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return Ok(None),
        };
        let r = lib.resolver();
        unsafe {
            let get_ver: Option<CufftGetVersionFn> = r.resolve_optional_fn(c"cufftGetVersion");
            let mut ver: c_int = 0;
            if let Some(f) = get_ver {
                let _ = f(&mut ver);
            }
            Ok(Some(Arc::new(Self {
                cufft_version: ver,
                plan_1d: r.resolve_fn(c"cufftPlan1d").map_err(CudaError::DriverNotFound)?,
                destroy: r.resolve_fn(c"cufftDestroy").map_err(CudaError::DriverNotFound)?,
                set_stream: r.resolve_fn(c"cufftSetStream").map_err(CudaError::DriverNotFound)?,
                exec_c2c: r.resolve_fn(c"cufftExecC2C").map_err(CudaError::DriverNotFound)?,
                _lib: lib,
            })))
        }
    }

    pub fn check_result(&self, rc: c_int, op: &'static str) -> Result<(), CudaError> {
        if rc == CUFFT_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::ApiError {
                op,
                code: rc,
                name: format!("CUFFT_RESULT_{rc}").into_boxed_str(),
            })
        }
    }
}

/// GPU 1D/Batched Complex-to-Complex FFT service backed by runtime-loaded `libcufft.so.11`,
/// with a bounded LRU plan cache matching PyTorch's `CuFFTPlanCache`.
pub struct CudaFftService {
    device: DeviceHandle,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    cufft_vtable: Arc<CufftApiVTable>,
    /// Bounded LRU cache of `((nx, batch, cufft_type), cufftHandle)` plans.
    plan_cache: Mutex<VecDeque<((usize, usize, c_int), c_int)>>,
    cache_hits: AtomicU64,
}

impl CudaFftService {
    const MAX_CACHED_PLANS: usize = 32;

    pub fn new(dev: &CudaDevice) -> HalResult<Option<Arc<Self>>> {
        let Some(cufft_vtable) =
            CufftApiVTable::probe_and_load().map_err(|e| e.into_hal(dev.handle()))?
        else {
            return Ok(None);
        };
        Ok(Some(Arc::new(Self {
            device: dev.handle(),
            fork_epoch: dev.fork_epoch(),
            primary_ctx: dev.primary_ctx(),
            cufft_vtable,
            plan_cache: Mutex::new(VecDeque::with_capacity(Self::MAX_CACHED_PLANS)),
            cache_hits: AtomicU64::new(0),
        })))
    }

    pub fn version(&self) -> i32 {
        self.cufft_vtable.cufft_version
    }

    pub fn plan_cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    /// Executes batched 1D Complex64 (`[f32; 2]`) FFT on GPU (`inverse == false` -> forward, `true` -> inverse).
    pub fn exec_c2c_1d(
        &self,
        stream: &dyn ExecutionStream,
        nx: usize,
        batch: usize,
        inverse: bool,
        input: &dyn DeviceBuffer,
        output: &dyn DeviceBuffer,
    ) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaFftService::exec_c2c_1d",
                reason: "stream is not a CudaStream",
            })?;
        let key = (nx, batch, CUFFT_C2C);
        let mut cache = self.plan_cache.lock().expect("cufft plan_cache poisoned");
        let plan = if let Some(entry) = cache
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|pos| cache.remove(pos))
        {
            cache.push_front(entry);
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            entry.1
        } else {
            let mut new_plan: c_int = 0;
            // SAFETY: primary context is current.
            unsafe {
                self.cufft_vtable
                    .check_result(
                        (self.cufft_vtable.plan_1d)(
                            &mut new_plan,
                            nx as c_int,
                            CUFFT_C2C,
                            batch as c_int,
                        ),
                        "cufftPlan1d",
                    )
                    .map_err(|e| e.into_hal(self.device))?;
            }
            if cache.len() >= Self::MAX_CACHED_PLANS {
                if let Some((_, evicted)) = cache.pop_back() {
                    // SAFETY: evicted plan is owned exclusively by this cache.
                    let _ = unsafe { (self.cufft_vtable.destroy)(evicted) };
                }
            }
            cache.push_front((key, new_plan));
            new_plan
        };

        // Keep lock held across `cufftSetStream` + `cufftExecC2C` so concurrent streams cannot race on plan's stream binding.
        // SAFETY: primary context is current and `plan` is valid in cache.
        unsafe {
            self.cufft_vtable
                .check_result(
                    (self.cufft_vtable.set_stream)(plan, cu_stream.raw_stream()),
                    "cufftSetStream",
                )
                .map_err(|e| e.into_hal(self.device))?;
            let dir = if inverse { CUFFT_INVERSE } else { CUFFT_FORWARD };
            self.cufft_vtable
                .check_result(
                    (self.cufft_vtable.exec_c2c)(
                        plan,
                        input.raw_ptr() as *mut c_void,
                        output.raw_ptr() as *mut c_void,
                        dir,
                    ),
                    "cufftExecC2C",
                )
                .map_err(|e| e.into_hal(self.device))
        }
    }
}

impl Drop for CudaFftService {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            if let Ok(mut cache) = self.plan_cache.lock() {
                for (_, plan) in cache.drain(..) {
                    // SAFETY: destroying owned cached cuFFT plan.
                    let _ = unsafe { (self.cufft_vtable.destroy)(plan) };
                }
            }
        }
    }
}

// ============================================================================
// CudaGreenContextCarveout (CUDA 12.4+ SM Partitioning)
// ============================================================================

const CU_DEV_RESOURCE_TYPE_SM: c_int = 1;
const CU_GREEN_CTX_DEFAULT_STREAM: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuDevResource {
    type_: c_int,
    _internal_padding: [u8; 92],
    sm_count: u32,
    _oversize_tail: [u8; 44],
}

const _: () = {
    assert!(core::mem::size_of::<CuDevResource>() == 144);
};

impl CuDevResource {
    const ZEROED: Self = Self {
        type_: 0,
        _internal_padding: [0; 92],
        sm_count: 0,
        _oversize_tail: [0; 44],
    };
}

/// CUDA 12.4+ Green Context SM partition handle (`058`).
pub struct CudaGreenContextCarveout {
    device: DeviceHandle,
    raw_green_ctx: usize,
    total_device_sms: u32,
    carved_sms: u32,
    remaining_sms: u32,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUgreenCtx handle is owned exclusively and destroyed in Drop.
unsafe impl Send for CudaGreenContextCarveout {}
unsafe impl Sync for CudaGreenContextCarveout {}

impl CudaGreenContextCarveout {
    /// Splits `min_sm_count` SMs from `dev` into a dedicated CUDA Green Context (CUDA 12.4+).
    pub fn carve_sms(dev: &CudaDevice, min_sm_count: u32) -> HalResult<Option<Self>> {
        let vtable = dev.driver_vtable();
        let (Some(get_res), Some(split_sm), Some(gen_desc), Some(create_gc), Some(_destroy_gc)) = (
            vtable.cu_device_get_dev_resource,
            vtable.cu_dev_sm_resource_split_by_count,
            vtable.cu_dev_resource_generate_desc,
            vtable.cu_green_ctx_create,
            vtable.cu_green_ctx_destroy,
        ) else {
            return Ok(None);
        };

        let primary_ctx = dev.primary_ctx();
        primary_ctx.bind_current().map_err(|e| e.into_hal(dev.handle()))?;

        let mut total_res = CuDevResource::ZEROED;
        // SAFETY: exact 144B `CUdevResource` struct verified against CUDA 12.4 `cuda.h`.
        let r0 = unsafe {
            get_res(
                dev.cu_device(),
                (&mut total_res as *mut CuDevResource) as *mut c_void,
                CU_DEV_RESOURCE_TYPE_SM,
            )
        };
        vtable
            .check_rc(r0, "cuDeviceGetDevResource")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let mut group_res = CuDevResource::ZEROED;
        let mut remaining_res = CuDevResource::ZEROED;
        let mut nb_groups: u32 = 1;
        let r1 = unsafe {
            split_sm(
                (&mut group_res as *mut CuDevResource) as *mut c_void,
                &mut nb_groups,
                (&total_res as *const CuDevResource) as *const c_void,
                (&mut remaining_res as *mut CuDevResource) as *mut c_void,
                0,
                min_sm_count,
            )
        };
        vtable
            .check_rc(r1, "cuDevSmResourceSplitByCount")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let mut desc: usize = 0;
        let r2 = unsafe {
            gen_desc(
                &mut desc,
                (&mut group_res as *mut CuDevResource) as *mut c_void,
                1,
            )
        };
        vtable
            .check_rc(r2, "cuDevResourceGenerateDesc")
            .map_err(|e| e.into_hal(dev.handle()))?;

        let mut raw_green_ctx: usize = 0;
        let r3 = unsafe {
            create_gc(
                &mut raw_green_ctx,
                desc,
                dev.cu_device(),
                CU_GREEN_CTX_DEFAULT_STREAM,
            )
        };
        vtable
            .check_rc(r3, "cuGreenCtxCreate")
            .map_err(|e| e.into_hal(dev.handle()))?;

        Ok(Some(Self {
            device: dev.handle(),
            raw_green_ctx,
            total_device_sms: total_res.sm_count,
            carved_sms: group_res.sm_count,
            remaining_sms: remaining_res.sm_count,
            fork_epoch: dev.fork_epoch(),
            primary_ctx,
            vtable,
        }))
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    pub const fn total_device_sms(&self) -> u32 {
        self.total_device_sms
    }

    pub const fn carved_sms(&self) -> u32 {
        self.carved_sms
    }

    pub const fn remaining_sms(&self) -> u32 {
        self.remaining_sms
    }

    pub const fn raw_green_ctx(&self) -> usize {
        self.raw_green_ctx
    }
}

impl Drop for CudaGreenContextCarveout {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() || self.raw_green_ctx == 0 {
            return;
        }
        if let Some(destroy_gc) = self.vtable.cu_green_ctx_destroy {
            if self.primary_ctx.bind_current().is_ok() {
                let _ = unsafe { destroy_gc(self.raw_green_ctx) };
            }
        }
    }
}
