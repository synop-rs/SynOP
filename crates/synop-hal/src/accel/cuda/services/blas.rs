//! Runtime-loaded `libcublasLt.so.12` Tensor Core GEMM service (`F32`/`TF32`/`F16`/`BF16`/`FP8`/`FP4`).

use core::ffi::{c_int, c_void};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use synop_dtype::ScalarDType;

use crate::accel::cuda::driver::{
    CudaDevice, CudaDriverApiVTable, CudaError, CudaPrimaryContext, CudaStream,
};
use crate::core::{
    AllocHint, DeviceBuffer, DeviceHandle, ExecutionStream, HalError, HalResult, HardwareDevice,
};
use crate::pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, LibrarySearchPolicy,
};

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
const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: c_int = 5;
const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;

/// Epilogue fusion mode for `cuBLASLt` GEMM (`D = act(alpha * op(A) * op(B) + bias)` in 1 kernel!).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CublasLtEpilogue {
    Default = 1,
    Relu = 2,
    Bias = 4,
    ReluBias = 6,
    Gelu = 32,
    GeluBias = 36,
}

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
type CublasLtMatrixLayoutSetAttributeFn =
    unsafe extern "C" fn(usize, c_int, *const c_void, usize) -> c_int;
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
    matrix_layout_set_attr: CublasLtMatrixLayoutSetAttributeFn,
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
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "libcublasLt.so.12",
            "/usr/local/cuda/lib64/libcublasLt.so.12",
            "/usr/local/cuda-12.4/targets/x86_64-linux/lib/libcublasLt.so.12",
            "libcublasLt.so",
        ],
        windows_candidates: &["cublasLt64_13.dll", "cublasLt64_12.dll"],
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
                matrix_layout_set_attr: r
                    .resolve_fn(c"cublasLtMatrixLayoutSetAttribute")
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
            false,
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
            CublasLtEpilogue::Default,
            None,
        )
    }

    /// Executes row-major GEMM `D[M, N] = alpha * op(A)[M, K] * op(B)[K, N] + beta * D[M, N]` via cuBLASLt,
    /// supporting independent transpose flags on both `A` (`a_row_major_transposed`) and `B` (`b_row_major_transposed`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major_ab(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: ScalarDType,
        b_dtype: ScalarDType,
        d_dtype: ScalarDType,
        a_row_major_transposed: bool,
        b_row_major_transposed: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b: &dyn DeviceBuffer,
        beta: f32,
        d: &dyn DeviceBuffer,
    ) -> HalResult<()> {
        self.gemm_row_major_ex(
            stream,
            m,
            n,
            k,
            scalar_dtype_to_cuda_data_type(a_dtype)?,
            scalar_dtype_to_cuda_data_type(b_dtype)?,
            scalar_dtype_to_cuda_data_type(d_dtype)?,
            a_row_major_transposed,
            b_row_major_transposed,
            allow_tf32 && a_dtype == ScalarDType::F32 && b_dtype == ScalarDType::F32,
            false,
            alpha,
            a,
            b,
            beta,
            d,
            None,
            None,
            CublasLtScaleMode::Scalar32F,
            CublasLtScaleMode::Scalar32F,
            CublasLtEpilogue::Default,
            None,
        )
    }

    /// Executes row-major GEMM with fused hardware epilogue (Bias / ReLU / GELU) in a SINGLE cuBLASLt kernel:
    /// `D[M, N] = epilogue(alpha * op(A)[M, K] * op(B)[K, N] + beta * D[M, N] + bias[N])`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major_epilogue(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: ScalarDType,
        b_dtype: ScalarDType,
        d_dtype: ScalarDType,
        a_row_major_transposed: bool,
        b_row_major_transposed: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b: &dyn DeviceBuffer,
        beta: f32,
        d: &dyn DeviceBuffer,
        epilogue: CublasLtEpilogue,
        bias: Option<&dyn DeviceBuffer>,
    ) -> HalResult<()> {
        self.gemm_row_major_ex(
            stream,
            m,
            n,
            k,
            scalar_dtype_to_cuda_data_type(a_dtype)?,
            scalar_dtype_to_cuda_data_type(b_dtype)?,
            scalar_dtype_to_cuda_data_type(d_dtype)?,
            a_row_major_transposed,
            b_row_major_transposed,
            allow_tf32 && a_dtype == ScalarDType::F32 && b_dtype == ScalarDType::F32,
            false,
            alpha,
            a,
            b,
            beta,
            d,
            None,
            None,
            CublasLtScaleMode::Scalar32F,
            CublasLtScaleMode::Scalar32F,
            epilogue,
            bias,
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
            false,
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
            CublasLtEpilogue::Default,
            None,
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
            false,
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
            CublasLtEpilogue::Default,
            None,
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
        a_row_major_transposed: bool,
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
        epilogue: CublasLtEpilogue,
        bias_dev: Option<&dyn DeviceBuffer>,
    ) -> HalResult<()> {
        self.gemm_row_major_batched_ex(
            stream,
            1,
            0,
            0,
            0,
            m,
            n,
            k,
            ta,
            tb,
            td,
            a_row_major_transposed,
            b_row_major_transposed,
            use_fast_tf32,
            fast_accum,
            alpha,
            a,
            b,
            beta,
            d,
            a_scale_dev,
            b_scale_dev,
            a_scale_mode,
            b_scale_mode,
            epilogue,
            bias_dev,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_row_major_batched_ex(
        &self,
        stream: &dyn ExecutionStream,
        batch_count: i32,
        stride_a_elems: i64,
        stride_b_elems: i64,
        stride_d_elems: i64,
        m: usize,
        n: usize,
        k: usize,
        ta: c_int,
        tb: c_int,
        td: c_int,
        a_row_major_transposed: bool,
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
        epilogue: CublasLtEpilogue,
        bias_dev: Option<&dyn DeviceBuffer>,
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
        let (op_lt_b, lt_b_rows, lt_b_cols, lt_b_ld) = if a_row_major_transposed {
            // A stored row-major [K, M] == col-major [M, K]; op = T -> [K, M]
            (CUBLAS_OP_T, m as u64, k as u64, m as i64)
        } else {
            // A stored row-major [M, K] == col-major [K, M]; op = N -> [K, M]
            (CUBLAS_OP_N, k as u64, m as u64, k as i64)
        };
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

                if epilogue != CublasLtEpilogue::Default {
                    let epi_u32 = epilogue as u32;
                    self.lt_vtable.check_status(
                        (self.lt_vtable.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_EPILOGUE,
                            (&epi_u32 as *const u32) as *const c_void,
                            core::mem::size_of::<u32>(),
                        ),
                        "SetAttr(EPILOGUE)",
                    )?;
                }
                if let Some(bias_buf) = bias_dev {
                    let p = bias_buf.raw_ptr() as *const c_void;
                    self.lt_vtable.check_status(
                        (self.lt_vtable.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                            (&p as *const *const c_void) as *const c_void,
                            core::mem::size_of::<*const c_void>(),
                        ),
                        "SetAttr(BIAS_POINTER)",
                    )?;
                }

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

                if batch_count > 1 {
                    // Remember: cuBLASLt A-operand = B_col (stride_b), B-operand = A_col (stride_a), D = D_col (stride_d).
                    for (lay, stride_val) in [
                        (lay_a, stride_b_elems),
                        (lay_b, stride_a_elems),
                        (lay_d, stride_d_elems),
                    ] {
                        self.lt_vtable.check_status(
                            (self.lt_vtable.matrix_layout_set_attr)(
                                lay,
                                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                (&batch_count as *const i32) as *const c_void,
                                core::mem::size_of::<i32>(),
                            ),
                            "MatrixLayoutSetAttr(BATCH_COUNT)",
                        )?;
                        self.lt_vtable.check_status(
                            (self.lt_vtable.matrix_layout_set_attr)(
                                lay,
                                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                (&stride_val as *const i64) as *const c_void,
                                core::mem::size_of::<i64>(),
                            ),
                            "MatrixLayoutSetAttr(STRIDED_BATCH_OFFSET)",
                        )?;
                    }
                }

                // Lookup cached heuristic algorithm key.
                let key = ((m as u64) << 42)
                    ^ ((n as u64) << 21)
                    ^ (k as u64)
                    ^ ((batch_count as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
                    ^ ((ta as u64) << 56)
                    ^ ((tb as u64) << 51)
                    ^ ((td as u64) << 46)
                    ^ ((b_row_major_transposed as u64) << 63)
                    ^ ((a_row_major_transposed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    ^ ((epilogue as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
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

impl crate::core::BlasEpilogueService for CudaBlasService {
    fn gemm_row_major_epilogue(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: ScalarDType,
        b_dtype: ScalarDType,
        c_dtype: ScalarDType,
        transpose_a: bool,
        transpose_b: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b: &dyn DeviceBuffer,
        beta: f32,
        c: &dyn DeviceBuffer,
        epilogue: crate::core::GemmEpilogue,
        bias: Option<&dyn DeviceBuffer>,
    ) -> HalResult<()> {
        let cu_epi = match epilogue {
            crate::core::GemmEpilogue::Default => CublasLtEpilogue::Default,
            crate::core::GemmEpilogue::Relu => CublasLtEpilogue::Relu,
            crate::core::GemmEpilogue::Bias => CublasLtEpilogue::Bias,
            crate::core::GemmEpilogue::ReluBias => CublasLtEpilogue::ReluBias,
            crate::core::GemmEpilogue::Gelu => CublasLtEpilogue::Gelu,
            crate::core::GemmEpilogue::GeluBias => CublasLtEpilogue::GeluBias,
        };
        CudaBlasService::gemm_row_major_epilogue(
            self,
            stream,
            m,
            n,
            k,
            a_dtype,
            b_dtype,
            c_dtype,
            transpose_a,
            transpose_b,
            allow_tf32,
            alpha,
            a,
            b,
            beta,
            c,
            cu_epi,
            bias,
        )
    }

    fn gemm_strided_batched(
        &self,
        stream: &dyn ExecutionStream,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: ScalarDType,
        b_dtype: ScalarDType,
        c_dtype: ScalarDType,
        transpose_a: bool,
        transpose_b: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        stride_a_elems: usize,
        b: &dyn DeviceBuffer,
        stride_b_elems: usize,
        beta: f32,
        c: &dyn DeviceBuffer,
        stride_c_elems: usize,
    ) -> HalResult<()> {
        let ta = scalar_dtype_to_cuda_data_type(a_dtype)?;
        let tb = scalar_dtype_to_cuda_data_type(b_dtype)?;
        let td = scalar_dtype_to_cuda_data_type(c_dtype)?;
        let use_fast_tf32 = allow_tf32 && ta == CUDA_R_32F && tb == CUDA_R_32F && td == CUDA_R_32F;
        self.gemm_row_major_batched_ex(
            stream,
            batch_count as i32,
            stride_a_elems as i64,
            stride_b_elems as i64,
            stride_c_elems as i64,
            m,
            n,
            k,
            ta,
            tb,
            td,
            transpose_a,
            transpose_b,
            use_fast_tf32,
            false,
            alpha,
            a,
            b,
            beta,
            c,
            None,
            None,
            CublasLtScaleMode::Scalar32F,
            CublasLtScaleMode::Scalar32F,
            CublasLtEpilogue::Default,
            None,
        )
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
