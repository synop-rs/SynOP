//! Pure-Rust Runtime `libnccl.so.2` Dynamic VTable (Zero Compile-Time `-lnccl` Link, RFC 1857 Safe Drop).
//! Resolves official NVIDIA NCCL 2.x C ABI symbols dynamically via `synop_hal::pal::DynamicLib`.

use core::ffi::{c_char, c_int, c_void, CStr};
use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::pal::{DynamicLib, LibrarySearchPolicy};

/// Opaque NCCL communicator handle (`ncclComm_t`).
pub type NcclComm = *mut c_void;
/// Opaque CUDA stream handle (`cudaStream_t` / `CUstream`).
pub type CudaStreamRaw = *mut c_void;

/// Official NCCL `ncclUniqueId` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

/// Official NCCL 2.x `ncclDataType_t` enum values (frozen ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclDataType {
    Int8 = 0,
    Uint8 = 1,
    Int32 = 2,
    Uint32 = 3,
    Int64 = 4,
    Uint64 = 5,
    Float16 = 6,
    Float32 = 7,
    Float64 = 8,
    Bfloat16 = 9,
}

impl NcclDataType {
    pub fn from_scalar_dtype(dt: ScalarDType) -> Option<Self> {
        match dt {
            ScalarDType::I8 => Some(Self::Int8),
            ScalarDType::U8 | ScalarDType::Bool => Some(Self::Uint8),
            ScalarDType::I32 => Some(Self::Int32),
            ScalarDType::U32 => Some(Self::Uint32),
            ScalarDType::I64 => Some(Self::Int64),
            ScalarDType::U64 => Some(Self::Uint64),
            ScalarDType::F16 => Some(Self::Float16),
            ScalarDType::F32 => Some(Self::Float32),
            ScalarDType::F64 => Some(Self::Float64),
            ScalarDType::BF16 => Some(Self::Bfloat16),
            _ => None,
        }
    }
}

/// Official NCCL 2.x `ncclRedOp_t` enum values (frozen ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclRedOp {
    Sum = 0,
    Prod = 1,
    Max = 2,
    Min = 3,
    Avg = 4,
}

type FnNcclGetVersion = unsafe extern "C" fn(version: *mut c_int) -> c_int;
type FnNcclGetErrorString = unsafe extern "C" fn(result: c_int) -> *const c_char;
type FnNcclGetUniqueId = unsafe extern "C" fn(unique_id: *mut NcclUniqueId) -> c_int;
type FnNcclCommInitAll =
    unsafe extern "C" fn(comms: *mut NcclComm, ndev: c_int, devlist: *const c_int) -> c_int;
type FnNcclCommInitRank = unsafe extern "C" fn(
    comm: *mut NcclComm,
    nranks: c_int,
    comm_id: NcclUniqueId,
    rank: c_int,
) -> c_int;
type FnNcclCommDestroy = unsafe extern "C" fn(comm: NcclComm) -> c_int;
type FnNcclGroupStart = unsafe extern "C" fn() -> c_int;
type FnNcclGroupEnd = unsafe extern "C" fn() -> c_int;
type FnNcclAllReduce = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    op: c_int,
    comm: NcclComm,
    stream: CudaStreamRaw,
) -> c_int;
type FnNcclAllGather = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    sendcount: usize,
    datatype: c_int,
    comm: NcclComm,
    stream: CudaStreamRaw,
) -> c_int;
type FnNcclReduceScatter = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    recvcount: usize,
    datatype: c_int,
    op: c_int,
    comm: NcclComm,
    stream: CudaStreamRaw,
) -> c_int;
type FnNcclBroadcast = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    root: c_int,
    comm: NcclComm,
    stream: CudaStreamRaw,
) -> c_int;

/// Runtime-loaded NCCL 2.x function pointer table (`_lib` strictly LAST per RFC 1857).
pub struct NcclApiVTable {
    pub version: i32,
    pub nccl_get_version: FnNcclGetVersion,
    pub nccl_get_error_string: FnNcclGetErrorString,
    pub nccl_get_unique_id: FnNcclGetUniqueId,
    pub nccl_comm_init_all: FnNcclCommInitAll,
    pub nccl_comm_init_rank: FnNcclCommInitRank,
    pub nccl_comm_destroy: FnNcclCommDestroy,
    pub nccl_group_start: FnNcclGroupStart,
    pub nccl_group_end: FnNcclGroupEnd,
    pub nccl_all_reduce: FnNcclAllReduce,
    pub nccl_all_gather: FnNcclAllGather,
    pub nccl_reduce_scatter: FnNcclReduceScatter,
    pub nccl_broadcast: FnNcclBroadcast,
    _lib: Arc<DynamicLib>,
}

// SAFETY: NCCL C entry points are thread-safe function pointers backed by `_lib`.
unsafe impl Send for NcclApiVTable {}
unsafe impl Sync for NcclApiVTable {}

unsafe fn load_sym<F: Copy>(lib: &DynamicLib, name: &'static CStr) -> Result<F, String> {
    let raw = lib
        .get_symbol(name)
        .map_err(|e| format!("failed to resolve NCCL symbol {}: {e:?}", name.to_string_lossy()))?;
    Ok(unsafe { raw.transmute_fn::<F>() })
}

impl NcclApiVTable {
    /// Dynamically probes and loads `libnccl.so.2` (zero compile-time vendor links).
    pub fn probe_and_load() -> Result<Arc<Self>, String> {
        let candidates = [
            ("libnccl.so.2", LibrarySearchPolicy::SystemOnly),
            (
                "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
                LibrarySearchPolicy::ExplicitAbsPathOnly,
            ),
            (
                "/lib/x86_64-linux-gnu/libnccl.so.2",
                LibrarySearchPolicy::ExplicitAbsPathOnly,
            ),
            ("libnccl.so", LibrarySearchPolicy::SystemOnly),
        ];
        let mut loaded = None;
        for (cand, policy) in candidates {
            if let Ok(lib) = DynamicLib::open_arc(cand, policy) {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded.ok_or_else(|| "libnccl.so.2 not found on host".to_string())?;
        // SAFETY: exact NCCL 2.x C ABI signatures verified against official `nccl.h`.
        unsafe {
            let nccl_get_version: FnNcclGetVersion = load_sym(&lib, c"ncclGetVersion")?;
            let nccl_get_error_string: FnNcclGetErrorString = load_sym(&lib, c"ncclGetErrorString")?;
            let nccl_get_unique_id: FnNcclGetUniqueId = load_sym(&lib, c"ncclGetUniqueId")?;
            let nccl_comm_init_all: FnNcclCommInitAll = load_sym(&lib, c"ncclCommInitAll")?;
            let nccl_comm_init_rank: FnNcclCommInitRank = load_sym(&lib, c"ncclCommInitRank")?;
            let nccl_comm_destroy: FnNcclCommDestroy = load_sym(&lib, c"ncclCommDestroy")?;
            let nccl_group_start: FnNcclGroupStart = load_sym(&lib, c"ncclGroupStart")?;
            let nccl_group_end: FnNcclGroupEnd = load_sym(&lib, c"ncclGroupEnd")?;
            let nccl_all_reduce: FnNcclAllReduce = load_sym(&lib, c"ncclAllReduce")?;
            let nccl_all_gather: FnNcclAllGather = load_sym(&lib, c"ncclAllGather")?;
            let nccl_reduce_scatter: FnNcclReduceScatter = load_sym(&lib, c"ncclReduceScatter")?;
            let nccl_broadcast: FnNcclBroadcast = load_sym(&lib, c"ncclBroadcast")?;
            let mut ver: c_int = 0;
            let rc = (nccl_get_version)(&mut ver);
            if rc != 0 {
                return Err(format!("ncclGetVersion failed with rc={rc}"));
            }
            Ok(Arc::new(Self {
                version: ver,
                nccl_get_version,
                nccl_get_error_string,
                nccl_get_unique_id,
                nccl_comm_init_all,
                nccl_comm_init_rank,
                nccl_comm_destroy,
                nccl_group_start,
                nccl_group_end,
                nccl_all_reduce,
                nccl_all_gather,
                nccl_reduce_scatter,
                nccl_broadcast,
                _lib: lib,
            }))
        }
    }

    pub fn check_rc(&self, rc: c_int, op: &'static str) -> Result<(), String> {
        if rc == 0 {
            return Ok(());
        }
        let msg = unsafe {
            let p = (self.nccl_get_error_string)(rc);
            if p.is_null() {
                "unknown NCCL error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(format!("NCCL {op} failed (rc={rc}): {msg}"))
    }
}
