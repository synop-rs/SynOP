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

/// Official NCCL 2.x `ncclDataType_t` enum values (frozen ABI; FP8 added in NCCL 2.24+).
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
    Float8e4m3 = 10,
    Float8e5m2 = 11,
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
            ScalarDType::F8E4M3FN => Some(Self::Float8e4m3),
            ScalarDType::F8E5M2 => Some(Self::Float8e5m2),
            _ => None,
        }
    }

    /// Maps a [`ScalarDType`] for non-reduction collectives (`AllGather`, `Broadcast`, `AllToAll`,
    /// `Send`/`Recv`): uses 1-byte `Uint8` for FP8 formats so FP8 weight AllGather works across
    /// SM80/SM89 Ada as well as SM90/SM100/SM120 (NCCL restricts `ncclFloat8*` reduction enum to SM90+).
    pub fn for_raw_transfer(dt: ScalarDType) -> Option<Self> {
        match dt {
            ScalarDType::F8E4M3FN | ScalarDType::F8E5M2 => Some(Self::Uint8),
            other => Self::from_scalar_dtype(other),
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
type FnNcclCommSplit = unsafe extern "C" fn(
    comm: NcclComm,
    color: c_int,
    key: c_int,
    newcomm: *mut NcclComm,
    config: *const c_void,
) -> c_int;
type FnNcclSend = unsafe extern "C" fn(
    sendbuff: *const c_void,
    count: usize,
    datatype: c_int,
    peer: c_int,
    comm: NcclComm,
    stream: CudaStreamRaw,
) -> c_int;
type FnNcclRecv = unsafe extern "C" fn(
    recvbuff: *mut c_void,
    count: usize,
    datatype: c_int,
    peer: c_int,
    comm: NcclComm,
    stream: CudaStreamRaw,
) -> c_int;

/// Official NCCL 2.18+ `NCCL_SPLIT_NOCOLOR` sentinel (`-1`) to exclude a rank from a split subgroup.
pub const NCCL_SPLIT_NOCOLOR: c_int = -1;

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
    /// Optional NCCL 2.18+ sub-communicator split (`ncclCommSplit`) for N-D `DeviceMesh` axes.
    pub nccl_comm_split: Option<FnNcclCommSplit>,
    /// Optional NCCL 2.7+ point-to-point send (`ncclSend`) for PP / Ring-Attention CP / AllToAll EP.
    pub nccl_send: Option<FnNcclSend>,
    /// Optional NCCL 2.7+ point-to-point recv (`ncclRecv`) for PP / Ring-Attention CP / AllToAll EP.
    pub nccl_recv: Option<FnNcclRecv>,
    _lib: Arc<DynamicLib>,
}

// SAFETY: NCCL C entry points are thread-safe function pointers backed by `_lib`.
unsafe impl Send for NcclApiVTable {}
unsafe impl Sync for NcclApiVTable {}

unsafe fn load_sym<F: Copy>(lib: &DynamicLib, name: &'static CStr) -> Result<F, String> {
    let raw = lib
        .get_symbol(name)
        .map_err(|e| format!("failed to resolve NCCL symbol {}: {e:?}", name.to_string_lossy()))?;
    // SAFETY: Caller guarantees `F` matches the C-ABI signature of NCCL symbol `name` in `lib`.
    Ok(unsafe { raw.transmute_fn::<F>() })
}

unsafe fn load_opt_sym<F: Copy>(lib: &DynamicLib, name: &'static CStr) -> Option<F> {
    let raw = lib.get_symbol(name).ok()?;
    // SAFETY: Caller guarantees `F` matches the C-ABI signature of optional NCCL symbol `name` in `lib`.
    Some(unsafe { raw.transmute_fn::<F>() })
}

impl NcclApiVTable {
    /// Dynamically probes and loads `libnccl.so.2` (zero compile-time vendor links).
    /// Honors `SYNOP_NCCL_PATH` first when set (e.g., to point at a newer CUDA 12.8 / NCCL 2.25+ wheel).
    pub fn probe_and_load() -> Result<Arc<Self>, String> {
        let mut loaded = None;
        if let Ok(explicit_path) = std::env::var("SYNOP_NCCL_PATH") {
            let trimmed = explicit_path.trim();
            if !trimmed.is_empty() {
                if let Ok(lib) =
                    DynamicLib::open_arc(trimmed, LibrarySearchPolicy::ExplicitAbsPathOnly)
                {
                    loaded = Some(lib);
                }
            }
        }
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
            // AMD ROCm RCCL exports binary-compatible NCCL 2.x C symbols (`nccl*`).
            ("librccl.so.1", LibrarySearchPolicy::SystemOnly),
            ("/opt/rocm/lib/librccl.so", LibrarySearchPolicy::ExplicitAbsPathOnly),
            ("librccl.so", LibrarySearchPolicy::SystemOnly),
        ];
        if loaded.is_none() {
            for (cand, policy) in candidates {
                if let Ok(lib) = DynamicLib::open_arc(cand, policy) {
                    loaded = Some(lib);
                    break;
                }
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
            let nccl_comm_split: Option<FnNcclCommSplit> = load_opt_sym(&lib, c"ncclCommSplit");
            let nccl_send: Option<FnNcclSend> = load_opt_sym(&lib, c"ncclSend");
            let nccl_recv: Option<FnNcclRecv> = load_opt_sym(&lib, c"ncclRecv");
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
                nccl_comm_split,
                nccl_send,
                nccl_recv,
                _lib: lib,
            }))
        }
    }

    /// Returns `(major, minor, patch)` decoded from NCCL's `MAJOR*10000 + MINOR*100 + PATCH` version code.
    pub fn version_tuple(&self) -> (i32, i32, i32) {
        let major = self.version / 10_000;
        let minor = (self.version % 10_000) / 100;
        let patch = self.version % 100;
        (major, minor, patch)
    }

    pub fn supports_comm_split(&self) -> bool {
        self.nccl_comm_split.is_some()
    }

    pub fn supports_p2p(&self) -> bool {
        self.nccl_send.is_some() && self.nccl_recv.is_some()
    }

    /// NCCL 2.24+ natively supports `ncclFloat8e4m3` and `ncclFloat8e5m2`.
    pub fn supports_fp8(&self) -> bool {
        let (maj, min, _) = self.version_tuple();
        maj > 2 || (maj == 2 && min >= 24)
    }

    pub fn check_rc(&self, rc: c_int, op: &'static str) -> Result<(), String> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: `ncclGetErrorString` returns either null or a static NUL-terminated C string
        // valid for the lifetime of `self._lib`.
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
