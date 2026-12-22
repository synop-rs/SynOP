use core::ffi::{
    CStr, c_char,
};
use core::ptr::NonNull;

use synop_compute::{
    ActivationOp, ComputeError,
};
use synop_dtype::ScalarDType;
use synop_graph::{
    GeneralFusionReport, GraphBuilder, GraphExecutor, GraphTracer, IrGraph, MemoryPlan, PassReport,
    PointsToAliasDb, SymEngine, SymExpr, SymbolicGuardCache, TieredJitEngine, TracedTensor,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, map_compute_err,
};

// ============================================================================
// Internal Helpers
// ============================================================================

pub(super) fn map_graph_err(e: ComputeError) -> (SynopStatus, String) {
    map_compute_err(e)
}

pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

pub(super) fn parse_dtype(name: Option<&str>) -> FfiResult<ScalarDType> {
    let Some(raw) = name else {
        return Ok(ScalarDType::F32);
    };
    let lower = raw.to_ascii_lowercase();
    for &dt in ScalarDType::ALL {
        if dt.canonical_name().eq_ignore_ascii_case(&lower) {
            return Ok(dt);
        }
    }
    match lower.as_str() {
        "bool" | "bool_" => Ok(ScalarDType::Bool),
        "u8" | "uint8" => Ok(ScalarDType::U8),
        "i8" | "int8" => Ok(ScalarDType::I8),
        "u16" | "uint16" => Ok(ScalarDType::U16),
        "i16" | "int16" => Ok(ScalarDType::I16),
        "u32" | "uint32" => Ok(ScalarDType::U32),
        "i32" | "int32" => Ok(ScalarDType::I32),
        "u64" | "uint64" => Ok(ScalarDType::U64),
        "i64" | "int64" => Ok(ScalarDType::I64),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f8_e4m3fn" | "float8_e4m3fn" => Ok(ScalarDType::F8E4M3FN),
        "f8_e5m2" | "float8_e5m2" => Ok(ScalarDType::F8E5M2),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown ScalarDType '{raw}'"))),
    }
}

pub(super) fn parse_activation(name: Option<&str>) -> FfiResult<ActivationOp> {
    match name.unwrap_or("silu").to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown activation '{other}' (expected relu/gelu/silu/sigmoid/tanh)"),
        )),
    }
}

pub(super) fn to_pass_report(rep: &PassReport) -> SynopPassReport {
    SynopPassReport {
        orig_live_ops: rep.orig_live_ops as u32,
        dce_removed: rep.dce_removed as u32,
        cse_deduped: rep.cse_deduped as u32,
        fused_add_rmsnorm: rep.fused_add_rmsnorm as u32,
        fused_bias_act: rep.fused_bias_act as u32,
        opt_live_ops: rep.opt_live_ops as u32,
    }
}

pub(super) fn to_general_fusion_report(rep: &GeneralFusionReport) -> SynopGeneralFusionReport {
    SynopGeneralFusionReport {
        regions_created: rep.regions_created as u32,
        nodes_absorbed: rep.nodes_absorbed as u32,
        elementwise_regions: rep.elementwise_regions as u32,
        rmsnorm_fused_regions: rep.rmsnorm_fused_regions as u32,
        fma_rewrites: rep.fma_rewrites as u32,
    }
}

// ============================================================================
// Pure C99 POD Structs
// ============================================================================

/// C99 POD snapshot of `synop_graph::PassReport` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopPassReport {
    pub orig_live_ops: u32,
    pub dce_removed: u32,
    pub cse_deduped: u32,
    pub fused_add_rmsnorm: u32,
    pub fused_bias_act: u32,
    pub opt_live_ops: u32,
}

/// C99 POD snapshot of `synop_graph::GeneralFusionReport` (`20` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGeneralFusionReport {
    pub regions_created: u32,
    pub nodes_absorbed: u32,
    pub elementwise_regions: u32,
    pub rmsnorm_fused_regions: u32,
    pub fma_rewrites: u32,
}

/// C99 POD symbolic variable binding for `synop_sym_engine_eval` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSymBinding {
    pub var_id: u32,
    pub _pad0: u32,
    pub value: i64,
}

/// C99 POD interval bounds `[min_val, max_val]` returned by `synop_sym_engine_bounds_of` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSymBounds {
    pub min_val: i64,
    pub max_val: i64,
}

/// C99 POD catalog for Layer 1/2 `synop-graph` compiler capabilities (`128` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopGraphCompilerCatalog {
    pub pub_use_symbol_count: u32,
    pub cached_cpu_jit_kernels: u32,
    pub codegen_target_count: u32,
    pub attention_mask_count: u32,
    pub jit_tier_count: u32,
    pub host_supports_native_jit: u8,
    pub cuda_supports_graph_capture: u8,
    pub _pad0: [u8; 2],
    pub cpu_backend_name: [u8; 48],
    pub cuda_backend_name: [u8; 56],
}

const _: () = {
    assert!(core::mem::size_of::<SynopPassReport>() == 24);
    assert!(core::mem::size_of::<SynopGeneralFusionReport>() == 20);
    assert!(core::mem::size_of::<SynopSymBinding>() == 16);
    assert!(core::mem::size_of::<SynopSymBounds>() == 16);
    assert!(core::mem::size_of::<SynopGraphCompilerCatalog>() == 128);
};

// ============================================================================
// Opaque 8-Byte RAII Handles (10 handles)
// ============================================================================

/// Opaque 8-byte C handle owning a `synop_graph::IrGraph`.
pub struct SynopIrGraphHandle {
    pub(crate) inner: IrGraph,
}

/// Opaque 8-byte C handle owning a `synop_graph::GraphBuilder`.
pub struct SynopGraphBuilderHandle {
    pub(super) inner: Option<GraphBuilder>,
}

impl SynopGraphBuilderHandle {
    pub(super) fn builder_mut(&mut self) -> FfiResult<&mut GraphBuilder> {
        self.inner.as_mut().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "GraphBuilder already consumed by build()".to_string(),
            )
        })
    }
}

/// Opaque 8-byte C handle owning a compiled `synop_graph::GraphExecutor`.
pub struct SynopGraphExecutorHandle {
    pub(super) inner: GraphExecutor,
}

/// Opaque 8-byte C handle owning a dynamic `synop_graph::GraphTracer` and its traced value arena.
pub struct SynopGraphTracerHandle {
    pub(super) inner: Option<GraphTracer>,
    pub(super) traced: Vec<TracedTensor>,
}

impl SynopGraphTracerHandle {
    pub(super) fn tracer_mut(&mut self) -> FfiResult<&mut GraphTracer> {
        self.inner.as_mut().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "GraphTracer already finalized by finish()".to_string(),
            )
        })
    }

    pub(super) fn get_traced(&self, tid: u32, name: &str) -> FfiResult<TracedTensor> {
        self.traced.get(tid as usize).cloned().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("invalid traced tensor id {tid} for {name} (len={})", self.traced.len()),
            )
        })
    }

    pub(super) fn push_traced(&mut self, t: TracedTensor) -> u32 {
        let idx = self.traced.len() as u32;
        self.traced.push(t);
        idx
    }
}

/// Opaque 8-byte C handle owning a `synop_graph::MemoryPlan`.
pub struct SynopMemoryPlanHandle {
    pub(crate) inner: MemoryPlan,
}

/// Opaque 8-byte C handle owning a `synop_graph::PointsToAliasDb`.
pub struct SynopPointsToAliasDbHandle {
    pub(super) inner: PointsToAliasDb,
}

/// Opaque 8-byte C handle owning a `synop_graph::SymbolicGuardCache`.
pub struct SynopSymbolicGuardCacheHandle {
    pub(super) inner: SymbolicGuardCache,
}

/// Opaque 8-byte C handle owning a `synop_graph::TieredJitEngine`.
pub struct SynopTieredJitEngineHandle {
    pub(super) inner: TieredJitEngine,
}

/// Opaque 8-byte C handle owning a `synop_graph::SymEngine`.
pub struct SynopSymEngineHandle {
    pub(super) inner: SymEngine,
}

/// Opaque 8-byte C handle owning a `synop_graph::SymExpr`.
pub struct SynopSymExprHandle {
    pub(super) inner: SymExpr,
}
