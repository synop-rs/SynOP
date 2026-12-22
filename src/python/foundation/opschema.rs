//! Submodule `foundation::opschema` (split verbatim from `foundation.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::{ScalarDType, StorageFormat};
use synop_opschema::{
    AdjointPolicy,
    ArgSpec,
    CompileContext,
    CompileStance,
    ConcreteSymDimResolver,
    CoreOpTableView,
    DenormalMode,
    ExecutionContext,
    ExecutionMode,
    FeatureGateMask,
    FiveAxisNumericPolicy,
    LayoutContract,
    MetaInferenceContext,
    OpCode,
    OpColdMeta,
    OpDescriptor,
    OpDomainTag,
    OpFlags,
    ReturnSpec,
    SdpaBackendPref,
    SymDim,
    TensorMetaSpec,
    TensorShapeSpec,
    infer_core_op_meta as rust_infer_core_op_meta,
};

use super::{PyDType, val_err};

/// Live `.rodata` operator schema descriptor (`synop_opschema::OpDescriptor`).
#[pyclass(name = "OpDescriptor", frozen)]
#[derive(Debug, Clone, Copy)]
pub struct PyOpDescriptor {
    pub(super) inner: &'static OpDescriptor,
}

#[pymethods]
impl PyOpDescriptor {
    #[getter]
    fn opcode(&self) -> u32 {
        self.inner.opcode.raw()
    }
    #[getter]
    fn domain(&self) -> u16 {
        self.inner.domain.0
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    #[getter]
    fn qualified_name(&self) -> &'static str {
        self.inner.qualified_name()
    }
    #[getter]
    fn namespace(&self) -> &'static str {
        self.inner.cold.namespace
    }
    #[getter]
    fn doc(&self) -> &'static str {
        self.inner.cold.doc
    }
    #[getter]
    fn arity_in(&self) -> u8 {
        self.inner.arity_in
    }
    #[getter]
    fn arity_out(&self) -> u8 {
        self.inner.arity_out
    }
    #[getter]
    fn flags(&self) -> u64 {
        self.inner.flags.raw()
    }
    #[getter]
    fn requires_fp32_coords(&self) -> bool {
        self.inner.has_flag(OpFlags::FP32_COORD_REQUIRED)
    }

    fn has_flag(&self, flag_bits: u64) -> bool {
        (self.inner.flags.raw() & flag_bits) == flag_bits
    }

    fn __repr__(&self) -> String {
        format!(
            "OpDescriptor(opcode=0x{:04X}, name='{}', arity={}->{})",
            self.inner.opcode.raw(),
            self.inner.qualified_name(),
            self.inner.arity_in,
            self.inner.arity_out
        )
    }
}

#[pyfunction]
pub(super) fn list_ops() -> Vec<PyOpDescriptor> {
    let table = CoreOpTableView::pin_core_op_table();
    table.ops.iter().map(|op| PyOpDescriptor { inner: op }).collect()
}

#[pyfunction]
pub(super) fn get_op(opcode: u32) -> PyResult<PyOpDescriptor> {
    let table = CoreOpTableView::pin_core_op_table();
    let op = table.get_by_opcode(OpCode(opcode)).map_err(val_err)?;
    Ok(PyOpDescriptor { inner: op })
}

#[pyfunction]
pub(super) fn get_op_by_name(name: &str) -> PyResult<PyOpDescriptor> {
    let table = CoreOpTableView::pin_core_op_table();
    for op in table.ops {
        if op.name() == name || op.qualified_name() == name {
            return Ok(PyOpDescriptor { inner: op });
        }
    }
    Err(PyValueError::new_err(format!("unknown core op '{name}'")))
}

#[pyfunction]
pub(super) fn get_op_details<'py>(py: Python<'py>, op_code: u32) -> PyResult<Bound<'py, PyDict>> {
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == op_code)
        .ok_or_else(|| PyValueError::new_err(format!("unknown OpCode {op_code}")))?;
    let adj: AdjointPolicy = desc.adjoint;
    let dom: OpDomainTag = desc.domain;
    let cold: &OpColdMeta = desc.cold;
    let args: Vec<String> = cold
        .args
        .iter()
        .map(|a: &ArgSpec| a.name().to_string())
        .collect();
    let rets: Vec<String> = cold
        .returns
        .iter()
        .map(|r: &ReturnSpec| format!("{r:?}"))
        .collect();
    let d = PyDict::new(py);
    d.set_item("name", desc.name())?;
    d.set_item("qualified_name", desc.qualified_name())?;
    d.set_item("domain", format!("{dom:?}"))?;
    d.set_item("adjoint_policy", format!("{adj:?}"))?;
    d.set_item("args", args)?;
    d.set_item("returns", rets)?;
    d.set_item("doc", cold.doc)?;
    Ok(d)
}

#[pyclass(name = "CompileContext", frozen)]
#[derive(Clone, Copy)]
pub struct PyCompileContext {
    stance: CompileStance,
    pub(super) mode: ExecutionMode,
    sdpa_pref: SdpaBackendPref,
    denormal: DenormalMode,
    recompile_limits: (u16, u16),
}

#[pymethods]
impl PyCompileContext {
    #[new]
    #[pyo3(signature = (stance="default", exec_mode="eager", sdpa_pref="auto", flush_denormals=false))]
    fn new(
        stance: &str,
        exec_mode: &str,
        sdpa_pref: &str,
        flush_denormals: bool,
    ) -> PyResult<Self> {
        let st = match stance.to_ascii_lowercase().as_str() {
            "default" | "release" => CompileStance::Default,
            "static_only" | "aot" => CompileStance::StaticOnly,
            "no_recompile" | "jit" | "compile" => CompileStance::NoRecompile,
            "force_eager" | "eager" => CompileStance::ForceEager,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown CompileStance '{other}' (expected default/static_only/no_recompile/force_eager)"
                )))
            }
        };
        let em = match exec_mode.to_ascii_lowercase().as_str() {
            "lazy" => ExecutionMode::Lazy,
            "eager" => ExecutionMode::Eager,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ExecutionMode '{other}' (expected lazy/eager)"
                )))
            }
        };
        let sp = match sdpa_pref.to_ascii_lowercase().as_str() {
            "auto" | "flash_auto" => SdpaBackendPref::FlashAuto,
            "flash" | "flash_only" => SdpaBackendPref::FlashOnly,
            "mem_efficient" => SdpaBackendPref::MemEfficient,
            "math" | "math_exact" => SdpaBackendPref::MathExact,
            "flex" | "flex_block_sparse" => SdpaBackendPref::FlexBlockSparse,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown SdpaBackendPref '{other}' (expected auto/flash/mem_efficient/math/flex)"
                )))
            }
        };
        let dm = if flush_denormals {
            DenormalMode::FlushToZero
        } else {
            DenormalMode::Preserve
        };
        let _ = FeatureGateMask::EMPTY;
        Ok(Self {
            stance: st,
            mode: em,
            sdpa_pref: sp,
            denormal: dm,
            recompile_limits: (8, 64),
        })
    }

    fn allows_recompile(&self, frame_count: u16, accum_count: u16) -> bool {
        let mut exec = synop_opschema::ExecutionContext::DEFAULT;
        exec.sdpa_pref = self.sdpa_pref;
        exec.denormal = self.denormal;
        let caps = synop_opschema::DeviceCapabilitiesSummary {
            owner: synop_opschema::DeviceHandle::new(
                synop_opschema::DeviceKind::CPU,
                synop_opschema::DeviceId(0),
            ),
            arch_code: 0,
            arch_revision: 0,
            warp_size: 1,
            compute_unit_count: 1,
            shared_mem_per_block_bytes: 0,
            max_threads_per_block: 1,
            l2_cache_bytes: 0,
            vmm_granularity_bytes: 4096,
            total_memory_bytes: 0,
            peak_mem_bandwidth_gbps: 0,
            max_alignment_bytes: 64,
            cache_line_bytes: 64,
            native_dtypes_mask: 0,
            tensor_core_dtypes_mask: 0,
            quant_hw_mask: 0,
            compute_features: 0,
            memory_features: 0,
            collective_features: 0,
        };
        let ctx = CompileContext {
            exec,
            active_probe_sig: 0,
            caps: &caps,
            eval_gen: 0,
            recompile_limits: self.recompile_limits,
            mode: self.mode,
            stance: self.stance,
        };
        ctx.allows_recompile(frame_count, accum_count)
    }

    #[getter]
    fn stance(&self) -> String { format!("{:?}", self.stance) }
    #[getter]
    fn exec_mode(&self) -> String { format!("{:?}", self.mode) }
    #[getter]
    fn sdpa_pref(&self) -> String { format!("{:?}", self.sdpa_pref) }
    #[getter]
    fn denormal_mode(&self) -> String { format!("{:?}", self.denormal) }
}

#[pyfunction]
pub(super) fn infer_core_op_meta<'py>(
    py: Python<'py>,
    op_code: u32,
    input_shapes: Vec<Vec<i64>>,
    input_dtypes: Vec<PyRef<'_, PyDType>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if input_shapes.len() != input_dtypes.len() {
        return Err(PyValueError::new_err(
            "input_shapes and input_dtypes length mismatch",
        ));
    }
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == op_code)
        .ok_or_else(|| PyValueError::new_err(format!("unknown OpCode {op_code}")))?;
    let mut inputs = Vec::with_capacity(input_shapes.len());
    for (shp, dt) in input_shapes.iter().zip(input_dtypes.iter()) {
        let syms: Vec<SymDim> = shp
            .iter()
            .map(|&d| SymDim::concrete(d))
            .collect::<Result<Vec<_>, _>>()
            .map_err(val_err)?;
        let shape_spec = TensorShapeSpec::from_slice(&syms).map_err(val_err)?;
        inputs.push(TensorMetaSpec::new(
            shape_spec,
            StorageFormat::Dense(dt.inner),
            LayoutContract::Contiguous,
        ));
    }
    let mut resolver = ConcreteSymDimResolver::new();
    let empty_shape = TensorShapeSpec::from_concrete(&[]).map_err(val_err)?;
    let mut outputs = [TensorMetaSpec::new(
        empty_shape,
        StorageFormat::Dense(ScalarDType::F32),
        LayoutContract::Contiguous,
    ); 4];
    let mut mctx = MetaInferenceContext {
        opcode: desc.opcode,
        inputs: &inputs,
        attrs: &[],
        resolver: &mut resolver,
        exec: ExecutionContext::default(),
        outputs: &mut outputs,
        output_count: 0,
    };
    rust_infer_core_op_meta(&mut mctx).map_err(val_err)?;
    let n_out = mctx.output_count;
    let mut res = Vec::with_capacity(n_out);
    for o in &outputs[..n_out] {
        let d = PyDict::new(py);
        let dims: Vec<i64> = (0..o.shape.rank as usize)
            .map(|i| o.shape.dims[i].as_concrete().unwrap_or(-1))
            .collect();
        d.set_item("dims", dims)?;
        d.set_item("format", format!("{:?}", o.format))?;
        res.push(d);
    }
    Ok(res)
}

#[pyfunction]
pub(super) fn get_op_numeric_policy<'py>(py: Python<'py>, op_code: u32) -> PyResult<Bound<'py, PyDict>> {
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == op_code)
        .ok_or_else(|| PyValueError::new_err(format!("unknown OpCode {op_code}")))?;
    let p: &FiveAxisNumericPolicy = desc.numeric_policy;
    let d = PyDict::new(py);
    d.set_item("input_promote_rule", format!("{:?}", p.input_promote_rule))?;
    d.set_item("coord_and_aux_guard", format!("{:?}", p.coord_and_aux_guard))?;
    d.set_item("low_prec_allow_mask", p.low_prec_allow_mask)?;
    d.set_item("fp32_coord_operand_mask", p.fp32_coord_operand_mask)?;
    d.set_item("fwd_accum_dtype", p.fwd_accum_dtype.canonical_name())?;
    d.set_item("bwd_accum_dtype", p.bwd_accum_dtype.canonical_name())?;
    d.set_item("min_reduce_dtype", p.min_reduce_dtype.canonical_name())?;
    Ok(d)
}

/// Wave 8 Batch 8A: Inspect static `CORE_OP_TABLE`, `CORE_OP_SLOTS`, handle IDs & schema traits.
#[pyfunction]
pub(super) fn opschema_slot_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let table_len = synop_opschema::CORE_OP_TABLE.len();
    let slots: &[synop_opschema::CoreOpSlot] = synop_opschema::CORE_OP_SLOTS;
    let active_slots = slots.iter().filter(|s| s.0 != u16::MAX).count();
    let d = PyDict::new(py);
    d.set_item("core_op_table_len", table_len)?;
    d.set_item("core_op_slots_len", slots.len())?;
    d.set_item("active_slot_count", active_slots)?;
    d.set_item("path_id_bytes", std::mem::size_of::<synop_opschema::PathId>())?;
    d.set_item("region_id_bytes", std::mem::size_of::<synop_opschema::RegionId>())?;
    d.set_item("sharding_spec_id_bytes", std::mem::size_of::<synop_opschema::ShardingSpecId>())?;
    d.set_item("sym_dim_id_bytes", std::mem::size_of::<synop_opschema::SymDimId>())?;
    let _: Option<(
        synop_opschema::AttrValueSpec<'static>,
        synop_opschema::OpSchemaError,
        Box<dyn synop_opschema::SymDimResolver>,
    )> = None;
    struct _OpMetaProbe<T: synop_opschema::OpMeta>(std::marker::PhantomData<T>);
    let _ = std::mem::size_of::<Option<_OpMetaProbe<synop_opschema::ops::reduce::ReduceMetaRule>>>();
    Ok(d)
}
