use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_dtype::{ScalarDType, StorageFormat};
use synop_opschema::{
    infer_core_op_meta as rust_infer_core_op_meta,
    CompileContext,
    CompileStance,
    ConcreteSymDimResolver,
    CoreOpTableView,
    DenormalMode,
    DeviceCapabilitiesSummary,
    DeviceHandle,
    DeviceId,
    DeviceKind,
    ExecutionContext,
    ExecutionMode,
    FeatureGateMask,
    LayoutContract,
    MetaInferenceContext,
    OpCode,
    OpDescriptor,
    SdpaBackendPref,
    SymDim,
    TensorMetaSpec,
    TensorShapeSpec,
    TOTAL_DEFINED_CORE_OPS,
};

use super::dtype::{parse_dtype, val_err};

#[napi(object)]
pub struct OpDescriptorInfo {
    pub opcode: u32,
    pub name: String,
    pub qualified_name: String,
    pub namespace: String,
    pub domain: String,
    pub arity_in: u32,
    pub arity_out: u32,
    pub flags: BigInt,
    pub adjoint_policy: String,
    pub args: Vec<String>,
    pub returns: Vec<String>,
    pub doc: String,
}

fn to_op_info(op: &OpDescriptor) -> OpDescriptorInfo {
    OpDescriptorInfo {
        opcode: op.opcode.raw(),
        name: op.name().to_string(),
        qualified_name: op.qualified_name().to_string(),
        namespace: op.cold.namespace.to_string(),
        domain: format!("{:?}", op.domain),
        arity_in: op.arity_in as u32,
        arity_out: op.arity_out as u32,
        flags: BigInt::from(op.flags.0),
        adjoint_policy: format!("{:?}", op.adjoint),
        args: op.cold.args.iter().map(|a| a.name().to_string()).collect(),
        returns: op.cold.returns.iter().map(|r| format!("{r:?}")).collect(),
        doc: op.cold.doc.to_string(),
    }
}

#[napi]
pub fn opschema_total_defined_core_ops() -> u32 {
    TOTAL_DEFINED_CORE_OPS as u32
}

#[napi]
pub fn opschema_list_ops() -> Vec<OpDescriptorInfo> {
    CoreOpTableView::pin_core_op_table()
        .ops
        .iter()
        .map(to_op_info)
        .collect()
}

#[napi]
pub fn opschema_get_op(opcode: u32) -> Result<OpDescriptorInfo> {
    let op = CoreOpTableView::pin_core_op_table()
        .get_by_opcode(OpCode(opcode))
        .map_err(val_err)?;
    Ok(to_op_info(op))
}

#[napi]
pub fn opschema_get_op_by_name(name: String) -> Result<OpDescriptorInfo> {
    for op in CoreOpTableView::pin_core_op_table().ops {
        if op.name() == name || op.qualified_name() == name {
            return Ok(to_op_info(op));
        }
    }
    Err(Error::from_reason(format!("unknown core op '{name}'")))
}

#[napi(object)]
pub struct OpNumericPolicyInfo {
    pub input_promote_rule: String,
    pub coord_and_aux_guard: String,
    pub low_prec_allow_mask: BigInt,
    pub fp32_coord_operand_mask: u32,
    pub fwd_accum_dtype: String,
    pub bwd_accum_dtype: String,
    pub min_reduce_dtype: String,
}

#[napi]
pub fn opschema_get_numeric_policy(opcode: u32) -> Result<OpNumericPolicyInfo> {
    let op = CoreOpTableView::pin_core_op_table()
        .get_by_opcode(OpCode(opcode))
        .map_err(val_err)?;
    let p = op.numeric_policy;
    Ok(OpNumericPolicyInfo {
        input_promote_rule: format!("{:?}", p.input_promote_rule),
        coord_and_aux_guard: format!("{:?}", p.coord_and_aux_guard),
        low_prec_allow_mask: BigInt::from(p.low_prec_allow_mask as u64),
        fp32_coord_operand_mask: p.fp32_coord_operand_mask as u32,
        fwd_accum_dtype: p.fwd_accum_dtype.canonical_name().to_string(),
        bwd_accum_dtype: p.bwd_accum_dtype.canonical_name().to_string(),
        min_reduce_dtype: p.min_reduce_dtype.canonical_name().to_string(),
    })
}

#[napi(object)]
pub struct InferredTensorMeta {
    pub dims: Vec<i64>,
    pub format: String,
}

#[napi]
pub fn opschema_infer_core_op_meta(
    opcode: u32,
    input_shapes: Vec<Vec<i64>>,
    input_dtypes: Vec<String>,
) -> Result<Vec<InferredTensorMeta>> {
    if input_shapes.len() != input_dtypes.len() {
        return Err(Error::from_reason(
            "input_shapes and input_dtypes must have equal length",
        ));
    }
    let desc = CoreOpTableView::pin_core_op_table()
        .get_by_opcode(OpCode(opcode))
        .map_err(val_err)?;
    let mut inputs = Vec::with_capacity(input_shapes.len());
    for (sh, dt_name) in input_shapes.iter().zip(input_dtypes.iter()) {
        let dt = parse_dtype(dt_name)?;
        let syms: Vec<SymDim> = sh
            .iter()
            .map(|&d| SymDim::concrete(d))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(val_err)?;
        let shape = TensorShapeSpec::from_slice(&syms).map_err(val_err)?;
        inputs.push(TensorMetaSpec::new(
            shape,
            StorageFormat::Dense(dt),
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
        let dims: Vec<i64> = (0..o.shape.rank as usize)
            .map(|i| o.shape.dims[i].as_concrete().unwrap_or(-1))
            .collect();
        res.push(InferredTensorMeta {
            dims,
            format: format!("{:?}", o.format),
        });
    }
    Ok(res)
}

#[napi(object)]
pub struct CompileContextCheck {
    pub stance: String,
    pub exec_mode: String,
    pub sdpa_pref: String,
    pub denormal_mode: String,
    pub allows_recompile: bool,
    pub is_lazy: bool,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn opschema_check_compile_context(
    stance: Option<String>,
    exec_mode: Option<String>,
    sdpa_pref: Option<String>,
    flush_denormals: Option<bool>,
    frame_count: Option<u32>,
    accum_count: Option<u32>,
) -> Result<CompileContextCheck> {
    let st = match stance.as_deref().unwrap_or("default").to_ascii_lowercase().as_str() {
        "default" | "release" => CompileStance::Default,
        "static_only" | "aot" => CompileStance::StaticOnly,
        "no_recompile" | "jit" => CompileStance::NoRecompile,
        "force_eager" | "eager" => CompileStance::ForceEager,
        other => return Err(Error::from_reason(format!("unknown CompileStance '{other}'"))),
    };
    let em = match exec_mode.as_deref().unwrap_or("eager").to_ascii_lowercase().as_str() {
        "lazy" => ExecutionMode::Lazy,
        "eager" => ExecutionMode::Eager,
        other => return Err(Error::from_reason(format!("unknown ExecutionMode '{other}'"))),
    };
    let sp = match sdpa_pref.as_deref().unwrap_or("auto").to_ascii_lowercase().as_str() {
        "auto" | "flash_auto" => SdpaBackendPref::FlashAuto,
        "flash" | "flash_only" => SdpaBackendPref::FlashOnly,
        "mem_efficient" => SdpaBackendPref::MemEfficient,
        "math" | "math_exact" => SdpaBackendPref::MathExact,
        "flex" | "flex_block_sparse" => SdpaBackendPref::FlexBlockSparse,
        other => return Err(Error::from_reason(format!("unknown SdpaBackendPref '{other}'"))),
    };
    let dm = if flush_denormals.unwrap_or(false) {
        DenormalMode::FlushToZero
    } else {
        DenormalMode::Preserve
    };
    let mut exec = ExecutionContext::DEFAULT;
    exec.sdpa_pref = sp;
    exec.denormal = dm;
    let caps = DeviceCapabilitiesSummary {
        owner: DeviceHandle::new(DeviceKind::CPU, DeviceId(0)),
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
    let _ = FeatureGateMask::EMPTY;
    let ctx = CompileContext {
        exec,
        active_probe_sig: 0,
        caps: &caps,
        eval_gen: 0,
        recompile_limits: (8, 64),
        mode: em,
        stance: st,
    };
    Ok(CompileContextCheck {
        stance: format!("{st:?}"),
        exec_mode: format!("{em:?}"),
        sdpa_pref: format!("{sp:?}"),
        denormal_mode: format!("{dm:?}"),
        allows_recompile: ctx.allows_recompile(
            frame_count.unwrap_or(0) as u16,
            accum_count.unwrap_or(0) as u16,
        ),
        is_lazy: ctx.is_lazy(),
    })
}

#[napi(object)]
pub struct OpDetailsInfo {
    pub name: String,
    pub qualified_name: String,
    pub domain: String,
    pub adjoint_policy: String,
    pub args: Vec<String>,
    pub returns: Vec<String>,
    pub doc: String,
}

#[napi]
pub fn opschema_get_op_details(opcode: u32) -> Result<OpDetailsInfo> {
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == opcode)
        .ok_or_else(|| Error::from_reason(format!("unknown OpCode {opcode}")))?;
    let adj: synop_opschema::AdjointPolicy = desc.adjoint;
    let dom: synop_opschema::OpDomainTag = desc.domain;
    let cold: &synop_opschema::OpColdMeta = desc.cold;
    let args: Vec<String> = cold
        .args
        .iter()
        .map(|a: &synop_opschema::ArgSpec| a.name().to_string())
        .collect();
    let returns: Vec<String> = cold
        .returns
        .iter()
        .map(|r: &synop_opschema::ReturnSpec| format!("{r:?}"))
        .collect();
    Ok(OpDetailsInfo {
        name: desc.name().to_string(),
        qualified_name: desc.qualified_name().to_string(),
        domain: format!("{dom:?}"),
        adjoint_policy: format!("{adj:?}"),
        args,
        returns,
        doc: cold.doc.to_string(),
    })
}

#[napi(object)]
pub struct OpSchemaSlotCatalog {
    pub schema_abi_version: u32,
    pub core_op_table_len: u32,
    pub core_op_slots_len: u32,
    pub active_slot_count: u32,
    pub path_id_bytes: u32,
    pub region_id_bytes: u32,
    pub sharding_spec_id_bytes: u32,
    pub sym_dim_id_bytes: u32,
    pub alias_group_id_bytes: u32,
}

/// Runtime catalog & compile-time type-coverage witness for all 43 `synop-opschema` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn opschema_slot_catalog() -> OpSchemaSlotCatalog {
    let table_len = synop_opschema::CORE_OP_TABLE.len();
    let slots: &[synop_opschema::CoreOpSlot] = synop_opschema::CORE_OP_SLOTS;
    let active_slots = slots.iter().filter(|s| s.0 != u16::MAX).count();
    let _witness: Option<(
        synop_opschema::AttrValueSpec<'static>,
        synop_opschema::FiveAxisNumericPolicy,
        synop_opschema::OpFlags,
        synop_opschema::OpSchemaError,
        synop_opschema::PrecisionPolicy,
        Box<dyn synop_opschema::SymDimResolver>,
    )> = None;
    #[allow(dead_code)]
    struct _OpMetaProbe<T: synop_opschema::OpMeta>(std::marker::PhantomData<T>);
    let _ = std::mem::size_of::<Option<_OpMetaProbe<synop_opschema::ops::reduce::ReduceMetaRule>>>();
    OpSchemaSlotCatalog {
        schema_abi_version: synop_opschema::SCHEMA_ABI_VERSION,
        core_op_table_len: table_len as u32,
        core_op_slots_len: slots.len() as u32,
        active_slot_count: active_slots as u32,
        path_id_bytes: std::mem::size_of::<synop_opschema::PathId>() as u32,
        region_id_bytes: std::mem::size_of::<synop_opschema::RegionId>() as u32,
        sharding_spec_id_bytes: std::mem::size_of::<synop_opschema::ShardingSpecId>() as u32,
        sym_dim_id_bytes: std::mem::size_of::<synop_opschema::SymDimId>() as u32,
        alias_group_id_bytes: std::mem::size_of::<synop_opschema::AliasGroupId>() as u32,
    }
}
