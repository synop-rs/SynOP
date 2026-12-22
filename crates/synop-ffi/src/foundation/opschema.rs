use core::ffi::c_char;
use core::ptr::NonNull;

use synop_dtype::{
    ScalarDType, StorageFormat,
};
use synop_opschema::{
    CompileContext, CompileStance, ConcreteSymDimResolver, CoreOpTableView, DenormalMode,
    DeviceCapabilitiesSummary, DeviceHandle, DeviceId, DeviceKind, ExecutionContext, ExecutionMode,
    FeatureGateMask, LayoutContract, MetaInferenceContext, OpCode, OpDescriptor, SdpaBackendPref,
    SymDim, TOTAL_DEFINED_CORE_OPS, TensorMetaSpec, TensorShapeSpec,
    infer_core_op_meta as rust_infer_core_op_meta,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null_mut, require_slice,
    require_slice_mut,
};

use super::types::{
    SynopCompileContextCheck, SynopInferredTensorMeta, SynopOpDescriptorInfo, SynopOpDetailsInfo,
    SynopOpNumericPolicyInfo, SynopOpSchemaSlotCatalog, copy_str_to_fixed, optional_cstr,
    parse_dtype, require_cstr, val_err,
};

// ============================================================================
// Foundation #2 Exports: `synop-opschema`
// ============================================================================

fn to_op_descriptor_info(op: &OpDescriptor) -> SynopOpDescriptorInfo {
    let dom = format!("{:?}", op.domain);
    let adj = format!("{:?}", op.adjoint);
    SynopOpDescriptorInfo {
        opcode: op.opcode.raw(),
        arity_in: op.arity_in as u32,
        arity_out: op.arity_out as u32,
        arg_count: op.cold.args.len() as u32,
        return_count: op.cold.returns.len() as u32,
        _pad: 0,
        flags: op.flags.0,
        name: copy_str_to_fixed(op.name()),
        qualified_name: copy_str_to_fixed(op.qualified_name()),
        op_namespace: copy_str_to_fixed(op.cold.namespace),
        domain: copy_str_to_fixed(&dom),
        adjoint_policy: copy_str_to_fixed(&adj),
        doc: copy_str_to_fixed(op.cold.doc),
    }
}

/// Returns `synop_opschema::TOTAL_DEFINED_CORE_OPS`.
#[no_mangle]
pub extern "C" fn synop_opschema_total_defined_core_ops() -> u32 {
    TOTAL_DEFINED_CORE_OPS as u32
}

/// Returns the number of entries in the pinned core operator table.
#[no_mangle]
pub extern "C" fn synop_opschema_list_count() -> usize {
    CoreOpTableView::pin_core_op_table().ops.len()
}

/// Populates `SynopOpDescriptorInfo` for entry `idx` of the pinned core operator table.
#[no_mangle]
pub extern "C" fn synop_opschema_get_at(
    idx: usize,
    out: *mut SynopOpDescriptorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let ops = CoreOpTableView::pin_core_op_table().ops;
        let op = ops.get(idx).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("op index {idx} out of range (len={})", ops.len()),
            )
        })?;
        *out_ref = to_op_descriptor_info(op);
        Ok(())
    })
}

/// Populates `SynopOpDescriptorInfo` for a core operator looked up by `OpCode`.
#[no_mangle]
pub extern "C" fn synop_opschema_get_op(
    opcode: u32,
    out: *mut SynopOpDescriptorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let op = CoreOpTableView::pin_core_op_table()
            .get_by_opcode(OpCode(opcode))
            .map_err(val_err)?;
        *out_ref = to_op_descriptor_info(op);
        Ok(())
    })
}

/// Populates `SynopOpDescriptorInfo` for a core operator looked up by short or qualified name.
#[no_mangle]
pub extern "C" fn synop_opschema_get_op_by_name(
    name: *const c_char,
    out: *mut SynopOpDescriptorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let op_name = require_cstr(name, "name")?;
        let out_ref = require_non_null_mut(out, "out")?;
        for op in CoreOpTableView::pin_core_op_table().ops {
            if op.name() == op_name || op.qualified_name() == op_name {
                *out_ref = to_op_descriptor_info(op);
                return Ok(());
            }
        }
        Err((SYNOP_ERR_INVALID_ARG, format!("unknown core op '{op_name}'")))
    })
}

/// Populates `SynopOpNumericPolicyInfo` for a core operator looked up by `OpCode`.
#[no_mangle]
pub extern "C" fn synop_opschema_get_numeric_policy(
    opcode: u32,
    out: *mut SynopOpNumericPolicyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let op = CoreOpTableView::pin_core_op_table()
            .get_by_opcode(OpCode(opcode))
            .map_err(val_err)?;
        let p = op.numeric_policy;
        let promote = format!("{:?}", p.input_promote_rule);
        let guard = format!("{:?}", p.coord_and_aux_guard);
        *out_ref = SynopOpNumericPolicyInfo {
            low_prec_allow_mask: p.low_prec_allow_mask as u64,
            fp32_coord_operand_mask: p.fp32_coord_operand_mask as u32,
            _pad: 0,
            input_promote_rule: copy_str_to_fixed(&promote),
            coord_and_aux_guard: copy_str_to_fixed(&guard),
            fwd_accum_dtype: copy_str_to_fixed(p.fwd_accum_dtype.canonical_name()),
            bwd_accum_dtype: copy_str_to_fixed(p.bwd_accum_dtype.canonical_name()),
            min_reduce_dtype: copy_str_to_fixed(p.min_reduce_dtype.canonical_name()),
        };
        Ok(())
    })
}

/// Populates `SynopOpDetailsInfo` for a core operator looked up by `OpCode`.
#[no_mangle]
pub extern "C" fn synop_opschema_get_op_details(
    opcode: u32,
    out: *mut SynopOpDetailsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let table = CoreOpTableView::pin_core_op_table();
        let desc = table
            .ops
            .iter()
            .find(|op| op.opcode.raw() == opcode)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("unknown OpCode {opcode}")))?;
        let adj: synop_opschema::AdjointPolicy = desc.adjoint;
        let dom: synop_opschema::OpDomainTag = desc.domain;
        let cold: &synop_opschema::OpColdMeta = desc.cold;
        let args_joined = cold
            .args
            .iter()
            .map(|a: &synop_opschema::ArgSpec| a.name())
            .collect::<Vec<_>>()
            .join(", ");
        let rets_joined = cold
            .returns
            .iter()
            .map(|r: &synop_opschema::ReturnSpec| format!("{r:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let dom_str = format!("{dom:?}");
        let adj_str = format!("{adj:?}");
        *out_ref = SynopOpDetailsInfo {
            opcode: desc.opcode.raw(),
            arg_count: cold.args.len() as u32,
            return_count: cold.returns.len() as u32,
            _pad: 0,
            name: copy_str_to_fixed(desc.name()),
            qualified_name: copy_str_to_fixed(desc.qualified_name()),
            domain: copy_str_to_fixed(&dom_str),
            adjoint_policy: copy_str_to_fixed(&adj_str),
            args_summary: copy_str_to_fixed(&args_joined),
            returns_summary: copy_str_to_fixed(&rets_joined),
            doc: copy_str_to_fixed(cold.doc),
        };
        Ok(())
    })
}

/// Runs stack-backed `synop_opschema::infer_core_op_meta` for `opcode` on flattened input shapes & dtypes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_opschema_infer_core_op_meta(
    opcode: u32,
    input_count: usize,
    input_ranks: *const usize,
    input_dims_flat: *const i64,
    input_dims_total: usize,
    input_dtypes: *const *const c_char,
    out_metas: *mut SynopInferredTensorMeta,
    out_cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let desc = CoreOpTableView::pin_core_op_table()
            .get_by_opcode(OpCode(opcode))
            .map_err(val_err)?;
        let ranks = require_slice(input_ranks, input_count, "input_ranks")?;
        let dims_flat = require_slice(input_dims_flat, input_dims_total, "input_dims_flat")?;
        let dtype_ptrs = require_slice(input_dtypes, input_count, "input_dtypes")?;

        let mut inputs = Vec::with_capacity(input_count);
        let mut cursor = 0usize;
        for (idx, (&rank, &dt_ptr)) in ranks.iter().zip(dtype_ptrs.iter()).enumerate() {
            let end = cursor.checked_add(rank).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "input_ranks sum overflow".to_string(),
                )
            })?;
            if end > dims_flat.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "input_dims_flat length {} too small for input {idx} (need {end})",
                        dims_flat.len()
                    ),
                ));
            }
            let dt_name = require_cstr(dt_ptr, "input_dtypes[i]")?;
            let dt = parse_dtype(dt_name)?;
            let syms: Vec<SymDim> = dims_flat[cursor..end]
                .iter()
                .map(|&d| SymDim::concrete(d))
                .collect::<Result<Vec<_>, _>>()
                .map_err(val_err)?;
            let shape = TensorShapeSpec::from_slice(&syms).map_err(val_err)?;
            inputs.push(TensorMetaSpec::new(
                shape,
                StorageFormat::Dense(dt),
                LayoutContract::Contiguous,
            ));
            cursor = end;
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
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = n_out;
            }
        }
        if out_cap < n_out {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_metas capacity {out_cap} < inferred output count {n_out}"),
            ));
        }
        let dst = require_slice_mut(out_metas, n_out, "out_metas")?;
        for (o, slot) in outputs[..n_out].iter().zip(dst.iter_mut()) {
            let mut dims = [0i64; 8];
            let r = (o.shape.rank as usize).min(8);
            for (i, d_slot) in dims.iter_mut().take(r).enumerate() {
                *d_slot = o.shape.dims[i].as_concrete().unwrap_or(-1);
            }
            let fmt = format!("{:?}", o.format);
            *slot = SynopInferredTensorMeta {
                dims,
                rank: r as u32,
                _pad: 0,
                format: copy_str_to_fixed(&fmt),
            };
        }
        Ok(())
    })
}

/// Evaluates `CompileContext` recompilation & execution stance checks.
#[no_mangle]
pub extern "C" fn synop_opschema_check_compile_context(
    stance: *const c_char,
    exec_mode: *const c_char,
    sdpa_pref: *const c_char,
    flush_denormals: bool,
    frame_count: u32,
    accum_count: u32,
    out: *mut SynopCompileContextCheck,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let st_opt = optional_cstr(stance, "stance")?;
        let em_opt = optional_cstr(exec_mode, "exec_mode")?;
        let sp_opt = optional_cstr(sdpa_pref, "sdpa_pref")?;

        let st = match st_opt.unwrap_or("default").to_ascii_lowercase().as_str() {
            "default" | "release" => CompileStance::Default,
            "static_only" | "aot" => CompileStance::StaticOnly,
            "no_recompile" | "jit" => CompileStance::NoRecompile,
            "force_eager" | "eager" => CompileStance::ForceEager,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown CompileStance '{other}'"),
                ));
            }
        };
        let em = match em_opt.unwrap_or("eager").to_ascii_lowercase().as_str() {
            "lazy" => ExecutionMode::Lazy,
            "eager" => ExecutionMode::Eager,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown ExecutionMode '{other}'"),
                ));
            }
        };
        let sp = match sp_opt.unwrap_or("auto").to_ascii_lowercase().as_str() {
            "auto" | "flash_auto" => SdpaBackendPref::FlashAuto,
            "flash" | "flash_only" => SdpaBackendPref::FlashOnly,
            "mem_efficient" => SdpaBackendPref::MemEfficient,
            "math" | "math_exact" => SdpaBackendPref::MathExact,
            "flex" | "flex_block_sparse" => SdpaBackendPref::FlexBlockSparse,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown SdpaBackendPref '{other}'"),
                ));
            }
        };
        let dm = if flush_denormals {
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

        let st_str = format!("{st:?}");
        let em_str = format!("{em:?}");
        let sp_str = format!("{sp:?}");
        let dm_str = format!("{dm:?}");
        *out_ref = SynopCompileContextCheck {
            stance: copy_str_to_fixed(&st_str),
            exec_mode: copy_str_to_fixed(&em_str),
            sdpa_pref: copy_str_to_fixed(&sp_str),
            denormal_mode: copy_str_to_fixed(&dm_str),
            allows_recompile: u8::from(ctx.allows_recompile(frame_count as u16, accum_count as u16)),
            is_lazy: u8::from(ctx.is_lazy()),
            _pad: [0u8; 2],
        };
        Ok(())
    })
}

/// Runtime catalog & compile-time type-coverage witness anchoring ALL 42 `synop-opschema` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_opschema_slot_catalog(out: *mut SynopOpSchemaSlotCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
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
        struct _OpMetaProbe<T: synop_opschema::OpMeta>(core::marker::PhantomData<T>);
        let _ = core::mem::size_of::<Option<_OpMetaProbe<synop_opschema::ops::reduce::ReduceMetaRule>>>();
        *out_ref = SynopOpSchemaSlotCatalog {
            schema_abi_version: synop_opschema::SCHEMA_ABI_VERSION,
            core_op_table_len: table_len as u32,
            core_op_slots_len: slots.len() as u32,
            active_slot_count: active_slots as u32,
            path_id_bytes: core::mem::size_of::<synop_opschema::PathId>() as u32,
            region_id_bytes: core::mem::size_of::<synop_opschema::RegionId>() as u32,
            sharding_spec_id_bytes: core::mem::size_of::<synop_opschema::ShardingSpecId>() as u32,
            sym_dim_id_bytes: core::mem::size_of::<synop_opschema::SymDimId>() as u32,
            alias_group_id_bytes: core::mem::size_of::<synop_opschema::AliasGroupId>() as u32,
        };
        Ok(())
    })
}
