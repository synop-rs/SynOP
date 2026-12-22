//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 1/2 Static SSA Graph IR, Passes,
//! Alias/Guard Analysis, SymEngine & Tiered JIT (`synop-graph`).
//!
//! Exports 100.0% of `synop-graph`'s Rust `pub use` surface (all 59 symbols) across the C99 / C++20
//! boundary behind `crate::firewall::ffi_guard`, `NonNull` / `CStr` pointer validation, fixed-size
//! POD structs, and 10 opaque 8-byte RAII handles:
//! - `SynopIrGraphHandle`, `SynopGraphBuilderHandle`, `SynopGraphExecutorHandle`,
//!   `SynopGraphTracerHandle`
//! - `SynopMemoryPlanHandle`, `SynopPointsToAliasDbHandle`, `SynopSymbolicGuardCacheHandle`
//! - `SynopTieredJitEngineHandle`, `SynopSymEngineHandle`, `SynopSymExprHandle`

mod types;
mod builder_ir;
mod exec_tracer;
mod analysis_jit;
mod sym_codegen_catalog;

pub use self::types::{
    SynopGeneralFusionReport, SynopGraphBuilderHandle, SynopGraphCompilerCatalog,
    SynopGraphExecutorHandle, SynopGraphTracerHandle, SynopIrGraphHandle, SynopMemoryPlanHandle,
    SynopPassReport, SynopPointsToAliasDbHandle, SynopSymBinding, SynopSymBounds,
    SynopSymEngineHandle, SynopSymExprHandle, SynopSymbolicGuardCacheHandle,
    SynopTieredJitEngineHandle,
};
pub use self::builder_ir::{
    synop_graph_builder_activation, synop_graph_builder_add, synop_graph_builder_build,
    synop_graph_builder_free, synop_graph_builder_input, synop_graph_builder_matmul,
    synop_graph_builder_mul, synop_graph_builder_new, synop_graph_builder_param,
    synop_graph_builder_rmsnorm, synop_graph_builder_scale, synop_graph_builder_set_outputs,
    synop_graph_builder_sub, synop_graph_builder_swiglu, synop_ir_graph_cse_pass,
    synop_ir_graph_dce_pass, synop_ir_graph_free, synop_ir_graph_fusion_pass,
    synop_ir_graph_general_fusion_pass, synop_ir_graph_live_compute_ops,
    synop_ir_graph_load_aot_bytes, synop_ir_graph_num_nodes, synop_ir_graph_num_values,
    synop_ir_graph_optimize, synop_ir_graph_save_aot_bytes,
    synop_ir_graph_verify_alias_hazard_free,
};
pub use self::exec_tracer::{
    synop_graph_executor_compile, synop_graph_executor_execute, synop_graph_executor_free,
    synop_graph_executor_jit_kernel_count, synop_graph_executor_live_kernel_count,
    synop_graph_executor_output_tensor, synop_graph_executor_read_output_f32,
    synop_graph_executor_set_input_f32, synop_graph_tracer_add, synop_graph_tracer_finish,
    synop_graph_tracer_free, synop_graph_tracer_gelu, synop_graph_tracer_input,
    synop_graph_tracer_matmul, synop_graph_tracer_mul, synop_graph_tracer_new,
    synop_graph_tracer_relu, synop_graph_tracer_scale, synop_graph_tracer_silu,
    synop_graph_tracer_sub, synop_graph_tracer_swiglu,
};
pub use self::analysis_jit::{
    synop_alias_db_analyze, synop_alias_db_free, synop_alias_db_hazard_count,
    synop_alias_db_verify_hazard_free, synop_guard_cache_free, synop_guard_cache_hits,
    synop_guard_cache_invalidate_precision_epoch, synop_guard_cache_is_empty,
    synop_guard_cache_len, synop_guard_cache_misses, synop_guard_cache_new, synop_memory_plan_free,
    synop_memory_plan_from_graph, synop_memory_plan_naive_bytes, synop_memory_plan_planned_bytes,
    synop_memory_plan_slot_count, synop_tiered_jit_artifact_count, synop_tiered_jit_call_count,
    synop_tiered_jit_free, synop_tiered_jit_new, synop_tiered_jit_run_f32,
};
pub use self::sym_codegen_catalog::{
    synop_graph_build_ce_backward, synop_graph_build_mse_backward, synop_graph_compiler_catalog,
    synop_graph_emit_x86_64_avx2_add_kernel, synop_graph_verify_spirv_binary,
    synop_sym_engine_add_ge_constraint, synop_sym_engine_bounds_of, synop_sym_engine_eval,
    synop_sym_engine_free, synop_sym_engine_new, synop_sym_engine_new_var, synop_sym_expr_add,
    synop_sym_expr_constant, synop_sym_expr_free, synop_sym_expr_mul,
};
