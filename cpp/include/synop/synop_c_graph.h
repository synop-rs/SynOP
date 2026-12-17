/* Pure ISO C99 ABI subheader for SynOP Layer 1/2 Static SSA Graph IR, Passes,
 * Alias/Guard Analysis, SymEngine & Tiered JIT (`synop-graph`, 59/59 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `synop_abi.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_GRAPH_H_
#define SYNOP_C_GRAPH_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop/synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopIrGraphHandle SynopIrGraphHandle;
typedef struct SynopGraphBuilderHandle SynopGraphBuilderHandle;
typedef struct SynopGraphExecutorHandle SynopGraphExecutorHandle;
typedef struct SynopGraphTracerHandle SynopGraphTracerHandle;
typedef struct SynopMemoryPlanHandle SynopMemoryPlanHandle;
typedef struct SynopPointsToAliasDbHandle SynopPointsToAliasDbHandle;
typedef struct SynopSymbolicGuardCacheHandle SynopSymbolicGuardCacheHandle;
typedef struct SynopTieredJitEngineHandle SynopTieredJitEngineHandle;
typedef struct SynopSymEngineHandle SynopSymEngineHandle;
typedef struct SynopSymExprHandle SynopSymExprHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/graph.rs` `#[repr(C)]` exact byte sizes. */

typedef struct SynopPassReport {
    uint32_t orig_live_ops;
    uint32_t dce_removed;
    uint32_t cse_deduped;
    uint32_t fused_add_rmsnorm;
    uint32_t fused_bias_act;
    uint32_t opt_live_ops;
} SynopPassReport;
SYNOP_STATIC_ASSERT(sizeof(SynopPassReport) == 24, "SynopPassReport size");

typedef struct SynopGeneralFusionReport {
    uint32_t regions_created;
    uint32_t nodes_absorbed;
    uint32_t elementwise_regions;
    uint32_t rmsnorm_fused_regions;
    uint32_t fma_rewrites;
} SynopGeneralFusionReport;
SYNOP_STATIC_ASSERT(sizeof(SynopGeneralFusionReport) == 20, "SynopGeneralFusionReport size");

typedef struct SynopSymBinding {
    uint32_t var_id;
    uint32_t _pad0;
    int64_t value;
} SynopSymBinding;
SYNOP_STATIC_ASSERT(sizeof(SynopSymBinding) == 16, "SynopSymBinding size");

typedef struct SynopSymBounds {
    int64_t min_val;
    int64_t max_val;
} SynopSymBounds;
SYNOP_STATIC_ASSERT(sizeof(SynopSymBounds) == 16, "SynopSymBounds size");

typedef struct SynopGraphCompilerCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t cached_cpu_jit_kernels;
    uint32_t codegen_target_count;
    uint32_t attention_mask_count;
    uint32_t jit_tier_count;
    uint8_t host_supports_native_jit;
    uint8_t cuda_supports_graph_capture;
    uint8_t _pad0[2];
    char cpu_backend_name[48];
    char cuda_backend_name[56];
} SynopGraphCompilerCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopGraphCompilerCatalog) == 128, "SynopGraphCompilerCatalog size");

/* 1. GraphBuilder */
SynopStatus synop_graph_builder_new(SynopGraphBuilderHandle** out_handle);
void synop_graph_builder_free(SynopGraphBuilderHandle* handle);
SynopStatus synop_graph_builder_input(
    SynopGraphBuilderHandle* handle,
    const int64_t* dims,
    size_t rank,
    const char* dtype_cstr,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_param(
    SynopGraphBuilderHandle* handle,
    const char* name_cstr,
    const SynopTensorHandle* tensor,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_add(
    SynopGraphBuilderHandle* handle,
    uint32_t a,
    uint32_t b,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_sub(
    SynopGraphBuilderHandle* handle,
    uint32_t a,
    uint32_t b,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_mul(
    SynopGraphBuilderHandle* handle,
    uint32_t a,
    uint32_t b,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_scale(
    SynopGraphBuilderHandle* handle,
    uint32_t x,
    float factor,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_matmul(
    SynopGraphBuilderHandle* handle,
    uint32_t a,
    uint32_t b,
    bool transpose_b,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_activation(
    SynopGraphBuilderHandle* handle,
    uint32_t x,
    const char* kind_cstr,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_rmsnorm(
    SynopGraphBuilderHandle* handle,
    uint32_t x,
    uint32_t weight,
    float eps,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_swiglu(
    SynopGraphBuilderHandle* handle,
    uint32_t gate,
    uint32_t up,
    uint32_t* out_val
);
SynopStatus synop_graph_builder_set_outputs(
    SynopGraphBuilderHandle* handle,
    const uint32_t* outputs,
    size_t count
);
SynopStatus synop_graph_builder_build(
    SynopGraphBuilderHandle* handle,
    SynopIrGraphHandle** out_graph
);

/* 2. IrGraph Introspection, Compiler Passes & AOT Container */
void synop_ir_graph_free(SynopIrGraphHandle* handle);
SynopStatus synop_ir_graph_num_nodes(
    const SynopIrGraphHandle* handle,
    uint32_t* out_nodes
);
SynopStatus synop_ir_graph_num_values(
    const SynopIrGraphHandle* handle,
    uint32_t* out_values
);
SynopStatus synop_ir_graph_live_compute_ops(
    const SynopIrGraphHandle* handle,
    uint32_t* out_ops
);
SynopStatus synop_ir_graph_verify_alias_hazard_free(
    const SynopIrGraphHandle* handle,
    bool* out_ok
);
SynopStatus synop_ir_graph_optimize(
    SynopIrGraphHandle* handle,
    SynopPassReport* out_report
);
SynopStatus synop_ir_graph_cse_pass(
    SynopIrGraphHandle* handle,
    uint32_t* out_deduped
);
SynopStatus synop_ir_graph_dce_pass(
    SynopIrGraphHandle* handle,
    uint32_t* out_removed
);
SynopStatus synop_ir_graph_fusion_pass(
    SynopIrGraphHandle* handle,
    uint32_t* out_fused_add_rmsnorm,
    uint32_t* out_fused_bias_act
);
SynopStatus synop_ir_graph_general_fusion_pass(
    SynopIrGraphHandle* handle,
    SynopGeneralFusionReport* out_report
);
SynopStatus synop_ir_graph_save_aot_bytes(
    const SynopIrGraphHandle* handle,
    uint8_t* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_ir_graph_load_aot_bytes(
    const uint8_t* raw,
    size_t len,
    SynopIrGraphHandle** out_graph
);

/* 3. GraphExecutor */
SynopStatus synop_graph_executor_compile(
    const SynopIrGraphHandle* graph,
    bool optimize,
    bool jit,
    SynopGraphExecutorHandle** out_handle
);
void synop_graph_executor_free(SynopGraphExecutorHandle* handle);
SynopStatus synop_graph_executor_live_kernel_count(
    const SynopGraphExecutorHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_graph_executor_jit_kernel_count(
    const SynopGraphExecutorHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_graph_executor_set_input_f32(
    const SynopGraphExecutorHandle* handle,
    uint32_t slot,
    const float* data,
    size_t len
);
SynopStatus synop_graph_executor_execute(const SynopGraphExecutorHandle* handle);
SynopStatus synop_graph_executor_read_output_f32(
    const SynopGraphExecutorHandle* handle,
    uint32_t out_idx,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_graph_executor_output_tensor(
    const SynopGraphExecutorHandle* handle,
    uint32_t out_idx,
    SynopTensorHandle** out_tensor
);

/* 4. Dynamic GraphTracer */
SynopStatus synop_graph_tracer_new(SynopGraphTracerHandle** out_handle);
void synop_graph_tracer_free(SynopGraphTracerHandle* handle);
SynopStatus synop_graph_tracer_input(
    SynopGraphTracerHandle* handle,
    const int64_t* dims,
    size_t rank,
    const char* dtype_cstr,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_add(
    SynopGraphTracerHandle* handle,
    uint32_t a,
    uint32_t b,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_sub(
    SynopGraphTracerHandle* handle,
    uint32_t a,
    uint32_t b,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_mul(
    SynopGraphTracerHandle* handle,
    uint32_t a,
    uint32_t b,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_scale(
    SynopGraphTracerHandle* handle,
    uint32_t x,
    float factor,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_relu(
    SynopGraphTracerHandle* handle,
    uint32_t x,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_gelu(
    SynopGraphTracerHandle* handle,
    uint32_t x,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_silu(
    SynopGraphTracerHandle* handle,
    uint32_t x,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_matmul(
    SynopGraphTracerHandle* handle,
    uint32_t a,
    uint32_t b,
    bool transpose_b,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_swiglu(
    SynopGraphTracerHandle* handle,
    uint32_t gate,
    uint32_t up,
    uint32_t* out_tid
);
SynopStatus synop_graph_tracer_finish(
    SynopGraphTracerHandle* handle,
    const uint32_t* outputs,
    size_t count,
    SynopIrGraphHandle** out_graph
);

/* 5. Static Liveness MemoryPlan */
SynopStatus synop_memory_plan_from_graph(
    const SynopIrGraphHandle* graph,
    SynopMemoryPlanHandle** out_handle
);
void synop_memory_plan_free(SynopMemoryPlanHandle* handle);
SynopStatus synop_memory_plan_slot_count(
    const SynopMemoryPlanHandle* handle,
    uint32_t* out_slots
);
SynopStatus synop_memory_plan_naive_bytes(
    const SynopMemoryPlanHandle* handle,
    uint64_t* out_bytes
);
SynopStatus synop_memory_plan_planned_bytes(
    const SynopMemoryPlanHandle* handle,
    uint64_t* out_bytes
);

/* 6. PointsToAliasDb */
SynopStatus synop_alias_db_analyze(
    const SynopIrGraphHandle* graph,
    const SynopMemoryPlanHandle* plan,
    SynopPointsToAliasDbHandle** out_handle
);
void synop_alias_db_free(SynopPointsToAliasDbHandle* handle);
SynopStatus synop_alias_db_verify_hazard_free(
    const SynopPointsToAliasDbHandle* handle,
    bool* out_ok
);
SynopStatus synop_alias_db_hazard_count(
    const SynopPointsToAliasDbHandle* handle,
    uint32_t* out_count
);

/* 7. 7-Layer SymbolicGuardCache */
SynopStatus synop_guard_cache_new(SynopSymbolicGuardCacheHandle** out_handle);
void synop_guard_cache_free(SynopSymbolicGuardCacheHandle* handle);
SynopStatus synop_guard_cache_hits(
    const SynopSymbolicGuardCacheHandle* handle,
    uint64_t* out_hits
);
SynopStatus synop_guard_cache_misses(
    const SynopSymbolicGuardCacheHandle* handle,
    uint64_t* out_misses
);
SynopStatus synop_guard_cache_len(
    const SynopSymbolicGuardCacheHandle* handle,
    uint32_t* out_len
);
SynopStatus synop_guard_cache_is_empty(
    const SynopSymbolicGuardCacheHandle* handle,
    bool* out_empty
);
SynopStatus synop_guard_cache_invalidate_precision_epoch(
    const SynopSymbolicGuardCacheHandle* handle,
    uint64_t old_epoch,
    uint32_t* out_evicted
);

/* 8. 4-Tier Adaptive TieredJitEngine */
SynopStatus synop_tiered_jit_new(
    const SynopIrGraphHandle* graph,
    uint64_t tier1_threshold,
    uint64_t tier2_threshold,
    SynopTieredJitEngineHandle** out_handle
);
void synop_tiered_jit_free(SynopTieredJitEngineHandle* handle);
SynopStatus synop_tiered_jit_call_count(
    const SynopTieredJitEngineHandle* handle,
    uint64_t* out_count
);
SynopStatus synop_tiered_jit_artifact_count(
    const SynopTieredJitEngineHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_tiered_jit_run_f32(
    SynopTieredJitEngineHandle* handle,
    const float* const* inputs,
    const size_t* input_lens,
    size_t num_inputs,
    float* out_buf,
    size_t out_cap,
    size_t* out_len
);

/* 9. Symbolic Shape Engine (SymEngine & SymExpr) */
SynopStatus synop_sym_engine_new(SynopSymEngineHandle** out_handle);
void synop_sym_engine_free(SynopSymEngineHandle* handle);
SynopStatus synop_sym_engine_new_var(
    SynopSymEngineHandle* handle,
    const char* name_cstr,
    int64_t min_val,
    int64_t max_val,
    uint32_t* out_var_id,
    SynopSymExprHandle** out_expr
);
SynopStatus synop_sym_engine_add_ge_constraint(
    SynopSymEngineHandle* handle,
    const SynopSymExprHandle* expr,
    int64_t lb
);
SynopStatus synop_sym_engine_bounds_of(
    const SynopSymEngineHandle* handle,
    const SynopSymExprHandle* expr,
    SynopSymBounds* out_bounds
);
SynopStatus synop_sym_engine_eval(
    const SynopSymEngineHandle* handle,
    const SynopSymExprHandle* expr,
    const SynopSymBinding* bindings,
    size_t num_bindings,
    int64_t* out_val
);
SynopStatus synop_sym_expr_constant(
    int64_t value,
    SynopSymExprHandle** out_handle
);
SynopStatus synop_sym_expr_add(
    const SynopSymExprHandle* a,
    const SynopSymExprHandle* b,
    SynopSymExprHandle** out_handle
);
SynopStatus synop_sym_expr_mul(
    const SynopSymExprHandle* a,
    const SynopSymExprHandle* b,
    SynopSymExprHandle** out_handle
);
void synop_sym_expr_free(SynopSymExprHandle* handle);

/* 10. Static Reverse-Mode Autodiff, Native AVX2 Codegen, SPIR-V & 59-Symbol Catalog */
SynopStatus synop_graph_build_mse_backward(
    const SynopIrGraphHandle* graph,
    uint32_t pred_val,
    uint32_t target_val,
    bool enable_checkpointing,
    SynopIrGraphHandle** out_grad_graph
);
SynopStatus synop_graph_build_ce_backward(
    const SynopIrGraphHandle* graph,
    uint32_t logits_val,
    uint32_t targets_val,
    bool enable_checkpointing,
    SynopIrGraphHandle** out_grad_graph
);
SynopStatus synop_graph_emit_x86_64_avx2_add_kernel(
    uint32_t total_elems,
    uint8_t* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_graph_verify_spirv_binary(
    const uint8_t* bytes,
    size_t len,
    uint32_t* out_word_count
);
SynopStatus synop_graph_compiler_catalog(SynopGraphCompilerCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_GRAPH_H_ */
