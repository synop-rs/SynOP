"""`synop.graph` — Layer 1/2 Static SSA Graph IR, Passes (DCE/CSE/Fusion), SymEngine & JIT."""

from __future__ import annotations

from synop._core import graph as _g

ValueId = _g.ValueId
IrGraph = _g.IrGraph
GraphBuilder = _g.GraphBuilder
TracedTensor = _g.TracedTensor
GraphTracer = _g.GraphTracer
PassReport = _g.PassReport
MemoryPlan = _g.MemoryPlan
PointsToAliasDb = _g.PointsToAliasDb
SymbolicGuardCache = _g.SymbolicGuardCache
GraphExecutor = _g.GraphExecutor
TieredJitEngine = _g.TieredJitEngine
LoopedGraphRunner = _g.LoopedGraphRunner
SymExpr = _g.SymExpr
SymEngine = _g.SymEngine
cse_pass = _g.cse_pass
dce_pass = _g.dce_pass
fusion_pass = _g.fusion_pass
general_fusion_pass = _g.general_fusion_pass
optimize_graph = _g.optimize_graph
optimize_graph_general = _g.optimize_graph_general
save_aot_container = _g.save_aot_container
load_aot_container = _g.load_aot_container
build_mse_backward_graph = _g.build_mse_backward_graph
build_ce_backward_graph = _g.build_ce_backward_graph
verify_spirv_binary = _g.verify_spirv_binary
resolve_graph_dispatch = _g.resolve_graph_dispatch
list_codegen_targets = _g.list_codegen_targets
emit_x86_64_avx2_add_kernel = _g.emit_x86_64_avx2_add_kernel
list_attention_mask_predicates = _g.list_attention_mask_predicates

__all__ = [
    "ValueId",
    "IrGraph",
    "GraphBuilder",
    "TracedTensor",
    "GraphTracer",
    "PassReport",
    "MemoryPlan",
    "PointsToAliasDb",
    "SymbolicGuardCache",
    "GraphExecutor",
    "TieredJitEngine",
    "LoopedGraphRunner",
    "SymExpr",
    "SymEngine",
    "cse_pass",
    "dce_pass",
    "fusion_pass",
    "general_fusion_pass",
    "optimize_graph",
    "optimize_graph_general",
    "save_aot_container",
    "load_aot_container",
    "build_mse_backward_graph",
    "build_ce_backward_graph",
    "verify_spirv_binary",
    "resolve_graph_dispatch",
    "list_codegen_targets",
    "emit_x86_64_avx2_add_kernel",
    "list_attention_mask_predicates",
]
