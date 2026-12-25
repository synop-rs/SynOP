"""`synop.graph` — Layer 1/2 Static SSA Graph IR, Passes (DCE/CSE/Fusion), SymEngine & JIT."""

from __future__ import annotations

from synop._core import graph as _graph

ValueId = _graph.ValueId
IrGraph = _graph.IrGraph
GraphBuilder = _graph.GraphBuilder
TracedTensor = _graph.TracedTensor
GraphTracer = _graph.GraphTracer
PassReport = _graph.PassReport
MemoryPlan = _graph.MemoryPlan
PointsToAliasDb = _graph.PointsToAliasDb
SymbolicGuardCache = _graph.SymbolicGuardCache
GraphExecutor = _graph.GraphExecutor
TieredJitEngine = _graph.TieredJitEngine
LoopedGraphRunner = _graph.LoopedGraphRunner
SymExpr = _graph.SymExpr
SymEngine = _graph.SymEngine
cse_pass = _graph.cse_pass
dce_pass = _graph.dce_pass
fusion_pass = _graph.fusion_pass
general_fusion_pass = _graph.general_fusion_pass
optimize_graph = _graph.optimize_graph
optimize_graph_general = _graph.optimize_graph_general
save_aot_container = _graph.save_aot_container
load_aot_container = _graph.load_aot_container
build_mse_backward_graph = _graph.build_mse_backward_graph
build_ce_backward_graph = _graph.build_ce_backward_graph
verify_spirv_binary = _graph.verify_spirv_binary
resolve_graph_dispatch = _graph.resolve_graph_dispatch
list_codegen_targets = _graph.list_codegen_targets
emit_x86_64_avx2_add_kernel = _graph.emit_x86_64_avx2_add_kernel
list_attention_mask_predicates = _graph.list_attention_mask_predicates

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
