using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 1/2: `synop-graph` POD Structs (exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 24-byte C99 POD matching SynopPassReport (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopPassReportNative
    {
        public uint OrigLiveOps;
        public uint DceRemoved;
        public uint CseDeduped;
        public uint FusedAddRmsnorm;
        public uint FusedBiasAct;
        public uint OptLiveOps;
    }

    /// <summary>Exact 20-byte C99 POD matching SynopGeneralFusionReport (SYNOP_STATIC_ASSERT == 20).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopGeneralFusionReportNative
    {
        public uint RegionsCreated;
        public uint NodesAbsorbed;
        public uint ElementwiseRegions;
        public uint RmsnormFusedRegions;
        public uint FmaRewrites;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopSymBinding (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopSymBindingNative
    {
        public uint VarId;
        public uint Pad0;
        public long Value;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopSymBounds (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopSymBoundsNative
    {
        public long MinVal;
        public long MaxVal;
    }

    /// <summary>Exact 128-byte C99 POD matching SynopGraphCompilerCatalog (SYNOP_STATIC_ASSERT == 128).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopGraphCompilerCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint CachedCpuJitKernels;
        public uint CodegenTargetCount;
        public uint AttentionMaskCount;
        public uint JitTierCount;
        public byte HostSupportsNativeJit;
        public byte CudaSupportsGraphCapture;
        public fixed byte Pad0[2];
        public fixed byte CpuBackendName[48];
        public fixed byte CudaBackendName[56];
    }

    /// <summary>
    /// Stage 2 Layer 1/2 P/Invoke declarations over Pure C99 `synop_c_graph.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-graph` (83 C99 functions, 10 opaque handles, 5 POD structs) with strictly
    /// blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsGraph
    {
        static NativeMethodsGraph()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. GraphBuilder (14 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_graph_builder_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_input(
            IntPtr handle,
            long* dims,
            nuint rank,
            byte* dtypeCstr,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_param(
            IntPtr handle,
            byte* nameCstr,
            IntPtr tensor,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_add(
            IntPtr handle,
            uint a,
            uint b,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_sub(
            IntPtr handle,
            uint a,
            uint b,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_mul(
            IntPtr handle,
            uint a,
            uint b,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_scale(
            IntPtr handle,
            uint x,
            float factor,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_matmul(
            IntPtr handle,
            uint a,
            uint b,
            [MarshalAs(UnmanagedType.I1)] bool transposeB,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_activation(
            IntPtr handle,
            uint x,
            byte* kindCstr,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_rmsnorm(
            IntPtr handle,
            uint x,
            uint weight,
            float eps,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_swiglu(
            IntPtr handle,
            uint gate,
            uint up,
            uint* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_set_outputs(
            IntPtr handle,
            uint* outputs,
            nuint count
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_builder_build(
            IntPtr handle,
            IntPtr* outGraph
        );

        // ============================================================================
        // 2. IrGraph Introspection, Compiler Passes & AOT Container (12 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_ir_graph_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_num_nodes(
            IntPtr handle,
            uint* outNodes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_num_values(
            IntPtr handle,
            uint* outValues
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_live_compute_ops(
            IntPtr handle,
            uint* outOps
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_verify_alias_hazard_free(
            IntPtr handle,
            byte* outOk
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_optimize(
            IntPtr handle,
            SynopPassReportNative* outReport
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_cse_pass(
            IntPtr handle,
            uint* outDeduped
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_dce_pass(
            IntPtr handle,
            uint* outRemoved
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_fusion_pass(
            IntPtr handle,
            uint* outFusedAddRmsnorm,
            uint* outFusedBiasAct
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_general_fusion_pass(
            IntPtr handle,
            SynopGeneralFusionReportNative* outReport
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_save_aot_bytes(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_ir_graph_load_aot_bytes(
            byte* raw,
            nuint len,
            IntPtr* outGraph
        );

        // ============================================================================
        // 3. GraphExecutor (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_compile(
            IntPtr graph,
            [MarshalAs(UnmanagedType.I1)] bool optimize,
            [MarshalAs(UnmanagedType.I1)] bool jit,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_graph_executor_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_live_kernel_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_jit_kernel_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_set_input_f32(
            IntPtr handle,
            uint slot,
            float* data,
            nuint len
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_execute(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_read_output_f32(
            IntPtr handle,
            uint outIdx,
            float* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_executor_output_tensor(
            IntPtr handle,
            uint outIdx,
            IntPtr* outTensor
        );

        // ============================================================================
        // 4. Dynamic GraphTracer (13 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_graph_tracer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_input(
            IntPtr handle,
            long* dims,
            nuint rank,
            byte* dtypeCstr,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_add(
            IntPtr handle,
            uint a,
            uint b,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_sub(
            IntPtr handle,
            uint a,
            uint b,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_mul(
            IntPtr handle,
            uint a,
            uint b,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_scale(
            IntPtr handle,
            uint x,
            float factor,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_relu(
            IntPtr handle,
            uint x,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_gelu(
            IntPtr handle,
            uint x,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_silu(
            IntPtr handle,
            uint x,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_matmul(
            IntPtr handle,
            uint a,
            uint b,
            [MarshalAs(UnmanagedType.I1)] bool transposeB,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_swiglu(
            IntPtr handle,
            uint gate,
            uint up,
            uint* outTid
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_tracer_finish(
            IntPtr handle,
            uint* outputs,
            nuint count,
            IntPtr* outGraph
        );

        // ============================================================================
        // 5. Static Liveness MemoryPlan (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_memory_plan_from_graph(
            IntPtr graph,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_memory_plan_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_memory_plan_slot_count(
            IntPtr handle,
            uint* outSlots
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_memory_plan_naive_bytes(
            IntPtr handle,
            ulong* outBytes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_memory_plan_planned_bytes(
            IntPtr handle,
            ulong* outBytes
        );

        // ============================================================================
        // 6. PointsToAliasDb (4 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_alias_db_analyze(
            IntPtr graph,
            IntPtr plan,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_alias_db_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_alias_db_verify_hazard_free(
            IntPtr handle,
            byte* outOk
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_alias_db_hazard_count(
            IntPtr handle,
            uint* outCount
        );

        // ============================================================================
        // 7. 7-Layer SymbolicGuardCache (7 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_guard_cache_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_guard_cache_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_guard_cache_hits(
            IntPtr handle,
            ulong* outHits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_guard_cache_misses(
            IntPtr handle,
            ulong* outMisses
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_guard_cache_len(
            IntPtr handle,
            uint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_guard_cache_is_empty(
            IntPtr handle,
            byte* outEmpty
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_guard_cache_invalidate_precision_epoch(
            IntPtr handle,
            ulong oldEpoch,
            uint* outEvicted
        );

        // ============================================================================
        // 8. 4-Tier Adaptive TieredJitEngine (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tiered_jit_new(
            IntPtr graph,
            ulong tier1Threshold,
            ulong tier2Threshold,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_tiered_jit_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tiered_jit_call_count(
            IntPtr handle,
            ulong* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tiered_jit_artifact_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tiered_jit_run_f32(
            IntPtr handle,
            float** inputs,
            nuint* inputLens,
            nuint numInputs,
            float* outBuf,
            nuint outCap,
            nuint* outLen
        );

        // ============================================================================
        // 9. Symbolic Shape Engine: SymEngine & SymExpr (10 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_engine_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_sym_engine_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_engine_new_var(
            IntPtr handle,
            byte* nameCstr,
            long minVal,
            long maxVal,
            uint* outVarId,
            IntPtr* outExpr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_engine_add_ge_constraint(
            IntPtr handle,
            IntPtr expr,
            long lb
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_engine_bounds_of(
            IntPtr handle,
            IntPtr expr,
            SynopSymBoundsNative* outBounds
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_engine_eval(
            IntPtr handle,
            IntPtr expr,
            SynopSymBindingNative* bindings,
            nuint numBindings,
            long* outVal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_expr_constant(
            long value,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_expr_add(
            IntPtr a,
            IntPtr b,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sym_expr_mul(
            IntPtr a,
            IntPtr b,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_sym_expr_free(IntPtr handle);

        // ============================================================================
        // 10. Static Reverse-Mode Autodiff, Native AVX2 Codegen, SPIR-V & Catalog (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_build_mse_backward(
            IntPtr graph,
            uint predVal,
            uint targetVal,
            [MarshalAs(UnmanagedType.I1)] bool enableCheckpointing,
            IntPtr* outGradGraph
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_build_ce_backward(
            IntPtr graph,
            uint logitsVal,
            uint targetsVal,
            [MarshalAs(UnmanagedType.I1)] bool enableCheckpointing,
            IntPtr* outGradGraph
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_emit_x86_64_avx2_add_kernel(
            uint totalElems,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_verify_spirv_binary(
            byte* bytes,
            nuint len,
            uint* outWordCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_graph_compiler_catalog(SynopGraphCompilerCatalogNative* outCatalog);
    }
}
