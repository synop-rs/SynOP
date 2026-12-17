using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 6: `synop-framework::core` POD Structs (6 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 80-byte C99 POD matching SynopTrainConfigInfo (SYNOP_STATIC_ASSERT == 80).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopTrainConfigInfoNative
    {
        public ulong MaxSteps;
        public ulong GradAccumSteps;
        public double LearningRate;
        public double MaxGradNorm;
        public ulong Seed;
        public ulong LogEvery;
        public ulong EvalEvery;
        public ulong CheckpointEvery;
        public ulong WeightSyncEvery;
        public byte HasMaxGradNorm;
        public byte HasEvalEvery;
        public byte HasCheckpointEvery;
        public byte HasWeightSyncEvery;
        public fixed byte Pad0[4];
    }

    /// <summary>Exact 72-byte C99 POD matching SynopMetricEntry (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopMetricEntryNative
    {
        public double Value;
        public fixed byte Key[64];
    }

    /// <summary>Exact 160-byte C99 POD matching SynopCheckpointMetaInfo (SYNOP_STATIC_ASSERT == 160).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopCheckpointMetaInfoNative
    {
        public ulong Step;
        public ulong WeightGeneration;
        public uint ParamCount;
        public uint MetricCount;
        public uint ExtraCount;
        public uint Pad0;
        public fixed byte Tag[128];
    }

    /// <summary>Exact 40-byte C99 POD matching SynopStepSummaryInfo (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopStepSummaryInfoNative
    {
        public ulong Step;
        public double Loss;
        public double GradNorm;
        public ulong WeightGeneration;
        public uint MetricCount;
        public uint Pad0;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopTrainRunSummaryInfo (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopTrainRunSummaryInfoNative
    {
        public ulong TotalSteps;
        public double FinalLoss;
        public ulong FinalWeightGeneration;
        public uint MetricCount;
        public byte StoppedEarly;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopFrameworkCatalog (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopFrameworkCatalogNative
    {
        public uint PubUseSymbolCount;
        public uint CallbackActionCount;
        public uint TrainEventKindCount;
        public uint TrainConfigBytes;
        public uint GradAccumBytes;
        public uint StepSummaryBytes;
        public uint TrainRunSummaryBytes;
        public uint CheckpointMetaBytes;
    }

    /// <summary>
    /// Stage 4 Layer 6 Core Training Framework P/Invoke declarations over Pure C99 `synop_c_framework.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-framework::core` (53 functions, 6 PODs, 9 opaque handles) with strictly
    /// blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsFramework
    {
        static NativeMethodsFramework()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. TrainConfig (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_config_default_info(SynopTrainConfigInfoNative* outInfo);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_config_new(
            SynopTrainConfigInfoNative* info,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_train_config_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_config_info(
            IntPtr handle,
            SynopTrainConfigInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_config_validate(IntPtr handle);

        // ============================================================================
        // 2. GradAccumController & L2 Gradient Clipping (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_grad_accum_new(nuint accumSteps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_grad_accum_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_grad_accum_record_micro_step(IntPtr handle, byte* outShouldStep);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_grad_accum_optimizer_step(IntPtr handle, nuint* outStep);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_grad_accum_scale(IntPtr handle, float* outScale);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_clip_grad_norm_l2(
            float* grads,
            nuint len,
            double maxNorm,
            double* outNorm
        );

        // ============================================================================
        // 3. MetricMap (7 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_metric_map_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_metric_map_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_metric_map_insert(IntPtr handle, byte* keyCstr, double value);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_metric_map_get(
            IntPtr handle,
            byte* keyCstr,
            double* outValue,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_metric_map_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_metric_map_entry_at(
            IntPtr handle,
            nuint index,
            SynopMetricEntryNative* outEntry
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_metric_map_extend_with_prefix(
            IntPtr handle,
            byte* prefixCstr,
            IntPtr other
        );

        // ============================================================================
        // 4. InMemoryCheckpointStore & CheckpointSnapshot (11 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_store_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_checkpoint_store_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_store_save(
            IntPtr handle,
            byte* tagCstr,
            nuint step,
            ulong weightGeneration,
            byte** paramNames,
            float** paramPtrs,
            nuint* paramLens,
            nuint paramCount,
            byte** metricKeys,
            double* metricVals,
            nuint metricCount,
            byte* outTagBuf,
            nuint outTagCap,
            nuint* outTagLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_store_load(
            IntPtr handle,
            byte* tagCstr,
            IntPtr* outSnapshot
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_store_list_tags_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_store_list_tag_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_checkpoint_snapshot_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_snapshot_meta(
            IntPtr handle,
            SynopCheckpointMetaInfoNative* outMeta
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_snapshot_param_name_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_snapshot_param_copy_at(
            IntPtr handle,
            nuint index,
            float* outData,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_checkpoint_snapshot_metric_at(
            IntPtr handle,
            nuint index,
            SynopMetricEntryNative* outEntry
        );

        // ============================================================================
        // 5. HistoryCallback & CallbackChain (15 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_history_callback_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_record_step(
            IntPtr handle,
            nuint step,
            double loss,
            byte** metricKeys,
            double* metricVals,
            nuint metricCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_step_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_step_info_at(
            IntPtr handle,
            nuint index,
            nuint* outStep,
            nuint* outMetricCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_step_metric_at(
            IntPtr handle,
            nuint stepIndex,
            nuint metricIndex,
            SynopMetricEntryNative* outEntry
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_sync_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_history_callback_checkpoint_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_callback_chain_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_callback_chain_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_callback_chain_push_history(IntPtr chain, IntPtr history);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_callback_chain_is_empty(IntPtr chain, byte* outEmpty);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_callback_chain_emit_step_end(
            IntPtr chain,
            nuint step,
            double loss,
            byte** metricKeys,
            double* metricVals,
            nuint metricCount,
            uint* outAction
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_callback_chain_emit_weight_sync(
            IntPtr chain,
            nuint step,
            ulong generation,
            uint* outAction
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_callback_chain_emit_checkpoint_saved(
            IntPtr chain,
            nuint step,
            byte* tagCstr,
            uint* outAction
        );

        // ============================================================================
        // 6. StepSummary & TrainRunSummary (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_step_summary_new(
            nuint step,
            double loss,
            double gradNorm,
            ulong weightGeneration,
            byte** metricKeys,
            double* metricVals,
            nuint metricCount,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_step_summary_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_step_summary_info(
            IntPtr handle,
            SynopStepSummaryInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_step_summary_metric_at(
            IntPtr handle,
            nuint index,
            SynopMetricEntryNative* outEntry
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_run_summary_new(
            nuint totalSteps,
            [MarshalAs(UnmanagedType.I1)] bool stoppedEarly,
            double finalLoss,
            ulong finalWeightGeneration,
            byte** metricKeys,
            double* metricVals,
            nuint metricCount,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_framework_train_run_summary_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_run_summary_info(
            IntPtr handle,
            SynopTrainRunSummaryInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_train_run_summary_metric_at(
            IntPtr handle,
            nuint index,
            SynopMetricEntryNative* outEntry
        );

        // ============================================================================
        // 7. Full 17-Symbol Runtime Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_framework_runtime_catalog(SynopFrameworkCatalogNative* outCatalog);
    }
}
