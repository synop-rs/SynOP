using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 3b: `synop-inspect` POD Structs (22 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 16-byte C99 POD matching SynopNonFiniteCounts (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopNonFiniteCountsNative
    {
        public ulong NanCount;
        public ulong InfCount;
    }

    /// <summary>Exact 88-byte C99 POD matching SynopParamSpectralInfo (SYNOP_STATIC_ASSERT == 88).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopParamSpectralInfoNative
    {
        public double SigmaMax;
        public double SigmaMin;
        public double ConditionNumber;
        public double FrobeniusNorm;
        public double StableRank;
        public double EffectiveRank;
        public double OrthogonalityError;
        public double HeavyTailAlpha;
        public double MpLambdaPlus;
        public uint PathId;
        public uint Rows;
        public uint Cols;
        public uint MpOutlierCount;
    }

    /// <summary>Exact 88-byte C99 POD matching SynopParamDistributionInfo (SYNOP_STATIC_ASSERT == 88).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopParamDistributionInfoNative
    {
        public ulong Numel;
        public ulong NonFiniteCount;
        public double Mean;
        public double StdDev;
        public double Skewness;
        public double ExcessKurtosis;
        public double L1Norm;
        public double L2Norm;
        public double LinfNorm;
        public double NearZeroRatio;
        public uint PathId;
        public uint DeadChannels;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopParamDeltaInfo (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopParamDeltaInfoNative
    {
        public ulong StepA;
        public ulong StepB;
        public double DeltaFroNorm;
        public double RelativeUpdateRatio;
        public double CosineSimilarity;
        public uint PathId;
        public uint AngleCount;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopHessianSpectrumInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopHessianSpectrumInfoNative
    {
        public double SharpnessLambdaMax;
        public double HutchinsonTrace;
        public uint NegativeCurvatureCount;
        public uint EigenvalueCount;
    }

    /// <summary>Exact 64-byte C99 POD matching SynopActivationStatsInfo (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopActivationStatsInfoNative
    {
        public ulong Count;
        public ulong NonFiniteCount;
        public double Mean;
        public double StdDev;
        public double MinVal;
        public double MaxVal;
        public double OutlierRatio;
        public uint PathId;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopChannelEqualizationInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopChannelEqualizationInfoNative
    {
        public uint PathId;
        public uint GuardedZeroChannels;
        public uint ScaleCount;
        public float MigrationAlpha;
        public float EpsGuard;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopGradConflictInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopGradConflictInfoNative
    {
        public double CosineSimilarity;
        public uint LhsPathId;
        public uint RhsPathId;
        public byte IsConflicting;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 40-byte C99 POD matching SynopGradSnrInfo (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopGradSnrInfoNative
    {
        public double MeanGradL2;
        public double NoiseStdL2;
        public double Snr;
        public double UpdateToWeightRatio;
        public uint PathId;
        public uint SampleCount;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopLayerQuantMetricsInfo (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopLayerQuantMetricsInfoNative
    {
        public double SqnrDb;
        public double MaxAbsErr;
        public double SignalEnergy;
        public double NoiseEnergy;
        public ulong SampleCount;
        public uint PathId;
        public uint Pad0;
    }

    /// <summary>Exact 80-byte C99 POD matching SynopQuantPathRecInfo (SYNOP_STATIC_ASSERT == 80).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopQuantPathRecInfoNative
    {
        public double MeasuredSqnrDb;
        public uint PathId;
        public uint Pad0;
        public fixed byte RecommendedFormat[64];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopQuantRecommendationHeader (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopQuantRecommendationHeaderNative
    {
        public ulong ReportEpoch;
        public ulong Fingerprint;
        public double MinSafeSqnrDb;
        public uint RecommendationCount;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopAttentionForensicsInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopAttentionForensicsInfoNative
    {
        public double MeanEntropyNats;
        public double SinkTokenMassPos0;
        public uint CollapsedHeadCount;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopMoeRoutingForensicsInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopMoeRoutingForensicsInfoNative
    {
        public double LoadCv;
        public double GiniCoefficient;
        public uint NumExperts;
        public uint DeadExpertCount;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopSpikeForensicsInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopSpikeForensicsInfoNative
    {
        public double MeanFiringRate;
        public double SilentNeuronRatio;
        public double SaturatedNeuronRatio;
    }

    /// <summary>Exact 120-byte C99 POD matching SynopLogitEntropyForensicsInfo (SYNOP_STATIC_ASSERT == 120).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopLogitEntropyForensicsInfoNative
    {
        public double MeanEntropyNats;
        public double MinEntropyNats;
        public double MaxEntropyNats;
        public double NormalizedEntropy;
        public double Perplexity;
        public double MeanTop1Prob;
        public double MeanTop1Top2Margin;
        public double MaxAbsLogit;
        public double ZLossMean;
        public ulong NonFiniteCount;
        public ulong OverflowRiskPositions;
        public ulong LowEntropyPositions;
        public ulong HighEntropyPositions;
        public ulong NumPositions;
        public ulong VocabSize;
    }

    /// <summary>Exact 40-byte C99 POD matching SynopHwTelemetrySampleInfo (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopHwTelemetrySampleInfoNative
    {
        public ulong TimestampNs;
        public ulong AllocatedBytes;
        public ulong PeakBytes;
        public ulong KernelLaunches;
        public ulong ElapsedUs;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopProbeWeaveDirectiveInfo (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopProbeWeaveDirectiveInfoNative
    {
        public ulong FieldMask;
        public ulong SinkTag;
        public uint TargetPathId;
        public uint DirectiveId;
        public ushort SampleEveryN;
        public byte PointKind;
        public byte Flags;
        public fixed byte Pad0[4];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopGradTapInfo (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopGradTapInfoNative
    {
        public ulong FieldMask;
        public ulong SinkTag;
        public uint GradPathId;
        public uint IrAnchorNode;
        public uint DirectiveId;
        public byte Stage;
        public byte CaptureTier;
        public ushort TapFlags;
    }

    /// <summary>Exact 88-byte C99 POD matching SynopProbeStreamRecordInfo (SYNOP_STATIC_ASSERT == 88).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopProbeStreamRecordInfoNative
    {
        public ulong Seq;
        public ulong StepIndex;
        public ulong SinkTag;
        public ulong NonFiniteCount;
        public double Mean;
        public double StdDev;
        public double L2Norm;
        public double MinVal;
        public double MaxVal;
        public uint PathId;
        public uint PayloadBytes;
        public byte PointKind;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopStepBoundaryMarkerInfo (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopStepBoundaryMarkerInfoNative
    {
        public ulong StepIndex;
        public ulong MicroBatchIdx;
        public ulong Epoch;
        public ulong Flags;
    }

    /// <summary>Exact 192-byte C99 POD matching SynopPluginSummaryInfo (SYNOP_STATIC_ASSERT == 192).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopPluginSummaryInfoNative
    {
        public fixed byte Name[64];
        public fixed byte Description[128];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopInspectRuntimeCatalog (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopInspectRuntimeCatalogNative
    {
        public uint ExportedSymbolCount;
        public uint GradTapBytes;
        public uint ProbeWeaveDirectiveBytes;
        public uint StepBoundaryMarkerBytes;
        public uint HwTelemetrySampleBytes;
        public uint ParamGeometryConfigBytes;
    }

    /// <summary>
    /// Stage 3 Layer 3b P/Invoke declarations over Pure C99 `synop_c_inspect.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-inspect` (76 C99 functions, 11 opaque handles, 22 POD structs) with strictly
    /// blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsInspect
    {
        static NativeMethodsInspect()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Non-Finite Scanner & Parameter Geometry (4 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_scan_non_finite(
            IntPtr tensor,
            SynopNonFiniteCountsNative* outCounts
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_param_spectral(
            IntPtr weight,
            uint pathId,
            ulong seed,
            SynopParamSpectralInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_param_distribution(
            IntPtr weight,
            uint pathId,
            ulong seed,
            SynopParamDistributionInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_param_delta(
            IntPtr weightA,
            IntPtr weightB,
            uint pathId,
            ulong stepA,
            ulong stepB,
            ulong seed,
            SynopParamDeltaInfoNative* outInfo,
            double* outAngles,
            nuint anglesCap
        );

        // ============================================================================
        // 2. Hessian Eigenspectrum & Representation Similarity (3 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_hessian_matrix(
            IntPtr hessianMatrix,
            nuint topK,
            nuint traceSamples,
            ulong seed,
            SynopHessianSpectrumInfoNative* outInfo,
            double* outEigenvalues,
            nuint eigsCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_linear_cka(
            IntPtr x,
            IntPtr y,
            double epsGuard,
            double* outCka
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_orthogonal_procrustes(
            IntPtr x,
            IntPtr y,
            double epsGuard,
            double* outDist
        );

        // ============================================================================
        // 3. Activation Distribution Probe & SmoothQuant Channel Equalization (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_activation_probe_new(
            double outlierSigma,
            float migrationAlpha,
            float epsGuard,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_activation_probe_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_activation_probe_observe(
            IntPtr handle,
            uint pathId,
            IntPtr activation
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_activation_probe_finalize_path(
            IntPtr handle,
            uint pathId,
            SynopActivationStatsInfoNative* outStats
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_activation_probe_channel_equalization(
            IntPtr handle,
            uint pathId,
            IntPtr weight,
            SynopChannelEqualizationInfoNative* outInfo,
            float* outScales,
            nuint scalesCap
        );

        // ============================================================================
        // 4. Gradient Conflict Barrier, Streaming SNR & GradTap (10 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_conflict_new(
            byte stageTag,
            double eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_grad_conflict_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_conflict_submit(
            IntPtr handle,
            ulong taskId,
            uint pathId,
            byte stageTag,
            IntPtr grad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_conflict_finalize_task(
            IntPtr handle,
            ulong taskId,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_conflict_copy_results(
            IntPtr handle,
            SynopGradConflictInfoNative* outItems,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_snr_new(double eps, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_grad_snr_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_snr_observe(
            IntPtr handle,
            uint pathId,
            IntPtr grad
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_snr_finalize_path(
            IntPtr handle,
            uint pathId,
            double paramL2Norm,
            double lrHint,
            SynopGradSnrInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_grad_tap_validate(
            SynopGradTapInfoNative* input,
            SynopGradTapInfoNative* outInfo
        );

        // ============================================================================
        // 5. N-Shadow Quantization Sensitivity Forensics (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_quant_forensics_new(
            IntPtr* candidateSchemes,
            nuint schemeCount,
            byte* fallbackDtypeCstr,
            float minSafeSqnrDb,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_quant_forensics_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_quant_forensics_observe(
            IntPtr handle,
            uint pathId,
            IntPtr cleanTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_quant_forensics_metrics_for(
            IntPtr handle,
            uint pathId,
            byte* schemeCstr,
            SynopLayerQuantMetricsInfoNative* outMetrics,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_quant_forensics_recommend(
            IntPtr handle,
            [MarshalAs(UnmanagedType.I1)] bool hasMinSqnrOverride,
            float minSafeSqnrDb,
            ulong reportEpoch,
            SynopQuantRecommendationHeaderNative* outHeader,
            SynopQuantPathRecInfoNative* outRecs,
            nuint recsCap
        );

        // ============================================================================
        // 6. Domain Forensics (Attention / MoE / SNN) (3 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_attention_weights(
            IntPtr attnProbs,
            SynopAttentionForensicsInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_moe_routing(
            ulong* expertTokenCounts,
            nuint count,
            SynopMoeRoutingForensicsInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_spike_rates(
            IntPtr spikes,
            SynopSpikeForensicsInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_analyze_logit_entropy(
            IntPtr logits,
            double overflowLogitThreshold,
            double lowEntropyRatioThreshold,
            double highEntropyRatioThreshold,
            SynopLogitEntropyForensicsInfoNative* outInfo
        );

        // ============================================================================
        // 7. Online Welford, TelemetryCollector & InspectReport (20 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_welford_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_update_f32(IntPtr handle, float* values, nuint len);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_count(IntPtr handle, ulong* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_mean(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_variance(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_std(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_l2_norm(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_skewness(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_welford_excess_kurtosis(IntPtr handle, double* outVal);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_telemetry_new(nuint maxSamples, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_telemetry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_telemetry_record(
            IntPtr handle,
            ulong allocatedBytes,
            ulong peakBytes,
            ulong kernelLaunches,
            ulong elapsedUs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_telemetry_max_peak_bytes(IntPtr handle, ulong* outPeak);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_telemetry_snapshot(
            IntPtr handle,
            SynopHwTelemetrySampleInfoNative* outSamples,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_report_new(ulong stepIndex, IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_report_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_report_push_finding(
            IntPtr handle,
            byte severityTag,
            uint pathId,
            byte* messageCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_report_has_critical(IntPtr handle, byte* outHasCritical);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_report_count_by_severity(
            IntPtr handle,
            byte severityTag,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_report_format_warnings(
            IntPtr handle,
            byte minSeverityTag,
            byte* outBuf,
            nuint bufCap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_report_emit_warnings_stderr(
            IntPtr handle,
            byte minSeverityTag,
            ulong* outCount
        );

        // ============================================================================
        // 8. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry (25 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_stream_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_session_id(IntPtr handle, ulong* outId);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_is_closed(IntPtr handle, byte* outClosed);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_active_signature_bits(IntPtr handle, ulong* outBits);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_published_count(IntPtr handle, ulong* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_dropped_count(IntPtr handle, ulong* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_publish_record(
            IntPtr handle,
            SynopProbeStreamRecordInfoNative* rec,
            byte* outAccepted
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_drain_records(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_stream_copy_drained_records(
            IntPtr handle,
            SynopProbeStreamRecordInfoNative* outRecords,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_session_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_session_id(IntPtr handle, ulong* outId);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_session_active_signature_bits(IntPtr handle, ulong* outBits);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_session_stream(IntPtr handle, IntPtr* outStream);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_session_detach(IntPtr handle, ulong* outPublishedCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_registry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_is_detached(IntPtr handle, byte* outDetached);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_active_session_count(IntPtr handle, nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_attach_global(
            IntPtr handle,
            ulong signatureBits,
            SynopProbeWeaveDirectiveInfoNative* directives,
            nuint directiveCount,
            nuint maxRecords,
            nuint maxBytes,
            IntPtr* outSession
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_emit_tap(
            IntPtr handle,
            ulong requiredSigBits,
            SynopProbeStreamRecordInfoNative* rec,
            nuint* outDelivered
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_push_step_boundary(
            IntPtr handle,
            SynopStepBoundaryMarkerInfoNative* marker
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_registry_latest_step_boundary(
            IntPtr handle,
            SynopStepBoundaryMarkerInfoNative* outMarker
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_plugin_registry_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_inspect_plugin_registry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_plugin_registry_summaries(
            IntPtr handle,
            SynopPluginSummaryInfoNative* outSummaries,
            nuint cap,
            nuint* outCount
        );

        // ============================================================================
        // 9. Live 53-Symbol Runtime Capability Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_inspect_runtime_catalog(SynopInspectRuntimeCatalogNative* outCatalog);
    }
}
