using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Inspect
{
    // ========================================================================
    // Enums & Managed Value Structs Mirroring Layer 3b `synop-inspect` PODs
    // ========================================================================

    /// <summary>Gradient capture stage tags matching `SYNOP_GRAD_STAGE_*`.</summary>
    public enum GradStage : byte
    {
        PreSync = 0,
        PostSync = 1,
    }

    /// <summary>Inspection finding severity tags matching `SYNOP_SEVERITY_*`.</summary>
    public enum InspectSeverity : byte
    {
        Info = 0,
        Warn = 1,
        Critical = 2,
    }

    /// <summary>Probe weave point kinds matching `SYNOP_PROBE_POINT_*`.</summary>
    public enum ProbePointKind : byte
    {
        Forward = 0,
        BackwardPreSync = 1,
        BackwardPostSync = 2,
        ParamSnapshot = 3,
        StepBoundary = 4,
    }

    /// <summary>Probe session signature bitflags matching `SYNOP_PROBE_SIG_*`.</summary>
    [Flags]
    public enum ProbeSignatureBits : ulong
    {
        Empty = 0UL,
        ForwardTap = 1UL << 0,
        GradPreSync = 1UL << 1,
        GradPostSync = 1UL << 2,
        ParamGeometry = 1UL << 3,
        QuantShadow = 1UL << 4,
        HigherOrder = 1UL << 5,
        HwTelemetry = 1UL << 6,
    }

    /// <summary>Managed snapshot of `SynopNonFiniteCounts` (16B C99 POD).</summary>
    public readonly struct NonFiniteCounts
    {
        public readonly ulong NanCount;
        public readonly ulong InfCount;

        internal NonFiniteCounts(SynopNonFiniteCountsNative raw)
        {
            NanCount = raw.NanCount;
            InfCount = raw.InfCount;
        }
    }

    /// <summary>Managed snapshot of `SynopParamSpectralInfo` (88B C99 POD).</summary>
    public readonly struct ParamSpectralInfo
    {
        public readonly double SigmaMax;
        public readonly double SigmaMin;
        public readonly double ConditionNumber;
        public readonly double FrobeniusNorm;
        public readonly double StableRank;
        public readonly double EffectiveRank;
        public readonly double OrthogonalityError;
        public readonly double HeavyTailAlpha;
        public readonly double MpLambdaPlus;
        public readonly uint PathId;
        public readonly uint Rows;
        public readonly uint Cols;
        public readonly uint MpOutlierCount;

        internal ParamSpectralInfo(SynopParamSpectralInfoNative raw)
        {
            SigmaMax = raw.SigmaMax;
            SigmaMin = raw.SigmaMin;
            ConditionNumber = raw.ConditionNumber;
            FrobeniusNorm = raw.FrobeniusNorm;
            StableRank = raw.StableRank;
            EffectiveRank = raw.EffectiveRank;
            OrthogonalityError = raw.OrthogonalityError;
            HeavyTailAlpha = raw.HeavyTailAlpha;
            MpLambdaPlus = raw.MpLambdaPlus;
            PathId = raw.PathId;
            Rows = raw.Rows;
            Cols = raw.Cols;
            MpOutlierCount = raw.MpOutlierCount;
        }
    }

    /// <summary>Managed snapshot of `SynopParamDistributionInfo` (88B C99 POD).</summary>
    public readonly struct ParamDistributionInfo
    {
        public readonly ulong Numel;
        public readonly ulong NonFiniteCount;
        public readonly double Mean;
        public readonly double StdDev;
        public readonly double Skewness;
        public readonly double ExcessKurtosis;
        public readonly double L1Norm;
        public readonly double L2Norm;
        public readonly double LinfNorm;
        public readonly double NearZeroRatio;
        public readonly uint PathId;
        public readonly uint DeadChannels;

        internal ParamDistributionInfo(SynopParamDistributionInfoNative raw)
        {
            Numel = raw.Numel;
            NonFiniteCount = raw.NonFiniteCount;
            Mean = raw.Mean;
            StdDev = raw.StdDev;
            Skewness = raw.Skewness;
            ExcessKurtosis = raw.ExcessKurtosis;
            L1Norm = raw.L1Norm;
            L2Norm = raw.L2Norm;
            LinfNorm = raw.LinfNorm;
            NearZeroRatio = raw.NearZeroRatio;
            PathId = raw.PathId;
            DeadChannels = raw.DeadChannels;
        }
    }

    /// <summary>Managed snapshot of `SynopParamDeltaInfo` (48B C99 POD).</summary>
    public readonly struct ParamDeltaInfo
    {
        public readonly ulong StepA;
        public readonly ulong StepB;
        public readonly double DeltaFroNorm;
        public readonly double RelativeUpdateRatio;
        public readonly double CosineSimilarity;
        public readonly uint PathId;
        public readonly uint AngleCount;

        internal ParamDeltaInfo(SynopParamDeltaInfoNative raw)
        {
            StepA = raw.StepA;
            StepB = raw.StepB;
            DeltaFroNorm = raw.DeltaFroNorm;
            RelativeUpdateRatio = raw.RelativeUpdateRatio;
            CosineSimilarity = raw.CosineSimilarity;
            PathId = raw.PathId;
            AngleCount = raw.AngleCount;
        }
    }

    /// <summary>Composite output from `InspectOps.AnalyzeParamDelta`.</summary>
    public readonly struct ParamDeltaReport
    {
        public readonly ParamDeltaInfo Info;
        public readonly double[] PrincipalAnglesRad;

        internal ParamDeltaReport(ParamDeltaInfo info, double[] principalAnglesRad)
        {
            Info = info;
            PrincipalAnglesRad = principalAnglesRad;
        }
    }

    /// <summary>Managed snapshot of `SynopHessianSpectrumInfo` (24B C99 POD).</summary>
    public readonly struct HessianSpectrumInfo
    {
        public readonly double SharpnessLambdaMax;
        public readonly double HutchinsonTrace;
        public readonly uint NegativeCurvatureCount;
        public readonly uint EigenvalueCount;

        internal HessianSpectrumInfo(SynopHessianSpectrumInfoNative raw)
        {
            SharpnessLambdaMax = raw.SharpnessLambdaMax;
            HutchinsonTrace = raw.HutchinsonTrace;
            NegativeCurvatureCount = raw.NegativeCurvatureCount;
            EigenvalueCount = raw.EigenvalueCount;
        }
    }

    /// <summary>Composite output from `InspectOps.AnalyzeHessianMatrix`.</summary>
    public readonly struct HessianSpectrumResult
    {
        public readonly HessianSpectrumInfo Info;
        public readonly double[] TopEigenvalues;

        internal HessianSpectrumResult(HessianSpectrumInfo info, double[] topEigenvalues)
        {
            Info = info;
            TopEigenvalues = topEigenvalues;
        }
    }

    /// <summary>Managed snapshot of `SynopActivationStatsInfo` (64B C99 POD).</summary>
    public readonly struct ActivationStatsInfo
    {
        public readonly ulong Count;
        public readonly ulong NonFiniteCount;
        public readonly double Mean;
        public readonly double StdDev;
        public readonly double MinVal;
        public readonly double MaxVal;
        public readonly double OutlierRatio;
        public readonly uint PathId;

        internal ActivationStatsInfo(SynopActivationStatsInfoNative raw)
        {
            Count = raw.Count;
            NonFiniteCount = raw.NonFiniteCount;
            Mean = raw.Mean;
            StdDev = raw.StdDev;
            MinVal = raw.MinVal;
            MaxVal = raw.MaxVal;
            OutlierRatio = raw.OutlierRatio;
            PathId = raw.PathId;
        }
    }

    /// <summary>Managed snapshot of `SynopChannelEqualizationInfo` (24B C99 POD).</summary>
    public readonly struct ChannelEqualizationInfo
    {
        public readonly uint PathId;
        public readonly uint GuardedZeroChannels;
        public readonly uint ScaleCount;
        public readonly float MigrationAlpha;
        public readonly float EpsGuard;

        internal ChannelEqualizationInfo(SynopChannelEqualizationInfoNative raw)
        {
            PathId = raw.PathId;
            GuardedZeroChannels = raw.GuardedZeroChannels;
            ScaleCount = raw.ScaleCount;
            MigrationAlpha = raw.MigrationAlpha;
            EpsGuard = raw.EpsGuard;
        }
    }

    /// <summary>Composite output from `ActivationDistributionProbe.ComputeChannelEqualization`.</summary>
    public readonly struct ChannelEqualizationResult
    {
        public readonly ChannelEqualizationInfo Info;
        public readonly float[] ChannelScalesF32;

        internal ChannelEqualizationResult(ChannelEqualizationInfo info, float[] channelScalesF32)
        {
            Info = info;
            ChannelScalesF32 = channelScalesF32;
        }
    }

    /// <summary>Managed snapshot of `SynopGradConflictInfo` (24B C99 POD).</summary>
    public readonly struct GradConflictInfo
    {
        public readonly double CosineSimilarity;
        public readonly uint LhsPathId;
        public readonly uint RhsPathId;
        public readonly bool IsConflicting;

        internal GradConflictInfo(SynopGradConflictInfoNative raw)
        {
            CosineSimilarity = raw.CosineSimilarity;
            LhsPathId = raw.LhsPathId;
            RhsPathId = raw.RhsPathId;
            IsConflicting = raw.IsConflicting != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopGradSnrInfo` (40B C99 POD).</summary>
    public readonly struct GradSnrInfo
    {
        public readonly double MeanGradL2;
        public readonly double NoiseStdL2;
        public readonly double Snr;
        public readonly double UpdateToWeightRatio;
        public readonly uint PathId;
        public readonly uint SampleCount;

        internal GradSnrInfo(SynopGradSnrInfoNative raw)
        {
            MeanGradL2 = raw.MeanGradL2;
            NoiseStdL2 = raw.NoiseStdL2;
            Snr = raw.Snr;
            UpdateToWeightRatio = raw.UpdateToWeightRatio;
            PathId = raw.PathId;
            SampleCount = raw.SampleCount;
        }
    }

    /// <summary>Managed snapshot of `SynopLayerQuantMetricsInfo` (48B C99 POD).</summary>
    public readonly struct LayerQuantMetricsInfo
    {
        public readonly double SqnrDb;
        public readonly double MaxAbsErr;
        public readonly double SignalEnergy;
        public readonly double NoiseEnergy;
        public readonly ulong SampleCount;
        public readonly uint PathId;

        internal LayerQuantMetricsInfo(SynopLayerQuantMetricsInfoNative raw)
        {
            SqnrDb = raw.SqnrDb;
            MaxAbsErr = raw.MaxAbsErr;
            SignalEnergy = raw.SignalEnergy;
            NoiseEnergy = raw.NoiseEnergy;
            SampleCount = raw.SampleCount;
            PathId = raw.PathId;
        }
    }

    /// <summary>Managed snapshot of `SynopQuantPathRecInfo` (80B C99 POD).</summary>
    public readonly struct QuantPathRecInfo
    {
        public readonly double MeasuredSqnrDb;
        public readonly uint PathId;
        public readonly string RecommendedFormat;

        internal unsafe QuantPathRecInfo(SynopQuantPathRecInfoNative* raw)
        {
            MeasuredSqnrDb = raw->MeasuredSqnrDb;
            PathId = raw->PathId;
            RecommendedFormat = NativeMethodsFoundation.DecodeFixedUtf8(raw->RecommendedFormat, 64);
        }
    }

    /// <summary>Managed snapshot of `SynopQuantRecommendationHeader` (32B C99 POD).</summary>
    public readonly struct QuantRecommendationHeader
    {
        public readonly ulong ReportEpoch;
        public readonly ulong Fingerprint;
        public readonly double MinSafeSqnrDb;
        public readonly uint RecommendationCount;

        internal QuantRecommendationHeader(SynopQuantRecommendationHeaderNative raw)
        {
            ReportEpoch = raw.ReportEpoch;
            Fingerprint = raw.Fingerprint;
            MinSafeSqnrDb = raw.MinSafeSqnrDb;
            RecommendationCount = raw.RecommendationCount;
        }
    }

    /// <summary>Composite output from `QuantSensitivityForensics.RecommendPrecisionMap`.</summary>
    public readonly struct QuantRecommendationResult
    {
        public readonly QuantRecommendationHeader Header;
        public readonly QuantPathRecInfo[] Recommendations;

        internal QuantRecommendationResult(QuantRecommendationHeader header, QuantPathRecInfo[] recommendations)
        {
            Header = header;
            Recommendations = recommendations;
        }
    }

    /// <summary>Managed snapshot of `SynopAttentionForensicsInfo` (24B C99 POD).</summary>
    public readonly struct AttentionForensicsInfo
    {
        public readonly double MeanEntropyNats;
        public readonly double SinkTokenMassPos0;
        public readonly uint CollapsedHeadCount;

        internal AttentionForensicsInfo(SynopAttentionForensicsInfoNative raw)
        {
            MeanEntropyNats = raw.MeanEntropyNats;
            SinkTokenMassPos0 = raw.SinkTokenMassPos0;
            CollapsedHeadCount = raw.CollapsedHeadCount;
        }
    }

    /// <summary>Managed snapshot of `SynopMoeRoutingForensicsInfo` (24B C99 POD).</summary>
    public readonly struct MoeRoutingForensicsInfo
    {
        public readonly double LoadCv;
        public readonly double GiniCoefficient;
        public readonly uint NumExperts;
        public readonly uint DeadExpertCount;

        internal MoeRoutingForensicsInfo(SynopMoeRoutingForensicsInfoNative raw)
        {
            LoadCv = raw.LoadCv;
            GiniCoefficient = raw.GiniCoefficient;
            NumExperts = raw.NumExperts;
            DeadExpertCount = raw.DeadExpertCount;
        }
    }

    /// <summary>Managed snapshot of `SynopSpikeForensicsInfo` (24B C99 POD).</summary>
    public readonly struct SpikeForensicsInfo
    {
        public readonly double MeanFiringRate;
        public readonly double SilentNeuronRatio;
        public readonly double SaturatedNeuronRatio;

        internal SpikeForensicsInfo(SynopSpikeForensicsInfoNative raw)
        {
            MeanFiringRate = raw.MeanFiringRate;
            SilentNeuronRatio = raw.SilentNeuronRatio;
            SaturatedNeuronRatio = raw.SaturatedNeuronRatio;
        }
    }

    /// <summary>Managed snapshot of `SynopLogitEntropyForensicsInfo` (120B C99 POD).</summary>
    public readonly struct LogitEntropyForensicsInfo
    {
        public readonly double MeanEntropyNats;
        public readonly double MinEntropyNats;
        public readonly double MaxEntropyNats;
        public readonly double NormalizedEntropy;
        public readonly double Perplexity;
        public readonly double MeanTop1Prob;
        public readonly double MeanTop1Top2Margin;
        public readonly double MaxAbsLogit;
        public readonly double ZLossMean;
        public readonly ulong NonFiniteCount;
        public readonly ulong OverflowRiskPositions;
        public readonly ulong LowEntropyPositions;
        public readonly ulong HighEntropyPositions;
        public readonly ulong NumPositions;
        public readonly ulong VocabSize;
        public bool HasAlerts =>
            NonFiniteCount > 0 || OverflowRiskPositions > 0 || LowEntropyPositions > 0 || HighEntropyPositions > 0;

        internal LogitEntropyForensicsInfo(SynopLogitEntropyForensicsInfoNative raw)
        {
            MeanEntropyNats = raw.MeanEntropyNats;
            MinEntropyNats = raw.MinEntropyNats;
            MaxEntropyNats = raw.MaxEntropyNats;
            NormalizedEntropy = raw.NormalizedEntropy;
            Perplexity = raw.Perplexity;
            MeanTop1Prob = raw.MeanTop1Prob;
            MeanTop1Top2Margin = raw.MeanTop1Top2Margin;
            MaxAbsLogit = raw.MaxAbsLogit;
            ZLossMean = raw.ZLossMean;
            NonFiniteCount = raw.NonFiniteCount;
            OverflowRiskPositions = raw.OverflowRiskPositions;
            LowEntropyPositions = raw.LowEntropyPositions;
            HighEntropyPositions = raw.HighEntropyPositions;
            NumPositions = raw.NumPositions;
            VocabSize = raw.VocabSize;
        }
    }

    /// <summary>Managed snapshot of `SynopHwTelemetrySampleInfo` (40B C99 POD).</summary>
    public readonly struct HwTelemetrySampleInfo
    {
        public readonly ulong TimestampNs;
        public readonly ulong AllocatedBytes;
        public readonly ulong PeakBytes;
        public readonly ulong KernelLaunches;
        public readonly ulong ElapsedUs;

        internal HwTelemetrySampleInfo(SynopHwTelemetrySampleInfoNative raw)
        {
            TimestampNs = raw.TimestampNs;
            AllocatedBytes = raw.AllocatedBytes;
            PeakBytes = raw.PeakBytes;
            KernelLaunches = raw.KernelLaunches;
            ElapsedUs = raw.ElapsedUs;
        }
    }

    /// <summary>Managed value mirroring `SynopProbeWeaveDirectiveInfo` (32B C99 POD).</summary>
    public readonly struct ProbeWeaveDirectiveInfo
    {
        public readonly ulong FieldMask;
        public readonly ulong SinkTag;
        public readonly uint TargetPathId;
        public readonly uint DirectiveId;
        public readonly ushort SampleEveryN;
        public readonly ProbePointKind PointKind;
        public readonly byte Flags;

        public ProbeWeaveDirectiveInfo(
            ulong fieldMask,
            ulong sinkTag,
            uint targetPathId,
            uint directiveId,
            ushort sampleEveryN,
            ProbePointKind pointKind,
            byte flags = 0)
        {
            FieldMask = fieldMask;
            SinkTag = sinkTag;
            TargetPathId = targetPathId;
            DirectiveId = directiveId;
            SampleEveryN = sampleEveryN;
            PointKind = pointKind;
            Flags = flags;
        }

        internal SynopProbeWeaveDirectiveInfoNative ToNative()
        {
            SynopProbeWeaveDirectiveInfoNative raw = default;
            raw.FieldMask = FieldMask;
            raw.SinkTag = SinkTag;
            raw.TargetPathId = TargetPathId;
            raw.DirectiveId = DirectiveId;
            raw.SampleEveryN = SampleEveryN;
            raw.PointKind = (byte)PointKind;
            raw.Flags = Flags;
            return raw;
        }
    }

    /// <summary>Managed value mirroring `SynopGradTapInfo` (32B C99 POD).</summary>
    public readonly struct GradTapInfo
    {
        public readonly ulong FieldMask;
        public readonly ulong SinkTag;
        public readonly uint GradPathId;
        public readonly uint IrAnchorNode;
        public readonly uint DirectiveId;
        public readonly GradStage Stage;
        public readonly byte CaptureTier;
        public readonly ushort TapFlags;

        public GradTapInfo(
            ulong fieldMask,
            ulong sinkTag,
            uint gradPathId,
            uint irAnchorNode,
            uint directiveId,
            GradStage stage,
            byte captureTier = 0,
            ushort tapFlags = 0)
        {
            FieldMask = fieldMask;
            SinkTag = sinkTag;
            GradPathId = gradPathId;
            IrAnchorNode = irAnchorNode;
            DirectiveId = directiveId;
            Stage = stage;
            CaptureTier = captureTier;
            TapFlags = tapFlags;
        }

        internal GradTapInfo(SynopGradTapInfoNative raw)
        {
            FieldMask = raw.FieldMask;
            SinkTag = raw.SinkTag;
            GradPathId = raw.GradPathId;
            IrAnchorNode = raw.IrAnchorNode;
            DirectiveId = raw.DirectiveId;
            Stage = (GradStage)raw.Stage;
            CaptureTier = raw.CaptureTier;
            TapFlags = raw.TapFlags;
        }

        internal SynopGradTapInfoNative ToNative()
        {
            return new SynopGradTapInfoNative
            {
                FieldMask = FieldMask,
                SinkTag = SinkTag,
                GradPathId = GradPathId,
                IrAnchorNode = IrAnchorNode,
                DirectiveId = DirectiveId,
                Stage = (byte)Stage,
                CaptureTier = CaptureTier,
                TapFlags = TapFlags,
            };
        }
    }

    /// <summary>Managed value mirroring `SynopProbeStreamRecordInfo` (88B C99 POD).</summary>
    public readonly struct ProbeStreamRecordInfo
    {
        public readonly ulong Seq;
        public readonly ulong StepIndex;
        public readonly ulong SinkTag;
        public readonly ulong NonFiniteCount;
        public readonly double Mean;
        public readonly double StdDev;
        public readonly double L2Norm;
        public readonly double MinVal;
        public readonly double MaxVal;
        public readonly uint PathId;
        public readonly uint PayloadBytes;
        public readonly ProbePointKind PointKind;

        public ProbeStreamRecordInfo(
            ulong seq,
            ulong stepIndex,
            ulong sinkTag,
            ulong nonFiniteCount,
            double mean,
            double stdDev,
            double l2Norm,
            double minVal,
            double maxVal,
            uint pathId,
            uint payloadBytes,
            ProbePointKind pointKind)
        {
            Seq = seq;
            StepIndex = stepIndex;
            SinkTag = sinkTag;
            NonFiniteCount = nonFiniteCount;
            Mean = mean;
            StdDev = stdDev;
            L2Norm = l2Norm;
            MinVal = minVal;
            MaxVal = maxVal;
            PathId = pathId;
            PayloadBytes = payloadBytes;
            PointKind = pointKind;
        }

        internal ProbeStreamRecordInfo(SynopProbeStreamRecordInfoNative raw)
        {
            Seq = raw.Seq;
            StepIndex = raw.StepIndex;
            SinkTag = raw.SinkTag;
            NonFiniteCount = raw.NonFiniteCount;
            Mean = raw.Mean;
            StdDev = raw.StdDev;
            L2Norm = raw.L2Norm;
            MinVal = raw.MinVal;
            MaxVal = raw.MaxVal;
            PathId = raw.PathId;
            PayloadBytes = raw.PayloadBytes;
            PointKind = (ProbePointKind)raw.PointKind;
        }

        internal SynopProbeStreamRecordInfoNative ToNative()
        {
            SynopProbeStreamRecordInfoNative raw = default;
            raw.Seq = Seq;
            raw.StepIndex = StepIndex;
            raw.SinkTag = SinkTag;
            raw.NonFiniteCount = NonFiniteCount;
            raw.Mean = Mean;
            raw.StdDev = StdDev;
            raw.L2Norm = L2Norm;
            raw.MinVal = MinVal;
            raw.MaxVal = MaxVal;
            raw.PathId = PathId;
            raw.PayloadBytes = PayloadBytes;
            raw.PointKind = (byte)PointKind;
            return raw;
        }
    }

    /// <summary>Managed value mirroring `SynopStepBoundaryMarkerInfo` (32B C99 POD).</summary>
    public readonly struct StepBoundaryMarkerInfo
    {
        public readonly ulong StepIndex;
        public readonly ulong MicroBatchIdx;
        public readonly ulong Epoch;
        public readonly ulong Flags;

        public StepBoundaryMarkerInfo(ulong stepIndex, ulong microBatchIdx = 0UL, ulong epoch = 0UL, ulong flags = 0UL)
        {
            StepIndex = stepIndex;
            MicroBatchIdx = microBatchIdx;
            Epoch = epoch;
            Flags = flags;
        }

        internal StepBoundaryMarkerInfo(SynopStepBoundaryMarkerInfoNative raw)
        {
            StepIndex = raw.StepIndex;
            MicroBatchIdx = raw.MicroBatchIdx;
            Epoch = raw.Epoch;
            Flags = raw.Flags;
        }

        internal SynopStepBoundaryMarkerInfoNative ToNative()
        {
            return new SynopStepBoundaryMarkerInfoNative
            {
                StepIndex = StepIndex,
                MicroBatchIdx = MicroBatchIdx,
                Epoch = Epoch,
                Flags = Flags,
            };
        }
    }

    /// <summary>Managed snapshot of `SynopPluginSummaryInfo` (192B C99 POD).</summary>
    public readonly struct PluginSummaryInfo
    {
        public readonly string Name;
        public readonly string Description;

        internal unsafe PluginSummaryInfo(SynopPluginSummaryInfoNative* raw)
        {
            Name = NativeMethodsFoundation.DecodeFixedUtf8(raw->Name, 64);
            Description = NativeMethodsFoundation.DecodeFixedUtf8(raw->Description, 128);
        }
    }

    /// <summary>Managed snapshot of `SynopInspectRuntimeCatalog` (24B C99 POD).</summary>
    public readonly struct InspectRuntimeCatalog
    {
        public readonly uint ExportedSymbolCount;
        public readonly uint GradTapBytes;
        public readonly uint ProbeWeaveDirectiveBytes;
        public readonly uint StepBoundaryMarkerBytes;
        public readonly uint HwTelemetrySampleBytes;
        public readonly uint ParamGeometryConfigBytes;

        internal InspectRuntimeCatalog(SynopInspectRuntimeCatalogNative raw)
        {
            ExportedSymbolCount = raw.ExportedSymbolCount;
            GradTapBytes = raw.GradTapBytes;
            ProbeWeaveDirectiveBytes = raw.ProbeWeaveDirectiveBytes;
            StepBoundaryMarkerBytes = raw.StepBoundaryMarkerBytes;
            HwTelemetrySampleBytes = raw.HwTelemetrySampleBytes;
            ParamGeometryConfigBytes = raw.ParamGeometryConfigBytes;
        }
    }

    // ========================================================================
    // Internal IL2CPP-Safe UTF-8 String Array Pinner (`const char* const*`)
    // ========================================================================

    internal static class InspectUtf8PinHelper
    {
        internal static bool TryPinStrings(
            ReadOnlySpan<string> values,
            string paramName,
            out GCHandle[] handles,
            out IntPtr[] pointers,
            out SynopError error)
        {
            int n = values.Length;
            if (n == 0)
            {
                handles = Array.Empty<GCHandle>();
                pointers = Array.Empty<IntPtr>();
                error = default;
                return true;
            }

            handles = new GCHandle[n];
            pointers = new IntPtr[n];
            int allocated = 0;
            try
            {
                for (int i = 0; i < n; i++)
                {
                    string s = values[i];
                    if (s == null)
                    {
                        FreeAll(handles, allocated);
                        handles = Array.Empty<GCHandle>();
                        pointers = Array.Empty<IntPtr>();
                        error = new SynopError(SynopStatus.ErrNullPointer, paramName + " element is null");
                        return false;
                    }
                    int byteCount = Encoding.UTF8.GetByteCount(s);
                    byte[] bytes = new byte[byteCount + 1];
                    if (byteCount > 0)
                    {
                        Encoding.UTF8.GetBytes(s, 0, s.Length, bytes, 0);
                    }
                    bytes[byteCount] = 0;
                    GCHandle h = GCHandle.Alloc(bytes, GCHandleType.Pinned);
                    handles[i] = h;
                    pointers[i] = h.AddrOfPinnedObject();
                    allocated++;
                }
                error = default;
                return true;
            }
            catch
            {
                FreeAll(handles, allocated);
                throw;
            }
        }

        internal static void FreeAll(GCHandle[] handles, int count)
        {
            for (int i = 0; i < count; i++)
            {
                if (handles[i].IsAllocated)
                {
                    handles[i].Free();
                }
            }
        }
    }

    // ========================================================================
    // 1. Stateless Inspection & Domain Forensics (`InspectOps`)
    // ========================================================================

    /// <summary>
    /// Stateless Layer 3b `synop-inspect` forensics: non-finite scanning, parameter geometry,
    /// Hessian eigenspectrum, CKA/Procrustes similarity, GradTap validation, Attention/MoE/SNN
    /// domain forensics, and runtime catalog.
    /// </summary>
    public static class InspectOps
    {
        public static unsafe SynopResult<NonFiniteCounts> ScanNonFinite(Tensor tensor)
        {
            if (tensor == null) return SynopResult<NonFiniteCounts>.Err(SynopStatus.ErrNullPointer, "tensor is null");
            SynopNonFiniteCountsNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_scan_non_finite(tensor.RawHandle, &raw);
            return st == 0u ? SynopResult<NonFiniteCounts>.Ok(new NonFiniteCounts(raw)) : SynopResult<NonFiniteCounts>.FromLastError(st);
        }

        public static unsafe SynopResult<ParamSpectralInfo> AnalyzeParamSpectral(
            Tensor weight,
            uint pathId = 0u,
            ulong seed = 42UL)
        {
            if (weight == null) return SynopResult<ParamSpectralInfo>.Err(SynopStatus.ErrNullPointer, "weight is null");
            SynopParamSpectralInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_analyze_param_spectral(weight.RawHandle, pathId, seed, &raw);
            return st == 0u ? SynopResult<ParamSpectralInfo>.Ok(new ParamSpectralInfo(raw)) : SynopResult<ParamSpectralInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<ParamDistributionInfo> AnalyzeParamDistribution(
            Tensor weight,
            uint pathId = 0u,
            ulong seed = 42UL)
        {
            if (weight == null) return SynopResult<ParamDistributionInfo>.Err(SynopStatus.ErrNullPointer, "weight is null");
            SynopParamDistributionInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_analyze_param_distribution(weight.RawHandle, pathId, seed, &raw);
            return st == 0u
                ? SynopResult<ParamDistributionInfo>.Ok(new ParamDistributionInfo(raw))
                : SynopResult<ParamDistributionInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<ParamDeltaReport> AnalyzeParamDelta(
            Tensor weightA,
            Tensor weightB,
            uint pathId = 0u,
            ulong stepA = 0UL,
            ulong stepB = 1UL,
            ulong seed = 42UL)
        {
            if (weightA == null || weightB == null)
            {
                return SynopResult<ParamDeltaReport>.Err(SynopStatus.ErrNullPointer, "weight is null");
            }
            SynopParamDeltaInfoNative info = default;
            double[] angles = new double[16];
            uint st;
            fixed (double* pAngles = angles)
            {
                st = NativeMethodsInspect.synop_inspect_analyze_param_delta(
                    weightA.RawHandle, weightB.RawHandle, pathId, stepA, stepB, seed, &info, pAngles, (nuint)angles.Length);
            }
            if (st != 0u) return SynopResult<ParamDeltaReport>.FromLastError(st);
            if (info.AngleCount > (uint)angles.Length)
            {
                angles = new double[checked((int)info.AngleCount)];
                fixed (double* pAngles = angles)
                {
                    st = NativeMethodsInspect.synop_inspect_analyze_param_delta(
                        weightA.RawHandle, weightB.RawHandle, pathId, stepA, stepB, seed, &info, pAngles, (nuint)angles.Length);
                }
                if (st != 0u) return SynopResult<ParamDeltaReport>.FromLastError(st);
            }
            int actual = checked((int)info.AngleCount);
            if (actual != angles.Length)
            {
                Array.Resize(ref angles, actual);
            }
            return SynopResult<ParamDeltaReport>.Ok(new ParamDeltaReport(new ParamDeltaInfo(info), angles));
        }

        public static unsafe SynopResult<HessianSpectrumResult> AnalyzeHessianMatrix(
            Tensor hessianMatrix,
            nuint topK = 2,
            nuint traceSamples = 8,
            ulong seed = 42UL)
        {
            if (hessianMatrix == null)
            {
                return SynopResult<HessianSpectrumResult>.Err(SynopStatus.ErrNullPointer, "hessianMatrix is null");
            }
            SynopHessianSpectrumInfoNative info = default;
            int initCap = topK > 0 ? checked((int)topK) : 1;
            double[] eigs = new double[initCap];
            uint st;
            fixed (double* pEigs = eigs)
            {
                st = NativeMethodsInspect.synop_inspect_analyze_hessian_matrix(
                    hessianMatrix.RawHandle, topK, traceSamples, seed, &info, pEigs, (nuint)eigs.Length);
            }
            if (st != 0u) return SynopResult<HessianSpectrumResult>.FromLastError(st);
            if (info.EigenvalueCount > (uint)eigs.Length)
            {
                eigs = new double[checked((int)info.EigenvalueCount)];
                fixed (double* pEigs = eigs)
                {
                    st = NativeMethodsInspect.synop_inspect_analyze_hessian_matrix(
                        hessianMatrix.RawHandle, topK, traceSamples, seed, &info, pEigs, (nuint)eigs.Length);
                }
                if (st != 0u) return SynopResult<HessianSpectrumResult>.FromLastError(st);
            }
            int actual = checked((int)info.EigenvalueCount);
            if (actual != eigs.Length)
            {
                Array.Resize(ref eigs, actual);
            }
            return SynopResult<HessianSpectrumResult>.Ok(new HessianSpectrumResult(new HessianSpectrumInfo(info), eigs));
        }

        public static unsafe SynopResult<double> LinearCka(Tensor x, Tensor y, double epsGuard = 1e-12)
        {
            if (x == null || y == null) return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "operand is null");
            double cka = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_linear_cka(x.RawHandle, y.RawHandle, epsGuard, &cka);
            return st == 0u ? SynopResult<double>.Ok(cka) : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<double> OrthogonalProcrustes(Tensor x, Tensor y, double epsGuard = 1e-12)
        {
            if (x == null || y == null) return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "operand is null");
            double dist = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_orthogonal_procrustes(x.RawHandle, y.RawHandle, epsGuard, &dist);
            return st == 0u ? SynopResult<double>.Ok(dist) : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<GradTapInfo> ValidateGradTap(GradTapInfo tap)
        {
            SynopGradTapInfoNative input = tap.ToNative();
            SynopGradTapInfoNative output = default;
            uint st = NativeMethodsInspect.synop_inspect_grad_tap_validate(&input, &output);
            return st == 0u ? SynopResult<GradTapInfo>.Ok(new GradTapInfo(output)) : SynopResult<GradTapInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<AttentionForensicsInfo> AnalyzeAttentionWeights(Tensor attnProbs)
        {
            if (attnProbs == null) return SynopResult<AttentionForensicsInfo>.Err(SynopStatus.ErrNullPointer, "attnProbs is null");
            SynopAttentionForensicsInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_analyze_attention_weights(attnProbs.RawHandle, &raw);
            return st == 0u
                ? SynopResult<AttentionForensicsInfo>.Ok(new AttentionForensicsInfo(raw))
                : SynopResult<AttentionForensicsInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<MoeRoutingForensicsInfo> AnalyzeMoeRouting(ReadOnlySpan<ulong> expertTokenCounts)
        {
            SynopMoeRoutingForensicsInfoNative raw = default;
            fixed (ulong* p = expertTokenCounts)
            {
                uint st = NativeMethodsInspect.synop_inspect_analyze_moe_routing(p, (nuint)expertTokenCounts.Length, &raw);
                return st == 0u
                    ? SynopResult<MoeRoutingForensicsInfo>.Ok(new MoeRoutingForensicsInfo(raw))
                    : SynopResult<MoeRoutingForensicsInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<SpikeForensicsInfo> AnalyzeSpikeRates(Tensor spikes)
        {
            if (spikes == null) return SynopResult<SpikeForensicsInfo>.Err(SynopStatus.ErrNullPointer, "spikes is null");
            SynopSpikeForensicsInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_analyze_spike_rates(spikes.RawHandle, &raw);
            return st == 0u
                ? SynopResult<SpikeForensicsInfo>.Ok(new SpikeForensicsInfo(raw))
                : SynopResult<SpikeForensicsInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<LogitEntropyForensicsInfo> AnalyzeLogitEntropy(
            Tensor logits,
            double overflowLogitThreshold = 80.0,
            double lowEntropyRatioThreshold = 0.02,
            double highEntropyRatioThreshold = 0.98
        )
        {
            if (logits == null) return SynopResult<LogitEntropyForensicsInfo>.Err(SynopStatus.ErrNullPointer, "logits is null");
            SynopLogitEntropyForensicsInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_analyze_logit_entropy(
                logits.RawHandle,
                overflowLogitThreshold,
                lowEntropyRatioThreshold,
                highEntropyRatioThreshold,
                &raw
            );
            return st == 0u
                ? SynopResult<LogitEntropyForensicsInfo>.Ok(new LogitEntropyForensicsInfo(raw))
                : SynopResult<LogitEntropyForensicsInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<InspectRuntimeCatalog> RuntimeCatalog()
        {
            SynopInspectRuntimeCatalogNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_runtime_catalog(&raw);
            return st == 0u
                ? SynopResult<InspectRuntimeCatalog>.Ok(new InspectRuntimeCatalog(raw))
                : SynopResult<InspectRuntimeCatalog>.FromLastError(st);
        }
    }

    // ========================================================================
    // 2. Activation Distribution Probe & SmoothQuant Channel Equalization
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopActivationProbeHandle`.</summary>
    public sealed class ActivationDistributionProbe : IDisposable
    {
        private IntPtr _handle;

        internal ActivationDistributionProbe(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ActivationDistributionProbe()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_activation_probe_free(h);
            }
        }

        public static unsafe SynopResult<ActivationDistributionProbe> Create(
            double outlierSigma = 3.0,
            float migrationAlpha = 0.5f,
            float epsGuard = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_activation_probe_new(outlierSigma, migrationAlpha, epsGuard, &raw);
            return st == 0u
                ? SynopResult<ActivationDistributionProbe>.Ok(new ActivationDistributionProbe(raw))
                : SynopResult<ActivationDistributionProbe>.FromLastError(st);
        }

        public SynopUnitResult ObserveActivation(uint pathId, Tensor activation)
        {
            if (activation == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "activation is null"));
            }
            uint st = NativeMethodsInspect.synop_inspect_activation_probe_observe(_handle, pathId, activation.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<ActivationStatsInfo> FinalizePath(uint pathId)
        {
            SynopActivationStatsInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_activation_probe_finalize_path(_handle, pathId, &raw);
            return st == 0u
                ? SynopResult<ActivationStatsInfo>.Ok(new ActivationStatsInfo(raw))
                : SynopResult<ActivationStatsInfo>.FromLastError(st);
        }

        public unsafe SynopResult<ChannelEqualizationResult> ComputeChannelEqualization(uint pathId, Tensor weight)
        {
            if (weight == null)
            {
                return SynopResult<ChannelEqualizationResult>.Err(SynopStatus.ErrNullPointer, "weight is null");
            }
            SynopChannelEqualizationInfoNative info = default;
            uint st = NativeMethodsInspect.synop_inspect_activation_probe_channel_equalization(
                _handle, pathId, weight.RawHandle, &info, null, 0);
            if (st != 0u) return SynopResult<ChannelEqualizationResult>.FromLastError(st);
            int count = checked((int)info.ScaleCount);
            float[] scales = count > 0 ? new float[count] : Array.Empty<float>();
            if (count > 0)
            {
                fixed (float* pScales = scales)
                {
                    st = NativeMethodsInspect.synop_inspect_activation_probe_channel_equalization(
                        _handle, pathId, weight.RawHandle, &info, pScales, (nuint)scales.Length);
                    if (st != 0u) return SynopResult<ChannelEqualizationResult>.FromLastError(st);
                }
            }
            return SynopResult<ChannelEqualizationResult>.Ok(
                new ChannelEqualizationResult(new ChannelEqualizationInfo(info), scales));
        }
    }

    // ========================================================================
    // 3. Gradient Conflict Barrier & Streaming SNR Analyzer
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopGradConflictAnalyzerHandle`.</summary>
    public sealed class GradConflictAnalyzer : IDisposable
    {
        private IntPtr _handle;

        internal GradConflictAnalyzer(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~GradConflictAnalyzer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_grad_conflict_free(h);
            }
        }

        public static unsafe SynopResult<GradConflictAnalyzer> Create(
            GradStage stage = GradStage.PostSync,
            double eps = 1e-12)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_grad_conflict_new((byte)stage, eps, &raw);
            return st == 0u
                ? SynopResult<GradConflictAnalyzer>.Ok(new GradConflictAnalyzer(raw))
                : SynopResult<GradConflictAnalyzer>.FromLastError(st);
        }

        public SynopUnitResult SubmitGrad(
            ulong taskId,
            uint pathId,
            Tensor grad,
            GradStage stage = GradStage.PostSync)
        {
            if (grad == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            }
            uint st = NativeMethodsInspect.synop_inspect_grad_conflict_submit(
                _handle, taskId, pathId, (byte)stage, grad.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<GradConflictInfo[]> FinalizeTask(ulong taskId)
        {
            nuint count = 0;
            uint st = NativeMethodsInspect.synop_inspect_grad_conflict_finalize_task(_handle, taskId, &count);
            if (st != 0u) return SynopResult<GradConflictInfo[]>.FromLastError(st);
            int cap = checked((int)count);
            if (cap == 0) return SynopResult<GradConflictInfo[]>.Ok(Array.Empty<GradConflictInfo>());
            SynopGradConflictInfoNative[] rawItems = new SynopGradConflictInfoNative[cap];
            nuint actual = 0;
            fixed (SynopGradConflictInfoNative* p = rawItems)
            {
                st = NativeMethodsInspect.synop_inspect_grad_conflict_copy_results(_handle, p, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<GradConflictInfo[]>.FromLastError(st);
            }
            int n = checked((int)actual);
            GradConflictInfo[] result = new GradConflictInfo[n];
            for (int i = 0; i < n; i++)
            {
                result[i] = new GradConflictInfo(rawItems[i]);
            }
            return SynopResult<GradConflictInfo[]>.Ok(result);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopGradSnrAnalyzerHandle`.</summary>
    public sealed class GradScaleAndSnrAnalyzer : IDisposable
    {
        private IntPtr _handle;

        internal GradScaleAndSnrAnalyzer(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~GradScaleAndSnrAnalyzer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_grad_snr_free(h);
            }
        }

        public static unsafe SynopResult<GradScaleAndSnrAnalyzer> Create(double eps = 1e-12)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_grad_snr_new(eps, &raw);
            return st == 0u
                ? SynopResult<GradScaleAndSnrAnalyzer>.Ok(new GradScaleAndSnrAnalyzer(raw))
                : SynopResult<GradScaleAndSnrAnalyzer>.FromLastError(st);
        }

        public SynopUnitResult ObserveMicrobatchGrad(uint pathId, Tensor grad)
        {
            if (grad == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "grad is null"));
            }
            uint st = NativeMethodsInspect.synop_inspect_grad_snr_observe(_handle, pathId, grad.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<GradSnrInfo> FinalizePath(uint pathId, double paramL2Norm, double lrHint)
        {
            SynopGradSnrInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_grad_snr_finalize_path(
                _handle, pathId, paramL2Norm, lrHint, &raw);
            return st == 0u ? SynopResult<GradSnrInfo>.Ok(new GradSnrInfo(raw)) : SynopResult<GradSnrInfo>.FromLastError(st);
        }
    }

    // ========================================================================
    // 4. N-Shadow Quantization Sensitivity Forensics
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopQuantForensicsHandle`.</summary>
    public sealed class QuantSensitivityForensics : IDisposable
    {
        private IntPtr _handle;

        internal QuantSensitivityForensics(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~QuantSensitivityForensics()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_quant_forensics_free(h);
            }
        }

        public static unsafe SynopResult<QuantSensitivityForensics> Create(
            ReadOnlySpan<string> candidateSchemes,
            string fallbackDtype = "bf16",
            float minSafeSqnrDb = 20.0f)
        {
            if (fallbackDtype == null)
            {
                return SynopResult<QuantSensitivityForensics>.Err(SynopStatus.ErrNullPointer, "fallbackDtype is null");
            }
            if (!InspectUtf8PinHelper.TryPinStrings(
                    candidateSchemes,
                    "candidateSchemes",
                    out GCHandle[] handles,
                    out IntPtr[] ptrs,
                    out SynopError pinErr))
            {
                return SynopResult<QuantSensitivityForensics>.Err(pinErr);
            }
            try
            {
                int fbCap = Encoding.UTF8.GetByteCount(fallbackDtype) + 1;
                Span<byte> fbBuf = fbCap <= 128 ? stackalloc byte[fbCap] : new byte[fbCap];
                NativeMethodsFoundation.WriteUtf8NullTerminated(fallbackDtype, fbBuf);
                IntPtr raw = IntPtr.Zero;
                fixed (IntPtr* pSchemes = ptrs)
                fixed (byte* pFb = fbBuf)
                {
                    uint st = NativeMethodsInspect.synop_inspect_quant_forensics_new(
                        pSchemes, (nuint)ptrs.Length, pFb, minSafeSqnrDb, &raw);
                    return st == 0u
                        ? SynopResult<QuantSensitivityForensics>.Ok(new QuantSensitivityForensics(raw))
                        : SynopResult<QuantSensitivityForensics>.FromLastError(st);
                }
            }
            finally
            {
                InspectUtf8PinHelper.FreeAll(handles, handles.Length);
            }
        }

        public SynopUnitResult Observe(uint pathId, Tensor cleanTensor)
        {
            if (cleanTensor == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "cleanTensor is null"));
            }
            uint st = NativeMethodsInspect.synop_inspect_quant_forensics_observe(_handle, pathId, cleanTensor.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<LayerQuantMetricsInfo?> MetricsFor(uint pathId, string scheme)
        {
            if (scheme == null)
            {
                return SynopResult<LayerQuantMetricsInfo?>.Err(SynopStatus.ErrNullPointer, "scheme is null");
            }
            int cap = Encoding.UTF8.GetByteCount(scheme) + 1;
            Span<byte> buf = cap <= 128 ? stackalloc byte[cap] : new byte[cap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(scheme, buf);
            SynopLayerQuantMetricsInfoNative raw = default;
            byte found = 0;
            fixed (byte* pScheme = buf)
            {
                uint st = NativeMethodsInspect.synop_inspect_quant_forensics_metrics_for(
                    _handle, pathId, pScheme, &raw, &found);
                if (st != 0u) return SynopResult<LayerQuantMetricsInfo?>.FromLastError(st);
                return SynopResult<LayerQuantMetricsInfo?>.Ok(found != 0 ? new LayerQuantMetricsInfo(raw) : (LayerQuantMetricsInfo?)null);
            }
        }

        public unsafe SynopResult<QuantRecommendationResult> RecommendPrecisionMap(
            float? minSafeSqnrDb = null,
            ulong reportEpoch = 1UL)
        {
            SynopQuantRecommendationHeaderNative hdr = default;
            uint st = NativeMethodsInspect.synop_inspect_quant_forensics_recommend(
                _handle,
                minSafeSqnrDb.HasValue,
                minSafeSqnrDb ?? 0.0f,
                reportEpoch,
                &hdr,
                null,
                0);
            if (st != 0u) return SynopResult<QuantRecommendationResult>.FromLastError(st);

            int count = checked((int)hdr.RecommendationCount);
            QuantPathRecInfo[] recs = count > 0 ? new QuantPathRecInfo[count] : Array.Empty<QuantPathRecInfo>();
            if (count > 0)
            {
                SynopQuantPathRecInfoNative[] rawRecs = new SynopQuantPathRecInfoNative[count];
                fixed (SynopQuantPathRecInfoNative* pRecs = rawRecs)
                {
                    st = NativeMethodsInspect.synop_inspect_quant_forensics_recommend(
                        _handle,
                        minSafeSqnrDb.HasValue,
                        minSafeSqnrDb ?? 0.0f,
                        reportEpoch,
                        &hdr,
                        pRecs,
                        (nuint)rawRecs.Length);
                    if (st != 0u) return SynopResult<QuantRecommendationResult>.FromLastError(st);
                    int actual = checked((int)hdr.RecommendationCount);
                    if (actual < count)
                    {
                        recs = new QuantPathRecInfo[actual];
                    }
                    int copyCount = actual < rawRecs.Length ? actual : rawRecs.Length;
                    for (int i = 0; i < copyCount; i++)
                    {
                        recs[i] = new QuantPathRecInfo(&pRecs[i]);
                    }
                }
            }
            return SynopResult<QuantRecommendationResult>.Ok(
                new QuantRecommendationResult(new QuantRecommendationHeader(hdr), recs));
        }
    }

    // ========================================================================
    // 5. Online Welford, TelemetryCollector & InspectReport
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopOnlineWelfordHandle`.</summary>
    public sealed class OnlineWelfordState : IDisposable
    {
        private IntPtr _handle;

        internal OnlineWelfordState(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~OnlineWelfordState()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_welford_free(h);
            }
        }

        public static unsafe SynopResult<OnlineWelfordState> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_welford_new(&raw);
            return st == 0u
                ? SynopResult<OnlineWelfordState>.Ok(new OnlineWelfordState(raw))
                : SynopResult<OnlineWelfordState>.FromLastError(st);
        }

        public unsafe SynopUnitResult Update(ReadOnlySpan<float> values)
        {
            fixed (float* p = values)
            {
                uint st = NativeMethodsInspect.synop_inspect_welford_update_f32(_handle, p, (nuint)values.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<ulong> Count()
        {
            ulong val = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_welford_count(_handle, &val);
            return st == 0u ? SynopResult<ulong>.Ok(val) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<double> Mean()
        {
            double val = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_welford_mean(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> Variance()
        {
            double val = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_welford_variance(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> StdDev()
        {
            double val = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_welford_std(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> L2Norm()
        {
            double val = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_welford_l2_norm(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> Skewness()
        {
            double val = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_welford_skewness(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }

        public unsafe SynopResult<double> ExcessKurtosis()
        {
            double val = 0.0;
            uint st = NativeMethodsInspect.synop_inspect_welford_excess_kurtosis(_handle, &val);
            return st == 0u ? SynopResult<double>.Ok(val) : SynopResult<double>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopTelemetryCollectorHandle`.</summary>
    public sealed class TelemetryCollector : IDisposable
    {
        private IntPtr _handle;

        internal TelemetryCollector(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~TelemetryCollector()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_telemetry_free(h);
            }
        }

        public static unsafe SynopResult<TelemetryCollector> Create(nuint maxSamples = 256)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_telemetry_new(maxSamples, &raw);
            return st == 0u
                ? SynopResult<TelemetryCollector>.Ok(new TelemetryCollector(raw))
                : SynopResult<TelemetryCollector>.FromLastError(st);
        }

        public SynopUnitResult Record(ulong allocatedBytes, ulong peakBytes, ulong kernelLaunches, ulong elapsedUs)
        {
            uint st = NativeMethodsInspect.synop_inspect_telemetry_record(
                _handle, allocatedBytes, peakBytes, kernelLaunches, elapsedUs);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<ulong> MaxPeakBytes()
        {
            ulong peak = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_telemetry_max_peak_bytes(_handle, &peak);
            return st == 0u ? SynopResult<ulong>.Ok(peak) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<HwTelemetrySampleInfo[]> Snapshot()
        {
            nuint count = 0;
            uint st = NativeMethodsInspect.synop_inspect_telemetry_snapshot(_handle, null, 0, &count);
            if (st != 0u) return SynopResult<HwTelemetrySampleInfo[]>.FromLastError(st);
            int cap = checked((int)count);
            if (cap == 0) return SynopResult<HwTelemetrySampleInfo[]>.Ok(Array.Empty<HwTelemetrySampleInfo>());
            SynopHwTelemetrySampleInfoNative[] rawSamples = new SynopHwTelemetrySampleInfoNative[cap];
            nuint actual = 0;
            fixed (SynopHwTelemetrySampleInfoNative* p = rawSamples)
            {
                st = NativeMethodsInspect.synop_inspect_telemetry_snapshot(_handle, p, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<HwTelemetrySampleInfo[]>.FromLastError(st);
            }
            int n = checked((int)actual);
            HwTelemetrySampleInfo[] result = new HwTelemetrySampleInfo[n];
            for (int i = 0; i < n; i++)
            {
                result[i] = new HwTelemetrySampleInfo(rawSamples[i]);
            }
            return SynopResult<HwTelemetrySampleInfo[]>.Ok(result);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopInspectReportHandle`.</summary>
    public sealed class InspectReport : IDisposable
    {
        private IntPtr _handle;

        internal InspectReport(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~InspectReport()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_report_free(h);
            }
        }

        public static unsafe SynopResult<InspectReport> Create(ulong stepIndex)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_report_new(stepIndex, &raw);
            return st == 0u
                ? SynopResult<InspectReport>.Ok(new InspectReport(raw))
                : SynopResult<InspectReport>.FromLastError(st);
        }

        public unsafe SynopUnitResult PushFinding(InspectSeverity severity, uint pathId, string message)
        {
            if (message == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "message is null"));
            }
            int cap = Encoding.UTF8.GetByteCount(message) + 1;
            Span<byte> buf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            NativeMethodsFoundation.WriteUtf8NullTerminated(message, buf);
            fixed (byte* pMsg = buf)
            {
                uint st = NativeMethodsInspect.synop_inspect_report_push_finding(_handle, (byte)severity, pathId, pMsg);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<bool> HasCritical()
        {
            byte hasCrit = 0;
            uint st = NativeMethodsInspect.synop_inspect_report_has_critical(_handle, &hasCrit);
            return st == 0u ? SynopResult<bool>.Ok(hasCrit != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> CountBySeverity(InspectSeverity severity)
        {
            nuint count = 0;
            uint st = NativeMethodsInspect.synop_inspect_report_count_by_severity(_handle, (byte)severity, &count);
            return st == 0u ? SynopResult<nuint>.Ok(count) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<string> FormatWarnings(InspectSeverity minSeverity = InspectSeverity.Warn)
        {
            nuint needed = 0;
            uint st = NativeMethodsInspect.synop_inspect_report_format_warnings(_handle, (byte)minSeverity, null, 0, &needed);
            if (st != 0u) return SynopResult<string>.FromLastError(st);
            if (needed == 0) return SynopResult<string>.Ok(string.Empty);
            byte[] buf = new byte[(int)needed + 1];
            fixed (byte* p = buf)
            {
                st = NativeMethodsInspect.synop_inspect_report_format_warnings(_handle, (byte)minSeverity, p, (nuint)buf.Length, &needed);
                if (st != 0u) return SynopResult<string>.FromLastError(st);
                return SynopResult<string>.Ok(Encoding.UTF8.GetString(buf, 0, (int)needed));
            }
        }

        public unsafe SynopResult<ulong> EmitWarningsStderr(InspectSeverity minSeverity = InspectSeverity.Warn)
        {
            ulong count = 0;
            uint st = NativeMethodsInspect.synop_inspect_report_emit_warnings_stderr(_handle, (byte)minSeverity, &count);
            return st == 0u ? SynopResult<ulong>.Ok(count) : SynopResult<ulong>.FromLastError(st);
        }
    }

    // ========================================================================
    // 6. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopProbeSessionStreamHandle`.</summary>
    public sealed class ProbeSessionStream : IDisposable
    {
        private IntPtr _handle;

        internal ProbeSessionStream(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ProbeSessionStream()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_stream_free(h);
            }
        }

        public unsafe SynopResult<ulong> SessionId()
        {
            ulong id = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_stream_session_id(_handle, &id);
            return st == 0u ? SynopResult<ulong>.Ok(id) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsClosed()
        {
            byte closed = 0;
            uint st = NativeMethodsInspect.synop_inspect_stream_is_closed(_handle, &closed);
            return st == 0u ? SynopResult<bool>.Ok(closed != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<ProbeSignatureBits> ActiveSignatureBits()
        {
            ulong bits = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_stream_active_signature_bits(_handle, &bits);
            return st == 0u
                ? SynopResult<ProbeSignatureBits>.Ok((ProbeSignatureBits)bits)
                : SynopResult<ProbeSignatureBits>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> PublishedCount()
        {
            ulong count = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_stream_published_count(_handle, &count);
            return st == 0u ? SynopResult<ulong>.Ok(count) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> DroppedCount()
        {
            ulong count = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_stream_dropped_count(_handle, &count);
            return st == 0u ? SynopResult<ulong>.Ok(count) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<bool> PublishRecord(ProbeStreamRecordInfo rec)
        {
            SynopProbeStreamRecordInfoNative raw = rec.ToNative();
            byte accepted = 0;
            uint st = NativeMethodsInspect.synop_inspect_stream_publish_record(_handle, &raw, &accepted);
            return st == 0u ? SynopResult<bool>.Ok(accepted != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<ProbeStreamRecordInfo[]> DrainRecords()
        {
            nuint count = 0;
            uint st = NativeMethodsInspect.synop_inspect_stream_drain_records(_handle, &count);
            if (st != 0u) return SynopResult<ProbeStreamRecordInfo[]>.FromLastError(st);
            int cap = checked((int)count);
            if (cap == 0) return SynopResult<ProbeStreamRecordInfo[]>.Ok(Array.Empty<ProbeStreamRecordInfo>());
            SynopProbeStreamRecordInfoNative[] rawRecords = new SynopProbeStreamRecordInfoNative[cap];
            nuint actual = 0;
            fixed (SynopProbeStreamRecordInfoNative* p = rawRecords)
            {
                st = NativeMethodsInspect.synop_inspect_stream_copy_drained_records(_handle, p, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<ProbeStreamRecordInfo[]>.FromLastError(st);
            }
            int n = checked((int)actual);
            ProbeStreamRecordInfo[] result = new ProbeStreamRecordInfo[n];
            for (int i = 0; i < n; i++)
            {
                result[i] = new ProbeStreamRecordInfo(rawRecords[i]);
            }
            return SynopResult<ProbeStreamRecordInfo[]>.Ok(result);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopProbeSessionHandle`.</summary>
    public sealed class ProbeSession : IDisposable
    {
        private IntPtr _handle;

        internal ProbeSession(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ProbeSession()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_session_free(h);
            }
        }

        public unsafe SynopResult<ulong> SessionId()
        {
            ulong id = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_session_id(_handle, &id);
            return st == 0u ? SynopResult<ulong>.Ok(id) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ProbeSignatureBits> ActiveSignatureBits()
        {
            ulong bits = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_session_active_signature_bits(_handle, &bits);
            return st == 0u
                ? SynopResult<ProbeSignatureBits>.Ok((ProbeSignatureBits)bits)
                : SynopResult<ProbeSignatureBits>.FromLastError(st);
        }

        public unsafe SynopResult<ProbeSessionStream> Stream()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_session_stream(_handle, &raw);
            return st == 0u
                ? SynopResult<ProbeSessionStream>.Ok(new ProbeSessionStream(raw))
                : SynopResult<ProbeSessionStream>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> Detach()
        {
            ulong published = 0UL;
            uint st = NativeMethodsInspect.synop_inspect_session_detach(_handle, &published);
            return st == 0u ? SynopResult<ulong>.Ok(published) : SynopResult<ulong>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopActiveSessionRegistryHandle`.</summary>
    public sealed class ActiveSessionRegistry : IDisposable
    {
        private IntPtr _handle;

        internal ActiveSessionRegistry(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ActiveSessionRegistry()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_registry_free(h);
            }
        }

        public static unsafe SynopResult<ActiveSessionRegistry> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_registry_new(&raw);
            return st == 0u
                ? SynopResult<ActiveSessionRegistry>.Ok(new ActiveSessionRegistry(raw))
                : SynopResult<ActiveSessionRegistry>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsDetached()
        {
            byte detached = 0;
            uint st = NativeMethodsInspect.synop_inspect_registry_is_detached(_handle, &detached);
            return st == 0u ? SynopResult<bool>.Ok(detached != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ActiveSessionCount()
        {
            nuint count = 0;
            uint st = NativeMethodsInspect.synop_inspect_registry_active_session_count(_handle, &count);
            return st == 0u ? SynopResult<nuint>.Ok(count) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<ProbeSession> AttachGlobal(
            ProbeSignatureBits signatureBits = ProbeSignatureBits.ForwardTap,
            ReadOnlySpan<ProbeWeaveDirectiveInfo> directives = default,
            nuint maxRecords = 4096,
            nuint maxBytes = 67108864)
        {
            int count = directives.Length;
            Span<SynopProbeWeaveDirectiveInfoNative> rawDirs =
                count <= 16 ? stackalloc SynopProbeWeaveDirectiveInfoNative[count] : new SynopProbeWeaveDirectiveInfoNative[count];
            for (int i = 0; i < count; i++)
            {
                rawDirs[i] = directives[i].ToNative();
            }
            IntPtr rawSession = IntPtr.Zero;
            fixed (SynopProbeWeaveDirectiveInfoNative* pDirs = rawDirs)
            {
                uint st = NativeMethodsInspect.synop_inspect_registry_attach_global(
                    _handle,
                    (ulong)signatureBits,
                    pDirs,
                    (nuint)count,
                    maxRecords,
                    maxBytes,
                    &rawSession);
                return st == 0u
                    ? SynopResult<ProbeSession>.Ok(new ProbeSession(rawSession))
                    : SynopResult<ProbeSession>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> EmitTap(ProbeSignatureBits requiredSigBits, ProbeStreamRecordInfo rec)
        {
            SynopProbeStreamRecordInfoNative raw = rec.ToNative();
            nuint delivered = 0;
            uint st = NativeMethodsInspect.synop_inspect_registry_emit_tap(
                _handle, (ulong)requiredSigBits, &raw, &delivered);
            return st == 0u ? SynopResult<nuint>.Ok(delivered) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopUnitResult PushStepBoundary(StepBoundaryMarkerInfo marker)
        {
            SynopStepBoundaryMarkerInfoNative raw = marker.ToNative();
            uint st = NativeMethodsInspect.synop_inspect_registry_push_step_boundary(_handle, &raw);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<StepBoundaryMarkerInfo> LatestStepBoundary()
        {
            SynopStepBoundaryMarkerInfoNative raw = default;
            uint st = NativeMethodsInspect.synop_inspect_registry_latest_step_boundary(_handle, &raw);
            return st == 0u
                ? SynopResult<StepBoundaryMarkerInfo>.Ok(new StepBoundaryMarkerInfo(raw))
                : SynopResult<StepBoundaryMarkerInfo>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopPluginRegistryHandle`.</summary>
    public sealed class PluginRegistry : IDisposable
    {
        private IntPtr _handle;

        internal PluginRegistry(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PluginRegistry()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsInspect.synop_inspect_plugin_registry_free(h);
            }
        }

        public static unsafe SynopResult<PluginRegistry> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsInspect.synop_inspect_plugin_registry_new(&raw);
            return st == 0u
                ? SynopResult<PluginRegistry>.Ok(new PluginRegistry(raw))
                : SynopResult<PluginRegistry>.FromLastError(st);
        }

        public unsafe SynopResult<PluginSummaryInfo[]> Summaries()
        {
            nuint count = 0;
            uint st = NativeMethodsInspect.synop_inspect_plugin_registry_summaries(_handle, null, 0, &count);
            if (st != 0u) return SynopResult<PluginSummaryInfo[]>.FromLastError(st);
            int cap = checked((int)count);
            if (cap == 0) return SynopResult<PluginSummaryInfo[]>.Ok(Array.Empty<PluginSummaryInfo>());
            SynopPluginSummaryInfoNative[] rawSummaries = new SynopPluginSummaryInfoNative[cap];
            nuint actual = 0;
            fixed (SynopPluginSummaryInfoNative* p = rawSummaries)
            {
                st = NativeMethodsInspect.synop_inspect_plugin_registry_summaries(_handle, p, (nuint)cap, &actual);
                if (st != 0u) return SynopResult<PluginSummaryInfo[]>.FromLastError(st);
                int n = checked((int)actual);
                PluginSummaryInfo[] result = new PluginSummaryInfo[n];
                for (int i = 0; i < n; i++)
                {
                    result[i] = new PluginSummaryInfo(&p[i]);
                }
                return SynopResult<PluginSummaryInfo[]>.Ok(result);
            }
        }
    }
}
