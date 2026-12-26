using System;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Nn
{
    // ============================================================================
    // Strongly-Typed Dispatch Enums (exact C99 tag parity with `synop_c_nn.h`)
    // ============================================================================

    public enum ActivationKind : uint
    {
        Relu = 0u,
        Gelu = 1u,
        Silu = 2u,
        Sigmoid = 3u,
        Tanh = 4u,
    }

    public enum UpsampleMode : uint
    {
        Nearest = 0u,
        Bilinear = 1u,
    }

    public enum PadMode : uint
    {
        Zero = 0u,
        Reflection = 1u,
        Replication = 2u,
    }

    public enum InputInjectionMode : uint
    {
        None = 0u,
        Additive = 1u,
        Gated = 2u,
    }

    public enum AffinityKind : uint
    {
        Softmax = 0u,
        Sigmoid = 1u,
    }

    public enum PredictionType : uint
    {
        Epsilon = 0u,
        Sample = 1u,
        VPrediction = 2u,
    }

    public enum VarianceType : uint
    {
        FixedSmall = 0u,
        FixedLarge = 1u,
    }

    public enum ScatterReduceOp : uint
    {
        Sum = 0u,
        Mean = 1u,
        Max = 2u,
    }

    public enum SurrogateGradKind : uint
    {
        FastSigmoid = 0u,
        Atan = 1u,
        SuperSpike = 2u,
        Triangular = 3u,
    }

    public enum SpikeResetMode : uint
    {
        ZeroHard = 0u,
        SubtractSoft = 1u,
    }

    public enum AelifPreset : uint
    {
        Adapting = 0u,
        Bursting = 1u,
        Tonic = 2u,
    }

    public enum IzhikevichPreset : uint
    {
        RegularSpiking = 0u,
        FastSpiking = 1u,
        Chattering = 2u,
    }

    public enum ActionHeadMode : uint
    {
        DirectRegression = 0u,
        FlowVelocity = 1u,
    }

    public enum SamplerKind : uint
    {
        Sequential = 0u,
        Random = 1u,
        Weighted = 2u,
    }

    public enum DLoopConfidenceMetric : uint
    {
        SumLogProb = 0u,
        MeanLogProb = 1u,
        ProductProb = 2u,
    }

    // ============================================================================
    // Managed POD Mirrors (7 C99 POD Structs)
    // ============================================================================

    /// <summary>Managed mirror of `SynopNnLlamaConfig` (32B C99 POD).</summary>
    public struct LlamaConfig
    {
        public uint VocabSize;
        public uint DModel;
        public uint NLayers;
        public uint NHeads;
        public uint NKvHeads;
        public uint DFf;
        public float RopeTheta;
        public float RmsEps;

        public LlamaConfig(
            uint vocabSize,
            uint dModel,
            uint nLayers,
            uint nHeads,
            uint nKvHeads,
            uint dFf,
            float ropeTheta = 10000.0f,
            float rmsEps = 1e-5f)
        {
            VocabSize = vocabSize;
            DModel = dModel;
            NLayers = nLayers;
            NHeads = nHeads;
            NKvHeads = nKvHeads;
            DFf = dFf;
            RopeTheta = ropeTheta;
            RmsEps = rmsEps;
        }

        internal SynopNnLlamaConfigNative ToNative()
        {
            return new SynopNnLlamaConfigNative
            {
                VocabSize = VocabSize,
                DModel = DModel,
                NLayers = NLayers,
                NHeads = NHeads,
                NKvHeads = NKvHeads,
                DFf = DFf,
                RopeTheta = RopeTheta,
                RmsEps = RmsEps,
            };
        }
    }

    /// <summary>Managed mirror of `SynopNnRaonProjectionMetrics` (16B C99 POD).</summary>
    public readonly struct RaonProjectionMetrics
    {
        public readonly double Rho;
        public readonly double Gamma;

        internal RaonProjectionMetrics(SynopNnRaonProjectionMetricsNative raw)
        {
            Rho = raw.Rho;
            Gamma = raw.Gamma;
        }
    }

    /// <summary>Managed mirror of `SynopNnMoeTelemetry` (32B C99 POD).</summary>
    public readonly struct MoeTelemetry
    {
        public readonly double TotalBalanceLoss;
        public readonly double LoadCv;
        public readonly uint NumTokens;
        public readonly uint TopK;
        public readonly uint TotalRoutedAssignments;
        public readonly uint DroppedAssignments;

        internal MoeTelemetry(SynopNnMoeTelemetryNative raw)
        {
            TotalBalanceLoss = raw.TotalBalanceLoss;
            LoadCv = raw.LoadCv;
            NumTokens = raw.NumTokens;
            TopK = raw.TopK;
            TotalRoutedAssignments = raw.TotalRoutedAssignments;
            DroppedAssignments = raw.DroppedAssignments;
        }
    }

    /// <summary>Managed mirror of `SynopNnMaskedDiffusionElbo` (16B C99 POD).</summary>
    public readonly struct MaskedDiffusionElbo
    {
        public readonly double Loss;
        public readonly uint MaskedCount;

        internal MaskedDiffusionElbo(SynopNnMaskedDiffusionElboNative raw)
        {
            Loss = raw.Loss;
            MaskedCount = raw.MaskedCount;
        }
    }

    /// <summary>Managed mirror of `SynopNnBitPackedStats` (16B C99 POD).</summary>
    public readonly struct BitPackedStats
    {
        public readonly double Density;
        public readonly uint ActiveEvents;

        internal BitPackedStats(SynopNnBitPackedStatsNative raw)
        {
            Density = raw.Density;
            ActiveEvents = raw.ActiveEvents;
        }
    }

    /// <summary>Managed mirror of `SynopNnDiffusionStepConfig` (32B C99 POD).</summary>
    public struct DiffusionStepConfig
    {
        public PredictionType PredictionType;
        public VarianceType VarianceType;
        public uint NumInferenceSteps;
        public float? ClipSample;
        public float? DynamicThresholdingRatio;
        public float FlowSChurn;
        public float FlowSNoise;

        internal SynopNnDiffusionStepConfigNative ToNative()
        {
            SynopNnDiffusionStepConfigNative native = default;
            native.PredictionType = (uint)PredictionType;
            native.VarianceType = (uint)VarianceType;
            native.NumInferenceSteps = NumInferenceSteps;
            native.ClipSample = ClipSample ?? 0.0f;
            native.DynamicThresholdingRatio = DynamicThresholdingRatio ?? 0.0f;
            native.HasClipSample = ClipSample.HasValue ? (byte)1 : (byte)0;
            native.HasDynamicThresholding = DynamicThresholdingRatio.HasValue ? (byte)1 : (byte)0;
            native.FlowSChurn = FlowSChurn;
            native.FlowSNoise = FlowSNoise;
            return native;
        }
    }

    /// <summary>Managed mirror of `SynopNnCatalog` (64B C99 POD).</summary>
    public readonly struct NnCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint LinearBytes;
        public readonly uint LlamaConfigBytes;
        public readonly uint LlamaModelBytes;
        public readonly uint KvCacheBytes;
        public readonly uint UniversalAttnBytes;
        public readonly uint LinearAttnBytes;
        public readonly uint UniversalMoeBytes;
        public readonly uint SparseAttnBytes;
        public readonly uint EngramBlockBytes;
        public readonly uint HNetBlockBytes;
        public readonly uint NoiseFlowSchedulerBytes;
        public readonly uint DiscreteDiffusionBytes;
        public readonly uint SpikformerBlockBytes;
        public readonly uint GraphBatchBytes;
        public readonly uint ActionDynamicsBytes;

        internal NnCatalog(SynopNnCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            LinearBytes = raw.LinearBytes;
            LlamaConfigBytes = raw.LlamaConfigBytes;
            LlamaModelBytes = raw.LlamaModelBytes;
            KvCacheBytes = raw.KvCacheBytes;
            UniversalAttnBytes = raw.UniversalAttnBytes;
            LinearAttnBytes = raw.LinearAttnBytes;
            UniversalMoeBytes = raw.UniversalMoeBytes;
            SparseAttnBytes = raw.SparseAttnBytes;
            EngramBlockBytes = raw.EngramBlockBytes;
            HNetBlockBytes = raw.HNetBlockBytes;
            NoiseFlowSchedulerBytes = raw.NoiseFlowSchedulerBytes;
            DiscreteDiffusionBytes = raw.DiscreteDiffusionBytes;
            SpikformerBlockBytes = raw.SpikformerBlockBytes;
            GraphBatchBytes = raw.GraphBatchBytes;
            ActionDynamicsBytes = raw.ActionDynamicsBytes;
        }
    }

    // ============================================================================
    // Structured Multi-Value Outputs
    // ============================================================================

    public readonly struct LinearDims
    {
        public readonly nuint InFeatures;
        public readonly nuint OutFeatures;

        public LinearDims(nuint inFeatures, nuint outFeatures)
        {
            InFeatures = inFeatures;
            OutFeatures = outFeatures;
        }
    }

    public readonly struct RunningNormTensors : IDisposable
    {
        public readonly Tensor RunningMean;
        public readonly Tensor RunningVar;

        public RunningNormTensors(Tensor runningMean, Tensor runningVar)
        {
            RunningMean = runningMean;
            RunningVar = runningVar;
        }

        public void Dispose()
        {
            RunningMean?.Dispose();
            RunningVar?.Dispose();
        }
    }

    public readonly struct RaonDetailedResult
    {
        public readonly float[] Matrix;
        public readonly RaonProjectionMetrics Metrics;

        public RaonDetailedResult(float[] matrix, RaonProjectionMetrics metrics)
        {
            Matrix = matrix;
            Metrics = metrics;
        }
    }

    public readonly struct AttnResidualResult : IDisposable
    {
        public readonly Tensor Output;
        public readonly float[] Weights;

        public AttnResidualResult(Tensor output, float[] weights)
        {
            Output = output;
            Weights = weights;
        }

        public void Dispose()
        {
            Output?.Dispose();
        }
    }

    public readonly struct LinearAttnOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly Tensor State;

        public LinearAttnOutput(Tensor output, Tensor state)
        {
            Output = output;
            State = state;
        }

        public void Dispose()
        {
            Output?.Dispose();
            State?.Dispose();
        }
    }

    public readonly struct LoopedForwardResult : IDisposable
    {
        public readonly Tensor Output;
        public readonly nuint LoopsExecuted;

        public LoopedForwardResult(Tensor output, nuint loopsExecuted)
        {
            Output = output;
            LoopsExecuted = loopsExecuted;
        }

        public void Dispose()
        {
            Output?.Dispose();
        }
    }

    public readonly struct MoeForwardResult : IDisposable
    {
        public readonly Tensor Output;
        public readonly MoeTelemetry Telemetry;
        public readonly uint[] ExpertLoads;

        public MoeForwardResult(Tensor output, MoeTelemetry telemetry, uint[] expertLoads)
        {
            Output = output;
            Telemetry = telemetry;
            ExpertLoads = expertLoads;
        }

        public void Dispose()
        {
            Output?.Dispose();
        }
    }

    public readonly struct MoeRouteResult
    {
        public readonly MoeTelemetry Telemetry;
        public readonly uint[] ExpertLoads;

        public MoeRouteResult(MoeTelemetry telemetry, uint[] expertLoads)
        {
            Telemetry = telemetry;
            ExpertLoads = expertLoads;
        }
    }

    public readonly struct MoeLayerOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly Tensor Probs;

        public MoeLayerOutput(Tensor output, Tensor probs)
        {
            Output = output;
            Probs = probs;
        }

        public void Dispose()
        {
            Output?.Dispose();
            Probs?.Dispose();
        }
    }

    public readonly struct KvCacheInfo
    {
        public readonly nuint SeqLen;
        public readonly nuint MaxSeqLen;
        public readonly nuint NumLayers;

        public KvCacheInfo(nuint seqLen, nuint maxSeqLen, nuint numLayers)
        {
            SeqLen = seqLen;
            MaxSeqLen = maxSeqLen;
            NumLayers = numLayers;
        }
    }

    public readonly struct NgramHasherInfo
    {
        public readonly nuint TotalHeads;
        public readonly nuint TotalEntries;

        public NgramHasherInfo(nuint totalHeads, nuint totalEntries)
        {
            TotalHeads = totalHeads;
            TotalEntries = totalEntries;
        }
    }

    public readonly struct HNetForwardResult : IDisposable
    {
        public readonly Tensor Output;
        public readonly float[] BoundaryProbs;

        public HNetForwardResult(Tensor output, float[] boundaryProbs)
        {
            Output = output;
            BoundaryProbs = boundaryProbs;
        }

        public void Dispose()
        {
            Output?.Dispose();
        }
    }

    public readonly struct ChunkRouteResult
    {
        public readonly float[] Probs;
        public readonly byte[] Boundaries;

        public ChunkRouteResult(float[] probs, byte[] boundaries)
        {
            Probs = probs;
            Boundaries = boundaries;
        }
    }

    public readonly struct TttLinearOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly Tensor WNext;
        public readonly Tensor BNext;

        public TttLinearOutput(Tensor output, Tensor wNext, Tensor bNext)
        {
            Output = output;
            WNext = wNext;
            BNext = bNext;
        }

        public void Dispose()
        {
            Output?.Dispose();
            WNext?.Dispose();
            BNext?.Dispose();
        }
    }

    public readonly struct VoxelRulebookStats
    {
        public readonly nuint NActive;
        public readonly nuint TotalRules;

        public VoxelRulebookStats(nuint nActive, nuint totalRules)
        {
            NActive = nActive;
            TotalRules = totalRules;
        }
    }

    public readonly struct LstmUnrollOutput : IDisposable
    {
        public readonly Tensor Hn;
        public readonly Tensor Cn;

        public LstmUnrollOutput(Tensor hn, Tensor cn)
        {
            Hn = hn;
            Cn = cn;
        }

        public void Dispose()
        {
            Hn?.Dispose();
            Cn?.Dispose();
        }
    }

    public readonly struct CorruptTokensResult
    {
        public readonly uint[] CorruptedIds;
        public readonly byte[] MaskFlags;

        public CorruptTokensResult(uint[] corruptedIds, byte[] maskFlags)
        {
            CorruptedIds = corruptedIds;
            MaskFlags = maskFlags;
        }
    }

    public readonly struct DraftProposalResult
    {
        public readonly uint[] TokensFlat;
        public readonly float[] ConfidencesFlat;
        public readonly nuint DrafterForwardPasses;

        public DraftProposalResult(uint[] tokensFlat, float[] confidencesFlat, nuint drafterForwardPasses)
        {
            TokensFlat = tokensFlat;
            ConfidencesFlat = confidencesFlat;
            DrafterForwardPasses = drafterForwardPasses;
        }
    }

    public readonly struct MtpTrainingLossResult
    {
        public readonly double TotalLoss;
        public readonly float[] DepthLosses;

        public MtpTrainingLossResult(double totalLoss, float[] depthLosses)
        {
            TotalLoss = totalLoss;
            DepthLosses = depthLosses;
        }
    }

    public readonly struct GraphBatchCounts
    {
        public readonly nuint NumNodes;
        public readonly nuint NumEdges;

        public GraphBatchCounts(nuint numNodes, nuint numEdges)
        {
            NumNodes = numNodes;
            NumEdges = numEdges;
        }
    }

    public readonly struct LifStepOutput : IDisposable
    {
        public readonly Tensor Spikes;
        public readonly Tensor VNext;

        public LifStepOutput(Tensor spikes, Tensor vNext)
        {
            Spikes = spikes;
            VNext = vNext;
        }

        public void Dispose()
        {
            Spikes?.Dispose();
            VNext?.Dispose();
        }
    }

    public readonly struct PlifStepOutput : IDisposable
    {
        public readonly Tensor Spikes;
        public readonly Tensor VNext;
        public readonly Tensor VPre;

        public PlifStepOutput(Tensor spikes, Tensor vNext, Tensor vPre)
        {
            Spikes = spikes;
            VNext = vNext;
            VPre = vPre;
        }

        public void Dispose()
        {
            Spikes?.Dispose();
            VNext?.Dispose();
            VPre?.Dispose();
        }
    }

    public readonly struct AlifStepOutput : IDisposable
    {
        public readonly Tensor Spikes;
        public readonly Tensor VNext;
        public readonly Tensor ANext;
        public readonly Tensor Thresh;

        public AlifStepOutput(Tensor spikes, Tensor vNext, Tensor aNext, Tensor thresh)
        {
            Spikes = spikes;
            VNext = vNext;
            ANext = aNext;
            Thresh = thresh;
        }

        public void Dispose()
        {
            Spikes?.Dispose();
            VNext?.Dispose();
            ANext?.Dispose();
            Thresh?.Dispose();
        }
    }

    public readonly struct AelifStepOutput : IDisposable
    {
        public readonly Tensor Spikes;
        public readonly Tensor VNext;
        public readonly Tensor WNext;
        public readonly Tensor VPre;

        public AelifStepOutput(Tensor spikes, Tensor vNext, Tensor wNext, Tensor vPre)
        {
            Spikes = spikes;
            VNext = vNext;
            WNext = wNext;
            VPre = vPre;
        }

        public void Dispose()
        {
            Spikes?.Dispose();
            VNext?.Dispose();
            WNext?.Dispose();
            VPre?.Dispose();
        }
    }

    public readonly struct IzhikevichState
    {
        public readonly float[] V;
        public readonly float[] U;

        public IzhikevichState(float[] v, float[] u)
        {
            V = v;
            U = u;
        }
    }

    public readonly struct BitPackedOutput : IDisposable
    {
        public readonly Tensor Output;
        public readonly BitPackedStats Stats;

        public BitPackedOutput(Tensor output, BitPackedStats stats)
        {
            Output = output;
            Stats = stats;
        }

        public void Dispose()
        {
            Output?.Dispose();
        }
    }

    public readonly struct ActionDynamicsStepOutput : IDisposable
    {
        public readonly Tensor NextLatent;
        public readonly Tensor? Reward;

        public ActionDynamicsStepOutput(Tensor nextLatent, Tensor? reward)
        {
            NextLatent = nextLatent;
            Reward = reward;
        }

        public void Dispose()
        {
            NextLatent?.Dispose();
            Reward?.Dispose();
        }
    }

    public readonly struct DatasetSample
    {
        public readonly float[] Features;
        public readonly float[] Targets;

        public DatasetSample(float[] features, float[] targets)
        {
            Features = features;
            Targets = targets;
        }
    }

    public readonly struct DataLoaderBatch
    {
        public readonly nuint BatchSize;
        public readonly float[] Features;
        public readonly float[] Targets;

        public DataLoaderBatch(nuint batchSize, float[] features, float[] targets)
        {
            BatchSize = batchSize;
            Features = features;
            Targets = targets;
        }
    }

    // ============================================================================
    // Deterministic Native Handle Base & UTF-8 Helper
    // ============================================================================

    /// <summary>
    /// Deterministic IDisposable base owning an opaque 8-byte `synop-nn` Rust handle.
    /// Thread-safe single-free via `Interlocked.Exchange` + finalizer fallback + `GC.SuppressFinalize`.
    /// </summary>
    public abstract class NativeNnHandle : IDisposable
    {
        private IntPtr _handle;

        internal NativeNnHandle(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        internal abstract void FreeHandle(IntPtr handle);

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~NativeNnHandle()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                FreeHandle(h);
            }
        }
    }

    internal static class NnStringUtil
    {
        internal static byte[] EncodeUtf8NullTerminated(string value)
        {
            int byteLen = Encoding.UTF8.GetByteCount(value);
            byte[] buf = new byte[byteLen + 1];
            if (value.Length > 0)
            {
                Encoding.UTF8.GetBytes(value.AsSpan(), buf.AsSpan());
            }
            buf[byteLen] = 0;
            return buf;
        }
    }

    // ============================================================================
    // Free Utilities & 188-Symbol Catalog
    // ============================================================================

    public static class NnUtils
    {
        public static unsafe SynopResult<float[]> BuildHelmertBasis(nuint n)
        {
            if (n < 2)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "BuildHelmertBasis requires n >= 2");
            }
            float[] buf = new float[checked((int)(n * (n - 1)))];
            nuint outLen = 0;
            fixed (float* p = buf)
            {
                uint st = NativeMethodsNn.synop_nn_build_helmert_basis(n, p, (nuint)buf.Length, &outLen);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != buf.Length) Array.Resize(ref buf, len);
            return SynopResult<float[]>.Ok(buf);
        }

        public static unsafe SynopResult<string> JoinParamPath(string prefix, string name)
        {
            if (prefix == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "prefix is null");
            if (name == null) return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "name is null");
            byte[] pBuf = NnStringUtil.EncodeUtf8NullTerminated(prefix);
            byte[] nBuf = NnStringUtil.EncodeUtf8NullTerminated(name);
            int cap = pBuf.Length + nBuf.Length + 2;
            byte[] outBuf = new byte[cap];
            nuint outLen = 0;
            fixed (byte* pPtr = pBuf)
            fixed (byte* nPtr = nBuf)
            fixed (byte* oPtr = outBuf)
            {
                uint st = NativeMethodsNn.synop_nn_join_param_path(pPtr, nPtr, oPtr, (nuint)cap, &outLen);
                if (st != 0u) return SynopResult<string>.FromLastError(st);
            }
            int len = checked((int)outLen);
            return SynopResult<string>.Ok(len == 0 ? string.Empty : Encoding.UTF8.GetString(outBuf, 0, len));
        }

        public static unsafe SynopResult<Tensor> UnaryPortAdapterApply(
            nuint inFeatures,
            nuint outFeatures,
            Tensor x,
            ulong seed = 42UL)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_port_adapter_apply(inFeatures, outFeatures, seed, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<NnCatalog> Catalog()
        {
            SynopNnCatalogNative cat = default;
            uint st = NativeMethodsNn.synop_nn_catalog(&cat);
            return st == 0u ? SynopResult<NnCatalog>.Ok(new NnCatalog(cat)) : SynopResult<NnCatalog>.FromLastError(st);
        }

        public static unsafe SynopResult<float> DLoopStageConfidence(
            ReadOnlySpan<float> probs,
            DLoopConfidenceMetric metric = DLoopConfidenceMetric.SumLogProb)
        {
            float score = 0.0f;
            fixed (float* pProbs = probs)
            {
                uint st = NativeMethodsNn.synop_nn_dloop_stage_confidence(
                    probs.IsEmpty ? null : pProbs,
                    (nuint)probs.Length,
                    (uint)metric,
                    &score
                );
                return st == 0u ? SynopResult<float>.Ok(score) : SynopResult<float>.FromLastError(st);
            }
        }

        // ========================================================================
        // 14. Looped Diffusion & Real-Time Chunking (RTC) Stitching
        // ========================================================================

        public static unsafe SynopResult<float[]> RtcBlendPrefixInpaint(
            ReadOnlySpan<float> prevChunk,
            ReadOnlySpan<float> proposedChunk,
            nuint horizon,
            nuint actionDim,
            nuint committedPrefixLen,
            nuint delaySteps,
            float softMaskDecay)
        {
            ulong totalU64;
            try
            {
                totalU64 = checked((ulong)horizon * (ulong)actionDim);
            }
            catch (OverflowException)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "horizon * actionDim overflow");
            }
            if (totalU64 == 0UL || totalU64 > (ulong)int.MaxValue)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "rtc_blend_prefix_inpaint requires valid positive horizon * actionDim");
            }
            int total = (int)totalU64;
            if (prevChunk.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "prevChunk length must equal horizon * actionDim");
            }
            if (proposedChunk.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "proposedChunk length must equal horizon * actionDim");
            }

            float[] output = new float[total];
            fixed (float* pPrev = prevChunk)
            fixed (float* pProp = proposedChunk)
            fixed (float* pOut = output)
            {
                uint st = NativeMethodsNn.synop_rtc_blend_prefix_inpaint(
                    pPrev,
                    pProp,
                    horizon,
                    actionDim,
                    committedPrefixLen,
                    delaySteps,
                    softMaskDecay,
                    pOut,
                    (nuint)total);
                return st == 0u
                    ? SynopResult<float[]>.Ok(output)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> LatentCycleShiftFrames(
            Tensor videoLatent,
            nuint shiftOffset,
            bool inverse = false)
        {
            if (videoLatent == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "videoLatent is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_latent_cycle_shift_frames(
                videoLatent.RawHandle,
                shiftOffset,
                inverse ? (byte)1 : (byte)0,
                &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 1. Core Layers, UnaryModule, Sequential, RunningNormStats, PortCrossFusion
    // ============================================================================

    public sealed class Linear : NativeNnHandle
    {
        internal Linear(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_linear_free(handle);

        public static unsafe SynopResult<Linear> Create(
            nuint inFeatures,
            nuint outFeatures,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_linear_new(inFeatures, outFeatures, bias, seed, &raw);
            return st == 0u ? SynopResult<Linear>.Ok(new Linear(raw)) : SynopResult<Linear>.FromLastError(st);
        }

        public unsafe SynopResult<LinearDims> Dims()
        {
            nuint inF = 0;
            nuint outF = 0;
            uint st = NativeMethodsNn.synop_nn_linear_dims(RawHandle, &inF, &outF);
            return st == 0u ? SynopResult<LinearDims>.Ok(new LinearDims(inF, outF)) : SynopResult<LinearDims>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Weight()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_linear_weight(RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor?> Bias()
        {
            IntPtr raw = IntPtr.Zero;
            byte hasBias = 0;
            uint st = NativeMethodsNn.synop_nn_linear_bias(RawHandle, &raw, &hasBias);
            if (st != 0u) return SynopResult<Tensor?>.FromLastError(st);
            if (hasBias == 0 || raw == IntPtr.Zero) return SynopResult<Tensor?>.Ok(null);
            return SynopResult<Tensor?>.Ok(new Tensor(raw));
        }

        public SynopUnitResult SetWeight(Tensor weight)
        {
            if (weight == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "weight is null"));
            uint st = NativeMethodsNn.synop_nn_linear_set_weight(RawHandle, weight.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult SetBias(Tensor? bias)
        {
            uint st = NativeMethodsNn.synop_nn_linear_set_bias(RawHandle, bias != null ? bias.RawHandle : IntPtr.Zero);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_linear_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Linear> QuantizeBlock(string scheme)
        {
            if (scheme == null) return SynopResult<Linear>.Err(SynopStatus.ErrNullPointer, "scheme is null");
            byte[] sBuf = NnStringUtil.EncodeUtf8NullTerminated(scheme);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* p = sBuf)
            {
                uint st = NativeMethodsNn.synop_nn_linear_quantize_block(RawHandle, p, &raw);
                return st == 0u ? SynopResult<Linear>.Ok(new Linear(raw)) : SynopResult<Linear>.FromLastError(st);
            }
        }
    }

    public sealed class Embedding : NativeNnHandle
    {
        internal Embedding(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_embedding_free(handle);

        public static unsafe SynopResult<Embedding> Create(
            nuint vocabSize,
            nuint dModel,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_embedding_new(vocabSize, dModel, seed, &raw);
            return st == 0u ? SynopResult<Embedding>.Ok(new Embedding(raw)) : SynopResult<Embedding>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Weight()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_embedding_weight(RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(ReadOnlySpan<uint> tokenIds)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* p = tokenIds)
            {
                uint st = NativeMethodsNn.synop_nn_embedding_forward(
                    RawHandle,
                    tokenIds.IsEmpty ? null : p,
                    (nuint)tokenIds.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class RmsNorm : NativeNnHandle
    {
        internal RmsNorm(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_rmsnorm_free(handle);

        public static unsafe SynopResult<RmsNorm> Create(nuint dModel, float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_rmsnorm_new(dModel, eps, &raw);
            return st == 0u ? SynopResult<RmsNorm>.Ok(new RmsNorm(raw)) : SynopResult<RmsNorm>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Weight()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_rmsnorm_weight(RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<float> Eps()
        {
            float val = 0.0f;
            uint st = NativeMethodsNn.synop_nn_rmsnorm_eps(RawHandle, &val);
            return st == 0u ? SynopResult<float>.Ok(val) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_rmsnorm_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class UnaryModule : NativeNnHandle
    {
        internal UnaryModule(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_unary_free(handle);

        public static unsafe SynopResult<UnaryModule> Linear(
            nuint inFeatures,
            nuint outFeatures,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_linear(inFeatures, outFeatures, bias, seed, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> RmsNorm(nuint dModel, float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_rmsnorm(dModel, eps, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> LayerNorm(nuint normalizedShape, float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_layernorm(normalizedShape, eps, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> GroupNorm(
            nuint numGroups,
            nuint numChannels,
            float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_groupnorm(numGroups, numChannels, eps, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> BatchNorm1d(
            nuint numFeatures,
            float momentum = 0.1f,
            float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_batchnorm1d(numFeatures, momentum, eps, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> BatchNorm2d(
            nuint numFeatures,
            float momentum = 0.1f,
            float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_batchnorm2d(numFeatures, momentum, eps, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> InstanceNorm2d(nuint numFeatures, float eps = 1e-5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_instancenorm2d(numFeatures, eps, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Conv1d(
            nuint inChannels,
            nuint outChannels,
            nuint kernelSize,
            nuint stride = 1,
            nuint padding = 0,
            nuint dilation = 1,
            nuint groups = 1,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_conv1d(
                inChannels, outChannels, kernelSize, stride, padding, dilation, groups, bias, seed, &raw
            );
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Conv2d(
            nuint inChannels,
            nuint outChannels,
            nuint kH,
            nuint kW,
            nuint sH = 1,
            nuint sW = 1,
            nuint pH = 0,
            nuint pW = 0,
            nuint dH = 1,
            nuint dW = 1,
            nuint groups = 1,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_conv2d(
                inChannels, outChannels, kH, kW, sH, sW, pH, pW, dH, dW, groups, bias, seed, &raw
            );
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Conv3d(
            nuint inChannels,
            nuint outChannels,
            nuint kD,
            nuint kH,
            nuint kW,
            nuint sD = 1,
            nuint sH = 1,
            nuint sW = 1,
            nuint pD = 0,
            nuint pH = 0,
            nuint pW = 0,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_conv3d(
                inChannels, outChannels, kD, kH, kW, sD, sH, sW, pD, pH, pW, bias, seed, &raw
            );
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> ConvTranspose2d(
            nuint inChannels,
            nuint outChannels,
            nuint kH,
            nuint kW,
            nuint sH = 1,
            nuint sW = 1,
            nuint pH = 0,
            nuint pW = 0,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_conv_transpose2d(
                inChannels, outChannels, kH, kW, sH, sW, pH, pW, bias, seed, &raw
            );
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> MaxPool2d(
            nuint kH, nuint kW, nuint sH, nuint sW, nuint pH = 0, nuint pW = 0)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_max_pool2d(kH, kW, sH, sW, pH, pW, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> AvgPool2d(
            nuint kH, nuint kW, nuint sH, nuint sW, nuint pH = 0, nuint pW = 0)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_avg_pool2d(kH, kW, sH, sW, pH, pW, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> AdaptiveAvgPool2d(nuint outH, nuint outW)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_adaptive_avg_pool2d(outH, outW, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Upsample2d(
            nuint outH,
            nuint outW,
            UpsampleMode mode = UpsampleMode.Bilinear,
            bool alignCorners = false)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_upsample2d(outH, outW, (uint)mode, alignCorners, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> PixelShuffle(nuint upscaleFactor)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_pixel_shuffle(upscaleFactor, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> PixelUnshuffle(nuint downscaleFactor)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_pixel_unshuffle(downscaleFactor, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Pad2d(
            nuint left,
            nuint right,
            nuint top,
            nuint bottom,
            PadMode mode = PadMode.Zero)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_pad2d(left, right, top, bottom, (uint)mode, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Dropout(float p = 0.5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_dropout(p, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Dropout2d(float p = 0.5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_dropout2d(p, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> DropPath(float dropProb = 0.1f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_drop_path(dropProb, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Prelu(nuint numParameters = 1, float init = 0.25f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_prelu(numParameters, init, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Flatten(nuint startDim = 1)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_flatten(startDim, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> Activation(ActivationKind kind)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_activation((uint)kind, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> ResidualBlock(nuint dim, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_residual_block(dim, seed, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> SsmBlock(
            nuint dModel,
            nuint dState = 16,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_ssm_block(dModel, dState, seed, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> DeformConv2d(
            nuint inChannels,
            nuint outChannels,
            nuint kH = 3,
            nuint kW = 3,
            nuint sH = 1,
            nuint sW = 1,
            nuint pH = 1,
            nuint pW = 1,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_deform_conv2d(
                inChannels, outChannels, kH, kW, sH, sW, pH, pW, seed, &raw
            );
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public static unsafe SynopResult<UnaryModule> SpectralConv1d(
            nuint inChannels,
            nuint outChannels,
            nuint modes,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_spectral_conv1d(inChannels, outChannels, modes, seed, &raw);
            return st == 0u ? SynopResult<UnaryModule>.Ok(new UnaryModule(raw)) : SynopResult<UnaryModule>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_unary_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ParamCount()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_unary_param_count(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }
    }

    public sealed class Sequential : NativeNnHandle
    {
        internal Sequential(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_sequential_free(handle);

        public static unsafe SynopResult<Sequential> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sequential_new(&raw);
            return st == 0u ? SynopResult<Sequential>.Ok(new Sequential(raw)) : SynopResult<Sequential>.FromLastError(st);
        }

        /// <summary>
        /// Transfers ownership of `layer` into this Sequential container.
        /// Disarms `layer` via `ReleaseRawHandle()` only when native consumes ownership (`st == 0u` or zeroed slot).
        /// </summary>
        public unsafe SynopUnitResult Push(UnaryModule layer)
        {
            if (layer == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "layer is null"));
            IntPtr raw = layer.RawHandle;
            if (raw == IntPtr.Zero)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "layer handle is null or already disposed"));
            }
            uint st = NativeMethodsNn.synop_nn_sequential_push(RawHandle, &raw);
            if (st == 0u || raw == IntPtr.Zero)
            {
                layer.ReleaseRawHandle();
            }
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_sequential_len(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ParamCount()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_sequential_param_count(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sequential_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class RunningNormStats : NativeNnHandle
    {
        internal RunningNormStats(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_running_norm_stats_free(handle);

        public static unsafe SynopResult<RunningNormStats> Create(nuint numFeatures)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_running_norm_stats_new(numFeatures, &raw);
            return st == 0u ? SynopResult<RunningNormStats>.Ok(new RunningNormStats(raw)) : SynopResult<RunningNormStats>.FromLastError(st);
        }

        public unsafe SynopResult<RunningNormTensors> Tensors()
        {
            IntPtr meanRaw = IntPtr.Zero;
            IntPtr varRaw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_running_norm_stats_tensors(RawHandle, &meanRaw, &varRaw);
            return st == 0u
                ? SynopResult<RunningNormTensors>.Ok(new RunningNormTensors(new Tensor(meanRaw), new Tensor(varRaw)))
                : SynopResult<RunningNormTensors>.FromLastError(st);
        }
    }

    public sealed class PortCrossFusionBlock : NativeNnHandle
    {
        internal PortCrossFusionBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_port_fusion_free(handle);

        public static unsafe SynopResult<PortCrossFusionBlock> Create(
            nuint dHidden,
            nuint dCond,
            nuint dOut,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_port_fusion_new(dHidden, dCond, dOut, seed, &raw);
            return st == 0u ? SynopResult<PortCrossFusionBlock>.Ok(new PortCrossFusionBlock(raw)) : SynopResult<PortCrossFusionBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor hidden, Tensor cond)
        {
            if (hidden == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            if (cond == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cond is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_port_fusion_forward(RawHandle, hidden.RawHandle, cond.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 2. Residual Highways & Birkhoff Polytope (mHC / Raon / Sinkhorn / AttnRes)
    // ============================================================================

    public sealed class RaonHelmertProjector : NativeNnHandle
    {
        internal RaonHelmertProjector(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_raon_projector_free(handle);

        public static unsafe SynopResult<RaonHelmertProjector> Create(nuint numBranches, float eta = 0.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_raon_projector_new(numBranches, eta, &raw);
            return st == 0u ? SynopResult<RaonHelmertProjector>.Ok(new RaonHelmertProjector(raw)) : SynopResult<RaonHelmertProjector>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ParamLen()
        {
            nuint len = 0;
            uint st = NativeMethodsNn.synop_nn_raon_projector_param_len(RawHandle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> Project(ReadOnlySpan<float> zParams, nuint numBranches)
        {
            float[] mat = new float[checked((int)(numBranches * numBranches))];
            nuint outLen = 0;
            fixed (float* zp = zParams)
            fixed (float* mp = mat)
            {
                uint st = NativeMethodsNn.synop_nn_raon_projector_project(
                    RawHandle,
                    zParams.IsEmpty ? null : zp,
                    (nuint)zParams.Length,
                    mp,
                    (nuint)mat.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != mat.Length) Array.Resize(ref mat, len);
            return SynopResult<float[]>.Ok(mat);
        }

        public unsafe SynopResult<RaonDetailedResult> ProjectDetailed(
            ReadOnlySpan<float> zParams,
            nuint numBranches,
            float? etaOverride = null)
        {
            float[] mat = new float[checked((int)(numBranches * numBranches))];
            nuint outLen = 0;
            SynopNnRaonProjectionMetricsNative metrics = default;
            fixed (float* zp = zParams)
            fixed (float* mp = mat)
            {
                uint st = NativeMethodsNn.synop_nn_raon_projector_project_detailed(
                    RawHandle,
                    zParams.IsEmpty ? null : zp,
                    (nuint)zParams.Length,
                    etaOverride ?? 0.0f,
                    etaOverride.HasValue,
                    mp,
                    (nuint)mat.Length,
                    &outLen,
                    &metrics
                );
                if (st != 0u) return SynopResult<RaonDetailedResult>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != mat.Length) Array.Resize(ref mat, len);
            return SynopResult<RaonDetailedResult>.Ok(new RaonDetailedResult(mat, new RaonProjectionMetrics(metrics)));
        }
    }

    public sealed class SinkhornProjector : NativeNnHandle
    {
        internal SinkhornProjector(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_sinkhorn_projector_free(handle);

        public static unsafe SynopResult<SinkhornProjector> Create(nuint numBranches, nuint iters = 20)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sinkhorn_projector_new(numBranches, iters, &raw);
            return st == 0u ? SynopResult<SinkhornProjector>.Ok(new SinkhornProjector(raw)) : SynopResult<SinkhornProjector>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> Project(ReadOnlySpan<float> parameters, nuint numBranches)
        {
            float[] mat = new float[checked((int)(numBranches * numBranches))];
            nuint outLen = 0;
            fixed (float* pp = parameters)
            fixed (float* mp = mat)
            {
                uint st = NativeMethodsNn.synop_nn_sinkhorn_projector_project(
                    RawHandle,
                    parameters.IsEmpty ? null : pp,
                    (nuint)parameters.Length,
                    mp,
                    (nuint)mat.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != mat.Length) Array.Resize(ref mat, len);
            return SynopResult<float[]>.Ok(mat);
        }
    }

    public sealed class ResidualConnection : NativeNnHandle
    {
        internal ResidualConnection(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_residual_free(handle);

        public static unsafe SynopResult<ResidualConnection> Standard()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_residual_standard_new(&raw);
            return st == 0u ? SynopResult<ResidualConnection>.Ok(new ResidualConnection(raw)) : SynopResult<ResidualConnection>.FromLastError(st);
        }

        public static unsafe SynopResult<ResidualConnection> Hyper(nuint numBranches = 4, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_residual_hyper_new(numBranches, seed, &raw);
            return st == 0u ? SynopResult<ResidualConnection>.Ok(new ResidualConnection(raw)) : SynopResult<ResidualConnection>.FromLastError(st);
        }

        public static unsafe SynopResult<ResidualConnection> Gated(
            nuint dModel,
            nuint numBranches = 4,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_residual_gated_new(dModel, numBranches, seed, &raw);
            return st == 0u ? SynopResult<ResidualConnection>.Ok(new ResidualConnection(raw)) : SynopResult<ResidualConnection>.FromLastError(st);
        }

        public static unsafe SynopResult<ResidualConnection> MhcRaon(
            nuint numBranches = 4,
            float eta = 0.0f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_residual_mhc_raon_new(numBranches, eta, seed, &raw);
            return st == 0u ? SynopResult<ResidualConnection>.Ok(new ResidualConnection(raw)) : SynopResult<ResidualConnection>.FromLastError(st);
        }

        public static unsafe SynopResult<ResidualConnection> MhcSinkhorn(
            nuint numBranches = 4,
            nuint iters = 20,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_residual_mhc_sinkhorn_new(numBranches, iters, seed, &raw);
            return st == 0u ? SynopResult<ResidualConnection>.Ok(new ResidualConnection(raw)) : SynopResult<ResidualConnection>.FromLastError(st);
        }

        public unsafe SynopResult<string> Name()
        {
            byte* buf = stackalloc byte[128];
            nuint len = 0;
            uint st = NativeMethodsNn.synop_nn_residual_name(RawHandle, buf, 128, &len);
            if (st != 0u) return SynopResult<string>.FromLastError(st);
            int n = checked((int)len);
            return SynopResult<string>.Ok(n == 0 ? string.Empty : Encoding.UTF8.GetString(buf, n));
        }

        public unsafe SynopResult<nuint> NumBranches()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_residual_num_branches(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ApplyStep(Tensor x, Tensor sublayerOut)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (sublayerOut == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "sublayerOut is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_residual_apply_step(RawHandle, x.RawHandle, sublayerOut.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> MixingMatrix()
        {
            SynopResult<nuint> nb = NumBranches();
            if (nb.IsErr) return SynopResult<float[]>.Err(nb.Error);
            float[] mat = new float[checked((int)(nb.Value * nb.Value))];
            nuint outLen = 0;
            fixed (float* mp = mat)
            {
                uint st = NativeMethodsNn.synop_nn_residual_mhc_mixing_matrix(RawHandle, mp, (nuint)mat.Length, &outLen);
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != mat.Length) Array.Resize(ref mat, len);
            return SynopResult<float[]>.Ok(mat);
        }
    }

    public sealed class AttentionResidual : NativeNnHandle
    {
        internal AttentionResidual(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_attn_residual_free(handle);

        public static unsafe SynopResult<AttentionResidual> Full(nuint dModel, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_attn_residual_full_new(dModel, seed, &raw);
            return st == 0u ? SynopResult<AttentionResidual>.Ok(new AttentionResidual(raw)) : SynopResult<AttentionResidual>.FromLastError(st);
        }

        public static unsafe SynopResult<AttentionResidual> Block(nuint dModel, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_attn_residual_block_new(dModel, seed, &raw);
            return st == 0u ? SynopResult<AttentionResidual>.Ok(new AttentionResidual(raw)) : SynopResult<AttentionResidual>.FromLastError(st);
        }

        public unsafe SynopResult<AttnResidualResult> AttendOverDepth(ReadOnlySpan<Tensor> candidates)
        {
            int count = candidates.Length;
            Span<IntPtr> rawCands = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawCands[i] = candidates[i] != null ? candidates[i].RawHandle : IntPtr.Zero;
            }
            float[] weights = new float[count];
            nuint wLen = 0;
            IntPtr outY = IntPtr.Zero;
            fixed (IntPtr* pCands = rawCands)
            fixed (float* pW = weights)
            {
                uint st = NativeMethodsNn.synop_nn_attn_residual_attend(
                    RawHandle,
                    count == 0 ? null : pCands,
                    (nuint)count,
                    &outY,
                    count == 0 ? null : pW,
                    (nuint)weights.Length,
                    &wLen
                );
                if (st != 0u) return SynopResult<AttnResidualResult>.FromLastError(st);
            }
            int len = checked((int)wLen);
            if (len != weights.Length) Array.Resize(ref weights, len);
            return SynopResult<AttnResidualResult>.Ok(new AttnResidualResult(new Tensor(outY), weights));
        }
    }

    // ============================================================================
    // 3. Frontier Attention, Sparse Attention, KV Compressors, Linear/Hybrid/Looped
    // ============================================================================

    public sealed class MultiHeadAttention : NativeNnHandle
    {
        internal MultiHeadAttention(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_mha_free(handle);

        public static unsafe SynopResult<MultiHeadAttention> Create(
            nuint dModel,
            nuint nHeads,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_mha_new(dModel, nHeads, seed, &raw);
            return st == 0u ? SynopResult<MultiHeadAttention>.Ok(new MultiHeadAttention(raw)) : SynopResult<MultiHeadAttention>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor qIn, Tensor kvIn, bool isCausal = false)
        {
            if (qIn == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "qIn is null");
            if (kvIn == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "kvIn is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_mha_forward(RawHandle, qIn.RawHandle, kvIn.RawHandle, isCausal, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class UniversalAttention : NativeNnHandle
    {
        internal UniversalAttention(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_universal_attn_free(handle);

        public static unsafe SynopResult<UniversalAttention> CausalGqa(
            nuint dModel,
            nuint nHeads,
            nuint nKvHeads,
            float ropeTheta = 10000.0f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_universal_attn_causal_gqa(dModel, nHeads, nKvHeads, ropeTheta, seed, &raw);
            return st == 0u ? SynopResult<UniversalAttention>.Ok(new UniversalAttention(raw)) : SynopResult<UniversalAttention>.FromLastError(st);
        }

        public static unsafe SynopResult<UniversalAttention> Bidirectional(
            nuint dModel,
            nuint nHeads,
            bool qkNorm = false,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_universal_attn_bidirectional(dModel, nHeads, qkNorm, seed, &raw);
            return st == 0u ? SynopResult<UniversalAttention>.Ok(new UniversalAttention(raw)) : SynopResult<UniversalAttention>.FromLastError(st);
        }

        public static unsafe SynopResult<UniversalAttention> CausalMla(
            nuint dModel,
            nuint nHeads,
            nuint qLoraRank,
            nuint kvLoraRank,
            nuint qkHeadDim,
            nuint vHeadDim,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_universal_attn_causal_mla(
                dModel, nHeads, qLoraRank, kvLoraRank, qkHeadDim, vHeadDim, seed, &raw
            );
            return st == 0u ? SynopResult<UniversalAttention>.Ok(new UniversalAttention(raw)) : SynopResult<UniversalAttention>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor hidden)
        {
            if (hidden == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_universal_attn_forward(RawHandle, hidden.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SparseAttentionBlock : NativeNnHandle
    {
        internal SparseAttentionBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_sparse_attn_free(handle);

        public static unsafe SynopResult<SparseAttentionBlock> GatedMla(
            nuint dModel,
            nuint numQHeads,
            nuint headDim,
            nuint rotaryDim,
            nuint blockTokens = 4,
            nuint topKBlocks = 2,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sparse_attn_gated_mla(
                dModel, numQHeads, headDim, rotaryDim, blockTokens, topKBlocks, seed, &raw
            );
            return st == 0u ? SynopResult<SparseAttentionBlock>.Ok(new SparseAttentionBlock(raw)) : SynopResult<SparseAttentionBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sparse_attn_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class KvCompressor : NativeNnHandle
    {
        internal KvCompressor(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_kv_compressor_free(handle);

        public static unsafe SynopResult<KvCompressor> AvgPool(nuint window)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_avg_pool(window, &raw);
            return st == 0u ? SynopResult<KvCompressor>.Ok(new KvCompressor(raw)) : SynopResult<KvCompressor>.FromLastError(st);
        }

        public static unsafe SynopResult<KvCompressor> SoftmaxPool(
            nuint window,
            nuint dIdx,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_softmax_pool(window, dIdx, seed, &raw);
            return st == 0u ? SynopResult<KvCompressor>.Ok(new KvCompressor(raw)) : SynopResult<KvCompressor>.FromLastError(st);
        }

        public static unsafe SynopResult<KvCompressor> FpsKmeans(
            nuint blockTokens,
            nuint centroidsPerBlock,
            nuint iters = 3)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_fps_kmeans(blockTokens, centroidsPerBlock, iters, &raw);
            return st == 0u ? SynopResult<KvCompressor>.Ok(new KvCompressor(raw)) : SynopResult<KvCompressor>.FromLastError(st);
        }

        public static unsafe SynopResult<KvCompressor> Heavy(nuint window, float residualBlend = 0.5f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_heavy(window, residualBlend, &raw);
            return st == 0u ? SynopResult<KvCompressor>.Ok(new KvCompressor(raw)) : SynopResult<KvCompressor>.FromLastError(st);
        }

        public static unsafe SynopResult<KvCompressor> Identity()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_identity(&raw);
            return st == 0u ? SynopResult<KvCompressor>.Ok(new KvCompressor(raw)) : SynopResult<KvCompressor>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> CompressionRatio()
        {
            nuint r = 0;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_ratio(RawHandle, &r);
            return st == 0u ? SynopResult<nuint>.Ok(r) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> CompressKeys(Tensor keys)
        {
            if (keys == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "keys is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_compressor_compress_keys(RawHandle, keys.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class LinearAttention : NativeNnHandle
    {
        internal LinearAttention(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_linear_attn_free(handle);

        public static unsafe SynopResult<LinearAttention> Create(
            string variant,
            nuint dModel,
            nuint nHeads,
            ulong seed = 42UL)
        {
            if (variant == null) return SynopResult<LinearAttention>.Err(SynopStatus.ErrNullPointer, "variant is null");
            byte[] vBuf = NnStringUtil.EncodeUtf8NullTerminated(variant);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* p = vBuf)
            {
                uint st = NativeMethodsNn.synop_nn_linear_attn_new(p, dModel, nHeads, seed, &raw);
                return st == 0u ? SynopResult<LinearAttention>.Ok(new LinearAttention(raw)) : SynopResult<LinearAttention>.FromLastError(st);
            }
        }

        public unsafe SynopResult<LinearAttnOutput> Forward(Tensor hidden, Tensor? initState = null)
        {
            if (hidden == null) return SynopResult<LinearAttnOutput>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            IntPtr yRaw = IntPtr.Zero;
            IntPtr sRaw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_linear_attn_forward(
                RawHandle,
                hidden.RawHandle,
                initState != null ? initState.RawHandle : IntPtr.Zero,
                &yRaw,
                &sRaw
            );
            return st == 0u
                ? SynopResult<LinearAttnOutput>.Ok(new LinearAttnOutput(new Tensor(yRaw), new Tensor(sRaw)))
                : SynopResult<LinearAttnOutput>.FromLastError(st);
        }
    }

    public sealed class HybridSequenceBlock : NativeNnHandle
    {
        internal HybridSequenceBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_hybrid_block_free(handle);

        public static unsafe SynopResult<HybridSequenceBlock> Create(
            nuint dModel,
            nuint nHeads = 2,
            nuint dFf = 0,
            string variant = "gdn",
            float normEps = 1e-5f,
            ulong seed = 42UL)
        {
            if (variant == null) return SynopResult<HybridSequenceBlock>.Err(SynopStatus.ErrNullPointer, "variant is null");
            nuint ff = dFf == 0 ? dModel * 2 : dFf;
            byte[] vBuf = NnStringUtil.EncodeUtf8NullTerminated(variant);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* p = vBuf)
            {
                uint st = NativeMethodsNn.synop_nn_hybrid_block_new(dModel, nHeads, ff, p, normEps, seed, &raw);
                return st == 0u ? SynopResult<HybridSequenceBlock>.Ok(new HybridSequenceBlock(raw)) : SynopResult<HybridSequenceBlock>.FromLastError(st);
            }
        }

        public unsafe SynopResult<string> MixerKind()
        {
            byte* buf = stackalloc byte[128];
            nuint len = 0;
            uint st = NativeMethodsNn.synop_nn_hybrid_block_mixer_kind(RawHandle, buf, 128, &len);
            if (st != 0u) return SynopResult<string>.FromLastError(st);
            int n = checked((int)len);
            return SynopResult<string>.Ok(n == 0 ? string.Empty : Encoding.UTF8.GetString(buf, n));
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_hybrid_block_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class LoopedTransformerBlock : NativeNnHandle
    {
        internal LoopedTransformerBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_looped_block_free(handle);

        public static unsafe SynopResult<LoopedTransformerBlock> Create(
            nuint dModel,
            nuint dFf,
            nuint numHeads = 2,
            nuint minLoops = 1,
            nuint maxLoops = 4,
            float? haltingThreshold = null,
            InputInjectionMode injectionMode = InputInjectionMode.Additive,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_looped_block_new(
                dModel,
                dFf,
                numHeads,
                minLoops,
                maxLoops,
                haltingThreshold ?? 0.0f,
                haltingThreshold.HasValue,
                (uint)injectionMode,
                seed,
                &raw
            );
            return st == 0u ? SynopResult<LoopedTransformerBlock>.Ok(new LoopedTransformerBlock(raw)) : SynopResult<LoopedTransformerBlock>.FromLastError(st);
        }

        public unsafe SynopResult<LoopedForwardResult> Forward(Tensor x, nuint overrideMaxLoops = 0)
        {
            if (x == null) return SynopResult<LoopedForwardResult>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            nuint loops = 0;
            uint st = NativeMethodsNn.synop_nn_looped_block_forward(RawHandle, x.RawHandle, overrideMaxLoops, &raw, &loops);
            return st == 0u
                ? SynopResult<LoopedForwardResult>.Ok(new LoopedForwardResult(new Tensor(raw), loops))
                : SynopResult<LoopedForwardResult>.FromLastError(st);
        }
    }

    // ============================================================================
    // 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
    // ============================================================================

    public sealed class UniversalMoeBlock : NativeNnHandle
    {
        internal UniversalMoeBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_universal_moe_free(handle);

        public static unsafe SynopResult<UniversalMoeBlock> Create(
            nuint dModel,
            nuint numRoutedExperts,
            nuint topK,
            nuint dFfnRouted,
            nuint numSharedExperts = 0,
            nuint dFfnShared = 0,
            nuint latentDim = 0,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_universal_moe_new(
                dModel,
                numRoutedExperts,
                topK,
                dFfnRouted,
                numSharedExperts,
                dFfnShared,
                latentDim,
                seed,
                &raw
            );
            return st == 0u ? SynopResult<UniversalMoeBlock>.Ok(new UniversalMoeBlock(raw)) : SynopResult<UniversalMoeBlock>.FromLastError(st);
        }

        public unsafe SynopResult<MoeForwardResult> Forward(Tensor x, nuint numExpertsHint = 64)
        {
            if (x == null) return SynopResult<MoeForwardResult>.Err(SynopStatus.ErrNullPointer, "x is null");
            uint[] loads = new uint[checked((int)numExpertsHint)];
            nuint loadsLen = 0;
            IntPtr raw = IntPtr.Zero;
            SynopNnMoeTelemetryNative tel = default;
            fixed (uint* lp = loads)
            {
                uint st = NativeMethodsNn.synop_nn_universal_moe_forward(
                    RawHandle,
                    x.RawHandle,
                    &raw,
                    &tel,
                    loads.Length == 0 ? null : lp,
                    (nuint)loads.Length,
                    &loadsLen
                );
                if (st != 0u) return SynopResult<MoeForwardResult>.FromLastError(st);
            }
            int len = checked((int)loadsLen);
            if (len != loads.Length) Array.Resize(ref loads, len);
            return SynopResult<MoeForwardResult>.Ok(new MoeForwardResult(new Tensor(raw), new MoeTelemetry(tel), loads));
        }
    }

    public sealed class UniversalMoeRouter : NativeNnHandle
    {
        internal UniversalMoeRouter(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_moe_router_free(handle);

        public static unsafe SynopResult<UniversalMoeRouter> Create(
            nuint dModel,
            nuint numExperts,
            nuint topK = 2,
            AffinityKind affinity = AffinityKind.Softmax,
            bool normTopkProb = true,
            float routedScalingFactor = 1.0f,
            float biasGamma = 0.001f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_moe_router_new(
                dModel,
                numExperts,
                topK,
                (uint)affinity,
                normTopkProb,
                routedScalingFactor,
                biasGamma,
                seed,
                &raw
            );
            return st == 0u ? SynopResult<UniversalMoeRouter>.Ok(new UniversalMoeRouter(raw)) : SynopResult<UniversalMoeRouter>.FromLastError(st);
        }

        public unsafe SynopResult<MoeRouteResult> Route(
            Tensor x,
            nuint batchSize = 1,
            nuint numExpertsHint = 64)
        {
            if (x == null) return SynopResult<MoeRouteResult>.Err(SynopStatus.ErrNullPointer, "x is null");
            uint[] loads = new uint[checked((int)numExpertsHint)];
            nuint loadsLen = 0;
            SynopNnMoeTelemetryNative tel = default;
            fixed (uint* lp = loads)
            {
                uint st = NativeMethodsNn.synop_nn_moe_router_route(
                    RawHandle,
                    x.RawHandle,
                    batchSize,
                    &tel,
                    loads.Length == 0 ? null : lp,
                    (nuint)loads.Length,
                    &loadsLen
                );
                if (st != 0u) return SynopResult<MoeRouteResult>.FromLastError(st);
            }
            int len = checked((int)loadsLen);
            if (len != loads.Length) Array.Resize(ref loads, len);
            return SynopResult<MoeRouteResult>.Ok(new MoeRouteResult(new MoeTelemetry(tel), loads));
        }
    }

    public sealed class MoeLayer : NativeNnHandle
    {
        internal MoeLayer(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_moe_layer_free(handle);

        public static unsafe SynopResult<MoeLayer> Create(
            nuint dModel,
            nuint dFf,
            nuint numExperts,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_moe_layer_new(dModel, dFf, numExperts, seed, &raw);
            return st == 0u ? SynopResult<MoeLayer>.Ok(new MoeLayer(raw)) : SynopResult<MoeLayer>.FromLastError(st);
        }

        public unsafe SynopResult<MoeLayerOutput> Forward(Tensor x)
        {
            if (x == null) return SynopResult<MoeLayerOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr yRaw = IntPtr.Zero;
            IntPtr pRaw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_moe_layer_forward(RawHandle, x.RawHandle, &yRaw, &pRaw);
            return st == 0u
                ? SynopResult<MoeLayerOutput>.Ok(new MoeLayerOutput(new Tensor(yRaw), new Tensor(pRaw)))
                : SynopResult<MoeLayerOutput>.FromLastError(st);
        }
    }

    public sealed class AuxLossFreeBiasState : NativeNnHandle
    {
        internal AuxLossFreeBiasState(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_aux_bias_free(handle);

        public static unsafe SynopResult<AuxLossFreeBiasState> Create(
            nuint numExperts,
            float updateRateGamma = 0.001f,
            float? biasClamp = null)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_aux_bias_new(
                numExperts,
                updateRateGamma,
                biasClamp ?? 0.0f,
                biasClamp.HasValue,
                &raw
            );
            return st == 0u ? SynopResult<AuxLossFreeBiasState>.Ok(new AuxLossFreeBiasState(raw)) : SynopResult<AuxLossFreeBiasState>.FromLastError(st);
        }

        public unsafe SynopUnitResult UpdateFromLoads(ReadOnlySpan<uint> expertLoads)
        {
            fixed (uint* p = expertLoads)
            {
                uint st = NativeMethodsNn.synop_nn_aux_bias_update(
                    RawHandle,
                    expertLoads.IsEmpty ? null : p,
                    (nuint)expertLoads.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<float[]> Biases(nuint numExperts)
        {
            float[] buf = new float[checked((int)numExperts)];
            nuint outLen = 0;
            fixed (float* p = buf)
            {
                uint st = NativeMethodsNn.synop_nn_aux_bias_copy(
                    RawHandle,
                    buf.Length == 0 ? null : p,
                    (nuint)buf.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != buf.Length) Array.Resize(ref buf, len);
            return SynopResult<float[]>.Ok(buf);
        }
    }

    public sealed class LatentBottleneckProjector : NativeNnHandle
    {
        internal LatentBottleneckProjector(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_latent_projector_free(handle);

        public static unsafe SynopResult<LatentBottleneckProjector> Create(
            nuint dModel,
            nuint dLatent,
            bool useLatentNorm = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_latent_projector_new(dModel, dLatent, useLatentNorm, seed, &raw);
            return st == 0u ? SynopResult<LatentBottleneckProjector>.Ok(new LatentBottleneckProjector(raw)) : SynopResult<LatentBottleneckProjector>.FromLastError(st);
        }

        public unsafe SynopResult<float> CompressionRatio()
        {
            float r = 0.0f;
            uint st = NativeMethodsNn.synop_nn_latent_projector_ratio(RawHandle, &r);
            return st == 0u ? SynopResult<float>.Ok(r) : SynopResult<float>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Compress(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_latent_projector_compress(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Expand(Tensor z)
        {
            if (z == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "z is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_latent_projector_expand(RawHandle, z.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SwiGluExpert : NativeNnHandle
    {
        internal SwiGluExpert(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_swiglu_expert_free(handle);

        public static unsafe SynopResult<SwiGluExpert> Create(nuint dIo, nuint dFfn, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_swiglu_expert_new(dIo, dFfn, seed, &raw);
            return st == 0u ? SynopResult<SwiGluExpert>.Ok(new SwiGluExpert(raw)) : SynopResult<SwiGluExpert>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_swiglu_expert_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SharedExpertBranch : NativeNnHandle
    {
        internal SharedExpertBranch(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_shared_expert_free(handle);

        public static unsafe SynopResult<SharedExpertBranch> Create(
            nuint numShared,
            nuint dModel,
            nuint dFfnShared,
            bool withSigmoidGate = false,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_shared_expert_new(numShared, dModel, dFfnShared, withSigmoidGate, seed, &raw);
            return st == 0u ? SynopResult<SharedExpertBranch>.Ok(new SharedExpertBranch(raw)) : SynopResult<SharedExpertBranch>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_shared_expert_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
    // ============================================================================

    public sealed class KvCache : NativeNnHandle
    {
        internal KvCache(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_kv_cache_free(handle);

        public static unsafe SynopResult<KvCache> Create(
            nuint nLayers,
            nuint batchSize,
            nuint nKvHeads,
            nuint maxSeqLen,
            nuint headDim)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_kv_cache_new(nLayers, batchSize, nKvHeads, maxSeqLen, headDim, &raw);
            return st == 0u ? SynopResult<KvCache>.Ok(new KvCache(raw)) : SynopResult<KvCache>.FromLastError(st);
        }

        public unsafe SynopResult<KvCacheInfo> Info()
        {
            nuint seqLen = 0;
            nuint maxSeqLen = 0;
            nuint numLayers = 0;
            uint st = NativeMethodsNn.synop_nn_kv_cache_info(RawHandle, &seqLen, &maxSeqLen, &numLayers);
            return st == 0u
                ? SynopResult<KvCacheInfo>.Ok(new KvCacheInfo(seqLen, maxSeqLen, numLayers))
                : SynopResult<KvCacheInfo>.FromLastError(st);
        }

        public SynopUnitResult ResetCache()
        {
            uint st = NativeMethodsNn.synop_nn_kv_cache_reset(RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }

    public sealed class LlamaBlock : NativeNnHandle
    {
        internal LlamaBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_llama_block_free(handle);

        public static unsafe SynopResult<LlamaBlock> Create(in LlamaConfig cfg, ulong seed = 42UL)
        {
            SynopNnLlamaConfigNative nativeCfg = cfg.ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_llama_block_new(&nativeCfg, seed, &raw);
            return st == 0u ? SynopResult<LlamaBlock>.Ok(new LlamaBlock(raw)) : SynopResult<LlamaBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_llama_block_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> NumParams()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_llama_block_num_params(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }
    }

    public sealed class LlamaForCausalLM : NativeNnHandle
    {
        internal LlamaForCausalLM(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_llama_free(handle);

        public static unsafe SynopResult<LlamaForCausalLM> Create(in LlamaConfig cfg, ulong seed = 42UL)
        {
            SynopNnLlamaConfigNative nativeCfg = cfg.ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_llama_new(&nativeCfg, seed, &raw);
            return st == 0u ? SynopResult<LlamaForCausalLM>.Ok(new LlamaForCausalLM(raw)) : SynopResult<LlamaForCausalLM>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(ReadOnlySpan<uint> tokenIds, nuint batch, nuint seqLen)
        {
            if ((nuint)tokenIds.Length != batch * seqLen)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "tokenIds length != batch * seqLen");
            }
            IntPtr raw = IntPtr.Zero;
            fixed (uint* p = tokenIds)
            {
                uint st = NativeMethodsNn.synop_nn_llama_forward(
                    RawHandle,
                    tokenIds.IsEmpty ? null : p,
                    batch,
                    seqLen,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Prefill(ReadOnlySpan<uint> tokenIds, nuint batch, nuint seqLen, KvCache cache)
        {
            if (cache == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cache is null");
            if ((nuint)tokenIds.Length != batch * seqLen)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "tokenIds length != batch * seqLen");
            }
            IntPtr raw = IntPtr.Zero;
            fixed (uint* p = tokenIds)
            {
                uint st = NativeMethodsNn.synop_nn_llama_prefill(
                    RawHandle,
                    tokenIds.IsEmpty ? null : p,
                    batch,
                    seqLen,
                    cache.RawHandle,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> DecodeStep(ReadOnlySpan<uint> nextTokenIds, nuint batch, KvCache cache)
        {
            if (cache == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cache is null");
            if ((nuint)nextTokenIds.Length != batch)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrInvalidArg, "nextTokenIds length != batch");
            }
            IntPtr raw = IntPtr.Zero;
            fixed (uint* p = nextTokenIds)
            {
                uint st = NativeMethodsNn.synop_nn_llama_decode_step(
                    RawHandle,
                    nextTokenIds.IsEmpty ? null : p,
                    batch,
                    cache.RawHandle,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<double> ForwardBackwardLoss(
            ReadOnlySpan<uint> tokenIds,
            ReadOnlySpan<uint> targets,
            nuint batch,
            nuint seqLen)
        {
            if ((nuint)tokenIds.Length != batch * seqLen || (nuint)targets.Length != batch * seqLen)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "tokenIds/targets length mismatch");
            }
            double loss = 0.0;
            fixed (uint* tp = tokenIds)
            fixed (uint* gp = targets)
            {
                uint st = NativeMethodsNn.synop_nn_llama_forward_backward_loss(
                    RawHandle,
                    tokenIds.IsEmpty ? null : tp,
                    targets.IsEmpty ? null : gp,
                    batch,
                    seqLen,
                    &loss
                );
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult SaveSafetensors(string path)
        {
            if (path == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "path is null"));
            byte[] pBuf = NnStringUtil.EncodeUtf8NullTerminated(path);
            fixed (byte* p = pBuf)
            {
                uint st = NativeMethodsNn.synop_nn_llama_save_safetensors(RawHandle, p);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult LoadSafetensors(string path)
        {
            if (path == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "path is null"));
            byte[] pBuf = NnStringUtil.EncodeUtf8NullTerminated(path);
            fixed (byte* p = pBuf)
            {
                uint st = NativeMethodsNn.synop_nn_llama_load_safetensors(RawHandle, p);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult ExportGgufQ40(string path)
        {
            if (path == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "path is null"));
            byte[] pBuf = NnStringUtil.EncodeUtf8NullTerminated(path);
            fixed (byte* p = pBuf)
            {
                uint st = NativeMethodsNn.synop_nn_llama_export_gguf_q4_0(RawHandle, p);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    public sealed class QuantizedLinearQ40 : NativeNnHandle
    {
        internal QuantizedLinearQ40(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_quantized_linear_q4_0_free(handle);

        public static unsafe SynopResult<QuantizedLinearQ40> FromF32(
            ReadOnlySpan<float> weights,
            nuint outFeatures,
            nuint inFeatures)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* wp = weights)
            {
                uint st = NativeMethodsNn.synop_nn_quantized_linear_q4_0_from_f32(
                    weights.IsEmpty ? null : wp,
                    (nuint)weights.Length,
                    outFeatures,
                    inFeatures,
                    &raw
                );
                return st == 0u ? SynopResult<QuantizedLinearQ40>.Ok(new QuantizedLinearQ40(raw)) : SynopResult<QuantizedLinearQ40>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_quantized_linear_q4_0_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class QuantizedLlamaForCausalLM : NativeNnHandle
    {
        internal QuantizedLlamaForCausalLM(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_quantized_llama_free(handle);

        public static unsafe SynopResult<QuantizedLlamaForCausalLM> LoadGgufMmap(string path)
        {
            if (path == null) return SynopResult<QuantizedLlamaForCausalLM>.Err(SynopStatus.ErrNullPointer, "path is null");
            byte[] pBuf = NnStringUtil.EncodeUtf8NullTerminated(path);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* p = pBuf)
            {
                uint st = NativeMethodsNn.synop_nn_quantized_llama_load_gguf_mmap(p, &raw);
                return st == 0u ? SynopResult<QuantizedLlamaForCausalLM>.Ok(new QuantizedLlamaForCausalLM(raw)) : SynopResult<QuantizedLlamaForCausalLM>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Forward(Tensor tokens)
        {
            if (tokens == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "tokens is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_quantized_llama_forward(RawHandle, tokens.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Prefill(Tensor prompt, KvCache cache)
        {
            if (prompt == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "prompt is null");
            if (cache == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cache is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_quantized_llama_prefill(RawHandle, prompt.RawHandle, cache.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> DecodeStep(Tensor nextTokens, KvCache cache)
        {
            if (nextTokens == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "nextTokens is null");
            if (cache == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cache is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_quantized_llama_decode_step(RawHandle, nextTokens.RawHandle, cache.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 6. Engram Memory, H-Net, Scientific, Equivariant, Sparse 3D & RNNs
    // ============================================================================

    public sealed class EngramMemoryBlock : NativeNnHandle
    {
        internal EngramMemoryBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_engram_free(handle);

        public static unsafe SynopResult<EngramMemoryBlock> Create(
            nuint dModel,
            nuint dMem,
            nuint vocabSize,
            ReadOnlySpan<uint> ngramOrders = default,
            nuint headsPerOrder = 2,
            nuint baseBucketsPerHead = 128,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* np = ngramOrders)
            {
                uint st = NativeMethodsNn.synop_nn_engram_new(
                    dModel,
                    dMem,
                    vocabSize,
                    ngramOrders.IsEmpty ? null : np,
                    (nuint)ngramOrders.Length,
                    headsPerOrder,
                    baseBucketsPerHead,
                    seed,
                    &raw
                );
                return st == 0u ? SynopResult<EngramMemoryBlock>.Ok(new EngramMemoryBlock(raw)) : SynopResult<EngramMemoryBlock>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Forward(Tensor hidden, ReadOnlySpan<uint> tokenIds)
        {
            if (hidden == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            IntPtr raw = IntPtr.Zero;
            fixed (uint* tp = tokenIds)
            {
                uint st = NativeMethodsNn.synop_nn_engram_forward(
                    RawHandle,
                    hidden.RawHandle,
                    tokenIds.IsEmpty ? null : tp,
                    (nuint)tokenIds.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class LutTokenCanonicalizer : NativeNnHandle
    {
        internal LutTokenCanonicalizer(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_token_canon_free(handle);

        public static unsafe SynopResult<LutTokenCanonicalizer> Identity(nuint vocabSize)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_token_canon_identity(vocabSize, &raw);
            return st == 0u ? SynopResult<LutTokenCanonicalizer>.Ok(new LutTokenCanonicalizer(raw)) : SynopResult<LutTokenCanonicalizer>.FromLastError(st);
        }

        public static unsafe SynopResult<LutTokenCanonicalizer> FromVocabSurfaces(ReadOnlySpan<string> surfaces)
        {
            int count = surfaces.Length;
            int totalBytes = 0;
            int[] offsets = new int[count];
            for (int i = 0; i < count; i++)
            {
                string s = surfaces[i] ?? string.Empty;
                offsets[i] = totalBytes;
                totalBytes += Encoding.UTF8.GetByteCount(s) + 1;
            }
            byte[] pool = new byte[totalBytes > 0 ? totalBytes : 1];
            for (int i = 0; i < count; i++)
            {
                string s = surfaces[i] ?? string.Empty;
                int written = s.Length > 0 ? Encoding.UTF8.GetBytes(s.AsSpan(), pool.AsSpan(offsets[i])) : 0;
                pool[offsets[i] + written] = 0;
            }
            Span<IntPtr> ptrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            IntPtr raw = IntPtr.Zero;
            fixed (byte* poolPtr = pool)
            {
                for (int i = 0; i < count; i++)
                {
                    ptrs[i] = (IntPtr)(poolPtr + offsets[i]);
                }
                fixed (IntPtr* pPtrs = ptrs)
                {
                    uint st = NativeMethodsNn.synop_nn_token_canon_from_surfaces(
                        count == 0 ? null : (byte**)pPtrs,
                        (nuint)count,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<LutTokenCanonicalizer>.Ok(new LutTokenCanonicalizer(raw))
                        : SynopResult<LutTokenCanonicalizer>.FromLastError(st);
                }
            }
        }

        public unsafe SynopResult<nuint> UniqueCount()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_token_canon_unique_count(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<uint[]> Canonicalize(ReadOnlySpan<uint> rawIds)
        {
            uint[] output = new uint[rawIds.Length];
            nuint outLen = 0;
            fixed (uint* rp = rawIds)
            fixed (uint* op = output)
            {
                uint st = NativeMethodsNn.synop_nn_token_canon_canonicalize(
                    RawHandle,
                    rawIds.IsEmpty ? null : rp,
                    (nuint)rawIds.Length,
                    output.Length == 0 ? null : op,
                    (nuint)output.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<uint[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != output.Length) Array.Resize(ref output, len);
            return SynopResult<uint[]>.Ok(output);
        }
    }

    public sealed class MultiHeadNgramHasher : NativeNnHandle
    {
        internal MultiHeadNgramHasher(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_ngram_hasher_free(handle);

        public static unsafe SynopResult<MultiHeadNgramHasher> Create(
            ReadOnlySpan<uint> ngramOrders = default,
            nuint headsPerOrder = 2,
            nuint baseBuckets = 128)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* np = ngramOrders)
            {
                uint st = NativeMethodsNn.synop_nn_ngram_hasher_new(
                    ngramOrders.IsEmpty ? null : np,
                    (nuint)ngramOrders.Length,
                    headsPerOrder,
                    baseBuckets,
                    &raw
                );
                return st == 0u ? SynopResult<MultiHeadNgramHasher>.Ok(new MultiHeadNgramHasher(raw)) : SynopResult<MultiHeadNgramHasher>.FromLastError(st);
            }
        }

        public unsafe SynopResult<NgramHasherInfo> Info()
        {
            nuint totalHeads = 0;
            nuint totalEntries = 0;
            uint st = NativeMethodsNn.synop_nn_ngram_hasher_info(RawHandle, &totalHeads, &totalEntries);
            return st == 0u
                ? SynopResult<NgramHasherInfo>.Ok(new NgramHasherInfo(totalHeads, totalEntries))
                : SynopResult<NgramHasherInfo>.FromLastError(st);
        }

        public unsafe SynopResult<int[]> HashSequence(ReadOnlySpan<uint> canonicalIds)
        {
            SynopResult<NgramHasherInfo> inf = Info();
            if (inf.IsErr) return SynopResult<int[]>.Err(inf.Error);
            int[] output = new int[checked((int)((nuint)canonicalIds.Length * inf.Value.TotalHeads))];
            nuint outLen = 0;
            fixed (uint* cp = canonicalIds)
            fixed (int* op = output)
            {
                uint st = NativeMethodsNn.synop_nn_ngram_hasher_hash_sequence(
                    RawHandle,
                    canonicalIds.IsEmpty ? null : cp,
                    (nuint)canonicalIds.Length,
                    output.Length == 0 ? null : op,
                    (nuint)output.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<int[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != output.Length) Array.Resize(ref output, len);
            return SynopResult<int[]>.Ok(output);
        }
    }

    public sealed class HNetBlock : NativeNnHandle
    {
        internal HNetBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_hnet_free(handle);

        public static unsafe SynopResult<HNetBlock> Create(
            nuint dByte,
            nuint dMain,
            nuint nMainHeads,
            nuint nMainKvHeads = 0,
            nuint dFfByte = 0,
            nuint dFfMain = 0,
            float boundaryThreshold = 0.5f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_hnet_new(
                dByte,
                dMain,
                nMainHeads,
                nMainKvHeads,
                dFfByte,
                dFfMain,
                boundaryThreshold,
                seed,
                &raw
            );
            return st == 0u ? SynopResult<HNetBlock>.Ok(new HNetBlock(raw)) : SynopResult<HNetBlock>.FromLastError(st);
        }

        public unsafe SynopResult<HNetForwardResult> Forward(Tensor hidden, nuint maxBoundaryProbs = 4096)
        {
            if (hidden == null) return SynopResult<HNetForwardResult>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            float[] probs = new float[checked((int)maxBoundaryProbs)];
            nuint pLen = 0;
            IntPtr raw = IntPtr.Zero;
            fixed (float* pp = probs)
            {
                uint st = NativeMethodsNn.synop_nn_hnet_forward(
                    RawHandle,
                    hidden.RawHandle,
                    &raw,
                    probs.Length == 0 ? null : pp,
                    (nuint)probs.Length,
                    &pLen
                );
                if (st != 0u) return SynopResult<HNetForwardResult>.FromLastError(st);
            }
            int len = checked((int)pLen);
            if (len != probs.Length) Array.Resize(ref probs, len);
            return SynopResult<HNetForwardResult>.Ok(new HNetForwardResult(new Tensor(raw), probs));
        }
    }

    public sealed class HNetRaggedBackbone : NativeNnHandle
    {
        internal HNetRaggedBackbone(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_hnet_ragged_free(handle);

        public static unsafe SynopResult<HNetRaggedBackbone> Create(
            nuint dMain,
            nuint nHeads = 2,
            nuint nKvHeads = 0,
            nuint dFf = 0,
            float normEps = 1e-5f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_hnet_ragged_new(dMain, nHeads, nKvHeads, dFf, normEps, seed, &raw);
            return st == 0u ? SynopResult<HNetRaggedBackbone>.Ok(new HNetRaggedBackbone(raw)) : SynopResult<HNetRaggedBackbone>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> ForwardRagged(Tensor packed, ReadOnlySpan<int> cuSeqlens)
        {
            if (packed == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "packed is null");
            IntPtr raw = IntPtr.Zero;
            fixed (int* cp = cuSeqlens)
            {
                uint st = NativeMethodsNn.synop_nn_hnet_ragged_forward(
                    RawHandle,
                    packed.RawHandle,
                    cuSeqlens.IsEmpty ? null : cp,
                    (nuint)cuSeqlens.Length,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class DynamicChunkRouter : NativeNnHandle
    {
        internal DynamicChunkRouter(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_chunk_router_free(handle);

        public static unsafe SynopResult<DynamicChunkRouter> Create(
            nuint dByte,
            float threshold = 0.5f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_chunk_router_new(dByte, threshold, seed, &raw);
            return st == 0u ? SynopResult<DynamicChunkRouter>.Ok(new DynamicChunkRouter(raw)) : SynopResult<DynamicChunkRouter>.FromLastError(st);
        }

        public unsafe SynopResult<ChunkRouteResult> Route(Tensor hidden, nuint maxLen = 4096)
        {
            if (hidden == null) return SynopResult<ChunkRouteResult>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            int cap = checked((int)maxLen);
            float[] probs = new float[cap];
            byte[] boundaries = new byte[cap];
            nuint outLen = 0;
            fixed (float* pp = probs)
            fixed (byte* bp = boundaries)
            {
                uint st = NativeMethodsNn.synop_nn_chunk_router_route(
                    RawHandle,
                    hidden.RawHandle,
                    cap == 0 ? null : pp,
                    cap == 0 ? null : bp,
                    maxLen,
                    &outLen
                );
                if (st != 0u) return SynopResult<ChunkRouteResult>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != probs.Length)
            {
                Array.Resize(ref probs, len);
                Array.Resize(ref boundaries, len);
            }
            return SynopResult<ChunkRouteResult>.Ok(new ChunkRouteResult(probs, boundaries));
        }
    }

    public sealed class Fno2dBlock : NativeNnHandle
    {
        internal Fno2dBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_fno2d_free(handle);

        public static unsafe SynopResult<Fno2dBlock> Create(
            nuint channels,
            nuint gridH,
            nuint gridW,
            nuint modesH,
            nuint modesW,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_fno2d_new(channels, gridH, gridW, modesH, modesW, seed, &raw);
            return st == 0u ? SynopResult<Fno2dBlock>.Ok(new Fno2dBlock(raw)) : SynopResult<Fno2dBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_fno2d_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SpectralConv2d : NativeNnHandle
    {
        internal SpectralConv2d(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_spectral_conv2d_free(handle);

        public static unsafe SynopResult<SpectralConv2d> Create(
            nuint cIn,
            nuint cOut,
            nuint modesH,
            nuint modesW,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_spectral_conv2d_new(cIn, cOut, modesH, modesW, seed, &raw);
            return st == 0u ? SynopResult<SpectralConv2d>.Ok(new SpectralConv2d(raw)) : SynopResult<SpectralConv2d>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_spectral_conv2d_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class TttLinearBlock : NativeNnHandle
    {
        internal TttLinearBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_ttt_linear_free(handle);

        public static unsafe SynopResult<TttLinearBlock> Create(
            nuint hiddenSize,
            nuint miniBatchSize = 4,
            float baseLr = 0.1f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_ttt_linear_new(hiddenSize, miniBatchSize, baseLr, seed, &raw);
            return st == 0u ? SynopResult<TttLinearBlock>.Ok(new TttLinearBlock(raw)) : SynopResult<TttLinearBlock>.FromLastError(st);
        }

        public unsafe SynopResult<TttLinearOutput> Forward(Tensor x)
        {
            if (x == null) return SynopResult<TttLinearOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr yRaw = IntPtr.Zero;
            IntPtr wRaw = IntPtr.Zero;
            IntPtr bRaw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_ttt_linear_forward(RawHandle, x.RawHandle, &yRaw, &wRaw, &bRaw);
            return st == 0u
                ? SynopResult<TttLinearOutput>.Ok(new TttLinearOutput(new Tensor(yRaw), new Tensor(wRaw), new Tensor(bRaw)))
                : SynopResult<TttLinearOutput>.FromLastError(st);
        }
    }

    public sealed class EquivariantTpLayer : NativeNnHandle
    {
        internal EquivariantTpLayer(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_equivariant_tp_free(handle);

        public static unsafe SynopResult<EquivariantTpLayer> Create(
            nuint inChannels,
            nuint outChannels,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_equivariant_tp_new(inChannels, outChannels, seed, &raw);
            return st == 0u ? SynopResult<EquivariantTpLayer>.Ok(new EquivariantTpLayer(raw)) : SynopResult<EquivariantTpLayer>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x, Tensor coords)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (coords == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "coords is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_equivariant_tp_forward(RawHandle, x.RawHandle, coords.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class VoxelRulebook : NativeNnHandle
    {
        internal VoxelRulebook(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_voxel_rulebook_free(handle);

        public static unsafe SynopResult<VoxelRulebook> Build(
            ReadOnlySpan<int> coordsFlat4,
            nuint kD = 3,
            nuint kH = 3,
            nuint kW = 3)
        {
            if (coordsFlat4.Length % 4 != 0)
            {
                return SynopResult<VoxelRulebook>.Err(
                    SynopStatus.ErrInvalidArg,
                    "coordsFlat4 length must be a multiple of 4 [b, x, y, z]"
                );
            }
            IntPtr raw = IntPtr.Zero;
            fixed (int* cp = coordsFlat4)
            {
                uint st = NativeMethodsNn.synop_nn_voxel_rulebook_build(
                    coordsFlat4.IsEmpty ? null : cp,
                    (nuint)(coordsFlat4.Length / 4),
                    kD,
                    kH,
                    kW,
                    &raw
                );
                return st == 0u ? SynopResult<VoxelRulebook>.Ok(new VoxelRulebook(raw)) : SynopResult<VoxelRulebook>.FromLastError(st);
            }
        }

        public unsafe SynopResult<VoxelRulebookStats> Stats()
        {
            nuint nActive = 0;
            nuint totalRules = 0;
            uint st = NativeMethodsNn.synop_nn_voxel_rulebook_stats(RawHandle, &nActive, &totalRules);
            return st == 0u
                ? SynopResult<VoxelRulebookStats>.Ok(new VoxelRulebookStats(nActive, totalRules))
                : SynopResult<VoxelRulebookStats>.FromLastError(st);
        }
    }

    public sealed class SubmanifoldSparseConv3d : NativeNnHandle
    {
        internal SubmanifoldSparseConv3d(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_sparse_conv3d_free(handle);

        public static unsafe SynopResult<SubmanifoldSparseConv3d> Create(
            nuint inChannels,
            nuint outChannels,
            nuint kD = 3,
            nuint kH = 3,
            nuint kW = 3,
            bool withBias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sparse_conv3d_new(
                inChannels, outChannels, kD, kH, kW, withBias, seed, &raw
            );
            return st == 0u ? SynopResult<SubmanifoldSparseConv3d>.Ok(new SubmanifoldSparseConv3d(raw)) : SynopResult<SubmanifoldSparseConv3d>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor feats, VoxelRulebook rulebook)
        {
            if (feats == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "feats is null");
            if (rulebook == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "rulebook is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_sparse_conv3d_forward(RawHandle, feats.RawHandle, rulebook.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class GruCell : NativeNnHandle
    {
        internal GruCell(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_gru_cell_free(handle);

        public static unsafe SynopResult<GruCell> Create(
            nuint inputSize,
            nuint hiddenSize,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_gru_cell_new(inputSize, hiddenSize, seed, &raw);
            return st == 0u ? SynopResult<GruCell>.Ok(new GruCell(raw)) : SynopResult<GruCell>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Unroll(ReadOnlySpan<Tensor> xs, Tensor h0)
        {
            if (h0 == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "h0 is null");
            int count = xs.Length;
            Span<IntPtr> rawXs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawXs[i] = xs[i] != null ? xs[i].RawHandle : IntPtr.Zero;
            }
            IntPtr rawHn = IntPtr.Zero;
            fixed (IntPtr* pXs = rawXs)
            {
                uint st = NativeMethodsNn.synop_nn_gru_cell_unroll(
                    RawHandle,
                    count == 0 ? null : pXs,
                    (nuint)count,
                    h0.RawHandle,
                    &rawHn
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(rawHn)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class LstmCell : NativeNnHandle
    {
        internal LstmCell(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_lstm_cell_free(handle);

        public static unsafe SynopResult<LstmCell> Create(
            nuint inputSize,
            nuint hiddenSize,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_lstm_cell_new(inputSize, hiddenSize, seed, &raw);
            return st == 0u ? SynopResult<LstmCell>.Ok(new LstmCell(raw)) : SynopResult<LstmCell>.FromLastError(st);
        }

        public unsafe SynopResult<LstmUnrollOutput> Unroll(ReadOnlySpan<Tensor> xs, Tensor h0, Tensor c0)
        {
            if (h0 == null) return SynopResult<LstmUnrollOutput>.Err(SynopStatus.ErrNullPointer, "h0 is null");
            if (c0 == null) return SynopResult<LstmUnrollOutput>.Err(SynopStatus.ErrNullPointer, "c0 is null");
            int count = xs.Length;
            Span<IntPtr> rawXs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawXs[i] = xs[i] != null ? xs[i].RawHandle : IntPtr.Zero;
            }
            IntPtr rawHn = IntPtr.Zero;
            IntPtr rawCn = IntPtr.Zero;
            fixed (IntPtr* pXs = rawXs)
            {
                uint st = NativeMethodsNn.synop_nn_lstm_cell_unroll(
                    RawHandle,
                    count == 0 ? null : pXs,
                    (nuint)count,
                    h0.RawHandle,
                    c0.RawHandle,
                    &rawHn,
                    &rawCn
                );
                return st == 0u
                    ? SynopResult<LstmUnrollOutput>.Ok(new LstmUnrollOutput(new Tensor(rawHn), new Tensor(rawCn)))
                    : SynopResult<LstmUnrollOutput>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
    // ============================================================================

    public sealed class NoiseFlowScheduler : NativeNnHandle
    {
        internal NoiseFlowScheduler(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_noise_flow_free(handle);

        public static unsafe SynopResult<NoiseFlowScheduler> RectifiedFlow(float shift = 1.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_noise_flow_rectified_flow(shift, &raw);
            return st == 0u ? SynopResult<NoiseFlowScheduler>.Ok(new NoiseFlowScheduler(raw)) : SynopResult<NoiseFlowScheduler>.FromLastError(st);
        }

        public static unsafe SynopResult<NoiseFlowScheduler> DdimDefault(
            nuint numTrainSteps = 1000,
            float eta = 0.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_noise_flow_ddim_default(numTrainSteps, eta, &raw);
            return st == 0u ? SynopResult<NoiseFlowScheduler>.Ok(new NoiseFlowScheduler(raw)) : SynopResult<NoiseFlowScheduler>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> Timesteps(nuint numInferenceSteps)
        {
            float[] ts = new float[checked((int)(numInferenceSteps + 1))];
            nuint outLen = 0;
            fixed (float* p = ts)
            {
                uint st = NativeMethodsNn.synop_nn_noise_flow_timesteps(
                    RawHandle,
                    numInferenceSteps,
                    p,
                    (nuint)ts.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != ts.Length) Array.Resize(ref ts, len);
            return SynopResult<float[]>.Ok(ts);
        }

        public unsafe SynopResult<Tensor> AddNoise(Tensor cleanX0, Tensor noise, float tNorm)
        {
            if (cleanX0 == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cleanX0 is null");
            if (noise == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "noise is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_noise_flow_add_noise(RawHandle, cleanX0.RawHandle, noise.RawHandle, tNorm, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Step(
            Tensor modelOutput,
            float tCurr,
            float tNext,
            Tensor xT,
            DiffusionStepConfig? optCfg = null,
            ulong seed = 42UL)
        {
            if (modelOutput == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "modelOutput is null");
            if (xT == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "xT is null");
            IntPtr raw = IntPtr.Zero;
            uint st;
            if (optCfg.HasValue)
            {
                SynopNnDiffusionStepConfigNative nativeCfg = optCfg.Value.ToNative();
                st = NativeMethodsNn.synop_nn_noise_flow_step(
                    RawHandle, modelOutput.RawHandle, tCurr, tNext, xT.RawHandle, &nativeCfg, seed, &raw
                );
            }
            else
            {
                st = NativeMethodsNn.synop_nn_noise_flow_step(
                    RawHandle, modelOutput.RawHandle, tCurr, tNext, xT.RawHandle, null, seed, &raw
                );
            }
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<float[]> SampleLogitNormal(
            nuint batch,
            float mean = 0.0f,
            float stdDev = 1.0f,
            ulong seed = 42UL,
            ulong stepIdx = 0UL)
        {
            float[] output = new float[checked((int)batch)];
            fixed (float* p = output)
            {
                uint st = NativeMethodsNn.synop_nn_noise_flow_sample_logit_normal(
                    batch,
                    mean,
                    stdDev,
                    seed,
                    stepIdx,
                    output.Length == 0 ? null : p,
                    (nuint)output.Length
                );
                return st == 0u ? SynopResult<float[]>.Ok(output) : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> SinusoidalEmbedding(
            ReadOnlySpan<float> timesteps,
            nuint dim,
            float maxPeriod = 10000.0f)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* tp = timesteps)
            {
                uint st = NativeMethodsNn.synop_nn_noise_flow_sinusoidal_embedding(
                    timesteps.IsEmpty ? null : tp,
                    (nuint)timesteps.Length,
                    dim,
                    maxPeriod,
                    &raw
                );
                return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    public sealed class ConditionedDiTBlock : NativeNnHandle
    {
        internal ConditionedDiTBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_dit_block_free(handle);

        public static unsafe SynopResult<ConditionedDiTBlock> Create(
            nuint dModel,
            nuint dCond,
            nuint nHeads,
            nuint dFf = 0,
            ulong seed = 42UL)
        {
            nuint ff = dFf == 0 ? dModel * 4 : dFf;
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_dit_block_new(dModel, dCond, nHeads, ff, seed, &raw);
            return st == 0u ? SynopResult<ConditionedDiTBlock>.Ok(new ConditionedDiTBlock(raw)) : SynopResult<ConditionedDiTBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor hidden, Tensor cond)
        {
            if (hidden == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "hidden is null");
            if (cond == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cond is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_dit_block_forward(RawHandle, hidden.RawHandle, cond.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class DiscreteDiffusionScheduler : NativeNnHandle
    {
        internal DiscreteDiffusionScheduler(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_discrete_diffusion_free(handle);

        public static unsafe SynopResult<DiscreteDiffusionScheduler> LladaDefault(
            nuint vocabSize,
            uint maskTokenId)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_discrete_diffusion_llada(vocabSize, maskTokenId, &raw);
            return st == 0u ? SynopResult<DiscreteDiffusionScheduler>.Ok(new DiscreteDiffusionScheduler(raw)) : SynopResult<DiscreteDiffusionScheduler>.FromLastError(st);
        }

        public static unsafe SynopResult<DiscreteDiffusionScheduler> DiffusionGemmaDefault(
            nuint vocabSize,
            uint maskTokenId,
            nuint blockSize)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_discrete_diffusion_gemma(vocabSize, maskTokenId, blockSize, &raw);
            return st == 0u ? SynopResult<DiscreteDiffusionScheduler>.Ok(new DiscreteDiffusionScheduler(raw)) : SynopResult<DiscreteDiffusionScheduler>.FromLastError(st);
        }

        public static unsafe SynopResult<DiscreteDiffusionScheduler> TidarDefault(
            nuint vocabSize,
            uint maskTokenId)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_discrete_diffusion_tidar(vocabSize, maskTokenId, &raw);
            return st == 0u ? SynopResult<DiscreteDiffusionScheduler>.Ok(new DiscreteDiffusionScheduler(raw)) : SynopResult<DiscreteDiffusionScheduler>.FromLastError(st);
        }

        public unsafe SynopResult<CorruptTokensResult> CorruptTokens(
            ReadOnlySpan<uint> cleanIds,
            nuint promptLen,
            float t,
            ulong seed = 42UL)
        {
            uint[] corrupted = new uint[cleanIds.Length];
            byte[] maskFlags = new byte[cleanIds.Length];
            fixed (uint* cp = cleanIds)
            fixed (uint* op = corrupted)
            fixed (byte* mp = maskFlags)
            {
                uint st = NativeMethodsNn.synop_nn_discrete_diffusion_corrupt(
                    RawHandle,
                    cleanIds.IsEmpty ? null : cp,
                    (nuint)cleanIds.Length,
                    promptLen,
                    t,
                    seed,
                    corrupted.Length == 0 ? null : op,
                    maskFlags.Length == 0 ? null : mp
                );
                if (st != 0u) return SynopResult<CorruptTokensResult>.FromLastError(st);
            }
            return SynopResult<CorruptTokensResult>.Ok(new CorruptTokensResult(corrupted, maskFlags));
        }

        public unsafe SynopResult<MaskedDiffusionElbo> ElboLoss(
            Tensor logits,
            ReadOnlySpan<uint> cleanIdsFlat,
            ReadOnlySpan<byte> maskFlagsFlat,
            nuint batch,
            nuint seqLen,
            float t)
        {
            if (logits == null) return SynopResult<MaskedDiffusionElbo>.Err(SynopStatus.ErrNullPointer, "logits is null");
            if ((nuint)cleanIdsFlat.Length != batch * seqLen || (nuint)maskFlagsFlat.Length != batch * seqLen)
            {
                return SynopResult<MaskedDiffusionElbo>.Err(SynopStatus.ErrInvalidArg, "ElboLoss buffer length mismatch");
            }
            SynopNnMaskedDiffusionElboNative elbo = default;
            fixed (uint* cp = cleanIdsFlat)
            fixed (byte* mp = maskFlagsFlat)
            {
                uint st = NativeMethodsNn.synop_nn_discrete_diffusion_elbo_loss(
                    RawHandle,
                    logits.RawHandle,
                    cleanIdsFlat.IsEmpty ? null : cp,
                    maskFlagsFlat.IsEmpty ? null : mp,
                    batch,
                    seqLen,
                    t,
                    &elbo
                );
                return st == 0u
                    ? SynopResult<MaskedDiffusionElbo>.Ok(new MaskedDiffusionElbo(elbo))
                    : SynopResult<MaskedDiffusionElbo>.FromLastError(st);
            }
        }
    }

    public sealed class SpeculativeDrafter : NativeNnHandle
    {
        internal SpeculativeDrafter(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_drafter_free(handle);

        public static unsafe SynopResult<SpeculativeDrafter> MtpChain(
            nuint vocabSize,
            nuint dModel,
            nuint depth = 3,
            float lossWeight = 0.3f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_drafter_mtp_chain_new(vocabSize, dModel, depth, lossWeight, seed, &raw);
            return st == 0u ? SynopResult<SpeculativeDrafter>.Ok(new SpeculativeDrafter(raw)) : SynopResult<SpeculativeDrafter>.FromLastError(st);
        }

        public static unsafe SynopResult<SpeculativeDrafter> Dflash(
            nuint vocabSize,
            nuint dModel,
            nuint blockLen = 4,
            nuint numInjectedLayers = 2,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_drafter_dflash_new(vocabSize, dModel, blockLen, numInjectedLayers, seed, &raw);
            return st == 0u ? SynopResult<SpeculativeDrafter>.Ok(new SpeculativeDrafter(raw)) : SynopResult<SpeculativeDrafter>.FromLastError(st);
        }

        public static unsafe SynopResult<SpeculativeDrafter> Dspark(
            nuint vocabSize,
            nuint dModel,
            nuint lowRank = 16,
            nuint maxSteps = 6,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_drafter_dspark_new(vocabSize, dModel, lowRank, maxSteps, seed, &raw);
            return st == 0u ? SynopResult<SpeculativeDrafter>.Ok(new SpeculativeDrafter(raw)) : SynopResult<SpeculativeDrafter>.FromLastError(st);
        }

        public unsafe SynopResult<DraftProposalResult> Propose(
            Tensor lastHidden,
            ReadOnlySpan<uint> anchorTokens,
            nuint draftLen)
        {
            if (lastHidden == null) return SynopResult<DraftProposalResult>.Err(SynopStatus.ErrNullPointer, "lastHidden is null");
            int cap = checked((int)((nuint)anchorTokens.Length * draftLen + 16));
            uint[] tokensFlat = new uint[cap];
            float[] confFlat = new float[cap];
            nuint total = 0;
            nuint forwardPasses = 0;
            fixed (uint* ap = anchorTokens)
            fixed (uint* tp = tokensFlat)
            fixed (float* cp = confFlat)
            {
                uint st = NativeMethodsNn.synop_nn_drafter_propose(
                    RawHandle,
                    lastHidden.RawHandle,
                    anchorTokens.IsEmpty ? null : ap,
                    (nuint)anchorTokens.Length,
                    draftLen,
                    tp,
                    cp,
                    (nuint)cap,
                    &total,
                    &forwardPasses
                );
                if (st != 0u) return SynopResult<DraftProposalResult>.FromLastError(st);
            }
            int len = checked((int)total);
            if (len != tokensFlat.Length)
            {
                Array.Resize(ref tokensFlat, len);
                Array.Resize(ref confFlat, len);
            }
            return SynopResult<DraftProposalResult>.Ok(new DraftProposalResult(tokensFlat, confFlat, forwardPasses));
        }

        public unsafe SynopResult<MtpTrainingLossResult> MtpTrainingLoss(
            Tensor hSeq,
            ReadOnlySpan<uint> tokenIdsFlat,
            nuint batch,
            nuint seqLen,
            nuint maxDepth = 16)
        {
            if (hSeq == null) return SynopResult<MtpTrainingLossResult>.Err(SynopStatus.ErrNullPointer, "hSeq is null");
            float[] depthLosses = new float[checked((int)maxDepth)];
            double totalLoss = 0.0;
            nuint dLen = 0;
            fixed (uint* tp = tokenIdsFlat)
            fixed (float* dp = depthLosses)
            {
                uint st = NativeMethodsNn.synop_nn_drafter_mtp_training_loss(
                    RawHandle,
                    hSeq.RawHandle,
                    tokenIdsFlat.IsEmpty ? null : tp,
                    batch,
                    seqLen,
                    &totalLoss,
                    depthLosses.Length == 0 ? null : dp,
                    (nuint)depthLosses.Length,
                    &dLen
                );
                if (st != 0u) return SynopResult<MtpTrainingLossResult>.FromLastError(st);
            }
            int len = checked((int)dLen);
            if (len != depthLosses.Length) Array.Resize(ref depthLosses, len);
            return SynopResult<MtpTrainingLossResult>.Ok(new MtpTrainingLossResult(totalLoss, depthLosses));
        }
    }

    public sealed class MtpDepthHead : NativeNnHandle
    {
        internal MtpDepthHead(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_mtp_depth_head_free(handle);

        public static unsafe SynopResult<MtpDepthHead> Create(nuint dModel, ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_mtp_depth_head_new(dModel, seed, &raw);
            return st == 0u ? SynopResult<MtpDepthHead>.Ok(new MtpDepthHead(raw)) : SynopResult<MtpDepthHead>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Step(Tensor hPrev, Tensor tokEmb)
        {
            if (hPrev == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "hPrev is null");
            if (tokEmb == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "tokEmb is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_mtp_depth_head_step(RawHandle, hPrev.RawHandle, tokEmb.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class HardwareAwareConfidenceScheduler : NativeNnHandle
    {
        internal HardwareAwareConfidenceScheduler(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_verify_scheduler_free(handle);

        public static unsafe SynopResult<HardwareAwareConfidenceScheduler> Create(
            nuint minLen = 1,
            nuint maxLen = 16,
            float survivalStopThreshold = 0.25f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_verify_scheduler_new(minLen, maxLen, survivalStopThreshold, &raw);
            return st == 0u
                ? SynopResult<HardwareAwareConfidenceScheduler>.Ok(new HardwareAwareConfidenceScheduler(raw))
                : SynopResult<HardwareAwareConfidenceScheduler>.FromLastError(st);
        }

        public unsafe SynopResult<bool> ShouldStopDrafting(ReadOnlySpan<float> stepConfidences)
        {
            byte stop = 0;
            fixed (float* p = stepConfidences)
            {
                uint st = NativeMethodsNn.synop_nn_verify_scheduler_should_stop(
                    RawHandle,
                    stepConfidences.IsEmpty ? null : p,
                    (nuint)stepConfidences.Length,
                    &stop
                );
                return st == 0u ? SynopResult<bool>.Ok(stop != 0) : SynopResult<bool>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> ChooseVerifyLength(ReadOnlySpan<float> stepConfidences)
        {
            nuint len = 0;
            fixed (float* p = stepConfidences)
            {
                uint st = NativeMethodsNn.synop_nn_verify_scheduler_choose_len(
                    RawHandle,
                    stepConfidences.IsEmpty ? null : p,
                    (nuint)stepConfidences.Length,
                    &len
                );
                return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 8. Graph Neural Networks (GNN)
    // ============================================================================

    public sealed class GraphBatch : NativeNnHandle
    {
        internal GraphBatch(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_graph_batch_free(handle);

        public static unsafe SynopResult<GraphBatch> Create(
            nuint numNodes,
            ReadOnlySpan<uint> edgeSrc,
            ReadOnlySpan<uint> edgeDst,
            ReadOnlySpan<uint> nodeGraphId = default,
            nuint numGraphs = 1)
        {
            if (edgeSrc.Length != edgeDst.Length)
            {
                return SynopResult<GraphBatch>.Err(SynopStatus.ErrInvalidArg, "edgeSrc and edgeDst length mismatch");
            }
            IntPtr raw = IntPtr.Zero;
            fixed (uint* sp = edgeSrc)
            fixed (uint* dp = edgeDst)
            fixed (uint* gp = nodeGraphId)
            {
                uint st = NativeMethodsNn.synop_nn_graph_batch_new(
                    numNodes,
                    edgeSrc.IsEmpty ? null : sp,
                    edgeDst.IsEmpty ? null : dp,
                    (nuint)edgeSrc.Length,
                    nodeGraphId.IsEmpty ? null : gp,
                    numGraphs,
                    &raw
                );
                return st == 0u ? SynopResult<GraphBatch>.Ok(new GraphBatch(raw)) : SynopResult<GraphBatch>.FromLastError(st);
            }
        }

        public unsafe SynopResult<GraphBatchCounts> Counts()
        {
            nuint numNodes = 0;
            nuint numEdges = 0;
            uint st = NativeMethodsNn.synop_nn_graph_batch_counts(RawHandle, &numNodes, &numEdges);
            return st == 0u
                ? SynopResult<GraphBatchCounts>.Ok(new GraphBatchCounts(numNodes, numEdges))
                : SynopResult<GraphBatchCounts>.FromLastError(st);
        }

        public SynopUnitResult SetEdgeAttr(Tensor edgeAttr)
        {
            if (edgeAttr == null) return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "edgeAttr is null"));
            uint st = NativeMethodsNn.synop_nn_graph_batch_set_edge_attr(RawHandle, edgeAttr.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopUnitResult SetEdgeType(ReadOnlySpan<uint> edgeType)
        {
            fixed (uint* p = edgeType)
            {
                uint st = NativeMethodsNn.synop_nn_graph_batch_set_edge_type(
                    RawHandle,
                    edgeType.IsEmpty ? null : p,
                    (nuint)edgeType.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    public sealed class GcnConv : NativeNnHandle
    {
        internal GcnConv(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_gcn_conv_free(handle);

        public static unsafe SynopResult<GcnConv> Create(
            nuint inFeatures,
            nuint outFeatures,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_gcn_conv_new(inFeatures, outFeatures, seed, &raw);
            return st == 0u ? SynopResult<GcnConv>.Ok(new GcnConv(raw)) : SynopResult<GcnConv>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(
            Tensor x,
            Tensor edgeSrc,
            Tensor edgeDst,
            Tensor edgeWeight)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (edgeSrc == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "edgeSrc is null");
            if (edgeDst == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "edgeDst is null");
            if (edgeWeight == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "edgeWeight is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_gcn_conv_forward(
                RawHandle,
                x.RawHandle,
                edgeSrc.RawHandle,
                edgeDst.RawHandle,
                edgeWeight.RawHandle,
                &raw
            );
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class GraphLayer : NativeNnHandle
    {
        internal GraphLayer(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_graph_layer_free(handle);

        public static unsafe SynopResult<GraphLayer> GatV2(
            nuint inDim,
            nuint outHeadDim,
            nuint numHeads,
            float negSlope = 0.2f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_gatv2_new(inDim, outHeadDim, numHeads, negSlope, seed, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public static unsafe SynopResult<GraphLayer> GraphSage(
            nuint inDim,
            nuint outDim,
            ScatterReduceOp agg = ScatterReduceOp.Mean,
            bool l2Normalize = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_sage_new(inDim, outDim, (uint)agg, l2Normalize, seed, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public static unsafe SynopResult<GraphLayer> Gin(
            nuint inDim,
            nuint hiddenDim,
            nuint outDim,
            float initEps = 0.0f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_gin_new(inDim, hiddenDim, outDim, initEps, seed, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public static unsafe SynopResult<GraphLayer> MpnnEdge(
            nuint nodeDim,
            nuint edgeDim,
            nuint outDim,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_mpnn_edge_new(nodeDim, edgeDim, outDim, seed, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public static unsafe SynopResult<GraphLayer> Rgcn(
            nuint inDim,
            nuint outDim,
            nuint numRelations,
            nuint numBases = 2,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_rgcn_new(inDim, outDim, numRelations, numBases, seed, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public static unsafe SynopResult<GraphLayer> GlobalPool(ScatterReduceOp op = ScatterReduceOp.Mean)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_global_pool_new((uint)op, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public static unsafe SynopResult<GraphLayer> GpsBlock(
            nuint hiddenSize,
            nuint numHeads,
            nuint ffnHidden = 0,
            ulong seed = 42UL)
        {
            nuint ff = ffnHidden == 0 ? hiddenSize * 2 : ffnHidden;
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_gps_block_new(hiddenSize, numHeads, ff, seed, &raw);
            return st == 0u ? SynopResult<GraphLayer>.Ok(new GraphLayer(raw)) : SynopResult<GraphLayer>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x, GraphBatch graph)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (graph == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "graph is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_graph_layer_forward(RawHandle, x.RawHandle, graph.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 9. Neuromorphic SNN
    // ============================================================================

    public sealed class LifNeuron : NativeNnHandle
    {
        internal LifNeuron(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_lif_free(handle);

        public static unsafe SynopResult<LifNeuron> Create(
            float beta = 0.9f,
            float threshold = 1.0f,
            float surrogateAlpha = 2.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_lif_new(beta, threshold, surrogateAlpha, &raw);
            return st == 0u ? SynopResult<LifNeuron>.Ok(new LifNeuron(raw)) : SynopResult<LifNeuron>.FromLastError(st);
        }

        public unsafe SynopResult<LifStepOutput> Step(Tensor x, Tensor vPrev)
        {
            if (x == null) return SynopResult<LifStepOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (vPrev == null) return SynopResult<LifStepOutput>.Err(SynopStatus.ErrNullPointer, "vPrev is null");
            IntPtr sp = IntPtr.Zero;
            IntPtr vn = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_lif_step(RawHandle, x.RawHandle, vPrev.RawHandle, &sp, &vn);
            return st == 0u
                ? SynopResult<LifStepOutput>.Ok(new LifStepOutput(new Tensor(sp), new Tensor(vn)))
                : SynopResult<LifStepOutput>.FromLastError(st);
        }
    }

    public sealed class PlifNeuron : NativeNnHandle
    {
        internal PlifNeuron(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_plif_free(handle);

        public static unsafe SynopResult<PlifNeuron> Create(
            nuint numNeurons,
            float initBeta = 0.9f,
            float threshold = 1.0f,
            SurrogateGradKind surrogate = SurrogateGradKind.FastSigmoid,
            float surrogateAlpha = 4.0f,
            SpikeResetMode resetMode = SpikeResetMode.SubtractSoft)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_plif_new(
                numNeurons,
                initBeta,
                threshold,
                (uint)surrogate,
                surrogateAlpha,
                (uint)resetMode,
                &raw
            );
            return st == 0u ? SynopResult<PlifNeuron>.Ok(new PlifNeuron(raw)) : SynopResult<PlifNeuron>.FromLastError(st);
        }

        public unsafe SynopResult<PlifStepOutput> Step(Tensor x, Tensor vPrev)
        {
            if (x == null) return SynopResult<PlifStepOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (vPrev == null) return SynopResult<PlifStepOutput>.Err(SynopStatus.ErrNullPointer, "vPrev is null");
            IntPtr sp = IntPtr.Zero;
            IntPtr vn = IntPtr.Zero;
            IntPtr vp = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_plif_step(RawHandle, x.RawHandle, vPrev.RawHandle, &sp, &vn, &vp);
            return st == 0u
                ? SynopResult<PlifStepOutput>.Ok(new PlifStepOutput(new Tensor(sp), new Tensor(vn), new Tensor(vp)))
                : SynopResult<PlifStepOutput>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> EffectiveBetas(nuint numNeurons)
        {
            float[] buf = new float[checked((int)numNeurons)];
            nuint outLen = 0;
            fixed (float* p = buf)
            {
                uint st = NativeMethodsNn.synop_nn_plif_effective_betas(
                    RawHandle,
                    buf.Length == 0 ? null : p,
                    (nuint)buf.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != buf.Length) Array.Resize(ref buf, len);
            return SynopResult<float[]>.Ok(buf);
        }
    }

    public sealed class AlifNeuron : NativeNnHandle
    {
        internal AlifNeuron(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_alif_free(handle);

        public static unsafe SynopResult<AlifNeuron> Create(
            float betaMem = 0.9f,
            float rhoAdapt = 0.95f,
            float baseThreshold = 1.0f,
            float betaAdapt = 0.2f,
            SpikeResetMode resetMode = SpikeResetMode.SubtractSoft)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_alif_new(
                betaMem,
                rhoAdapt,
                baseThreshold,
                betaAdapt,
                (uint)resetMode,
                &raw
            );
            return st == 0u ? SynopResult<AlifNeuron>.Ok(new AlifNeuron(raw)) : SynopResult<AlifNeuron>.FromLastError(st);
        }

        public unsafe SynopResult<AlifStepOutput> Step(Tensor x, Tensor vPrev, Tensor aPrev)
        {
            if (x == null) return SynopResult<AlifStepOutput>.Err(SynopStatus.ErrNullPointer, "x is null");
            if (vPrev == null) return SynopResult<AlifStepOutput>.Err(SynopStatus.ErrNullPointer, "vPrev is null");
            if (aPrev == null) return SynopResult<AlifStepOutput>.Err(SynopStatus.ErrNullPointer, "aPrev is null");
            IntPtr sp = IntPtr.Zero;
            IntPtr vn = IntPtr.Zero;
            IntPtr an = IntPtr.Zero;
            IntPtr th = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_alif_step(
                RawHandle, x.RawHandle, vPrev.RawHandle, aPrev.RawHandle, &sp, &vn, &an, &th
            );
            return st == 0u
                ? SynopResult<AlifStepOutput>.Ok(new AlifStepOutput(new Tensor(sp), new Tensor(vn), new Tensor(an), new Tensor(th)))
                : SynopResult<AlifStepOutput>.FromLastError(st);
        }
    }

    public sealed class AelifNeuron : NativeNnHandle
    {
        internal AelifNeuron(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_aelif_free(handle);

        public static unsafe SynopResult<AelifNeuron> Create(
            nuint numNeurons,
            AelifPreset preset = AelifPreset.Adapting,
            SurrogateGradKind surrogate = SurrogateGradKind.FastSigmoid,
            float surrogateAlpha = 4.0f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_aelif_new(
                numNeurons,
                (uint)preset,
                (uint)surrogate,
                surrogateAlpha,
                &raw
            );
            return st == 0u ? SynopResult<AelifNeuron>.Ok(new AelifNeuron(raw)) : SynopResult<AelifNeuron>.FromLastError(st);
        }

        public unsafe SynopResult<AelifStepOutput> Step(Tensor current, Tensor vPrev, Tensor wPrev)
        {
            if (current == null) return SynopResult<AelifStepOutput>.Err(SynopStatus.ErrNullPointer, "current is null");
            if (vPrev == null) return SynopResult<AelifStepOutput>.Err(SynopStatus.ErrNullPointer, "vPrev is null");
            if (wPrev == null) return SynopResult<AelifStepOutput>.Err(SynopStatus.ErrNullPointer, "wPrev is null");
            IntPtr sp = IntPtr.Zero;
            IntPtr vn = IntPtr.Zero;
            IntPtr wn = IntPtr.Zero;
            IntPtr vp = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_aelif_step(
                RawHandle, current.RawHandle, vPrev.RawHandle, wPrev.RawHandle, &sp, &vn, &wn, &vp
            );
            return st == 0u
                ? SynopResult<AelifStepOutput>.Ok(new AelifStepOutput(new Tensor(sp), new Tensor(vn), new Tensor(wn), new Tensor(vp)))
                : SynopResult<AelifStepOutput>.FromLastError(st);
        }
    }

    public sealed class AelifSpikingBlock : NativeNnHandle
    {
        internal AelifSpikingBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_aelif_block_free(handle);

        public static unsafe SynopResult<AelifSpikingBlock> Create(
            nuint hiddenDim,
            nuint timeSteps = 4,
            AelifPreset preset = AelifPreset.Adapting,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_aelif_block_new(hiddenDim, timeSteps, (uint)preset, seed, &raw);
            return st == 0u ? SynopResult<AelifSpikingBlock>.Ok(new AelifSpikingBlock(raw)) : SynopResult<AelifSpikingBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_aelif_block_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class IzhikevichNeuron : NativeNnHandle
    {
        internal IzhikevichNeuron(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_izhikevich_free(handle);

        public static unsafe SynopResult<IzhikevichNeuron> Create(
            IzhikevichPreset preset = IzhikevichPreset.RegularSpiking)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_izhikevich_new((uint)preset, &raw);
            return st == 0u ? SynopResult<IzhikevichNeuron>.Ok(new IzhikevichNeuron(raw)) : SynopResult<IzhikevichNeuron>.FromLastError(st);
        }

        public unsafe SynopResult<IzhikevichState> InitState(nuint n)
        {
            int count = checked((int)n);
            float[] v = new float[count];
            float[] u = new float[count];
            fixed (float* vp = v)
            fixed (float* up = u)
            {
                uint st = NativeMethodsNn.synop_nn_izhikevich_init_state(
                    RawHandle,
                    n,
                    count == 0 ? null : vp,
                    count == 0 ? null : up
                );
                if (st != 0u) return SynopResult<IzhikevichState>.FromLastError(st);
            }
            return SynopResult<IzhikevichState>.Ok(new IzhikevichState(v, u));
        }

        public unsafe SynopResult<float[]> Step(
            ReadOnlySpan<float> iExt,
            Span<float> vInout,
            Span<float> uInout)
        {
            if (iExt.Length != vInout.Length || iExt.Length != uInout.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "Izhikevich step span length mismatch");
            }
            float[] spikes = new float[iExt.Length];
            fixed (float* ip = iExt)
            fixed (float* vp = vInout)
            fixed (float* up = uInout)
            fixed (float* sp = spikes)
            {
                uint st = NativeMethodsNn.synop_nn_izhikevich_step(
                    RawHandle,
                    iExt.IsEmpty ? null : ip,
                    (nuint)iExt.Length,
                    vInout.IsEmpty ? null : vp,
                    uInout.IsEmpty ? null : up,
                    spikes.Length == 0 ? null : sp
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            return SynopResult<float[]>.Ok(spikes);
        }
    }

    public sealed class SpikformerBlock : NativeNnHandle
    {
        internal SpikformerBlock(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_spikformer_free(handle);

        public static unsafe SynopResult<SpikformerBlock> Create(
            nuint hiddenSize,
            nuint numHeads,
            nuint ffnHidden = 0,
            nuint numTimesteps = 4,
            float beta = 0.9f,
            float threshold = 1.0f,
            ulong seed = 42UL)
        {
            nuint ff = ffnHidden == 0 ? hiddenSize * 2 : ffnHidden;
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_spikformer_new(
                hiddenSize, numHeads, ff, numTimesteps, beta, threshold, seed, &raw
            );
            return st == 0u ? SynopResult<SpikformerBlock>.Ok(new SpikformerBlock(raw)) : SynopResult<SpikformerBlock>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            if (x == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_spikformer_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class BitPackedSpikeLinear : NativeNnHandle
    {
        internal BitPackedSpikeLinear(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_bitpacked_linear_free(handle);

        public static unsafe SynopResult<BitPackedSpikeLinear> Create(
            nuint inFeatures,
            nuint outFeatures,
            bool bias = true,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_bitpacked_linear_new(inFeatures, outFeatures, bias, seed, &raw);
            return st == 0u
                ? SynopResult<BitPackedSpikeLinear>.Ok(new BitPackedSpikeLinear(raw))
                : SynopResult<BitPackedSpikeLinear>.FromLastError(st);
        }

        public unsafe SynopResult<BitPackedOutput> ForwardEvents(Tensor spikes)
        {
            if (spikes == null) return SynopResult<BitPackedOutput>.Err(SynopStatus.ErrNullPointer, "spikes is null");
            IntPtr raw = IntPtr.Zero;
            SynopNnBitPackedStatsNative stats = default;
            uint st = NativeMethodsNn.synop_nn_bitpacked_linear_forward(RawHandle, spikes.RawHandle, &raw, &stats);
            return st == 0u
                ? SynopResult<BitPackedOutput>.Ok(new BitPackedOutput(new Tensor(raw), new BitPackedStats(stats)))
                : SynopResult<BitPackedOutput>.FromLastError(st);
        }
    }

    public sealed class EpropLinear : NativeNnHandle
    {
        internal EpropLinear(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_eprop_linear_free(handle);

        public static unsafe SynopResult<EpropLinear> Create(
            nuint inFeatures,
            nuint outFeatures,
            float betaMem = 0.9f,
            float threshold = 1.0f,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_eprop_linear_new(inFeatures, outFeatures, betaMem, threshold, seed, &raw);
            return st == 0u ? SynopResult<EpropLinear>.Ok(new EpropLinear(raw)) : SynopResult<EpropLinear>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> StepAndAccumulate(
            ReadOnlySpan<float> xPre,
            nuint outFeatures,
            ReadOnlySpan<float> learningSignal = default)
        {
            float[] spikes = new float[checked((int)outFeatures)];
            nuint outLen = 0;
            fixed (float* xp = xPre)
            fixed (float* lp = learningSignal)
            fixed (float* sp = spikes)
            {
                uint st = NativeMethodsNn.synop_nn_eprop_linear_step(
                    RawHandle,
                    xPre.IsEmpty ? null : xp,
                    (nuint)xPre.Length,
                    learningSignal.IsEmpty ? null : lp,
                    (nuint)learningSignal.Length,
                    spikes.Length == 0 ? null : sp,
                    (nuint)spikes.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != spikes.Length) Array.Resize(ref spikes, len);
            return SynopResult<float[]>.Ok(spikes);
        }
    }

    public sealed class StdpSynapse : NativeNnHandle
    {
        internal StdpSynapse(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_stdp_synapse_free(handle);

        public static unsafe SynopResult<StdpSynapse> Create(
            nuint inFeatures,
            nuint outFeatures,
            float initWeight = 0.5f,
            float decayPre = 0.9f,
            float decayPost = 0.9f,
            float aPlus = 0.01f,
            float aMinus = 0.01f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_stdp_synapse_new(
                inFeatures, outFeatures, initWeight, decayPre, decayPost, aPlus, aMinus, &raw
            );
            return st == 0u ? SynopResult<StdpSynapse>.Ok(new StdpSynapse(raw)) : SynopResult<StdpSynapse>.FromLastError(st);
        }

        public unsafe SynopUnitResult Update(ReadOnlySpan<float> sPre, ReadOnlySpan<float> sPost)
        {
            fixed (float* preP = sPre)
            fixed (float* postP = sPost)
            {
                uint st = NativeMethodsNn.synop_nn_stdp_synapse_update(
                    RawHandle,
                    sPre.IsEmpty ? null : preP,
                    (nuint)sPre.Length,
                    sPost.IsEmpty ? null : postP,
                    (nuint)sPost.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<float[]> Weight(nuint totalWeights)
        {
            float[] buf = new float[checked((int)totalWeights)];
            nuint outLen = 0;
            fixed (float* p = buf)
            {
                uint st = NativeMethodsNn.synop_nn_stdp_synapse_copy_weight(
                    RawHandle,
                    buf.Length == 0 ? null : p,
                    (nuint)buf.Length,
                    &outLen
                );
                if (st != 0u) return SynopResult<float[]>.FromLastError(st);
            }
            int len = checked((int)outLen);
            if (len != buf.Length) Array.Resize(ref buf, len);
            return SynopResult<float[]>.Ok(buf);
        }
    }

    // ============================================================================
    // 10. Embodied World Models & TensorDataset / DataLoader
    // ============================================================================

    public sealed class ActionConditionedDynamics : NativeNnHandle
    {
        internal ActionConditionedDynamics(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_action_dynamics_free(handle);

        public static unsafe SynopResult<ActionConditionedDynamics> Create(
            nuint dLatent,
            nuint dAction,
            nuint dCond,
            nuint nHeads,
            nuint dFf = 0,
            bool withRewardHead = true,
            ulong seed = 42UL)
        {
            nuint ff = dFf == 0 ? dLatent * 2 : dFf;
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_action_dynamics_new(
                dLatent, dAction, dCond, nHeads, ff, withRewardHead, seed, &raw
            );
            return st == 0u
                ? SynopResult<ActionConditionedDynamics>.Ok(new ActionConditionedDynamics(raw))
                : SynopResult<ActionConditionedDynamics>.FromLastError(st);
        }

        public unsafe SynopResult<ActionDynamicsStepOutput> StepDynamics(Tensor latent, Tensor action)
        {
            if (latent == null) return SynopResult<ActionDynamicsStepOutput>.Err(SynopStatus.ErrNullPointer, "latent is null");
            if (action == null) return SynopResult<ActionDynamicsStepOutput>.Err(SynopStatus.ErrNullPointer, "action is null");
            IntPtr nextZ = IntPtr.Zero;
            IntPtr rew = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_action_dynamics_step(
                RawHandle, latent.RawHandle, action.RawHandle, &nextZ, &rew
            );
            if (st != 0u) return SynopResult<ActionDynamicsStepOutput>.FromLastError(st);
            return SynopResult<ActionDynamicsStepOutput>.Ok(
                new ActionDynamicsStepOutput(new Tensor(nextZ), rew != IntPtr.Zero ? new Tensor(rew) : null)
            );
        }
    }

    public sealed class ContinuousActionHead : NativeNnHandle
    {
        internal ContinuousActionHead(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_action_head_free(handle);

        public static unsafe SynopResult<ContinuousActionHead> Create(
            nuint dCond,
            nuint dHidden,
            nuint horizon,
            nuint actionDim,
            ActionHeadMode mode = ActionHeadMode.DirectRegression,
            float limit = 1.0f,
            float? maxDelta = null,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_action_head_new(
                dCond,
                dHidden,
                horizon,
                actionDim,
                (uint)mode,
                limit,
                maxDelta ?? 0.0f,
                maxDelta.HasValue,
                seed,
                &raw
            );
            return st == 0u
                ? SynopResult<ContinuousActionHead>.Ok(new ContinuousActionHead(raw))
                : SynopResult<ContinuousActionHead>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Forward(Tensor cond)
        {
            if (cond == null) return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "cond is null");
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_action_head_forward(RawHandle, cond.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class TensorDataset : NativeNnHandle
    {
        internal TensorDataset(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_tensor_dataset_free(handle);

        public static unsafe SynopResult<TensorDataset> Create(
            ReadOnlySpan<float> features,
            ReadOnlySpan<float> targets,
            nuint featDim,
            nuint tgtDim)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (float* fp = features)
            fixed (float* tp = targets)
            {
                uint st = NativeMethodsNn.synop_nn_tensor_dataset_new(
                    features.IsEmpty ? null : fp,
                    (nuint)features.Length,
                    targets.IsEmpty ? null : tp,
                    (nuint)targets.Length,
                    featDim,
                    tgtDim,
                    &raw
                );
                return st == 0u ? SynopResult<TensorDataset>.Ok(new TensorDataset(raw)) : SynopResult<TensorDataset>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_tensor_dataset_len(RawHandle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<DatasetSample> Get(nuint index, nuint featDim, nuint tgtDim)
        {
            float[] features = new float[checked((int)featDim)];
            float[] targets = new float[checked((int)tgtDim)];
            nuint fLen = 0;
            nuint tLen = 0;
            fixed (float* fp = features)
            fixed (float* tp = targets)
            {
                uint st = NativeMethodsNn.synop_nn_tensor_dataset_get(
                    RawHandle,
                    index,
                    features.Length == 0 ? null : fp,
                    (nuint)features.Length,
                    &fLen,
                    targets.Length == 0 ? null : tp,
                    (nuint)targets.Length,
                    &tLen
                );
                if (st != 0u) return SynopResult<DatasetSample>.FromLastError(st);
            }
            int fn = checked((int)fLen);
            int tn = checked((int)tLen);
            if (fn != features.Length) Array.Resize(ref features, fn);
            if (tn != targets.Length) Array.Resize(ref targets, tn);
            return SynopResult<DatasetSample>.Ok(new DatasetSample(features, targets));
        }
    }

    public sealed class DataLoader : NativeNnHandle
    {
        internal DataLoader(IntPtr rawHandle) : base(rawHandle) { }

        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_data_loader_free(handle);

        public static unsafe SynopResult<DataLoader> Create(
            TensorDataset dataset,
            nuint batchSize,
            SamplerKind sampler = SamplerKind.Sequential,
            ulong seed = 42UL,
            ReadOnlySpan<double> weights = default,
            nuint numSamples = 0,
            bool dropLast = false,
            nuint prefetchFactor = 2)
        {
            if (dataset == null) return SynopResult<DataLoader>.Err(SynopStatus.ErrNullPointer, "dataset is null");
            IntPtr raw = IntPtr.Zero;
            fixed (double* wp = weights)
            {
                uint st = NativeMethodsNn.synop_nn_data_loader_new(
                    dataset.RawHandle,
                    batchSize,
                    (uint)sampler,
                    seed,
                    weights.IsEmpty ? null : wp,
                    (nuint)weights.Length,
                    numSamples,
                    dropLast,
                    prefetchFactor,
                    &raw
                );
                return st == 0u ? SynopResult<DataLoader>.Ok(new DataLoader(raw)) : SynopResult<DataLoader>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> CountBatches(nuint epoch = 0, nuint startBatchIdx = 0)
        {
            nuint n = 0;
            uint st = NativeMethodsNn.synop_nn_data_loader_count_batches(RawHandle, epoch, startBatchIdx, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<DataLoaderBatch> CollectBatch(
            nuint epoch,
            nuint batchIdx,
            nuint featCap,
            nuint tgtCap)
        {
            float[] features = new float[checked((int)featCap)];
            float[] targets = new float[checked((int)tgtCap)];
            nuint batchSize = 0;
            nuint fLen = 0;
            nuint tLen = 0;
            fixed (float* fp = features)
            fixed (float* tp = targets)
            {
                uint st = NativeMethodsNn.synop_nn_data_loader_collect_batch(
                    RawHandle,
                    epoch,
                    batchIdx,
                    &batchSize,
                    features.Length == 0 ? null : fp,
                    (nuint)features.Length,
                    &fLen,
                    targets.Length == 0 ? null : tp,
                    (nuint)targets.Length,
                    &tLen
                );
                if (st != 0u) return SynopResult<DataLoaderBatch>.FromLastError(st);
            }
            int fn = checked((int)fLen);
            int tn = checked((int)tLen);
            if (fn != features.Length) Array.Resize(ref features, fn);
            if (tn != targets.Length) Array.Resize(ref targets, tn);
            return SynopResult<DataLoaderBatch>.Ok(new DataLoaderBatch(batchSize, features, targets));
        }
    }

    // ============================================================================
    // 12. Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
    // ============================================================================

    public sealed class SwinWindowAttention : NativeNnHandle
    {
        private SwinWindowAttention(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_swin_window_attn_free(handle);
        public static unsafe SynopResult<SwinWindowAttention> Create(
            nuint dModel, nuint nHeads, nuint windowSize, nuint shiftSize = 0, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_swin_window_attn_new(dModel, nHeads, windowSize, shiftSize, seed, &raw);
            return st == 0u ? SynopResult<SwinWindowAttention>.Ok(new SwinWindowAttention(raw))
                            : SynopResult<SwinWindowAttention>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_swin_window_attn_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class AxialAttention : NativeNnHandle
    {
        private AxialAttention(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_axial_attn_free(handle);
        public static unsafe SynopResult<AxialAttention> Create(
            nuint dModel, nuint nHeads, bool includeTimeAxis = false, bool causalTime = false, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_axial_attn_new(dModel, nHeads, includeTimeAxis, causalTime, seed, &raw);
            return st == 0u ? SynopResult<AxialAttention>.Ok(new AxialAttention(raw))
                            : SynopResult<AxialAttention>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward2d(Tensor x)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_axial_attn_forward_2d(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward3d(Tensor x)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_axial_attn_forward_3d(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class MMDiTBlock : NativeNnHandle
    {
        private MMDiTBlock(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_mmdit_block_free(handle);
        public static unsafe SynopResult<MMDiTBlock> Create(
            nuint dModel, nuint dCond, nuint nHeads, nuint dFf, bool qkNorm = true, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_mmdit_block_new(dModel, dCond, nHeads, dFf, qkNorm, seed, &raw);
            return st == 0u ? SynopResult<MMDiTBlock>.Ok(new MMDiTBlock(raw))
                            : SynopResult<MMDiTBlock>.FromLastError(st);
        }
        public unsafe SynopResult<(Tensor StreamA, Tensor StreamB)> Forward(Tensor streamA, Tensor streamB, Tensor cond)
        {
            IntPtr oa = IntPtr.Zero, ob = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_mmdit_block_forward(
                RawHandle, streamA.RawHandle, streamB.RawHandle, cond.RawHandle, &oa, &ob);
            return st == 0u
                ? SynopResult<(Tensor, Tensor)>.Ok((new Tensor(oa), new Tensor(ob)))
                : SynopResult<(Tensor, Tensor)>.FromLastError(st);
        }
    }

    public sealed class AudioVisualSyncBlock : NativeNnHandle
    {
        private AudioVisualSyncBlock(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_audiovisual_sync_free(handle);
        public static unsafe SynopResult<AudioVisualSyncBlock> Create(
            nuint dModel, nuint nHeads, float temporalSigma = 0.25f, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_audiovisual_sync_new(dModel, nHeads, temporalSigma, seed, &raw);
            return st == 0u ? SynopResult<AudioVisualSyncBlock>.Ok(new AudioVisualSyncBlock(raw))
                            : SynopResult<AudioVisualSyncBlock>.FromLastError(st);
        }
        public unsafe SynopResult<(Tensor Video, Tensor Audio)> Forward(Tensor video, Tensor audio)
        {
            IntPtr ov = IntPtr.Zero, oa = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_audiovisual_sync_forward(
                RawHandle, video.RawHandle, audio.RawHandle, &ov, &oa);
            return st == 0u
                ? SynopResult<(Tensor, Tensor)>.Ok((new Tensor(ov), new Tensor(oa)))
                : SynopResult<(Tensor, Tensor)>.FromLastError(st);
        }
    }

    public sealed class CausalConv3d : NativeNnHandle
    {
        private CausalConv3d(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_causal_conv3d_free(handle);
        public static unsafe SynopResult<CausalConv3d> Create(
            nuint inChannels, nuint outChannels, nuint kt, nuint kh, nuint kw,
            nuint stT = 1, nuint stH = 1, nuint stW = 1, nuint padH = 0, nuint padW = 0,
            bool withBias = true, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_causal_conv3d_new(
                inChannels, outChannels, kt, kh, kw, stT, stH, stW, padH, padW, withBias, seed, &raw);
            return st == 0u ? SynopResult<CausalConv3d>.Ok(new CausalConv3d(raw))
                            : SynopResult<CausalConv3d>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_causal_conv3d_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class ConvTranspose1d : NativeNnHandle
    {
        private ConvTranspose1d(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_conv_transpose1d_free(handle);
        public static unsafe SynopResult<ConvTranspose1d> Create(
            nuint inChannels, nuint outChannels, nuint kernelSize, nuint stride = 1,
            nuint padding = 0, nuint outputPadding = 0, bool withBias = true, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_conv_transpose1d_new(
                inChannels, outChannels, kernelSize, stride, padding, outputPadding, withBias, seed, &raw);
            return st == 0u ? SynopResult<ConvTranspose1d>.Ok(new ConvTranspose1d(raw))
                            : SynopResult<ConvTranspose1d>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_conv_transpose1d_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class SnakeActivation : NativeNnHandle
    {
        private SnakeActivation(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_snake_activation_free(handle);
        public static unsafe SynopResult<SnakeActivation> Create(nuint channels)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_snake_activation_new(channels, &raw);
            return st == 0u ? SynopResult<SnakeActivation>.Ok(new SnakeActivation(raw))
                            : SynopResult<SnakeActivation>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor x)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_snake_activation_forward(RawHandle, x.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class TriangleAttention : NativeNnHandle
    {
        private TriangleAttention(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_triangle_attn_free(handle);
        public static unsafe SynopResult<TriangleAttention> Create(
            nuint cZ, nuint cHidden, nuint nHeads, bool endingNode = false, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_triangle_attn_new(cZ, cHidden, nHeads, endingNode, seed, &raw);
            return st == 0u ? SynopResult<TriangleAttention>.Ok(new TriangleAttention(raw))
                            : SynopResult<TriangleAttention>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor z)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_triangle_attn_forward(RawHandle, z.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class TriangleMultiplicativeUpdate : NativeNnHandle
    {
        private TriangleMultiplicativeUpdate(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_triangle_mult_free(handle);
        public static unsafe SynopResult<TriangleMultiplicativeUpdate> Create(
            nuint cZ, nuint cHidden, bool incoming = false, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_triangle_mult_new(cZ, cHidden, incoming, seed, &raw);
            return st == 0u ? SynopResult<TriangleMultiplicativeUpdate>.Ok(new TriangleMultiplicativeUpdate(raw))
                            : SynopResult<TriangleMultiplicativeUpdate>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor z)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_triangle_mult_forward(RawHandle, z.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }

    public sealed class InvariantPointAttention : NativeNnHandle
    {
        private InvariantPointAttention(IntPtr raw) : base(raw) { }
        internal override void FreeHandle(IntPtr handle) => NativeMethodsNn.synop_nn_ipa_free(handle);
        public static unsafe SynopResult<InvariantPointAttention> Create(
            nuint cS, nuint cZ, nuint cHidden, nuint nHeads,
            nuint nQkPoints = 4, nuint nVPoints = 4, ulong seed = 42)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_ipa_new(cS, cZ, cHidden, nHeads, nQkPoints, nVPoints, seed, &raw);
            return st == 0u ? SynopResult<InvariantPointAttention>.Ok(new InvariantPointAttention(raw))
                            : SynopResult<InvariantPointAttention>.FromLastError(st);
        }
        public unsafe SynopResult<Tensor> Forward(Tensor s, Tensor z, Tensor quats, Tensor trans)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsNn.synop_nn_ipa_forward(
                RawHandle, s.RawHandle, z.RawHandle, quats.RawHandle, trans.RawHandle, &raw);
            return st == 0u ? SynopResult<Tensor>.Ok(new Tensor(raw)) : SynopResult<Tensor>.FromLastError(st);
        }
    }
}
