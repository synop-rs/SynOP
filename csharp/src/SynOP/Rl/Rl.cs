using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Rl
{
    // ========================================================================
    // Strongly-Typed Enums Mirroring `synop_c_rl.h` Fixed-Width Tags
    // ========================================================================

    /// <summary>Matches `SYNOP_RL_KL_*` constants in `synop_c_rl.h`.</summary>
    public enum KlKind : uint
    {
        K1 = 0u,
        K2 = 1u,
        K3 = 2u,
    }

    /// <summary>Matches `SYNOP_RL_DPO_*` constants in `synop_c_rl.h`.</summary>
    public enum DpoKind : uint
    {
        Sigmoid = 0u,
        Ipo = 1u,
        Cdpo = 2u,
        SimPo = 3u,
    }

    /// <summary>Matches `SYNOP_RL_OPD_*` constants in `synop_c_rl.h` (including `SkewKl = 3u`).</summary>
    public enum OpdMode : uint
    {
        ReverseKl = 0u,
        ForwardKl = 1u,
        JensenShannon = 2u,
        SkewKl = 3u,
    }

    /// <summary>Matches `SYNOP_RL_GRPO_ADV_*` constants in `synop_c_rl.h`.</summary>
    public enum GrpoAdvantageKind : uint
    {
        StandardGrpo = 0u,
        DrGrpo = 1u,
        Rloo = 2u,
    }

    /// <summary>Matches `SYNOP_RL_PREF_ALGO_*` constants in `synop_c_rl.h`.</summary>
    public enum PreferenceAlgorithm : uint
    {
        DpoSigmoid = 0u,
        DpoIpo = 1u,
        DpoCdpo = 2u,
        DpoSimPo = 3u,
        Orpo = 4u,
        Kto = 5u,
    }

    /// <summary>Matches `SYNOP_RL_SCORING_*` constants in `synop_c_rl.h`.</summary>
    public enum ProperScoringRule : uint
    {
        Log = 0u,
        Brier = 1u,
        Spherical = 2u,
        Hybrid = 3u,
    }

    /// <summary>Matches `SYNOP_DISTILL_MODE_*` constants in `synop_c_rl.h`.</summary>
    public enum DepthDistillationMode : uint
    {
        Ladder = 0u,
        TopTeacher = 1u,
    }

    /// <summary>Matches `SYNOP_DISTILL_DIV_*` constants in `synop_c_rl.h`.</summary>
    public enum DepthDistillationDivergence : uint
    {
        ForwardKl = 0u,
        ReverseKl = 1u,
        JensenShannon = 2u,
        SkewKl = 3u,
    }

    // ========================================================================
    // Managed Value Structs Mirroring All 17 `synop_c_rl.h` POD Structs
    // ========================================================================

    /// <summary>Managed snapshot mirroring `SynopRlPolicyLossSummary` (48B C99 POD).</summary>
    public readonly struct PolicyLossSummary
    {
        public readonly double TotalLoss;
        public readonly double PolicyLoss;
        public readonly double KlLoss;
        public readonly double EntropyBonus;
        public readonly double ClipFraction;
        public readonly double ApproxKl;

        internal PolicyLossSummary(SynopRlPolicyLossSummaryNative raw)
        {
            TotalLoss = raw.TotalLoss;
            PolicyLoss = raw.PolicyLoss;
            KlLoss = raw.KlLoss;
            EntropyBonus = raw.EntropyBonus;
            ClipFraction = raw.ClipFraction;
            ApproxKl = raw.ApproxKl;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopRlPreferenceLossSummary` (40B C99 POD).</summary>
    public readonly struct PreferenceLossSummary
    {
        public readonly double Loss;
        public readonly double ChosenRewardMean;
        public readonly double RejectedRewardMean;
        public readonly double MarginMean;
        public readonly double Accuracy;

        internal PreferenceLossSummary(SynopRlPreferenceLossSummaryNative raw)
        {
            Loss = raw.Loss;
            ChosenRewardMean = raw.ChosenRewardMean;
            RejectedRewardMean = raw.RejectedRewardMean;
            MarginMean = raw.MarginMean;
            Accuracy = raw.Accuracy;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopRlOpdLossSummary` (16B C99 POD).</summary>
    public readonly struct OpdLossSummary
    {
        public readonly double Loss;
        public readonly double MeanLogRatio;

        internal OpdLossSummary(SynopRlOpdLossSummaryNative raw)
        {
            Loss = raw.Loss;
            MeanLogRatio = raw.MeanLogRatio;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopRlDiffusionDpoSummary` (16B C99 POD).</summary>
    public readonly struct DiffusionDpoSummary
    {
        public readonly double Loss;
        public readonly double ImplicitMargin;

        internal DiffusionDpoSummary(SynopRlDiffusionDpoSummaryNative raw)
        {
            Loss = raw.Loss;
            ImplicitMargin = raw.ImplicitMargin;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopRlSacAlphaSummary` (16B C99 POD).</summary>
    public readonly struct SacAlphaSummary
    {
        public readonly double Loss;
        public readonly double GradLogAlpha;

        internal SacAlphaSummary(SynopRlSacAlphaSummaryNative raw)
        {
            Loss = raw.Loss;
            GradLogAlpha = raw.GradLogAlpha;
        }
    }

    /// <summary>Managed alignment span mirroring `SynopRlAlignmentSpan` (32B C99 POD).</summary>
    public readonly struct AlignmentSpan
    {
        public readonly ulong TextStart;
        public readonly ulong TextEnd;
        public readonly ulong AudioFrameStart;
        public readonly ulong AudioFrameEnd;

        public AlignmentSpan(ulong textStart, ulong textEnd, ulong audioFrameStart, ulong audioFrameEnd)
        {
            TextStart = textStart;
            TextEnd = textEnd;
            AudioFrameStart = audioFrameStart;
            AudioFrameEnd = audioFrameEnd;
        }

        internal SynopRlAlignmentSpanNative ToNative()
        {
            return new SynopRlAlignmentSpanNative
            {
                TextStart = TextStart,
                TextEnd = TextEnd,
                AudioFrameStart = AudioFrameStart,
                AudioFrameEnd = AudioFrameEnd,
            };
        }
    }

    /// <summary>Managed replay transition metadata mirroring `SynopRlReplayTransitionInfo` (40B C99 POD).</summary>
    public readonly struct ReplayTransitionInfo
    {
        public readonly ulong Index;
        public readonly float Weight;
        public readonly float Reward;
        public readonly float LogProb;
        public readonly float Value;
        public readonly uint ObsLen;
        public readonly uint ActionLen;
        public readonly uint NextObsLen;
        public readonly bool Terminated;
        public readonly bool Truncated;
        public readonly bool Done;

        internal ReplayTransitionInfo(SynopRlReplayTransitionInfoNative raw)
        {
            Index = raw.Index;
            Weight = raw.Weight;
            Reward = raw.Reward;
            LogProb = raw.LogProb;
            Value = raw.Value;
            ObsLen = raw.ObsLen;
            ActionLen = raw.ActionLen;
            NextObsLen = raw.NextObsLen;
            Terminated = raw.Terminated != 0;
            Truncated = raw.Truncated != 0;
            Done = raw.Done != 0;
        }
    }

    /// <summary>Managed runtime catalog mirroring `SynopRlCatalog` (32B C99 POD).</summary>
    public readonly struct RlCatalog
    {
        public readonly uint RlPubUseSymbolCount;
        public readonly uint LossKernelCount;
        public readonly uint AdvantageEstimatorCount;
        public readonly uint TrainerFamilyCount;
        public readonly uint ReplayBufferCount;
        public readonly uint AdapterCount;
        public readonly uint KlEstimatorCount;
        public readonly uint OpdDivergenceCount;

        internal RlCatalog(SynopRlCatalogNative raw)
        {
            RlPubUseSymbolCount = raw.RlPubUseSymbolCount;
            LossKernelCount = raw.LossKernelCount;
            AdvantageEstimatorCount = raw.AdvantageEstimatorCount;
            TrainerFamilyCount = raw.TrainerFamilyCount;
            ReplayBufferCount = raw.ReplayBufferCount;
            AdapterCount = raw.AdapterCount;
            KlEstimatorCount = raw.KlEstimatorCount;
            OpdDivergenceCount = raw.OpdDivergenceCount;
        }
    }

    /// <summary>Managed weight-sync receipt mirroring `SynopRlWeightSyncReceipt` (48B C99 POD).</summary>
    public readonly struct WeightSyncReceipt
    {
        public readonly ulong Generation;
        public readonly ulong SyncedTensors;
        public readonly string BackendTag;

        internal static unsafe WeightSyncReceipt FromNative(SynopRlWeightSyncReceiptNative raw)
        {
            return new WeightSyncReceipt(
                raw.Generation,
                raw.SyncedTensors,
                NativeMethodsFoundation.DecodeFixedUtf8(raw.BackendTag, 32));
        }

        private WeightSyncReceipt(ulong generation, ulong syncedTensors, string backendTag)
        {
            Generation = generation;
            SyncedTensors = syncedTensors;
            BackendTag = backendTag;
        }
    }

    /// <summary>Managed step metadata mirroring `SynopRlEnvStepInfo` (16B C99 POD).</summary>
    public readonly struct EnvStepInfo
    {
        public readonly float Reward;
        public readonly uint ObsLen;
        public readonly bool Terminated;
        public readonly bool Truncated;
        public readonly bool Done;
        public readonly bool EpisodeDone;

        internal EnvStepInfo(SynopRlEnvStepInfoNative raw)
        {
            Reward = raw.Reward;
            ObsLen = raw.ObsLen;
            Terminated = raw.Terminated != 0;
            Truncated = raw.Truncated != 0;
            Done = raw.Done != 0;
            EpisodeDone = raw.EpisodeDone != 0;
        }
    }

    /// <summary>Managed RL trainer step summary mirroring `SynopRlStepSummary` (64B C99 POD).</summary>
    public readonly struct RlStepSummary
    {
        public readonly ulong Step;
        public readonly double Loss;
        public readonly double GradNorm;
        public readonly ulong WeightGeneration;
        public readonly double Aux0;
        public readonly double Aux1;
        public readonly double Aux2;
        public readonly double Aux3;
        public readonly double[] AuxMetrics;

        internal static unsafe RlStepSummary FromNative(SynopRlStepSummaryNative raw)
        {
            double a0 = raw.AuxMetrics[0];
            double a1 = raw.AuxMetrics[1];
            double a2 = raw.AuxMetrics[2];
            double a3 = raw.AuxMetrics[3];
            return new RlStepSummary(
                raw.Step,
                raw.Loss,
                raw.GradNorm,
                raw.WeightGeneration,
                a0,
                a1,
                a2,
                a3,
                new double[] { a0, a1, a2, a3 });
        }

        private RlStepSummary(
            ulong step,
            double loss,
            double gradNorm,
            ulong weightGeneration,
            double aux0,
            double aux1,
            double aux2,
            double aux3,
            double[] auxMetrics)
        {
            Step = step;
            Loss = loss;
            GradNorm = gradNorm;
            WeightGeneration = weightGeneration;
            Aux0 = aux0;
            Aux1 = aux1;
            Aux2 = aux2;
            Aux3 = aux3;
            AuxMetrics = auxMetrics;
        }
    }

    /// <summary>Managed GRPO trainer configuration mirroring `SynopRlGrpoConfig` (72B C99 POD).</summary>
    public readonly struct GrpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double ClipLow;
        public readonly double ClipHigh;
        public readonly double KlBeta;
        public readonly uint GroupSize;
        public readonly uint PpoEpochs;
        public readonly KlKind KlKind;
        public readonly GrpoAdvantageKind AdvantageKind;
        public readonly uint MaxResponseLen;
        public readonly uint WeightSyncEvery;
        public readonly bool UseCachedRef;

        public GrpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04,
            uint groupSize = 4u,
            uint ppoEpochs = 1u,
            KlKind klKind = KlKind.K3,
            GrpoAdvantageKind advantageKind = GrpoAdvantageKind.StandardGrpo,
            uint maxResponseLen = 256u,
            uint weightSyncEvery = 1u,
            bool useCachedRef = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            ClipLow = clipLow;
            ClipHigh = clipHigh;
            KlBeta = klBeta;
            GroupSize = groupSize;
            PpoEpochs = ppoEpochs;
            KlKind = klKind;
            AdvantageKind = advantageKind;
            MaxResponseLen = maxResponseLen;
            WeightSyncEvery = weightSyncEvery;
            UseCachedRef = useCachedRef;
        }

        public static GrpoConfig Default => new GrpoConfig(learningRate: 1e-4);

        internal SynopRlGrpoConfigNative ToNative()
        {
            SynopRlGrpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.ClipLow = ClipLow;
            raw.ClipHigh = ClipHigh;
            raw.KlBeta = KlBeta;
            raw.GroupSize = GroupSize;
            raw.PpoEpochs = PpoEpochs;
            raw.KlKind = (uint)KlKind;
            raw.AdvantageKind = (uint)AdvantageKind;
            raw.MaxResponseLen = MaxResponseLen;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed PPO trainer configuration mirroring `SynopRlPpoConfig` (88B C99 POD).</summary>
    public readonly struct PpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Gamma;
        public readonly double GaeLambda;
        public readonly double ClipRange;
        public readonly double VfCoef;
        public readonly double EntropyCoef;
        public readonly double KlCoef;
        public readonly uint PpoEpochs;
        public readonly KlKind KlKind;
        public readonly uint MaxResponseLen;
        public readonly uint WeightSyncEvery;
        public readonly bool UseCachedRef;

        public PpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double gamma = 1.0,
            double gaeLambda = 0.95,
            double clipRange = 0.2,
            double vfCoef = 0.5,
            double entropyCoef = 0.01,
            double klCoef = 0.05,
            uint ppoEpochs = 2u,
            KlKind klKind = KlKind.K3,
            uint maxResponseLen = 256u,
            uint weightSyncEvery = 1u,
            bool useCachedRef = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Gamma = gamma;
            GaeLambda = gaeLambda;
            ClipRange = clipRange;
            VfCoef = vfCoef;
            EntropyCoef = entropyCoef;
            KlCoef = klCoef;
            PpoEpochs = ppoEpochs;
            KlKind = klKind;
            MaxResponseLen = maxResponseLen;
            WeightSyncEvery = weightSyncEvery;
            UseCachedRef = useCachedRef;
        }

        public static PpoConfig Default => new PpoConfig(learningRate: 1e-4);

        internal SynopRlPpoConfigNative ToNative()
        {
            SynopRlPpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.Gamma = Gamma;
            raw.GaeLambda = GaeLambda;
            raw.ClipRange = ClipRange;
            raw.VfCoef = VfCoef;
            raw.EntropyCoef = EntropyCoef;
            raw.KlCoef = KlCoef;
            raw.PpoEpochs = PpoEpochs;
            raw.KlKind = (uint)KlKind;
            raw.MaxResponseLen = MaxResponseLen;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed DPO/ORPO/KTO trainer configuration mirroring `SynopRlDpoConfig` (72B C99 POD).</summary>
    public readonly struct DpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Beta;
        public readonly double LabelSmoothing;
        public readonly double SimpoGamma;
        public readonly double OrpoLambda;
        public readonly double KtoDesirableW;
        public readonly double KtoUndesirableW;
        public readonly PreferenceAlgorithm Algorithm;
        public readonly bool LengthNormalize;
        public readonly bool UseCachedRef;

        public DpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double beta = 0.1,
            double labelSmoothing = 0.0,
            double simpoGamma = 0.5,
            double orpoLambda = 0.1,
            double ktoDesirableW = 1.0,
            double ktoUndesirableW = 1.0,
            PreferenceAlgorithm algorithm = PreferenceAlgorithm.DpoSigmoid,
            bool lengthNormalize = false,
            bool useCachedRef = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Beta = beta;
            LabelSmoothing = labelSmoothing;
            SimpoGamma = simpoGamma;
            OrpoLambda = orpoLambda;
            KtoDesirableW = ktoDesirableW;
            KtoUndesirableW = ktoUndesirableW;
            Algorithm = algorithm;
            LengthNormalize = lengthNormalize;
            UseCachedRef = useCachedRef;
        }

        public static DpoConfig Default => new DpoConfig(learningRate: 1e-4);

        internal SynopRlDpoConfigNative ToNative()
        {
            SynopRlDpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.Beta = Beta;
            raw.LabelSmoothing = LabelSmoothing;
            raw.SimpoGamma = SimpoGamma;
            raw.OrpoLambda = OrpoLambda;
            raw.KtoDesirableW = KtoDesirableW;
            raw.KtoUndesirableW = KtoUndesirableW;
            raw.Algorithm = (uint)Algorithm;
            raw.LengthNormalize = LengthNormalize ? (byte)1 : (byte)0;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed SFT trainer configuration mirroring `SynopRlSftConfig` (24B C99 POD).</summary>
    public readonly struct SftConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly bool CompletionOnly;

        public SftConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            bool completionOnly = true)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            CompletionOnly = completionOnly;
        }

        public static SftConfig Default => new SftConfig(learningRate: 1e-4);

        internal SynopRlSftConfigNative ToNative()
        {
            SynopRlSftConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.CompletionOnly = CompletionOnly ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed OPD/GKD trainer configuration mirroring `SynopRlOpdConfig` (72B C99 POD).</summary>
    public readonly struct OpdConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double DistillWeight;
        public readonly double RlWeight;
        public readonly double ClipRange;
        public readonly double JsdBeta;
        public readonly double SkewAlpha;
        public readonly uint GroupSize;
        public readonly OpdMode OpdKind;
        public readonly uint MaxResponseLen;
        public readonly uint WeightSyncEvery;

        public OpdConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double distillWeight = 1.0,
            double rlWeight = 0.0,
            double clipRange = 0.2,
            double jsdBeta = 0.5,
            double skewAlpha = 0.1,
            uint groupSize = 2u,
            OpdMode opdKind = OpdMode.ReverseKl,
            uint maxResponseLen = 256u,
            uint weightSyncEvery = 1u)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            DistillWeight = distillWeight;
            RlWeight = rlWeight;
            ClipRange = clipRange;
            JsdBeta = jsdBeta;
            SkewAlpha = skewAlpha;
            GroupSize = groupSize;
            OpdKind = opdKind;
            MaxResponseLen = maxResponseLen;
            WeightSyncEvery = weightSyncEvery;
        }

        public static OpdConfig Default => new OpdConfig(learningRate: 1e-4);

        internal SynopRlOpdConfigNative ToNative()
        {
            return new SynopRlOpdConfigNative
            {
                LearningRate = LearningRate,
                MaxGradNorm = MaxGradNorm,
                DistillWeight = DistillWeight,
                RlWeight = RlWeight,
                ClipRange = ClipRange,
                JsdBeta = JsdBeta,
                SkewAlpha = SkewAlpha,
                GroupSize = GroupSize,
                OpdKind = (uint)OpdKind,
                MaxResponseLen = MaxResponseLen,
                WeightSyncEvery = WeightSyncEvery,
            };
        }
    }

    /// <summary>Managed Bradley-Terry reward trainer configuration mirroring `SynopRlRewardConfig` (24B C99 POD).</summary>
    public readonly struct RewardConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Margin;

        public RewardConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double margin = 0.0)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Margin = margin;
        }

        public static RewardConfig Default => new RewardConfig(learningRate: 1e-4);

        internal SynopRlRewardConfigNative ToNative()
        {
            return new SynopRlRewardConfigNative
            {
                LearningRate = LearningRate,
                MaxGradNorm = MaxGradNorm,
                Margin = Margin,
            };
        }
    }

    // ========================================================================
    // Composite Result & Batch Input Value Types
    // ========================================================================

    public readonly struct GaeResult
    {
        public readonly float[] Advantages;
        public readonly float[] Returns;

        public GaeResult(float[] advantages, float[] returns)
        {
            Advantages = advantages;
            Returns = returns;
        }
    }

    public readonly struct PolicyLossResult
    {
        public readonly PolicyLossSummary Summary;
        public readonly float[] LogProbGrads;

        public PolicyLossResult(PolicyLossSummary summary, float[] logProbGrads)
        {
            Summary = summary;
            LogProbGrads = logProbGrads;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopRlCalibratedLossResult` (80B C99 POD).</summary>
    public readonly struct CalibratedLossSummary
    {
        public readonly double TotalLoss;
        public readonly double ScoringLoss;
        public readonly double Nll;
        public readonly double Brier;
        public readonly double Spherical;
        public readonly double MarginLoss;
        public readonly double KlAnchor;
        public readonly double Confidence;
        public readonly ulong PredictedClass;
        public readonly bool IsCorrect;

        internal CalibratedLossSummary(SynopRlCalibratedLossResult raw)
        {
            TotalLoss = raw.TotalLoss;
            ScoringLoss = raw.ScoringLoss;
            Nll = raw.Nll;
            Brier = raw.Brier;
            Spherical = raw.Spherical;
            MarginLoss = raw.MarginLoss;
            KlAnchor = raw.KlAnchor;
            Confidence = raw.Confidence;
            PredictedClass = raw.PredictedClass;
            IsCorrect = raw.IsCorrect != 0;
        }
    }

    /// <summary>Result returned by `RlOps.CalibratedDecisionLoss()`.</summary>
    public readonly struct CalibratedDecisionLossOutput
    {
        public readonly CalibratedLossSummary Summary;
        public readonly double[] Probabilities;
        public readonly double[] LogitGrads;

        public CalibratedDecisionLossOutput(
            CalibratedLossSummary summary,
            double[] probabilities,
            double[] logitGrads)
        {
            Summary = summary;
            Probabilities = probabilities;
            LogitGrads = logitGrads;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopDepthDistillationResult` (56B C99 POD).</summary>
    public readonly struct DepthDistillationSummary
    {
        public readonly double KlLoss;
        public readonly double CeLoss;
        public readonly double AnchorKlLoss;
        public readonly double TotalLoss;
        public readonly double SelfSpecAcceptProb;
        public readonly uint StudentDepth;
        public readonly uint TeacherDepth;
        public readonly bool TeacherStudentTop1Match;

        internal DepthDistillationSummary(SynopDepthDistillationResult raw)
        {
            KlLoss = raw.KlLoss;
            CeLoss = raw.CeLoss;
            AnchorKlLoss = raw.AnchorKlLoss;
            TotalLoss = raw.TotalLoss;
            SelfSpecAcceptProb = raw.SelfSpecAcceptProb;
            StudentDepth = raw.StudentDepth;
            TeacherDepth = raw.TeacherDepth;
            TeacherStudentTop1Match = raw.TeacherStudentTop1Match != 0;
        }
    }

    /// <summary>Result returned by `RlOps.DistillDepthStep()`.</summary>
    public readonly struct DepthDistillationOutput
    {
        public readonly DepthDistillationSummary Summary;
        public readonly double[] StudentLogitGrads;

        public DepthDistillationOutput(
            DepthDistillationSummary summary,
            double[] studentLogitGrads)
        {
            Summary = summary;
            StudentLogitGrads = studentLogitGrads;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopMeanFlowResult` (64B C99 POD).</summary>
    public readonly struct MeanFlowResult
    {
        public readonly double R;
        public readonly double T;
        public readonly double IntervalSpan;
        public readonly double AdaptiveWeight;
        public readonly double MseLoss;
        public readonly double Loss;
        public readonly double EffectivePotentialLoss;
        public readonly double OneStepNfeResidual;

        internal MeanFlowResult(SynopMeanFlowResult raw)
        {
            R = raw.R;
            T = raw.T;
            IntervalSpan = raw.IntervalSpan;
            AdaptiveWeight = raw.AdaptiveWeight;
            MseLoss = raw.MseLoss;
            Loss = raw.Loss;
            EffectivePotentialLoss = raw.EffectivePotentialLoss;
            OneStepNfeResidual = raw.OneStepNfeResidual;
        }
    }

    /// <summary>Result returned by `RlOps.MeanFlowStep()`.</summary>
    public readonly struct MeanFlowStepOutput
    {
        public readonly MeanFlowResult Result;
        public readonly double[] UTarget;
        public readonly double[] DUPred;

        public MeanFlowStepOutput(MeanFlowResult result, double[] uTarget, double[] dUPred)
        {
            Result = result;
            UTarget = uTarget;
            DUPred = dUPred;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopShortcutScfmResult` (48B C99 POD).</summary>
    public readonly struct ShortcutScfmResult
    {
        public readonly double T;
        public readonly double StepSizeD;
        public readonly double ScLoss;
        public readonly double FmLoss;
        public readonly double CumulativeLoss;
        public readonly double TotalLoss;

        internal ShortcutScfmResult(SynopShortcutScfmResult raw)
        {
            T = raw.T;
            StepSizeD = raw.StepSizeD;
            ScLoss = raw.ScLoss;
            FmLoss = raw.FmLoss;
            CumulativeLoss = raw.CumulativeLoss;
            TotalLoss = raw.TotalLoss;
        }
    }

    /// <summary>Result returned by `RlOps.ShortcutScfmStep()`.</summary>
    public readonly struct ShortcutScfmStepOutput
    {
        public readonly ShortcutScfmResult Result;
        public readonly double[] STarget;
        public readonly double[] DS2d;
        public readonly double[] DSBase;

        public ShortcutScfmStepOutput(
            ShortcutScfmResult result,
            double[] sTarget,
            double[] dS2d,
            double[] dSBase)
        {
            Result = result;
            STarget = sTarget;
            DS2d = dS2d;
            DSBase = dSBase;
        }
    }

    /// <summary>Managed config mirroring `SynopGrpoGuardConfig` (40B C99 POD).</summary>
    public readonly struct GrpoGuardConfig
    {
        public readonly double TargetStd;
        public readonly double VarianceEps;
        public readonly double EpsLow;
        public readonly double EpsHigh;
        public readonly bool CenterLogRatios;
        public readonly bool AlwaysNormalize;

        public GrpoGuardConfig(
            double targetStd = 0.2,
            double varianceEps = 1e-8,
            double epsLow = 0.2,
            double epsHigh = 0.28,
            bool centerLogRatios = false,
            bool alwaysNormalize = false)
        {
            TargetStd = targetStd;
            VarianceEps = varianceEps;
            EpsLow = epsLow;
            EpsHigh = epsHigh;
            CenterLogRatios = centerLogRatios;
            AlwaysNormalize = alwaysNormalize;
        }

        public static GrpoGuardConfig Default => new GrpoGuardConfig(targetStd: 0.2);

        internal SynopGrpoGuardConfig ToNative()
        {
            SynopGrpoGuardConfig raw = default;
            raw.TargetStd = TargetStd;
            raw.VarianceEps = VarianceEps;
            raw.EpsLow = EpsLow;
            raw.EpsHigh = EpsHigh;
            raw.CenterLogRatios = CenterLogRatios ? (byte)1 : (byte)0;
            raw.AlwaysNormalize = AlwaysNormalize ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopGrpoGuardResult` (32B C99 POD).</summary>
    public readonly struct GrpoGuardResult
    {
        public readonly double RawMean;
        public readonly double RawStd;
        public readonly double NormalizationScale;
        public readonly double ClipFraction;

        internal GrpoGuardResult(SynopGrpoGuardResult raw)
        {
            RawMean = raw.RawMean;
            RawStd = raw.RawStd;
            NormalizationScale = raw.NormalizationScale;
            ClipFraction = raw.ClipFraction;
        }
    }

    /// <summary>Result returned by `RlOps.GrpoGuardRegulatedRatio()`.</summary>
    public readonly struct GrpoGuardOutput
    {
        public readonly GrpoGuardResult Result;
        public readonly double[] NormalizedLogRatios;
        public readonly double[] UnclippedRatios;
        public readonly double[] RegulatedRatios;

        public GrpoGuardOutput(
            GrpoGuardResult result,
            double[] normalizedLogRatios,
            double[] unclippedRatios,
            double[] regulatedRatios)
        {
            Result = result;
            NormalizedLogRatios = normalizedLogRatios;
            UnclippedRatios = unclippedRatios;
            RegulatedRatios = regulatedRatios;
        }
    }

    /// <summary>Managed config mirroring `SynopReinFlowConfig` (56B C99 POD).</summary>
    public readonly struct ReinFlowConfig
    {
        public readonly double ClipLow;
        public readonly double ClipHigh;
        public readonly double EntropyCoef;
        public readonly double KlBeta;
        public readonly double MinLogSigma;
        public readonly double MaxLogSigma;
        public readonly KlKind KlKind;
        public readonly bool UseDrGrpo;

        public ReinFlowConfig(
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double entropyCoef = 0.01,
            double klBeta = 0.02,
            double minLogSigma = -10.0,
            double maxLogSigma = 2.0,
            KlKind klKind = KlKind.K3,
            bool useDrGrpo = false)
        {
            ClipLow = clipLow;
            ClipHigh = clipHigh;
            EntropyCoef = entropyCoef;
            KlBeta = klBeta;
            MinLogSigma = minLogSigma;
            MaxLogSigma = maxLogSigma;
            KlKind = klKind;
            UseDrGrpo = useDrGrpo;
        }

        public static ReinFlowConfig Default => new ReinFlowConfig(clipLow: 0.2);

        internal SynopReinFlowConfig ToNative()
        {
            SynopReinFlowConfig raw = default;
            raw.ClipLow = ClipLow;
            raw.ClipHigh = ClipHigh;
            raw.EntropyCoef = EntropyCoef;
            raw.KlBeta = KlBeta;
            raw.MinLogSigma = MinLogSigma;
            raw.MaxLogSigma = MaxLogSigma;
            raw.KlKind = (uint)KlKind;
            raw.UseDrGrpo = UseDrGrpo ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed snapshot mirroring `SynopReinFlowResult` (64B C99 POD).</summary>
    public readonly struct ReinFlowResult
    {
        public readonly double TotalLogProb;
        public readonly double ImportanceRatio;
        public readonly double PolicyLoss;
        public readonly double Entropy;
        public readonly double KlLoss;
        public readonly double ApproxKl;
        public readonly double TotalLoss;
        public readonly bool Clipped;

        internal ReinFlowResult(SynopReinFlowResult raw)
        {
            TotalLogProb = raw.TotalLogProb;
            ImportanceRatio = raw.ImportanceRatio;
            PolicyLoss = raw.PolicyLoss;
            Entropy = raw.Entropy;
            KlLoss = raw.KlLoss;
            ApproxKl = raw.ApproxKl;
            TotalLoss = raw.TotalLoss;
            Clipped = raw.Clipped != 0;
        }
    }

    /// <summary>Result returned by `RlOps.ReinFlowStepLoss()`.</summary>
    public readonly struct ReinFlowStepOutput
    {
        public readonly ReinFlowResult Result;
        public readonly double[] PerStepLogProbs;
        public readonly double[] DMuFlat;
        public readonly double[] DLogSigmaFlat;

        public ReinFlowStepOutput(
            ReinFlowResult result,
            double[] perStepLogProbs,
            double[] dMuFlat,
            double[] dLogSigmaFlat)
        {
            Result = result;
            PerStepLogProbs = perStepLogProbs;
            DMuFlat = dMuFlat;
            DLogSigmaFlat = dLogSigmaFlat;
        }
    }

    /// <summary>Managed config mirroring `SynopFqlConfig` (40B C99 POD).</summary>
    public readonly struct FqlConfig
    {
        public readonly double Gamma;
        public readonly double AlphaDistill;
        public readonly double BcWeight;
        public readonly double CriticWeight;
        public readonly double ActorWeight;

        public FqlConfig(
            double gamma = 0.99,
            double alphaDistill = 10.0,
            double bcWeight = 1.0,
            double criticWeight = 1.0,
            double actorWeight = 1.0)
        {
            Gamma = gamma;
            AlphaDistill = alphaDistill;
            BcWeight = bcWeight;
            CriticWeight = criticWeight;
            ActorWeight = actorWeight;
        }

        public static FqlConfig Default => new FqlConfig(gamma: 0.99);

        internal SynopFqlConfig ToNative()
        {
            return new SynopFqlConfig
            {
                Gamma = Gamma,
                AlphaDistill = AlphaDistill,
                BcWeight = BcWeight,
                CriticWeight = CriticWeight,
                ActorWeight = ActorWeight,
            };
        }
    }

    /// <summary>Managed snapshot mirroring `SynopFqlResult` (64B C99 POD).</summary>
    public readonly struct FqlResult
    {
        public readonly double BcLoss;
        public readonly double TdTarget;
        public readonly double TdError;
        public readonly double CriticLoss;
        public readonly double DistillMse;
        public readonly double ActorLoss;
        public readonly double TotalLoss;
        public readonly double DQPred;

        internal FqlResult(SynopFqlResult raw)
        {
            BcLoss = raw.BcLoss;
            TdTarget = raw.TdTarget;
            TdError = raw.TdError;
            CriticLoss = raw.CriticLoss;
            DistillMse = raw.DistillMse;
            ActorLoss = raw.ActorLoss;
            TotalLoss = raw.TotalLoss;
            DQPred = raw.DQPred;
        }
    }

    /// <summary>Result returned by `RlOps.FqlStep()`.</summary>
    public readonly struct FqlStepOutput
    {
        public readonly FqlResult Result;
        public readonly double[] DVPred;
        public readonly double[] DA1Step;

        public FqlStepOutput(FqlResult result, double[] dVPred, double[] dA1Step)
        {
            Result = result;
            DVPred = dVPred;
            DA1Step = dA1Step;
        }
    }

    public readonly struct PreferenceLossResult
    {
        public readonly PreferenceLossSummary Summary;
        public readonly float[] ChosenGrads;
        public readonly float[] RejectedGrads;

        public PreferenceLossResult(
            PreferenceLossSummary summary,
            float[] chosenGrads,
            float[] rejectedGrads)
        {
            Summary = summary;
            ChosenGrads = chosenGrads;
            RejectedGrads = rejectedGrads;
        }
    }

    public readonly struct ScalarGradResult
    {
        public readonly double Loss;
        public readonly float[] Grads;

        public ScalarGradResult(double loss, float[] grads)
        {
            Loss = loss;
            Grads = grads;
        }
    }

    public readonly struct OpdLossResult
    {
        public readonly OpdLossSummary Summary;
        public readonly float[] StudentLogProbGrads;

        public OpdLossResult(OpdLossSummary summary, float[] studentLogProbGrads)
        {
            Summary = summary;
            StudentLogProbGrads = studentLogProbGrads;
        }
    }

    public readonly struct DiffusionDpoResult
    {
        public readonly DiffusionDpoSummary Summary;
        public readonly float[] WinnerGrads;
        public readonly float[] LoserGrads;

        public DiffusionDpoResult(
            DiffusionDpoSummary summary,
            float[] winnerGrads,
            float[] loserGrads)
        {
            Summary = summary;
            WinnerGrads = winnerGrads;
            LoserGrads = loserGrads;
        }
    }

    public readonly struct VecEnvStepResult
    {
        public readonly float[] ObsFlat;
        public readonly EnvStepInfo[] Steps;

        public VecEnvStepResult(float[] obsFlat, EnvStepInfo[] steps)
        {
            ObsFlat = obsFlat;
            Steps = steps;
        }
    }

    /// <summary>Zero-copy ref-struct view of a `TokenRollout` passed into RL callbacks.</summary>
    public readonly ref struct SampleView
    {
        public readonly ulong SampleId;
        public readonly ulong GroupId;
        public readonly ReadOnlySpan<uint> PromptIds;
        public readonly ReadOnlySpan<uint> ResponseIds;
        public readonly ReadOnlySpan<float> OldLogProbs;

        public SampleView(
            ulong sampleId,
            ulong groupId,
            ReadOnlySpan<uint> promptIds,
            ReadOnlySpan<uint> responseIds,
            ReadOnlySpan<float> oldLogProbs)
        {
            SampleId = sampleId;
            GroupId = groupId;
            PromptIds = promptIds;
            ResponseIds = responseIds;
            OldLogProbs = oldLogProbs;
        }
    }

    /// <summary>Zero-copy ref-struct view passed into `ApplyStepCallback`.</summary>
    public readonly ref struct ApplyStepInput
    {
        public readonly ReadOnlySpan<float> GradsFlat;
        public readonly ReadOnlySpan<nuint> SampleGradLens;
        public readonly double LearningRate;
        public readonly double? MaxGradNorm;

        public ApplyStepInput(
            ReadOnlySpan<float> gradsFlat,
            ReadOnlySpan<nuint> sampleGradLens,
            double learningRate,
            double? maxGradNorm)
        {
            GradsFlat = gradsFlat;
            SampleGradLens = sampleGradLens;
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
        }
    }

    /// <summary>Result returned by `ApplyStepCallback`.</summary>
    public readonly struct ApplyStepResult
    {
        public readonly double GradNorm;
        public readonly ulong? WeightGeneration;

        public ApplyStepResult(double gradNorm, ulong? weightGeneration = null)
        {
            GradNorm = gradNorm;
            WeightGeneration = weightGeneration;
        }
    }

    /// <summary>Output returned by `RolloutSampleCallback` for one `(prompt, group_member)` rollout.</summary>
    public readonly struct RolloutSampleOutput
    {
        public readonly uint[] ResponseIds;
        public readonly float[] OldLogProbs;
        public readonly float[]? RefLogProbs;
        public readonly float[]? Values;

        public RolloutSampleOutput(
            uint[] responseIds,
            float[] oldLogProbs,
            float[]? refLogProbs = null,
            float[]? values = null)
        {
            ResponseIds = responseIds ?? Array.Empty<uint>();
            OldLogProbs = oldLogProbs ?? Array.Empty<float>();
            RefLogProbs = refLogProbs;
            Values = values;
        }
    }

    /// <summary>Single-env step return value for `SyncVecEnv` step callbacks.</summary>
    public readonly struct EnvStepOutput
    {
        public readonly float Reward;
        public readonly bool Terminated;
        public readonly bool Truncated;

        public EnvStepOutput(float reward, bool terminated = false, bool truncated = false)
        {
            Reward = reward;
            Terminated = terminated;
            Truncated = truncated;
        }
    }

    /// <summary>Token rollout sample passed to `CompositeReward.Score`.</summary>
    public readonly struct TokenRolloutSample
    {
        public readonly ulong SampleId;
        public readonly ulong GroupId;
        public readonly uint[] PromptIds;
        public readonly uint[] ResponseIds;
        public readonly float[]? OldLogProbs;

        public TokenRolloutSample(
            ulong sampleId,
            ulong groupId,
            uint[] promptIds,
            uint[] responseIds,
            float[]? oldLogProbs = null)
        {
            SampleId = sampleId;
            GroupId = groupId;
            PromptIds = promptIds ?? Array.Empty<uint>();
            ResponseIds = responseIds ?? Array.Empty<uint>();
            OldLogProbs = oldLogProbs;
        }
    }

    /// <summary>Prompt passed to `GrpoTrainer`, `PpoTrainer`, or `OpdTrainer`.</summary>
    public readonly struct RolloutPrompt
    {
        public readonly ulong PromptId;
        public readonly uint[] TokenIds;

        public RolloutPrompt(ulong promptId, uint[] tokenIds)
        {
            PromptId = promptId;
            TokenIds = tokenIds ?? Array.Empty<uint>();
        }
    }

    /// <summary>Pairwise preference sample `(chosen > rejected)` for `DpoTrainer` and `RewardTrainer`.</summary>
    public readonly struct PreferencePairInput
    {
        public readonly ulong PromptId;
        public readonly uint[] PromptIds;
        public readonly uint[] ChosenIds;
        public readonly uint[] RejectedIds;
        public readonly float[]? ChosenRefLogProbs;
        public readonly float[]? RejectedRefLogProbs;

        public PreferencePairInput(
            ulong promptId,
            uint[] promptIds,
            uint[] chosenIds,
            uint[] rejectedIds,
            float[]? chosenRefLogProbs = null,
            float[]? rejectedRefLogProbs = null)
        {
            PromptId = promptId;
            PromptIds = promptIds ?? Array.Empty<uint>();
            ChosenIds = chosenIds ?? Array.Empty<uint>();
            RejectedIds = rejectedIds ?? Array.Empty<uint>();
            ChosenRefLogProbs = chosenRefLogProbs;
            RejectedRefLogProbs = rejectedRefLogProbs;
        }
    }

    /// <summary>Unpaired binary-feedback sample for `DpoTrainer.KtoStep`.</summary>
    public readonly struct KtoSampleInput
    {
        public readonly ulong PromptId;
        public readonly uint[] PromptIds;
        public readonly uint[] ResponseIds;
        public readonly float[]? RefLogProbs;
        public readonly bool Desirable;

        public KtoSampleInput(
            ulong promptId,
            uint[] promptIds,
            uint[] responseIds,
            bool desirable,
            float[]? refLogProbs = null)
        {
            PromptId = promptId;
            PromptIds = promptIds ?? Array.Empty<uint>();
            ResponseIds = responseIds ?? Array.Empty<uint>();
            Desirable = desirable;
            RefLogProbs = refLogProbs;
        }
    }

    /// <summary>Supervised fine-tuning sample for `SftTrainer.Step`.</summary>
    public readonly struct SftSampleInput
    {
        public readonly uint[] InputIds;
        public readonly uint[] TargetIds;
        public readonly byte[] LossMask;

        public SftSampleInput(uint[] inputIds, uint[] targetIds, byte[] lossMask)
        {
            InputIds = inputIds ?? Array.Empty<uint>();
            TargetIds = targetIds ?? Array.Empty<uint>();
            LossMask = lossMask ?? Array.Empty<byte>();
        }
    }

    // ========================================================================
    // Managed Callback Delegates (Zero-GC Span / Ref-Struct Friendly)
    // ========================================================================

    public delegate SynopResult<float> RewardSampleCallback(SampleView sample);
    public delegate SynopUnitResult SampleVecCallback(SampleView sample, Span<float> outValues);
    public delegate SynopResult<ApplyStepResult> ApplyStepCallback(ApplyStepInput input);
    public delegate SynopResult<RolloutSampleOutput> RolloutSampleCallback(
        ulong promptId,
        ReadOnlySpan<uint> promptIds,
        nuint groupMemberIdx);
    public delegate SynopUnitResult EnvResetCallback(nuint envIdx, ulong? seed, Span<float> outObs);
    public delegate SynopResult<EnvStepOutput> EnvStepCallback(
        nuint envIdx,
        ReadOnlySpan<float> action,
        Span<float> outObs);

    // ========================================================================
    // Unity IL2CPP AOT-Safe Static Reverse P/Invoke Callback Trampolines
    // ========================================================================

    internal sealed class VecEnvCallbackBundle
    {
        internal readonly EnvResetCallback Reset;
        internal readonly EnvStepCallback Step;

        internal VecEnvCallbackBundle(EnvResetCallback reset, EnvStepCallback step)
        {
            Reset = reset;
            Step = step;
        }
    }

    internal sealed class TrainerCallbackBundle
    {
        internal readonly SampleVecCallback? PolicyLogProbs;
        internal readonly SampleVecCallback? PolicyValues;
        internal readonly ApplyStepCallback? ApplyStep;
        internal readonly RolloutSampleCallback? Rollout;
        internal readonly RewardSampleCallback? Reward;
        internal readonly SampleVecCallback? RefOrTeacherLogProbs;

        internal TrainerCallbackBundle(
            SampleVecCallback? policyLogProbs,
            SampleVecCallback? policyValues,
            ApplyStepCallback? applyStep,
            RolloutSampleCallback? rollout,
            RewardSampleCallback? reward,
            SampleVecCallback? refOrTeacherLogProbs)
        {
            PolicyLogProbs = policyLogProbs;
            PolicyValues = policyValues;
            ApplyStep = applyStep;
            Rollout = rollout;
            Reward = reward;
            RefOrTeacherLogProbs = refOrTeacherLogProbs;
        }
    }

    internal static unsafe class RlCallbackTrampolines
    {
        // Pinned in static readonly fields so GC never collects native reverse P/Invoke thunks
        // and Unity IL2CPP AOT emits static C wrappers for every callback signature.
        internal static readonly SynopRlDropFn DropGcHandle = DropGcHandleTrampoline;
        internal static readonly SynopRlRewardSampleFn CompositeRewardSample = CompositeRewardSampleTrampoline;
        internal static readonly SynopRlEnvResetFn VecEnvReset = VecEnvResetTrampoline;
        internal static readonly SynopRlEnvStepFn VecEnvStep = VecEnvStepTrampoline;
        internal static readonly SynopRlSampleVecFn TrainerPolicyLogProbs = TrainerPolicyLogProbsTrampoline;
        internal static readonly SynopRlSampleVecFn TrainerPolicyValues = TrainerPolicyValuesTrampoline;
        internal static readonly SynopRlSampleVecFn TrainerRefOrTeacherLogProbs = TrainerRefOrTeacherLogProbsTrampoline;
        internal static readonly SynopRlApplyStepFn TrainerApplyStep = TrainerApplyStepTrampoline;
        internal static readonly SynopRlRolloutSampleFn TrainerRollout = TrainerRolloutTrampoline;
        internal static readonly SynopRlRewardSampleFn TrainerReward = TrainerRewardTrampoline;

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDropFn))]
#endif
        private static void DropGcHandleTrampoline(IntPtr userData)
        {
            try
            {
                if (userData != IntPtr.Zero)
                {
                    GCHandle gc = GCHandle.FromIntPtr(userData);
                    if (gc.IsAllocated)
                    {
                        gc.Free();
                    }
                }
            }
            catch
            {
                // Never allow managed exceptions to unwind across extern "C".
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlRewardSampleFn))]
#endif
        private static uint CompositeRewardSampleTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            IntPtr userData,
            float* outScore)
        {
            try
            {
                if (userData == IntPtr.Zero || outScore == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                RewardSampleCallback? fn = gc.Target as RewardSampleCallback;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                return InvokeReward(
                    fn,
                    sampleId,
                    groupId,
                    promptIds,
                    promptLen,
                    responseIds,
                    responseLen,
                    oldLogProbs,
                    oldLogProbsLen,
                    outScore);
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlEnvResetFn))]
#endif
        private static uint VecEnvResetTrampoline(
            nuint envIdx,
            [MarshalAs(UnmanagedType.I1)] bool hasSeed,
            ulong seed,
            IntPtr userData,
            float* outObs,
            nuint obsDim)
        {
            try
            {
                if (userData == IntPtr.Zero || (obsDim > 0 && outObs == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                VecEnvCallbackBundle? bundle = gc.Target as VecEnvCallbackBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int dim = checked((int)obsDim);
                Span<float> obsSpan = dim > 0 ? new Span<float>(outObs, dim) : Span<float>.Empty;
                SynopUnitResult res = bundle.Reset(envIdx, hasSeed ? (ulong?)seed : null, obsSpan);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlEnvStepFn))]
#endif
        private static uint VecEnvStepTrampoline(
            nuint envIdx,
            float* action,
            nuint actionDim,
            IntPtr userData,
            float* outObs,
            nuint obsDim,
            float* outReward,
            byte* outTerminated,
            byte* outTruncated)
        {
            try
            {
                if (userData == IntPtr.Zero || outReward == null || outTerminated == null || outTruncated == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                if ((actionDim > 0 && action == null) || (obsDim > 0 && outObs == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                VecEnvCallbackBundle? bundle = gc.Target as VecEnvCallbackBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int aDim = checked((int)actionDim);
                int oDim = checked((int)obsDim);
                ReadOnlySpan<float> actSpan = aDim > 0 ? new ReadOnlySpan<float>(action, aDim) : ReadOnlySpan<float>.Empty;
                Span<float> obsSpan = oDim > 0 ? new Span<float>(outObs, oDim) : Span<float>.Empty;
                SynopResult<EnvStepOutput> res = bundle.Step(envIdx, actSpan, obsSpan);
                if (res.IsErr)
                {
                    return (uint)res.Error.Code;
                }
                EnvStepOutput stepOut = res.Value;
                *outReward = stepOut.Reward;
                *outTerminated = stepOut.Terminated ? (byte)1 : (byte)0;
                *outTruncated = stepOut.Truncated ? (byte)1 : (byte)0;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSampleVecFn))]
#endif
        private static uint TrainerPolicyLogProbsTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeTrainerSampleVec(
                0,
                sampleId,
                groupId,
                promptIds,
                promptLen,
                responseIds,
                responseLen,
                oldLogProbs,
                oldLogProbsLen,
                userData,
                outValues,
                outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSampleVecFn))]
#endif
        private static uint TrainerPolicyValuesTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeTrainerSampleVec(
                1,
                sampleId,
                groupId,
                promptIds,
                promptLen,
                responseIds,
                responseLen,
                oldLogProbs,
                oldLogProbsLen,
                userData,
                outValues,
                outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSampleVecFn))]
#endif
        private static uint TrainerRefOrTeacherLogProbsTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeTrainerSampleVec(
                2,
                sampleId,
                groupId,
                promptIds,
                promptLen,
                responseIds,
                responseLen,
                oldLogProbs,
                oldLogProbsLen,
                userData,
                outValues,
                outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlApplyStepFn))]
#endif
        private static uint TrainerApplyStepTrampoline(
            float* gradsFlat,
            nuint* sampleGradLens,
            nuint numSamples,
            double learningRate,
            [MarshalAs(UnmanagedType.I1)] bool hasMaxGradNorm,
            double maxGradNorm,
            IntPtr userData,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                if (userData == IntPtr.Zero || outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                if (numSamples > 0 && sampleGradLens == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                TrainerCallbackBundle? bundle = gc.Target as TrainerCallbackBundle;
                ApplyStepCallback? fn = bundle == null ? null : bundle.ApplyStep;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int sampleCount = checked((int)numSamples);
                int totalGrads = 0;
                for (int i = 0; i < sampleCount; i++)
                {
                    totalGrads = checked(totalGrads + checked((int)sampleGradLens[i]));
                }
                if (totalGrads > 0 && gradsFlat == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                ReadOnlySpan<float> gradsSpan = totalGrads > 0
                    ? new ReadOnlySpan<float>(gradsFlat, totalGrads)
                    : ReadOnlySpan<float>.Empty;
                ReadOnlySpan<nuint> lensSpan = sampleCount > 0
                    ? new ReadOnlySpan<nuint>(sampleGradLens, sampleCount)
                    : ReadOnlySpan<nuint>.Empty;
                ApplyStepInput input = new ApplyStepInput(
                    gradsSpan,
                    lensSpan,
                    learningRate,
                    hasMaxGradNorm ? (double?)maxGradNorm : null);
                SynopResult<ApplyStepResult> res = fn(input);
                if (res.IsErr)
                {
                    return (uint)res.Error.Code;
                }
                ApplyStepResult stepRes = res.Value;
                *outGradNorm = stepRes.GradNorm;
                if (stepRes.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = stepRes.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlRolloutSampleFn))]
#endif
        private static uint TrainerRolloutTrampoline(
            ulong promptId,
            uint* promptIds,
            nuint promptLen,
            nuint groupMemberIdx,
            IntPtr userData,
            uint* outResponseIds,
            float* outOldLogProbs,
            float* outRefLogProbs,
            float* outValues,
            nuint maxResponseLen,
            nuint* outResponseLen,
            byte* outHasRefLogProbs,
            byte* outHasValues)
        {
            try
            {
                if (userData == IntPtr.Zero || outResponseIds == null || outOldLogProbs == null ||
                    outResponseLen == null || outHasRefLogProbs == null || outHasValues == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                if (promptLen > 0 && promptIds == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                TrainerCallbackBundle? bundle = gc.Target as TrainerCallbackBundle;
                RolloutSampleCallback? fn = bundle == null ? null : bundle.Rollout;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int pLen = checked((int)promptLen);
                ReadOnlySpan<uint> promptSpan = pLen > 0
                    ? new ReadOnlySpan<uint>(promptIds, pLen)
                    : ReadOnlySpan<uint>.Empty;
                SynopResult<RolloutSampleOutput> res = fn(promptId, promptSpan, groupMemberIdx);
                if (res.IsErr)
                {
                    return (uint)res.Error.Code;
                }
                RolloutSampleOutput ro = res.Value;
                int n = ro.ResponseIds == null ? 0 : ro.ResponseIds.Length;
                if (n <= 0 || (nuint)n > maxResponseLen || ro.OldLogProbs == null || ro.OldLogProbs.Length != n)
                {
                    return (uint)SynopStatus.ErrInvalidArg;
                }
                for (int i = 0; i < n; i++)
                {
                    outResponseIds[i] = ro.ResponseIds![i];
                    outOldLogProbs[i] = ro.OldLogProbs[i];
                }
                *outResponseLen = (nuint)n;

                if (ro.RefLogProbs != null && ro.RefLogProbs.Length > 0)
                {
                    if (ro.RefLogProbs.Length != n || outRefLogProbs == null)
                    {
                        return (uint)SynopStatus.ErrInvalidArg;
                    }
                    for (int i = 0; i < n; i++)
                    {
                        outRefLogProbs[i] = ro.RefLogProbs[i];
                    }
                    *outHasRefLogProbs = 1;
                }
                else
                {
                    *outHasRefLogProbs = 0;
                }

                if (ro.Values != null && ro.Values.Length > 0)
                {
                    if (ro.Values.Length != n || outValues == null)
                    {
                        return (uint)SynopStatus.ErrInvalidArg;
                    }
                    for (int i = 0; i < n; i++)
                    {
                        outValues[i] = ro.Values[i];
                    }
                    *outHasValues = 1;
                }
                else
                {
                    *outHasValues = 0;
                }

                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlRewardSampleFn))]
#endif
        private static uint TrainerRewardTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            IntPtr userData,
            float* outScore)
        {
            try
            {
                if (userData == IntPtr.Zero || outScore == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                TrainerCallbackBundle? bundle = gc.Target as TrainerCallbackBundle;
                RewardSampleCallback? fn = bundle == null ? null : bundle.Reward;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                return InvokeReward(
                    fn,
                    sampleId,
                    groupId,
                    promptIds,
                    promptLen,
                    responseIds,
                    responseLen,
                    oldLogProbs,
                    oldLogProbsLen,
                    outScore);
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

        private static uint InvokeReward(
            RewardSampleCallback fn,
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            float* outScore)
        {
            int pLen = checked((int)promptLen);
            int rLen = checked((int)responseLen);
            int oLen = checked((int)oldLogProbsLen);
            SampleView view = new SampleView(
                sampleId,
                groupId,
                pLen > 0 && promptIds != null ? new ReadOnlySpan<uint>(promptIds, pLen) : ReadOnlySpan<uint>.Empty,
                rLen > 0 && responseIds != null ? new ReadOnlySpan<uint>(responseIds, rLen) : ReadOnlySpan<uint>.Empty,
                oLen > 0 && oldLogProbs != null ? new ReadOnlySpan<float>(oldLogProbs, oLen) : ReadOnlySpan<float>.Empty);
            SynopResult<float> res = fn(view);
            if (res.IsErr)
            {
                return (uint)res.Error.Code;
            }
            *outScore = res.Value;
            return (uint)SynopStatus.Ok;
        }

        private static uint InvokeTrainerSampleVec(
            int slot,
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            nuint oldLogProbsLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            try
            {
                if (userData == IntPtr.Zero || (outLen > 0 && outValues == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GCHandle gc = GCHandle.FromIntPtr(userData);
                TrainerCallbackBundle? bundle = gc.Target as TrainerCallbackBundle;
                if (bundle == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                SampleVecCallback? fn = slot == 0
                    ? bundle.PolicyLogProbs
                    : (slot == 1 ? bundle.PolicyValues : bundle.RefOrTeacherLogProbs);
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int pLen = checked((int)promptLen);
                int rLen = checked((int)responseLen);
                int oLen = checked((int)oldLogProbsLen);
                int dstLen = checked((int)outLen);
                SampleView view = new SampleView(
                    sampleId,
                    groupId,
                    pLen > 0 && promptIds != null ? new ReadOnlySpan<uint>(promptIds, pLen) : ReadOnlySpan<uint>.Empty,
                    rLen > 0 && responseIds != null ? new ReadOnlySpan<uint>(responseIds, rLen) : ReadOnlySpan<uint>.Empty,
                    oLen > 0 && oldLogProbs != null ? new ReadOnlySpan<float>(oldLogProbs, oLen) : ReadOnlySpan<float>.Empty);
                Span<float> dstSpan = dstLen > 0 ? new Span<float>(outValues, dstLen) : Span<float>.Empty;
                SynopUnitResult res = fn(view, dstSpan);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }
    }

    // ========================================================================
    // Internal Flattening & UTF-8 Helpers
    // ========================================================================

    internal static class RlMarshal
    {
        internal static byte[] EncodeUtf8Z(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return new byte[1];
            }
            int byteCount = Encoding.UTF8.GetByteCount(value);
            byte[] buf = new byte[byteCount + 1];
            Encoding.UTF8.GetBytes(value, 0, value.Length, buf, 0);
            buf[byteCount] = 0;
            return buf;
        }

        internal static void FlattenPrompts(
            IReadOnlyList<RolloutPrompt> prompts,
            out ulong[] ids,
            out uint[] tokensFlat,
            out nuint[] lens)
        {
            int count = prompts.Count;
            ids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            lens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            int total = 0;
            for (int i = 0; i < count; i++)
            {
                uint[] toks = prompts[i].TokenIds ?? Array.Empty<uint>();
                total += toks.Length;
            }
            tokensFlat = total > 0 ? new uint[total] : Array.Empty<uint>();
            int cursor = 0;
            for (int i = 0; i < count; i++)
            {
                ids[i] = prompts[i].PromptId;
                uint[] toks = prompts[i].TokenIds ?? Array.Empty<uint>();
                lens[i] = (nuint)toks.Length;
                if (toks.Length > 0)
                {
                    Array.Copy(toks, 0, tokensFlat, cursor, toks.Length);
                    cursor += toks.Length;
                }
            }
        }
    }

    // ========================================================================
    // 1-6 & 8. Stateless RL Loss Kernels, Advantages, Returns & Catalog
    // ========================================================================

    /// <summary>Stateless Layer 6 Universal RL kernels mirroring all `synop::rl` free functions.</summary>
    public static class RlOps
    {
        // --- Stage-0 Compatibility Forwarders (`synop_c.h`) ---

        public static SynopResult<GrpoLossResult> GrpoLoss(
            ReadOnlySpan<float> policyLogProbs,
            ReadOnlySpan<float> oldLogProbs,
            ReadOnlySpan<float> advantages,
            ReadOnlySpan<float> refLogProbs = default,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04)
        {
            return SynopRuntime.GrpoLoss(
                policyLogProbs,
                oldLogProbs,
                advantages,
                refLogProbs,
                clipLow,
                clipHigh,
                klBeta);
        }

        public static unsafe SynopResult<double> OpdDivergenceLoss(
            ReadOnlySpan<float> studentLogProbs,
            ReadOnlySpan<float> teacherLogProbs,
            OpdMode mode = OpdMode.ReverseKl)
        {
            if (studentLogProbs.Length != teacherLogProbs.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "opd_divergence_loss length mismatch");
            }
            if (mode == OpdMode.SkewKl)
            {
                SynopRlOpdLossSummaryNative summary = default;
                fixed (float* pStu = studentLogProbs)
                fixed (float* pTch = teacherLogProbs)
                {
                    uint st = NativeMethodsRl.synop_rl_opd_divergence_loss_ex(
                        pStu,
                        pTch,
                        null,
                        (nuint)studentLogProbs.Length,
                        (uint)OpdMode.SkewKl,
                        0.5,
                        0.1,
                        &summary,
                        null);
                    return st == 0u
                        ? SynopResult<double>.Ok(summary.Loss)
                        : SynopResult<double>.FromLastError(st);
                }
            }
            return SynopRuntime.OpdDivergenceLoss(
                studentLogProbs,
                teacherLogProbs,
                (SynOP.OpdMode)(uint)mode);
        }

        // --- 1. Advantages & Returns ---

        public static unsafe SynopResult<float[]> GrpoAdvantages(
            ReadOnlySpan<ulong> groupIds,
            ReadOnlySpan<float> rewards,
            bool scaleByStd = true,
            double eps = 1e-6)
        {
            if (groupIds.Length != rewards.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "grpo_advantages length mismatch");
            }
            float[] outAdv = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (ulong* pGids = groupIds)
            fixed (float* pRew = rewards)
            fixed (float* pOut = outAdv)
            {
                uint st = NativeMethodsRl.synop_rl_grpo_advantages(
                    pGids, pRew, (nuint)rewards.Length, scaleByStd, eps, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(outAdv)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static SynopResult<float[]> DrGrpoAdvantages(
            ReadOnlySpan<ulong> groupIds,
            ReadOnlySpan<float> rewards)
        {
            return GrpoAdvantages(groupIds, rewards, false, 1e-6);
        }

        public static unsafe SynopResult<float[]> RlooAdvantages(
            ReadOnlySpan<ulong> groupIds,
            ReadOnlySpan<float> rewards)
        {
            if (groupIds.Length != rewards.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "rloo_advantages length mismatch");
            }
            float[] outAdv = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (ulong* pGids = groupIds)
            fixed (float* pRew = rewards)
            fixed (float* pOut = outAdv)
            {
                uint st = NativeMethodsRl.synop_rl_rloo_advantages(
                    pGids, pRew, (nuint)rewards.Length, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(outAdv)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<GaeResult> GaeAdvantages(
            ReadOnlySpan<float> rewards,
            ReadOnlySpan<float> values,
            ReadOnlySpan<byte> dones,
            float lastValue = 0.0f,
            double gamma = 0.99,
            double gaeLambda = 0.95,
            bool normalize = true)
        {
            if (rewards.Length != values.Length || rewards.Length != dones.Length)
            {
                return SynopResult<GaeResult>.Err(SynopStatus.ErrInvalidArg, "gae_advantages length mismatch");
            }
            float[] adv = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            float[] ret = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (float* pRew = rewards)
            fixed (float* pVal = values)
            fixed (byte* pDon = dones)
            fixed (float* pAdv = adv)
            fixed (float* pRet = ret)
            {
                uint st = NativeMethodsRl.synop_rl_gae_advantages(
                    pRew, pVal, pDon, (nuint)rewards.Length, lastValue, gamma, gaeLambda, normalize, pAdv, pRet);
                return st == 0u
                    ? SynopResult<GaeResult>.Ok(new GaeResult(adv, ret))
                    : SynopResult<GaeResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float[]> MonteCarloReturns(
            ReadOnlySpan<float> rewards,
            ReadOnlySpan<byte> dones,
            double gamma = 0.99)
        {
            if (rewards.Length != dones.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "monte_carlo_returns length mismatch");
            }
            float[] ret = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (float* pRew = rewards)
            fixed (byte* pDon = dones)
            fixed (float* pRet = ret)
            {
                uint st = NativeMethodsRl.synop_rl_monte_carlo_returns(
                    pRew, pDon, (nuint)rewards.Length, gamma, pRet);
                return st == 0u
                    ? SynopResult<float[]>.Ok(ret)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float[]> NStepTdTargets(
            ReadOnlySpan<float> rewards,
            ReadOnlySpan<byte> dones,
            ReadOnlySpan<float> bootstrapValues,
            double gamma = 0.99,
            nuint nStep = 3)
        {
            if (rewards.Length != dones.Length || rewards.Length != bootstrapValues.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "n_step_td_targets length mismatch");
            }
            float[] targets = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (float* pRew = rewards)
            fixed (byte* pDon = dones)
            fixed (float* pBoot = bootstrapValues)
            fixed (float* pOut = targets)
            {
                uint st = NativeMethodsRl.synop_rl_n_step_td_targets(
                    pRew, pDon, pBoot, (nuint)rewards.Length, gamma, nStep, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(targets)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        // --- 2. Policy / Preference / LLM / SFT / Reward Modeling ---

        public static unsafe SynopResult<double> KlDivergence(
            double logPi,
            double logRef,
            KlKind kind = KlKind.K3)
        {
            double kl = 0.0;
            uint st = NativeMethodsRl.synop_rl_kl_divergence(logPi, logRef, (uint)kind, &kl);
            return st == 0u ? SynopResult<double>.Ok(kl) : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<PolicyLossResult> PpoClipLoss(
            ReadOnlySpan<float> newLogProbs,
            ReadOnlySpan<float> oldLogProbs,
            ReadOnlySpan<float> advantages,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double entropyCoef = 0.0,
            ReadOnlySpan<float> refLogProbs = default,
            double klCoef = 0.0,
            KlKind klKind = KlKind.K3)
        {
            if (newLogProbs.Length != oldLogProbs.Length || newLogProbs.Length != advantages.Length)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "ppo_clip_loss length mismatch");
            }
            if (!refLogProbs.IsEmpty && refLogProbs.Length != newLogProbs.Length)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "refLogProbs length mismatch");
            }
            float[] grads = newLogProbs.Length > 0 ? new float[newLogProbs.Length] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            fixed (float* pNew = newLogProbs)
            fixed (float* pOld = oldLogProbs)
            fixed (float* pAdv = advantages)
            fixed (float* pRef = refLogProbs)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_ppo_clip_loss(
                    pNew,
                    pOld,
                    pAdv,
                    (nuint)newLogProbs.Length,
                    clipLow,
                    clipHigh,
                    entropyCoef,
                    refLogProbs.IsEmpty ? null : pRef,
                    klCoef,
                    (uint)klKind,
                    &raw,
                    pGrads);
                return st == 0u
                    ? SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads))
                    : SynopResult<PolicyLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PolicyLossResult> GrpoLossEx(
            ReadOnlySpan<float> newLogProbs,
            ReadOnlySpan<float> oldLogProbs,
            ReadOnlySpan<float> advantages,
            ReadOnlySpan<float> refLogProbs = default,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04,
            KlKind klKind = KlKind.K3)
        {
            if (newLogProbs.Length != oldLogProbs.Length || newLogProbs.Length != advantages.Length)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "grpo_loss_ex length mismatch");
            }
            if (!refLogProbs.IsEmpty && refLogProbs.Length != newLogProbs.Length)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "refLogProbs length mismatch");
            }
            float[] grads = newLogProbs.Length > 0 ? new float[newLogProbs.Length] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            fixed (float* pNew = newLogProbs)
            fixed (float* pOld = oldLogProbs)
            fixed (float* pRef = refLogProbs)
            fixed (float* pAdv = advantages)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_grpo_loss_ex(
                    pNew,
                    pOld,
                    refLogProbs.IsEmpty ? null : pRef,
                    pAdv,
                    (nuint)newLogProbs.Length,
                    clipLow,
                    clipHigh,
                    klBeta,
                    (uint)klKind,
                    &raw,
                    pGrads);
                return st == 0u
                    ? SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads))
                    : SynopResult<PolicyLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ScalarGradResult> SftMaskedCeLoss(
            ReadOnlySpan<float> tokenLogProbs,
            ReadOnlySpan<byte> lossMask)
        {
            if (tokenLogProbs.Length != lossMask.Length)
            {
                return SynopResult<ScalarGradResult>.Err(SynopStatus.ErrInvalidArg, "sft_masked_ce_loss length mismatch");
            }
            double loss = 0.0;
            float[] grads = tokenLogProbs.Length > 0 ? new float[tokenLogProbs.Length] : Array.Empty<float>();
            fixed (float* pLp = tokenLogProbs)
            fixed (byte* pMask = lossMask)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_sft_masked_ce_loss(
                    pLp, pMask, (nuint)tokenLogProbs.Length, &loss, pGrads);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, grads))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PreferenceLossResult> DpoLoss(
            ReadOnlySpan<float> policyChosenLogp,
            ReadOnlySpan<float> policyRejectedLogp,
            ReadOnlySpan<float> refChosenLogp = default,
            ReadOnlySpan<float> refRejectedLogp = default,
            double beta = 0.1,
            DpoKind kind = DpoKind.Sigmoid,
            double labelSmoothing = 0.0,
            double simpoGamma = 0.5)
        {
            if (policyChosenLogp.Length != policyRejectedLogp.Length)
            {
                return SynopResult<PreferenceLossResult>.Err(SynopStatus.ErrInvalidArg, "dpo_loss length mismatch");
            }
            bool hasRef = !refChosenLogp.IsEmpty || !refRejectedLogp.IsEmpty;
            if (hasRef && (refChosenLogp.Length != policyChosenLogp.Length ||
                           refRejectedLogp.Length != policyChosenLogp.Length))
            {
                return SynopResult<PreferenceLossResult>.Err(SynopStatus.ErrInvalidArg, "dpo_loss ref length mismatch");
            }
            int n = policyChosenLogp.Length;
            float[] cGrads = n > 0 ? new float[n] : Array.Empty<float>();
            float[] rGrads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlPreferenceLossSummaryNative raw = default;
            fixed (float* pPc = policyChosenLogp)
            fixed (float* pPr = policyRejectedLogp)
            fixed (float* pRc = refChosenLogp)
            fixed (float* pRr = refRejectedLogp)
            fixed (float* pCg = cGrads)
            fixed (float* pRg = rGrads)
            {
                uint st = NativeMethodsRl.synop_rl_dpo_loss(
                    pPc,
                    pPr,
                    hasRef ? pRc : null,
                    hasRef ? pRr : null,
                    (nuint)n,
                    beta,
                    (uint)kind,
                    labelSmoothing,
                    simpoGamma,
                    &raw,
                    pCg,
                    pRg);
                return st == 0u
                    ? SynopResult<PreferenceLossResult>.Ok(
                        new PreferenceLossResult(new PreferenceLossSummary(raw), cGrads, rGrads))
                    : SynopResult<PreferenceLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ScalarGradResult> KtoLoss(
            ReadOnlySpan<float> policyLogp,
            ReadOnlySpan<float> refLogp,
            ReadOnlySpan<byte> desirable,
            double beta = 0.1,
            double desirableWeight = 1.0,
            double undesirableWeight = 1.0)
        {
            if (policyLogp.Length != refLogp.Length || policyLogp.Length != desirable.Length)
            {
                return SynopResult<ScalarGradResult>.Err(SynopStatus.ErrInvalidArg, "kto_loss length mismatch");
            }
            double loss = 0.0;
            float[] grads = policyLogp.Length > 0 ? new float[policyLogp.Length] : Array.Empty<float>();
            fixed (float* pPol = policyLogp)
            fixed (float* pRef = refLogp)
            fixed (byte* pDes = desirable)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_kto_loss(
                    pPol, pRef, pDes, (nuint)policyLogp.Length, beta, desirableWeight, undesirableWeight, &loss, pGrads);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, grads))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PreferenceLossResult> OrpoLoss(
            ReadOnlySpan<float> chosenAvgLogp,
            ReadOnlySpan<float> rejectedAvgLogp,
            double lam = 0.1)
        {
            if (chosenAvgLogp.Length != rejectedAvgLogp.Length)
            {
                return SynopResult<PreferenceLossResult>.Err(SynopStatus.ErrInvalidArg, "orpo_loss length mismatch");
            }
            int n = chosenAvgLogp.Length;
            float[] cGrads = n > 0 ? new float[n] : Array.Empty<float>();
            float[] rGrads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlPreferenceLossSummaryNative raw = default;
            fixed (float* pC = chosenAvgLogp)
            fixed (float* pR = rejectedAvgLogp)
            fixed (float* pCg = cGrads)
            fixed (float* pRg = rGrads)
            {
                uint st = NativeMethodsRl.synop_rl_orpo_loss(pC, pR, (nuint)n, lam, &raw, pCg, pRg);
                return st == 0u
                    ? SynopResult<PreferenceLossResult>.Ok(
                        new PreferenceLossResult(new PreferenceLossSummary(raw), cGrads, rGrads))
                    : SynopResult<PreferenceLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PreferenceLossResult> BradleyTerryRewardLoss(
            ReadOnlySpan<float> chosenScores,
            ReadOnlySpan<float> rejectedScores,
            double margin = 0.0)
        {
            if (chosenScores.Length != rejectedScores.Length)
            {
                return SynopResult<PreferenceLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "bradley_terry_reward_loss length mismatch");
            }
            int n = chosenScores.Length;
            float[] cGrads = n > 0 ? new float[n] : Array.Empty<float>();
            float[] rGrads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlPreferenceLossSummaryNative raw = default;
            fixed (float* pC = chosenScores)
            fixed (float* pR = rejectedScores)
            fixed (float* pCg = cGrads)
            fixed (float* pRg = rGrads)
            {
                uint st = NativeMethodsRl.synop_rl_bradley_terry_reward_loss(pC, pR, (nuint)n, margin, &raw, pCg, pRg);
                return st == 0u
                    ? SynopResult<PreferenceLossResult>.Ok(
                        new PreferenceLossResult(new PreferenceLossSummary(raw), cGrads, rGrads))
                    : SynopResult<PreferenceLossResult>.FromLastError(st);
            }
        }

        // --- 3. On-Policy Distillation (OPD / GKD) ---

        public static unsafe SynopResult<OpdLossResult> OpdDivergenceLossEx(
            ReadOnlySpan<float> studentLogProbs,
            ReadOnlySpan<float> teacherLogProbs,
            OpdMode mode = OpdMode.ReverseKl,
            ReadOnlySpan<float> weights = default,
            double beta = 0.5,
            double alpha = 0.1)
        {
            if (studentLogProbs.Length != teacherLogProbs.Length)
            {
                return SynopResult<OpdLossResult>.Err(SynopStatus.ErrInvalidArg, "opd_divergence_loss_ex length mismatch");
            }
            if (!weights.IsEmpty && weights.Length != studentLogProbs.Length)
            {
                return SynopResult<OpdLossResult>.Err(SynopStatus.ErrInvalidArg, "opd weights length mismatch");
            }
            float[] grads = studentLogProbs.Length > 0 ? new float[studentLogProbs.Length] : Array.Empty<float>();
            SynopRlOpdLossSummaryNative raw = default;
            fixed (float* pStu = studentLogProbs)
            fixed (float* pTch = teacherLogProbs)
            fixed (float* pW = weights)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_opd_divergence_loss_ex(
                    pStu,
                    pTch,
                    weights.IsEmpty ? null : pW,
                    (nuint)studentLogProbs.Length,
                    (uint)mode,
                    beta,
                    alpha,
                    &raw,
                    pGrads);
                return st == 0u
                    ? SynopResult<OpdLossResult>.Ok(new OpdLossResult(new OpdLossSummary(raw), grads))
                    : SynopResult<OpdLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float[]> OpdHybridAdvantage(
            ReadOnlySpan<float> studentLogProbs,
            ReadOnlySpan<float> teacherLogProbs,
            float rlAdvantage,
            double rlWeight = 1.0,
            double opdWeight = 1.0)
        {
            if (studentLogProbs.Length != teacherLogProbs.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "opd_hybrid_advantage length mismatch");
            }
            float[] outAdv = studentLogProbs.Length > 0 ? new float[studentLogProbs.Length] : Array.Empty<float>();
            fixed (float* pStu = studentLogProbs)
            fixed (float* pTch = teacherLogProbs)
            fixed (float* pOut = outAdv)
            {
                uint st = NativeMethodsRl.synop_rl_opd_hybrid_advantage(
                    pStu, pTch, (nuint)studentLogProbs.Length, rlAdvantage, rlWeight, opdWeight, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(outAdv)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        // --- 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM) ---

        public static unsafe SynopResult<ScalarGradResult> DmdScoreMatchingGrad(
            ReadOnlySpan<float> xFake,
            ReadOnlySpan<float> realScorePred,
            ReadOnlySpan<float> fakeScorePred,
            double timestepWeight = 1.0,
            bool normalize = true)
        {
            if (xFake.Length != realScorePred.Length || xFake.Length != fakeScorePred.Length)
            {
                return SynopResult<ScalarGradResult>.Err(
                    SynopStatus.ErrInvalidArg, "dmd_score_matching_grad length mismatch");
            }
            double loss = 0.0;
            float[] grads = xFake.Length > 0 ? new float[xFake.Length] : Array.Empty<float>();
            fixed (float* pX = xFake)
            fixed (float* pReal = realScorePred)
            fixed (float* pFake = fakeScorePred)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_dmd_score_matching_grad(
                    pX, pReal, pFake, (nuint)xFake.Length, timestepWeight, normalize, &loss, pGrads);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, grads))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> FakeScoreDenoisingLoss(
            ReadOnlySpan<float> fakeScorePred,
            ReadOnlySpan<float> target,
            double weight = 1.0)
        {
            if (fakeScorePred.Length != target.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "fake_score_denoising_loss length mismatch");
            }
            double loss = 0.0;
            fixed (float* pFake = fakeScorePred)
            fixed (float* pTgt = target)
            {
                uint st = NativeMethodsRl.synop_rl_fake_score_denoising_loss(
                    pFake, pTgt, (nuint)fakeScorePred.Length, weight, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> Dmd2GanCriticLoss(
            ReadOnlySpan<float> realLogits,
            ReadOnlySpan<float> fakeLogits)
        {
            if (realLogits.Length != fakeLogits.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "dmd2_gan_critic_loss length mismatch");
            }
            double loss = 0.0;
            fixed (float* pReal = realLogits)
            fixed (float* pFake = fakeLogits)
            {
                uint st = NativeMethodsRl.synop_rl_dmd2_gan_critic_loss(pReal, pFake, (nuint)realLogits.Length, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> Dmd2GanGeneratorLoss(ReadOnlySpan<float> fakeLogits)
        {
            double loss = 0.0;
            fixed (float* pFake = fakeLogits)
            {
                uint st = NativeMethodsRl.synop_rl_dmd2_gan_generator_loss(pFake, (nuint)fakeLogits.Length, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ScalarGradResult> DmdRegressionAnchorLoss(
            ReadOnlySpan<float> xFake,
            ReadOnlySpan<float> xAnchor,
            double weight = 1.0)
        {
            if (xFake.Length != xAnchor.Length)
            {
                return SynopResult<ScalarGradResult>.Err(
                    SynopStatus.ErrInvalidArg, "dmd_regression_anchor_loss length mismatch");
            }
            double loss = 0.0;
            float[] grads = xFake.Length > 0 ? new float[xFake.Length] : Array.Empty<float>();
            fixed (float* pFake = xFake)
            fixed (float* pAnc = xAnchor)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_dmd_regression_anchor_loss(
                    pFake, pAnc, (nuint)xFake.Length, weight, &loss, pGrads);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, grads))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ScalarGradResult> ScmConsistencyLoss(
            ReadOnlySpan<float> predT,
            ReadOnlySpan<float> targetTMinusDt,
            double huberC = 0.05,
            double weight = 1.0)
        {
            if (predT.Length != targetTMinusDt.Length)
            {
                return SynopResult<ScalarGradResult>.Err(
                    SynopStatus.ErrInvalidArg, "scm_consistency_loss length mismatch");
            }
            double loss = 0.0;
            float[] grads = predT.Length > 0 ? new float[predT.Length] : Array.Empty<float>();
            fixed (float* pPred = predT)
            fixed (float* pTgt = targetTMinusDt)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_scm_consistency_loss(
                    pPred, pTgt, (nuint)predT.Length, huberC, weight, &loss, pGrads);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, grads))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        // --- 5. Image / Video Diffusion & Flow RL + Audio LM RL ---

        public static unsafe SynopResult<PolicyLossResult> DdpoFlowGrpoLoss(
            ReadOnlySpan<float> newStepLogProbs,
            ReadOnlySpan<float> oldStepLogProbs,
            float advantage,
            ReadOnlySpan<float> refStepLogProbs = default,
            ReadOnlySpan<float> stepWeights = default,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04,
            KlKind klKind = KlKind.K3)
        {
            if (newStepLogProbs.Length != oldStepLogProbs.Length)
            {
                return SynopResult<PolicyLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "ddpo_flow_grpo_loss length mismatch");
            }
            if (!refStepLogProbs.IsEmpty && refStepLogProbs.Length != newStepLogProbs.Length)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "refStepLogProbs length mismatch");
            }
            if (!stepWeights.IsEmpty && stepWeights.Length != newStepLogProbs.Length)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "stepWeights length mismatch");
            }
            float[] grads = newStepLogProbs.Length > 0 ? new float[newStepLogProbs.Length] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            fixed (float* pNew = newStepLogProbs)
            fixed (float* pOld = oldStepLogProbs)
            fixed (float* pRef = refStepLogProbs)
            fixed (float* pSw = stepWeights)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_ddpo_flow_grpo_loss(
                    pNew,
                    pOld,
                    refStepLogProbs.IsEmpty ? null : pRef,
                    stepWeights.IsEmpty ? null : pSw,
                    (nuint)newStepLogProbs.Length,
                    advantage,
                    clipLow,
                    clipHigh,
                    klBeta,
                    (uint)klKind,
                    &raw,
                    pGrads);
                return st == 0u
                    ? SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads))
                    : SynopResult<PolicyLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<DiffusionDpoResult> DiffusionDpoLoss(
            ReadOnlySpan<float> modelPredW,
            ReadOnlySpan<float> targetW,
            ReadOnlySpan<float> refPredW,
            ReadOnlySpan<float> modelPredL,
            ReadOnlySpan<float> targetL,
            ReadOnlySpan<float> refPredL,
            double beta = 1000.0)
        {
            int n = modelPredW.Length;
            if (targetW.Length != n || refPredW.Length != n ||
                modelPredL.Length != n || targetL.Length != n || refPredL.Length != n)
            {
                return SynopResult<DiffusionDpoResult>.Err(
                    SynopStatus.ErrInvalidArg, "diffusion_dpo_loss length mismatch");
            }
            float[] wGrads = n > 0 ? new float[n] : Array.Empty<float>();
            float[] lGrads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlDiffusionDpoSummaryNative raw = default;
            fixed (float* pMw = modelPredW)
            fixed (float* pTw = targetW)
            fixed (float* pRw = refPredW)
            fixed (float* pMl = modelPredL)
            fixed (float* pTl = targetL)
            fixed (float* pRl = refPredL)
            fixed (float* pWg = wGrads)
            fixed (float* pLg = lGrads)
            {
                uint st = NativeMethodsRl.synop_rl_diffusion_dpo_loss(
                    pMw, pTw, pRw, pMl, pTl, pRl, (nuint)n, beta, &raw, pWg, pLg);
                return st == 0u
                    ? SynopResult<DiffusionDpoResult>.Ok(
                        new DiffusionDpoResult(new DiffusionDpoSummary(raw), wGrads, lGrads))
                    : SynopResult<DiffusionDpoResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ScalarGradResult> ReflDirectRewardLoss(
            float rewardScore,
            double rewardScale,
            ReadOnlySpan<float> modelPred,
            ReadOnlySpan<float> anchorPred = default,
            double anchorWeight = 0.0)
        {
            if (!anchorPred.IsEmpty && anchorPred.Length != modelPred.Length)
            {
                return SynopResult<ScalarGradResult>.Err(SynopStatus.ErrInvalidArg, "anchorPred length mismatch");
            }
            double loss = 0.0;
            float[] grads = modelPred.Length > 0 ? new float[modelPred.Length] : Array.Empty<float>();
            fixed (float* pMod = modelPred)
            fixed (float* pAnc = anchorPred)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_refl_direct_reward_loss(
                    rewardScore,
                    rewardScale,
                    pMod,
                    anchorPred.IsEmpty ? null : pAnc,
                    (nuint)modelPred.Length,
                    anchorWeight,
                    &loss,
                    pGrads);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, grads))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> VideoTemporalConsistencyLoss(
            ReadOnlySpan<float> flatFrameLatents,
            nuint numFrames,
            nuint frameDim,
            double firstOrderWeight = 0.1,
            double flickerWeight = 0.2)
        {
            if (checked((ulong)numFrames * (ulong)frameDim) != (ulong)flatFrameLatents.Length)
            {
                return SynopResult<double>.Err(
                    SynopStatus.ErrInvalidArg, "video_temporal_consistency_loss shape mismatch");
            }
            double loss = 0.0;
            fixed (float* pLat = flatFrameLatents)
            {
                uint st = NativeMethodsRl.synop_rl_video_temporal_consistency_loss(
                    pLat, numFrames, frameDim, firstOrderWeight, flickerWeight, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PolicyLossResult> RvqMultiCodebookGrpoLoss(
            ReadOnlySpan<float> newTextLp,
            ReadOnlySpan<float> oldTextLp,
            IReadOnlyList<float[]> newCodebooks,
            IReadOnlyList<float[]> oldCodebooks,
            double textWeight,
            ReadOnlySpan<double> codebookWeights,
            float advantage,
            ReadOnlySpan<float> refTextLp = default,
            IReadOnlyList<float[]>? refCodebooks = null,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04,
            KlKind klKind = KlKind.K3)
        {
            if (newCodebooks == null || oldCodebooks == null)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrNullPointer, "codebooks list is null");
            }
            int numCb = newCodebooks.Count;
            if (newTextLp.Length != oldTextLp.Length || numCb != oldCodebooks.Count || numCb != codebookWeights.Length)
            {
                return SynopResult<PolicyLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "rvq_multi_codebook_grpo_loss shape mismatch");
            }
            bool hasRefCb = refCodebooks != null && refCodebooks.Count > 0;
            if (hasRefCb && refCodebooks!.Count != numCb)
            {
                return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "refCodebooks count mismatch");
            }

            nuint[] cbLens = numCb > 0 ? new nuint[numCb] : Array.Empty<nuint>();
            int totalCb = 0;
            for (int q = 0; q < numCb; q++)
            {
                float[] ncb = newCodebooks[q] ?? Array.Empty<float>();
                float[] ocb = oldCodebooks[q] ?? Array.Empty<float>();
                if (ncb.Length != ocb.Length)
                {
                    return SynopResult<PolicyLossResult>.Err(SynopStatus.ErrInvalidArg, "codebook length mismatch");
                }
                if (hasRefCb)
                {
                    float[] rcb = refCodebooks![q] ?? Array.Empty<float>();
                    if (rcb.Length != ncb.Length)
                    {
                        return SynopResult<PolicyLossResult>.Err(
                            SynopStatus.ErrInvalidArg, "ref codebook length mismatch");
                    }
                }
                cbLens[q] = (nuint)ncb.Length;
                totalCb += ncb.Length;
            }

            float[] newCbFlat = totalCb > 0 ? new float[totalCb] : Array.Empty<float>();
            float[] oldCbFlat = totalCb > 0 ? new float[totalCb] : Array.Empty<float>();
            float[] refCbFlat = (hasRefCb && totalCb > 0) ? new float[totalCb] : Array.Empty<float>();
            int cursor = 0;
            for (int q = 0; q < numCb; q++)
            {
                float[] ncb = newCodebooks[q] ?? Array.Empty<float>();
                float[] ocb = oldCodebooks[q] ?? Array.Empty<float>();
                if (ncb.Length > 0)
                {
                    Array.Copy(ncb, 0, newCbFlat, cursor, ncb.Length);
                    Array.Copy(ocb, 0, oldCbFlat, cursor, ocb.Length);
                    if (hasRefCb)
                    {
                        Array.Copy(refCodebooks![q]!, 0, refCbFlat, cursor, ncb.Length);
                    }
                    cursor += ncb.Length;
                }
            }

            int totalGrads = newTextLp.Length + totalCb;
            float[] grads = totalGrads > 0 ? new float[totalGrads] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            nuint outGradsLen = 0;

            fixed (float* pNewTxt = newTextLp)
            fixed (float* pOldTxt = oldTextLp)
            fixed (float* pRefTxt = refTextLp)
            fixed (float* pNewCb = newCbFlat)
            fixed (float* pOldCb = oldCbFlat)
            fixed (float* pRefCb = refCbFlat)
            fixed (nuint* pCbLens = cbLens)
            fixed (double* pCbW = codebookWeights)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_rvq_multi_codebook_grpo_loss(
                    pNewTxt,
                    pOldTxt,
                    refTextLp.IsEmpty ? null : pRefTxt,
                    (nuint)newTextLp.Length,
                    pNewCb,
                    pOldCb,
                    hasRefCb ? pRefCb : null,
                    pCbLens,
                    (nuint)numCb,
                    textWeight,
                    pCbW,
                    advantage,
                    clipLow,
                    clipHigh,
                    klBeta,
                    (uint)klKind,
                    &raw,
                    pGrads,
                    (nuint)grads.Length,
                    &outGradsLen);
                if (st != 0u)
                {
                    return SynopResult<PolicyLossResult>.FromLastError(st);
                }
                int written = checked((int)outGradsLen);
                if (written != grads.Length)
                {
                    float[] trimmed = new float[written];
                    if (written > 0)
                    {
                        Array.Copy(grads, trimmed, written);
                    }
                    grads = trimmed;
                }
                return SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads));
            }
        }

        public static unsafe SynopResult<double> AudioTextAlignmentLoss(
            ReadOnlySpan<AlignmentSpan> spans,
            double minFramesPerTok = 1.0,
            double maxFramesPerTok = 10.0)
        {
            SynopRlAlignmentSpanNative[] nativeSpans = spans.Length > 0
                ? new SynopRlAlignmentSpanNative[spans.Length]
                : Array.Empty<SynopRlAlignmentSpanNative>();
            for (int i = 0; i < spans.Length; i++)
            {
                nativeSpans[i] = spans[i].ToNative();
            }
            double loss = 0.0;
            fixed (SynopRlAlignmentSpanNative* pSpans = nativeSpans)
            {
                uint st = NativeMethodsRl.synop_rl_audio_text_alignment_loss(
                    pSpans, (nuint)nativeSpans.Length, minFramesPerTok, maxFramesPerTok, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        // --- 6. Classic Control / Offline / World Model (DreamerV3) RL ---

        public static unsafe SynopResult<ScalarGradResult> SacCriticLoss(
            ReadOnlySpan<float> qPred,
            ReadOnlySpan<float> qTarget,
            ReadOnlySpan<float> isWeights = default)
        {
            if (qPred.Length != qTarget.Length)
            {
                return SynopResult<ScalarGradResult>.Err(SynopStatus.ErrInvalidArg, "sac_critic_loss length mismatch");
            }
            if (!isWeights.IsEmpty && isWeights.Length != qPred.Length)
            {
                return SynopResult<ScalarGradResult>.Err(SynopStatus.ErrInvalidArg, "isWeights length mismatch");
            }
            double loss = 0.0;
            float[] tdErrors = qPred.Length > 0 ? new float[qPred.Length] : Array.Empty<float>();
            fixed (float* pPred = qPred)
            fixed (float* pTgt = qTarget)
            fixed (float* pIw = isWeights)
            fixed (float* pTd = tdErrors)
            {
                uint st = NativeMethodsRl.synop_rl_sac_critic_loss(
                    pPred, pTgt, isWeights.IsEmpty ? null : pIw, (nuint)qPred.Length, &loss, pTd);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, tdErrors))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> SacActorLoss(
            ReadOnlySpan<float> logProbs,
            ReadOnlySpan<float> minQValues,
            double alpha)
        {
            if (logProbs.Length != minQValues.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "sac_actor_loss length mismatch");
            }
            double loss = 0.0;
            fixed (float* pLp = logProbs)
            fixed (float* pQ = minQValues)
            {
                uint st = NativeMethodsRl.synop_rl_sac_actor_loss(pLp, pQ, (nuint)logProbs.Length, alpha, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<SacAlphaSummary> SacAlphaLoss(
            double logAlpha,
            ReadOnlySpan<float> logProbs,
            double targetEntropy)
        {
            SynopRlSacAlphaSummaryNative raw = default;
            fixed (float* pLp = logProbs)
            {
                uint st = NativeMethodsRl.synop_rl_sac_alpha_loss(
                    logAlpha, pLp, (nuint)logProbs.Length, targetEntropy, &raw);
                return st == 0u
                    ? SynopResult<SacAlphaSummary>.Ok(new SacAlphaSummary(raw))
                    : SynopResult<SacAlphaSummary>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> Td3ActorLoss(ReadOnlySpan<float> q1Values)
        {
            double loss = 0.0;
            fixed (float* pQ = q1Values)
            {
                uint st = NativeMethodsRl.synop_rl_td3_actor_loss(pQ, (nuint)q1Values.Length, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ScalarGradResult> DoubleDqnHuberLoss(
            ReadOnlySpan<float> qTaken,
            ReadOnlySpan<float> targets,
            double delta = 1.0,
            ReadOnlySpan<float> isWeights = default)
        {
            if (qTaken.Length != targets.Length)
            {
                return SynopResult<ScalarGradResult>.Err(
                    SynopStatus.ErrInvalidArg, "double_dqn_huber_loss length mismatch");
            }
            if (!isWeights.IsEmpty && isWeights.Length != qTaken.Length)
            {
                return SynopResult<ScalarGradResult>.Err(SynopStatus.ErrInvalidArg, "isWeights length mismatch");
            }
            double loss = 0.0;
            float[] tdErrors = qTaken.Length > 0 ? new float[qTaken.Length] : Array.Empty<float>();
            fixed (float* pQ = qTaken)
            fixed (float* pT = targets)
            fixed (float* pIw = isWeights)
            fixed (float* pTd = tdErrors)
            {
                uint st = NativeMethodsRl.synop_rl_double_dqn_huber_loss(
                    pQ, pT, isWeights.IsEmpty ? null : pIw, (nuint)qTaken.Length, delta, &loss, pTd);
                return st == 0u
                    ? SynopResult<ScalarGradResult>.Ok(new ScalarGradResult(loss, tdErrors))
                    : SynopResult<ScalarGradResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> CqlConservativePenalty(
            ReadOnlySpan<float> flatQAllActions,
            nuint numSamples,
            nuint numActions,
            ReadOnlySpan<float> qDataset,
            double cqlAlpha = 1.0)
        {
            if (checked((ulong)numSamples * (ulong)numActions) != (ulong)flatQAllActions.Length ||
                (ulong)qDataset.Length != (ulong)numSamples)
            {
                return SynopResult<double>.Err(
                    SynopStatus.ErrInvalidArg, "cql_conservative_penalty shape mismatch");
            }
            double loss = 0.0;
            fixed (float* pAll = flatQAllActions)
            fixed (float* pDs = qDataset)
            {
                uint st = NativeMethodsRl.synop_rl_cql_conservative_penalty(
                    pAll, numSamples, numActions, pDs, cqlAlpha, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> IqlExpectileLoss(
            ReadOnlySpan<float> qValues,
            ReadOnlySpan<float> vValues,
            double tau = 0.7)
        {
            if (qValues.Length != vValues.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "iql_expectile_loss length mismatch");
            }
            double loss = 0.0;
            fixed (float* pQ = qValues)
            fixed (float* pV = vValues)
            {
                uint st = NativeMethodsRl.synop_rl_iql_expectile_loss(pQ, pV, (nuint)qValues.Length, tau, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<float[]> DreamerLambdaReturns(
            ReadOnlySpan<float> rewards,
            ReadOnlySpan<float> values,
            ReadOnlySpan<float> continues,
            double gamma = 0.99,
            double gaeLambda = 0.95)
        {
            if (rewards.Length != values.Length || rewards.Length != continues.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "dreamer_lambda_returns length mismatch");
            }
            float[] outRet = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (float* pRew = rewards)
            fixed (float* pVal = values)
            fixed (float* pCont = continues)
            fixed (float* pOut = outRet)
            {
                uint st = NativeMethodsRl.synop_rl_dreamer_lambda_returns(
                    pRew, pVal, pCont, (nuint)rewards.Length, gamma, gaeLambda, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(outRet)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> WorldDynamicsKlLoss(
            ReadOnlySpan<float> postLogProbs,
            ReadOnlySpan<float> priorLogProbs,
            double freeBits = 1.0)
        {
            if (postLogProbs.Length != priorLogProbs.Length)
            {
                return SynopResult<double>.Err(SynopStatus.ErrInvalidArg, "world_dynamics_kl_loss length mismatch");
            }
            double loss = 0.0;
            fixed (float* pPost = postLogProbs)
            fixed (float* pPrior = priorLogProbs)
            {
                uint st = NativeMethodsRl.synop_rl_world_dynamics_kl_loss(
                    pPost, pPrior, (nuint)postLogProbs.Length, freeBits, &loss);
                return st == 0u ? SynopResult<double>.Ok(loss) : SynopResult<double>.FromLastError(st);
            }
        }

        public static double Symlog(double x) => NativeMethodsRl.synop_rl_symlog(x);
        public static double Symexp(double x) => NativeMethodsRl.synop_rl_symexp(x);

        // --- 8. Full 141-Symbol RL Catalog ---

        public static unsafe SynopResult<RlCatalog> Catalog()
        {
            SynopRlCatalogNative raw = default;
            uint st = NativeMethodsRl.synop_rl_catalog(&raw);
            return st == 0u
                ? SynopResult<RlCatalog>.Ok(new RlCatalog(raw))
                : SynopResult<RlCatalog>.FromLastError(st);
        }

        // --- 11. RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO) ---

        public static unsafe SynopResult<CalibratedDecisionLossOutput> CalibratedDecisionLoss(
            ReadOnlySpan<double> candidateLogits,
            nuint targetClass,
            ProperScoringRule rule = ProperScoringRule.Hybrid,
            ReadOnlySpan<double> refLogits = default,
            double klCoef = 0.0,
            double temperature = 1.0)
        {
            if (!refLogits.IsEmpty && refLogits.Length != candidateLogits.Length)
            {
                return SynopResult<CalibratedDecisionLossOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "refLogits length must match candidateLogits length");
            }
            int n = candidateLogits.Length;
            double[] probs = n > 0 ? new double[n] : Array.Empty<double>();
            double[] dLogits = n > 0 ? new double[n] : Array.Empty<double>();
            SynopRlCalibratedLossResult raw = default;
            fixed (double* pLogits = candidateLogits)
            fixed (double* pRef = refLogits)
            fixed (double* pProbs = probs)
            fixed (double* pDLogits = dLogits)
            {
                uint st = NativeMethodsRl.synop_rl_calibrated_decision_loss(
                    pLogits,
                    refLogits.IsEmpty ? null : pRef,
                    (nuint)n,
                    targetClass,
                    (uint)rule,
                    klCoef,
                    temperature,
                    pProbs,
                    pDLogits,
                    &raw);
                return st == 0u
                    ? SynopResult<CalibratedDecisionLossOutput>.Ok(
                        new CalibratedDecisionLossOutput(new CalibratedLossSummary(raw), probs, dLogits))
                    : SynopResult<CalibratedDecisionLossOutput>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> RlcdReward(
            ReadOnlySpan<double> probs,
            nuint targetClass,
            ProperScoringRule rule = ProperScoringRule.Log)
        {
            double reward = 0.0;
            fixed (double* pProbs = probs)
            {
                uint st = NativeMethodsRl.synop_rl_rlcd_reward(
                    pProbs, (nuint)probs.Length, targetClass, (uint)rule, &reward);
                return st == 0u ? SynopResult<double>.Ok(reward) : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PolicyLossResult> PpoClipLossMasked(
            ReadOnlySpan<float> newLogp,
            ReadOnlySpan<float> oldLogp,
            ReadOnlySpan<float> advantages,
            ReadOnlySpan<float> mask,
            double clipEps = 0.2)
        {
            int n = newLogp.Length;
            if (oldLogp.Length != n || advantages.Length != n || mask.Length != n)
            {
                return SynopResult<PolicyLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "ppo_clip_loss_masked length mismatch");
            }
            float[] grads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            fixed (float* pNew = newLogp)
            fixed (float* pOld = oldLogp)
            fixed (float* pAdv = advantages)
            fixed (float* pMask = mask)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_ppo_clip_loss_masked(
                    pNew, pOld, pAdv, pMask, (nuint)n, clipEps, pGrads, &raw);
                return st == 0u
                    ? SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads))
                    : SynopResult<PolicyLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PolicyLossResult> CispoLossMasked(
            ReadOnlySpan<float> newLogp,
            ReadOnlySpan<float> oldLogp,
            ReadOnlySpan<float> advantages,
            ReadOnlySpan<float> mask,
            double clipEpsLow = 0.2,
            double clipEpsHigh = 0.28)
        {
            int n = newLogp.Length;
            if (oldLogp.Length != n || advantages.Length != n || mask.Length != n)
            {
                return SynopResult<PolicyLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "cispo_loss_masked length mismatch");
            }
            float[] grads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            fixed (float* pNew = newLogp)
            fixed (float* pOld = oldLogp)
            fixed (float* pAdv = advantages)
            fixed (float* pMask = mask)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_cispo_loss_masked(
                    pNew, pOld, pAdv, pMask, (nuint)n, clipEpsLow, clipEpsHigh, pGrads, &raw);
                return st == 0u
                    ? SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads))
                    : SynopResult<PolicyLossResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<PolicyLossResult> GspoLossMasked(
            ReadOnlySpan<float> newLogp,
            ReadOnlySpan<float> oldLogp,
            ReadOnlySpan<float> advantages,
            ReadOnlySpan<float> mask,
            ReadOnlySpan<nuint> seqLens,
            double clipEps = 0.2)
        {
            int n = newLogp.Length;
            if (oldLogp.Length != n || advantages.Length != n || mask.Length != n)
            {
                return SynopResult<PolicyLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "gspo_loss_masked length mismatch");
            }
            ulong total = 0UL;
            for (int i = 0; i < seqLens.Length; i++)
            {
                ulong sl = seqLens[i];
                if (sl > (ulong)n - total)
                {
                    return SynopResult<PolicyLossResult>.Err(
                        SynopStatus.ErrInvalidArg, "gspo_loss_masked seqLens sum mismatch");
                }
                total += sl;
            }
            if (seqLens.Length > 0 && total != (ulong)n)
            {
                return SynopResult<PolicyLossResult>.Err(
                    SynopStatus.ErrInvalidArg, "gspo_loss_masked seqLens sum mismatch");
            }
            float[] grads = n > 0 ? new float[n] : Array.Empty<float>();
            SynopRlPolicyLossSummaryNative raw = default;
            fixed (float* pNew = newLogp)
            fixed (float* pOld = oldLogp)
            fixed (float* pAdv = advantages)
            fixed (float* pMask = mask)
            fixed (nuint* pSeqLens = seqLens)
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_rl_gspo_loss_masked(
                    pNew, pOld, pAdv, pMask, pSeqLens, (nuint)seqLens.Length, clipEps, pGrads, &raw);
                return st == 0u
                    ? SynopResult<PolicyLossResult>.Ok(new PolicyLossResult(new PolicyLossSummary(raw), grads))
                    : SynopResult<PolicyLossResult>.FromLastError(st);
            }
        }

        // --- 12. Model-Agnostic Elastic Depth Distillation ---

        public static unsafe SynopResult<DepthDistillationOutput> DistillDepthStep(
            ReadOnlySpan<double> studentLogits,
            ReadOnlySpan<double> teacherLogits,
            uint studentDepth,
            uint teacherDepth,
            uint maxLoops,
            ReadOnlySpan<double> anchorLogits = default,
            long targetToken = -1L,
            double temperature = 1.0,
            DepthDistillationMode mode = DepthDistillationMode.Ladder,
            DepthDistillationDivergence divergence = DepthDistillationDivergence.ForwardKl,
            double klWeight = 1.0,
            double ceWeight = 0.0,
            double anchorKlWeight = 0.0,
            bool computeGradients = true)
        {
            if (teacherLogits.Length != studentLogits.Length)
            {
                return SynopResult<DepthDistillationOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "teacherLogits length must match studentLogits length");
            }
            if (!anchorLogits.IsEmpty && anchorLogits.Length != studentLogits.Length)
            {
                return SynopResult<DepthDistillationOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "anchorLogits length must match studentLogits length");
            }
            int n = studentLogits.Length;
            double[] grads = (computeGradients && n > 0) ? new double[n] : Array.Empty<double>();
            SynopDepthDistillationResult raw = default;
            fixed (double* pStudent = studentLogits)
            fixed (double* pTeacher = teacherLogits)
            fixed (double* pAnchor = anchorLogits)
            fixed (double* pGrads = grads)
            {
                uint st = NativeMethodsRl.synop_distill_depth_step(
                    pStudent,
                    pTeacher,
                    anchorLogits.IsEmpty ? null : pAnchor,
                    (nuint)n,
                    targetToken,
                    studentDepth,
                    teacherDepth,
                    maxLoops,
                    temperature,
                    (uint)mode,
                    (uint)divergence,
                    klWeight,
                    ceWeight,
                    anchorKlWeight,
                    (computeGradients && n > 0) ? pGrads : null,
                    &raw);
                return st == 0u
                    ? SynopResult<DepthDistillationOutput>.Ok(
                        new DepthDistillationOutput(new DepthDistillationSummary(raw), grads))
                    : SynopResult<DepthDistillationOutput>.FromLastError(st);
            }
        }

        // --- 13. Multimodal & Physical AI Distillation / RL Primitives ---

        public static unsafe SynopResult<MeanFlowStepOutput> MeanFlowStep(
            ReadOnlySpan<double> uPred,
            ReadOnlySpan<double> vT,
            ReadOnlySpan<double> jvpDuDt,
            double r,
            double t,
            double adaptiveP = 1.0,
            double adaptiveC = 1e-3,
            double? jvpClipNorm = null,
            bool computeVectors = true)
        {
            int dim = uPred.Length;
            if (vT.Length != dim || jvpDuDt.Length != dim)
            {
                return SynopResult<MeanFlowStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "mean_flow_step requires uPred, vT, and jvpDuDt to have equal length");
            }
            double[] uTarget = (computeVectors && dim > 0) ? new double[dim] : Array.Empty<double>();
            double[] dUPred = (computeVectors && dim > 0) ? new double[dim] : Array.Empty<double>();
            SynopMeanFlowResult raw = default;
            fixed (double* pU = uPred)
            fixed (double* pV = vT)
            fixed (double* pJvp = jvpDuDt)
            fixed (double* pOutTarget = uTarget)
            fixed (double* pOutGrad = dUPred)
            {
                uint st = NativeMethodsRl.synop_mean_flow_step(
                    uPred.IsEmpty ? null : pU,
                    vT.IsEmpty ? null : pV,
                    jvpDuDt.IsEmpty ? null : pJvp,
                    (nuint)dim,
                    r,
                    t,
                    adaptiveP,
                    adaptiveC,
                    jvpClipNorm.HasValue ? (byte)1 : (byte)0,
                    jvpClipNorm.GetValueOrDefault(0.0),
                    (computeVectors && dim > 0) ? pOutTarget : null,
                    (computeVectors && dim > 0) ? pOutGrad : null,
                    &raw);
                return st == 0u
                    ? SynopResult<MeanFlowStepOutput>.Ok(
                        new MeanFlowStepOutput(new MeanFlowResult(raw), uTarget, dUPred))
                    : SynopResult<MeanFlowStepOutput>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ShortcutScfmStepOutput> ShortcutScfmStep(
            ReadOnlySpan<double> s2d,
            ReadOnlySpan<double> s1,
            ReadOnlySpan<double> s2,
            double t,
            double stepSizeD,
            ReadOnlySpan<double> fmSBase = default,
            ReadOnlySpan<double> fmVTrue = default,
            ReadOnlySpan<double> cumulativeTarget = default,
            double scWeight = 1.0,
            double fmWeight = 1.0,
            double cumulativeWeight = 0.0,
            bool computeVectors = true)
        {
            int dim = s2d.Length;
            if (s1.Length != dim || s2.Length != dim)
            {
                return SynopResult<ShortcutScfmStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "shortcut_scfm_step requires s2d, s1, and s2 to have equal length");
            }
            if (!fmSBase.IsEmpty && fmSBase.Length != dim)
            {
                return SynopResult<ShortcutScfmStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "fmSBase length must match s2d length");
            }
            if (!fmVTrue.IsEmpty && fmVTrue.Length != dim)
            {
                return SynopResult<ShortcutScfmStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "fmVTrue length must match s2d length");
            }
            if (!cumulativeTarget.IsEmpty && cumulativeTarget.Length != dim)
            {
                return SynopResult<ShortcutScfmStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "cumulativeTarget length must match s2d length");
            }

            double[] sTarget = (computeVectors && dim > 0) ? new double[dim] : Array.Empty<double>();
            double[] dS2d = (computeVectors && dim > 0) ? new double[dim] : Array.Empty<double>();
            double[] dSBase = (computeVectors && dim > 0) ? new double[dim] : Array.Empty<double>();
            SynopShortcutScfmResult raw = default;

            fixed (double* pS2d = s2d)
            fixed (double* pS1 = s1)
            fixed (double* pS2 = s2)
            fixed (double* pFmBase = fmSBase)
            fixed (double* pFmV = fmVTrue)
            fixed (double* pCum = cumulativeTarget)
            fixed (double* pOutTarget = sTarget)
            fixed (double* pOutDS2d = dS2d)
            fixed (double* pOutDSBase = dSBase)
            {
                uint st = NativeMethodsRl.synop_shortcut_scfm_step(
                    s2d.IsEmpty ? null : pS2d,
                    s1.IsEmpty ? null : pS1,
                    s2.IsEmpty ? null : pS2,
                    (nuint)dim,
                    t,
                    stepSizeD,
                    fmSBase.IsEmpty ? null : pFmBase,
                    fmVTrue.IsEmpty ? null : pFmV,
                    cumulativeTarget.IsEmpty ? null : pCum,
                    scWeight,
                    fmWeight,
                    cumulativeWeight,
                    (computeVectors && dim > 0) ? pOutTarget : null,
                    (computeVectors && dim > 0) ? pOutDS2d : null,
                    (computeVectors && dim > 0) ? pOutDSBase : null,
                    &raw);
                return st == 0u
                    ? SynopResult<ShortcutScfmStepOutput>.Ok(
                        new ShortcutScfmStepOutput(new ShortcutScfmResult(raw), sTarget, dS2d, dSBase))
                    : SynopResult<ShortcutScfmStepOutput>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<GrpoGuardOutput> GrpoGuardRegulatedRatio(
            ReadOnlySpan<double> groupLogRatios,
            GrpoGuardConfig? config = null,
            bool computeVectors = true)
        {
            int n = groupLogRatios.Length;
            double[] normLr = (computeVectors && n > 0) ? new double[n] : Array.Empty<double>();
            double[] unclipped = (computeVectors && n > 0) ? new double[n] : Array.Empty<double>();
            double[] regulated = (computeVectors && n > 0) ? new double[n] : Array.Empty<double>();
            SynopGrpoGuardConfig cfgNative = config.HasValue ? config.Value.ToNative() : default;
            SynopGrpoGuardResult raw = default;

            fixed (double* pIn = groupLogRatios)
            fixed (double* pNorm = normLr)
            fixed (double* pUnclip = unclipped)
            fixed (double* pReg = regulated)
            {
                uint st = NativeMethodsRl.synop_grpo_guard_regulated_ratio(
                    groupLogRatios.IsEmpty ? null : pIn,
                    (nuint)n,
                    config.HasValue ? &cfgNative : null,
                    (computeVectors && n > 0) ? pNorm : null,
                    (computeVectors && n > 0) ? pUnclip : null,
                    (computeVectors && n > 0) ? pReg : null,
                    &raw);
                return st == 0u
                    ? SynopResult<GrpoGuardOutput>.Ok(
                        new GrpoGuardOutput(new GrpoGuardResult(raw), normLr, unclipped, regulated))
                    : SynopResult<GrpoGuardOutput>.FromLastError(st);
            }
        }

        private static void PackUtf8StringList(
            IReadOnlyList<string> words,
            out byte[] blob,
            out int[] offsets,
            out bool[] isNull)
        {
            int count = words.Count;
            if (count == 0)
            {
                blob = Array.Empty<byte>();
                offsets = Array.Empty<int>();
                isNull = Array.Empty<bool>();
                return;
            }
            offsets = new int[count];
            isNull = new bool[count];
            int totalBytes = 0;
            for (int i = 0; i < count; i++)
            {
                string? s = words[i];
                if (s == null)
                {
                    isNull[i] = true;
                }
                else
                {
                    totalBytes += (s.Length > 0 ? Encoding.UTF8.GetByteCount(s) : 0) + 1;
                }
            }
            blob = new byte[totalBytes > 0 ? totalBytes : 1];
            int cursor = 0;
            for (int i = 0; i < count; i++)
            {
                if (isNull[i])
                {
                    offsets[i] = -1;
                    continue;
                }
                offsets[i] = cursor;
                string s = words[i];
                if (s.Length > 0)
                {
                    cursor += Encoding.UTF8.GetBytes(s, 0, s.Length, blob, cursor);
                }
                blob[cursor++] = 0;
            }
        }

        public static unsafe SynopResult<double> NegativeWerReward(
            IReadOnlyList<string> referenceWords,
            IReadOnlyList<string> hypothesisWords)
        {
            if (referenceWords == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "referenceWords is null");
            }
            if (hypothesisWords == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "hypothesisWords is null");
            }

            int refCount = referenceWords.Count;
            int hypCount = hypothesisWords.Count;
            PackUtf8StringList(referenceWords, out byte[] refBlob, out int[] refOffsets, out bool[] refIsNull);
            PackUtf8StringList(hypothesisWords, out byte[] hypBlob, out int[] hypOffsets, out bool[] hypIsNull);

            IntPtr[] refPtrs = refCount > 0 ? new IntPtr[refCount] : Array.Empty<IntPtr>();
            IntPtr[] hypPtrs = hypCount > 0 ? new IntPtr[hypCount] : Array.Empty<IntPtr>();
            double reward = 0.0;

            fixed (byte* pRefBlob = refBlob)
            fixed (byte* pHypBlob = hypBlob)
            fixed (IntPtr* pRefPtrs = refPtrs)
            fixed (IntPtr* pHypPtrs = hypPtrs)
            {
                for (int i = 0; i < refCount; i++)
                {
                    refPtrs[i] = refIsNull[i] ? IntPtr.Zero : (IntPtr)(pRefBlob + refOffsets[i]);
                }
                for (int i = 0; i < hypCount; i++)
                {
                    hypPtrs[i] = hypIsNull[i] ? IntPtr.Zero : (IntPtr)(pHypBlob + hypOffsets[i]);
                }
                uint st = NativeMethodsRl.synop_negative_wer_reward(
                    refCount == 0 ? null : (byte**)pRefPtrs,
                    (nuint)refCount,
                    hypCount == 0 ? null : (byte**)pHypPtrs,
                    (nuint)hypCount,
                    &reward);
                return st == 0u
                    ? SynopResult<double>.Ok(reward)
                    : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ReinFlowStepOutput> ReinFlowStepLoss(
            ReadOnlySpan<double> muFlat,
            ReadOnlySpan<double> logSigmaFlat,
            ReadOnlySpan<double> nextActionsFlat,
            nuint numSteps,
            nuint actionDim,
            double oldLogProb,
            double advantage,
            double? refLogProb = null,
            ReinFlowConfig? config = null,
            bool computeGradients = true)
        {
            ulong totalU64;
            try
            {
                totalU64 = checked((ulong)numSteps * (ulong)actionDim);
            }
            catch (OverflowException)
            {
                return SynopResult<ReinFlowStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "numSteps * actionDim overflow");
            }
            if (totalU64 == 0UL || totalU64 > (ulong)int.MaxValue)
            {
                return SynopResult<ReinFlowStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "reinflow_step_loss requires positive numSteps and actionDim");
            }
            int total = (int)totalU64;
            if (muFlat.Length != total || logSigmaFlat.Length != total || nextActionsFlat.Length != total)
            {
                return SynopResult<ReinFlowStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "muFlat, logSigmaFlat, and nextActionsFlat must have length numSteps * actionDim");
            }

            int stepsInt = checked((int)numSteps);
            double[] perStepLps = computeGradients ? new double[stepsInt] : Array.Empty<double>();
            double[] dMu = computeGradients ? new double[total] : Array.Empty<double>();
            double[] dLs = computeGradients ? new double[total] : Array.Empty<double>();
            SynopReinFlowConfig cfgNative = config.HasValue ? config.Value.ToNative() : default;
            SynopReinFlowResult raw = default;

            fixed (double* pMu = muFlat)
            fixed (double* pLs = logSigmaFlat)
            fixed (double* pAct = nextActionsFlat)
            fixed (double* pStepLps = perStepLps)
            fixed (double* pDMu = dMu)
            fixed (double* pDLs = dLs)
            {
                uint st = NativeMethodsRl.synop_reinflow_step_loss(
                    pMu,
                    pLs,
                    pAct,
                    numSteps,
                    actionDim,
                    oldLogProb,
                    advantage,
                    refLogProb.HasValue ? (byte)1 : (byte)0,
                    refLogProb.GetValueOrDefault(0.0),
                    config.HasValue ? &cfgNative : null,
                    computeGradients ? pStepLps : null,
                    computeGradients ? pDMu : null,
                    computeGradients ? pDLs : null,
                    &raw);
                return st == 0u
                    ? SynopResult<ReinFlowStepOutput>.Ok(
                        new ReinFlowStepOutput(new ReinFlowResult(raw), perStepLps, dMu, dLs))
                    : SynopResult<ReinFlowStepOutput>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<FqlStepOutput> FqlStep(
            ReadOnlySpan<double> vPred,
            ReadOnlySpan<double> a0Noise,
            ReadOnlySpan<double> a1Data,
            ReadOnlySpan<double> a1Step,
            ReadOnlySpan<double> aFlowSg,
            ReadOnlySpan<double> dQDa,
            double qPred,
            double reward,
            bool done,
            double nextTargetQ,
            double q1Step,
            FqlConfig? config = null,
            bool computeGradients = true)
        {
            int dim = vPred.Length;
            if (a0Noise.Length != dim || a1Data.Length != dim ||
                a1Step.Length != dim || aFlowSg.Length != dim || dQDa.Length != dim)
            {
                return SynopResult<FqlStepOutput>.Err(
                    SynopStatus.ErrInvalidArg,
                    "fql_step requires all 6 action vectors to have equal length");
            }

            double[] dVPred = (computeGradients && dim > 0) ? new double[dim] : Array.Empty<double>();
            double[] dA1Step = (computeGradients && dim > 0) ? new double[dim] : Array.Empty<double>();
            SynopFqlConfig cfgNative = config.HasValue ? config.Value.ToNative() : default;
            SynopFqlResult raw = default;

            fixed (double* pVP = vPred)
            fixed (double* pA0 = a0Noise)
            fixed (double* pA1 = a1Data)
            fixed (double* pA1S = a1Step)
            fixed (double* pAF = aFlowSg)
            fixed (double* pDQ = dQDa)
            fixed (double* pOutDVP = dVPred)
            fixed (double* pOutDA1S = dA1Step)
            {
                uint st = NativeMethodsRl.synop_fql_step(
                    vPred.IsEmpty ? null : pVP,
                    a0Noise.IsEmpty ? null : pA0,
                    a1Data.IsEmpty ? null : pA1,
                    a1Step.IsEmpty ? null : pA1S,
                    aFlowSg.IsEmpty ? null : pAF,
                    dQDa.IsEmpty ? null : pDQ,
                    (nuint)dim,
                    qPred,
                    reward,
                    done ? (byte)1 : (byte)0,
                    nextTargetQ,
                    q1Step,
                    config.HasValue ? &cfgNative : null,
                    (computeGradients && dim > 0) ? pOutDVP : null,
                    (computeGradients && dim > 0) ? pOutDA1S : null,
                    &raw);
                return st == 0u
                    ? SynopResult<FqlStepOutput>.Ok(
                        new FqlStepOutput(new FqlResult(raw), dVPred, dA1Step))
                    : SynopResult<FqlStepOutput>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 7. Replay Buffers & Sampled Batches (3 IDisposable Handles)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopReplayBatchHandle`.</summary>
    public sealed class ReplayBatch : IDisposable
    {
        private IntPtr _handle;

        internal ReplayBatch(IntPtr rawHandle)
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

        ~ReplayBatch()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_replay_batch_free(h);
            }
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsRl.synop_rl_replay_batch_len(_handle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<ReplayTransitionInfo> ItemInfo(nuint index)
        {
            SynopRlReplayTransitionInfoNative raw = default;
            uint st = NativeMethodsRl.synop_rl_replay_batch_item_info(_handle, index, &raw);
            return st == 0u
                ? SynopResult<ReplayTransitionInfo>.Ok(new ReplayTransitionInfo(raw))
                : SynopResult<ReplayTransitionInfo>.FromLastError(st);
        }

        public unsafe SynopUnitResult CopyObs(nuint index, Span<float> dst)
        {
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsRl.synop_rl_replay_batch_copy_obs(_handle, index, pDst, (nuint)dst.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult CopyAction(nuint index, Span<float> dst)
        {
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsRl.synop_rl_replay_batch_copy_action(_handle, index, pDst, (nuint)dst.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult CopyNextObs(nuint index, Span<float> dst)
        {
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsRl.synop_rl_replay_batch_copy_next_obs(_handle, index, pDst, (nuint)dst.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopResult<float[]> ObsAt(nuint index)
        {
            SynopResult<ReplayTransitionInfo> infoRes = ItemInfo(index);
            if (infoRes.IsErr) return SynopResult<float[]>.Err(infoRes.Error);
            int n = checked((int)infoRes.Value.ObsLen);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            if (n > 0)
            {
                SynopUnitResult copyRes = CopyObs(index, buf);
                if (copyRes.IsErr) return SynopResult<float[]>.Err(copyRes.Error);
            }
            return SynopResult<float[]>.Ok(buf);
        }

        public SynopResult<float[]> ActionAt(nuint index)
        {
            SynopResult<ReplayTransitionInfo> infoRes = ItemInfo(index);
            if (infoRes.IsErr) return SynopResult<float[]>.Err(infoRes.Error);
            int n = checked((int)infoRes.Value.ActionLen);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            if (n > 0)
            {
                SynopUnitResult copyRes = CopyAction(index, buf);
                if (copyRes.IsErr) return SynopResult<float[]>.Err(copyRes.Error);
            }
            return SynopResult<float[]>.Ok(buf);
        }

        public SynopResult<float[]> NextObsAt(nuint index)
        {
            SynopResult<ReplayTransitionInfo> infoRes = ItemInfo(index);
            if (infoRes.IsErr) return SynopResult<float[]>.Err(infoRes.Error);
            int n = checked((int)infoRes.Value.NextObsLen);
            float[] buf = n > 0 ? new float[n] : Array.Empty<float>();
            if (n > 0)
            {
                SynopUnitResult copyRes = CopyNextObs(index, buf);
                if (copyRes.IsErr) return SynopResult<float[]>.Err(copyRes.Error);
            }
            return SynopResult<float[]>.Ok(buf);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopUniformReplayBufferHandle`.</summary>
    public sealed class UniformReplayBuffer : IDisposable
    {
        private IntPtr _handle;

        internal UniformReplayBuffer(IntPtr rawHandle)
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

        ~UniformReplayBuffer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_uniform_replay_free(h);
            }
        }

        public static unsafe SynopResult<UniformReplayBuffer> Create(nuint capacity, ulong seed = 42ul)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_uniform_replay_new(capacity, seed, &raw);
            return st == 0u
                ? SynopResult<UniformReplayBuffer>.Ok(new UniformReplayBuffer(raw))
                : SynopResult<UniformReplayBuffer>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Capacity()
        {
            nuint cap = 0;
            uint st = NativeMethodsRl.synop_rl_uniform_replay_capacity(_handle, &cap);
            return st == 0u ? SynopResult<nuint>.Ok(cap) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsRl.synop_rl_uniform_replay_len(_handle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopUnitResult Push(
            ReadOnlySpan<float> obs,
            ReadOnlySpan<float> action,
            float reward,
            ReadOnlySpan<float> nextObs,
            bool terminated = false,
            bool truncated = false,
            float logProb = 0.0f,
            float value = 0.0f)
        {
            fixed (float* pObs = obs)
            fixed (float* pAct = action)
            fixed (float* pNext = nextObs)
            {
                uint st = NativeMethodsRl.synop_rl_uniform_replay_push(
                    _handle,
                    pObs,
                    (nuint)obs.Length,
                    pAct,
                    (nuint)action.Length,
                    reward,
                    pNext,
                    (nuint)nextObs.Length,
                    terminated,
                    truncated,
                    logProb,
                    value);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<ReplayBatch> Sample(nuint batchSize)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_uniform_replay_sample(_handle, batchSize, &raw);
            return st == 0u
                ? SynopResult<ReplayBatch>.Ok(new ReplayBatch(raw))
                : SynopResult<ReplayBatch>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopPrioritizedReplayBufferHandle`.</summary>
    public sealed class PrioritizedReplayBuffer : IDisposable
    {
        private IntPtr _handle;

        internal PrioritizedReplayBuffer(IntPtr rawHandle)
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

        ~PrioritizedReplayBuffer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_prioritized_replay_free(h);
            }
        }

        public static unsafe SynopResult<PrioritizedReplayBuffer> Create(
            nuint capacity,
            double alpha = 0.6,
            double beta = 0.4,
            ulong seed = 42ul)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_prioritized_replay_new(capacity, alpha, beta, seed, &raw);
            return st == 0u
                ? SynopResult<PrioritizedReplayBuffer>.Ok(new PrioritizedReplayBuffer(raw))
                : SynopResult<PrioritizedReplayBuffer>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Capacity()
        {
            nuint cap = 0;
            uint st = NativeMethodsRl.synop_rl_prioritized_replay_capacity(_handle, &cap);
            return st == 0u ? SynopResult<nuint>.Ok(cap) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsRl.synop_rl_prioritized_replay_len(_handle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        public SynopUnitResult SetBeta(double beta)
        {
            uint st = NativeMethodsRl.synop_rl_prioritized_replay_set_beta(_handle, beta);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopUnitResult Push(
            ReadOnlySpan<float> obs,
            ReadOnlySpan<float> action,
            float reward,
            ReadOnlySpan<float> nextObs,
            bool terminated = false,
            bool truncated = false,
            float logProb = 0.0f,
            float value = 0.0f)
        {
            fixed (float* pObs = obs)
            fixed (float* pAct = action)
            fixed (float* pNext = nextObs)
            {
                uint st = NativeMethodsRl.synop_rl_prioritized_replay_push(
                    _handle,
                    pObs,
                    (nuint)obs.Length,
                    pAct,
                    (nuint)action.Length,
                    reward,
                    pNext,
                    (nuint)nextObs.Length,
                    terminated,
                    truncated,
                    logProb,
                    value);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<ReplayBatch> Sample(nuint batchSize)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_prioritized_replay_sample(_handle, batchSize, &raw);
            return st == 0u
                ? SynopResult<ReplayBatch>.Ok(new ReplayBatch(raw))
                : SynopResult<ReplayBatch>.FromLastError(st);
        }

        public unsafe SynopUnitResult UpdatePriorities(
            ReadOnlySpan<ulong> indices,
            ReadOnlySpan<float> tdErrors)
        {
            if (indices.Length != tdErrors.Length)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg, "update_priorities length mismatch"));
            }
            fixed (ulong* pIdx = indices)
            fixed (float* pTd = tdErrors)
            {
                uint st = NativeMethodsRl.synop_rl_prioritized_replay_update_priorities(
                    _handle, pIdx, pTd, (nuint)indices.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 9. Live Estimators & Adapters (7 IDisposable Handles)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopGrpoNormalizerHandle`.</summary>
    public sealed class GrpoGroupNormalizer : IDisposable
    {
        private IntPtr _handle;

        internal GrpoGroupNormalizer(IntPtr rawHandle)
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

        ~GrpoGroupNormalizer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_grpo_normalizer_free(h);
            }
        }

        public static unsafe SynopResult<GrpoGroupNormalizer> Create(bool scaleByStd = true, double eps = 1e-6)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_grpo_normalizer_new(scaleByStd, eps, &raw);
            return st == 0u
                ? SynopResult<GrpoGroupNormalizer>.Ok(new GrpoGroupNormalizer(raw))
                : SynopResult<GrpoGroupNormalizer>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> Compute(
            ReadOnlySpan<ulong> groupIds,
            ReadOnlySpan<float> rewards)
        {
            if (groupIds.Length != rewards.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "GrpoGroupNormalizer length mismatch");
            }
            float[] outAdv = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (ulong* pGids = groupIds)
            fixed (float* pRew = rewards)
            fixed (float* pOut = outAdv)
            {
                uint st = NativeMethodsRl.synop_rl_grpo_normalizer_compute(
                    _handle, pGids, pRew, (nuint)rewards.Length, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(outAdv)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopRlooEstimatorHandle`.</summary>
    public sealed class RlooEstimator : IDisposable
    {
        private IntPtr _handle;

        internal RlooEstimator(IntPtr rawHandle)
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

        ~RlooEstimator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_rloo_estimator_free(h);
            }
        }

        public static unsafe SynopResult<RlooEstimator> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_rloo_estimator_new(&raw);
            return st == 0u
                ? SynopResult<RlooEstimator>.Ok(new RlooEstimator(raw))
                : SynopResult<RlooEstimator>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> Compute(
            ReadOnlySpan<ulong> groupIds,
            ReadOnlySpan<float> rewards)
        {
            if (groupIds.Length != rewards.Length)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "RlooEstimator length mismatch");
            }
            float[] outAdv = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (ulong* pGids = groupIds)
            fixed (float* pRew = rewards)
            fixed (float* pOut = outAdv)
            {
                uint st = NativeMethodsRl.synop_rl_rloo_estimator_compute(
                    _handle, pGids, pRew, (nuint)rewards.Length, pOut);
                return st == 0u
                    ? SynopResult<float[]>.Ok(outAdv)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopGaeEstimatorHandle`.</summary>
    public sealed class GaeEstimator : IDisposable
    {
        private IntPtr _handle;

        internal GaeEstimator(IntPtr rawHandle)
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

        ~GaeEstimator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_gae_estimator_free(h);
            }
        }

        public static unsafe SynopResult<GaeEstimator> Create(
            double gamma = 0.99,
            double gaeLambda = 0.95,
            bool normalize = true)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_gae_estimator_new(gamma, gaeLambda, normalize, &raw);
            return st == 0u
                ? SynopResult<GaeEstimator>.Ok(new GaeEstimator(raw))
                : SynopResult<GaeEstimator>.FromLastError(st);
        }

        public unsafe SynopResult<GaeResult> Compute(
            ReadOnlySpan<float> rewards,
            ReadOnlySpan<float> values,
            ReadOnlySpan<byte> dones,
            float lastValue = 0.0f)
        {
            if (rewards.Length != values.Length || rewards.Length != dones.Length)
            {
                return SynopResult<GaeResult>.Err(SynopStatus.ErrInvalidArg, "GaeEstimator length mismatch");
            }
            float[] adv = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            float[] ret = rewards.Length > 0 ? new float[rewards.Length] : Array.Empty<float>();
            fixed (float* pRew = rewards)
            fixed (float* pVal = values)
            fixed (byte* pDon = dones)
            fixed (float* pAdv = adv)
            fixed (float* pRet = ret)
            {
                uint st = NativeMethodsRl.synop_rl_gae_estimator_compute(
                    _handle, pRew, pVal, pDon, (nuint)rewards.Length, lastValue, pAdv, pRet);
                return st == 0u
                    ? SynopResult<GaeResult>.Ok(new GaeResult(adv, ret))
                    : SynopResult<GaeResult>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopNoOpWeightSyncHandle`.</summary>
    public sealed class NoOpWeightSync : IDisposable
    {
        private IntPtr _handle;

        internal NoOpWeightSync(IntPtr rawHandle)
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

        ~NoOpWeightSync()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_noop_weight_sync_free(h);
            }
        }

        public static unsafe SynopResult<NoOpWeightSync> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_noop_weight_sync_new(&raw);
            return st == 0u
                ? SynopResult<NoOpWeightSync>.Ok(new NoOpWeightSync(raw))
                : SynopResult<NoOpWeightSync>.FromLastError(st);
        }

        public unsafe SynopResult<WeightSyncReceipt> SyncWeights(ulong generation, nuint paramCount)
        {
            SynopRlWeightSyncReceiptNative raw = default;
            uint st = NativeMethodsRl.synop_rl_noop_weight_sync_sync(_handle, generation, null, paramCount, &raw);
            return st == 0u
                ? SynopResult<WeightSyncReceipt>.Ok(WeightSyncReceipt.FromNative(raw))
                : SynopResult<WeightSyncReceipt>.FromLastError(st);
        }

        public unsafe SynopResult<WeightSyncReceipt> SyncWeights(
            ulong generation,
            IReadOnlyList<string> paramNames)
        {
            if (paramNames == null)
            {
                return SynopResult<WeightSyncReceipt>.Err(SynopStatus.ErrNullPointer, "paramNames is null");
            }
            int count = paramNames.Count;
            if (count == 0)
            {
                return SyncWeights(generation, 0);
            }
            int totalBytes = 0;
            for (int i = 0; i < count; i++)
            {
                string s = paramNames[i] ?? string.Empty;
                totalBytes += (s.Length > 0 ? Encoding.UTF8.GetByteCount(s) : 0) + 1;
            }
            byte[] blob = new byte[totalBytes];
            int[] offsets = new int[count];
            int cursor = 0;
            for (int i = 0; i < count; i++)
            {
                offsets[i] = cursor;
                string s = paramNames[i] ?? string.Empty;
                if (s.Length > 0)
                {
                    cursor += Encoding.UTF8.GetBytes(s, 0, s.Length, blob, cursor);
                }
                blob[cursor++] = 0;
            }
            IntPtr[] ptrs = new IntPtr[count];
            SynopRlWeightSyncReceiptNative raw = default;
            fixed (byte* pBlob = blob)
            fixed (IntPtr* pPtrs = ptrs)
            {
                for (int i = 0; i < count; i++)
                {
                    ptrs[i] = (IntPtr)(pBlob + offsets[i]);
                }
                uint st = NativeMethodsRl.synop_rl_noop_weight_sync_sync(
                    _handle, generation, (byte**)pPtrs, (nuint)count, &raw);
                return st == 0u
                    ? SynopResult<WeightSyncReceipt>.Ok(WeightSyncReceipt.FromNative(raw))
                    : SynopResult<WeightSyncReceipt>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopCachedRefPolicyHandle`.</summary>
    public sealed class CachedRefPolicy : IDisposable
    {
        private IntPtr _handle;

        internal CachedRefPolicy(IntPtr rawHandle)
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

        ~CachedRefPolicy()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_cached_ref_policy_free(h);
            }
        }

        public static unsafe SynopResult<CachedRefPolicy> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_cached_ref_policy_new(&raw);
            return st == 0u
                ? SynopResult<CachedRefPolicy>.Ok(new CachedRefPolicy(raw))
                : SynopResult<CachedRefPolicy>.FromLastError(st);
        }

        public unsafe SynopUnitResult InsertTokenSample(
            ulong sampleId,
            ulong groupId,
            ReadOnlySpan<uint> promptIds,
            ReadOnlySpan<uint> responseIds,
            ReadOnlySpan<float> oldLogProbs,
            ReadOnlySpan<float> refLogProbs = default)
        {
            if (!refLogProbs.IsEmpty && refLogProbs.Length != oldLogProbs.Length)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg, "CachedRefPolicy refLogProbs length mismatch"));
            }
            fixed (uint* pPrompt = promptIds)
            fixed (uint* pResp = responseIds)
            fixed (float* pOld = oldLogProbs)
            fixed (float* pRef = refLogProbs)
            {
                uint st = NativeMethodsRl.synop_rl_cached_ref_policy_insert_token_sample(
                    _handle,
                    sampleId,
                    groupId,
                    pPrompt,
                    (nuint)promptIds.Length,
                    pResp,
                    (nuint)responseIds.Length,
                    pOld,
                    refLogProbs.IsEmpty ? null : pRef,
                    (nuint)oldLogProbs.Length);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsRl.synop_rl_cached_ref_policy_len(_handle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> Lookup(ulong sampleId)
        {
            nuint len = 0;
            uint st = NativeMethodsRl.synop_rl_cached_ref_policy_lookup(_handle, sampleId, null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<float[]>.FromLastError(st);
            }
            int count = checked((int)len);
            if (count == 0)
            {
                return SynopResult<float[]>.Ok(Array.Empty<float>());
            }
            float[] outVals = new float[count];
            fixed (float* pOut = outVals)
            {
                nuint copied = 0;
                st = NativeMethodsRl.synop_rl_cached_ref_policy_lookup(
                    _handle, sampleId, pOut, (nuint)outVals.Length, &copied);
                if (st != 0u)
                {
                    return SynopResult<float[]>.FromLastError(st);
                }
                return SynopResult<float[]>.Ok(outVals);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopCompositeRewardHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class CompositeReward : IDisposable
    {
        private IntPtr _handle;

        internal CompositeReward(IntPtr rawHandle)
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

        ~CompositeReward()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_composite_reward_free(h);
            }
        }

        public static unsafe SynopResult<CompositeReward> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_composite_reward_new(&raw);
            return st == 0u
                ? SynopResult<CompositeReward>.Ok(new CompositeReward(raw))
                : SynopResult<CompositeReward>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsRl.synop_rl_composite_reward_len(_handle, &len);
            return st == 0u ? SynopResult<nuint>.Ok(len) : SynopResult<nuint>.FromLastError(st);
        }

        /// <summary>Registers a managed reward callback owned for the lifetime of this `CompositeReward` via `GCHandle`.</summary>
        public unsafe SynopUnitResult Add(string name, float weight, RewardSampleCallback callback)
        {
            if (name == null || callback == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "name or callback is null"));
            }
            byte[] nameBytes = RlMarshal.EncodeUtf8Z(name);
            GCHandle gc = GCHandle.Alloc(callback);
            fixed (byte* pName = nameBytes)
            {
                uint st = NativeMethodsRl.synop_rl_composite_reward_add_fn(
                    _handle,
                    pName,
                    weight,
                    RlCallbackTrampolines.CompositeRewardSample,
                    GCHandle.ToIntPtr(gc),
                    RlCallbackTrampolines.DropGcHandle);
                if (st != 0u)
                {
                    // Rust CxxCallbackOwner starts disarmed and drops without calling drop_fn on error.
                    gc.Free();
                    return SynopUnitResult.FromLastError(st);
                }
                return SynopUnitResult.Ok();
            }
        }

        public unsafe SynopResult<float[]> Score(IReadOnlyList<TokenRolloutSample> samples)
        {
            if (samples == null)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrNullPointer, "samples is null");
            }
            int count = samples.Count;
            ulong[] sids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            ulong[] gids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            nuint[] plens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] rlens = count > 0 ? new nuint[count] : Array.Empty<nuint>();

            int pTotal = 0;
            int rTotal = 0;
            bool hasOlp = false;
            for (int i = 0; i < count; i++)
            {
                TokenRolloutSample s = samples[i];
                uint[] pIds = s.PromptIds ?? Array.Empty<uint>();
                uint[] rIds = s.ResponseIds ?? Array.Empty<uint>();
                pTotal += pIds.Length;
                rTotal += rIds.Length;
                if (s.OldLogProbs != null && s.OldLogProbs.Length > 0)
                {
                    hasOlp = true;
                }
            }

            uint[] pFlat = pTotal > 0 ? new uint[pTotal] : Array.Empty<uint>();
            uint[] rFlat = rTotal > 0 ? new uint[rTotal] : Array.Empty<uint>();
            nuint[] olens = hasOlp && count > 0 ? new nuint[count] : Array.Empty<nuint>();
            int oTotal = 0;
            if (hasOlp)
            {
                for (int i = 0; i < count; i++)
                {
                    TokenRolloutSample s = samples[i];
                    int ol = (s.OldLogProbs != null && s.OldLogProbs.Length > 0)
                        ? s.OldLogProbs.Length
                        : (s.ResponseIds == null ? 0 : s.ResponseIds.Length);
                    olens[i] = (nuint)ol;
                    oTotal += ol;
                }
            }
            float[] oFlat = (hasOlp && oTotal > 0) ? new float[oTotal] : Array.Empty<float>();

            int pCur = 0;
            int rCur = 0;
            int oCur = 0;
            for (int i = 0; i < count; i++)
            {
                TokenRolloutSample s = samples[i];
                sids[i] = s.SampleId;
                gids[i] = s.GroupId;
                uint[] pIds = s.PromptIds ?? Array.Empty<uint>();
                uint[] rIds = s.ResponseIds ?? Array.Empty<uint>();
                plens[i] = (nuint)pIds.Length;
                rlens[i] = (nuint)rIds.Length;
                if (pIds.Length > 0)
                {
                    Array.Copy(pIds, 0, pFlat, pCur, pIds.Length);
                    pCur += pIds.Length;
                }
                if (rIds.Length > 0)
                {
                    Array.Copy(rIds, 0, rFlat, rCur, rIds.Length);
                    rCur += rIds.Length;
                }
                if (hasOlp)
                {
                    int ol = checked((int)olens[i]);
                    if (s.OldLogProbs != null && s.OldLogProbs.Length > 0)
                    {
                        Array.Copy(s.OldLogProbs, 0, oFlat, oCur, ol);
                    }
                    oCur += ol;
                }
            }

            float[] scores = count > 0 ? new float[count] : Array.Empty<float>();
            fixed (ulong* pSids = sids)
            fixed (ulong* pGids = gids)
            fixed (uint* pPFlat = pFlat)
            fixed (nuint* pPLens = plens)
            fixed (uint* pRFlat = rFlat)
            fixed (nuint* pRLens = rlens)
            fixed (float* pOFlat = oFlat)
            fixed (nuint* pOLens = olens)
            fixed (float* pScores = scores)
            {
                uint st = NativeMethodsRl.synop_rl_composite_reward_score_tokens(
                    _handle,
                    pSids,
                    pGids,
                    pPFlat,
                    pPLens,
                    pRFlat,
                    pRLens,
                    hasOlp ? pOFlat : null,
                    hasOlp ? pOLens : null,
                    (nuint)count,
                    pScores);
                return st == 0u
                    ? SynopResult<float[]>.Ok(scores)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopSyncVecEnvHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class SyncVecEnv : IDisposable
    {
        private IntPtr _handle;

        internal SyncVecEnv(IntPtr rawHandle)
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

        ~SyncVecEnv()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_sync_vec_env_free(h);
            }
        }

        public static unsafe SynopResult<SyncVecEnv> Create(
            nuint numEnvs,
            nuint obsDim,
            nuint actionDim,
            EnvResetCallback resetCallback,
            EnvStepCallback stepCallback)
        {
            if (resetCallback == null || stepCallback == null)
            {
                return SynopResult<SyncVecEnv>.Err(SynopStatus.ErrNullPointer, "resetCallback or stepCallback is null");
            }
            VecEnvCallbackBundle bundle = new VecEnvCallbackBundle(resetCallback, stepCallback);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_sync_vec_env_new(
                numEnvs,
                obsDim,
                actionDim,
                RlCallbackTrampolines.VecEnvReset,
                RlCallbackTrampolines.VecEnvStep,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<SyncVecEnv>.FromLastError(st);
            }
            return SynopResult<SyncVecEnv>.Ok(new SyncVecEnv(raw));
        }

        public unsafe SynopResult<nuint> NumEnvs()
        {
            nuint n = 0;
            uint st = NativeMethodsRl.synop_rl_sync_vec_env_num_envs(_handle, &n);
            return st == 0u ? SynopResult<nuint>.Ok(n) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ObsDim()
        {
            nuint d = 0;
            uint st = NativeMethodsRl.synop_rl_sync_vec_env_obs_dim(_handle, &d);
            return st == 0u ? SynopResult<nuint>.Ok(d) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ActionDim()
        {
            nuint d = 0;
            uint st = NativeMethodsRl.synop_rl_sync_vec_env_action_dim(_handle, &d);
            return st == 0u ? SynopResult<nuint>.Ok(d) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> ResetAll(ulong? seed = null)
        {
            SynopResult<nuint> nRes = NumEnvs();
            if (nRes.IsErr) return SynopResult<float[]>.Err(nRes.Error);
            SynopResult<nuint> dRes = ObsDim();
            if (dRes.IsErr) return SynopResult<float[]>.Err(dRes.Error);

            int total = checked((int)((ulong)nRes.Value * (ulong)dRes.Value));
            float[] obs = total > 0 ? new float[total] : Array.Empty<float>();
            fixed (float* pObs = obs)
            {
                uint st = NativeMethodsRl.synop_rl_sync_vec_env_reset_all(
                    _handle,
                    seed.HasValue,
                    seed.GetValueOrDefault(0ul),
                    pObs,
                    (nuint)obs.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(obs)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        public unsafe SynopResult<VecEnvStepResult> StepAll(ReadOnlySpan<float> actionsFlat)
        {
            SynopResult<nuint> nRes = NumEnvs();
            if (nRes.IsErr) return SynopResult<VecEnvStepResult>.Err(nRes.Error);
            SynopResult<nuint> dRes = ObsDim();
            if (dRes.IsErr) return SynopResult<VecEnvStepResult>.Err(dRes.Error);

            int n = checked((int)nRes.Value);
            int totalObs = checked((int)((ulong)nRes.Value * (ulong)dRes.Value));
            float[] obs = totalObs > 0 ? new float[totalObs] : Array.Empty<float>();
            SynopRlEnvStepInfoNative[] rawSteps = n > 0
                ? new SynopRlEnvStepInfoNative[n]
                : Array.Empty<SynopRlEnvStepInfoNative>();
            fixed (float* pAct = actionsFlat)
            fixed (float* pObs = obs)
            fixed (SynopRlEnvStepInfoNative* pSteps = rawSteps)
            {
                uint st = NativeMethodsRl.synop_rl_sync_vec_env_step_all(
                    _handle,
                    pAct,
                    (nuint)actionsFlat.Length,
                    pObs,
                    (nuint)obs.Length,
                    pSteps,
                    (nuint)rawSteps.Length);
                if (st != 0u)
                {
                    return SynopResult<VecEnvStepResult>.FromLastError(st);
                }
                EnvStepInfo[] steps = new EnvStepInfo[n];
                for (int i = 0; i < n; i++)
                {
                    steps[i] = new EnvStepInfo(rawSteps[i]);
                }
                return SynopResult<VecEnvStepResult>.Ok(new VecEnvStepResult(obs, steps));
            }
        }
    }

    // ========================================================================
    // 10. Live Callback-Bridged RL Trainers (6 IDisposable Handles)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopGrpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class GrpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal GrpoTrainer(IntPtr rawHandle)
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

        ~GrpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_grpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<GrpoTrainer> Create(
            GrpoConfig config,
            SampleVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep,
            RolloutSampleCallback rollout,
            RewardSampleCallback reward,
            SampleVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null || rollout == null || reward == null)
            {
                return SynopResult<GrpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "GrpoTrainer required callback is null");
            }
            SynopRlGrpoConfigNative cfgNative = config.ToNative();
            TrainerCallbackBundle bundle = new TrainerCallbackBundle(
                policyLogProbs,
                null,
                policyApplyStep,
                rollout,
                reward,
                refLogProbs);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_grpo_trainer_new(
                &cfgNative,
                RlCallbackTrampolines.TrainerPolicyLogProbs,
                RlCallbackTrampolines.TrainerApplyStep,
                RlCallbackTrampolines.TrainerRollout,
                RlCallbackTrampolines.TrainerReward,
                refLogProbs != null ? RlCallbackTrampolines.TrainerRefOrTeacherLogProbs : null,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<GrpoTrainer>.FromLastError(st);
            }
            return SynopResult<GrpoTrainer>.Ok(new GrpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<RolloutPrompt> prompts)
        {
            if (prompts == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "prompts is null");
            }
            RlMarshal.FlattenPrompts(prompts, out ulong[] ids, out uint[] tokensFlat, out nuint[] lens);
            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pIds = ids)
            fixed (uint* pToks = tokensFlat)
            fixed (nuint* pLens = lens)
            {
                uint st = NativeMethodsRl.synop_rl_grpo_trainer_step(
                    _handle, pIds, pToks, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopPpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class PpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal PpoTrainer(IntPtr rawHandle)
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

        ~PpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_ppo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<PpoTrainer> Create(
            PpoConfig config,
            SampleVecCallback policyLogProbs,
            SampleVecCallback? policyValues,
            ApplyStepCallback policyApplyStep,
            RolloutSampleCallback rollout,
            RewardSampleCallback reward,
            SampleVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null || rollout == null || reward == null)
            {
                return SynopResult<PpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "PpoTrainer required callback is null");
            }
            SynopRlPpoConfigNative cfgNative = config.ToNative();
            TrainerCallbackBundle bundle = new TrainerCallbackBundle(
                policyLogProbs,
                policyValues,
                policyApplyStep,
                rollout,
                reward,
                refLogProbs);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_ppo_trainer_new(
                &cfgNative,
                RlCallbackTrampolines.TrainerPolicyLogProbs,
                policyValues != null ? RlCallbackTrampolines.TrainerPolicyValues : null,
                RlCallbackTrampolines.TrainerApplyStep,
                RlCallbackTrampolines.TrainerRollout,
                RlCallbackTrampolines.TrainerReward,
                refLogProbs != null ? RlCallbackTrampolines.TrainerRefOrTeacherLogProbs : null,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<PpoTrainer>.FromLastError(st);
            }
            return SynopResult<PpoTrainer>.Ok(new PpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<RolloutPrompt> prompts)
        {
            if (prompts == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "prompts is null");
            }
            RlMarshal.FlattenPrompts(prompts, out ulong[] ids, out uint[] tokensFlat, out nuint[] lens);
            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pIds = ids)
            fixed (uint* pToks = tokensFlat)
            fixed (nuint* pLens = lens)
            {
                uint st = NativeMethodsRl.synop_rl_ppo_trainer_step(
                    _handle, pIds, pToks, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopDpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class DpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal DpoTrainer(IntPtr rawHandle)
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

        ~DpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_dpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<DpoTrainer> Create(
            DpoConfig config,
            SampleVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep,
            SampleVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null)
            {
                return SynopResult<DpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "DpoTrainer required callback is null");
            }
            SynopRlDpoConfigNative cfgNative = config.ToNative();
            TrainerCallbackBundle bundle = new TrainerCallbackBundle(
                policyLogProbs,
                null,
                policyApplyStep,
                null,
                null,
                refLogProbs);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_dpo_trainer_new(
                &cfgNative,
                RlCallbackTrampolines.TrainerPolicyLogProbs,
                RlCallbackTrampolines.TrainerApplyStep,
                refLogProbs != null ? RlCallbackTrampolines.TrainerRefOrTeacherLogProbs : null,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<DpoTrainer>.FromLastError(st);
            }
            return SynopResult<DpoTrainer>.Ok(new DpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<PreferencePairInput> pairs)
        {
            if (pairs == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "pairs is null");
            }
            int count = pairs.Count;
            ulong[] pids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            nuint[] plens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] clens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] rlens = count > 0 ? new nuint[count] : Array.Empty<nuint>();

            bool hasCRef = count > 0 && pairs[0].ChosenRefLogProbs != null && pairs[0].ChosenRefLogProbs!.Length > 0;
            bool hasRRef = count > 0 && pairs[0].RejectedRefLogProbs != null && pairs[0].RejectedRefLogProbs!.Length > 0;

            int pTotal = 0;
            int cTotal = 0;
            int rTotal = 0;
            for (int i = 0; i < count; i++)
            {
                PreferencePairInput pair = pairs[i];
                uint[] pArr = pair.PromptIds ?? Array.Empty<uint>();
                uint[] cArr = pair.ChosenIds ?? Array.Empty<uint>();
                uint[] rArr = pair.RejectedIds ?? Array.Empty<uint>();
                pTotal += pArr.Length;
                cTotal += cArr.Length;
                rTotal += rArr.Length;
                if (hasCRef && (pair.ChosenRefLogProbs == null || pair.ChosenRefLogProbs.Length != cArr.Length))
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "chosen_ref_log_probs length mismatch");
                }
                if (hasRRef && (pair.RejectedRefLogProbs == null || pair.RejectedRefLogProbs.Length != rArr.Length))
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "rejected_ref_log_probs length mismatch");
                }
            }

            uint[] pFlat = pTotal > 0 ? new uint[pTotal] : Array.Empty<uint>();
            uint[] cFlat = cTotal > 0 ? new uint[cTotal] : Array.Empty<uint>();
            uint[] rFlat = rTotal > 0 ? new uint[rTotal] : Array.Empty<uint>();
            float[] cRefFlat = (hasCRef && cTotal > 0) ? new float[cTotal] : Array.Empty<float>();
            float[] rRefFlat = (hasRRef && rTotal > 0) ? new float[rTotal] : Array.Empty<float>();

            int pCur = 0;
            int cCur = 0;
            int rCur = 0;
            for (int i = 0; i < count; i++)
            {
                PreferencePairInput pair = pairs[i];
                pids[i] = pair.PromptId;
                uint[] pArr = pair.PromptIds ?? Array.Empty<uint>();
                uint[] cArr = pair.ChosenIds ?? Array.Empty<uint>();
                uint[] rArr = pair.RejectedIds ?? Array.Empty<uint>();
                plens[i] = (nuint)pArr.Length;
                clens[i] = (nuint)cArr.Length;
                rlens[i] = (nuint)rArr.Length;
                if (pArr.Length > 0)
                {
                    Array.Copy(pArr, 0, pFlat, pCur, pArr.Length);
                    pCur += pArr.Length;
                }
                if (cArr.Length > 0)
                {
                    Array.Copy(cArr, 0, cFlat, cCur, cArr.Length);
                    if (hasCRef)
                    {
                        Array.Copy(pair.ChosenRefLogProbs!, 0, cRefFlat, cCur, cArr.Length);
                    }
                    cCur += cArr.Length;
                }
                if (rArr.Length > 0)
                {
                    Array.Copy(rArr, 0, rFlat, rCur, rArr.Length);
                    if (hasRRef)
                    {
                        Array.Copy(pair.RejectedRefLogProbs!, 0, rRefFlat, rCur, rArr.Length);
                    }
                    rCur += rArr.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pPids = pids)
            fixed (uint* pPFlat = pFlat)
            fixed (nuint* pPLens = plens)
            fixed (uint* pCFlat = cFlat)
            fixed (float* pCRef = cRefFlat)
            fixed (nuint* pCLens = clens)
            fixed (uint* pRFlat = rFlat)
            fixed (float* pRRef = rRefFlat)
            fixed (nuint* pRLens = rlens)
            {
                uint st = NativeMethodsRl.synop_rl_dpo_trainer_step(
                    _handle,
                    pPids,
                    pPFlat,
                    pPLens,
                    pCFlat,
                    hasCRef ? pCRef : null,
                    pCLens,
                    pRFlat,
                    hasRRef ? pRRef : null,
                    pRLens,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }

        public unsafe SynopResult<RlStepSummary> KtoStep(IReadOnlyList<KtoSampleInput> batch)
        {
            if (batch == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "batch is null");
            }
            int count = batch.Count;
            ulong[] pids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            nuint[] plens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] rlens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            byte[] des = count > 0 ? new byte[count] : Array.Empty<byte>();

            bool hasRef = count > 0 && batch[0].RefLogProbs != null && batch[0].RefLogProbs!.Length > 0;
            int pTotal = 0;
            int rTotal = 0;
            for (int i = 0; i < count; i++)
            {
                KtoSampleInput s = batch[i];
                uint[] pArr = s.PromptIds ?? Array.Empty<uint>();
                uint[] rArr = s.ResponseIds ?? Array.Empty<uint>();
                pTotal += pArr.Length;
                rTotal += rArr.Length;
                if (hasRef && (s.RefLogProbs == null || s.RefLogProbs.Length != rArr.Length))
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "KTO ref_log_probs length mismatch");
                }
            }

            uint[] pFlat = pTotal > 0 ? new uint[pTotal] : Array.Empty<uint>();
            uint[] rFlat = rTotal > 0 ? new uint[rTotal] : Array.Empty<uint>();
            float[] refFlat = (hasRef && rTotal > 0) ? new float[rTotal] : Array.Empty<float>();
            int pCur = 0;
            int rCur = 0;
            for (int i = 0; i < count; i++)
            {
                KtoSampleInput s = batch[i];
                pids[i] = s.PromptId;
                des[i] = s.Desirable ? (byte)1 : (byte)0;
                uint[] pArr = s.PromptIds ?? Array.Empty<uint>();
                uint[] rArr = s.ResponseIds ?? Array.Empty<uint>();
                plens[i] = (nuint)pArr.Length;
                rlens[i] = (nuint)rArr.Length;
                if (pArr.Length > 0)
                {
                    Array.Copy(pArr, 0, pFlat, pCur, pArr.Length);
                    pCur += pArr.Length;
                }
                if (rArr.Length > 0)
                {
                    Array.Copy(rArr, 0, rFlat, rCur, rArr.Length);
                    if (hasRef)
                    {
                        Array.Copy(s.RefLogProbs!, 0, refFlat, rCur, rArr.Length);
                    }
                    rCur += rArr.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pPids = pids)
            fixed (uint* pPFlat = pFlat)
            fixed (nuint* pPLens = plens)
            fixed (uint* pRFlat = rFlat)
            fixed (float* pRefFlat = refFlat)
            fixed (nuint* pRLens = rlens)
            fixed (byte* pDes = des)
            {
                uint st = NativeMethodsRl.synop_rl_dpo_trainer_kto_step(
                    _handle,
                    pPids,
                    pPFlat,
                    pPLens,
                    pRFlat,
                    hasRef ? pRefFlat : null,
                    pRLens,
                    pDes,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopSftTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class SftTrainer : IDisposable
    {
        private IntPtr _handle;

        internal SftTrainer(IntPtr rawHandle)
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

        ~SftTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_sft_trainer_free(h);
            }
        }

        public static unsafe SynopResult<SftTrainer> Create(
            SftConfig config,
            SampleVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep)
        {
            if (policyLogProbs == null || policyApplyStep == null)
            {
                return SynopResult<SftTrainer>.Err(
                    SynopStatus.ErrNullPointer, "SftTrainer required callback is null");
            }
            SynopRlSftConfigNative cfgNative = config.ToNative();
            TrainerCallbackBundle bundle = new TrainerCallbackBundle(
                policyLogProbs,
                null,
                policyApplyStep,
                null,
                null,
                null);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_sft_trainer_new(
                &cfgNative,
                RlCallbackTrampolines.TrainerPolicyLogProbs,
                RlCallbackTrampolines.TrainerApplyStep,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<SftTrainer>.FromLastError(st);
            }
            return SynopResult<SftTrainer>.Ok(new SftTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<SftSampleInput> batch)
        {
            if (batch == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "batch is null");
            }
            int count = batch.Count;
            nuint[] ilens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] tlens = count > 0 ? new nuint[count] : Array.Empty<nuint>();

            int iTotal = 0;
            int tTotal = 0;
            for (int i = 0; i < count; i++)
            {
                SftSampleInput s = batch[i];
                uint[] iArr = s.InputIds ?? Array.Empty<uint>();
                uint[] tArr = s.TargetIds ?? Array.Empty<uint>();
                byte[] mArr = s.LossMask ?? Array.Empty<byte>();
                if (tArr.Length != mArr.Length)
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "SftSampleInput target_ids/loss_mask length mismatch");
                }
                iTotal += iArr.Length;
                tTotal += tArr.Length;
            }

            uint[] iFlat = iTotal > 0 ? new uint[iTotal] : Array.Empty<uint>();
            uint[] tFlat = tTotal > 0 ? new uint[tTotal] : Array.Empty<uint>();
            byte[] mFlat = tTotal > 0 ? new byte[tTotal] : Array.Empty<byte>();
            int iCur = 0;
            int tCur = 0;
            for (int i = 0; i < count; i++)
            {
                SftSampleInput s = batch[i];
                uint[] iArr = s.InputIds ?? Array.Empty<uint>();
                uint[] tArr = s.TargetIds ?? Array.Empty<uint>();
                byte[] mArr = s.LossMask ?? Array.Empty<byte>();
                ilens[i] = (nuint)iArr.Length;
                tlens[i] = (nuint)tArr.Length;
                if (iArr.Length > 0)
                {
                    Array.Copy(iArr, 0, iFlat, iCur, iArr.Length);
                    iCur += iArr.Length;
                }
                if (tArr.Length > 0)
                {
                    Array.Copy(tArr, 0, tFlat, tCur, tArr.Length);
                    Array.Copy(mArr, 0, mFlat, tCur, mArr.Length);
                    tCur += tArr.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (uint* pIFlat = iFlat)
            fixed (nuint* pILens = ilens)
            fixed (uint* pTFlat = tFlat)
            fixed (byte* pMFlat = mFlat)
            fixed (nuint* pTLens = tlens)
            {
                uint st = NativeMethodsRl.synop_rl_sft_trainer_step(
                    _handle,
                    pIFlat,
                    pILens,
                    pTFlat,
                    pMFlat,
                    pTLens,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopOpdTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class OpdTrainer : IDisposable
    {
        private IntPtr _handle;

        internal OpdTrainer(IntPtr rawHandle)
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

        ~OpdTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_opd_trainer_free(h);
            }
        }

        public static unsafe SynopResult<OpdTrainer> Create(
            OpdConfig config,
            SampleVecCallback studentLogProbs,
            ApplyStepCallback studentApplyStep,
            RolloutSampleCallback rollout,
            SampleVecCallback teacherLogProbs,
            RewardSampleCallback? reward = null)
        {
            if (studentLogProbs == null || studentApplyStep == null || rollout == null || teacherLogProbs == null)
            {
                return SynopResult<OpdTrainer>.Err(
                    SynopStatus.ErrNullPointer, "OpdTrainer required callback is null");
            }
            SynopRlOpdConfigNative cfgNative = config.ToNative();
            TrainerCallbackBundle bundle = new TrainerCallbackBundle(
                studentLogProbs,
                null,
                studentApplyStep,
                rollout,
                reward,
                teacherLogProbs);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_opd_trainer_new(
                &cfgNative,
                RlCallbackTrampolines.TrainerPolicyLogProbs,
                RlCallbackTrampolines.TrainerApplyStep,
                RlCallbackTrampolines.TrainerRollout,
                RlCallbackTrampolines.TrainerRefOrTeacherLogProbs,
                reward != null ? RlCallbackTrampolines.TrainerReward : null,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<OpdTrainer>.FromLastError(st);
            }
            return SynopResult<OpdTrainer>.Ok(new OpdTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<RolloutPrompt> prompts)
        {
            if (prompts == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "prompts is null");
            }
            RlMarshal.FlattenPrompts(prompts, out ulong[] ids, out uint[] tokensFlat, out nuint[] lens);
            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pIds = ids)
            fixed (uint* pToks = tokensFlat)
            fixed (nuint* pLens = lens)
            {
                uint st = NativeMethodsRl.synop_rl_opd_trainer_step(
                    _handle, pIds, pToks, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopRewardTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class RewardTrainer : IDisposable
    {
        private IntPtr _handle;

        internal RewardTrainer(IntPtr rawHandle)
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

        ~RewardTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRl.synop_rl_reward_trainer_free(h);
            }
        }

        public static unsafe SynopResult<RewardTrainer> Create(
            RewardConfig config,
            SampleVecCallback modelLogProbs,
            SampleVecCallback? modelValues,
            ApplyStepCallback modelApplyStep)
        {
            if (modelLogProbs == null || modelApplyStep == null)
            {
                return SynopResult<RewardTrainer>.Err(
                    SynopStatus.ErrNullPointer, "RewardTrainer required callback is null");
            }
            SynopRlRewardConfigNative cfgNative = config.ToNative();
            TrainerCallbackBundle bundle = new TrainerCallbackBundle(
                modelLogProbs,
                modelValues,
                modelApplyStep,
                null,
                null,
                null);
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRl.synop_rl_reward_trainer_new(
                &cfgNative,
                RlCallbackTrampolines.TrainerPolicyLogProbs,
                modelValues != null ? RlCallbackTrampolines.TrainerPolicyValues : null,
                RlCallbackTrampolines.TrainerApplyStep,
                GCHandle.ToIntPtr(gc),
                RlCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<RewardTrainer>.FromLastError(st);
            }
            return SynopResult<RewardTrainer>.Ok(new RewardTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<PreferencePairInput> pairs)
        {
            if (pairs == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "pairs is null");
            }
            int count = pairs.Count;
            ulong[] pids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            nuint[] plens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] clens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] rlens = count > 0 ? new nuint[count] : Array.Empty<nuint>();

            int pTotal = 0;
            int cTotal = 0;
            int rTotal = 0;
            for (int i = 0; i < count; i++)
            {
                PreferencePairInput pair = pairs[i];
                pTotal += (pair.PromptIds == null ? 0 : pair.PromptIds.Length);
                cTotal += (pair.ChosenIds == null ? 0 : pair.ChosenIds.Length);
                rTotal += (pair.RejectedIds == null ? 0 : pair.RejectedIds.Length);
            }

            uint[] pFlat = pTotal > 0 ? new uint[pTotal] : Array.Empty<uint>();
            uint[] cFlat = cTotal > 0 ? new uint[cTotal] : Array.Empty<uint>();
            uint[] rFlat = rTotal > 0 ? new uint[rTotal] : Array.Empty<uint>();
            int pCur = 0;
            int cCur = 0;
            int rCur = 0;
            for (int i = 0; i < count; i++)
            {
                PreferencePairInput pair = pairs[i];
                pids[i] = pair.PromptId;
                uint[] pArr = pair.PromptIds ?? Array.Empty<uint>();
                uint[] cArr = pair.ChosenIds ?? Array.Empty<uint>();
                uint[] rArr = pair.RejectedIds ?? Array.Empty<uint>();
                plens[i] = (nuint)pArr.Length;
                clens[i] = (nuint)cArr.Length;
                rlens[i] = (nuint)rArr.Length;
                if (pArr.Length > 0)
                {
                    Array.Copy(pArr, 0, pFlat, pCur, pArr.Length);
                    pCur += pArr.Length;
                }
                if (cArr.Length > 0)
                {
                    Array.Copy(cArr, 0, cFlat, cCur, cArr.Length);
                    cCur += cArr.Length;
                }
                if (rArr.Length > 0)
                {
                    Array.Copy(rArr, 0, rFlat, rCur, rArr.Length);
                    rCur += rArr.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pPids = pids)
            fixed (uint* pPFlat = pFlat)
            fixed (nuint* pPLens = plens)
            fixed (uint* pCFlat = cFlat)
            fixed (nuint* pCLens = clens)
            fixed (uint* pRFlat = rFlat)
            fixed (nuint* pRLens = rlens)
            {
                uint st = NativeMethodsRl.synop_rl_reward_trainer_step(
                    _handle,
                    pPids,
                    pPFlat,
                    pPLens,
                    pCFlat,
                    pCLens,
                    pRFlat,
                    pRLens,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }
}
