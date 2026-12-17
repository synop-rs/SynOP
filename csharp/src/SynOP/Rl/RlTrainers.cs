using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Rl
{
    // ========================================================================
    // Strongly-Typed Enums Mirroring `synop_c_rl_trainers.h` Fixed-Width Tags
    // ========================================================================

    /// <summary>Matches `SYNOP_RL_AUDIO_OPD_*` constants in `synop_c_rl_trainers.h`.</summary>
    public enum AudioOpdMode : uint
    {
        SpeechToSpeech = 0u,
        TextToAudio = 1u,
    }

    // ========================================================================
    // Managed Value Structs Mirroring All 15 `synop_c_rl_trainers.h` POD Structs
    // ========================================================================

    /// <summary>Managed world-model update stats mirroring `SynopRlWorldModelUpdateStats` (40B C99 POD).</summary>
    public readonly struct WorldModelUpdateStats
    {
        public readonly double DynamicsKl;
        public readonly double ReconLoss;
        public readonly double RewardLoss;
        public readonly double ContinueLoss;
        public readonly double GradNorm;

        public WorldModelUpdateStats(
            double dynamicsKl = 0.0,
            double reconLoss = 0.0,
            double rewardLoss = 0.0,
            double continueLoss = 0.0,
            double gradNorm = 0.0)
        {
            DynamicsKl = dynamicsKl;
            ReconLoss = reconLoss;
            RewardLoss = rewardLoss;
            ContinueLoss = continueLoss;
            GradNorm = gradNorm;
        }

        internal SynopRlWorldModelUpdateStatsNative ToNative()
        {
            return new SynopRlWorldModelUpdateStatsNative
            {
                DynamicsKl = DynamicsKl,
                ReconLoss = ReconLoss,
                RewardLoss = RewardLoss,
                ContinueLoss = ContinueLoss,
                GradNorm = GradNorm,
            };
        }
    }

    /// <summary>Managed EnvPPO trainer configuration mirroring `SynopRlEnvPpoConfig` (88B C99 POD).</summary>
    public readonly struct EnvPpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Gamma;
        public readonly double GaeLambda;
        public readonly double ClipRange;
        public readonly double VfCoef;
        public readonly double EntropyCoef;
        public readonly ulong Seed;
        public readonly uint NumEnvs;
        public readonly uint ObsDim;
        public readonly uint ActionDim;
        public readonly uint RolloutSteps;
        public readonly uint PpoEpochs;
        public readonly bool IsDiscrete;

        public EnvPpoConfig(
            double learningRate = 3e-4,
            double maxGradNorm = 0.5,
            double gamma = 0.99,
            double gaeLambda = 0.95,
            double clipRange = 0.2,
            double vfCoef = 0.5,
            double entropyCoef = 0.01,
            ulong seed = 42ul,
            uint numEnvs = 2u,
            uint obsDim = 4u,
            uint actionDim = 2u,
            uint rolloutSteps = 8u,
            uint ppoEpochs = 2u,
            bool isDiscrete = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Gamma = gamma;
            GaeLambda = gaeLambda;
            ClipRange = clipRange;
            VfCoef = vfCoef;
            EntropyCoef = entropyCoef;
            Seed = seed;
            NumEnvs = numEnvs;
            ObsDim = obsDim;
            ActionDim = actionDim;
            RolloutSteps = rolloutSteps;
            PpoEpochs = ppoEpochs;
            IsDiscrete = isDiscrete;
        }

        public static EnvPpoConfig Default => new EnvPpoConfig(learningRate: 3e-4);

        internal SynopRlEnvPpoConfigNative ToNative()
        {
            SynopRlEnvPpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.Gamma = Gamma;
            raw.GaeLambda = GaeLambda;
            raw.ClipRange = ClipRange;
            raw.VfCoef = VfCoef;
            raw.EntropyCoef = EntropyCoef;
            raw.Seed = Seed;
            raw.NumEnvs = NumEnvs;
            raw.ObsDim = ObsDim;
            raw.ActionDim = ActionDim;
            raw.RolloutSteps = RolloutSteps;
            raw.PpoEpochs = PpoEpochs;
            raw.IsDiscrete = IsDiscrete ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed SAC trainer configuration mirroring `SynopRlSacConfig` (104B C99 POD).</summary>
    public readonly struct SacConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Gamma;
        public readonly double Tau;
        public readonly double InitialAlpha;
        public readonly double TargetEntropy;
        public readonly double AlphaLr;
        public readonly double PerAlpha;
        public readonly double PerBeta;
        public readonly ulong Seed;
        public readonly uint ObsDim;
        public readonly uint ActionDim;
        public readonly uint BatchSize;
        public readonly uint LearningStarts;
        public readonly uint ReplayCapacity;
        public readonly bool AutoAlpha;
        public readonly bool UsePrioritizedReplay;

        public SacConfig(
            double learningRate = 3e-4,
            double maxGradNorm = 1.0,
            double gamma = 0.99,
            double tau = 0.005,
            double initialAlpha = 0.2,
            double targetEntropy = -1.0,
            double alphaLr = 3e-4,
            double perAlpha = 0.6,
            double perBeta = 0.4,
            ulong seed = 42ul,
            uint obsDim = 4u,
            uint actionDim = 2u,
            uint batchSize = 8u,
            uint learningStarts = 8u,
            uint replayCapacity = 1024u,
            bool autoAlpha = true,
            bool usePrioritizedReplay = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Gamma = gamma;
            Tau = tau;
            InitialAlpha = initialAlpha;
            TargetEntropy = targetEntropy;
            AlphaLr = alphaLr;
            PerAlpha = perAlpha;
            PerBeta = perBeta;
            Seed = seed;
            ObsDim = obsDim;
            ActionDim = actionDim;
            BatchSize = batchSize;
            LearningStarts = learningStarts;
            ReplayCapacity = replayCapacity;
            AutoAlpha = autoAlpha;
            UsePrioritizedReplay = usePrioritizedReplay;
        }

        public static SacConfig Default => new SacConfig(learningRate: 3e-4);

        internal SynopRlSacConfigNative ToNative()
        {
            SynopRlSacConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.Gamma = Gamma;
            raw.Tau = Tau;
            raw.InitialAlpha = InitialAlpha;
            raw.TargetEntropy = TargetEntropy;
            raw.AlphaLr = AlphaLr;
            raw.PerAlpha = PerAlpha;
            raw.PerBeta = PerBeta;
            raw.Seed = Seed;
            raw.ObsDim = ObsDim;
            raw.ActionDim = ActionDim;
            raw.BatchSize = BatchSize;
            raw.LearningStarts = LearningStarts;
            raw.ReplayCapacity = ReplayCapacity;
            raw.AutoAlpha = AutoAlpha ? (byte)1 : (byte)0;
            raw.UsePrioritizedReplay = UsePrioritizedReplay ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed DQN trainer configuration mirroring `SynopRlDqnConfig` (112B C99 POD).</summary>
    public readonly struct DqnConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Gamma;
        public readonly double TargetTau;
        public readonly double HuberDelta;
        public readonly double EpsStart;
        public readonly double EpsEnd;
        public readonly double PerAlpha;
        public readonly double PerBeta;
        public readonly ulong Seed;
        public readonly uint ObsDim;
        public readonly uint NumActions;
        public readonly uint BatchSize;
        public readonly uint LearningStarts;
        public readonly uint TargetUpdateEvery;
        public readonly uint EpsDecaySteps;
        public readonly uint ReplayCapacity;
        public readonly bool UsePrioritizedReplay;

        public DqnConfig(
            double learningRate = 1e-3,
            double maxGradNorm = 1.0,
            double gamma = 0.99,
            double targetTau = 1.0,
            double huberDelta = 1.0,
            double epsStart = 1.0,
            double epsEnd = 0.05,
            double perAlpha = 0.6,
            double perBeta = 0.4,
            ulong seed = 42ul,
            uint obsDim = 4u,
            uint numActions = 4u,
            uint batchSize = 8u,
            uint learningStarts = 8u,
            uint targetUpdateEvery = 4u,
            uint epsDecaySteps = 200u,
            uint replayCapacity = 1024u,
            bool usePrioritizedReplay = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Gamma = gamma;
            TargetTau = targetTau;
            HuberDelta = huberDelta;
            EpsStart = epsStart;
            EpsEnd = epsEnd;
            PerAlpha = perAlpha;
            PerBeta = perBeta;
            Seed = seed;
            ObsDim = obsDim;
            NumActions = numActions;
            BatchSize = batchSize;
            LearningStarts = learningStarts;
            TargetUpdateEvery = targetUpdateEvery;
            EpsDecaySteps = epsDecaySteps;
            ReplayCapacity = replayCapacity;
            UsePrioritizedReplay = usePrioritizedReplay;
        }

        public static DqnConfig Default => new DqnConfig(learningRate: 1e-3);

        internal SynopRlDqnConfigNative ToNative()
        {
            SynopRlDqnConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.Gamma = Gamma;
            raw.TargetTau = TargetTau;
            raw.HuberDelta = HuberDelta;
            raw.EpsStart = EpsStart;
            raw.EpsEnd = EpsEnd;
            raw.PerAlpha = PerAlpha;
            raw.PerBeta = PerBeta;
            raw.Seed = Seed;
            raw.ObsDim = ObsDim;
            raw.NumActions = NumActions;
            raw.BatchSize = BatchSize;
            raw.LearningStarts = LearningStarts;
            raw.TargetUpdateEvery = TargetUpdateEvery;
            raw.EpsDecaySteps = EpsDecaySteps;
            raw.ReplayCapacity = ReplayCapacity;
            raw.UsePrioritizedReplay = UsePrioritizedReplay ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed Dreamer trainer configuration mirroring `SynopRlDreamerConfig` (96B C99 POD).</summary>
    public readonly struct DreamerConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double WorldModelLr;
        public readonly double Gamma;
        public readonly double GaeLambda;
        public readonly double PerAlpha;
        public readonly double PerBeta;
        public readonly ulong Seed;
        public readonly uint ObsDim;
        public readonly uint ActionDim;
        public readonly uint LatentDim;
        public readonly uint BatchSize;
        public readonly uint LearningStarts;
        public readonly uint ImaginationHorizon;
        public readonly uint ReplayCapacity;
        public readonly bool UsePrioritizedReplay;

        public DreamerConfig(
            double learningRate = 3e-4,
            double maxGradNorm = 1.0,
            double worldModelLr = 3e-4,
            double gamma = 0.99,
            double gaeLambda = 0.95,
            double perAlpha = 0.6,
            double perBeta = 0.4,
            ulong seed = 42ul,
            uint obsDim = 4u,
            uint actionDim = 2u,
            uint latentDim = 8u,
            uint batchSize = 4u,
            uint learningStarts = 4u,
            uint imaginationHorizon = 4u,
            uint replayCapacity = 1024u,
            bool usePrioritizedReplay = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            WorldModelLr = worldModelLr;
            Gamma = gamma;
            GaeLambda = gaeLambda;
            PerAlpha = perAlpha;
            PerBeta = perBeta;
            Seed = seed;
            ObsDim = obsDim;
            ActionDim = actionDim;
            LatentDim = latentDim;
            BatchSize = batchSize;
            LearningStarts = learningStarts;
            ImaginationHorizon = imaginationHorizon;
            ReplayCapacity = replayCapacity;
            UsePrioritizedReplay = usePrioritizedReplay;
        }

        public static DreamerConfig Default => new DreamerConfig(learningRate: 3e-4);

        internal SynopRlDreamerConfigNative ToNative()
        {
            SynopRlDreamerConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.WorldModelLr = WorldModelLr;
            raw.Gamma = Gamma;
            raw.GaeLambda = GaeLambda;
            raw.PerAlpha = PerAlpha;
            raw.PerBeta = PerBeta;
            raw.Seed = Seed;
            raw.ObsDim = ObsDim;
            raw.ActionDim = ActionDim;
            raw.LatentDim = LatentDim;
            raw.BatchSize = BatchSize;
            raw.LearningStarts = LearningStarts;
            raw.ImaginationHorizon = ImaginationHorizon;
            raw.ReplayCapacity = ReplayCapacity;
            raw.UsePrioritizedReplay = UsePrioritizedReplay ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed FlowGRPO trainer configuration mirroring `SynopRlFlowGrpoConfig` (80B C99 POD).</summary>
    public readonly struct FlowGrpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double ClipLow;
        public readonly double ClipHigh;
        public readonly double KlBeta;
        public readonly float VideoEarlyStepBoost;
        public readonly uint GroupSize;
        public readonly uint PpoEpochs;
        public readonly KlKind KlKind;
        public readonly GrpoAdvantageKind AdvantageKind;
        public readonly uint MaxSteps;
        public readonly uint MaxSampleLen;
        public readonly uint WeightSyncEvery;
        public readonly bool UseCachedRef;

        public FlowGrpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double clipLow = 0.1,
            double clipHigh = 0.1,
            double klBeta = 0.02,
            float videoEarlyStepBoost = 1.0f,
            uint groupSize = 2u,
            uint ppoEpochs = 1u,
            KlKind klKind = KlKind.K3,
            GrpoAdvantageKind advantageKind = GrpoAdvantageKind.StandardGrpo,
            uint maxSteps = 32u,
            uint maxSampleLen = 256u,
            uint weightSyncEvery = 0u,
            bool useCachedRef = true)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            ClipLow = clipLow;
            ClipHigh = clipHigh;
            KlBeta = klBeta;
            VideoEarlyStepBoost = videoEarlyStepBoost;
            GroupSize = groupSize;
            PpoEpochs = ppoEpochs;
            KlKind = klKind;
            AdvantageKind = advantageKind;
            MaxSteps = maxSteps;
            MaxSampleLen = maxSampleLen;
            WeightSyncEvery = weightSyncEvery;
            UseCachedRef = useCachedRef;
        }

        public static FlowGrpoConfig Default => new FlowGrpoConfig(learningRate: 1e-4);

        internal SynopRlFlowGrpoConfigNative ToNative()
        {
            SynopRlFlowGrpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.ClipLow = ClipLow;
            raw.ClipHigh = ClipHigh;
            raw.KlBeta = KlBeta;
            raw.VideoEarlyStepBoost = VideoEarlyStepBoost;
            raw.GroupSize = GroupSize;
            raw.PpoEpochs = PpoEpochs;
            raw.KlKind = (uint)KlKind;
            raw.AdvantageKind = (uint)AdvantageKind;
            raw.MaxSteps = MaxSteps;
            raw.MaxSampleLen = MaxSampleLen;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed Diffusion DPO trainer configuration mirroring `SynopRlDiffusionDpoConfig` (24B C99 POD).</summary>
    public readonly struct DiffusionDpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Beta;

        public DiffusionDpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double beta = 100.0)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Beta = beta;
        }

        public static DiffusionDpoConfig Default => new DiffusionDpoConfig(learningRate: 1e-4);

        internal SynopRlDiffusionDpoConfigNative ToNative()
        {
            return new SynopRlDiffusionDpoConfigNative
            {
                LearningRate = LearningRate,
                MaxGradNorm = MaxGradNorm,
                Beta = Beta,
            };
        }
    }

    /// <summary>Managed ReFL trainer configuration mirroring `SynopRlReflConfig` (40B C99 POD).</summary>
    public readonly struct ReflConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double RewardScale;
        public readonly double AnchorWeight;
        public readonly uint TruncBackpropSteps;

        public ReflConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double rewardScale = 1.0,
            double anchorWeight = 0.1,
            uint truncBackpropSteps = 1u)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            RewardScale = rewardScale;
            AnchorWeight = anchorWeight;
            TruncBackpropSteps = truncBackpropSteps;
        }

        public static ReflConfig Default => new ReflConfig(learningRate: 1e-4);

        internal SynopRlReflConfigNative ToNative()
        {
            SynopRlReflConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.RewardScale = RewardScale;
            raw.AnchorWeight = AnchorWeight;
            raw.TruncBackpropSteps = TruncBackpropSteps;
            return raw;
        }
    }

    /// <summary>Managed VideoGRPO trainer configuration mirroring `SynopRlVideoGrpoConfig` (96B C99 POD).</summary>
    public readonly struct VideoGrpoConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double ClipLow;
        public readonly double ClipHigh;
        public readonly double KlBeta;
        public readonly double TemporalSmoothnessPenalty;
        public readonly double FlickerPenalty;
        public readonly float EarlyChunkWeight;
        public readonly uint GroupSize;
        public readonly uint PpoEpochs;
        public readonly KlKind KlKind;
        public readonly GrpoAdvantageKind AdvantageKind;
        public readonly uint MaxChunks;
        public readonly uint MaxFrames;
        public readonly uint FrameLatentDim;
        public readonly uint WeightSyncEvery;
        public readonly bool UseCachedRef;

        public VideoGrpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double clipLow = 0.1,
            double clipHigh = 0.1,
            double klBeta = 0.02,
            double temporalSmoothnessPenalty = 0.1,
            double flickerPenalty = 0.2,
            float earlyChunkWeight = 1.25f,
            uint groupSize = 2u,
            uint ppoEpochs = 1u,
            KlKind klKind = KlKind.K3,
            GrpoAdvantageKind advantageKind = GrpoAdvantageKind.StandardGrpo,
            uint maxChunks = 16u,
            uint maxFrames = 32u,
            uint frameLatentDim = 8u,
            uint weightSyncEvery = 0u,
            bool useCachedRef = true)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            ClipLow = clipLow;
            ClipHigh = clipHigh;
            KlBeta = klBeta;
            TemporalSmoothnessPenalty = temporalSmoothnessPenalty;
            FlickerPenalty = flickerPenalty;
            EarlyChunkWeight = earlyChunkWeight;
            GroupSize = groupSize;
            PpoEpochs = ppoEpochs;
            KlKind = klKind;
            AdvantageKind = advantageKind;
            MaxChunks = maxChunks;
            MaxFrames = maxFrames;
            FrameLatentDim = frameLatentDim;
            WeightSyncEvery = weightSyncEvery;
            UseCachedRef = useCachedRef;
        }

        public static VideoGrpoConfig Default => new VideoGrpoConfig(learningRate: 1e-4);

        internal SynopRlVideoGrpoConfigNative ToNative()
        {
            SynopRlVideoGrpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.ClipLow = ClipLow;
            raw.ClipHigh = ClipHigh;
            raw.KlBeta = KlBeta;
            raw.TemporalSmoothnessPenalty = TemporalSmoothnessPenalty;
            raw.FlickerPenalty = FlickerPenalty;
            raw.EarlyChunkWeight = EarlyChunkWeight;
            raw.GroupSize = GroupSize;
            raw.PpoEpochs = PpoEpochs;
            raw.KlKind = (uint)KlKind;
            raw.AdvantageKind = (uint)AdvantageKind;
            raw.MaxChunks = MaxChunks;
            raw.MaxFrames = MaxFrames;
            raw.FrameLatentDim = FrameLatentDim;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed Self-Forcing Video trainer configuration mirroring `SynopRlSelfForcingConfig` (48B C99 POD).</summary>
    public readonly struct SelfForcingConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double FakeScoreLr;
        public readonly double BoundaryContinuityWeight;
        public readonly uint FakeScoreStepsPerGenStep;
        public readonly uint GradHorizonChunks;
        public readonly uint WeightSyncEvery;
        public readonly bool NormalizeDmdGrad;

        public SelfForcingConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double fakeScoreLr = 2e-4,
            double boundaryContinuityWeight = 0.1,
            uint fakeScoreStepsPerGenStep = 2u,
            uint gradHorizonChunks = 0u,
            uint weightSyncEvery = 0u,
            bool normalizeDmdGrad = true)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            FakeScoreLr = fakeScoreLr;
            BoundaryContinuityWeight = boundaryContinuityWeight;
            FakeScoreStepsPerGenStep = fakeScoreStepsPerGenStep;
            GradHorizonChunks = gradHorizonChunks;
            WeightSyncEvery = weightSyncEvery;
            NormalizeDmdGrad = normalizeDmdGrad;
        }

        public static SelfForcingConfig Default => new SelfForcingConfig(learningRate: 1e-4);

        internal SynopRlSelfForcingConfigNative ToNative()
        {
            SynopRlSelfForcingConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.FakeScoreLr = FakeScoreLr;
            raw.BoundaryContinuityWeight = BoundaryContinuityWeight;
            raw.FakeScoreStepsPerGenStep = FakeScoreStepsPerGenStep;
            raw.GradHorizonChunks = GradHorizonChunks;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.NormalizeDmdGrad = NormalizeDmdGrad ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed Audio LM GRPO trainer configuration mirroring `SynopRlAudioLmGrpoConfig` (176B C99 POD).</summary>
    public readonly struct AudioLmGrpoConfig
    {
        private static readonly double[] DefaultCodebookWeights =
            new double[] { 1.0, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0 };

        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double ClipLow;
        public readonly double ClipHigh;
        public readonly double KlBeta;
        public readonly double TextWeight;
        public readonly double AlignmentPenaltyWeight;
        public readonly double MinFramesPerTok;
        public readonly double MaxFramesPerTok;
        public readonly double[] CodebookWeights;
        public readonly uint NumCodebooks;
        public readonly uint GroupSize;
        public readonly uint PpoEpochs;
        public readonly KlKind KlKind;
        public readonly GrpoAdvantageKind AdvantageKind;
        public readonly uint MaxTextLen;
        public readonly uint MaxAudioFrames;
        public readonly uint WeightSyncEvery;
        public readonly bool UseCachedRef;

        public AudioLmGrpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double clipLow = 0.2,
            double clipHigh = 0.2,
            double klBeta = 0.04,
            double textWeight = 1.0,
            double alignmentPenaltyWeight = 0.05,
            double minFramesPerTok = 1.0,
            double maxFramesPerTok = 8.0,
            double[]? codebookWeights = null,
            uint numCodebooks = 2u,
            uint groupSize = 2u,
            uint ppoEpochs = 1u,
            KlKind klKind = KlKind.K3,
            GrpoAdvantageKind advantageKind = GrpoAdvantageKind.StandardGrpo,
            uint maxTextLen = 64u,
            uint maxAudioFrames = 64u,
            uint weightSyncEvery = 0u,
            bool useCachedRef = true)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            ClipLow = clipLow;
            ClipHigh = clipHigh;
            KlBeta = klBeta;
            TextWeight = textWeight;
            AlignmentPenaltyWeight = alignmentPenaltyWeight;
            MinFramesPerTok = minFramesPerTok;
            MaxFramesPerTok = maxFramesPerTok;
            CodebookWeights = codebookWeights ?? DefaultCodebookWeights;
            NumCodebooks = numCodebooks;
            GroupSize = groupSize;
            PpoEpochs = ppoEpochs;
            KlKind = klKind;
            AdvantageKind = advantageKind;
            MaxTextLen = maxTextLen;
            MaxAudioFrames = maxAudioFrames;
            WeightSyncEvery = weightSyncEvery;
            UseCachedRef = useCachedRef;
        }

        public static AudioLmGrpoConfig Default => new AudioLmGrpoConfig(learningRate: 1e-4);

        internal unsafe SynopRlAudioLmGrpoConfigNative ToNative()
        {
            SynopRlAudioLmGrpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.ClipLow = ClipLow;
            raw.ClipHigh = ClipHigh;
            raw.KlBeta = KlBeta;
            raw.TextWeight = TextWeight;
            raw.AlignmentPenaltyWeight = AlignmentPenaltyWeight;
            raw.MinFramesPerTok = MinFramesPerTok;
            raw.MaxFramesPerTok = MaxFramesPerTok;
            double[] cbw = CodebookWeights ?? DefaultCodebookWeights;
            int n = cbw.Length < 8 ? cbw.Length : 8;
            for (int i = 0; i < n; i++)
            {
                raw.CodebookWeights[i] = cbw[i];
            }
            raw.NumCodebooks = NumCodebooks;
            raw.GroupSize = GroupSize;
            raw.PpoEpochs = PpoEpochs;
            raw.KlKind = (uint)KlKind;
            raw.AdvantageKind = (uint)AdvantageKind;
            raw.MaxTextLen = MaxTextLen;
            raw.MaxAudioFrames = MaxAudioFrames;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed Audio LM DPO trainer configuration mirroring `SynopRlAudioLmDpoConfig` (128B C99 POD).</summary>
    public readonly struct AudioLmDpoConfig
    {
        private static readonly double[] DefaultCodebookWeights =
            new double[] { 1.0, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0 };

        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double Beta;
        public readonly double LabelSmoothing;
        public readonly double SimpoGamma;
        public readonly double TextWeight;
        public readonly double[] CodebookWeights;
        public readonly DpoKind DpoKind;
        public readonly uint NumCodebooks;
        public readonly bool LengthNormalize;
        public readonly bool UseCachedRef;

        public AudioLmDpoConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double beta = 0.1,
            double labelSmoothing = 0.0,
            double simpoGamma = 0.5,
            double textWeight = 1.0,
            double[]? codebookWeights = null,
            DpoKind dpoKind = DpoKind.Sigmoid,
            uint numCodebooks = 2u,
            bool lengthNormalize = true,
            bool useCachedRef = false)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Beta = beta;
            LabelSmoothing = labelSmoothing;
            SimpoGamma = simpoGamma;
            TextWeight = textWeight;
            CodebookWeights = codebookWeights ?? DefaultCodebookWeights;
            DpoKind = dpoKind;
            NumCodebooks = numCodebooks;
            LengthNormalize = lengthNormalize;
            UseCachedRef = useCachedRef;
        }

        public static AudioLmDpoConfig Default => new AudioLmDpoConfig(learningRate: 1e-4);

        internal unsafe SynopRlAudioLmDpoConfigNative ToNative()
        {
            SynopRlAudioLmDpoConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.Beta = Beta;
            raw.LabelSmoothing = LabelSmoothing;
            raw.SimpoGamma = SimpoGamma;
            raw.TextWeight = TextWeight;
            double[] cbw = CodebookWeights ?? DefaultCodebookWeights;
            int n = cbw.Length < 8 ? cbw.Length : 8;
            for (int i = 0; i < n; i++)
            {
                raw.CodebookWeights[i] = cbw[i];
            }
            raw.DpoKind = (uint)DpoKind;
            raw.NumCodebooks = NumCodebooks;
            raw.LengthNormalize = LengthNormalize ? (byte)1 : (byte)0;
            raw.UseCachedRef = UseCachedRef ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed Audio LM OPD trainer configuration mirroring `SynopRlAudioLmOpdConfig` (144B C99 POD).</summary>
    public readonly struct AudioLmOpdConfig
    {
        private static readonly double[] DefaultCodebookWeights =
            new double[] { 1.0, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0 };

        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double TextWeight;
        public readonly double AcousticAnchorWeight;
        public readonly double JsdBeta;
        public readonly double SkewAlpha;
        public readonly double[] CodebookWeights;
        public readonly AudioOpdMode Mode;
        public readonly OpdMode OpdKind;
        public readonly uint NumCodebooks;
        public readonly uint GroupSize;
        public readonly uint MaxTextLen;
        public readonly uint MaxAudioFrames;
        public readonly uint WeightSyncEvery;

        public AudioLmOpdConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double textWeight = 1.0,
            double acousticAnchorWeight = 0.2,
            double jsdBeta = 0.5,
            double skewAlpha = 0.1,
            double[]? codebookWeights = null,
            AudioOpdMode mode = AudioOpdMode.SpeechToSpeech,
            OpdMode opdKind = OpdMode.ReverseKl,
            uint numCodebooks = 2u,
            uint groupSize = 2u,
            uint maxTextLen = 64u,
            uint maxAudioFrames = 64u,
            uint weightSyncEvery = 0u)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            TextWeight = textWeight;
            AcousticAnchorWeight = acousticAnchorWeight;
            JsdBeta = jsdBeta;
            SkewAlpha = skewAlpha;
            CodebookWeights = codebookWeights ?? DefaultCodebookWeights;
            Mode = mode;
            OpdKind = opdKind;
            NumCodebooks = numCodebooks;
            GroupSize = groupSize;
            MaxTextLen = maxTextLen;
            MaxAudioFrames = maxAudioFrames;
            WeightSyncEvery = weightSyncEvery;
        }

        public static AudioLmOpdConfig Default => new AudioLmOpdConfig(learningRate: 1e-4);

        internal unsafe SynopRlAudioLmOpdConfigNative ToNative()
        {
            SynopRlAudioLmOpdConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.TextWeight = TextWeight;
            raw.AcousticAnchorWeight = AcousticAnchorWeight;
            raw.JsdBeta = JsdBeta;
            raw.SkewAlpha = SkewAlpha;
            double[] cbw = CodebookWeights ?? DefaultCodebookWeights;
            int n = cbw.Length < 8 ? cbw.Length : 8;
            for (int i = 0; i < n; i++)
            {
                raw.CodebookWeights[i] = cbw[i];
            }
            raw.Mode = (uint)Mode;
            raw.OpdKind = (uint)OpdKind;
            raw.NumCodebooks = NumCodebooks;
            raw.GroupSize = GroupSize;
            raw.MaxTextLen = MaxTextLen;
            raw.MaxAudioFrames = MaxAudioFrames;
            raw.WeightSyncEvery = WeightSyncEvery;
            return raw;
        }
    }

    /// <summary>Managed DMD / DMD2 trainer configuration mirroring `SynopRlDmdConfig` (56B C99 POD).</summary>
    public readonly struct DmdConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double FakeScoreLr;
        public readonly double GanWeight;
        public readonly double RegressionAnchorWeight;
        public readonly uint FakeScoreStepsPerGenStep;
        public readonly uint WeightSyncEvery;
        public readonly bool NormalizeDmdGrad;

        public DmdConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double fakeScoreLr = 2e-4,
            double ganWeight = 0.0,
            double regressionAnchorWeight = 0.0,
            uint fakeScoreStepsPerGenStep = 2u,
            uint weightSyncEvery = 0u,
            bool normalizeDmdGrad = true)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            FakeScoreLr = fakeScoreLr;
            GanWeight = ganWeight;
            RegressionAnchorWeight = regressionAnchorWeight;
            FakeScoreStepsPerGenStep = fakeScoreStepsPerGenStep;
            WeightSyncEvery = weightSyncEvery;
            NormalizeDmdGrad = normalizeDmdGrad;
        }

        public static DmdConfig Default => new DmdConfig(learningRate: 1e-4);

        internal SynopRlDmdConfigNative ToNative()
        {
            SynopRlDmdConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.FakeScoreLr = FakeScoreLr;
            raw.GanWeight = GanWeight;
            raw.RegressionAnchorWeight = RegressionAnchorWeight;
            raw.FakeScoreStepsPerGenStep = FakeScoreStepsPerGenStep;
            raw.WeightSyncEvery = WeightSyncEvery;
            raw.NormalizeDmdGrad = NormalizeDmdGrad ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed sCM consistency trainer configuration mirroring `SynopRlScmConfig` (32B C99 POD).</summary>
    public readonly struct ScmConfig
    {
        public readonly double LearningRate;
        public readonly double MaxGradNorm;
        public readonly double HuberC;
        public readonly uint TangentWarmupSteps;

        public ScmConfig(
            double learningRate = 1e-4,
            double maxGradNorm = 1.0,
            double huberC = 0.05,
            uint tangentWarmupSteps = 10u)
        {
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            HuberC = huberC;
            TangentWarmupSteps = tangentWarmupSteps;
        }

        public static ScmConfig Default => new ScmConfig(learningRate: 1e-4);

        internal SynopRlScmConfigNative ToNative()
        {
            SynopRlScmConfigNative raw = default;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm;
            raw.HuberC = HuberC;
            raw.TangentWarmupSteps = TangentWarmupSteps;
            return raw;
        }
    }

    // ========================================================================
    // Managed Batch Inputs, Callback Views & Output Structs
    // ========================================================================

    public readonly struct ConditioningPrompt
    {
        public readonly ulong PromptId;
        public readonly float[] Conditioning;

        public ConditioningPrompt(ulong promptId, float[] conditioning)
        {
            PromptId = promptId;
            Conditioning = conditioning ?? Array.Empty<float>();
        }
    }

    public readonly struct ControlActResult
    {
        public readonly float LogProb;
        public readonly float Value;

        public ControlActResult(float logProb, float value)
        {
            LogProb = logProb;
            Value = value;
        }
    }

    public readonly struct ControlEvalResult
    {
        public readonly float LogProb;
        public readonly float Value;
        public readonly float Entropy;

        public ControlEvalResult(float logProb, float value, float entropy)
        {
            LogProb = logProb;
            Value = value;
            Entropy = entropy;
        }
    }

    public readonly ref struct ControlUpdateInput
    {
        public readonly ReadOnlySpan<float> ObsFlat;
        public readonly nuint ObsDim;
        public readonly ReadOnlySpan<float> ActionsFlat;
        public readonly nuint ActionStride;
        public readonly ReadOnlySpan<float> LogProbGrads;
        public readonly ReadOnlySpan<float> Returns;
        public readonly double VfCoef;
        public readonly double LearningRate;
        public readonly double? MaxGradNorm;

        public ControlUpdateInput(
            ReadOnlySpan<float> obsFlat,
            nuint obsDim,
            ReadOnlySpan<float> actionsFlat,
            nuint actionStride,
            ReadOnlySpan<float> logProbGrads,
            ReadOnlySpan<float> returns,
            double vfCoef,
            double learningRate,
            double? maxGradNorm)
        {
            ObsFlat = obsFlat;
            ObsDim = obsDim;
            ActionsFlat = actionsFlat;
            ActionStride = actionStride;
            LogProbGrads = logProbGrads;
            Returns = returns;
            VfCoef = vfCoef;
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
        }
    }

    public readonly struct SacQPair
    {
        public readonly float Q1;
        public readonly float Q2;

        public SacQPair(float q1, float q2)
        {
            Q1 = q1;
            Q2 = q2;
        }
    }

    public readonly ref struct SacCriticsUpdateInput
    {
        public readonly ReadOnlySpan<float> ObsFlat;
        public readonly nuint ObsDim;
        public readonly ReadOnlySpan<float> ActionsFlat;
        public readonly nuint ActionDim;
        public readonly ReadOnlySpan<float> Targets;
        public readonly ReadOnlySpan<float> IsWeights;
        public readonly double LearningRate;

        public SacCriticsUpdateInput(
            ReadOnlySpan<float> obsFlat,
            nuint obsDim,
            ReadOnlySpan<float> actionsFlat,
            nuint actionDim,
            ReadOnlySpan<float> targets,
            ReadOnlySpan<float> isWeights,
            double learningRate)
        {
            ObsFlat = obsFlat;
            ObsDim = obsDim;
            ActionsFlat = actionsFlat;
            ActionDim = actionDim;
            Targets = targets;
            IsWeights = isWeights;
            LearningRate = learningRate;
        }
    }

    public readonly ref struct DqnUpdateInput
    {
        public readonly ReadOnlySpan<float> ObsFlat;
        public readonly nuint ObsDim;
        public readonly ReadOnlySpan<uint> Actions;
        public readonly ReadOnlySpan<float> Targets;
        public readonly ReadOnlySpan<float> IsWeights;
        public readonly double HuberDelta;
        public readonly double LearningRate;

        public DqnUpdateInput(
            ReadOnlySpan<float> obsFlat,
            nuint obsDim,
            ReadOnlySpan<uint> actions,
            ReadOnlySpan<float> targets,
            ReadOnlySpan<float> isWeights,
            double huberDelta,
            double learningRate)
        {
            ObsFlat = obsFlat;
            ObsDim = obsDim;
            Actions = actions;
            Targets = targets;
            IsWeights = isWeights;
            HuberDelta = huberDelta;
            LearningRate = learningRate;
        }
    }

    public readonly ref struct WorldUpdateInput
    {
        public readonly ReadOnlySpan<float> ObsFlat;
        public readonly nuint ObsDim;
        public readonly ReadOnlySpan<float> ActionsFlat;
        public readonly nuint ActionDim;
        public readonly ReadOnlySpan<float> Rewards;
        public readonly ReadOnlySpan<float> NextObsFlat;
        public readonly ReadOnlySpan<byte> Terminated;
        public readonly double LearningRate;

        public WorldUpdateInput(
            ReadOnlySpan<float> obsFlat,
            nuint obsDim,
            ReadOnlySpan<float> actionsFlat,
            nuint actionDim,
            ReadOnlySpan<float> rewards,
            ReadOnlySpan<float> nextObsFlat,
            ReadOnlySpan<byte> terminated,
            double learningRate)
        {
            ObsFlat = obsFlat;
            ObsDim = obsDim;
            ActionsFlat = actionsFlat;
            ActionDim = actionDim;
            Rewards = rewards;
            NextObsFlat = nextObsFlat;
            Terminated = terminated;
            LearningRate = learningRate;
        }
    }

    public readonly ref struct WorldImagineViews
    {
        public readonly ReadOnlySpan<float> StartObsFlat;
        public readonly nuint BatchSize;
        public readonly nuint ObsDim;
        public readonly nuint Horizon;
        public readonly nuint LatentDim;
        public readonly nuint ActionDim;
        public readonly Span<float> OutLatentsFlat;
        public readonly Span<float> OutActionsFlat;
        public readonly Span<float> OutRewardsFlat;
        public readonly Span<float> OutContinuesFlat;
        public readonly Span<float> OutValuesFlat;
        public readonly Span<float> OutLogProbsFlat;

        public WorldImagineViews(
            ReadOnlySpan<float> startObsFlat,
            nuint batchSize,
            nuint obsDim,
            nuint horizon,
            nuint latentDim,
            nuint actionDim,
            Span<float> outLatentsFlat,
            Span<float> outActionsFlat,
            Span<float> outRewardsFlat,
            Span<float> outContinuesFlat,
            Span<float> outValuesFlat,
            Span<float> outLogProbsFlat)
        {
            StartObsFlat = startObsFlat;
            BatchSize = batchSize;
            ObsDim = obsDim;
            Horizon = horizon;
            LatentDim = latentDim;
            ActionDim = actionDim;
            OutLatentsFlat = outLatentsFlat;
            OutActionsFlat = outActionsFlat;
            OutRewardsFlat = outRewardsFlat;
            OutContinuesFlat = outContinuesFlat;
            OutValuesFlat = outValuesFlat;
            OutLogProbsFlat = outLogProbsFlat;
        }
    }

    public readonly ref struct WorldUpdateAcInput
    {
        public readonly ReadOnlySpan<float> LatentsFlat;
        public readonly ReadOnlySpan<float> LambdaReturnsFlat;
        public readonly ReadOnlySpan<float> AdvantagesFlat;
        public readonly nuint BatchSize;
        public readonly nuint Horizon;
        public readonly nuint LatentDim;
        public readonly double LearningRate;

        public WorldUpdateAcInput(
            ReadOnlySpan<float> latentsFlat,
            ReadOnlySpan<float> lambdaReturnsFlat,
            ReadOnlySpan<float> advantagesFlat,
            nuint batchSize,
            nuint horizon,
            nuint latentDim,
            double learningRate)
        {
            LatentsFlat = latentsFlat;
            LambdaReturnsFlat = lambdaReturnsFlat;
            AdvantagesFlat = advantagesFlat;
            BatchSize = batchSize;
            Horizon = horizon;
            LatentDim = latentDim;
            LearningRate = learningRate;
        }
    }

    public readonly struct WorldUpdateAcResult
    {
        public readonly double ActorLoss;
        public readonly double CriticLoss;
        public readonly double GradNorm;
        public readonly ulong? WeightGeneration;

        public WorldUpdateAcResult(
            double actorLoss,
            double criticLoss,
            double gradNorm,
            ulong? weightGeneration = null)
        {
            ActorLoss = actorLoss;
            CriticLoss = criticLoss;
            GradNorm = gradNorm;
            WeightGeneration = weightGeneration;
        }
    }

    public readonly ref struct DenoisingSampleView
    {
        public readonly ulong SampleId;
        public readonly ulong GroupId;
        public readonly ReadOnlySpan<float> Timesteps;
        public readonly ReadOnlySpan<float> StepLogProbs;
        public readonly ReadOnlySpan<float> FinalSample;
        public readonly ReadOnlySpan<float> PromptEmbedding;

        public DenoisingSampleView(
            ulong sampleId,
            ulong groupId,
            ReadOnlySpan<float> timesteps,
            ReadOnlySpan<float> stepLogProbs,
            ReadOnlySpan<float> finalSample,
            ReadOnlySpan<float> promptEmbedding)
        {
            SampleId = sampleId;
            GroupId = groupId;
            Timesteps = timesteps;
            StepLogProbs = stepLogProbs;
            FinalSample = finalSample;
            PromptEmbedding = promptEmbedding;
        }
    }

    public readonly struct DenoisingRolloutOutput
    {
        private static readonly nuint[] DefaultLatentShape = new nuint[] { 1, 1, 1, 1, 1 };

        public readonly nuint[] LatentShape;
        public readonly float[] Timesteps;
        public readonly float[] StepLogProbs;
        public readonly float[]? StepRefLogProbs;
        public readonly float[] FinalSample;

        public DenoisingRolloutOutput(
            float[] timesteps,
            float[] stepLogProbs,
            float[] finalSample,
            float[]? stepRefLogProbs = null,
            nuint[]? latentShape = null)
        {
            LatentShape = (latentShape != null && latentShape.Length == 5) ? latentShape : DefaultLatentShape;
            Timesteps = timesteps ?? Array.Empty<float>();
            StepLogProbs = stepLogProbs ?? Array.Empty<float>();
            StepRefLogProbs = stepRefLogProbs;
            FinalSample = finalSample ?? Array.Empty<float>();
        }
    }

    public readonly struct DiffusionDpoPairInput
    {
        public readonly ulong PromptId;
        public readonly float[] ChosenPred;
        public readonly float[] ChosenTarget;
        public readonly float[]? ChosenRef;
        public readonly float[] RejectedPred;
        public readonly float[] RejectedTarget;
        public readonly float[]? RejectedRef;

        public DiffusionDpoPairInput(
            ulong promptId,
            float[] chosenPred,
            float[] chosenTarget,
            float[] rejectedPred,
            float[] rejectedTarget,
            float[]? chosenRef = null,
            float[]? rejectedRef = null)
        {
            PromptId = promptId;
            ChosenPred = chosenPred ?? Array.Empty<float>();
            ChosenTarget = chosenTarget ?? Array.Empty<float>();
            ChosenRef = chosenRef;
            RejectedPred = rejectedPred ?? Array.Empty<float>();
            RejectedTarget = rejectedTarget ?? Array.Empty<float>();
            RejectedRef = rejectedRef;
        }
    }

    public readonly struct ReflTrajectoryInput
    {
        public readonly float[] Pred;
        public readonly float[]? Ref;
        public readonly float[] FinalSample;
        public readonly float[] PromptEmbedding;

        public ReflTrajectoryInput(
            float[] pred,
            float[] finalSample,
            float[] promptEmbedding,
            float[]? reference = null)
        {
            Pred = pred ?? Array.Empty<float>();
            Ref = reference;
            FinalSample = finalSample ?? Array.Empty<float>();
            PromptEmbedding = promptEmbedding ?? Array.Empty<float>();
        }
    }

    public readonly ref struct VideoSampleView
    {
        public readonly ulong SampleId;
        public readonly ulong GroupId;
        public readonly ReadOnlySpan<float> ChunkLogProbs;
        public readonly ReadOnlySpan<float> FrameLatentsFlat;
        public readonly nuint NumFrames;
        public readonly nuint FrameLatentDim;
        public readonly ReadOnlySpan<float> Conditioning;

        public VideoSampleView(
            ulong sampleId,
            ulong groupId,
            ReadOnlySpan<float> chunkLogProbs,
            ReadOnlySpan<float> frameLatentsFlat,
            nuint numFrames,
            nuint frameLatentDim,
            ReadOnlySpan<float> conditioning)
        {
            SampleId = sampleId;
            GroupId = groupId;
            ChunkLogProbs = chunkLogProbs;
            FrameLatentsFlat = frameLatentsFlat;
            NumFrames = numFrames;
            FrameLatentDim = frameLatentDim;
            Conditioning = conditioning;
        }
    }

    public readonly struct VideoRolloutOutput
    {
        private static readonly nuint[] DefaultLatentShape = new nuint[] { 1, 2, 1, 1, 1 };

        public readonly nuint[] LatentShape;
        public readonly float[] ChunkLogProbs;
        public readonly float[]? ChunkRefLogProbs;
        public readonly float[] FrameLatentsFlat;
        public readonly nuint NumFrames;
        public readonly float Fps;

        public VideoRolloutOutput(
            float[] chunkLogProbs,
            float[] frameLatentsFlat,
            nuint numFrames,
            float fps = 24.0f,
            float[]? chunkRefLogProbs = null,
            nuint[]? latentShape = null)
        {
            LatentShape = (latentShape != null && latentShape.Length == 5) ? latentShape : DefaultLatentShape;
            ChunkLogProbs = chunkLogProbs ?? Array.Empty<float>();
            ChunkRefLogProbs = chunkRefLogProbs;
            FrameLatentsFlat = frameLatentsFlat ?? Array.Empty<float>();
            NumFrames = numFrames;
            Fps = fps;
        }
    }

    public readonly struct SelfForcingVideoItemInput
    {
        public readonly float[][] ChunkNoises;
        public readonly float[][] ChunkDiffNoises;
        public readonly float[] ChunkTimesteps;
        public readonly float[] PromptConditioning;

        public SelfForcingVideoItemInput(
            float[][] chunkNoises,
            float[][] chunkDiffNoises,
            float[] chunkTimesteps,
            float[] promptConditioning)
        {
            ChunkNoises = chunkNoises ?? Array.Empty<float[]>();
            ChunkDiffNoises = chunkDiffNoises ?? Array.Empty<float[]>();
            ChunkTimesteps = chunkTimesteps ?? Array.Empty<float>();
            PromptConditioning = promptConditioning ?? Array.Empty<float>();
        }
    }

    public readonly ref struct AudioLmSampleView
    {
        public readonly ulong SampleId;
        public readonly ulong GroupId;
        public readonly ReadOnlySpan<uint> TextIds;
        public readonly ReadOnlySpan<uint> CbTokensFlat;
        public readonly nuint NumCodebooks;
        public readonly nuint AudioFrames;

        public AudioLmSampleView(
            ulong sampleId,
            ulong groupId,
            ReadOnlySpan<uint> textIds,
            ReadOnlySpan<uint> cbTokensFlat,
            nuint numCodebooks,
            nuint audioFrames)
        {
            SampleId = sampleId;
            GroupId = groupId;
            TextIds = textIds;
            CbTokensFlat = cbTokensFlat;
            NumCodebooks = numCodebooks;
            AudioFrames = audioFrames;
        }
    }

    public readonly struct AudioLmRolloutOutput
    {
        public readonly uint[] TextIds;
        public readonly float[] TextOldLogProbs;
        public readonly float[]? TextRefLogProbs;
        public readonly uint[][] CodebookTokens;
        public readonly float[][] CodebookOldLogProbs;
        public readonly float[][]? CodebookRefLogProbs;
        public readonly uint SampleRateHz;
        public readonly float FrameRateHz;

        public AudioLmRolloutOutput(
            uint[] textIds,
            float[] textOldLogProbs,
            uint[][] codebookTokens,
            float[][] codebookOldLogProbs,
            float[]? textRefLogProbs = null,
            float[][]? codebookRefLogProbs = null,
            uint sampleRateHz = 24000u,
            float frameRateHz = 25.0f)
        {
            TextIds = textIds ?? Array.Empty<uint>();
            TextOldLogProbs = textOldLogProbs ?? Array.Empty<float>();
            TextRefLogProbs = textRefLogProbs;
            CodebookTokens = codebookTokens ?? Array.Empty<uint[]>();
            CodebookOldLogProbs = codebookOldLogProbs ?? Array.Empty<float[]>();
            CodebookRefLogProbs = codebookRefLogProbs;
            SampleRateHz = sampleRateHz;
            FrameRateHz = frameRateHz;
        }
    }

    public readonly struct AudioLmDpoPairInput
    {
        public readonly ulong PromptId;
        public readonly uint[] ChosenTextIds;
        public readonly uint[] ChosenCbTokensFlat;
        public readonly nuint ChosenAudioFrames;
        public readonly uint[] RejectedTextIds;
        public readonly uint[] RejectedCbTokensFlat;
        public readonly nuint RejectedAudioFrames;

        public AudioLmDpoPairInput(
            ulong promptId,
            uint[] chosenTextIds,
            uint[] chosenCbTokensFlat,
            nuint chosenAudioFrames,
            uint[] rejectedTextIds,
            uint[] rejectedCbTokensFlat,
            nuint rejectedAudioFrames)
        {
            PromptId = promptId;
            ChosenTextIds = chosenTextIds ?? Array.Empty<uint>();
            ChosenCbTokensFlat = chosenCbTokensFlat ?? Array.Empty<uint>();
            ChosenAudioFrames = chosenAudioFrames;
            RejectedTextIds = rejectedTextIds ?? Array.Empty<uint>();
            RejectedCbTokensFlat = rejectedCbTokensFlat ?? Array.Empty<uint>();
            RejectedAudioFrames = rejectedAudioFrames;
        }
    }

    public readonly ref struct GeneratorApplyStepInput
    {
        public readonly ReadOnlySpan<float> NoiseFlat;
        public readonly ReadOnlySpan<nuint> NoiseLens;
        public readonly ReadOnlySpan<float> CondsFlat;
        public readonly ReadOnlySpan<nuint> CondLens;
        public readonly ReadOnlySpan<float> Timesteps;
        public readonly ReadOnlySpan<float> OutputGradsFlat;
        public readonly ReadOnlySpan<nuint> GradLens;
        public readonly double LearningRate;
        public readonly double? MaxGradNorm;

        public GeneratorApplyStepInput(
            ReadOnlySpan<float> noiseFlat,
            ReadOnlySpan<nuint> noiseLens,
            ReadOnlySpan<float> condsFlat,
            ReadOnlySpan<nuint> condLens,
            ReadOnlySpan<float> timesteps,
            ReadOnlySpan<float> outputGradsFlat,
            ReadOnlySpan<nuint> gradLens,
            double learningRate,
            double? maxGradNorm)
        {
            NoiseFlat = noiseFlat;
            NoiseLens = noiseLens;
            CondsFlat = condsFlat;
            CondLens = condLens;
            Timesteps = timesteps;
            OutputGradsFlat = outputGradsFlat;
            GradLens = gradLens;
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
        }
    }

    public readonly ref struct ScoreCriticUpdateInput
    {
        public readonly ReadOnlySpan<float> NoisyFlat;
        public readonly ReadOnlySpan<nuint> NoisyLens;
        public readonly ReadOnlySpan<float> CondsFlat;
        public readonly ReadOnlySpan<nuint> CondLens;
        public readonly ReadOnlySpan<float> Timesteps;
        public readonly ReadOnlySpan<float> TargetsFlat;
        public readonly double LearningRate;

        public ScoreCriticUpdateInput(
            ReadOnlySpan<float> noisyFlat,
            ReadOnlySpan<nuint> noisyLens,
            ReadOnlySpan<float> condsFlat,
            ReadOnlySpan<nuint> condLens,
            ReadOnlySpan<float> timesteps,
            ReadOnlySpan<float> targetsFlat,
            double learningRate)
        {
            NoisyFlat = noisyFlat;
            NoisyLens = noisyLens;
            CondsFlat = condsFlat;
            CondLens = condLens;
            Timesteps = timesteps;
            TargetsFlat = targetsFlat;
            LearningRate = learningRate;
        }
    }

    public readonly ref struct GanUpdateInput
    {
        public readonly ReadOnlySpan<float> RealNoisyFlat;
        public readonly ReadOnlySpan<float> FakeNoisyFlat;
        public readonly ReadOnlySpan<nuint> LatentLens;
        public readonly ReadOnlySpan<float> CondsFlat;
        public readonly ReadOnlySpan<nuint> CondLens;
        public readonly ReadOnlySpan<float> Timesteps;
        public readonly double LearningRate;

        public GanUpdateInput(
            ReadOnlySpan<float> realNoisyFlat,
            ReadOnlySpan<float> fakeNoisyFlat,
            ReadOnlySpan<nuint> latentLens,
            ReadOnlySpan<float> condsFlat,
            ReadOnlySpan<nuint> condLens,
            ReadOnlySpan<float> timesteps,
            double learningRate)
        {
            RealNoisyFlat = realNoisyFlat;
            FakeNoisyFlat = fakeNoisyFlat;
            LatentLens = latentLens;
            CondsFlat = condsFlat;
            CondLens = condLens;
            Timesteps = timesteps;
            LearningRate = learningRate;
        }
    }

    public readonly struct DmdBatchItemInput
    {
        public readonly float[] Noise;
        public readonly float[] DiffusionNoise;
        public readonly float[] Conditioning;
        public readonly float Timestep;
        public readonly float[]? RealSample;
        public readonly float[]? OdeAnchor;

        public DmdBatchItemInput(
            float[] noise,
            float[] diffusionNoise,
            float[] conditioning,
            float timestep = 0.5f,
            float[]? realSample = null,
            float[]? odeAnchor = null)
        {
            Noise = noise ?? Array.Empty<float>();
            DiffusionNoise = diffusionNoise ?? Array.Empty<float>();
            Conditioning = conditioning ?? Array.Empty<float>();
            Timestep = timestep;
            RealSample = realSample;
            OdeAnchor = odeAnchor;
        }
    }

    public readonly struct ScmBatchItemInput
    {
        public readonly float[] CleanSample;
        public readonly float[] Noise;
        public readonly float[] Conditioning;
        public readonly float THigh;
        public readonly float TLow;

        public ScmBatchItemInput(
            float[] cleanSample,
            float[] noise,
            float[] conditioning,
            float tHigh = 0.6f,
            float tLow = 0.4f)
        {
            CleanSample = cleanSample ?? Array.Empty<float>();
            Noise = noise ?? Array.Empty<float>();
            Conditioning = conditioning ?? Array.Empty<float>();
            THigh = tHigh;
            TLow = tLow;
        }
    }

    // ========================================================================
    // Managed Callback Delegates (Zero-GC Span / Ref-Struct Friendly)
    // ========================================================================

    public delegate SynopResult<ControlActResult> ControlActCallback(ReadOnlySpan<float> obs, Span<float> outAction);
    public delegate SynopResult<float> ControlValueCallback(ReadOnlySpan<float> obs);
    public delegate SynopResult<ControlEvalResult> ControlEvalCallback(ReadOnlySpan<float> obs, ReadOnlySpan<float> action);
    public delegate SynopResult<ApplyStepResult> ControlUpdateCallback(ControlUpdateInput input);
    public delegate SynopResult<float> SacSampleCallback(ReadOnlySpan<float> obs, bool deterministic, Span<float> outAction);
    public delegate SynopResult<SacQPair> SacEvalQCallback(ReadOnlySpan<float> obs, ReadOnlySpan<float> action);
    public delegate SynopResult<ApplyStepResult> SacUpdateCriticsCallback(SacCriticsUpdateInput input);
    public delegate SynopResult<ApplyStepResult> SacUpdateActorCallback(ReadOnlySpan<float> obsFlat, nuint obsDim, double alpha, double learningRate);
    public delegate SynopUnitResult SoftTargetUpdateCallback(double tau);
    public delegate SynopUnitResult DqnQValuesCallback(ReadOnlySpan<float> obs, Span<float> outQValues);
    public delegate SynopResult<ApplyStepResult> DqnUpdateCallback(DqnUpdateInput input);
    public delegate SynopResult<WorldModelUpdateStats> WorldUpdateCallback(WorldUpdateInput input);
    public delegate SynopUnitResult WorldImagineCallback(WorldImagineViews views);
    public delegate SynopResult<WorldUpdateAcResult> WorldUpdateAcCallback(WorldUpdateAcInput input);
    public delegate SynopUnitResult DenoisingVecCallback(DenoisingSampleView sample, Span<float> outValues);
    public delegate SynopResult<DenoisingRolloutOutput> DenoisingRolloutCallback(ulong promptId, ReadOnlySpan<float> conditioning, nuint groupMemberIdx);
    public delegate SynopResult<float> DenoisingRewardCallback(ulong sampleId, ulong groupId, ReadOnlySpan<float> finalSample, ReadOnlySpan<float> promptEmbedding);
    public delegate SynopResult<float> DiffRewardCallback(ReadOnlySpan<float> pred, ReadOnlySpan<float> finalSample, ReadOnlySpan<float> promptEmbedding, Span<float> outGrad);
    public delegate SynopUnitResult VideoVecCallback(VideoSampleView sample, Span<float> outValues);
    public delegate SynopResult<VideoRolloutOutput> VideoRolloutCallback(ulong promptId, ReadOnlySpan<float> conditioning, nuint groupMemberIdx, nuint frameLatentDim);
    public delegate SynopResult<float> VideoRewardCallback(ulong sampleId, ulong groupId, ReadOnlySpan<float> frameLatentsFlat, nuint numFrames, nuint frameLatentDim, ReadOnlySpan<float> conditioning, float fps);
    public delegate SynopUnitResult AudioLmVecCallback(AudioLmSampleView sample, Span<float> outValues);
    public delegate SynopResult<AudioLmRolloutOutput> AudioLmRolloutCallback(ulong promptId, ReadOnlySpan<uint> promptTokens, nuint groupMemberIdx, nuint numCodebooks);
    public delegate SynopResult<float> AudioLmRewardCallback(AudioLmSampleView sample, uint sampleRateHz, float frameRateHz);
    public delegate SynopUnitResult GeneratorCallback(ReadOnlySpan<float> input, ReadOnlySpan<float> conditioning, float timestep, Span<float> outSample);
    public delegate SynopResult<ApplyStepResult> GeneratorApplyStepCallback(GeneratorApplyStepInput input);
    public delegate SynopResult<double> ScoreCriticUpdateCallback(ScoreCriticUpdateInput input);
    public delegate SynopResult<float> GanLogitCallback(ReadOnlySpan<float> noisyX, ReadOnlySpan<float> conditioning, float timestep);
    public delegate SynopResult<double> GanUpdateCallback(GanUpdateInput input);

    // ========================================================================
    // Unity IL2CPP AOT-Safe Static Reverse P/Invoke Callback Trampolines
    // ========================================================================

    internal sealed class RlTrainersCallbackBundle
    {
        internal EnvResetCallback? EnvReset;
        internal EnvStepCallback? EnvStep;
        internal ApplyStepCallback? ApplyStep;

        internal ControlActCallback? ControlAct;
        internal ControlValueCallback? ControlValue;
        internal ControlEvalCallback? ControlEval;
        internal ControlUpdateCallback? ControlUpdate;

        internal SacSampleCallback? SacSample;
        internal SacEvalQCallback? SacEvalQ;
        internal SacEvalQCallback? SacEvalTargetQ;
        internal SacUpdateCriticsCallback? SacUpdateCritics;
        internal SacUpdateActorCallback? SacUpdateActor;
        internal SoftTargetUpdateCallback? SoftTargetUpdate;

        internal DqnQValuesCallback? DqnQValues;
        internal DqnQValuesCallback? DqnTargetQValues;
        internal DqnUpdateCallback? DqnUpdate;

        internal WorldUpdateCallback? WorldUpdate;
        internal WorldImagineCallback? WorldImagine;
        internal WorldUpdateAcCallback? WorldUpdateAc;

        internal DenoisingVecCallback? DenoisingPolicyVec;
        internal DenoisingVecCallback? DenoisingRefVec;
        internal DenoisingRolloutCallback? DenoisingRollout;
        internal DenoisingRewardCallback? DenoisingReward;
        internal DiffRewardCallback? DiffReward;

        internal VideoVecCallback? VideoPolicyVec;
        internal VideoVecCallback? VideoRefVec;
        internal VideoRolloutCallback? VideoRollout;
        internal VideoRewardCallback? VideoReward;

        internal AudioLmVecCallback? AudioLmPolicyVec;
        internal AudioLmVecCallback? AudioLmRefOrTeacherVec;
        internal AudioLmVecCallback? AudioLmAcousticRefVec;
        internal AudioLmRolloutCallback? AudioLmRollout;
        internal AudioLmRewardCallback? AudioLmReward;

        internal GeneratorCallback? Generator;
        internal GeneratorCallback? RealScore;
        internal GeneratorCallback? FakeScore;
        internal GeneratorApplyStepCallback? GeneratorApplyStep;
        internal ScoreCriticUpdateCallback? ScoreCriticUpdate;
        internal GanLogitCallback? GanLogit;
        internal GanUpdateCallback? GanUpdate;
    }

    internal static unsafe class RlTrainersCallbackTrampolines
    {
        internal static readonly SynopRlDropFn DropGcHandle = DropGcHandleTrampoline;
        internal static readonly SynopRlEnvResetFn EnvReset = EnvResetTrampoline;
        internal static readonly SynopRlEnvStepFn EnvStep = EnvStepTrampoline;
        internal static readonly SynopRlApplyStepFn ApplyStep = ApplyStepTrampoline;

        internal static readonly SynopRlControlActFn ControlAct = ControlActTrampoline;
        internal static readonly SynopRlControlValueFn ControlValue = ControlValueTrampoline;
        internal static readonly SynopRlControlEvalFn ControlEval = ControlEvalTrampoline;
        internal static readonly SynopRlControlUpdateFn ControlUpdate = ControlUpdateTrampoline;

        internal static readonly SynopRlSacSampleFn SacSample = SacSampleTrampoline;
        internal static readonly SynopRlSacEvalQFn SacEvalQ = SacEvalQTrampoline;
        internal static readonly SynopRlSacEvalQFn SacEvalTargetQ = SacEvalTargetQTrampoline;
        internal static readonly SynopRlSacUpdateCriticsFn SacUpdateCritics = SacUpdateCriticsTrampoline;
        internal static readonly SynopRlSacUpdateActorFn SacUpdateActor = SacUpdateActorTrampoline;
        internal static readonly SynopRlSoftTargetUpdateFn SoftTargetUpdate = SoftTargetUpdateTrampoline;

        internal static readonly SynopRlDqnQValuesFn DqnQValues = DqnQValuesTrampoline;
        internal static readonly SynopRlDqnQValuesFn DqnTargetQValues = DqnTargetQValuesTrampoline;
        internal static readonly SynopRlDqnUpdateFn DqnUpdate = DqnUpdateTrampoline;

        internal static readonly SynopRlWorldUpdateFn WorldUpdate = WorldUpdateTrampoline;
        internal static readonly SynopRlWorldImagineFn WorldImagine = WorldImagineTrampoline;
        internal static readonly SynopRlWorldUpdateAcFn WorldUpdateAc = WorldUpdateAcTrampoline;

        internal static readonly SynopRlDenoisingVecFn DenoisingPolicyVec = DenoisingPolicyVecTrampoline;
        internal static readonly SynopRlDenoisingVecFn DenoisingRefVec = DenoisingRefVecTrampoline;
        internal static readonly SynopRlDenoisingRolloutFn DenoisingRollout = DenoisingRolloutTrampoline;
        internal static readonly SynopRlDenoisingRewardFn DenoisingReward = DenoisingRewardTrampoline;
        internal static readonly SynopRlDiffRewardFn DiffReward = DiffRewardTrampoline;

        internal static readonly SynopRlVideoVecFn VideoPolicyVec = VideoPolicyVecTrampoline;
        internal static readonly SynopRlVideoVecFn VideoRefVec = VideoRefVecTrampoline;
        internal static readonly SynopRlVideoRolloutFn VideoRollout = VideoRolloutTrampoline;
        internal static readonly SynopRlVideoRewardFn VideoReward = VideoRewardTrampoline;

        internal static readonly SynopRlAudioLmVecFn AudioLmPolicyVec = AudioLmPolicyVecTrampoline;
        internal static readonly SynopRlAudioLmVecFn AudioLmRefOrTeacherVec = AudioLmRefOrTeacherVecTrampoline;
        internal static readonly SynopRlAudioLmVecFn AudioLmAcousticRefVec = AudioLmAcousticRefVecTrampoline;
        internal static readonly SynopRlAudioLmRolloutFn AudioLmRollout = AudioLmRolloutTrampoline;
        internal static readonly SynopRlAudioLmRewardFn AudioLmReward = AudioLmRewardTrampoline;

        internal static readonly SynopRlGeneratorFn Generator = GeneratorTrampoline;
        internal static readonly SynopRlGeneratorFn RealScore = RealScoreTrampoline;
        internal static readonly SynopRlGeneratorFn FakeScore = FakeScoreTrampoline;
        internal static readonly SynopRlGeneratorApplyStepFn GeneratorApplyStep = GeneratorApplyStepTrampoline;
        internal static readonly SynopRlScoreCriticUpdateFn ScoreCriticUpdate = ScoreCriticUpdateTrampoline;
        internal static readonly SynopRlGanLogitFn GanLogit = GanLogitTrampoline;
        internal static readonly SynopRlGanUpdateFn GanUpdate = GanUpdateTrampoline;

        private static int SumLens(nuint* lens, int count)
        {
            int total = 0;
            for (int i = 0; i < count; i++)
            {
                total = checked(total + checked((int)lens[i]));
            }
            return total;
        }

        private static RlTrainersCallbackBundle? GetBundle(IntPtr userData)
        {
            if (userData == IntPtr.Zero)
            {
                return null;
            }
            GCHandle gc = GCHandle.FromIntPtr(userData);
            return gc.Target as RlTrainersCallbackBundle;
        }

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
        [AOT.MonoPInvokeCallback(typeof(SynopRlEnvResetFn))]
#endif
        private static uint EnvResetTrampoline(
            nuint envIdx,
            [MarshalAs(UnmanagedType.I1)] bool hasSeed,
            ulong seed,
            IntPtr userData,
            float* outObs,
            nuint obsDim)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                EnvResetCallback? fn = bundle == null ? null : bundle.EnvReset;
                if (fn == null || (obsDim > 0 && outObs == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int dim = checked((int)obsDim);
                Span<float> obsSpan = dim > 0 ? new Span<float>(outObs, dim) : Span<float>.Empty;
                SynopUnitResult res = fn(envIdx, hasSeed ? (ulong?)seed : null, obsSpan);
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
        private static uint EnvStepTrampoline(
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
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                EnvStepCallback? fn = bundle == null ? null : bundle.EnvStep;
                if (fn == null || outReward == null || outTerminated == null || outTruncated == null ||
                    (actionDim > 0 && action == null) || (obsDim > 0 && outObs == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int aDim = checked((int)actionDim);
                int oDim = checked((int)obsDim);
                ReadOnlySpan<float> actSpan = aDim > 0 ? new ReadOnlySpan<float>(action, aDim) : ReadOnlySpan<float>.Empty;
                Span<float> obsSpan = oDim > 0 ? new Span<float>(outObs, oDim) : Span<float>.Empty;
                SynopResult<EnvStepOutput> res = fn(envIdx, actSpan, obsSpan);
                if (res.IsErr) return (uint)res.Error.Code;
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
        [AOT.MonoPInvokeCallback(typeof(SynopRlApplyStepFn))]
#endif
        private static uint ApplyStepTrampoline(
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
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                ApplyStepCallback? fn = bundle == null ? null : bundle.ApplyStep;
                if (fn == null || outGradNorm == null || inoutWeightGeneration == null ||
                    (numSamples > 0 && sampleGradLens == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int sampleCount = checked((int)numSamples);
                int totalGrads = sampleCount > 0 ? SumLens(sampleGradLens, sampleCount) : 0;
                if (totalGrads > 0 && gradsFlat == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                ApplyStepInput input = new ApplyStepInput(
                    totalGrads > 0 ? new ReadOnlySpan<float>(gradsFlat, totalGrads) : ReadOnlySpan<float>.Empty,
                    sampleCount > 0 ? new ReadOnlySpan<nuint>(sampleGradLens, sampleCount) : ReadOnlySpan<nuint>.Empty,
                    learningRate,
                    hasMaxGradNorm ? (double?)maxGradNorm : null);
                SynopResult<ApplyStepResult> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlControlActFn))]
#endif
        private static uint ControlActTrampoline(
            float* obs,
            nuint obsDim,
            IntPtr userData,
            float* outAction,
            nuint actionDim,
            float* outLogProb,
            float* outValue)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                ControlActCallback? fn = bundle == null ? null : bundle.ControlAct;
                if (fn == null || outLogProb == null || outValue == null ||
                    (obsDim > 0 && obs == null) || (actionDim > 0 && outAction == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int oDim = checked((int)obsDim);
                int aDim = checked((int)actionDim);
                SynopResult<ControlActResult> res = fn(
                    oDim > 0 ? new ReadOnlySpan<float>(obs, oDim) : ReadOnlySpan<float>.Empty,
                    aDim > 0 ? new Span<float>(outAction, aDim) : Span<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outLogProb = res.Value.LogProb;
                *outValue = res.Value.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlControlValueFn))]
#endif
        private static uint ControlValueTrampoline(
            float* obs,
            nuint obsDim,
            IntPtr userData,
            float* outValue)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                ControlValueCallback? fn = bundle == null ? null : bundle.ControlValue;
                if (fn == null || outValue == null || (obsDim > 0 && obs == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int oDim = checked((int)obsDim);
                SynopResult<float> res = fn(oDim > 0 ? new ReadOnlySpan<float>(obs, oDim) : ReadOnlySpan<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outValue = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlControlEvalFn))]
#endif
        private static uint ControlEvalTrampoline(
            float* obs,
            nuint obsDim,
            float* action,
            nuint actionDim,
            IntPtr userData,
            float* outLogProb,
            float* outValue,
            float* outEntropy)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                ControlEvalCallback? fn = bundle == null ? null : bundle.ControlEval;
                if (fn == null || outLogProb == null || outValue == null || outEntropy == null ||
                    (obsDim > 0 && obs == null) || (actionDim > 0 && action == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int oDim = checked((int)obsDim);
                int aDim = checked((int)actionDim);
                SynopResult<ControlEvalResult> res = fn(
                    oDim > 0 ? new ReadOnlySpan<float>(obs, oDim) : ReadOnlySpan<float>.Empty,
                    aDim > 0 ? new ReadOnlySpan<float>(action, aDim) : ReadOnlySpan<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outLogProb = res.Value.LogProb;
                *outValue = res.Value.Value;
                *outEntropy = res.Value.Entropy;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlControlUpdateFn))]
#endif
        private static uint ControlUpdateTrampoline(
            float* obsFlat,
            nuint obsDim,
            float* actionsFlat,
            nuint actionStride,
            float* logProbGrads,
            float* returns,
            nuint count,
            double vfCoef,
            double learningRate,
            [MarshalAs(UnmanagedType.I1)] bool hasMaxGradNorm,
            double maxGradNorm,
            IntPtr userData,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                ControlUpdateCallback? fn = bundle == null ? null : bundle.ControlUpdate;
                if (fn == null || outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int cnt = checked((int)count);
                int obsTotal = checked(cnt * checked((int)obsDim));
                int actTotal = checked(cnt * checked((int)actionStride));
                ControlUpdateInput input = new ControlUpdateInput(
                    obsTotal > 0 && obsFlat != null ? new ReadOnlySpan<float>(obsFlat, obsTotal) : ReadOnlySpan<float>.Empty,
                    obsDim,
                    actTotal > 0 && actionsFlat != null ? new ReadOnlySpan<float>(actionsFlat, actTotal) : ReadOnlySpan<float>.Empty,
                    actionStride,
                    cnt > 0 && logProbGrads != null ? new ReadOnlySpan<float>(logProbGrads, cnt) : ReadOnlySpan<float>.Empty,
                    cnt > 0 && returns != null ? new ReadOnlySpan<float>(returns, cnt) : ReadOnlySpan<float>.Empty,
                    vfCoef,
                    learningRate,
                    hasMaxGradNorm ? (double?)maxGradNorm : null);
                SynopResult<ApplyStepResult> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSacSampleFn))]
#endif
        private static uint SacSampleTrampoline(
            float* obs,
            nuint obsDim,
            [MarshalAs(UnmanagedType.I1)] bool deterministic,
            IntPtr userData,
            float* outAction,
            nuint actionDim,
            float* outLogProb)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                SacSampleCallback? fn = bundle == null ? null : bundle.SacSample;
                if (fn == null || outLogProb == null ||
                    (obsDim > 0 && obs == null) || (actionDim > 0 && outAction == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int oDim = checked((int)obsDim);
                int aDim = checked((int)actionDim);
                SynopResult<float> res = fn(
                    oDim > 0 ? new ReadOnlySpan<float>(obs, oDim) : ReadOnlySpan<float>.Empty,
                    deterministic,
                    aDim > 0 ? new Span<float>(outAction, aDim) : Span<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outLogProb = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSacEvalQFn))]
#endif
        private static uint SacEvalQTrampoline(
            float* obs,
            nuint obsDim,
            float* action,
            nuint actionDim,
            IntPtr userData,
            float* outQ1,
            float* outQ2)
        {
            return InvokeSacEvalQ(false, obs, obsDim, action, actionDim, userData, outQ1, outQ2);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSacEvalQFn))]
#endif
        private static uint SacEvalTargetQTrampoline(
            float* obs,
            nuint obsDim,
            float* action,
            nuint actionDim,
            IntPtr userData,
            float* outQ1,
            float* outQ2)
        {
            return InvokeSacEvalQ(true, obs, obsDim, action, actionDim, userData, outQ1, outQ2);
        }

        private static uint InvokeSacEvalQ(
            bool isTarget,
            float* obs,
            nuint obsDim,
            float* action,
            nuint actionDim,
            IntPtr userData,
            float* outQ1,
            float* outQ2)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                SacEvalQCallback? fn = bundle == null ? null : (isTarget ? bundle.SacEvalTargetQ : bundle.SacEvalQ);
                if (fn == null || outQ1 == null || outQ2 == null ||
                    (obsDim > 0 && obs == null) || (actionDim > 0 && action == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int oDim = checked((int)obsDim);
                int aDim = checked((int)actionDim);
                SynopResult<SacQPair> res = fn(
                    oDim > 0 ? new ReadOnlySpan<float>(obs, oDim) : ReadOnlySpan<float>.Empty,
                    aDim > 0 ? new ReadOnlySpan<float>(action, aDim) : ReadOnlySpan<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outQ1 = res.Value.Q1;
                *outQ2 = res.Value.Q2;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSacUpdateCriticsFn))]
#endif
        private static uint SacUpdateCriticsTrampoline(
            float* obsFlat,
            nuint obsDim,
            float* actionsFlat,
            nuint actionDim,
            float* targets,
            float* isWeights,
            nuint count,
            double learningRate,
            IntPtr userData,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                SacUpdateCriticsCallback? fn = bundle == null ? null : bundle.SacUpdateCritics;
                if (fn == null || outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int cnt = checked((int)count);
                int obsTotal = checked(cnt * checked((int)obsDim));
                int actTotal = checked(cnt * checked((int)actionDim));
                SacCriticsUpdateInput input = new SacCriticsUpdateInput(
                    obsTotal > 0 && obsFlat != null ? new ReadOnlySpan<float>(obsFlat, obsTotal) : ReadOnlySpan<float>.Empty,
                    obsDim,
                    actTotal > 0 && actionsFlat != null ? new ReadOnlySpan<float>(actionsFlat, actTotal) : ReadOnlySpan<float>.Empty,
                    actionDim,
                    cnt > 0 && targets != null ? new ReadOnlySpan<float>(targets, cnt) : ReadOnlySpan<float>.Empty,
                    cnt > 0 && isWeights != null ? new ReadOnlySpan<float>(isWeights, cnt) : ReadOnlySpan<float>.Empty,
                    learningRate);
                SynopResult<ApplyStepResult> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSacUpdateActorFn))]
#endif
        private static uint SacUpdateActorTrampoline(
            float* obsFlat,
            nuint obsDim,
            nuint count,
            double alpha,
            double learningRate,
            IntPtr userData,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                SacUpdateActorCallback? fn = bundle == null ? null : bundle.SacUpdateActor;
                if (fn == null || outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int obsTotal = checked(checked((int)count) * checked((int)obsDim));
                SynopResult<ApplyStepResult> res = fn(
                    obsTotal > 0 && obsFlat != null ? new ReadOnlySpan<float>(obsFlat, obsTotal) : ReadOnlySpan<float>.Empty,
                    obsDim,
                    alpha,
                    learningRate);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlSoftTargetUpdateFn))]
#endif
        private static uint SoftTargetUpdateTrampoline(double tau, IntPtr userData)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                SoftTargetUpdateCallback? fn = bundle == null ? null : bundle.SoftTargetUpdate;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                SynopUnitResult res = fn(tau);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDqnQValuesFn))]
#endif
        private static uint DqnQValuesTrampoline(
            float* obs,
            nuint obsDim,
            IntPtr userData,
            float* outQValues,
            nuint numActions)
        {
            return InvokeDqnQValues(false, obs, obsDim, userData, outQValues, numActions);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDqnQValuesFn))]
#endif
        private static uint DqnTargetQValuesTrampoline(
            float* obs,
            nuint obsDim,
            IntPtr userData,
            float* outQValues,
            nuint numActions)
        {
            return InvokeDqnQValues(true, obs, obsDim, userData, outQValues, numActions);
        }

        private static uint InvokeDqnQValues(
            bool isTarget,
            float* obs,
            nuint obsDim,
            IntPtr userData,
            float* outQValues,
            nuint numActions)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                DqnQValuesCallback? fn = bundle == null ? null : (isTarget ? bundle.DqnTargetQValues : bundle.DqnQValues);
                if (fn == null || (obsDim > 0 && obs == null) || (numActions > 0 && outQValues == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int oDim = checked((int)obsDim);
                int nAct = checked((int)numActions);
                SynopUnitResult res = fn(
                    oDim > 0 ? new ReadOnlySpan<float>(obs, oDim) : ReadOnlySpan<float>.Empty,
                    nAct > 0 ? new Span<float>(outQValues, nAct) : Span<float>.Empty);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDqnUpdateFn))]
#endif
        private static uint DqnUpdateTrampoline(
            float* obsFlat,
            nuint obsDim,
            uint* actions,
            float* targets,
            float* isWeights,
            nuint count,
            double huberDelta,
            double learningRate,
            IntPtr userData,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                DqnUpdateCallback? fn = bundle == null ? null : bundle.DqnUpdate;
                if (fn == null || outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int cnt = checked((int)count);
                int obsTotal = checked(cnt * checked((int)obsDim));
                DqnUpdateInput input = new DqnUpdateInput(
                    obsTotal > 0 && obsFlat != null ? new ReadOnlySpan<float>(obsFlat, obsTotal) : ReadOnlySpan<float>.Empty,
                    obsDim,
                    cnt > 0 && actions != null ? new ReadOnlySpan<uint>(actions, cnt) : ReadOnlySpan<uint>.Empty,
                    cnt > 0 && targets != null ? new ReadOnlySpan<float>(targets, cnt) : ReadOnlySpan<float>.Empty,
                    cnt > 0 && isWeights != null ? new ReadOnlySpan<float>(isWeights, cnt) : ReadOnlySpan<float>.Empty,
                    huberDelta,
                    learningRate);
                SynopResult<ApplyStepResult> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlWorldUpdateFn))]
#endif
        private static uint WorldUpdateTrampoline(
            float* obsFlat,
            nuint obsDim,
            float* actionsFlat,
            nuint actionDim,
            float* rewards,
            float* nextObsFlat,
            byte* terminated,
            nuint count,
            double learningRate,
            IntPtr userData,
            SynopRlWorldModelUpdateStatsNative* outStats)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                WorldUpdateCallback? fn = bundle == null ? null : bundle.WorldUpdate;
                if (fn == null || outStats == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int cnt = checked((int)count);
                int obsTotal = checked(cnt * checked((int)obsDim));
                int actTotal = checked(cnt * checked((int)actionDim));
                WorldUpdateInput input = new WorldUpdateInput(
                    obsTotal > 0 && obsFlat != null ? new ReadOnlySpan<float>(obsFlat, obsTotal) : ReadOnlySpan<float>.Empty,
                    obsDim,
                    actTotal > 0 && actionsFlat != null ? new ReadOnlySpan<float>(actionsFlat, actTotal) : ReadOnlySpan<float>.Empty,
                    actionDim,
                    cnt > 0 && rewards != null ? new ReadOnlySpan<float>(rewards, cnt) : ReadOnlySpan<float>.Empty,
                    obsTotal > 0 && nextObsFlat != null ? new ReadOnlySpan<float>(nextObsFlat, obsTotal) : ReadOnlySpan<float>.Empty,
                    cnt > 0 && terminated != null ? new ReadOnlySpan<byte>(terminated, cnt) : ReadOnlySpan<byte>.Empty,
                    learningRate);
                SynopResult<WorldModelUpdateStats> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outStats = res.Value.ToNative();
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlWorldImagineFn))]
#endif
        private static uint WorldImagineTrampoline(
            float* startObsFlat,
            nuint batchSize,
            nuint obsDim,
            nuint horizon,
            nuint latentDim,
            nuint actionDim,
            IntPtr userData,
            float* outLatentsFlat,
            float* outActionsFlat,
            float* outRewardsFlat,
            float* outContinuesFlat,
            float* outValuesFlat,
            float* outLogProbsFlat)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                WorldImagineCallback? fn = bundle == null ? null : bundle.WorldImagine;
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int bs = checked((int)batchSize);
                int od = checked((int)obsDim);
                int h = checked((int)horizon);
                int ld = checked((int)latentDim);
                int ad = checked((int)actionDim);
                int bh = checked(bs * h);
                int startTotal = checked(bs * od);
                int latTotal = checked(bh * ld);
                int actTotal = checked(bh * ad);
                WorldImagineViews views = new WorldImagineViews(
                    startTotal > 0 && startObsFlat != null ? new ReadOnlySpan<float>(startObsFlat, startTotal) : ReadOnlySpan<float>.Empty,
                    batchSize,
                    obsDim,
                    horizon,
                    latentDim,
                    actionDim,
                    latTotal > 0 && outLatentsFlat != null ? new Span<float>(outLatentsFlat, latTotal) : Span<float>.Empty,
                    actTotal > 0 && outActionsFlat != null ? new Span<float>(outActionsFlat, actTotal) : Span<float>.Empty,
                    bh > 0 && outRewardsFlat != null ? new Span<float>(outRewardsFlat, bh) : Span<float>.Empty,
                    bh > 0 && outContinuesFlat != null ? new Span<float>(outContinuesFlat, bh) : Span<float>.Empty,
                    bh > 0 && outValuesFlat != null ? new Span<float>(outValuesFlat, bh) : Span<float>.Empty,
                    bh > 0 && outLogProbsFlat != null ? new Span<float>(outLogProbsFlat, bh) : Span<float>.Empty);
                SynopUnitResult res = fn(views);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlWorldUpdateAcFn))]
#endif
        private static uint WorldUpdateAcTrampoline(
            float* latentsFlat,
            float* lambdaReturnsFlat,
            float* advantagesFlat,
            nuint batchSize,
            nuint horizon,
            nuint latentDim,
            double learningRate,
            IntPtr userData,
            double* outActorLoss,
            double* outCriticLoss,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                WorldUpdateAcCallback? fn = bundle == null ? null : bundle.WorldUpdateAc;
                if (fn == null || outActorLoss == null || outCriticLoss == null ||
                    outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int bh = checked(checked((int)batchSize) * checked((int)horizon));
                int latTotal = checked(bh * checked((int)latentDim));
                WorldUpdateAcInput input = new WorldUpdateAcInput(
                    latTotal > 0 && latentsFlat != null ? new ReadOnlySpan<float>(latentsFlat, latTotal) : ReadOnlySpan<float>.Empty,
                    bh > 0 && lambdaReturnsFlat != null ? new ReadOnlySpan<float>(lambdaReturnsFlat, bh) : ReadOnlySpan<float>.Empty,
                    bh > 0 && advantagesFlat != null ? new ReadOnlySpan<float>(advantagesFlat, bh) : ReadOnlySpan<float>.Empty,
                    batchSize,
                    horizon,
                    latentDim,
                    learningRate);
                SynopResult<WorldUpdateAcResult> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outActorLoss = res.Value.ActorLoss;
                *outCriticLoss = res.Value.CriticLoss;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDenoisingVecFn))]
#endif
        private static uint DenoisingPolicyVecTrampoline(
            ulong sampleId,
            ulong groupId,
            float* timesteps,
            nuint numSteps,
            float* stepLogProbs,
            float* finalSample,
            nuint sampleLen,
            float* promptEmbedding,
            nuint condLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeDenoisingVec(
                false, sampleId, groupId, timesteps, numSteps, stepLogProbs,
                finalSample, sampleLen, promptEmbedding, condLen, userData, outValues, outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDenoisingVecFn))]
#endif
        private static uint DenoisingRefVecTrampoline(
            ulong sampleId,
            ulong groupId,
            float* timesteps,
            nuint numSteps,
            float* stepLogProbs,
            float* finalSample,
            nuint sampleLen,
            float* promptEmbedding,
            nuint condLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeDenoisingVec(
                true, sampleId, groupId, timesteps, numSteps, stepLogProbs,
                finalSample, sampleLen, promptEmbedding, condLen, userData, outValues, outLen);
        }

        private static uint InvokeDenoisingVec(
            bool isRef,
            ulong sampleId,
            ulong groupId,
            float* timesteps,
            nuint numSteps,
            float* stepLogProbs,
            float* finalSample,
            nuint sampleLen,
            float* promptEmbedding,
            nuint condLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                DenoisingVecCallback? fn = bundle == null ? null : (isRef ? bundle.DenoisingRefVec : bundle.DenoisingPolicyVec);
                if (fn == null || (outLen > 0 && outValues == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int ns = checked((int)numSteps);
                int sl = checked((int)sampleLen);
                int cl = checked((int)condLen);
                int ol = checked((int)outLen);
                DenoisingSampleView view = new DenoisingSampleView(
                    sampleId,
                    groupId,
                    ns > 0 && timesteps != null ? new ReadOnlySpan<float>(timesteps, ns) : ReadOnlySpan<float>.Empty,
                    ns > 0 && stepLogProbs != null ? new ReadOnlySpan<float>(stepLogProbs, ns) : ReadOnlySpan<float>.Empty,
                    sl > 0 && finalSample != null ? new ReadOnlySpan<float>(finalSample, sl) : ReadOnlySpan<float>.Empty,
                    cl > 0 && promptEmbedding != null ? new ReadOnlySpan<float>(promptEmbedding, cl) : ReadOnlySpan<float>.Empty);
                SynopUnitResult res = fn(view, ol > 0 ? new Span<float>(outValues, ol) : Span<float>.Empty);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDenoisingRolloutFn))]
#endif
        private static uint DenoisingRolloutTrampoline(
            ulong promptId,
            float* conditioning,
            nuint condLen,
            nuint groupMemberIdx,
            IntPtr userData,
            nuint* outLatentShape,
            float* outTimesteps,
            float* outStepLogProbs,
            float* outStepRefLogProbs,
            nuint maxSteps,
            nuint* outNumSteps,
            byte* outHasRefLogProbs,
            float* outFinalSample,
            nuint maxSampleLen,
            nuint* outSampleLen)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                DenoisingRolloutCallback? fn = bundle == null ? null : bundle.DenoisingRollout;
                if (fn == null || outLatentShape == null || outTimesteps == null || outStepLogProbs == null ||
                    outNumSteps == null || outHasRefLogProbs == null || outSampleLen == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int cl = checked((int)condLen);
                SynopResult<DenoisingRolloutOutput> res = fn(
                    promptId,
                    cl > 0 && conditioning != null ? new ReadOnlySpan<float>(conditioning, cl) : ReadOnlySpan<float>.Empty,
                    groupMemberIdx);
                if (res.IsErr) return (uint)res.Error.Code;
                DenoisingRolloutOutput ro = res.Value;
                int ns = ro.Timesteps == null ? 0 : ro.Timesteps.Length;
                int sl = ro.FinalSample == null ? 0 : ro.FinalSample.Length;
                if (ns <= 0 || (nuint)ns > maxSteps || ro.StepLogProbs == null || ro.StepLogProbs.Length != ns ||
                    (nuint)sl > maxSampleLen)
                {
                    return (uint)SynopStatus.ErrInvalidArg;
                }
                for (int i = 0; i < 5; i++)
                {
                    outLatentShape[i] = (ro.LatentShape != null && ro.LatentShape.Length == 5) ? ro.LatentShape[i] : (nuint)1;
                }
                for (int i = 0; i < ns; i++)
                {
                    outTimesteps[i] = ro.Timesteps![i];
                    outStepLogProbs[i] = ro.StepLogProbs[i];
                }
                *outNumSteps = (nuint)ns;
                if (ro.StepRefLogProbs != null && ro.StepRefLogProbs.Length > 0)
                {
                    if (ro.StepRefLogProbs.Length != ns || outStepRefLogProbs == null)
                    {
                        return (uint)SynopStatus.ErrInvalidArg;
                    }
                    for (int i = 0; i < ns; i++)
                    {
                        outStepRefLogProbs[i] = ro.StepRefLogProbs[i];
                    }
                    *outHasRefLogProbs = 1;
                }
                else
                {
                    *outHasRefLogProbs = 0;
                }
                if (sl > 0)
                {
                    if (outFinalSample == null) return (uint)SynopStatus.ErrNullPointer;
                    for (int i = 0; i < sl; i++)
                    {
                        outFinalSample[i] = ro.FinalSample![i];
                    }
                }
                *outSampleLen = (nuint)sl;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDenoisingRewardFn))]
#endif
        private static uint DenoisingRewardTrampoline(
            ulong sampleId,
            ulong groupId,
            float* finalSample,
            nuint sampleLen,
            float* promptEmbedding,
            nuint condLen,
            IntPtr userData,
            float* outScore)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                DenoisingRewardCallback? fn = bundle == null ? null : bundle.DenoisingReward;
                if (fn == null || outScore == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int sl = checked((int)sampleLen);
                int cl = checked((int)condLen);
                SynopResult<float> res = fn(
                    sampleId,
                    groupId,
                    sl > 0 && finalSample != null ? new ReadOnlySpan<float>(finalSample, sl) : ReadOnlySpan<float>.Empty,
                    cl > 0 && promptEmbedding != null ? new ReadOnlySpan<float>(promptEmbedding, cl) : ReadOnlySpan<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outScore = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlDiffRewardFn))]
#endif
        private static uint DiffRewardTrampoline(
            float* pred,
            nuint predLen,
            float* finalSample,
            nuint sampleLen,
            float* promptEmbedding,
            nuint condLen,
            IntPtr userData,
            float* outReward,
            float* outGrad)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                DiffRewardCallback? fn = bundle == null ? null : bundle.DiffReward;
                if (fn == null || outReward == null || (predLen > 0 && (pred == null || outGrad == null)))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int pl = checked((int)predLen);
                int sl = checked((int)sampleLen);
                int cl = checked((int)condLen);
                SynopResult<float> res = fn(
                    pl > 0 ? new ReadOnlySpan<float>(pred, pl) : ReadOnlySpan<float>.Empty,
                    sl > 0 && finalSample != null ? new ReadOnlySpan<float>(finalSample, sl) : ReadOnlySpan<float>.Empty,
                    cl > 0 && promptEmbedding != null ? new ReadOnlySpan<float>(promptEmbedding, cl) : ReadOnlySpan<float>.Empty,
                    pl > 0 ? new Span<float>(outGrad, pl) : Span<float>.Empty);
                if (res.IsErr) return (uint)res.Error.Code;
                *outReward = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlVideoVecFn))]
#endif
        private static uint VideoPolicyVecTrampoline(
            ulong sampleId,
            ulong groupId,
            float* chunkLogProbs,
            nuint numChunks,
            float* frameLatentsFlat,
            nuint numFrames,
            nuint frameLatentDim,
            float* conditioning,
            nuint condLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeVideoVec(
                false, sampleId, groupId, chunkLogProbs, numChunks, frameLatentsFlat,
                numFrames, frameLatentDim, conditioning, condLen, userData, outValues, outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlVideoVecFn))]
#endif
        private static uint VideoRefVecTrampoline(
            ulong sampleId,
            ulong groupId,
            float* chunkLogProbs,
            nuint numChunks,
            float* frameLatentsFlat,
            nuint numFrames,
            nuint frameLatentDim,
            float* conditioning,
            nuint condLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeVideoVec(
                true, sampleId, groupId, chunkLogProbs, numChunks, frameLatentsFlat,
                numFrames, frameLatentDim, conditioning, condLen, userData, outValues, outLen);
        }

        private static uint InvokeVideoVec(
            bool isRef,
            ulong sampleId,
            ulong groupId,
            float* chunkLogProbs,
            nuint numChunks,
            float* frameLatentsFlat,
            nuint numFrames,
            nuint frameLatentDim,
            float* conditioning,
            nuint condLen,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                VideoVecCallback? fn = bundle == null ? null : (isRef ? bundle.VideoRefVec : bundle.VideoPolicyVec);
                if (fn == null || (outLen > 0 && outValues == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int nc = checked((int)numChunks);
                int nf = checked((int)numFrames);
                int fd = checked((int)frameLatentDim);
                int flTotal = checked(nf * fd);
                int cl = checked((int)condLen);
                int ol = checked((int)outLen);
                VideoSampleView view = new VideoSampleView(
                    sampleId,
                    groupId,
                    nc > 0 && chunkLogProbs != null ? new ReadOnlySpan<float>(chunkLogProbs, nc) : ReadOnlySpan<float>.Empty,
                    flTotal > 0 && frameLatentsFlat != null ? new ReadOnlySpan<float>(frameLatentsFlat, flTotal) : ReadOnlySpan<float>.Empty,
                    numFrames,
                    frameLatentDim,
                    cl > 0 && conditioning != null ? new ReadOnlySpan<float>(conditioning, cl) : ReadOnlySpan<float>.Empty);
                SynopUnitResult res = fn(view, ol > 0 ? new Span<float>(outValues, ol) : Span<float>.Empty);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlVideoRolloutFn))]
#endif
        private static uint VideoRolloutTrampoline(
            ulong promptId,
            float* conditioning,
            nuint condLen,
            nuint groupMemberIdx,
            IntPtr userData,
            nuint* outLatentShape,
            float* outChunkLogProbs,
            float* outChunkRefLogProbs,
            nuint maxChunks,
            nuint* outNumChunks,
            byte* outHasRefLogProbs,
            float* outFrameLatentsFlat,
            nuint maxFrames,
            nuint frameLatentDim,
            nuint* outNumFrames,
            float* outFps)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                VideoRolloutCallback? fn = bundle == null ? null : bundle.VideoRollout;
                if (fn == null || outLatentShape == null || outChunkLogProbs == null || outNumChunks == null ||
                    outHasRefLogProbs == null || outFrameLatentsFlat == null || outNumFrames == null || outFps == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int cl = checked((int)condLen);
                SynopResult<VideoRolloutOutput> res = fn(
                    promptId,
                    cl > 0 && conditioning != null ? new ReadOnlySpan<float>(conditioning, cl) : ReadOnlySpan<float>.Empty,
                    groupMemberIdx,
                    frameLatentDim);
                if (res.IsErr) return (uint)res.Error.Code;
                VideoRolloutOutput ro = res.Value;
                int nc = ro.ChunkLogProbs == null ? 0 : ro.ChunkLogProbs.Length;
                int expectedFramesLen = checked(checked((int)ro.NumFrames) * checked((int)frameLatentDim));
                if (nc <= 0 || (nuint)nc > maxChunks || ro.NumFrames == 0 || ro.NumFrames > maxFrames ||
                    ro.FrameLatentsFlat == null || ro.FrameLatentsFlat.Length != expectedFramesLen)
                {
                    return (uint)SynopStatus.ErrInvalidArg;
                }
                for (int i = 0; i < 5; i++)
                {
                    outLatentShape[i] = (ro.LatentShape != null && ro.LatentShape.Length == 5) ? ro.LatentShape[i] : (nuint)1;
                }
                for (int i = 0; i < nc; i++)
                {
                    outChunkLogProbs[i] = ro.ChunkLogProbs![i];
                }
                *outNumChunks = (nuint)nc;
                if (ro.ChunkRefLogProbs != null && ro.ChunkRefLogProbs.Length > 0)
                {
                    if (ro.ChunkRefLogProbs.Length != nc || outChunkRefLogProbs == null)
                    {
                        return (uint)SynopStatus.ErrInvalidArg;
                    }
                    for (int i = 0; i < nc; i++)
                    {
                        outChunkRefLogProbs[i] = ro.ChunkRefLogProbs[i];
                    }
                    *outHasRefLogProbs = 1;
                }
                else
                {
                    *outHasRefLogProbs = 0;
                }
                for (int i = 0; i < expectedFramesLen; i++)
                {
                    outFrameLatentsFlat[i] = ro.FrameLatentsFlat[i];
                }
                *outNumFrames = ro.NumFrames;
                *outFps = ro.Fps;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlVideoRewardFn))]
#endif
        private static uint VideoRewardTrampoline(
            ulong sampleId,
            ulong groupId,
            float* frameLatentsFlat,
            nuint numFrames,
            nuint frameLatentDim,
            float* conditioning,
            nuint condLen,
            float fps,
            IntPtr userData,
            float* outScore)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                VideoRewardCallback? fn = bundle == null ? null : bundle.VideoReward;
                if (fn == null || outScore == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int flTotal = checked(checked((int)numFrames) * checked((int)frameLatentDim));
                int cl = checked((int)condLen);
                SynopResult<float> res = fn(
                    sampleId,
                    groupId,
                    flTotal > 0 && frameLatentsFlat != null ? new ReadOnlySpan<float>(frameLatentsFlat, flTotal) : ReadOnlySpan<float>.Empty,
                    numFrames,
                    frameLatentDim,
                    cl > 0 && conditioning != null ? new ReadOnlySpan<float>(conditioning, cl) : ReadOnlySpan<float>.Empty,
                    fps);
                if (res.IsErr) return (uint)res.Error.Code;
                *outScore = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlAudioLmVecFn))]
#endif
        private static uint AudioLmPolicyVecTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* textIds,
            nuint textLen,
            uint* cbTokensFlat,
            nuint numCodebooks,
            nuint audioFrames,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeAudioLmVec(
                0, sampleId, groupId, textIds, textLen, cbTokensFlat,
                numCodebooks, audioFrames, userData, outValues, outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlAudioLmVecFn))]
#endif
        private static uint AudioLmRefOrTeacherVecTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* textIds,
            nuint textLen,
            uint* cbTokensFlat,
            nuint numCodebooks,
            nuint audioFrames,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeAudioLmVec(
                1, sampleId, groupId, textIds, textLen, cbTokensFlat,
                numCodebooks, audioFrames, userData, outValues, outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlAudioLmVecFn))]
#endif
        private static uint AudioLmAcousticRefVecTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* textIds,
            nuint textLen,
            uint* cbTokensFlat,
            nuint numCodebooks,
            nuint audioFrames,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            return InvokeAudioLmVec(
                2, sampleId, groupId, textIds, textLen, cbTokensFlat,
                numCodebooks, audioFrames, userData, outValues, outLen);
        }

        private static uint InvokeAudioLmVec(
            int slot,
            ulong sampleId,
            ulong groupId,
            uint* textIds,
            nuint textLen,
            uint* cbTokensFlat,
            nuint numCodebooks,
            nuint audioFrames,
            IntPtr userData,
            float* outValues,
            nuint outLen)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                if (bundle == null || (outLen > 0 && outValues == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                AudioLmVecCallback? fn = slot == 0
                    ? bundle.AudioLmPolicyVec
                    : (slot == 1 ? bundle.AudioLmRefOrTeacherVec : bundle.AudioLmAcousticRefVec);
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int tl = checked((int)textLen);
                int cbTotal = checked(checked((int)numCodebooks) * checked((int)audioFrames));
                int ol = checked((int)outLen);
                AudioLmSampleView view = new AudioLmSampleView(
                    sampleId,
                    groupId,
                    tl > 0 && textIds != null ? new ReadOnlySpan<uint>(textIds, tl) : ReadOnlySpan<uint>.Empty,
                    cbTotal > 0 && cbTokensFlat != null ? new ReadOnlySpan<uint>(cbTokensFlat, cbTotal) : ReadOnlySpan<uint>.Empty,
                    numCodebooks,
                    audioFrames);
                SynopUnitResult res = fn(view, ol > 0 ? new Span<float>(outValues, ol) : Span<float>.Empty);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlAudioLmRolloutFn))]
#endif
        private static uint AudioLmRolloutTrampoline(
            ulong promptId,
            uint* promptTokens,
            nuint promptLen,
            nuint groupMemberIdx,
            IntPtr userData,
            uint* outTextIds,
            float* outTextOldLps,
            float* outTextRefLps,
            nuint maxTextLen,
            nuint* outTextLen,
            uint* outCbTokensFlat,
            float* outCbOldLpsFlat,
            float* outCbRefLpsFlat,
            nuint numCodebooks,
            nuint maxAudioFrames,
            nuint* outAudioFrames,
            byte* outHasRefLogProbs,
            uint* outSampleRateHz,
            float* outFrameRateHz)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                AudioLmRolloutCallback? fn = bundle == null ? null : bundle.AudioLmRollout;
                if (fn == null || outTextLen == null || outAudioFrames == null ||
                    outHasRefLogProbs == null || outSampleRateHz == null || outFrameRateHz == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int pl = checked((int)promptLen);
                SynopResult<AudioLmRolloutOutput> res = fn(
                    promptId,
                    pl > 0 && promptTokens != null ? new ReadOnlySpan<uint>(promptTokens, pl) : ReadOnlySpan<uint>.Empty,
                    groupMemberIdx,
                    numCodebooks);
                if (res.IsErr) return (uint)res.Error.Code;
                AudioLmRolloutOutput ro = res.Value;
                int ncb = checked((int)numCodebooks);
                int maxAf = checked((int)maxAudioFrames);
                int tl = ro.TextIds == null ? 0 : ro.TextIds.Length;
                int af = (ro.CodebookTokens != null && ro.CodebookTokens.Length > 0 && ro.CodebookTokens[0] != null)
                    ? ro.CodebookTokens[0].Length
                    : 0;
                if ((nuint)tl > maxTextLen || (nuint)af > maxAudioFrames ||
                    ro.TextOldLogProbs == null || ro.TextOldLogProbs.Length != tl ||
                    ro.CodebookTokens == null || ro.CodebookTokens.Length != ncb ||
                    ro.CodebookOldLogProbs == null || ro.CodebookOldLogProbs.Length != ncb)
                {
                    return (uint)SynopStatus.ErrInvalidArg;
                }
                if (tl > 0)
                {
                    if (outTextIds == null || outTextOldLps == null) return (uint)SynopStatus.ErrNullPointer;
                    for (int i = 0; i < tl; i++)
                    {
                        outTextIds[i] = ro.TextIds![i];
                        outTextOldLps[i] = ro.TextOldLogProbs[i];
                    }
                }
                *outTextLen = (nuint)tl;

                bool hasRef = ro.TextRefLogProbs != null && ro.CodebookRefLogProbs != null &&
                              ro.CodebookRefLogProbs.Length == ncb &&
                              (ro.TextRefLogProbs.Length > 0 || (ncb > 0 && af > 0));
                if (hasRef)
                {
                    if (ro.TextRefLogProbs!.Length != tl) return (uint)SynopStatus.ErrInvalidArg;
                    if (tl > 0)
                    {
                        if (outTextRefLps == null) return (uint)SynopStatus.ErrNullPointer;
                        for (int i = 0; i < tl; i++)
                        {
                            outTextRefLps[i] = ro.TextRefLogProbs[i];
                        }
                    }
                }
                for (int q = 0; q < ncb; q++)
                {
                    uint[] cbToks = ro.CodebookTokens[q];
                    float[] cbOld = ro.CodebookOldLogProbs[q];
                    if (cbToks == null || cbToks.Length != af || cbOld == null || cbOld.Length != af)
                    {
                        return (uint)SynopStatus.ErrInvalidArg;
                    }
                    if (af > 0)
                    {
                        if (outCbTokensFlat == null || outCbOldLpsFlat == null) return (uint)SynopStatus.ErrNullPointer;
                        int rowOffset = checked(q * maxAf);
                        for (int f = 0; f < af; f++)
                        {
                            outCbTokensFlat[rowOffset + f] = cbToks[f];
                            outCbOldLpsFlat[rowOffset + f] = cbOld[f];
                        }
                        if (hasRef)
                        {
                            float[] cbRef = ro.CodebookRefLogProbs![q];
                            if (cbRef == null || cbRef.Length != af || outCbRefLpsFlat == null)
                            {
                                return (uint)SynopStatus.ErrInvalidArg;
                            }
                            for (int f = 0; f < af; f++)
                            {
                                outCbRefLpsFlat[rowOffset + f] = cbRef[f];
                            }
                        }
                    }
                }
                *outAudioFrames = (nuint)af;
                *outHasRefLogProbs = hasRef ? (byte)1 : (byte)0;
                *outSampleRateHz = ro.SampleRateHz;
                *outFrameRateHz = ro.FrameRateHz;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlAudioLmRewardFn))]
#endif
        private static uint AudioLmRewardTrampoline(
            ulong sampleId,
            ulong groupId,
            uint* textIds,
            nuint textLen,
            uint* cbTokensFlat,
            nuint numCodebooks,
            nuint audioFrames,
            uint sampleRateHz,
            float frameRateHz,
            IntPtr userData,
            float* outScore)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                AudioLmRewardCallback? fn = bundle == null ? null : bundle.AudioLmReward;
                if (fn == null || outScore == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int tl = checked((int)textLen);
                int cbTotal = checked(checked((int)numCodebooks) * checked((int)audioFrames));
                AudioLmSampleView view = new AudioLmSampleView(
                    sampleId,
                    groupId,
                    tl > 0 && textIds != null ? new ReadOnlySpan<uint>(textIds, tl) : ReadOnlySpan<uint>.Empty,
                    cbTotal > 0 && cbTokensFlat != null ? new ReadOnlySpan<uint>(cbTokensFlat, cbTotal) : ReadOnlySpan<uint>.Empty,
                    numCodebooks,
                    audioFrames);
                SynopResult<float> res = fn(view, sampleRateHz, frameRateHz);
                if (res.IsErr) return (uint)res.Error.Code;
                *outScore = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlGeneratorFn))]
#endif
        private static uint GeneratorTrampoline(
            float* input,
            nuint latentDim,
            float* conditioning,
            nuint condDim,
            float timestep,
            IntPtr userData,
            float* outSample,
            nuint outLen)
        {
            return InvokeGenerator(0, input, latentDim, conditioning, condDim, timestep, userData, outSample, outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlGeneratorFn))]
#endif
        private static uint RealScoreTrampoline(
            float* input,
            nuint latentDim,
            float* conditioning,
            nuint condDim,
            float timestep,
            IntPtr userData,
            float* outSample,
            nuint outLen)
        {
            return InvokeGenerator(1, input, latentDim, conditioning, condDim, timestep, userData, outSample, outLen);
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlGeneratorFn))]
#endif
        private static uint FakeScoreTrampoline(
            float* input,
            nuint latentDim,
            float* conditioning,
            nuint condDim,
            float timestep,
            IntPtr userData,
            float* outSample,
            nuint outLen)
        {
            return InvokeGenerator(2, input, latentDim, conditioning, condDim, timestep, userData, outSample, outLen);
        }

        private static uint InvokeGenerator(
            int slot,
            float* input,
            nuint latentDim,
            float* conditioning,
            nuint condDim,
            float timestep,
            IntPtr userData,
            float* outSample,
            nuint outLen)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                if (bundle == null || (outLen > 0 && outSample == null))
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                GeneratorCallback? fn = slot == 0
                    ? bundle.Generator
                    : (slot == 1 ? bundle.RealScore : bundle.FakeScore);
                if (fn == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int ld = checked((int)latentDim);
                int cd = checked((int)condDim);
                int ol = checked((int)outLen);
                SynopUnitResult res = fn(
                    ld > 0 && input != null ? new ReadOnlySpan<float>(input, ld) : ReadOnlySpan<float>.Empty,
                    cd > 0 && conditioning != null ? new ReadOnlySpan<float>(conditioning, cd) : ReadOnlySpan<float>.Empty,
                    timestep,
                    ol > 0 ? new Span<float>(outSample, ol) : Span<float>.Empty);
                return res.IsOk ? (uint)SynopStatus.Ok : (uint)res.Error.Code;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlGeneratorApplyStepFn))]
#endif
        private static uint GeneratorApplyStepTrampoline(
            float* noiseFlat,
            nuint* noiseLens,
            float* condsFlat,
            nuint* condLens,
            float* timesteps,
            float* outputGradsFlat,
            nuint* gradLens,
            nuint batchSize,
            double learningRate,
            [MarshalAs(UnmanagedType.I1)] bool hasMaxGradNorm,
            double maxGradNorm,
            IntPtr userData,
            double* outGradNorm,
            ulong* inoutWeightGeneration)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                GeneratorApplyStepCallback? fn = bundle == null ? null : bundle.GeneratorApplyStep;
                if (fn == null || outGradNorm == null || inoutWeightGeneration == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int bs = checked((int)batchSize);
                int nTot = bs > 0 && noiseLens != null ? SumLens(noiseLens, bs) : 0;
                int cTot = bs > 0 && condLens != null ? SumLens(condLens, bs) : 0;
                int gTot = bs > 0 && gradLens != null ? SumLens(gradLens, bs) : 0;
                GeneratorApplyStepInput input = new GeneratorApplyStepInput(
                    nTot > 0 && noiseFlat != null ? new ReadOnlySpan<float>(noiseFlat, nTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && noiseLens != null ? new ReadOnlySpan<nuint>(noiseLens, bs) : ReadOnlySpan<nuint>.Empty,
                    cTot > 0 && condsFlat != null ? new ReadOnlySpan<float>(condsFlat, cTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && condLens != null ? new ReadOnlySpan<nuint>(condLens, bs) : ReadOnlySpan<nuint>.Empty,
                    bs > 0 && timesteps != null ? new ReadOnlySpan<float>(timesteps, bs) : ReadOnlySpan<float>.Empty,
                    gTot > 0 && outputGradsFlat != null ? new ReadOnlySpan<float>(outputGradsFlat, gTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && gradLens != null ? new ReadOnlySpan<nuint>(gradLens, bs) : ReadOnlySpan<nuint>.Empty,
                    learningRate,
                    hasMaxGradNorm ? (double?)maxGradNorm : null);
                SynopResult<ApplyStepResult> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value.GradNorm;
                if (res.Value.WeightGeneration.HasValue)
                {
                    *inoutWeightGeneration = res.Value.WeightGeneration.Value;
                }
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlScoreCriticUpdateFn))]
#endif
        private static uint ScoreCriticUpdateTrampoline(
            float* noisyFlat,
            nuint* noisyLens,
            float* condsFlat,
            nuint* condLens,
            float* timesteps,
            float* targetsFlat,
            nuint batchSize,
            double learningRate,
            IntPtr userData,
            double* outGradNorm)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                ScoreCriticUpdateCallback? fn = bundle == null ? null : bundle.ScoreCriticUpdate;
                if (fn == null || outGradNorm == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int bs = checked((int)batchSize);
                int nTot = bs > 0 && noisyLens != null ? SumLens(noisyLens, bs) : 0;
                int cTot = bs > 0 && condLens != null ? SumLens(condLens, bs) : 0;
                ScoreCriticUpdateInput input = new ScoreCriticUpdateInput(
                    nTot > 0 && noisyFlat != null ? new ReadOnlySpan<float>(noisyFlat, nTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && noisyLens != null ? new ReadOnlySpan<nuint>(noisyLens, bs) : ReadOnlySpan<nuint>.Empty,
                    cTot > 0 && condsFlat != null ? new ReadOnlySpan<float>(condsFlat, cTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && condLens != null ? new ReadOnlySpan<nuint>(condLens, bs) : ReadOnlySpan<nuint>.Empty,
                    bs > 0 && timesteps != null ? new ReadOnlySpan<float>(timesteps, bs) : ReadOnlySpan<float>.Empty,
                    nTot > 0 && targetsFlat != null ? new ReadOnlySpan<float>(targetsFlat, nTot) : ReadOnlySpan<float>.Empty,
                    learningRate);
                SynopResult<double> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlGanLogitFn))]
#endif
        private static uint GanLogitTrampoline(
            float* noisyX,
            nuint latentDim,
            float* conditioning,
            nuint condDim,
            float timestep,
            IntPtr userData,
            float* outLogit)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                GanLogitCallback? fn = bundle == null ? null : bundle.GanLogit;
                if (fn == null || outLogit == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int ld = checked((int)latentDim);
                int cd = checked((int)condDim);
                SynopResult<float> res = fn(
                    ld > 0 && noisyX != null ? new ReadOnlySpan<float>(noisyX, ld) : ReadOnlySpan<float>.Empty,
                    cd > 0 && conditioning != null ? new ReadOnlySpan<float>(conditioning, cd) : ReadOnlySpan<float>.Empty,
                    timestep);
                if (res.IsErr) return (uint)res.Error.Code;
                *outLogit = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }

#if UNITY_5_3_OR_NEWER
        [AOT.MonoPInvokeCallback(typeof(SynopRlGanUpdateFn))]
#endif
        private static uint GanUpdateTrampoline(
            float* realNoisyFlat,
            float* fakeNoisyFlat,
            nuint* latentLens,
            float* condsFlat,
            nuint* condLens,
            float* timesteps,
            nuint batchSize,
            double learningRate,
            IntPtr userData,
            double* outGradNorm)
        {
            try
            {
                RlTrainersCallbackBundle? bundle = GetBundle(userData);
                GanUpdateCallback? fn = bundle == null ? null : bundle.GanUpdate;
                if (fn == null || outGradNorm == null)
                {
                    return (uint)SynopStatus.ErrNullPointer;
                }
                int bs = checked((int)batchSize);
                int lTot = bs > 0 && latentLens != null ? SumLens(latentLens, bs) : 0;
                int cTot = bs > 0 && condLens != null ? SumLens(condLens, bs) : 0;
                GanUpdateInput input = new GanUpdateInput(
                    lTot > 0 && realNoisyFlat != null ? new ReadOnlySpan<float>(realNoisyFlat, lTot) : ReadOnlySpan<float>.Empty,
                    lTot > 0 && fakeNoisyFlat != null ? new ReadOnlySpan<float>(fakeNoisyFlat, lTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && latentLens != null ? new ReadOnlySpan<nuint>(latentLens, bs) : ReadOnlySpan<nuint>.Empty,
                    cTot > 0 && condsFlat != null ? new ReadOnlySpan<float>(condsFlat, cTot) : ReadOnlySpan<float>.Empty,
                    bs > 0 && condLens != null ? new ReadOnlySpan<nuint>(condLens, bs) : ReadOnlySpan<nuint>.Empty,
                    bs > 0 && timesteps != null ? new ReadOnlySpan<float>(timesteps, bs) : ReadOnlySpan<float>.Empty,
                    learningRate);
                SynopResult<double> res = fn(input);
                if (res.IsErr) return (uint)res.Error.Code;
                *outGradNorm = res.Value;
                return (uint)SynopStatus.Ok;
            }
            catch
            {
                return (uint)SynopStatus.ErrPanic;
            }
        }
    }

    internal static class RlTrainersMarshal
    {
        internal static void FlattenCondPrompts(
            IReadOnlyList<ConditioningPrompt> prompts,
            out ulong[] ids,
            out float[] condsFlat,
            out nuint[] lens)
        {
            int count = prompts.Count;
            ids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            lens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            int total = 0;
            for (int i = 0; i < count; i++)
            {
                float[] c = prompts[i].Conditioning ?? Array.Empty<float>();
                total += c.Length;
            }
            condsFlat = total > 0 ? new float[total] : Array.Empty<float>();
            int cursor = 0;
            for (int i = 0; i < count; i++)
            {
                ids[i] = prompts[i].PromptId;
                float[] c = prompts[i].Conditioning ?? Array.Empty<float>();
                lens[i] = (nuint)c.Length;
                if (c.Length > 0)
                {
                    Array.Copy(c, 0, condsFlat, cursor, c.Length);
                    cursor += c.Length;
                }
            }
        }
    }

    // ========================================================================
    // 1. Control & World RL Trainers (4): EnvPpo, Sac, Dqn, Dreamer
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopEnvPpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class EnvPpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal EnvPpoTrainer(IntPtr rawHandle)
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

        ~EnvPpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_env_ppo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<EnvPpoTrainer> Create(
            EnvPpoConfig config,
            ControlActCallback act,
            ControlValueCallback value,
            ControlEvalCallback eval,
            ControlUpdateCallback update,
            EnvResetCallback envReset,
            EnvStepCallback envStep)
        {
            if (act == null || value == null || eval == null || update == null || envReset == null || envStep == null)
            {
                return SynopResult<EnvPpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "EnvPpoTrainer required callback is null");
            }
            SynopRlEnvPpoConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                ControlAct = act,
                ControlValue = value,
                ControlEval = eval,
                ControlUpdate = update,
                EnvReset = envReset,
                EnvStep = envStep,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_env_ppo_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.ControlAct,
                RlTrainersCallbackTrampolines.ControlValue,
                RlTrainersCallbackTrampolines.ControlEval,
                RlTrainersCallbackTrampolines.ControlUpdate,
                RlTrainersCallbackTrampolines.EnvReset,
                RlTrainersCallbackTrampolines.EnvStep,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<EnvPpoTrainer>.FromLastError(st);
            }
            return SynopResult<EnvPpoTrainer>.Ok(new EnvPpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step()
        {
            SynopRlStepSummaryNative raw = default;
            uint st = NativeMethodsRlTrainers.synop_rl_env_ppo_trainer_step(_handle, &raw);
            return st == 0u
                ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                : SynopResult<RlStepSummary>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopSacTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class SacTrainer : IDisposable
    {
        private IntPtr _handle;

        internal SacTrainer(IntPtr rawHandle)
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

        ~SacTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_sac_trainer_free(h);
            }
        }

        public static unsafe SynopResult<SacTrainer> Create(
            SacConfig config,
            SacSampleCallback sample,
            SacEvalQCallback evalQ,
            SacEvalQCallback evalTargetQ,
            SacUpdateCriticsCallback updateCritics,
            SacUpdateActorCallback updateActor,
            SoftTargetUpdateCallback softUpdate,
            EnvResetCallback envReset,
            EnvStepCallback envStep)
        {
            if (sample == null || evalQ == null || evalTargetQ == null || updateCritics == null ||
                updateActor == null || softUpdate == null || envReset == null || envStep == null)
            {
                return SynopResult<SacTrainer>.Err(
                    SynopStatus.ErrNullPointer, "SacTrainer required callback is null");
            }
            SynopRlSacConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                SacSample = sample,
                SacEvalQ = evalQ,
                SacEvalTargetQ = evalTargetQ,
                SacUpdateCritics = updateCritics,
                SacUpdateActor = updateActor,
                SoftTargetUpdate = softUpdate,
                EnvReset = envReset,
                EnvStep = envStep,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_sac_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.SacSample,
                RlTrainersCallbackTrampolines.SacEvalQ,
                RlTrainersCallbackTrampolines.SacEvalTargetQ,
                RlTrainersCallbackTrampolines.SacUpdateCritics,
                RlTrainersCallbackTrampolines.SacUpdateActor,
                RlTrainersCallbackTrampolines.SoftTargetUpdate,
                RlTrainersCallbackTrampolines.EnvReset,
                RlTrainersCallbackTrampolines.EnvStep,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<SacTrainer>.FromLastError(st);
            }
            return SynopResult<SacTrainer>.Ok(new SacTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(nuint collectSteps = 1)
        {
            SynopRlStepSummaryNative raw = default;
            uint st = NativeMethodsRlTrainers.synop_rl_sac_trainer_step(_handle, collectSteps, &raw);
            return st == 0u
                ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                : SynopResult<RlStepSummary>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopDqnTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class DqnTrainer : IDisposable
    {
        private IntPtr _handle;

        internal DqnTrainer(IntPtr rawHandle)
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

        ~DqnTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_dqn_trainer_free(h);
            }
        }

        public static unsafe SynopResult<DqnTrainer> Create(
            DqnConfig config,
            DqnQValuesCallback qValues,
            DqnQValuesCallback targetQValues,
            DqnUpdateCallback updateQ,
            SoftTargetUpdateCallback syncTarget,
            EnvResetCallback envReset,
            EnvStepCallback envStep)
        {
            if (qValues == null || targetQValues == null || updateQ == null ||
                syncTarget == null || envReset == null || envStep == null)
            {
                return SynopResult<DqnTrainer>.Err(
                    SynopStatus.ErrNullPointer, "DqnTrainer required callback is null");
            }
            SynopRlDqnConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                DqnQValues = qValues,
                DqnTargetQValues = targetQValues,
                DqnUpdate = updateQ,
                SoftTargetUpdate = syncTarget,
                EnvReset = envReset,
                EnvStep = envStep,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_dqn_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.DqnQValues,
                RlTrainersCallbackTrampolines.DqnTargetQValues,
                RlTrainersCallbackTrampolines.DqnUpdate,
                RlTrainersCallbackTrampolines.SoftTargetUpdate,
                RlTrainersCallbackTrampolines.EnvReset,
                RlTrainersCallbackTrampolines.EnvStep,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<DqnTrainer>.FromLastError(st);
            }
            return SynopResult<DqnTrainer>.Ok(new DqnTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(nuint collectSteps = 1)
        {
            SynopRlStepSummaryNative raw = default;
            uint st = NativeMethodsRlTrainers.synop_rl_dqn_trainer_step(_handle, collectSteps, &raw);
            return st == 0u
                ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                : SynopResult<RlStepSummary>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopDreamerTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class DreamerTrainer : IDisposable
    {
        private IntPtr _handle;

        internal DreamerTrainer(IntPtr rawHandle)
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

        ~DreamerTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_dreamer_trainer_free(h);
            }
        }

        public static unsafe SynopResult<DreamerTrainer> Create(
            DreamerConfig config,
            WorldUpdateCallback updateWorldModel,
            WorldImagineCallback imagine,
            WorldUpdateAcCallback updateActorCritic,
            ControlActCallback actReal,
            EnvResetCallback envReset,
            EnvStepCallback envStep)
        {
            if (updateWorldModel == null || imagine == null || updateActorCritic == null ||
                actReal == null || envReset == null || envStep == null)
            {
                return SynopResult<DreamerTrainer>.Err(
                    SynopStatus.ErrNullPointer, "DreamerTrainer required callback is null");
            }
            SynopRlDreamerConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                WorldUpdate = updateWorldModel,
                WorldImagine = imagine,
                WorldUpdateAc = updateActorCritic,
                ControlAct = actReal,
                EnvReset = envReset,
                EnvStep = envStep,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_dreamer_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.WorldUpdate,
                RlTrainersCallbackTrampolines.WorldImagine,
                RlTrainersCallbackTrampolines.WorldUpdateAc,
                RlTrainersCallbackTrampolines.ControlAct,
                RlTrainersCallbackTrampolines.EnvReset,
                RlTrainersCallbackTrampolines.EnvStep,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<DreamerTrainer>.FromLastError(st);
            }
            return SynopResult<DreamerTrainer>.Ok(new DreamerTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(nuint collectSteps = 1)
        {
            SynopRlStepSummaryNative raw = default;
            uint st = NativeMethodsRlTrainers.synop_rl_dreamer_trainer_step(_handle, collectSteps, &raw);
            return st == 0u
                ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                : SynopResult<RlStepSummary>.FromLastError(st);
        }
    }

    // ========================================================================
    // 2. Diffusion / Flow RL Trainers (3): FlowGrpo, DiffusionDpo, Refl
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopFlowGrpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class FlowGrpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal FlowGrpoTrainer(IntPtr rawHandle)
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

        ~FlowGrpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_flow_grpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<FlowGrpoTrainer> Create(
            FlowGrpoConfig config,
            DenoisingVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep,
            DenoisingRolloutCallback rollout,
            DenoisingRewardCallback reward,
            DenoisingVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null || rollout == null || reward == null)
            {
                return SynopResult<FlowGrpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "FlowGrpoTrainer required callback is null");
            }
            SynopRlFlowGrpoConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                DenoisingPolicyVec = policyLogProbs,
                ApplyStep = policyApplyStep,
                DenoisingRollout = rollout,
                DenoisingReward = reward,
                DenoisingRefVec = refLogProbs,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_flow_grpo_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.DenoisingPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                RlTrainersCallbackTrampolines.DenoisingRollout,
                RlTrainersCallbackTrampolines.DenoisingReward,
                refLogProbs != null ? RlTrainersCallbackTrampolines.DenoisingRefVec : null,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<FlowGrpoTrainer>.FromLastError(st);
            }
            return SynopResult<FlowGrpoTrainer>.Ok(new FlowGrpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<ConditioningPrompt> prompts)
        {
            if (prompts == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "prompts is null");
            }
            RlTrainersMarshal.FlattenCondPrompts(prompts, out ulong[] ids, out float[] condsFlat, out nuint[] lens);
            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pIds = ids)
            fixed (float* pConds = condsFlat)
            fixed (nuint* pLens = lens)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_flow_grpo_trainer_step(
                    _handle, pIds, pConds, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopDiffusionDpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class DiffusionDpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal DiffusionDpoTrainer(IntPtr rawHandle)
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

        ~DiffusionDpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_diffusion_dpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<DiffusionDpoTrainer> Create(
            DiffusionDpoConfig config,
            DenoisingVecCallback policyPred,
            ApplyStepCallback policyApplyStep)
        {
            if (policyPred == null || policyApplyStep == null)
            {
                return SynopResult<DiffusionDpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "DiffusionDpoTrainer required callback is null");
            }
            SynopRlDiffusionDpoConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                DenoisingPolicyVec = policyPred,
                ApplyStep = policyApplyStep,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_diffusion_dpo_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.DenoisingPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<DiffusionDpoTrainer>.FromLastError(st);
            }
            return SynopResult<DiffusionDpoTrainer>.Ok(new DiffusionDpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<DiffusionDpoPairInput> pairs)
        {
            if (pairs == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "pairs is null");
            }
            int count = pairs.Count;
            ulong[] pids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            nuint[] cLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] rLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            bool hasCRef = count > 0 && pairs[0].ChosenRef != null && pairs[0].ChosenRef!.Length > 0;
            bool hasRRef = count > 0 && pairs[0].RejectedRef != null && pairs[0].RejectedRef!.Length > 0;
            int cTotal = 0;
            int rTotal = 0;
            for (int i = 0; i < count; i++)
            {
                DiffusionDpoPairInput p = pairs[i];
                float[] cp = p.ChosenPred ?? Array.Empty<float>();
                float[] ct = p.ChosenTarget ?? Array.Empty<float>();
                float[] rp = p.RejectedPred ?? Array.Empty<float>();
                float[] rt = p.RejectedTarget ?? Array.Empty<float>();
                if (cp.Length != ct.Length || rp.Length != rt.Length)
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "DiffusionDpo pred/target size mismatch");
                }
                if (hasCRef && (p.ChosenRef == null || p.ChosenRef.Length != cp.Length))
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "DiffusionDpo chosen_ref size mismatch");
                }
                if (hasRRef && (p.RejectedRef == null || p.RejectedRef.Length != rp.Length))
                {
                    return SynopResult<RlStepSummary>.Err(
                        SynopStatus.ErrInvalidArg, "DiffusionDpo rejected_ref size mismatch");
                }
                cTotal += cp.Length;
                rTotal += rp.Length;
            }
            float[] cPredFlat = cTotal > 0 ? new float[cTotal] : Array.Empty<float>();
            float[] cTgtFlat = cTotal > 0 ? new float[cTotal] : Array.Empty<float>();
            float[] cRefFlat = (hasCRef && cTotal > 0) ? new float[cTotal] : Array.Empty<float>();
            float[] rPredFlat = rTotal > 0 ? new float[rTotal] : Array.Empty<float>();
            float[] rTgtFlat = rTotal > 0 ? new float[rTotal] : Array.Empty<float>();
            float[] rRefFlat = (hasRRef && rTotal > 0) ? new float[rTotal] : Array.Empty<float>();

            int cCur = 0;
            int rCur = 0;
            for (int i = 0; i < count; i++)
            {
                DiffusionDpoPairInput p = pairs[i];
                pids[i] = p.PromptId;
                float[] cp = p.ChosenPred ?? Array.Empty<float>();
                float[] ct = p.ChosenTarget ?? Array.Empty<float>();
                float[] rp = p.RejectedPred ?? Array.Empty<float>();
                float[] rt = p.RejectedTarget ?? Array.Empty<float>();
                cLens[i] = (nuint)cp.Length;
                rLens[i] = (nuint)rp.Length;
                if (cp.Length > 0)
                {
                    Array.Copy(cp, 0, cPredFlat, cCur, cp.Length);
                    Array.Copy(ct, 0, cTgtFlat, cCur, ct.Length);
                    if (hasCRef) Array.Copy(p.ChosenRef!, 0, cRefFlat, cCur, cp.Length);
                    cCur += cp.Length;
                }
                if (rp.Length > 0)
                {
                    Array.Copy(rp, 0, rPredFlat, rCur, rp.Length);
                    Array.Copy(rt, 0, rTgtFlat, rCur, rt.Length);
                    if (hasRRef) Array.Copy(p.RejectedRef!, 0, rRefFlat, rCur, rp.Length);
                    rCur += rp.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pPids = pids)
            fixed (float* pCPred = cPredFlat)
            fixed (float* pCTgt = cTgtFlat)
            fixed (float* pCRef = cRefFlat)
            fixed (nuint* pCLens = cLens)
            fixed (float* pRPred = rPredFlat)
            fixed (float* pRTgt = rTgtFlat)
            fixed (float* pRRef = rRefFlat)
            fixed (nuint* pRLens = rLens)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_diffusion_dpo_trainer_step(
                    _handle,
                    pPids,
                    pCPred,
                    pCTgt,
                    hasCRef ? pCRef : null,
                    pCLens,
                    pRPred,
                    pRTgt,
                    hasRRef ? pRRef : null,
                    pRLens,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopReflTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class ReflTrainer : IDisposable
    {
        private IntPtr _handle;

        internal ReflTrainer(IntPtr rawHandle)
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

        ~ReflTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_refl_trainer_free(h);
            }
        }

        public static unsafe SynopResult<ReflTrainer> Create(
            ReflConfig config,
            DenoisingVecCallback policyPred,
            ApplyStepCallback policyApplyStep,
            DiffRewardCallback diffReward)
        {
            if (policyPred == null || policyApplyStep == null || diffReward == null)
            {
                return SynopResult<ReflTrainer>.Err(
                    SynopStatus.ErrNullPointer, "ReflTrainer required callback is null");
            }
            SynopRlReflConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                DenoisingPolicyVec = policyPred,
                ApplyStep = policyApplyStep,
                DiffReward = diffReward,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_refl_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.DenoisingPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                RlTrainersCallbackTrampolines.DiffReward,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<ReflTrainer>.FromLastError(st);
            }
            return SynopResult<ReflTrainer>.Ok(new ReflTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<ReflTrajectoryInput> trajectories)
        {
            if (trajectories == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "trajectories is null");
            }
            int count = trajectories.Count;
            nuint[] pLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] sLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] eLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            bool hasRef = count > 0 && trajectories[0].Ref != null && trajectories[0].Ref!.Length > 0;
            int pTotal = 0;
            int sTotal = 0;
            int eTotal = 0;
            for (int i = 0; i < count; i++)
            {
                ReflTrajectoryInput t = trajectories[i];
                float[] pr = t.Pred ?? Array.Empty<float>();
                float[] fs = t.FinalSample ?? Array.Empty<float>();
                float[] pe = t.PromptEmbedding ?? Array.Empty<float>();
                if (hasRef && (t.Ref == null || t.Ref.Length != pr.Length))
                {
                    return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "ReFL ref length mismatch");
                }
                pTotal += pr.Length;
                sTotal += fs.Length;
                eTotal += pe.Length;
            }
            float[] pFlat = pTotal > 0 ? new float[pTotal] : Array.Empty<float>();
            float[] rFlat = (hasRef && pTotal > 0) ? new float[pTotal] : Array.Empty<float>();
            float[] sFlat = sTotal > 0 ? new float[sTotal] : Array.Empty<float>();
            float[] eFlat = eTotal > 0 ? new float[eTotal] : Array.Empty<float>();

            int pCur = 0;
            int sCur = 0;
            int eCur = 0;
            for (int i = 0; i < count; i++)
            {
                ReflTrajectoryInput t = trajectories[i];
                float[] pr = t.Pred ?? Array.Empty<float>();
                float[] fs = t.FinalSample ?? Array.Empty<float>();
                float[] pe = t.PromptEmbedding ?? Array.Empty<float>();
                pLens[i] = (nuint)pr.Length;
                sLens[i] = (nuint)fs.Length;
                eLens[i] = (nuint)pe.Length;
                if (pr.Length > 0)
                {
                    Array.Copy(pr, 0, pFlat, pCur, pr.Length);
                    if (hasRef) Array.Copy(t.Ref!, 0, rFlat, pCur, pr.Length);
                    pCur += pr.Length;
                }
                if (fs.Length > 0)
                {
                    Array.Copy(fs, 0, sFlat, sCur, fs.Length);
                    sCur += fs.Length;
                }
                if (pe.Length > 0)
                {
                    Array.Copy(pe, 0, eFlat, eCur, pe.Length);
                    eCur += pe.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (float* pPFlat = pFlat)
            fixed (float* pRFlat = rFlat)
            fixed (nuint* pPLens = pLens)
            fixed (float* pSFlat = sFlat)
            fixed (nuint* pSLens = sLens)
            fixed (float* pEFlat = eFlat)
            fixed (nuint* pELens = eLens)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_refl_trainer_step(
                    _handle,
                    pPFlat,
                    hasRef ? pRFlat : null,
                    pPLens,
                    pSFlat,
                    pSLens,
                    pEFlat,
                    pELens,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 3. Video RL & Self-Forcing Trainers (2): VideoGrpo, SelfForcingVideo
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopVideoGrpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class VideoGrpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal VideoGrpoTrainer(IntPtr rawHandle)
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

        ~VideoGrpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_video_grpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<VideoGrpoTrainer> Create(
            VideoGrpoConfig config,
            VideoVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep,
            VideoRolloutCallback rollout,
            VideoRewardCallback reward,
            VideoVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null || rollout == null || reward == null)
            {
                return SynopResult<VideoGrpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "VideoGrpoTrainer required callback is null");
            }
            SynopRlVideoGrpoConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                VideoPolicyVec = policyLogProbs,
                ApplyStep = policyApplyStep,
                VideoRollout = rollout,
                VideoReward = reward,
                VideoRefVec = refLogProbs,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_video_grpo_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.VideoPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                RlTrainersCallbackTrampolines.VideoRollout,
                RlTrainersCallbackTrampolines.VideoReward,
                refLogProbs != null ? RlTrainersCallbackTrampolines.VideoRefVec : null,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<VideoGrpoTrainer>.FromLastError(st);
            }
            return SynopResult<VideoGrpoTrainer>.Ok(new VideoGrpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<ConditioningPrompt> prompts)
        {
            if (prompts == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "prompts is null");
            }
            RlTrainersMarshal.FlattenCondPrompts(prompts, out ulong[] ids, out float[] condsFlat, out nuint[] lens);
            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pIds = ids)
            fixed (float* pConds = condsFlat)
            fixed (nuint* pLens = lens)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_video_grpo_trainer_step(
                    _handle, pIds, pConds, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopSelfForcingVideoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class SelfForcingVideoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal SelfForcingVideoTrainer(IntPtr rawHandle)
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

        ~SelfForcingVideoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_self_forcing_video_trainer_free(h);
            }
        }

        public static unsafe SynopResult<SelfForcingVideoTrainer> Create(
            SelfForcingConfig config,
            GeneratorCallback generator,
            GeneratorApplyStepCallback generatorApplyStep,
            GeneratorCallback realScore,
            GeneratorCallback fakeScore,
            ScoreCriticUpdateCallback updateFakeScore)
        {
            if (generator == null || generatorApplyStep == null || realScore == null ||
                fakeScore == null || updateFakeScore == null)
            {
                return SynopResult<SelfForcingVideoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "SelfForcingVideoTrainer required callback is null");
            }
            SynopRlSelfForcingConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                Generator = generator,
                GeneratorApplyStep = generatorApplyStep,
                RealScore = realScore,
                FakeScore = fakeScore,
                ScoreCriticUpdate = updateFakeScore,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_self_forcing_video_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.Generator,
                RlTrainersCallbackTrampolines.GeneratorApplyStep,
                RlTrainersCallbackTrampolines.RealScore,
                RlTrainersCallbackTrampolines.FakeScore,
                RlTrainersCallbackTrampolines.ScoreCriticUpdate,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<SelfForcingVideoTrainer>.FromLastError(st);
            }
            return SynopResult<SelfForcingVideoTrainer>.Ok(new SelfForcingVideoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<SelfForcingVideoItemInput> items)
        {
            if (items == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "items is null");
            }
            if (items.Count == 0 || items[0].ChunkNoises == null || items[0].ChunkNoises.Length == 0 ||
                items[0].ChunkNoises[0] == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "SelfForcingVideo batch empty");
            }
            int count = items.Count;
            int latentDim = items[0].ChunkNoises[0].Length;
            nuint[] chunksPer = new nuint[count];
            nuint[] condLens = new nuint[count];
            int totalChunks = 0;
            int totalCond = 0;
            for (int i = 0; i < count; i++)
            {
                SelfForcingVideoItemInput it = items[i];
                int k = it.ChunkNoises == null ? 0 : it.ChunkNoises.Length;
                if (k == 0 || it.ChunkDiffNoises == null || it.ChunkDiffNoises.Length != k ||
                    it.ChunkTimesteps == null || it.ChunkTimesteps.Length != k)
                {
                    return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "SelfForcingVideo chunk mismatch");
                }
                for (int c = 0; c < k; c++)
                {
                    if (it.ChunkNoises![c] == null || it.ChunkNoises[c].Length != latentDim ||
                        it.ChunkDiffNoises[c] == null || it.ChunkDiffNoises[c].Length != latentDim)
                    {
                        return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "SelfForcingVideo latent_dim mismatch");
                    }
                }
                chunksPer[i] = (nuint)k;
                totalChunks += k;
                float[] pc = it.PromptConditioning ?? Array.Empty<float>();
                condLens[i] = (nuint)pc.Length;
                totalCond += pc.Length;
            }
            int totalLatent = checked(totalChunks * latentDim);
            float[] noisesFlat = totalLatent > 0 ? new float[totalLatent] : Array.Empty<float>();
            float[] diffFlat = totalLatent > 0 ? new float[totalLatent] : Array.Empty<float>();
            float[] tsFlat = totalChunks > 0 ? new float[totalChunks] : Array.Empty<float>();
            float[] condsFlat = totalCond > 0 ? new float[totalCond] : Array.Empty<float>();

            int lCur = 0;
            int tCur = 0;
            int cCur = 0;
            for (int i = 0; i < count; i++)
            {
                SelfForcingVideoItemInput it = items[i];
                int k = it.ChunkNoises.Length;
                Array.Copy(it.ChunkTimesteps, 0, tsFlat, tCur, k);
                tCur += k;
                float[] pc = it.PromptConditioning ?? Array.Empty<float>();
                if (pc.Length > 0)
                {
                    Array.Copy(pc, 0, condsFlat, cCur, pc.Length);
                    cCur += pc.Length;
                }
                for (int c = 0; c < k; c++)
                {
                    if (latentDim > 0)
                    {
                        Array.Copy(it.ChunkNoises[c], 0, noisesFlat, lCur, latentDim);
                        Array.Copy(it.ChunkDiffNoises[c], 0, diffFlat, lCur, latentDim);
                        lCur += latentDim;
                    }
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (float* pNoises = noisesFlat)
            fixed (float* pDiffs = diffFlat)
            fixed (float* pTs = tsFlat)
            fixed (nuint* pChunks = chunksPer)
            fixed (float* pConds = condsFlat)
            fixed (nuint* pCondLens = condLens)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_self_forcing_video_trainer_step(
                    _handle,
                    pNoises,
                    pDiffs,
                    pTs,
                    pChunks,
                    (nuint)latentDim,
                    pConds,
                    pCondLens,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 4. Audio LM Trainers (3): AudioLmGrpo, AudioLmDpo, AudioLmOpd
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopAudioLmGrpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class AudioLmGrpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal AudioLmGrpoTrainer(IntPtr rawHandle)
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

        ~AudioLmGrpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_audio_lm_grpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<AudioLmGrpoTrainer> Create(
            AudioLmGrpoConfig config,
            AudioLmVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep,
            AudioLmRolloutCallback rollout,
            AudioLmRewardCallback reward,
            AudioLmVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null || rollout == null || reward == null)
            {
                return SynopResult<AudioLmGrpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "AudioLmGrpoTrainer required callback is null");
            }
            SynopRlAudioLmGrpoConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                AudioLmPolicyVec = policyLogProbs,
                ApplyStep = policyApplyStep,
                AudioLmRollout = rollout,
                AudioLmReward = reward,
                AudioLmRefOrTeacherVec = refLogProbs,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_audio_lm_grpo_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.AudioLmPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                RlTrainersCallbackTrampolines.AudioLmRollout,
                RlTrainersCallbackTrampolines.AudioLmReward,
                refLogProbs != null ? RlTrainersCallbackTrampolines.AudioLmRefOrTeacherVec : null,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<AudioLmGrpoTrainer>.FromLastError(st);
            }
            return SynopResult<AudioLmGrpoTrainer>.Ok(new AudioLmGrpoTrainer(raw));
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
                uint st = NativeMethodsRlTrainers.synop_rl_audio_lm_grpo_trainer_step(
                    _handle, pIds, pToks, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopAudioLmDpoTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class AudioLmDpoTrainer : IDisposable
    {
        private IntPtr _handle;

        internal AudioLmDpoTrainer(IntPtr rawHandle)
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

        ~AudioLmDpoTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_audio_lm_dpo_trainer_free(h);
            }
        }

        public static unsafe SynopResult<AudioLmDpoTrainer> Create(
            AudioLmDpoConfig config,
            AudioLmVecCallback policyLogProbs,
            ApplyStepCallback policyApplyStep,
            AudioLmVecCallback? refLogProbs = null)
        {
            if (policyLogProbs == null || policyApplyStep == null)
            {
                return SynopResult<AudioLmDpoTrainer>.Err(
                    SynopStatus.ErrNullPointer, "AudioLmDpoTrainer required callback is null");
            }
            SynopRlAudioLmDpoConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                AudioLmPolicyVec = policyLogProbs,
                ApplyStep = policyApplyStep,
                AudioLmRefOrTeacherVec = refLogProbs,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_audio_lm_dpo_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.AudioLmPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                refLogProbs != null ? RlTrainersCallbackTrampolines.AudioLmRefOrTeacherVec : null,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<AudioLmDpoTrainer>.FromLastError(st);
            }
            return SynopResult<AudioLmDpoTrainer>.Ok(new AudioLmDpoTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<AudioLmDpoPairInput> pairs)
        {
            if (pairs == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "pairs is null");
            }
            int count = pairs.Count;
            ulong[] pids = count > 0 ? new ulong[count] : Array.Empty<ulong>();
            nuint[] ctLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] caFrames = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] rtLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] raFrames = count > 0 ? new nuint[count] : Array.Empty<nuint>();

            int ctTotal = 0;
            int caTotal = 0;
            int rtTotal = 0;
            int raTotal = 0;
            for (int i = 0; i < count; i++)
            {
                AudioLmDpoPairInput p = pairs[i];
                ctTotal += (p.ChosenTextIds ?? Array.Empty<uint>()).Length;
                caTotal += (p.ChosenCbTokensFlat ?? Array.Empty<uint>()).Length;
                rtTotal += (p.RejectedTextIds ?? Array.Empty<uint>()).Length;
                raTotal += (p.RejectedCbTokensFlat ?? Array.Empty<uint>()).Length;
            }

            uint[] ctFlat = ctTotal > 0 ? new uint[ctTotal] : Array.Empty<uint>();
            uint[] caFlat = caTotal > 0 ? new uint[caTotal] : Array.Empty<uint>();
            uint[] rtFlat = rtTotal > 0 ? new uint[rtTotal] : Array.Empty<uint>();
            uint[] raFlat = raTotal > 0 ? new uint[raTotal] : Array.Empty<uint>();

            int ctCur = 0;
            int caCur = 0;
            int rtCur = 0;
            int raCur = 0;
            for (int i = 0; i < count; i++)
            {
                AudioLmDpoPairInput p = pairs[i];
                pids[i] = p.PromptId;
                uint[] ct = p.ChosenTextIds ?? Array.Empty<uint>();
                uint[] ca = p.ChosenCbTokensFlat ?? Array.Empty<uint>();
                uint[] rt = p.RejectedTextIds ?? Array.Empty<uint>();
                uint[] ra = p.RejectedCbTokensFlat ?? Array.Empty<uint>();
                ctLens[i] = (nuint)ct.Length;
                caFrames[i] = p.ChosenAudioFrames;
                rtLens[i] = (nuint)rt.Length;
                raFrames[i] = p.RejectedAudioFrames;
                if (ct.Length > 0) { Array.Copy(ct, 0, ctFlat, ctCur, ct.Length); ctCur += ct.Length; }
                if (ca.Length > 0) { Array.Copy(ca, 0, caFlat, caCur, ca.Length); caCur += ca.Length; }
                if (rt.Length > 0) { Array.Copy(rt, 0, rtFlat, rtCur, rt.Length); rtCur += rt.Length; }
                if (ra.Length > 0) { Array.Copy(ra, 0, raFlat, raCur, ra.Length); raCur += ra.Length; }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (ulong* pPids = pids)
            fixed (uint* pCtFlat = ctFlat)
            fixed (nuint* pCtLens = ctLens)
            fixed (uint* pCaFlat = caFlat)
            fixed (nuint* pCaFrames = caFrames)
            fixed (uint* pRtFlat = rtFlat)
            fixed (nuint* pRtLens = rtLens)
            fixed (uint* pRaFlat = raFlat)
            fixed (nuint* pRaFrames = raFrames)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_audio_lm_dpo_trainer_step(
                    _handle,
                    pPids,
                    pCtFlat,
                    pCtLens,
                    pCaFlat,
                    pCaFrames,
                    pRtFlat,
                    pRtLens,
                    pRaFlat,
                    pRaFrames,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopAudioLmOpdTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class AudioLmOpdTrainer : IDisposable
    {
        private IntPtr _handle;

        internal AudioLmOpdTrainer(IntPtr rawHandle)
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

        ~AudioLmOpdTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_audio_lm_opd_trainer_free(h);
            }
        }

        public static unsafe SynopResult<AudioLmOpdTrainer> Create(
            AudioLmOpdConfig config,
            AudioLmVecCallback studentLogProbs,
            ApplyStepCallback studentApplyStep,
            AudioLmRolloutCallback rollout,
            AudioLmVecCallback teacherLogProbs,
            AudioLmVecCallback? acousticRefLogProbs = null)
        {
            if (studentLogProbs == null || studentApplyStep == null || rollout == null || teacherLogProbs == null)
            {
                return SynopResult<AudioLmOpdTrainer>.Err(
                    SynopStatus.ErrNullPointer, "AudioLmOpdTrainer required callback is null");
            }
            SynopRlAudioLmOpdConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                AudioLmPolicyVec = studentLogProbs,
                ApplyStep = studentApplyStep,
                AudioLmRollout = rollout,
                AudioLmRefOrTeacherVec = teacherLogProbs,
                AudioLmAcousticRefVec = acousticRefLogProbs,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_audio_lm_opd_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.AudioLmPolicyVec,
                RlTrainersCallbackTrampolines.ApplyStep,
                RlTrainersCallbackTrampolines.AudioLmRollout,
                RlTrainersCallbackTrampolines.AudioLmRefOrTeacherVec,
                acousticRefLogProbs != null ? RlTrainersCallbackTrampolines.AudioLmAcousticRefVec : null,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<AudioLmOpdTrainer>.FromLastError(st);
            }
            return SynopResult<AudioLmOpdTrainer>.Ok(new AudioLmOpdTrainer(raw));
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
                uint st = NativeMethodsRlTrainers.synop_rl_audio_lm_opd_trainer_step(
                    _handle, pIds, pToks, pLens, (nuint)prompts.Count, &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 5. Distillation Trainers (2): DmdTrainer & ScmTrainer
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopDmdTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class DmdTrainer : IDisposable
    {
        private IntPtr _handle;

        internal DmdTrainer(IntPtr rawHandle)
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

        ~DmdTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_dmd_trainer_free(h);
            }
        }

        public static unsafe SynopResult<DmdTrainer> Create(
            DmdConfig config,
            GeneratorCallback generator,
            GeneratorApplyStepCallback generatorApplyStep,
            GeneratorCallback realScore,
            GeneratorCallback fakeScore,
            ScoreCriticUpdateCallback updateFakeScore,
            GanLogitCallback? ganLogit = null,
            GanUpdateCallback? updateGan = null)
        {
            if (generator == null || generatorApplyStep == null || realScore == null ||
                fakeScore == null || updateFakeScore == null)
            {
                return SynopResult<DmdTrainer>.Err(
                    SynopStatus.ErrNullPointer, "DmdTrainer required callback is null");
            }
            SynopRlDmdConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                Generator = generator,
                GeneratorApplyStep = generatorApplyStep,
                RealScore = realScore,
                FakeScore = fakeScore,
                ScoreCriticUpdate = updateFakeScore,
                GanLogit = ganLogit,
                GanUpdate = updateGan,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_dmd_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.Generator,
                RlTrainersCallbackTrampolines.GeneratorApplyStep,
                RlTrainersCallbackTrampolines.RealScore,
                RlTrainersCallbackTrampolines.FakeScore,
                RlTrainersCallbackTrampolines.ScoreCriticUpdate,
                ganLogit != null ? RlTrainersCallbackTrampolines.GanLogit : null,
                updateGan != null ? RlTrainersCallbackTrampolines.GanUpdate : null,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<DmdTrainer>.FromLastError(st);
            }
            return SynopResult<DmdTrainer>.Ok(new DmdTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<DmdBatchItemInput> items)
        {
            if (items == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "items is null");
            }
            int count = items.Count;
            nuint[] lLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] cLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            float[] ts = count > 0 ? new float[count] : Array.Empty<float>();
            bool hasReal = count > 0 && items[0].RealSample != null;
            bool hasAnc = count > 0 && items[0].OdeAnchor != null;
            int lTotal = 0;
            int cTotal = 0;
            for (int i = 0; i < count; i++)
            {
                DmdBatchItemInput it = items[i];
                float[] n = it.Noise ?? Array.Empty<float>();
                float[] dn = it.DiffusionNoise ?? Array.Empty<float>();
                float[] c = it.Conditioning ?? Array.Empty<float>();
                if (n.Length != dn.Length)
                {
                    return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "DMD noise/diff_noise mismatch");
                }
                if (hasReal && (it.RealSample == null || it.RealSample.Length != n.Length))
                {
                    return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "DMD inconsistent real_sample");
                }
                if (hasAnc && (it.OdeAnchor == null || it.OdeAnchor.Length != n.Length))
                {
                    return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "DMD inconsistent ode_anchor");
                }
                lTotal += n.Length;
                cTotal += c.Length;
            }
            float[] nFlat = lTotal > 0 ? new float[lTotal] : Array.Empty<float>();
            float[] dnFlat = lTotal > 0 ? new float[lTotal] : Array.Empty<float>();
            float[] cFlat = cTotal > 0 ? new float[cTotal] : Array.Empty<float>();
            float[] realFlat = (hasReal && lTotal > 0) ? new float[lTotal] : Array.Empty<float>();
            float[] ancFlat = (hasAnc && lTotal > 0) ? new float[lTotal] : Array.Empty<float>();

            int lCur = 0;
            int cCur = 0;
            for (int i = 0; i < count; i++)
            {
                DmdBatchItemInput it = items[i];
                float[] n = it.Noise ?? Array.Empty<float>();
                float[] dn = it.DiffusionNoise ?? Array.Empty<float>();
                float[] c = it.Conditioning ?? Array.Empty<float>();
                lLens[i] = (nuint)n.Length;
                cLens[i] = (nuint)c.Length;
                ts[i] = it.Timestep;
                if (n.Length > 0)
                {
                    Array.Copy(n, 0, nFlat, lCur, n.Length);
                    Array.Copy(dn, 0, dnFlat, lCur, dn.Length);
                    if (hasReal) Array.Copy(it.RealSample!, 0, realFlat, lCur, n.Length);
                    if (hasAnc) Array.Copy(it.OdeAnchor!, 0, ancFlat, lCur, n.Length);
                    lCur += n.Length;
                }
                if (c.Length > 0)
                {
                    Array.Copy(c, 0, cFlat, cCur, c.Length);
                    cCur += c.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (float* pNFlat = nFlat)
            fixed (float* pDnFlat = dnFlat)
            fixed (nuint* pLLens = lLens)
            fixed (float* pCFlat = cFlat)
            fixed (nuint* pCLens = cLens)
            fixed (float* pTs = ts)
            fixed (float* pRealFlat = realFlat)
            fixed (float* pAncFlat = ancFlat)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_dmd_trainer_step(
                    _handle,
                    pNFlat,
                    pDnFlat,
                    pLLens,
                    pCFlat,
                    pCLens,
                    pTs,
                    hasReal ? pRealFlat : null,
                    hasAnc ? pAncFlat : null,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopScmTrainerHandle` with Unity IL2CPP AOT callbacks.</summary>
    public sealed class ScmTrainer : IDisposable
    {
        private IntPtr _handle;

        internal ScmTrainer(IntPtr rawHandle)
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

        ~ScmTrainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsRlTrainers.synop_rl_scm_trainer_free(h);
            }
        }

        public static unsafe SynopResult<ScmTrainer> Create(
            ScmConfig config,
            GeneratorCallback generator,
            GeneratorApplyStepCallback generatorApplyStep)
        {
            if (generator == null || generatorApplyStep == null)
            {
                return SynopResult<ScmTrainer>.Err(
                    SynopStatus.ErrNullPointer, "ScmTrainer required callback is null");
            }
            SynopRlScmConfigNative cfgNative = config.ToNative();
            RlTrainersCallbackBundle bundle = new RlTrainersCallbackBundle
            {
                Generator = generator,
                GeneratorApplyStep = generatorApplyStep,
            };
            GCHandle gc = GCHandle.Alloc(bundle);
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsRlTrainers.synop_rl_scm_trainer_new(
                &cfgNative,
                RlTrainersCallbackTrampolines.Generator,
                RlTrainersCallbackTrampolines.GeneratorApplyStep,
                GCHandle.ToIntPtr(gc),
                RlTrainersCallbackTrampolines.DropGcHandle,
                &raw);
            if (st != 0u)
            {
                gc.Free();
                return SynopResult<ScmTrainer>.FromLastError(st);
            }
            return SynopResult<ScmTrainer>.Ok(new ScmTrainer(raw));
        }

        public unsafe SynopResult<RlStepSummary> Step(IReadOnlyList<ScmBatchItemInput> items)
        {
            if (items == null)
            {
                return SynopResult<RlStepSummary>.Err(SynopStatus.ErrNullPointer, "items is null");
            }
            int count = items.Count;
            nuint[] lLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            nuint[] cLens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            float[] tHighs = count > 0 ? new float[count] : Array.Empty<float>();
            float[] tLows = count > 0 ? new float[count] : Array.Empty<float>();
            int lTotal = 0;
            int cTotal = 0;
            for (int i = 0; i < count; i++)
            {
                ScmBatchItemInput it = items[i];
                float[] cl = it.CleanSample ?? Array.Empty<float>();
                float[] n = it.Noise ?? Array.Empty<float>();
                float[] c = it.Conditioning ?? Array.Empty<float>();
                if (cl.Length != n.Length)
                {
                    return SynopResult<RlStepSummary>.Err(SynopStatus.ErrInvalidArg, "sCM clean/noise mismatch");
                }
                lTotal += cl.Length;
                cTotal += c.Length;
            }
            float[] cleanFlat = lTotal > 0 ? new float[lTotal] : Array.Empty<float>();
            float[] noiseFlat = lTotal > 0 ? new float[lTotal] : Array.Empty<float>();
            float[] condFlat = cTotal > 0 ? new float[cTotal] : Array.Empty<float>();

            int lCur = 0;
            int cCur = 0;
            for (int i = 0; i < count; i++)
            {
                ScmBatchItemInput it = items[i];
                float[] cl = it.CleanSample ?? Array.Empty<float>();
                float[] n = it.Noise ?? Array.Empty<float>();
                float[] c = it.Conditioning ?? Array.Empty<float>();
                lLens[i] = (nuint)cl.Length;
                cLens[i] = (nuint)c.Length;
                tHighs[i] = it.THigh;
                tLows[i] = it.TLow;
                if (cl.Length > 0)
                {
                    Array.Copy(cl, 0, cleanFlat, lCur, cl.Length);
                    Array.Copy(n, 0, noiseFlat, lCur, n.Length);
                    lCur += cl.Length;
                }
                if (c.Length > 0)
                {
                    Array.Copy(c, 0, condFlat, cCur, c.Length);
                    cCur += c.Length;
                }
            }

            SynopRlStepSummaryNative raw = default;
            fixed (float* pClean = cleanFlat)
            fixed (float* pNoise = noiseFlat)
            fixed (nuint* pLLens = lLens)
            fixed (float* pCond = condFlat)
            fixed (nuint* pCLens = cLens)
            fixed (float* pTh = tHighs)
            fixed (float* pTl = tLows)
            {
                uint st = NativeMethodsRlTrainers.synop_rl_scm_trainer_step(
                    _handle,
                    pClean,
                    pNoise,
                    pLLens,
                    pCond,
                    pCLens,
                    pTh,
                    pTl,
                    (nuint)count,
                    &raw);
                return st == 0u
                    ? SynopResult<RlStepSummary>.Ok(RlStepSummary.FromNative(raw))
                    : SynopResult<RlStepSummary>.FromLastError(st);
            }
        }
    }
}
