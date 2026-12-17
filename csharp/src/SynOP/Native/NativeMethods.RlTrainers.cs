using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 6: `synop_c_rl_trainers.h` Fixed-Layout POD Structs (15 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 40-byte C99 POD matching `SynopRlWorldModelUpdateStats` (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlWorldModelUpdateStatsNative
    {
        public double DynamicsKl;
        public double ReconLoss;
        public double RewardLoss;
        public double ContinueLoss;
        public double GradNorm;
    }

    /// <summary>Exact 88-byte C99 POD matching `SynopRlEnvPpoConfig` (SYNOP_STATIC_ASSERT == 88).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlEnvPpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Gamma;
        public double GaeLambda;
        public double ClipRange;
        public double VfCoef;
        public double EntropyCoef;
        public ulong Seed;
        public uint NumEnvs;
        public uint ObsDim;
        public uint ActionDim;
        public uint RolloutSteps;
        public uint PpoEpochs;
        public byte IsDiscrete;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 104-byte C99 POD matching `SynopRlSacConfig` (SYNOP_STATIC_ASSERT == 104).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlSacConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Gamma;
        public double Tau;
        public double InitialAlpha;
        public double TargetEntropy;
        public double AlphaLr;
        public double PerAlpha;
        public double PerBeta;
        public ulong Seed;
        public uint ObsDim;
        public uint ActionDim;
        public uint BatchSize;
        public uint LearningStarts;
        public uint ReplayCapacity;
        public byte AutoAlpha;
        public byte UsePrioritizedReplay;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 112-byte C99 POD matching `SynopRlDqnConfig` (SYNOP_STATIC_ASSERT == 112).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlDqnConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Gamma;
        public double TargetTau;
        public double HuberDelta;
        public double EpsStart;
        public double EpsEnd;
        public double PerAlpha;
        public double PerBeta;
        public ulong Seed;
        public uint ObsDim;
        public uint NumActions;
        public uint BatchSize;
        public uint LearningStarts;
        public uint TargetUpdateEvery;
        public uint EpsDecaySteps;
        public uint ReplayCapacity;
        public byte UsePrioritizedReplay;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 96-byte C99 POD matching `SynopRlDreamerConfig` (SYNOP_STATIC_ASSERT == 96).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlDreamerConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double WorldModelLr;
        public double Gamma;
        public double GaeLambda;
        public double PerAlpha;
        public double PerBeta;
        public ulong Seed;
        public uint ObsDim;
        public uint ActionDim;
        public uint LatentDim;
        public uint BatchSize;
        public uint LearningStarts;
        public uint ImaginationHorizon;
        public uint ReplayCapacity;
        public byte UsePrioritizedReplay;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 80-byte C99 POD matching `SynopRlFlowGrpoConfig` (SYNOP_STATIC_ASSERT == 80).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlFlowGrpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double ClipLow;
        public double ClipHigh;
        public double KlBeta;
        public float VideoEarlyStepBoost;
        public uint GroupSize;
        public uint PpoEpochs;
        public uint KlKind;
        public uint AdvantageKind;
        public uint MaxSteps;
        public uint MaxSampleLen;
        public uint WeightSyncEvery;
        public byte UseCachedRef;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 24-byte C99 POD matching `SynopRlDiffusionDpoConfig` (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlDiffusionDpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Beta;
    }

    /// <summary>Exact 40-byte C99 POD matching `SynopRlReflConfig` (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlReflConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double RewardScale;
        public double AnchorWeight;
        public uint TruncBackpropSteps;
        public fixed byte Pad0[4];
    }

    /// <summary>Exact 96-byte C99 POD matching `SynopRlVideoGrpoConfig` (SYNOP_STATIC_ASSERT == 96).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlVideoGrpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double ClipLow;
        public double ClipHigh;
        public double KlBeta;
        public double TemporalSmoothnessPenalty;
        public double FlickerPenalty;
        public float EarlyChunkWeight;
        public uint GroupSize;
        public uint PpoEpochs;
        public uint KlKind;
        public uint AdvantageKind;
        public uint MaxChunks;
        public uint MaxFrames;
        public uint FrameLatentDim;
        public uint WeightSyncEvery;
        public byte UseCachedRef;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 48-byte C99 POD matching `SynopRlSelfForcingConfig` (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlSelfForcingConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double FakeScoreLr;
        public double BoundaryContinuityWeight;
        public uint FakeScoreStepsPerGenStep;
        public uint GradHorizonChunks;
        public uint WeightSyncEvery;
        public byte NormalizeDmdGrad;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 176-byte C99 POD matching `SynopRlAudioLmGrpoConfig` (SYNOP_STATIC_ASSERT == 176).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlAudioLmGrpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double ClipLow;
        public double ClipHigh;
        public double KlBeta;
        public double TextWeight;
        public double AlignmentPenaltyWeight;
        public double MinFramesPerTok;
        public double MaxFramesPerTok;
        public fixed double CodebookWeights[8];
        public uint NumCodebooks;
        public uint GroupSize;
        public uint PpoEpochs;
        public uint KlKind;
        public uint AdvantageKind;
        public uint MaxTextLen;
        public uint MaxAudioFrames;
        public uint WeightSyncEvery;
        public byte UseCachedRef;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 128-byte C99 POD matching `SynopRlAudioLmDpoConfig` (SYNOP_STATIC_ASSERT == 128).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlAudioLmDpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Beta;
        public double LabelSmoothing;
        public double SimpoGamma;
        public double TextWeight;
        public fixed double CodebookWeights[8];
        public uint DpoKind;
        public uint NumCodebooks;
        public byte LengthNormalize;
        public byte UseCachedRef;
        public fixed byte Pad0[6];
    }

    /// <summary>Exact 144-byte C99 POD matching `SynopRlAudioLmOpdConfig` (SYNOP_STATIC_ASSERT == 144).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlAudioLmOpdConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double TextWeight;
        public double AcousticAnchorWeight;
        public double JsdBeta;
        public double SkewAlpha;
        public fixed double CodebookWeights[8];
        public uint Mode;
        public uint OpdKind;
        public uint NumCodebooks;
        public uint GroupSize;
        public uint MaxTextLen;
        public uint MaxAudioFrames;
        public uint WeightSyncEvery;
        public uint Pad0;
    }

    /// <summary>Exact 56-byte C99 POD matching `SynopRlDmdConfig` (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlDmdConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double FakeScoreLr;
        public double GanWeight;
        public double RegressionAnchorWeight;
        public uint FakeScoreStepsPerGenStep;
        public uint WeightSyncEvery;
        public byte NormalizeDmdGrad;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 32-byte C99 POD matching `SynopRlScmConfig` (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlScmConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double HuberC;
        public uint TangentWarmupSteps;
        public uint Pad0;
    }

    // ============================================================================
    // Layer 6: `synop_c_rl_trainers.h` Reverse P/Invoke Callback Delegates (29 delegates, IL2CPP AOT-Safe)
    // ============================================================================

    /// <summary>1. C99 callback `SynopRlControlActFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlControlActFn(
        float* obs,
        nuint obsDim,
        IntPtr userData,
        float* outAction,
        nuint actionDim,
        float* outLogProb,
        float* outValue
    );

    /// <summary>2. C99 callback `SynopRlControlValueFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlControlValueFn(
        float* obs,
        nuint obsDim,
        IntPtr userData,
        float* outValue
    );

    /// <summary>3. C99 callback `SynopRlControlEvalFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlControlEvalFn(
        float* obs,
        nuint obsDim,
        float* action,
        nuint actionDim,
        IntPtr userData,
        float* outLogProb,
        float* outValue,
        float* outEntropy
    );

    /// <summary>4. C99 callback `SynopRlControlUpdateFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlControlUpdateFn(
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
        ulong* inoutWeightGeneration
    );

    /// <summary>5. C99 callback `SynopRlSacSampleFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlSacSampleFn(
        float* obs,
        nuint obsDim,
        [MarshalAs(UnmanagedType.I1)] bool deterministic,
        IntPtr userData,
        float* outAction,
        nuint actionDim,
        float* outLogProb
    );

    /// <summary>6. C99 callback `SynopRlSacEvalQFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlSacEvalQFn(
        float* obs,
        nuint obsDim,
        float* action,
        nuint actionDim,
        IntPtr userData,
        float* outQ1,
        float* outQ2
    );

    /// <summary>7. C99 callback `SynopRlSacUpdateCriticsFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlSacUpdateCriticsFn(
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
        ulong* inoutWeightGeneration
    );

    /// <summary>8. C99 callback `SynopRlSacUpdateActorFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlSacUpdateActorFn(
        float* obsFlat,
        nuint obsDim,
        nuint count,
        double alpha,
        double learningRate,
        IntPtr userData,
        double* outGradNorm,
        ulong* inoutWeightGeneration
    );

    /// <summary>9. C99 callback `SynopRlSoftTargetUpdateFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate uint SynopRlSoftTargetUpdateFn(
        double tau,
        IntPtr userData
    );

    /// <summary>10. C99 callback `SynopRlDqnQValuesFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlDqnQValuesFn(
        float* obs,
        nuint obsDim,
        IntPtr userData,
        float* outQValues,
        nuint numActions
    );

    /// <summary>11. C99 callback `SynopRlDqnUpdateFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlDqnUpdateFn(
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
        ulong* inoutWeightGeneration
    );

    /// <summary>12. C99 callback `SynopRlWorldUpdateFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlWorldUpdateFn(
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
        SynopRlWorldModelUpdateStatsNative* outStats
    );

    /// <summary>13. C99 callback `SynopRlWorldImagineFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlWorldImagineFn(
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
        float* outLogProbsFlat
    );

    /// <summary>14. C99 callback `SynopRlWorldUpdateAcFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlWorldUpdateAcFn(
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
        ulong* inoutWeightGeneration
    );

    /// <summary>15. C99 callback `SynopRlDenoisingVecFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlDenoisingVecFn(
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
        nuint outLen
    );

    /// <summary>16. C99 callback `SynopRlDenoisingRolloutFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlDenoisingRolloutFn(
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
        nuint* outSampleLen
    );

    /// <summary>17. C99 callback `SynopRlDenoisingRewardFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlDenoisingRewardFn(
        ulong sampleId,
        ulong groupId,
        float* finalSample,
        nuint sampleLen,
        float* promptEmbedding,
        nuint condLen,
        IntPtr userData,
        float* outScore
    );

    /// <summary>18. C99 callback `SynopRlDiffRewardFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlDiffRewardFn(
        float* pred,
        nuint predLen,
        float* finalSample,
        nuint sampleLen,
        float* promptEmbedding,
        nuint condLen,
        IntPtr userData,
        float* outReward,
        float* outGrad
    );

    /// <summary>19. C99 callback `SynopRlVideoRolloutFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlVideoRolloutFn(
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
        float* outFps
    );

    /// <summary>20. C99 callback `SynopRlVideoVecFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlVideoVecFn(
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
        nuint outLen
    );

    /// <summary>21. C99 callback `SynopRlVideoRewardFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlVideoRewardFn(
        ulong sampleId,
        ulong groupId,
        float* frameLatentsFlat,
        nuint numFrames,
        nuint frameLatentDim,
        float* conditioning,
        nuint condLen,
        float fps,
        IntPtr userData,
        float* outScore
    );

    /// <summary>22. C99 callback `SynopRlAudioLmRolloutFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlAudioLmRolloutFn(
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
        float* outFrameRateHz
    );

    /// <summary>23. C99 callback `SynopRlAudioLmVecFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlAudioLmVecFn(
        ulong sampleId,
        ulong groupId,
        uint* textIds,
        nuint textLen,
        uint* cbTokensFlat,
        nuint numCodebooks,
        nuint audioFrames,
        IntPtr userData,
        float* outValues,
        nuint outLen
    );

    /// <summary>24. C99 callback `SynopRlAudioLmRewardFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlAudioLmRewardFn(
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
        float* outScore
    );

    /// <summary>25. C99 callback `SynopRlGeneratorFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlGeneratorFn(
        float* input,
        nuint latentDim,
        float* conditioning,
        nuint condDim,
        float timestep,
        IntPtr userData,
        float* outSample,
        nuint outLen
    );

    /// <summary>26. C99 callback `SynopRlGeneratorApplyStepFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlGeneratorApplyStepFn(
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
        ulong* inoutWeightGeneration
    );

    /// <summary>27. C99 callback `SynopRlScoreCriticUpdateFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlScoreCriticUpdateFn(
        float* noisyFlat,
        nuint* noisyLens,
        float* condsFlat,
        nuint* condLens,
        float* timesteps,
        float* targetsFlat,
        nuint batchSize,
        double learningRate,
        IntPtr userData,
        double* outGradNorm
    );

    /// <summary>28. C99 callback `SynopRlGanLogitFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlGanLogitFn(
        float* noisyX,
        nuint latentDim,
        float* conditioning,
        nuint condDim,
        float timestep,
        IntPtr userData,
        float* outLogit
    );

    /// <summary>29. C99 callback `SynopRlGanUpdateFn`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlGanUpdateFn(
        float* realNoisyFlat,
        float* fakeNoisyFlat,
        nuint* latentLens,
        float* condsFlat,
        nuint* condLens,
        float* timesteps,
        nuint batchSize,
        double learningRate,
        IntPtr userData,
        double* outGradNorm
    );

    /// <summary>
    /// Stage 4 Layer 6 Universal RL Live Trainers P/Invoke declarations over Pure C99 `synop_c_rl_trainers.h`
    /// (`libsynop_ffi`). Covers 100.0% of all 14 newly promoted trainers (42 functions, 15 PODs, 29 callback typedefs)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsRlTrainers
    {
        static NativeMethodsRlTrainers()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Control & World RL Trainers (4): EnvPPO, SAC, DQN, Dreamer (12 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_env_ppo_trainer_new(
            SynopRlEnvPpoConfigNative* config,
            SynopRlControlActFn actFn,
            SynopRlControlValueFn valueFn,
            SynopRlControlEvalFn evalFn,
            SynopRlControlUpdateFn updateFn,
            SynopRlEnvResetFn envResetFn,
            SynopRlEnvStepFn envStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_env_ppo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_env_ppo_trainer_step(
            IntPtr handle,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sac_trainer_new(
            SynopRlSacConfigNative* config,
            SynopRlSacSampleFn sampleFn,
            SynopRlSacEvalQFn evalQFn,
            SynopRlSacEvalQFn evalTargetQFn,
            SynopRlSacUpdateCriticsFn updateCriticsFn,
            SynopRlSacUpdateActorFn updateActorFn,
            SynopRlSoftTargetUpdateFn softUpdateFn,
            SynopRlEnvResetFn envResetFn,
            SynopRlEnvStepFn envStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_sac_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sac_trainer_step(
            IntPtr handle,
            nuint collectSteps,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dqn_trainer_new(
            SynopRlDqnConfigNative* config,
            SynopRlDqnQValuesFn qValuesFn,
            SynopRlDqnQValuesFn targetQValuesFn,
            SynopRlDqnUpdateFn updateQFn,
            SynopRlSoftTargetUpdateFn syncTargetFn,
            SynopRlEnvResetFn envResetFn,
            SynopRlEnvStepFn envStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_dqn_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dqn_trainer_step(
            IntPtr handle,
            nuint collectSteps,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dreamer_trainer_new(
            SynopRlDreamerConfigNative* config,
            SynopRlWorldUpdateFn updateWmFn,
            SynopRlWorldImagineFn imagineFn,
            SynopRlWorldUpdateAcFn updateAcFn,
            SynopRlControlActFn actRealFn,
            SynopRlEnvResetFn envResetFn,
            SynopRlEnvStepFn envStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_dreamer_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dreamer_trainer_step(
            IntPtr handle,
            nuint collectSteps,
            SynopRlStepSummaryNative* outSummary
        );

        // ============================================================================
        // 2. Diffusion / Flow RL Trainers (3): FlowGRPO, DiffusionDPO, ReFL (9 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_flow_grpo_trainer_new(
            SynopRlFlowGrpoConfigNative* config,
            SynopRlDenoisingVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlDenoisingRolloutFn rolloutFn,
            SynopRlDenoisingRewardFn rewardFn,
            SynopRlDenoisingVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_flow_grpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_flow_grpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            float* condsFlat,
            nuint* condLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_diffusion_dpo_trainer_new(
            SynopRlDiffusionDpoConfigNative* config,
            SynopRlDenoisingVecFn policyPredFn,
            SynopRlApplyStepFn policyApplyStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_diffusion_dpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_diffusion_dpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            float* chosenPredFlat,
            float* chosenTargetFlat,
            float* chosenRefFlat,
            nuint* chosenLens,
            float* rejectedPredFlat,
            float* rejectedTargetFlat,
            float* rejectedRefFlat,
            nuint* rejectedLens,
            nuint pairCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_refl_trainer_new(
            SynopRlReflConfigNative* config,
            SynopRlDenoisingVecFn policyPredFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlDiffRewardFn diffRewardFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_refl_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_refl_trainer_step(
            IntPtr handle,
            float* predFlat,
            float* refFlat,
            nuint* predLens,
            float* finalSampleFlat,
            nuint* finalSampleLens,
            float* promptEmbFlat,
            nuint* promptEmbLens,
            nuint trajCount,
            SynopRlStepSummaryNative* outSummary
        );

        // ============================================================================
        // 3. Video RL & Self-Forcing Trainers (2): VideoGRPO, SelfForcingVideo (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_video_grpo_trainer_new(
            SynopRlVideoGrpoConfigNative* config,
            SynopRlVideoVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlVideoRolloutFn rolloutFn,
            SynopRlVideoRewardFn rewardFn,
            SynopRlVideoVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_video_grpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_video_grpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            float* condsFlat,
            nuint* condLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_self_forcing_video_trainer_new(
            SynopRlSelfForcingConfigNative* config,
            SynopRlGeneratorFn generatorFn,
            SynopRlGeneratorApplyStepFn generatorApplyStepFn,
            SynopRlGeneratorFn realScoreFn,
            SynopRlGeneratorFn fakeScoreFn,
            SynopRlScoreCriticUpdateFn updateFakeScoreFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_self_forcing_video_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_self_forcing_video_trainer_step(
            IntPtr handle,
            float* chunkNoisesFlat,
            float* chunkDiffNoisesFlat,
            float* chunkTimestepsFlat,
            nuint* chunksPerItem,
            nuint chunkLatentDim,
            float* promptCondsFlat,
            nuint* promptCondLens,
            nuint itemCount,
            SynopRlStepSummaryNative* outSummary
        );

        // ============================================================================
        // 4. Audio LM Trainers (3): AudioLmGRPO, AudioLmDPO, AudioLmOPD (9 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_lm_grpo_trainer_new(
            SynopRlAudioLmGrpoConfigNative* config,
            SynopRlAudioLmVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlAudioLmRolloutFn rolloutFn,
            SynopRlAudioLmRewardFn rewardFn,
            SynopRlAudioLmVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_audio_lm_grpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_lm_grpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_lm_dpo_trainer_new(
            SynopRlAudioLmDpoConfigNative* config,
            SynopRlAudioLmVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlAudioLmVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_audio_lm_dpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_lm_dpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* chosenTextIdsFlat,
            nuint* chosenTextLens,
            uint* chosenCbTokensFlat,
            nuint* chosenAudioFrames,
            uint* rejectedTextIdsFlat,
            nuint* rejectedTextLens,
            uint* rejectedCbTokensFlat,
            nuint* rejectedAudioFrames,
            nuint pairCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_lm_opd_trainer_new(
            SynopRlAudioLmOpdConfigNative* config,
            SynopRlAudioLmVecFn studentLogProbsFn,
            SynopRlApplyStepFn studentApplyStepFn,
            SynopRlAudioLmRolloutFn rolloutFn,
            SynopRlAudioLmVecFn teacherLogProbsFn,
            SynopRlAudioLmVecFn? acousticRefLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_audio_lm_opd_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_lm_opd_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        // ============================================================================
        // 5. Distillation Trainers (2): DMD / DMD2 & sCM (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dmd_trainer_new(
            SynopRlDmdConfigNative* config,
            SynopRlGeneratorFn generatorFn,
            SynopRlGeneratorApplyStepFn generatorApplyStepFn,
            SynopRlGeneratorFn realScoreFn,
            SynopRlGeneratorFn fakeScoreFn,
            SynopRlScoreCriticUpdateFn updateFakeScoreFn,
            SynopRlGanLogitFn? ganLogitFn,
            SynopRlGanUpdateFn? updateGanFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_dmd_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dmd_trainer_step(
            IntPtr handle,
            float* noisesFlat,
            float* diffNoisesFlat,
            nuint* latentLens,
            float* condsFlat,
            nuint* condLens,
            float* timesteps,
            float* realSamplesFlat,
            float* odeAnchorsFlat,
            nuint batchSize,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_scm_trainer_new(
            SynopRlScmConfigNative* config,
            SynopRlGeneratorFn generatorFn,
            SynopRlGeneratorApplyStepFn generatorApplyStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_scm_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_scm_trainer_step(
            IntPtr handle,
            float* cleanSamplesFlat,
            float* noisesFlat,
            nuint* latentLens,
            float* condsFlat,
            nuint* condLens,
            float* tHighs,
            float* tLows,
            nuint batchSize,
            SynopRlStepSummaryNative* outSummary
        );
    }
}
