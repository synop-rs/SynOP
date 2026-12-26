using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 6: `synop::rl` Reverse P/Invoke Callback Delegates (Unity IL2CPP AOT-Safe)
    // ============================================================================

    /// <summary>C99 callback `SynopRlDropFn` for single-cleanup ownership drop of `user_data`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate void SynopRlDropFn(IntPtr userData);

    /// <summary>C99 callback `SynopRlRewardSampleFn` scoring one token rollout sample.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlRewardSampleFn(
        ulong sampleId,
        ulong groupId,
        uint* promptIds,
        nuint promptLen,
        uint* responseIds,
        nuint responseLen,
        float* oldLogProbs,
        nuint oldLogProbsLen,
        IntPtr userData,
        float* outScore
    );

    /// <summary>C99 callback `SynopRlSampleVecFn` evaluating per-token log-probs or values for a sample.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlSampleVecFn(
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
        nuint outLen
    );

    /// <summary>C99 callback `SynopRlApplyStepFn` applying flat sample gradients to a policy/model.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlApplyStepFn(
        float* gradsFlat,
        nuint* sampleGradLens,
        nuint numSamples,
        double learningRate,
        [MarshalAs(UnmanagedType.I1)] bool hasMaxGradNorm,
        double maxGradNorm,
        IntPtr userData,
        double* outGradNorm,
        ulong* inoutWeightGeneration
    );

    /// <summary>C99 callback `SynopRlRolloutSampleFn` sampling one response for `(prompt, group_member_idx)`.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlRolloutSampleFn(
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
        byte* outHasValues
    );

    /// <summary>C99 callback `SynopRlEnvResetFn` resetting one vectorized environment instance.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlEnvResetFn(
        nuint envIdx,
        [MarshalAs(UnmanagedType.I1)] bool hasSeed,
        ulong seed,
        IntPtr userData,
        float* outObs,
        nuint obsDim
    );

    /// <summary>C99 callback `SynopRlEnvStepFn` stepping one vectorized environment instance.</summary>
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public unsafe delegate uint SynopRlEnvStepFn(
        nuint envIdx,
        float* action,
        nuint actionDim,
        IntPtr userData,
        float* outObs,
        nuint obsDim,
        float* outReward,
        byte* outTerminated,
        byte* outTruncated
    );

    // ============================================================================
    // Layer 6: `synop::rl` POD Structs (17 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 48-byte C99 POD matching SynopRlPolicyLossSummary (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlPolicyLossSummaryNative
    {
        public double TotalLoss;
        public double PolicyLoss;
        public double KlLoss;
        public double EntropyBonus;
        public double ClipFraction;
        public double ApproxKl;
    }

    /// <summary>Exact 40-byte C99 POD matching SynopRlPreferenceLossSummary (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlPreferenceLossSummaryNative
    {
        public double Loss;
        public double ChosenRewardMean;
        public double RejectedRewardMean;
        public double MarginMean;
        public double Accuracy;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopRlOpdLossSummary (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlOpdLossSummaryNative
    {
        public double Loss;
        public double MeanLogRatio;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopRlDiffusionDpoSummary (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlDiffusionDpoSummaryNative
    {
        public double Loss;
        public double ImplicitMargin;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopRlSacAlphaSummary (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlSacAlphaSummaryNative
    {
        public double Loss;
        public double GradLogAlpha;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopRlAlignmentSpan (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlAlignmentSpanNative
    {
        public ulong TextStart;
        public ulong TextEnd;
        public ulong AudioFrameStart;
        public ulong AudioFrameEnd;
    }

    /// <summary>Exact 40-byte C99 POD matching SynopRlReplayTransitionInfo (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlReplayTransitionInfoNative
    {
        public ulong Index;
        public float Weight;
        public float Reward;
        public float LogProb;
        public float Value;
        public uint ObsLen;
        public uint ActionLen;
        public uint NextObsLen;
        public byte Terminated;
        public byte Truncated;
        public byte Done;
        public byte Pad0;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopRlCatalog (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlCatalogNative
    {
        public uint RlPubUseSymbolCount;
        public uint LossKernelCount;
        public uint AdvantageEstimatorCount;
        public uint TrainerFamilyCount;
        public uint ReplayBufferCount;
        public uint AdapterCount;
        public uint KlEstimatorCount;
        public uint OpdDivergenceCount;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopRlWeightSyncReceipt (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlWeightSyncReceiptNative
    {
        public ulong Generation;
        public ulong SyncedTensors;
        public fixed byte BackendTag[32];
    }

    /// <summary>Exact 16-byte C99 POD matching SynopRlEnvStepInfo (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlEnvStepInfoNative
    {
        public float Reward;
        public uint ObsLen;
        public byte Terminated;
        public byte Truncated;
        public byte Done;
        public byte EpisodeDone;
        public fixed byte Pad0[4];
    }

    /// <summary>Exact 64-byte C99 POD matching SynopRlStepSummary (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlStepSummaryNative
    {
        public ulong Step;
        public double Loss;
        public double GradNorm;
        public ulong WeightGeneration;
        public fixed double AuxMetrics[4];
    }

    /// <summary>Exact 72-byte C99 POD matching SynopRlGrpoConfig (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlGrpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double ClipLow;
        public double ClipHigh;
        public double KlBeta;
        public uint GroupSize;
        public uint PpoEpochs;
        public uint KlKind;
        public uint AdvantageKind;
        public uint MaxResponseLen;
        public uint WeightSyncEvery;
        public byte UseCachedRef;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 88-byte C99 POD matching SynopRlPpoConfig (SYNOP_STATIC_ASSERT == 88).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlPpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Gamma;
        public double GaeLambda;
        public double ClipRange;
        public double VfCoef;
        public double EntropyCoef;
        public double KlCoef;
        public uint PpoEpochs;
        public uint KlKind;
        public uint MaxResponseLen;
        public uint WeightSyncEvery;
        public byte UseCachedRef;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 72-byte C99 POD matching SynopRlDpoConfig (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlDpoConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Beta;
        public double LabelSmoothing;
        public double SimpoGamma;
        public double OrpoLambda;
        public double KtoDesirableW;
        public double KtoUndesirableW;
        public uint Algorithm;
        public byte LengthNormalize;
        public byte UseCachedRef;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopRlSftConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlSftConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public byte CompletionOnly;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 72-byte C99 POD matching SynopRlOpdConfig (SYNOP_STATIC_ASSERT == 72).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlOpdConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double DistillWeight;
        public double RlWeight;
        public double ClipRange;
        public double JsdBeta;
        public double SkewAlpha;
        public uint GroupSize;
        public uint OpdKind;
        public uint MaxResponseLen;
        public uint WeightSyncEvery;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopRlRewardConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRlRewardConfigNative
    {
        public double LearningRate;
        public double MaxGradNorm;
        public double Margin;
    }

    /// <summary>Exact 80-byte C99 POD matching SynopRlCalibratedLossResult (SYNOP_STATIC_ASSERT == 80).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopRlCalibratedLossResult
    {
        public double TotalLoss;
        public double ScoringLoss;
        public double Nll;
        public double Brier;
        public double Spherical;
        public double MarginLoss;
        public double KlAnchor;
        public double Confidence;
        public ulong PredictedClass;
        public byte IsCorrect;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 56-byte C99 POD matching SynopDepthDistillationResult (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopDepthDistillationResult
    {
        public double KlLoss;
        public double CeLoss;
        public double AnchorKlLoss;
        public double TotalLoss;
        public double SelfSpecAcceptProb;
        public uint StudentDepth;
        public uint TeacherDepth;
        public byte TeacherStudentTop1Match;
        public fixed byte Pad[7];
    }

    /// <summary>Exact 64-byte C99 POD matching SynopMeanFlowResult (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopMeanFlowResult
    {
        public double R;
        public double T;
        public double IntervalSpan;
        public double AdaptiveWeight;
        public double MseLoss;
        public double Loss;
        public double EffectivePotentialLoss;
        public double OneStepNfeResidual;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopShortcutScfmResult (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopShortcutScfmResult
    {
        public double T;
        public double StepSizeD;
        public double ScLoss;
        public double FmLoss;
        public double CumulativeLoss;
        public double TotalLoss;
    }

    /// <summary>Exact 40-byte C99 POD matching SynopGrpoGuardConfig (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopGrpoGuardConfig
    {
        public double TargetStd;
        public double VarianceEps;
        public double EpsLow;
        public double EpsHigh;
        public byte CenterLogRatios;
        public byte AlwaysNormalize;
        public fixed byte Pad0[6];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopGrpoGuardResult (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopGrpoGuardResult
    {
        public double RawMean;
        public double RawStd;
        public double NormalizationScale;
        public double ClipFraction;
    }

    /// <summary>Exact 56-byte C99 POD matching SynopReinFlowConfig (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopReinFlowConfig
    {
        public double ClipLow;
        public double ClipHigh;
        public double EntropyCoef;
        public double KlBeta;
        public double MinLogSigma;
        public double MaxLogSigma;
        public uint KlKind;
        public byte UseDrGrpo;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 64-byte C99 POD matching SynopReinFlowResult (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopReinFlowResult
    {
        public double TotalLogProb;
        public double ImportanceRatio;
        public double PolicyLoss;
        public double Entropy;
        public double KlLoss;
        public double ApproxKl;
        public double TotalLoss;
        public byte Clipped;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 40-byte C99 POD matching SynopFqlConfig (SYNOP_STATIC_ASSERT == 40).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopFqlConfig
    {
        public double Gamma;
        public double AlphaDistill;
        public double BcWeight;
        public double CriticWeight;
        public double ActorWeight;
    }

    /// <summary>Exact 64-byte C99 POD matching SynopFqlResult (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopFqlResult
    {
        public double BcLoss;
        public double TdTarget;
        public double TdError;
        public double CriticLoss;
        public double DistillMse;
        public double ActorLoss;
        public double TotalLoss;
        public double DQPred;
    }

    /// <summary>
    /// Stage 4 Layer 6 Universal RL P/Invoke declarations over Pure C99 `synop_c_rl.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop_c_rl.h` (113 functions, 19 PODs, 16 opaque handles, 7 callback typedefs)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsRl
    {
        static NativeMethodsRl()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Advantages & Returns (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_advantages(
            ulong* groupIds,
            float* rewards,
            nuint len,
            [MarshalAs(UnmanagedType.I1)] bool scaleByStd,
            double eps,
            float* outAdvantages
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_rloo_advantages(
            ulong* groupIds,
            float* rewards,
            nuint len,
            float* outAdvantages
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_gae_advantages(
            float* rewards,
            float* values,
            byte* dones,
            nuint len,
            float lastValue,
            double gamma,
            double gaeLambda,
            [MarshalAs(UnmanagedType.I1)] bool normalize,
            float* outAdvantages,
            float* outReturns
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_monte_carlo_returns(
            float* rewards,
            byte* dones,
            nuint len,
            double gamma,
            float* outReturns
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_n_step_td_targets(
            float* rewards,
            byte* dones,
            float* bootstrapValues,
            nuint len,
            double gamma,
            nuint nStep,
            float* outTargets
        );

        // ============================================================================
        // 2. Policy / Preference / LLM / SFT / Reward Modeling (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_kl_divergence(
            double logPi,
            double logRef,
            uint klKind,
            double* outKl
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_ppo_clip_loss(
            float* newLogProbs,
            float* oldLogProbs,
            float* advantages,
            nuint len,
            double clipLow,
            double clipHigh,
            double entropyCoef,
            float* refLogProbs,
            double klCoef,
            uint klKind,
            SynopRlPolicyLossSummaryNative* outSummary,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_loss_ex(
            float* newLogProbs,
            float* oldLogProbs,
            float* refLogProbs,
            float* advantages,
            nuint len,
            double clipLow,
            double clipHigh,
            double klBeta,
            uint klKind,
            SynopRlPolicyLossSummaryNative* outSummary,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sft_masked_ce_loss(
            float* tokenLogProbs,
            byte* lossMask,
            nuint len,
            double* outLoss,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dpo_loss(
            float* policyChosenLogp,
            float* policyRejectedLogp,
            float* refChosenLogp,
            float* refRejectedLogp,
            nuint len,
            double beta,
            uint dpoKind,
            double labelSmoothing,
            double simpoGamma,
            SynopRlPreferenceLossSummaryNative* outSummary,
            float* outChosenGrads,
            float* outRejectedGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_kto_loss(
            float* policyLogp,
            float* refLogp,
            byte* desirable,
            nuint len,
            double beta,
            double desirableWeight,
            double undesirableWeight,
            double* outLoss,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_orpo_loss(
            float* chosenAvgLogp,
            float* rejectedAvgLogp,
            nuint len,
            double lam,
            SynopRlPreferenceLossSummaryNative* outSummary,
            float* outChosenGrads,
            float* outRejectedGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_bradley_terry_reward_loss(
            float* chosenScores,
            float* rejectedScores,
            nuint len,
            double margin,
            SynopRlPreferenceLossSummaryNative* outSummary,
            float* outChosenGrads,
            float* outRejectedGrads
        );

        // ============================================================================
        // 3. On-Policy Distillation (OPD / GKD) (2 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_opd_divergence_loss_ex(
            float* studentLogProbs,
            float* teacherLogProbs,
            float* weights,
            nuint len,
            uint opdKind,
            double beta,
            double alpha,
            SynopRlOpdLossSummaryNative* outSummary,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_opd_hybrid_advantage(
            float* studentLogProbs,
            float* teacherLogProbs,
            nuint len,
            float rlAdvantage,
            double rlWeight,
            double opdWeight,
            float* outAdvantages
        );

        // ============================================================================
        // 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM) (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dmd_score_matching_grad(
            float* xFake,
            float* realScorePred,
            float* fakeScorePred,
            nuint len,
            double timestepWeight,
            [MarshalAs(UnmanagedType.I1)] bool normalize,
            double* outLoss,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_fake_score_denoising_loss(
            float* fakeScorePred,
            float* target,
            nuint len,
            double weight,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dmd2_gan_critic_loss(
            float* realLogits,
            float* fakeLogits,
            nuint len,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dmd2_gan_generator_loss(
            float* fakeLogits,
            nuint len,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dmd_regression_anchor_loss(
            float* xFake,
            float* xAnchor,
            nuint len,
            double weight,
            double* outLoss,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_scm_consistency_loss(
            float* predT,
            float* targetTMinusDt,
            nuint len,
            double huberC,
            double weight,
            double* outLoss,
            float* outGrads
        );

        // ============================================================================
        // 5. Image / Video Diffusion & Flow RL + Audio LM RL (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_ddpo_flow_grpo_loss(
            float* newStepLogProbs,
            float* oldStepLogProbs,
            float* refStepLogProbs,
            float* stepWeights,
            nuint len,
            float advantage,
            double clipLow,
            double clipHigh,
            double klBeta,
            uint klKind,
            SynopRlPolicyLossSummaryNative* outSummary,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_diffusion_dpo_loss(
            float* modelPredW,
            float* targetW,
            float* refPredW,
            float* modelPredL,
            float* targetL,
            float* refPredL,
            nuint len,
            double beta,
            SynopRlDiffusionDpoSummaryNative* outSummary,
            float* outWinnerGrads,
            float* outLoserGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_refl_direct_reward_loss(
            float rewardScore,
            double rewardScale,
            float* modelPred,
            float* anchorPred,
            nuint len,
            double anchorWeight,
            double* outLoss,
            float* outGrads
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_video_temporal_consistency_loss(
            float* flatFrameLatents,
            nuint numFrames,
            nuint frameDim,
            double firstOrderWeight,
            double flickerWeight,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_rvq_multi_codebook_grpo_loss(
            float* newTextLp,
            float* oldTextLp,
            float* refTextLp,
            nuint textLen,
            float* newCbFlat,
            float* oldCbFlat,
            float* refCbFlat,
            nuint* cbLens,
            nuint numCodebooks,
            double textWeight,
            double* codebookWeights,
            float advantage,
            double clipLow,
            double clipHigh,
            double klBeta,
            uint klKind,
            SynopRlPolicyLossSummaryNative* outSummary,
            float* outGrads,
            nuint outGradsCap,
            nuint* outGradsLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_audio_text_alignment_loss(
            SynopRlAlignmentSpanNative* spans,
            nuint spanCount,
            double minFramesPerTok,
            double maxFramesPerTok,
            double* outLoss
        );

        // ============================================================================
        // 6. Classic Control / Offline / World Model (DreamerV3) RL (11 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sac_critic_loss(
            float* qPred,
            float* qTarget,
            float* isWeights,
            nuint len,
            double* outLoss,
            float* outTdErrors
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sac_actor_loss(
            float* logProbs,
            float* minQValues,
            nuint len,
            double alpha,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sac_alpha_loss(
            double logAlpha,
            float* logProbs,
            nuint len,
            double targetEntropy,
            SynopRlSacAlphaSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_td3_actor_loss(
            float* q1Values,
            nuint len,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_double_dqn_huber_loss(
            float* qTaken,
            float* targets,
            float* isWeights,
            nuint len,
            double delta,
            double* outLoss,
            float* outTdErrors
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_cql_conservative_penalty(
            float* flatQAllActions,
            nuint numSamples,
            nuint numActions,
            float* qDataset,
            double cqlAlpha,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_iql_expectile_loss(
            float* qValues,
            float* vValues,
            nuint len,
            double tau,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dreamer_lambda_returns(
            float* rewards,
            float* values,
            float* continues,
            nuint len,
            double gamma,
            double gaeLambda,
            float* outReturns
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_world_dynamics_kl_loss(
            float* postLogProbs,
            float* priorLogProbs,
            nuint len,
            double freeBits,
            double* outLoss
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern double synop_rl_symlog(double x);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern double synop_rl_symexp(double x);

        // ============================================================================
        // 7. Replay Buffers & ReplayBatch (20 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_uniform_replay_new(
            nuint capacity,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_uniform_replay_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_uniform_replay_capacity(IntPtr handle, nuint* outCap);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_uniform_replay_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_uniform_replay_push(
            IntPtr handle,
            float* obs,
            nuint obsLen,
            float* action,
            nuint actionLen,
            float reward,
            float* nextObs,
            nuint nextObsLen,
            [MarshalAs(UnmanagedType.I1)] bool terminated,
            [MarshalAs(UnmanagedType.I1)] bool truncated,
            float logProb,
            float value
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_uniform_replay_sample(
            IntPtr handle,
            nuint batchSize,
            IntPtr* outBatch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_new(
            nuint capacity,
            double alpha,
            double beta,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_prioritized_replay_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_capacity(IntPtr handle, nuint* outCap);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_set_beta(IntPtr handle, double beta);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_push(
            IntPtr handle,
            float* obs,
            nuint obsLen,
            float* action,
            nuint actionLen,
            float reward,
            float* nextObs,
            nuint nextObsLen,
            [MarshalAs(UnmanagedType.I1)] bool terminated,
            [MarshalAs(UnmanagedType.I1)] bool truncated,
            float logProb,
            float value
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_sample(
            IntPtr handle,
            nuint batchSize,
            IntPtr* outBatch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_prioritized_replay_update_priorities(
            IntPtr handle,
            ulong* indices,
            float* tdErrors,
            nuint count
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_replay_batch_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_replay_batch_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_replay_batch_item_info(
            IntPtr handle,
            nuint index,
            SynopRlReplayTransitionInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_replay_batch_copy_obs(
            IntPtr handle,
            nuint index,
            float* outBuf,
            nuint cap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_replay_batch_copy_action(
            IntPtr handle,
            nuint index,
            float* outBuf,
            nuint cap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_replay_batch_copy_next_obs(
            IntPtr handle,
            nuint index,
            float* outBuf,
            nuint cap
        );

        // ============================================================================
        // 8. Full 141-Symbol RL Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_catalog(SynopRlCatalogNative* outCatalog);

        // ============================================================================
        // 9. Live Estimators & Adapters (29 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_normalizer_new(
            [MarshalAs(UnmanagedType.I1)] bool scaleByStd,
            double eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_grpo_normalizer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_normalizer_compute(
            IntPtr handle,
            ulong* groupIds,
            float* rewards,
            nuint len,
            float* outAdvantages
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_rloo_estimator_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_rloo_estimator_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_rloo_estimator_compute(
            IntPtr handle,
            ulong* groupIds,
            float* rewards,
            nuint len,
            float* outAdvantages
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_gae_estimator_new(
            double gamma,
            double gaeLambda,
            [MarshalAs(UnmanagedType.I1)] bool normalize,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_gae_estimator_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_gae_estimator_compute(
            IntPtr handle,
            float* rewards,
            float* values,
            byte* dones,
            nuint len,
            float lastValue,
            float* outAdvantages,
            float* outReturns
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_noop_weight_sync_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_noop_weight_sync_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_noop_weight_sync_sync(
            IntPtr handle,
            ulong generation,
            byte** paramNames,
            nuint paramCount,
            SynopRlWeightSyncReceiptNative* outReceipt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_cached_ref_policy_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_cached_ref_policy_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_cached_ref_policy_insert_token_sample(
            IntPtr handle,
            ulong sampleId,
            ulong groupId,
            uint* promptIds,
            nuint promptLen,
            uint* responseIds,
            nuint responseLen,
            float* oldLogProbs,
            float* refLogProbs,
            nuint logProbLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_cached_ref_policy_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_cached_ref_policy_lookup(
            IntPtr handle,
            ulong sampleId,
            float* outLogProbs,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_composite_reward_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_composite_reward_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_composite_reward_len(IntPtr handle, nuint* outLen);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_composite_reward_add_fn(
            IntPtr handle,
            byte* nameCstr,
            float weight,
            SynopRlRewardSampleFn cb,
            IntPtr userData,
            SynopRlDropFn? dropFn
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_composite_reward_score_tokens(
            IntPtr handle,
            ulong* sampleIds,
            ulong* groupIds,
            uint* promptIdsFlat,
            nuint* promptLens,
            uint* responseIdsFlat,
            nuint* responseLens,
            float* oldLogProbsFlat,
            nuint* oldLogProbLens,
            nuint sampleCount,
            float* outScores
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sync_vec_env_new(
            nuint numEnvs,
            nuint obsDim,
            nuint actionDim,
            SynopRlEnvResetFn resetFn,
            SynopRlEnvStepFn stepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_sync_vec_env_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sync_vec_env_num_envs(IntPtr handle, nuint* outNumEnvs);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sync_vec_env_obs_dim(IntPtr handle, nuint* outObsDim);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sync_vec_env_action_dim(IntPtr handle, nuint* outActionDim);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sync_vec_env_reset_all(
            IntPtr handle,
            [MarshalAs(UnmanagedType.I1)] bool hasSeed,
            ulong seed,
            float* outObsFlat,
            nuint outObsLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sync_vec_env_step_all(
            IntPtr handle,
            float* actionsFlat,
            nuint actionsLen,
            float* outObsFlat,
            nuint outObsLen,
            SynopRlEnvStepInfoNative* outSteps,
            nuint stepsLen
        );

        // ============================================================================
        // 10. Live Callback-Bridged RL Trainers (19 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_trainer_new(
            SynopRlGrpoConfigNative* config,
            SynopRlSampleVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlRolloutSampleFn rolloutFn,
            SynopRlRewardSampleFn rewardFn,
            SynopRlSampleVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_grpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_grpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_ppo_trainer_new(
            SynopRlPpoConfigNative* config,
            SynopRlSampleVecFn policyLogProbsFn,
            SynopRlSampleVecFn? policyValuesFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlRolloutSampleFn rolloutFn,
            SynopRlRewardSampleFn rewardFn,
            SynopRlSampleVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_ppo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_ppo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dpo_trainer_new(
            SynopRlDpoConfigNative* config,
            SynopRlSampleVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            SynopRlSampleVecFn? refLogProbsFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_dpo_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dpo_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            uint* chosenIdsFlat,
            float* chosenRefLpsFlat,
            nuint* chosenLens,
            uint* rejectedIdsFlat,
            float* rejectedRefLpsFlat,
            nuint* rejectedLens,
            nuint pairCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_dpo_trainer_kto_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            uint* responseIdsFlat,
            float* refLpsFlat,
            nuint* responseLens,
            byte* desirable,
            nuint sampleCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sft_trainer_new(
            SynopRlSftConfigNative* config,
            SynopRlSampleVecFn policyLogProbsFn,
            SynopRlApplyStepFn policyApplyStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_sft_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_sft_trainer_step(
            IntPtr handle,
            uint* inputIdsFlat,
            nuint* inputLens,
            uint* targetIdsFlat,
            byte* lossMasksFlat,
            nuint* targetLens,
            nuint sampleCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_opd_trainer_new(
            SynopRlOpdConfigNative* config,
            SynopRlSampleVecFn studentLogProbsFn,
            SynopRlApplyStepFn studentApplyStepFn,
            SynopRlRolloutSampleFn rolloutFn,
            SynopRlSampleVecFn teacherLogProbsFn,
            SynopRlRewardSampleFn? rewardFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_opd_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_opd_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            nuint promptCount,
            SynopRlStepSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_reward_trainer_new(
            SynopRlRewardConfigNative* config,
            SynopRlSampleVecFn modelLogProbsFn,
            SynopRlSampleVecFn? modelValuesFn,
            SynopRlApplyStepFn modelApplyStepFn,
            IntPtr userData,
            SynopRlDropFn? dropFn,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_rl_reward_trainer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_reward_trainer_step(
            IntPtr handle,
            ulong* promptIds,
            uint* promptTokensFlat,
            nuint* promptTokenLens,
            uint* chosenIdsFlat,
            nuint* chosenLens,
            uint* rejectedIdsFlat,
            nuint* rejectedLens,
            nuint pairCount,
            SynopRlStepSummaryNative* outSummary
        );

        // ============================================================================
        // 11. RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO) (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_calibrated_decision_loss(
            double* candidateLogits,
            double* refLogits,
            nuint numCandidates,
            nuint targetClass,
            uint ruleTag,
            double klCoef,
            double temperature,
            double* outProbs,
            double* outDLogits,
            SynopRlCalibratedLossResult* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_rlcd_reward(
            double* probs,
            nuint numCandidates,
            nuint targetClass,
            uint ruleTag,
            double* outReward
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_ppo_clip_loss_masked(
            float* newLogp,
            float* oldLogp,
            float* advantages,
            float* mask,
            nuint len,
            double clipEps,
            float* outGradNew,
            SynopRlPolicyLossSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_cispo_loss_masked(
            float* newLogp,
            float* oldLogp,
            float* advantages,
            float* mask,
            nuint len,
            double clipEpsLow,
            double clipEpsHigh,
            float* outGradNew,
            SynopRlPolicyLossSummaryNative* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_rl_gspo_loss_masked(
            float* newLogp,
            float* oldLogp,
            float* advantages,
            float* mask,
            nuint* seqLens,
            nuint numSeqs,
            double clipEps,
            float* outGradNew,
            SynopRlPolicyLossSummaryNative* outSummary
        );

        // ============================================================================
        // 12. Model-Agnostic Elastic Depth Distillation (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_distill_depth_step(
            double* studentLogits,
            double* teacherLogits,
            double* anchorLogitsOrNull,
            nuint vocabSize,
            long targetTokenOrNeg1,
            uint studentDepth,
            uint teacherDepth,
            uint maxLoops,
            double temperature,
            uint modeTag,
            uint divergenceTag,
            double klWeight,
            double ceWeight,
            double anchorKlWeight,
            double* outDStudentLogitsOrNull,
            SynopDepthDistillationResult* outResult
        );

        // ============================================================================
        // 13. Multimodal & Physical AI Distillation / RL Primitives (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_mean_flow_step(
            double* uPred,
            double* vT,
            double* jvpDuDt,
            nuint dim,
            double r,
            double t,
            double adaptiveP,
            double adaptiveC,
            byte hasJvpClipNorm,
            double jvpClipNorm,
            double* outUTargetOrNull,
            double* outDUPredOrNull,
            SynopMeanFlowResult* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_shortcut_scfm_step(
            double* s2d,
            double* s1,
            double* s2,
            nuint dim,
            double t,
            double stepSizeD,
            double* fmSBaseOrNull,
            double* fmVTrueOrNull,
            double* cumulativeTargetOrNull,
            double scWeight,
            double fmWeight,
            double cumulativeWeight,
            double* outSTargetOrNull,
            double* outDS2dOrNull,
            double* outDSBaseOrNull,
            SynopShortcutScfmResult* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_grpo_guard_regulated_ratio(
            double* groupLogRatios,
            nuint groupSize,
            SynopGrpoGuardConfig* configOrNull,
            double* outNormalizedLogRatiosOrNull,
            double* outUnclippedRatiosOrNull,
            double* outRegulatedRatiosOrNull,
            SynopGrpoGuardResult* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_negative_wer_reward(
            byte** referenceWords,
            nuint referenceCount,
            byte** hypothesisWords,
            nuint hypothesisCount,
            double* outReward
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_reinflow_step_loss(
            double* muFlat,
            double* logSigmaFlat,
            double* nextActionsFlat,
            nuint numSteps,
            nuint actionDim,
            double oldLogProb,
            double advantage,
            byte hasRefLogProb,
            double refLogProb,
            SynopReinFlowConfig* configOrNull,
            double* outPerStepLogProbsOrNull,
            double* outDMuFlatOrNull,
            double* outDLogSigmaFlatOrNull,
            SynopReinFlowResult* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_fql_step(
            double* vPred,
            double* a0Noise,
            double* a1Data,
            double* a1Step,
            double* aFlowSg,
            double* dQDa,
            nuint actionDim,
            double qPred,
            double reward,
            byte done,
            double nextTargetQ,
            double q1Step,
            SynopFqlConfig* configOrNull,
            double* outDVPredOrNull,
            double* outDA1StepOrNull,
            SynopFqlResult* outResult
        );
    }
}
