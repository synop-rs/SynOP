package rs.synop.rl;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import rs.synop.nativeabi.NativeRl;
import rs.synop.rl.RlEnums.GrpoAdvantageKind;
import rs.synop.rl.RlEnums.KlEstimator;
import rs.synop.rl.RlEnums.OpdDivergenceKind;
import rs.synop.rl.RlEnums.PreferenceAlgorithm;

/**
 * Immutable POD records, output containers, trainer configs, and batch inputs for {@code rs.synop.rl}.
 */
public final class RlStructs {
    private RlStructs() {}

    // =========================================================================
    // Loss / Output Summaries (mirroring C99 PODs in synop_c_rl.h)
    // =========================================================================

    public record PolicyLossSummary(
            double totalLoss,
            double policyLoss,
            double klLoss,
            double entropyBonus,
            double clipFraction,
            double approxKl
    ) {
        public static PolicyLossSummary fromNative(MemorySegment seg) {
            return new PolicyLossSummary(
                    (double) NativeRl.VH_POL_TOTAL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_POL_POLICY_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_POL_KL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_POL_ENTROPY_BONUS.get(seg, 0L),
                    (double) NativeRl.VH_POL_CLIP_FRACTION.get(seg, 0L),
                    (double) NativeRl.VH_POL_APPROX_KL.get(seg, 0L));
        }
    }

    public record PolicyLossResult(PolicyLossSummary summary, float[] grads) {}

    /** Matches {@code SynopRlCalibratedLossResult} (80 bytes). */
    public record CalibratedLossResult(
            double totalLoss,
            double scoringLoss,
            double nll,
            double brier,
            double spherical,
            double marginLoss,
            double klAnchor,
            double confidence,
            long predictedClass,
            boolean isCorrect
    ) {
        public static CalibratedLossResult fromNative(MemorySegment seg) {
            return new CalibratedLossResult(
                    (double) NativeRl.VH_CAL_TOTAL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_CAL_SCORING_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_CAL_NLL.get(seg, 0L),
                    (double) NativeRl.VH_CAL_BRIER.get(seg, 0L),
                    (double) NativeRl.VH_CAL_SPHERICAL.get(seg, 0L),
                    (double) NativeRl.VH_CAL_MARGIN_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_CAL_KL_ANCHOR.get(seg, 0L),
                    (double) NativeRl.VH_CAL_CONFIDENCE.get(seg, 0L),
                    (long) NativeRl.VH_CAL_PREDICTED_CLASS.get(seg, 0L),
                    ((byte) NativeRl.VH_CAL_IS_CORRECT.get(seg, 0L)) != 0);
        }
    }

    /** Result from {@code synop_rl_calibrated_decision_loss}. */
    public record CalibratedDecisionLossOutput(
            CalibratedLossResult result,
            double[] probabilities,
            double[] dLogits
    ) {}

    /** Matches {@code SynopDepthDistillationResult} (56 bytes). */
    public record DepthDistillationResult(
            double klLoss,
            double ceLoss,
            double anchorKlLoss,
            double totalLoss,
            double selfSpecAcceptProb,
            int studentDepth,
            int teacherDepth,
            boolean teacherStudentTop1Match
    ) {
        public static DepthDistillationResult fromNative(MemorySegment seg) {
            return new DepthDistillationResult(
                    (double) NativeRl.VH_DD_KL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_DD_CE_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_DD_ANCHOR_KL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_DD_TOTAL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_DD_SELF_SPEC_ACCEPT_PROB.get(seg, 0L),
                    (int) NativeRl.VH_DD_STUDENT_DEPTH.get(seg, 0L),
                    (int) NativeRl.VH_DD_TEACHER_DEPTH.get(seg, 0L),
                    ((byte) NativeRl.VH_DD_TEACHER_STUDENT_TOP1_MATCH.get(seg, 0L)) != 0);
        }
    }

    /** Result from {@code synop_distill_depth_step}. */
    public record DepthDistillationOutput(
            DepthDistillationResult result,
            double[] dStudentLogits
    ) {}

    /** Matches {@code SynopMeanFlowResult} (64 bytes, align 8). */
    public record MeanFlowResult(
            double r,
            double t,
            double intervalSpan,
            double adaptiveWeight,
            double mseLoss,
            double loss,
            double effectivePotentialLoss,
            double oneStepNfeResidual
    ) {
        public static MeanFlowResult fromNative(MemorySegment seg) {
            return new MeanFlowResult(
                    (double) NativeRl.VH_MF_R.get(seg, 0L),
                    (double) NativeRl.VH_MF_T.get(seg, 0L),
                    (double) NativeRl.VH_MF_INTERVAL_SPAN.get(seg, 0L),
                    (double) NativeRl.VH_MF_ADAPTIVE_WEIGHT.get(seg, 0L),
                    (double) NativeRl.VH_MF_MSE_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_MF_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_MF_EFFECTIVE_POTENTIAL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_MF_ONE_STEP_NFE_RESIDUAL.get(seg, 0L));
        }
    }

    /** Result from {@code synop_mean_flow_step}. */
    public record MeanFlowStepOutput(
            MeanFlowResult result,
            double[] uTarget,
            double[] dUPred
    ) {}

    /** Matches {@code SynopShortcutScfmResult} (48 bytes, align 8). */
    public record ShortcutScfmResult(
            double t,
            double stepSizeD,
            double scLoss,
            double fmLoss,
            double cumulativeLoss,
            double totalLoss
    ) {
        public static ShortcutScfmResult fromNative(MemorySegment seg) {
            return new ShortcutScfmResult(
                    (double) NativeRl.VH_SCFM_T.get(seg, 0L),
                    (double) NativeRl.VH_SCFM_STEP_SIZE_D.get(seg, 0L),
                    (double) NativeRl.VH_SCFM_SC_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_SCFM_FM_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_SCFM_CUMULATIVE_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_SCFM_TOTAL_LOSS.get(seg, 0L));
        }
    }

    /** Result from {@code synop_shortcut_scfm_step}. */
    public record ShortcutScfmStepOutput(
            ShortcutScfmResult result,
            double[] sTarget,
            double[] dS2d,
            double[] dSBase
    ) {}

    /** Matches {@code SynopGrpoGuardConfig} (40 bytes, align 8). */
    public record GrpoGuardConfig(
            double targetStd,
            double varianceEps,
            double epsLow,
            double epsHigh,
            boolean centerLogRatios,
            boolean alwaysNormalize
    ) {
        public static GrpoGuardConfig defaults() {
            return new GrpoGuardConfig(0.2, 1e-8, 0.2, 0.28, false, false);
        }

        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.GRPO_GUARD_CONFIG_LAYOUT);
            seg.fill((byte) 0);
            NativeRl.VH_GG_CFG_TARGET_STD.set(seg, 0L, targetStd);
            NativeRl.VH_GG_CFG_VARIANCE_EPS.set(seg, 0L, varianceEps);
            NativeRl.VH_GG_CFG_EPS_LOW.set(seg, 0L, epsLow);
            NativeRl.VH_GG_CFG_EPS_HIGH.set(seg, 0L, epsHigh);
            NativeRl.VH_GG_CFG_CENTER_LOG_RATIOS.set(seg, 0L, (byte) (centerLogRatios ? 1 : 0));
            NativeRl.VH_GG_CFG_ALWAYS_NORMALIZE.set(seg, 0L, (byte) (alwaysNormalize ? 1 : 0));
            return seg;
        }
    }

    /** Matches {@code SynopGrpoGuardResult} (32 bytes, align 8). */
    public record GrpoGuardResult(
            double rawMean,
            double rawStd,
            double normalizationScale,
            double clipFraction
    ) {
        public static GrpoGuardResult fromNative(MemorySegment seg) {
            return new GrpoGuardResult(
                    (double) NativeRl.VH_GG_RAW_MEAN.get(seg, 0L),
                    (double) NativeRl.VH_GG_RAW_STD.get(seg, 0L),
                    (double) NativeRl.VH_GG_NORMALIZATION_SCALE.get(seg, 0L),
                    (double) NativeRl.VH_GG_CLIP_FRACTION.get(seg, 0L));
        }
    }

    /** Result from {@code synop_grpo_guard_regulated_ratio}. */
    public record GrpoGuardOutput(
            GrpoGuardResult result,
            double[] normalizedLogRatios,
            double[] unclippedRatios,
            double[] regulatedRatios
    ) {}

    /** Matches {@code SynopReinFlowConfig} (56 bytes, align 8). */
    public record ReinFlowConfig(
            double clipLow,
            double clipHigh,
            double entropyCoef,
            double klBeta,
            double minLogSigma,
            double maxLogSigma,
            KlEstimator klKind,
            boolean useDrGrpo
    ) {
        public static ReinFlowConfig defaults() {
            return new ReinFlowConfig(0.2, 0.2, 0.01, 0.02, -10.0, 2.0, KlEstimator.K3, false);
        }

        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.REINFLOW_CONFIG_LAYOUT);
            seg.fill((byte) 0);
            NativeRl.VH_RF_CFG_CLIP_LOW.set(seg, 0L, clipLow);
            NativeRl.VH_RF_CFG_CLIP_HIGH.set(seg, 0L, clipHigh);
            NativeRl.VH_RF_CFG_ENTROPY_COEF.set(seg, 0L, entropyCoef);
            NativeRl.VH_RF_CFG_KL_BETA.set(seg, 0L, klBeta);
            NativeRl.VH_RF_CFG_MIN_LOG_SIGMA.set(seg, 0L, minLogSigma);
            NativeRl.VH_RF_CFG_MAX_LOG_SIGMA.set(seg, 0L, maxLogSigma);
            NativeRl.VH_RF_CFG_KL_KIND.set(
                    seg, 0L, klKind == null ? KlEstimator.K3.code() : klKind.code());
            NativeRl.VH_RF_CFG_USE_DR_GRPO.set(seg, 0L, (byte) (useDrGrpo ? 1 : 0));
            return seg;
        }
    }

    /** Matches {@code SynopReinFlowResult} (64 bytes, align 8). */
    public record ReinFlowResult(
            double totalLogProb,
            double importanceRatio,
            double policyLoss,
            double entropy,
            double klLoss,
            double approxKl,
            double totalLoss,
            boolean clipped
    ) {
        public static ReinFlowResult fromNative(MemorySegment seg) {
            return new ReinFlowResult(
                    (double) NativeRl.VH_RF_TOTAL_LOG_PROB.get(seg, 0L),
                    (double) NativeRl.VH_RF_IMPORTANCE_RATIO.get(seg, 0L),
                    (double) NativeRl.VH_RF_POLICY_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_RF_ENTROPY.get(seg, 0L),
                    (double) NativeRl.VH_RF_KL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_RF_APPROX_KL.get(seg, 0L),
                    (double) NativeRl.VH_RF_TOTAL_LOSS.get(seg, 0L),
                    ((byte) NativeRl.VH_RF_CLIPPED.get(seg, 0L)) != 0);
        }
    }

    /** Result from {@code synop_reinflow_step_loss}. */
    public record ReinFlowStepOutput(
            ReinFlowResult result,
            double[] perStepLogProbs,
            double[] dMuFlat,
            double[] dLogSigmaFlat
    ) {}

    /** Matches {@code SynopFqlConfig} (40 bytes, align 8). */
    public record FqlConfig(
            double gamma,
            double alphaDistill,
            double bcWeight,
            double criticWeight,
            double actorWeight
    ) {
        public static FqlConfig defaults() {
            return new FqlConfig(0.99, 10.0, 1.0, 1.0, 1.0);
        }

        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.FQL_CONFIG_LAYOUT);
            NativeRl.VH_FQL_CFG_GAMMA.set(seg, 0L, gamma);
            NativeRl.VH_FQL_CFG_ALPHA_DISTILL.set(seg, 0L, alphaDistill);
            NativeRl.VH_FQL_CFG_BC_WEIGHT.set(seg, 0L, bcWeight);
            NativeRl.VH_FQL_CFG_CRITIC_WEIGHT.set(seg, 0L, criticWeight);
            NativeRl.VH_FQL_CFG_ACTOR_WEIGHT.set(seg, 0L, actorWeight);
            return seg;
        }
    }

    /** Matches {@code SynopFqlResult} (64 bytes, align 8). */
    public record FqlResult(
            double bcLoss,
            double tdTarget,
            double tdError,
            double criticLoss,
            double distillMse,
            double actorLoss,
            double totalLoss,
            double dQPred
    ) {
        public static FqlResult fromNative(MemorySegment seg) {
            return new FqlResult(
                    (double) NativeRl.VH_FQL_BC_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_FQL_TD_TARGET.get(seg, 0L),
                    (double) NativeRl.VH_FQL_TD_ERROR.get(seg, 0L),
                    (double) NativeRl.VH_FQL_CRITIC_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_FQL_DISTILL_MSE.get(seg, 0L),
                    (double) NativeRl.VH_FQL_ACTOR_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_FQL_TOTAL_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_FQL_D_Q_PRED.get(seg, 0L));
        }
    }

    /** Result from {@code synop_fql_step}. */
    public record FqlStepOutput(
            FqlResult result,
            double[] dVPred,
            double[] dA1Step
    ) {}

    public record PreferenceLossSummary(
            double loss,
            double chosenRewardMean,
            double rejectedRewardMean,
            double marginMean,
            double accuracy
    ) {
        public static PreferenceLossSummary fromNative(MemorySegment seg) {
            return new PreferenceLossSummary(
                    (double) NativeRl.VH_PREF_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_PREF_CHOSEN_REWARD_MEAN.get(seg, 0L),
                    (double) NativeRl.VH_PREF_REJECTED_REWARD_MEAN.get(seg, 0L),
                    (double) NativeRl.VH_PREF_MARGIN_MEAN.get(seg, 0L),
                    (double) NativeRl.VH_PREF_ACCURACY.get(seg, 0L));
        }
    }

    public record PreferenceLossResult(
            PreferenceLossSummary summary,
            float[] chosenGrads,
            float[] rejectedGrads
    ) {}

    public record OpdLossSummary(double loss, double meanLogRatio) {
        public static OpdLossSummary fromNative(MemorySegment seg) {
            return new OpdLossSummary(
                    (double) NativeRl.VH_OPD_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_OPD_MEAN_LOG_RATIO.get(seg, 0L));
        }
    }

    public record OpdLossResult(OpdLossSummary summary, float[] grads) {}

    public record DiffusionDpoSummary(double loss, double implicitMargin) {
        public static DiffusionDpoSummary fromNative(MemorySegment seg) {
            return new DiffusionDpoSummary(
                    (double) NativeRl.VH_DIFF_DPO_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_DIFF_DPO_IMPLICIT_MARGIN.get(seg, 0L));
        }
    }

    public record DiffusionDpoResult(
            DiffusionDpoSummary summary,
            float[] winnerGrads,
            float[] loserGrads
    ) {}

    public record SacAlphaSummary(double loss, double gradLogAlpha) {
        public static SacAlphaSummary fromNative(MemorySegment seg) {
            return new SacAlphaSummary(
                    (double) NativeRl.VH_SAC_ALPHA_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_SAC_ALPHA_GRAD_LOG_ALPHA.get(seg, 0L));
        }
    }

    public record AlignmentSpan(
            long textStart,
            long textEnd,
            long audioFrameStart,
            long audioFrameEnd
    ) {
        public void writeTo(MemorySegment seg, long byteOffset) {
            NativeRl.VH_SPAN_TEXT_START.set(seg, byteOffset, textStart);
            NativeRl.VH_SPAN_TEXT_END.set(seg, byteOffset, textEnd);
            NativeRl.VH_SPAN_AUDIO_FRAME_START.set(seg, byteOffset, audioFrameStart);
            NativeRl.VH_SPAN_AUDIO_FRAME_END.set(seg, byteOffset, audioFrameEnd);
        }
    }

    public record ReplayTransitionInfo(
            long index,
            float weight,
            float reward,
            float logProb,
            float value,
            int obsLen,
            int actionLen,
            int nextObsLen,
            boolean terminated,
            boolean truncated,
            boolean done
    ) {
        public static ReplayTransitionInfo fromNative(MemorySegment seg) {
            return new ReplayTransitionInfo(
                    (long) NativeRl.VH_REPLAY_INDEX.get(seg, 0L),
                    (float) NativeRl.VH_REPLAY_WEIGHT.get(seg, 0L),
                    (float) NativeRl.VH_REPLAY_REWARD.get(seg, 0L),
                    (float) NativeRl.VH_REPLAY_LOG_PROB.get(seg, 0L),
                    (float) NativeRl.VH_REPLAY_VALUE.get(seg, 0L),
                    (int) NativeRl.VH_REPLAY_OBS_LEN.get(seg, 0L),
                    (int) NativeRl.VH_REPLAY_ACTION_LEN.get(seg, 0L),
                    (int) NativeRl.VH_REPLAY_NEXT_OBS_LEN.get(seg, 0L),
                    ((byte) NativeRl.VH_REPLAY_TERMINATED.get(seg, 0L)) != 0,
                    ((byte) NativeRl.VH_REPLAY_TRUNCATED.get(seg, 0L)) != 0,
                    ((byte) NativeRl.VH_REPLAY_DONE.get(seg, 0L)) != 0);
        }
    }

    public record RlCatalog(
            int rlPubUseSymbolCount,
            int lossKernelCount,
            int advantageEstimatorCount,
            int trainerFamilyCount,
            int replayBufferCount,
            int adapterCount,
            int klEstimatorCount,
            int opdDivergenceCount
    ) {
        public static RlCatalog fromNative(MemorySegment seg) {
            return new RlCatalog(
                    (int) NativeRl.VH_CAT_PUB_USE_SYMBOL_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_LOSS_KERNEL_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_ADVANTAGE_ESTIMATOR_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_TRAINER_FAMILY_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_REPLAY_BUFFER_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_ADAPTER_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_KL_ESTIMATOR_COUNT.get(seg, 0L),
                    (int) NativeRl.VH_CAT_OPD_DIVERGENCE_COUNT.get(seg, 0L));
        }
    }

    public record WeightSyncReceipt(long generation, long syncedTensors, String backendTag) {
        public static WeightSyncReceipt fromNative(MemorySegment seg) {
            long gen = (long) NativeRl.VH_WS_GENERATION.get(seg, 0L);
            long synced = (long) NativeRl.VH_WS_SYNCED_TENSORS.get(seg, 0L);
            String tag = readFixedCString(
                    seg, NativeRl.OFF_WS_BACKEND_TAG, NativeRl.LEN_WS_BACKEND_TAG);
            return new WeightSyncReceipt(gen, synced, tag);
        }
    }

    public record EnvStepInfo(
            float reward,
            int obsLen,
            boolean terminated,
            boolean truncated,
            boolean done,
            boolean episodeDone
    ) {
        public static EnvStepInfo fromNative(MemorySegment seg, long byteOffset) {
            return new EnvStepInfo(
                    (float) NativeRl.VH_ENV_REWARD.get(seg, byteOffset),
                    (int) NativeRl.VH_ENV_OBS_LEN.get(seg, byteOffset),
                    ((byte) NativeRl.VH_ENV_TERMINATED.get(seg, byteOffset)) != 0,
                    ((byte) NativeRl.VH_ENV_TRUNCATED.get(seg, byteOffset)) != 0,
                    ((byte) NativeRl.VH_ENV_DONE.get(seg, byteOffset)) != 0,
                    ((byte) NativeRl.VH_ENV_EPISODE_DONE.get(seg, byteOffset)) != 0);
        }
    }

    public record VecEnvStepResult(float[] obsFlat, EnvStepInfo[] steps) {}

    public record RlStepSummary(
            long step,
            double loss,
            double gradNorm,
            long weightGeneration,
            double[] auxMetrics
    ) {
        public static RlStepSummary fromNative(MemorySegment seg) {
            double[] aux = new double[4];
            MemorySegment.copy(
                    seg, ValueLayout.JAVA_DOUBLE, NativeRl.OFF_SUM_AUX_METRICS, aux, 0, 4);
            return new RlStepSummary(
                    (long) NativeRl.VH_SUM_STEP.get(seg, 0L),
                    (double) NativeRl.VH_SUM_LOSS.get(seg, 0L),
                    (double) NativeRl.VH_SUM_GRAD_NORM.get(seg, 0L),
                    (long) NativeRl.VH_SUM_WEIGHT_GENERATION.get(seg, 0L),
                    aux);
        }
    }

    public record LossAndGrads(double loss, float[] grads) {}

    public record LossAndTdErrors(double loss, float[] tdErrors) {}

    public record GaeResult(float[] advantages, float[] returns) {}

    // =========================================================================
    // Trainer Configs (6 PODs mirroring SynopRl*Config)
    // =========================================================================

    public record GrpoConfig(
            double learningRate,
            double maxGradNorm,
            double clipLow,
            double clipHigh,
            double klBeta,
            int groupSize,
            int ppoEpochs,
            KlEstimator klKind,
            GrpoAdvantageKind advantageKind,
            int maxResponseLen,
            int weightSyncEvery,
            boolean useCachedRef
    ) {
        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.RL_GRPO_CONFIG_LAYOUT);
            NativeRl.VH_GRPO_CFG_LR.set(seg, 0L, learningRate);
            NativeRl.VH_GRPO_CFG_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRl.VH_GRPO_CFG_CLIP_LOW.set(seg, 0L, clipLow);
            NativeRl.VH_GRPO_CFG_CLIP_HIGH.set(seg, 0L, clipHigh);
            NativeRl.VH_GRPO_CFG_KL_BETA.set(seg, 0L, klBeta);
            NativeRl.VH_GRPO_CFG_GROUP_SIZE.set(seg, 0L, groupSize);
            NativeRl.VH_GRPO_CFG_PPO_EPOCHS.set(seg, 0L, ppoEpochs);
            NativeRl.VH_GRPO_CFG_KL_KIND.set(seg, 0L, klKind.code());
            NativeRl.VH_GRPO_CFG_ADVANTAGE_KIND.set(seg, 0L, advantageKind.code());
            NativeRl.VH_GRPO_CFG_MAX_RESPONSE_LEN.set(seg, 0L, maxResponseLen);
            NativeRl.VH_GRPO_CFG_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRl.VH_GRPO_CFG_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
            return seg;
        }
    }

    public record PpoConfig(
            double learningRate,
            double maxGradNorm,
            double gamma,
            double gaeLambda,
            double clipRange,
            double vfCoef,
            double entropyCoef,
            double klCoef,
            int ppoEpochs,
            KlEstimator klKind,
            int maxResponseLen,
            int weightSyncEvery,
            boolean useCachedRef
    ) {
        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.RL_PPO_CONFIG_LAYOUT);
            NativeRl.VH_PPO_CFG_LR.set(seg, 0L, learningRate);
            NativeRl.VH_PPO_CFG_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRl.VH_PPO_CFG_GAMMA.set(seg, 0L, gamma);
            NativeRl.VH_PPO_CFG_GAE_LAMBDA.set(seg, 0L, gaeLambda);
            NativeRl.VH_PPO_CFG_CLIP_RANGE.set(seg, 0L, clipRange);
            NativeRl.VH_PPO_CFG_VF_COEF.set(seg, 0L, vfCoef);
            NativeRl.VH_PPO_CFG_ENTROPY_COEF.set(seg, 0L, entropyCoef);
            NativeRl.VH_PPO_CFG_KL_COEF.set(seg, 0L, klCoef);
            NativeRl.VH_PPO_CFG_PPO_EPOCHS.set(seg, 0L, ppoEpochs);
            NativeRl.VH_PPO_CFG_KL_KIND.set(seg, 0L, klKind.code());
            NativeRl.VH_PPO_CFG_MAX_RESPONSE_LEN.set(seg, 0L, maxResponseLen);
            NativeRl.VH_PPO_CFG_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRl.VH_PPO_CFG_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
            return seg;
        }
    }

    public record DpoConfig(
            double learningRate,
            double maxGradNorm,
            double beta,
            double labelSmoothing,
            double simpoGamma,
            double orpoLambda,
            double ktoDesirableWeight,
            double ktoUndesirableWeight,
            PreferenceAlgorithm algorithm,
            boolean lengthNormalize,
            boolean useCachedRef
    ) {
        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.RL_DPO_CONFIG_LAYOUT);
            NativeRl.VH_DPO_CFG_LR.set(seg, 0L, learningRate);
            NativeRl.VH_DPO_CFG_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRl.VH_DPO_CFG_BETA.set(seg, 0L, beta);
            NativeRl.VH_DPO_CFG_LABEL_SMOOTHING.set(seg, 0L, labelSmoothing);
            NativeRl.VH_DPO_CFG_SIMPO_GAMMA.set(seg, 0L, simpoGamma);
            NativeRl.VH_DPO_CFG_ORPO_LAMBDA.set(seg, 0L, orpoLambda);
            NativeRl.VH_DPO_CFG_KTO_DESIRABLE_W.set(seg, 0L, ktoDesirableWeight);
            NativeRl.VH_DPO_CFG_KTO_UNDESIRABLE_W.set(seg, 0L, ktoUndesirableWeight);
            NativeRl.VH_DPO_CFG_ALGORITHM.set(seg, 0L, algorithm.code());
            NativeRl.VH_DPO_CFG_LENGTH_NORMALIZE.set(seg, 0L, (byte) (lengthNormalize ? 1 : 0));
            NativeRl.VH_DPO_CFG_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
            return seg;
        }
    }

    public record SftConfig(
            double learningRate,
            double maxGradNorm,
            boolean completionOnly
    ) {
        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.RL_SFT_CONFIG_LAYOUT);
            NativeRl.VH_SFT_CFG_LR.set(seg, 0L, learningRate);
            NativeRl.VH_SFT_CFG_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRl.VH_SFT_CFG_COMPLETION_ONLY.set(seg, 0L, (byte) (completionOnly ? 1 : 0));
            return seg;
        }
    }

    public record OpdConfig(
            double learningRate,
            double maxGradNorm,
            double distillWeight,
            double rlWeight,
            double clipRange,
            double jsdBeta,
            double skewAlpha,
            int groupSize,
            OpdDivergenceKind opdKind,
            int maxResponseLen,
            int weightSyncEvery
    ) {
        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.RL_OPD_CONFIG_LAYOUT);
            NativeRl.VH_OPD_CFG_LR.set(seg, 0L, learningRate);
            NativeRl.VH_OPD_CFG_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRl.VH_OPD_CFG_DISTILL_WEIGHT.set(seg, 0L, distillWeight);
            NativeRl.VH_OPD_CFG_RL_WEIGHT.set(seg, 0L, rlWeight);
            NativeRl.VH_OPD_CFG_CLIP_RANGE.set(seg, 0L, clipRange);
            NativeRl.VH_OPD_CFG_JSD_BETA.set(seg, 0L, jsdBeta);
            NativeRl.VH_OPD_CFG_SKEW_ALPHA.set(seg, 0L, skewAlpha);
            NativeRl.VH_OPD_CFG_GROUP_SIZE.set(seg, 0L, groupSize);
            NativeRl.VH_OPD_CFG_OPD_KIND.set(seg, 0L, opdKind.code());
            NativeRl.VH_OPD_CFG_MAX_RESPONSE_LEN.set(seg, 0L, maxResponseLen);
            NativeRl.VH_OPD_CFG_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            return seg;
        }
    }

    public record RewardConfig(double learningRate, double maxGradNorm, double margin) {
        public MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeRl.RL_REWARD_CONFIG_LAYOUT);
            NativeRl.VH_REW_CFG_LR.set(seg, 0L, learningRate);
            NativeRl.VH_REW_CFG_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRl.VH_REW_CFG_MARGIN.set(seg, 0L, margin);
            return seg;
        }
    }

    // =========================================================================
    // Batch Inputs for Trainers & Adapters
    // =========================================================================

    public record RolloutPrompt(long promptId, int[] tokenIds) {}

    public record PreferencePair(
            long promptId,
            int[] promptTokens,
            int[] chosenIds,
            float[] chosenRefLogProbs,
            int[] rejectedIds,
            float[] rejectedRefLogProbs
    ) {}

    public record KtoSample(
            long promptId,
            int[] promptTokens,
            int[] responseIds,
            float[] refLogProbs,
            boolean desirable
    ) {}

    public record SftSample(int[] inputIds, int[] targetIds, byte[] lossMask) {}

    public record TokenRolloutInput(
            long sampleId,
            long groupId,
            int[] promptIds,
            int[] responseIds,
            float[] oldLogProbs
    ) {}

    // =========================================================================
    // Internal Fixed C String Helper
    // =========================================================================

    static String readFixedCString(MemorySegment seg, long offset, long maxLen) {
        int len = 0;
        while (len < maxLen) {
            byte b = seg.get(ValueLayout.JAVA_BYTE, offset + len);
            if (b == 0) {
                break;
            }
            len++;
        }
        if (len == 0) {
            return "";
        }
        byte[] bytes = new byte[len];
        MemorySegment.copy(seg, ValueLayout.JAVA_BYTE, offset, bytes, 0, len);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
