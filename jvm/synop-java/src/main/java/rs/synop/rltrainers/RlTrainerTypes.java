package rs.synop.rltrainers;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeRlTrainers;

/**
 * Self-contained POD configs, batch inputs, callback payloads, and functional interfaces for all
 * 14 promoted live RL trainers in {@code synop_c_rl_trainers.h}.
 */
public final class RlTrainerTypes {
    private RlTrainerTypes() {}

    // =========================================================================
    // 15 POD Struct Mirrors (15 / 15)
    // =========================================================================

    public record WorldModelUpdateStats(
            double dynamicsKl,
            double reconLoss,
            double rewardLoss,
            double continueLoss,
            double gradNorm
    ) {
        void writeTo(MemorySegment seg) {
            NativeRlTrainers.VH_WM_DYNAMICS_KL.set(seg, 0L, dynamicsKl);
            NativeRlTrainers.VH_WM_RECON_LOSS.set(seg, 0L, reconLoss);
            NativeRlTrainers.VH_WM_REWARD_LOSS.set(seg, 0L, rewardLoss);
            NativeRlTrainers.VH_WM_CONTINUE_LOSS.set(seg, 0L, continueLoss);
            NativeRlTrainers.VH_WM_GRAD_NORM.set(seg, 0L, gradNorm);
        }
    }

    public record EnvPpoConfig(
            double learningRate,
            double maxGradNorm,
            double gamma,
            double gaeLambda,
            double clipRange,
            double vfCoef,
            double entropyCoef,
            long seed,
            int numEnvs,
            int obsDim,
            int actionDim,
            int rolloutSteps,
            int ppoEpochs,
            boolean isDiscrete
    ) {
        public static EnvPpoConfig defaults() {
            return new EnvPpoConfig(
                    3e-4, 0.5, 0.99, 0.95, 0.2, 0.5, 0.01,
                    42L, 2, 4, 2, 8, 2, false);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_ENV_PPO_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_ENV_PPO_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_ENV_PPO_GAMMA.set(seg, 0L, gamma);
            NativeRlTrainers.VH_ENV_PPO_GAE_LAMBDA.set(seg, 0L, gaeLambda);
            NativeRlTrainers.VH_ENV_PPO_CLIP_RANGE.set(seg, 0L, clipRange);
            NativeRlTrainers.VH_ENV_PPO_VF_COEF.set(seg, 0L, vfCoef);
            NativeRlTrainers.VH_ENV_PPO_ENTROPY_COEF.set(seg, 0L, entropyCoef);
            NativeRlTrainers.VH_ENV_PPO_SEED.set(seg, 0L, seed);
            NativeRlTrainers.VH_ENV_PPO_NUM_ENVS.set(seg, 0L, numEnvs);
            NativeRlTrainers.VH_ENV_PPO_OBS_DIM.set(seg, 0L, obsDim);
            NativeRlTrainers.VH_ENV_PPO_ACTION_DIM.set(seg, 0L, actionDim);
            NativeRlTrainers.VH_ENV_PPO_ROLLOUT_STEPS.set(seg, 0L, rolloutSteps);
            NativeRlTrainers.VH_ENV_PPO_PPO_EPOCHS.set(seg, 0L, ppoEpochs);
            NativeRlTrainers.VH_ENV_PPO_IS_DISCRETE.set(seg, 0L, (byte) (isDiscrete ? 1 : 0));
        }
    }

    public record SacConfig(
            double learningRate,
            double maxGradNorm,
            double gamma,
            double tau,
            double initialAlpha,
            double targetEntropy,
            double alphaLr,
            double perAlpha,
            double perBeta,
            long seed,
            int obsDim,
            int actionDim,
            int batchSize,
            int learningStarts,
            int replayCapacity,
            boolean autoAlpha,
            boolean usePrioritizedReplay
    ) {
        public static SacConfig defaults() {
            return new SacConfig(
                    3e-4, 1.0, 0.99, 0.005, 0.2, -1.0, 3e-4, 0.6, 0.4,
                    42L, 4, 2, 8, 8, 1024, true, false);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_SAC_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_SAC_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_SAC_GAMMA.set(seg, 0L, gamma);
            NativeRlTrainers.VH_SAC_TAU.set(seg, 0L, tau);
            NativeRlTrainers.VH_SAC_INITIAL_ALPHA.set(seg, 0L, initialAlpha);
            NativeRlTrainers.VH_SAC_TARGET_ENTROPY.set(seg, 0L, targetEntropy);
            NativeRlTrainers.VH_SAC_ALPHA_LR.set(seg, 0L, alphaLr);
            NativeRlTrainers.VH_SAC_PER_ALPHA.set(seg, 0L, perAlpha);
            NativeRlTrainers.VH_SAC_PER_BETA.set(seg, 0L, perBeta);
            NativeRlTrainers.VH_SAC_SEED.set(seg, 0L, seed);
            NativeRlTrainers.VH_SAC_OBS_DIM.set(seg, 0L, obsDim);
            NativeRlTrainers.VH_SAC_ACTION_DIM.set(seg, 0L, actionDim);
            NativeRlTrainers.VH_SAC_BATCH_SIZE.set(seg, 0L, batchSize);
            NativeRlTrainers.VH_SAC_LEARNING_STARTS.set(seg, 0L, learningStarts);
            NativeRlTrainers.VH_SAC_REPLAY_CAPACITY.set(seg, 0L, replayCapacity);
            NativeRlTrainers.VH_SAC_AUTO_ALPHA.set(seg, 0L, (byte) (autoAlpha ? 1 : 0));
            NativeRlTrainers.VH_SAC_USE_PER.set(seg, 0L, (byte) (usePrioritizedReplay ? 1 : 0));
        }
    }

    public record DqnConfig(
            double learningRate,
            double maxGradNorm,
            double gamma,
            double targetTau,
            double huberDelta,
            double epsStart,
            double epsEnd,
            double perAlpha,
            double perBeta,
            long seed,
            int obsDim,
            int numActions,
            int batchSize,
            int learningStarts,
            int targetUpdateEvery,
            int epsDecaySteps,
            int replayCapacity,
            boolean usePrioritizedReplay
    ) {
        public static DqnConfig defaults() {
            return new DqnConfig(
                    1e-3, 1.0, 0.99, 1.0, 1.0, 1.0, 0.05, 0.6, 0.4,
                    42L, 4, 4, 8, 8, 4, 200, 1024, false);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_DQN_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_DQN_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_DQN_GAMMA.set(seg, 0L, gamma);
            NativeRlTrainers.VH_DQN_TARGET_TAU.set(seg, 0L, targetTau);
            NativeRlTrainers.VH_DQN_HUBER_DELTA.set(seg, 0L, huberDelta);
            NativeRlTrainers.VH_DQN_EPS_START.set(seg, 0L, epsStart);
            NativeRlTrainers.VH_DQN_EPS_END.set(seg, 0L, epsEnd);
            NativeRlTrainers.VH_DQN_PER_ALPHA.set(seg, 0L, perAlpha);
            NativeRlTrainers.VH_DQN_PER_BETA.set(seg, 0L, perBeta);
            NativeRlTrainers.VH_DQN_SEED.set(seg, 0L, seed);
            NativeRlTrainers.VH_DQN_OBS_DIM.set(seg, 0L, obsDim);
            NativeRlTrainers.VH_DQN_NUM_ACTIONS.set(seg, 0L, numActions);
            NativeRlTrainers.VH_DQN_BATCH_SIZE.set(seg, 0L, batchSize);
            NativeRlTrainers.VH_DQN_LEARNING_STARTS.set(seg, 0L, learningStarts);
            NativeRlTrainers.VH_DQN_TARGET_UPDATE_EVERY.set(seg, 0L, targetUpdateEvery);
            NativeRlTrainers.VH_DQN_EPS_DECAY_STEPS.set(seg, 0L, epsDecaySteps);
            NativeRlTrainers.VH_DQN_REPLAY_CAPACITY.set(seg, 0L, replayCapacity);
            NativeRlTrainers.VH_DQN_USE_PER.set(seg, 0L, (byte) (usePrioritizedReplay ? 1 : 0));
        }
    }

    public record DreamerConfig(
            double learningRate,
            double maxGradNorm,
            double worldModelLr,
            double gamma,
            double gaeLambda,
            double perAlpha,
            double perBeta,
            long seed,
            int obsDim,
            int actionDim,
            int latentDim,
            int batchSize,
            int learningStarts,
            int imaginationHorizon,
            int replayCapacity,
            boolean usePrioritizedReplay
    ) {
        public static DreamerConfig defaults() {
            return new DreamerConfig(
                    3e-4, 1.0, 3e-4, 0.99, 0.95, 0.6, 0.4,
                    42L, 4, 2, 8, 4, 4, 4, 1024, false);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_DREAMER_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_DREAMER_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_DREAMER_WORLD_MODEL_LR.set(seg, 0L, worldModelLr);
            NativeRlTrainers.VH_DREAMER_GAMMA.set(seg, 0L, gamma);
            NativeRlTrainers.VH_DREAMER_GAE_LAMBDA.set(seg, 0L, gaeLambda);
            NativeRlTrainers.VH_DREAMER_PER_ALPHA.set(seg, 0L, perAlpha);
            NativeRlTrainers.VH_DREAMER_PER_BETA.set(seg, 0L, perBeta);
            NativeRlTrainers.VH_DREAMER_SEED.set(seg, 0L, seed);
            NativeRlTrainers.VH_DREAMER_OBS_DIM.set(seg, 0L, obsDim);
            NativeRlTrainers.VH_DREAMER_ACTION_DIM.set(seg, 0L, actionDim);
            NativeRlTrainers.VH_DREAMER_LATENT_DIM.set(seg, 0L, latentDim);
            NativeRlTrainers.VH_DREAMER_BATCH_SIZE.set(seg, 0L, batchSize);
            NativeRlTrainers.VH_DREAMER_LEARNING_STARTS.set(seg, 0L, learningStarts);
            NativeRlTrainers.VH_DREAMER_IMAGINATION_HORIZON.set(seg, 0L, imaginationHorizon);
            NativeRlTrainers.VH_DREAMER_REPLAY_CAPACITY.set(seg, 0L, replayCapacity);
            NativeRlTrainers.VH_DREAMER_USE_PER.set(seg, 0L, (byte) (usePrioritizedReplay ? 1 : 0));
        }
    }

    public record FlowGrpoConfig(
            double learningRate,
            double maxGradNorm,
            double clipLow,
            double clipHigh,
            double klBeta,
            float videoEarlyStepBoost,
            int groupSize,
            int ppoEpochs,
            int klKind,
            int advantageKind,
            int maxSteps,
            int maxSampleLen,
            int weightSyncEvery,
            boolean useCachedRef
    ) {
        public static FlowGrpoConfig defaults() {
            return new FlowGrpoConfig(
                    1e-4, 1.0, 0.1, 0.1, 0.02, 1.0f,
                    2, 1, NativeRlTrainers.KL_K3, NativeRlTrainers.GRPO_ADV_STANDARD,
                    32, 256, 0, true);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_FLOW_GRPO_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_FLOW_GRPO_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_FLOW_GRPO_CLIP_LOW.set(seg, 0L, clipLow);
            NativeRlTrainers.VH_FLOW_GRPO_CLIP_HIGH.set(seg, 0L, clipHigh);
            NativeRlTrainers.VH_FLOW_GRPO_KL_BETA.set(seg, 0L, klBeta);
            NativeRlTrainers.VH_FLOW_GRPO_VIDEO_EARLY_STEP_BOOST.set(seg, 0L, videoEarlyStepBoost);
            NativeRlTrainers.VH_FLOW_GRPO_GROUP_SIZE.set(seg, 0L, groupSize);
            NativeRlTrainers.VH_FLOW_GRPO_PPO_EPOCHS.set(seg, 0L, ppoEpochs);
            NativeRlTrainers.VH_FLOW_GRPO_KL_KIND.set(seg, 0L, klKind);
            NativeRlTrainers.VH_FLOW_GRPO_ADVANTAGE_KIND.set(seg, 0L, advantageKind);
            NativeRlTrainers.VH_FLOW_GRPO_MAX_STEPS.set(seg, 0L, maxSteps);
            NativeRlTrainers.VH_FLOW_GRPO_MAX_SAMPLE_LEN.set(seg, 0L, maxSampleLen);
            NativeRlTrainers.VH_FLOW_GRPO_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRlTrainers.VH_FLOW_GRPO_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
        }
    }

    public record DiffusionDpoConfig(
            double learningRate,
            double maxGradNorm,
            double beta
    ) {
        public static DiffusionDpoConfig defaults() {
            return new DiffusionDpoConfig(1e-4, 1.0, 100.0);
        }

        void writeTo(MemorySegment seg) {
            NativeRlTrainers.VH_DIFF_DPO_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_DIFF_DPO_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_DIFF_DPO_BETA.set(seg, 0L, beta);
        }
    }

    public record ReflConfig(
            double learningRate,
            double maxGradNorm,
            double rewardScale,
            double anchorWeight,
            int truncBackpropSteps
    ) {
        public static ReflConfig defaults() {
            return new ReflConfig(1e-4, 1.0, 1.0, 0.1, 1);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_REFL_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_REFL_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_REFL_REWARD_SCALE.set(seg, 0L, rewardScale);
            NativeRlTrainers.VH_REFL_ANCHOR_WEIGHT.set(seg, 0L, anchorWeight);
            NativeRlTrainers.VH_REFL_TRUNC_BACKPROP_STEPS.set(seg, 0L, truncBackpropSteps);
        }
    }

    public record VideoGrpoConfig(
            double learningRate,
            double maxGradNorm,
            double clipLow,
            double clipHigh,
            double klBeta,
            double temporalSmoothnessPenalty,
            double flickerPenalty,
            float earlyChunkWeight,
            int groupSize,
            int ppoEpochs,
            int klKind,
            int advantageKind,
            int maxChunks,
            int maxFrames,
            int frameLatentDim,
            int weightSyncEvery,
            boolean useCachedRef
    ) {
        public static VideoGrpoConfig defaults() {
            return new VideoGrpoConfig(
                    1e-4, 1.0, 0.1, 0.1, 0.02, 0.1, 0.2, 1.25f,
                    2, 1, NativeRlTrainers.KL_K3, NativeRlTrainers.GRPO_ADV_STANDARD,
                    16, 32, 8, 0, true);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_VIDEO_GRPO_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_VIDEO_GRPO_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_VIDEO_GRPO_CLIP_LOW.set(seg, 0L, clipLow);
            NativeRlTrainers.VH_VIDEO_GRPO_CLIP_HIGH.set(seg, 0L, clipHigh);
            NativeRlTrainers.VH_VIDEO_GRPO_KL_BETA.set(seg, 0L, klBeta);
            NativeRlTrainers.VH_VIDEO_GRPO_TEMPORAL_SMOOTHNESS_PENALTY.set(seg, 0L, temporalSmoothnessPenalty);
            NativeRlTrainers.VH_VIDEO_GRPO_FLICKER_PENALTY.set(seg, 0L, flickerPenalty);
            NativeRlTrainers.VH_VIDEO_GRPO_EARLY_CHUNK_WEIGHT.set(seg, 0L, earlyChunkWeight);
            NativeRlTrainers.VH_VIDEO_GRPO_GROUP_SIZE.set(seg, 0L, groupSize);
            NativeRlTrainers.VH_VIDEO_GRPO_PPO_EPOCHS.set(seg, 0L, ppoEpochs);
            NativeRlTrainers.VH_VIDEO_GRPO_KL_KIND.set(seg, 0L, klKind);
            NativeRlTrainers.VH_VIDEO_GRPO_ADVANTAGE_KIND.set(seg, 0L, advantageKind);
            NativeRlTrainers.VH_VIDEO_GRPO_MAX_CHUNKS.set(seg, 0L, maxChunks);
            NativeRlTrainers.VH_VIDEO_GRPO_MAX_FRAMES.set(seg, 0L, maxFrames);
            NativeRlTrainers.VH_VIDEO_GRPO_FRAME_LATENT_DIM.set(seg, 0L, frameLatentDim);
            NativeRlTrainers.VH_VIDEO_GRPO_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRlTrainers.VH_VIDEO_GRPO_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
        }
    }

    public record SelfForcingConfig(
            double learningRate,
            double maxGradNorm,
            double fakeScoreLr,
            double boundaryContinuityWeight,
            int fakeScoreStepsPerGenStep,
            int gradHorizonChunks,
            int weightSyncEvery,
            boolean normalizeDmdGrad
    ) {
        public static SelfForcingConfig defaults() {
            return new SelfForcingConfig(1e-4, 1.0, 2e-4, 0.1, 2, 0, 0, true);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_SF_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_SF_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_SF_FAKE_SCORE_LR.set(seg, 0L, fakeScoreLr);
            NativeRlTrainers.VH_SF_BOUNDARY_CONTINUITY_WEIGHT.set(seg, 0L, boundaryContinuityWeight);
            NativeRlTrainers.VH_SF_FAKE_SCORE_STEPS.set(seg, 0L, fakeScoreStepsPerGenStep);
            NativeRlTrainers.VH_SF_GRAD_HORIZON_CHUNKS.set(seg, 0L, gradHorizonChunks);
            NativeRlTrainers.VH_SF_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRlTrainers.VH_SF_NORMALIZE_DMD_GRAD.set(seg, 0L, (byte) (normalizeDmdGrad ? 1 : 0));
        }
    }

    public record AudioLmGrpoConfig(
            double learningRate,
            double maxGradNorm,
            double clipLow,
            double clipHigh,
            double klBeta,
            double textWeight,
            double alignmentPenaltyWeight,
            double minFramesPerTok,
            double maxFramesPerTok,
            double[] codebookWeights,
            int numCodebooks,
            int groupSize,
            int ppoEpochs,
            int klKind,
            int advantageKind,
            int maxTextLen,
            int maxAudioFrames,
            int weightSyncEvery,
            boolean useCachedRef
    ) {
        public AudioLmGrpoConfig {
            codebookWeights = normalizeCodebookWeights(codebookWeights);
        }

        @Override
        public double[] codebookWeights() {
            return codebookWeights.clone();
        }

        public static AudioLmGrpoConfig defaults() {
            return new AudioLmGrpoConfig(
                    1e-4, 1.0, 0.2, 0.2, 0.04, 1.0, 0.05, 1.0, 8.0,
                    new double[] {1.0, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0},
                    2, 2, 1, NativeRlTrainers.KL_K3, NativeRlTrainers.GRPO_ADV_STANDARD,
                    64, 64, 0, true);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_AUDIO_GRPO_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_AUDIO_GRPO_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_AUDIO_GRPO_CLIP_LOW.set(seg, 0L, clipLow);
            NativeRlTrainers.VH_AUDIO_GRPO_CLIP_HIGH.set(seg, 0L, clipHigh);
            NativeRlTrainers.VH_AUDIO_GRPO_KL_BETA.set(seg, 0L, klBeta);
            NativeRlTrainers.VH_AUDIO_GRPO_TEXT_WEIGHT.set(seg, 0L, textWeight);
            NativeRlTrainers.VH_AUDIO_GRPO_ALIGNMENT_PENALTY_WEIGHT.set(seg, 0L, alignmentPenaltyWeight);
            NativeRlTrainers.VH_AUDIO_GRPO_MIN_FRAMES_PER_TOK.set(seg, 0L, minFramesPerTok);
            NativeRlTrainers.VH_AUDIO_GRPO_MAX_FRAMES_PER_TOK.set(seg, 0L, maxFramesPerTok);
            for (int i = 0; i < NativeRlTrainers.MAX_AUDIO_CODEBOOKS; i++) {
                seg.set(
                        ValueLayout.JAVA_DOUBLE,
                        NativeRlTrainers.OFF_AUDIO_GRPO_CODEBOOK_WEIGHTS + (long) i * Double.BYTES,
                        codebookWeights[i]);
            }
            NativeRlTrainers.VH_AUDIO_GRPO_NUM_CODEBOOKS.set(seg, 0L, numCodebooks);
            NativeRlTrainers.VH_AUDIO_GRPO_GROUP_SIZE.set(seg, 0L, groupSize);
            NativeRlTrainers.VH_AUDIO_GRPO_PPO_EPOCHS.set(seg, 0L, ppoEpochs);
            NativeRlTrainers.VH_AUDIO_GRPO_KL_KIND.set(seg, 0L, klKind);
            NativeRlTrainers.VH_AUDIO_GRPO_ADVANTAGE_KIND.set(seg, 0L, advantageKind);
            NativeRlTrainers.VH_AUDIO_GRPO_MAX_TEXT_LEN.set(seg, 0L, maxTextLen);
            NativeRlTrainers.VH_AUDIO_GRPO_MAX_AUDIO_FRAMES.set(seg, 0L, maxAudioFrames);
            NativeRlTrainers.VH_AUDIO_GRPO_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRlTrainers.VH_AUDIO_GRPO_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
        }
    }

    public record AudioLmDpoConfig(
            double learningRate,
            double maxGradNorm,
            double beta,
            double labelSmoothing,
            double simpoGamma,
            double textWeight,
            double[] codebookWeights,
            int dpoKind,
            int numCodebooks,
            boolean lengthNormalize,
            boolean useCachedRef
    ) {
        public AudioLmDpoConfig {
            codebookWeights = normalizeCodebookWeights(codebookWeights);
        }

        @Override
        public double[] codebookWeights() {
            return codebookWeights.clone();
        }

        public static AudioLmDpoConfig defaults() {
            return new AudioLmDpoConfig(
                    1e-4, 1.0, 0.1, 0.0, 0.5, 1.0,
                    new double[] {1.0, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0},
                    NativeRlTrainers.DPO_SIGMOID, 2, true, false);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_AUDIO_DPO_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_AUDIO_DPO_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_AUDIO_DPO_BETA.set(seg, 0L, beta);
            NativeRlTrainers.VH_AUDIO_DPO_LABEL_SMOOTHING.set(seg, 0L, labelSmoothing);
            NativeRlTrainers.VH_AUDIO_DPO_SIMPO_GAMMA.set(seg, 0L, simpoGamma);
            NativeRlTrainers.VH_AUDIO_DPO_TEXT_WEIGHT.set(seg, 0L, textWeight);
            for (int i = 0; i < NativeRlTrainers.MAX_AUDIO_CODEBOOKS; i++) {
                seg.set(
                        ValueLayout.JAVA_DOUBLE,
                        NativeRlTrainers.OFF_AUDIO_DPO_CODEBOOK_WEIGHTS + (long) i * Double.BYTES,
                        codebookWeights[i]);
            }
            NativeRlTrainers.VH_AUDIO_DPO_DPO_KIND.set(seg, 0L, dpoKind);
            NativeRlTrainers.VH_AUDIO_DPO_NUM_CODEBOOKS.set(seg, 0L, numCodebooks);
            NativeRlTrainers.VH_AUDIO_DPO_LENGTH_NORMALIZE.set(seg, 0L, (byte) (lengthNormalize ? 1 : 0));
            NativeRlTrainers.VH_AUDIO_DPO_USE_CACHED_REF.set(seg, 0L, (byte) (useCachedRef ? 1 : 0));
        }
    }

    public record AudioLmOpdConfig(
            double learningRate,
            double maxGradNorm,
            double textWeight,
            double acousticAnchorWeight,
            double jsdBeta,
            double skewAlpha,
            double[] codebookWeights,
            int mode,
            int opdKind,
            int numCodebooks,
            int groupSize,
            int maxTextLen,
            int maxAudioFrames,
            int weightSyncEvery
    ) {
        public AudioLmOpdConfig {
            codebookWeights = normalizeCodebookWeights(codebookWeights);
        }

        @Override
        public double[] codebookWeights() {
            return codebookWeights.clone();
        }

        public static AudioLmOpdConfig defaults() {
            return new AudioLmOpdConfig(
                    1e-4, 1.0, 1.0, 0.2, 0.5, 0.1,
                    new double[] {1.0, 0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0},
                    NativeRlTrainers.AUDIO_OPD_SPEECH_TO_SPEECH,
                    NativeRlTrainers.OPD_REVERSE_KL,
                    2, 2, 64, 64, 0);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_AUDIO_OPD_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_AUDIO_OPD_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_AUDIO_OPD_TEXT_WEIGHT.set(seg, 0L, textWeight);
            NativeRlTrainers.VH_AUDIO_OPD_ACOUSTIC_ANCHOR_WEIGHT.set(seg, 0L, acousticAnchorWeight);
            NativeRlTrainers.VH_AUDIO_OPD_JSD_BETA.set(seg, 0L, jsdBeta);
            NativeRlTrainers.VH_AUDIO_OPD_SKEW_ALPHA.set(seg, 0L, skewAlpha);
            for (int i = 0; i < NativeRlTrainers.MAX_AUDIO_CODEBOOKS; i++) {
                seg.set(
                        ValueLayout.JAVA_DOUBLE,
                        NativeRlTrainers.OFF_AUDIO_OPD_CODEBOOK_WEIGHTS + (long) i * Double.BYTES,
                        codebookWeights[i]);
            }
            NativeRlTrainers.VH_AUDIO_OPD_MODE.set(seg, 0L, mode);
            NativeRlTrainers.VH_AUDIO_OPD_OPD_KIND.set(seg, 0L, opdKind);
            NativeRlTrainers.VH_AUDIO_OPD_NUM_CODEBOOKS.set(seg, 0L, numCodebooks);
            NativeRlTrainers.VH_AUDIO_OPD_GROUP_SIZE.set(seg, 0L, groupSize);
            NativeRlTrainers.VH_AUDIO_OPD_MAX_TEXT_LEN.set(seg, 0L, maxTextLen);
            NativeRlTrainers.VH_AUDIO_OPD_MAX_AUDIO_FRAMES.set(seg, 0L, maxAudioFrames);
            NativeRlTrainers.VH_AUDIO_OPD_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
        }
    }

    public record DmdConfig(
            double learningRate,
            double maxGradNorm,
            double fakeScoreLr,
            double ganWeight,
            double regressionAnchorWeight,
            int fakeScoreStepsPerGenStep,
            int weightSyncEvery,
            boolean normalizeDmdGrad
    ) {
        public static DmdConfig defaults() {
            return new DmdConfig(1e-4, 1.0, 2e-4, 0.0, 0.0, 2, 0, true);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_DMD_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_DMD_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_DMD_FAKE_SCORE_LR.set(seg, 0L, fakeScoreLr);
            NativeRlTrainers.VH_DMD_GAN_WEIGHT.set(seg, 0L, ganWeight);
            NativeRlTrainers.VH_DMD_REGRESSION_ANCHOR_WEIGHT.set(seg, 0L, regressionAnchorWeight);
            NativeRlTrainers.VH_DMD_FAKE_SCORE_STEPS.set(seg, 0L, fakeScoreStepsPerGenStep);
            NativeRlTrainers.VH_DMD_WEIGHT_SYNC_EVERY.set(seg, 0L, weightSyncEvery);
            NativeRlTrainers.VH_DMD_NORMALIZE_DMD_GRAD.set(seg, 0L, (byte) (normalizeDmdGrad ? 1 : 0));
        }
    }

    public record ScmConfig(
            double learningRate,
            double maxGradNorm,
            double huberC,
            int tangentWarmupSteps
    ) {
        public static ScmConfig defaults() {
            return new ScmConfig(1e-4, 1.0, 0.05, 10);
        }

        void writeTo(MemorySegment seg) {
            seg.fill((byte) 0);
            NativeRlTrainers.VH_SCM_LEARNING_RATE.set(seg, 0L, learningRate);
            NativeRlTrainers.VH_SCM_MAX_GRAD_NORM.set(seg, 0L, maxGradNorm);
            NativeRlTrainers.VH_SCM_HUBER_C.set(seg, 0L, huberC);
            NativeRlTrainers.VH_SCM_TANGENT_WARMUP_STEPS.set(seg, 0L, tangentWarmupSteps);
        }
    }

    private static double[] normalizeCodebookWeights(double[] weights) {
        double[] out = new double[NativeRlTrainers.MAX_AUDIO_CODEBOOKS];
        if (weights != null) {
            System.arraycopy(weights, 0, out, 0, Math.min(weights.length, out.length));
        }
        return out;
    }

    // =========================================================================
    // Callback Input / Output Value Types
    // =========================================================================

    public record EnvStepResult(float[] obs, float reward, boolean terminated, boolean truncated) {}

    public record ApplyStepInput(
            float[] gradsFlat,
            long[] sampleGradLens,
            double learningRate,
            Double maxGradNorm,
            long currentWeightGeneration
    ) {}

    public record ApplyStepResult(double gradNorm, long weightGeneration) {}

    public record ControlActResult(float[] action, float logProb, float value) {}

    public record ControlEvalResult(float logProb, float value, float entropy) {}

    public record ControlUpdateInput(
            float[] obsFlat,
            int obsDim,
            float[] actionsFlat,
            int actionStride,
            float[] logProbGrads,
            float[] returns,
            int count,
            double vfCoef,
            double learningRate,
            Double maxGradNorm,
            long currentWeightGeneration
    ) {}

    public record SacSampleResult(float[] action, float logProb) {}

    public record SacQPair(float q1, float q2) {}

    public record SacCriticsUpdateInput(
            float[] obsFlat,
            int obsDim,
            float[] actionsFlat,
            int actionDim,
            float[] targets,
            float[] isWeights,
            int count,
            double learningRate,
            long currentWeightGeneration
    ) {}

    public record SacActorUpdateInput(
            float[] obsFlat,
            int obsDim,
            int count,
            double alpha,
            double learningRate,
            long currentWeightGeneration
    ) {}

    public record DqnUpdateInput(
            float[] obsFlat,
            int obsDim,
            int[] actions,
            float[] targets,
            float[] isWeights,
            int count,
            double huberDelta,
            double learningRate,
            long currentWeightGeneration
    ) {}

    public record WorldUpdateInput(
            float[] obsFlat,
            int obsDim,
            float[] actionsFlat,
            int actionDim,
            float[] rewards,
            float[] nextObsFlat,
            byte[] terminated,
            int count,
            double learningRate
    ) {}

    public record WorldImagineOutput(
            float[] latentsFlat,
            float[] actionsFlat,
            float[] rewardsFlat,
            float[] continuesFlat,
            float[] valuesFlat,
            float[] logProbsFlat
    ) {}

    public record WorldUpdateAcInput(
            float[] latentsFlat,
            float[] lambdaReturnsFlat,
            float[] advantagesFlat,
            int batchSize,
            int horizon,
            int latentDim,
            double learningRate,
            long currentWeightGeneration
    ) {}

    public record WorldUpdateAcResult(
            double actorLoss,
            double criticLoss,
            double gradNorm,
            long weightGeneration
    ) {}

    public record DenoisingSampleView(
            long sampleId,
            long groupId,
            float[] timesteps,
            float[] stepLogProbs,
            float[] finalSample,
            float[] promptEmbedding
    ) {}

    public record DenoisingRolloutOutput(
            long[] latentShape,
            float[] timesteps,
            float[] stepLogProbs,
            float[] stepRefLogProbs,
            float[] finalSample
    ) {}

    public record DiffRewardResult(float reward, float[] grad) {}

    public record VideoSampleView(
            long sampleId,
            long groupId,
            float[] chunkLogProbs,
            float[] frameLatentsFlat,
            int numFrames,
            int frameLatentDim,
            float[] conditioning
    ) {}

    public record VideoRolloutOutput(
            long[] latentShape,
            float[] chunkLogProbs,
            float[] chunkRefLogProbs,
            float[] frameLatentsFlat,
            int numFrames,
            float fps
    ) {}

    public record AudioLmSampleView(
            long sampleId,
            long groupId,
            int[] textIds,
            int[] codebookTokensFlat,
            int numCodebooks,
            int audioFrames
    ) {}

    public record AudioLmRolloutOutput(
            int[] textIds,
            float[] textOldLogProbs,
            float[] textRefLogProbs,
            int[][] codebookTokens,
            float[][] codebookOldLogProbs,
            float[][] codebookRefLogProbs,
            int sampleRateHz,
            float frameRateHz
    ) {}

    public record GeneratorApplyStepInput(
            float[] noiseFlat,
            long[] noiseLens,
            float[] condsFlat,
            long[] condLens,
            float[] timesteps,
            float[] outputGradsFlat,
            long[] gradLens,
            int batchSize,
            double learningRate,
            Double maxGradNorm,
            long currentWeightGeneration
    ) {}

    public record ScoreCriticUpdateInput(
            float[] noisyFlat,
            long[] noisyLens,
            float[] condsFlat,
            long[] condLens,
            float[] timesteps,
            float[] targetsFlat,
            int batchSize,
            double learningRate
    ) {}

    public record GanUpdateInput(
            float[] realNoisyFlat,
            float[] fakeNoisyFlat,
            long[] latentLens,
            float[] condsFlat,
            long[] condLens,
            float[] timesteps,
            int batchSize,
            double learningRate
    ) {}

    // =========================================================================
    // Trainer Step Batch Inputs
    // =========================================================================

    public record ConditioningPrompt(long promptId, float[] conditioning) {}

    public record RolloutPrompt(long promptId, int[] tokenIds) {}

    public record DiffusionDpoPairInput(
            long promptId,
            float[] chosenPred,
            float[] chosenTarget,
            float[] chosenRef,
            float[] rejectedPred,
            float[] rejectedTarget,
            float[] rejectedRef
    ) {}

    public record ReflTrajectoryInput(
            float[] pred,
            float[] refPred,
            float[] finalSample,
            float[] promptEmbedding
    ) {}

    public record SelfForcingVideoItemInput(
            float[][] chunkNoises,
            float[][] chunkDiffNoises,
            float[] chunkTimesteps,
            float[] promptConditioning
    ) {}

    public record AudioLmDpoPairInput(
            long promptId,
            int[] chosenTextIds,
            int[] chosenCodebookTokensFlat,
            int chosenAudioFrames,
            int[] rejectedTextIds,
            int[] rejectedCodebookTokensFlat,
            int rejectedAudioFrames
    ) {}

    public record DmdBatchItemInput(
            float[] noise,
            float[] diffNoise,
            float[] conditioning,
            float timestep,
            float[] realSample,
            float[] odeAnchor
    ) {}

    public record ScmBatchItemInput(
            float[] cleanSample,
            float[] noise,
            float[] conditioning,
            float tHigh,
            float tLow
    ) {}

    // =========================================================================
    // Functional Callback Interfaces (Matching All 29 + 3 C99 Callbacks)
    // =========================================================================

    @FunctionalInterface
    public interface EnvResetCallback {
        float[] reset(int envIdx, Long seed, int obsDim);
    }

    @FunctionalInterface
    public interface EnvStepCallback {
        EnvStepResult step(int envIdx, float[] action, int obsDim);
    }

    @FunctionalInterface
    public interface ApplyStepCallback {
        ApplyStepResult apply(ApplyStepInput input);
    }

    @FunctionalInterface
    public interface ControlActCallback {
        ControlActResult act(float[] obs, int actionDim);
    }

    @FunctionalInterface
    public interface ControlValueCallback {
        float value(float[] obs);
    }

    @FunctionalInterface
    public interface ControlEvalCallback {
        ControlEvalResult eval(float[] obs, float[] action);
    }

    @FunctionalInterface
    public interface ControlUpdateCallback {
        ApplyStepResult update(ControlUpdateInput input);
    }

    @FunctionalInterface
    public interface SacSampleCallback {
        SacSampleResult sample(float[] obs, boolean deterministic, int actionDim);
    }

    @FunctionalInterface
    public interface SacEvalQCallback {
        SacQPair evalQ(float[] obs, float[] action);
    }

    @FunctionalInterface
    public interface SacUpdateCriticsCallback {
        ApplyStepResult updateCritics(SacCriticsUpdateInput input);
    }

    @FunctionalInterface
    public interface SacUpdateActorCallback {
        ApplyStepResult updateActor(SacActorUpdateInput input);
    }

    @FunctionalInterface
    public interface SoftTargetUpdateCallback {
        void updateTarget(double tau);
    }

    @FunctionalInterface
    public interface DqnQValuesCallback {
        float[] qValues(float[] obs, int numActions);
    }

    @FunctionalInterface
    public interface DqnUpdateCallback {
        ApplyStepResult updateQ(DqnUpdateInput input);
    }

    @FunctionalInterface
    public interface WorldUpdateCallback {
        WorldModelUpdateStats updateWorldModel(WorldUpdateInput input);
    }

    @FunctionalInterface
    public interface WorldImagineCallback {
        WorldImagineOutput imagine(
                float[] startObsFlat,
                int batchSize,
                int obsDim,
                int horizon,
                int latentDim,
                int actionDim);
    }

    @FunctionalInterface
    public interface WorldUpdateAcCallback {
        WorldUpdateAcResult updateActorCritic(WorldUpdateAcInput input);
    }

    @FunctionalInterface
    public interface DenoisingVecCallback {
        float[] eval(DenoisingSampleView sample, int outLen);
    }

    @FunctionalInterface
    public interface DenoisingRolloutCallback {
        DenoisingRolloutOutput rollout(long promptId, float[] conditioning, int groupMemberIdx);
    }

    @FunctionalInterface
    public interface DenoisingRewardCallback {
        float score(long sampleId, long groupId, float[] finalSample, float[] promptEmbedding);
    }

    @FunctionalInterface
    public interface DiffRewardCallback {
        DiffRewardResult evaluate(float[] pred, float[] finalSample, float[] promptEmbedding);
    }

    @FunctionalInterface
    public interface VideoRolloutCallback {
        VideoRolloutOutput rollout(
                long promptId,
                float[] conditioning,
                int groupMemberIdx,
                int frameLatentDim);
    }

    @FunctionalInterface
    public interface VideoVecCallback {
        float[] eval(VideoSampleView sample, int outLen);
    }

    @FunctionalInterface
    public interface VideoRewardCallback {
        float score(
                long sampleId,
                long groupId,
                float[] frameLatentsFlat,
                int numFrames,
                int frameLatentDim,
                float[] conditioning,
                float fps);
    }

    @FunctionalInterface
    public interface AudioLmRolloutCallback {
        AudioLmRolloutOutput rollout(
                long promptId,
                int[] promptTokens,
                int groupMemberIdx,
                int numCodebooks);
    }

    @FunctionalInterface
    public interface AudioLmVecCallback {
        float[] eval(AudioLmSampleView sample, int outLen);
    }

    @FunctionalInterface
    public interface AudioLmRewardCallback {
        float score(AudioLmSampleView sample, int sampleRateHz, float frameRateHz);
    }

    @FunctionalInterface
    public interface GeneratorCallback {
        float[] generate(float[] input, float[] conditioning, float timestep, int outLen);
    }

    @FunctionalInterface
    public interface GeneratorApplyStepCallback {
        ApplyStepResult apply(GeneratorApplyStepInput input);
    }

    @FunctionalInterface
    public interface ScoreCriticUpdateCallback {
        double update(ScoreCriticUpdateInput input);
    }

    @FunctionalInterface
    public interface GanLogitCallback {
        float logit(float[] noisyX, float[] conditioning, float timestep);
    }

    @FunctionalInterface
    public interface GanUpdateCallback {
        double update(GanUpdateInput input);
    }
}
