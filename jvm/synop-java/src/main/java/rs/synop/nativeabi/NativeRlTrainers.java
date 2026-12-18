package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact, self-contained Panama FFM struct layouts, callback {@link FunctionDescriptor}s, and
 * downcall {@link MethodHandle} bindings for {@code cpp/include/synop/synop_c_rl_trainers.h}
 * (15 C99 POD structs + local {@code SynopRlStepSummary} 64B, 29 + 4 callback descriptors,
 * 42 C99 functions covering all 14 newly promoted live RL trainers).
 */
public final class NativeRlTrainers {
    private NativeRlTrainers() {}

    // =========================================================================
    // Fixed-Width Tag Constants
    // =========================================================================

    public static final int KL_K1 = 0;
    public static final int KL_K2 = 1;
    public static final int KL_K3 = 2;

    public static final int DPO_SIGMOID = 0;
    public static final int DPO_IPO = 1;
    public static final int DPO_CDPO = 2;
    public static final int DPO_SIMPO = 3;

    public static final int OPD_REVERSE_KL = 0;
    public static final int OPD_FORWARD_KL = 1;
    public static final int OPD_JSD = 2;
    public static final int OPD_SKEW_KL = 3;

    public static final int GRPO_ADV_STANDARD = 0;
    public static final int GRPO_ADV_DR_GRPO = 1;
    public static final int GRPO_ADV_RLOO = 2;

    public static final int AUDIO_OPD_SPEECH_TO_SPEECH = 0;
    public static final int AUDIO_OPD_TEXT_TO_AUDIO = 1;

    public static final int MAX_AUDIO_CODEBOOKS = 8;

    // =========================================================================
    // Local SynopRlStepSummary POD Layout (64 bytes, align 8 — zero cross-dep)
    // =========================================================================

    /** {@code SynopRlStepSummary}: 64 bytes, align 8. */
    public static final StructLayout STEP_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("step"),
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("grad_norm"),
            ValueLayout.JAVA_LONG.withName("weight_generation"),
            MemoryLayout.sequenceLayout(4L, ValueLayout.JAVA_DOUBLE).withName("aux_metrics")
    );

    public static final VarHandle VH_SUMMARY_STEP =
            STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("step"));
    public static final VarHandle VH_SUMMARY_LOSS =
            STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_SUMMARY_GRAD_NORM =
            STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("grad_norm"));
    public static final VarHandle VH_SUMMARY_WEIGHT_GENERATION =
            STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("weight_generation"));
    public static final long OFF_SUMMARY_AUX_METRICS =
            STEP_SUMMARY_LAYOUT.byteOffset(PathElement.groupElement("aux_metrics"));

    // =========================================================================
    // C99 POD Struct Layouts (15 / 15 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** 1. {@code SynopRlWorldModelUpdateStats}: 40 bytes, align 8. */
    public static final StructLayout WORLD_MODEL_UPDATE_STATS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("dynamics_kl"),
            ValueLayout.JAVA_DOUBLE.withName("recon_loss"),
            ValueLayout.JAVA_DOUBLE.withName("reward_loss"),
            ValueLayout.JAVA_DOUBLE.withName("continue_loss"),
            ValueLayout.JAVA_DOUBLE.withName("grad_norm")
    );

    public static final VarHandle VH_WM_DYNAMICS_KL =
            WORLD_MODEL_UPDATE_STATS_LAYOUT.varHandle(PathElement.groupElement("dynamics_kl"));
    public static final VarHandle VH_WM_RECON_LOSS =
            WORLD_MODEL_UPDATE_STATS_LAYOUT.varHandle(PathElement.groupElement("recon_loss"));
    public static final VarHandle VH_WM_REWARD_LOSS =
            WORLD_MODEL_UPDATE_STATS_LAYOUT.varHandle(PathElement.groupElement("reward_loss"));
    public static final VarHandle VH_WM_CONTINUE_LOSS =
            WORLD_MODEL_UPDATE_STATS_LAYOUT.varHandle(PathElement.groupElement("continue_loss"));
    public static final VarHandle VH_WM_GRAD_NORM =
            WORLD_MODEL_UPDATE_STATS_LAYOUT.varHandle(PathElement.groupElement("grad_norm"));

    /** 2. {@code SynopRlEnvPpoConfig}: 88 bytes, align 8. */
    public static final StructLayout ENV_PPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("gamma"),
            ValueLayout.JAVA_DOUBLE.withName("gae_lambda"),
            ValueLayout.JAVA_DOUBLE.withName("clip_range"),
            ValueLayout.JAVA_DOUBLE.withName("vf_coef"),
            ValueLayout.JAVA_DOUBLE.withName("entropy_coef"),
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_INT.withName("num_envs"),
            ValueLayout.JAVA_INT.withName("obs_dim"),
            ValueLayout.JAVA_INT.withName("action_dim"),
            ValueLayout.JAVA_INT.withName("rollout_steps"),
            ValueLayout.JAVA_INT.withName("ppo_epochs"),
            ValueLayout.JAVA_BYTE.withName("is_discrete"),
            MemoryLayout.paddingLayout(3L)
    );

    public static final VarHandle VH_ENV_PPO_LEARNING_RATE =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_ENV_PPO_MAX_GRAD_NORM =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_ENV_PPO_GAMMA =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gamma"));
    public static final VarHandle VH_ENV_PPO_GAE_LAMBDA =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gae_lambda"));
    public static final VarHandle VH_ENV_PPO_CLIP_RANGE =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_range"));
    public static final VarHandle VH_ENV_PPO_VF_COEF =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("vf_coef"));
    public static final VarHandle VH_ENV_PPO_ENTROPY_COEF =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("entropy_coef"));
    public static final VarHandle VH_ENV_PPO_SEED =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_ENV_PPO_NUM_ENVS =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_envs"));
    public static final VarHandle VH_ENV_PPO_OBS_DIM =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("obs_dim"));
    public static final VarHandle VH_ENV_PPO_ACTION_DIM =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("action_dim"));
    public static final VarHandle VH_ENV_PPO_ROLLOUT_STEPS =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("rollout_steps"));
    public static final VarHandle VH_ENV_PPO_PPO_EPOCHS =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ppo_epochs"));
    public static final VarHandle VH_ENV_PPO_IS_DISCRETE =
            ENV_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("is_discrete"));

    /** 3. {@code SynopRlSacConfig}: 104 bytes, align 8. */
    public static final StructLayout SAC_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("gamma"),
            ValueLayout.JAVA_DOUBLE.withName("tau"),
            ValueLayout.JAVA_DOUBLE.withName("initial_alpha"),
            ValueLayout.JAVA_DOUBLE.withName("target_entropy"),
            ValueLayout.JAVA_DOUBLE.withName("alpha_lr"),
            ValueLayout.JAVA_DOUBLE.withName("per_alpha"),
            ValueLayout.JAVA_DOUBLE.withName("per_beta"),
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_INT.withName("obs_dim"),
            ValueLayout.JAVA_INT.withName("action_dim"),
            ValueLayout.JAVA_INT.withName("batch_size"),
            ValueLayout.JAVA_INT.withName("learning_starts"),
            ValueLayout.JAVA_INT.withName("replay_capacity"),
            ValueLayout.JAVA_BYTE.withName("auto_alpha"),
            ValueLayout.JAVA_BYTE.withName("use_prioritized_replay"),
            MemoryLayout.paddingLayout(2L)
    );

    public static final VarHandle VH_SAC_LEARNING_RATE =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_SAC_MAX_GRAD_NORM =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_SAC_GAMMA =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gamma"));
    public static final VarHandle VH_SAC_TAU =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("tau"));
    public static final VarHandle VH_SAC_INITIAL_ALPHA =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("initial_alpha"));
    public static final VarHandle VH_SAC_TARGET_ENTROPY =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("target_entropy"));
    public static final VarHandle VH_SAC_ALPHA_LR =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("alpha_lr"));
    public static final VarHandle VH_SAC_PER_ALPHA =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_alpha"));
    public static final VarHandle VH_SAC_PER_BETA =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_beta"));
    public static final VarHandle VH_SAC_SEED =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_SAC_OBS_DIM =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("obs_dim"));
    public static final VarHandle VH_SAC_ACTION_DIM =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("action_dim"));
    public static final VarHandle VH_SAC_BATCH_SIZE =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("batch_size"));
    public static final VarHandle VH_SAC_LEARNING_STARTS =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_starts"));
    public static final VarHandle VH_SAC_REPLAY_CAPACITY =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("replay_capacity"));
    public static final VarHandle VH_SAC_AUTO_ALPHA =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("auto_alpha"));
    public static final VarHandle VH_SAC_USE_PER =
            SAC_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_prioritized_replay"));

    /** 4. {@code SynopRlDqnConfig}: 112 bytes, align 8. */
    public static final StructLayout DQN_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("gamma"),
            ValueLayout.JAVA_DOUBLE.withName("target_tau"),
            ValueLayout.JAVA_DOUBLE.withName("huber_delta"),
            ValueLayout.JAVA_DOUBLE.withName("eps_start"),
            ValueLayout.JAVA_DOUBLE.withName("eps_end"),
            ValueLayout.JAVA_DOUBLE.withName("per_alpha"),
            ValueLayout.JAVA_DOUBLE.withName("per_beta"),
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_INT.withName("obs_dim"),
            ValueLayout.JAVA_INT.withName("num_actions"),
            ValueLayout.JAVA_INT.withName("batch_size"),
            ValueLayout.JAVA_INT.withName("learning_starts"),
            ValueLayout.JAVA_INT.withName("target_update_every"),
            ValueLayout.JAVA_INT.withName("eps_decay_steps"),
            ValueLayout.JAVA_INT.withName("replay_capacity"),
            ValueLayout.JAVA_BYTE.withName("use_prioritized_replay"),
            MemoryLayout.paddingLayout(3L)
    );

    public static final VarHandle VH_DQN_LEARNING_RATE =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_DQN_MAX_GRAD_NORM =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_DQN_GAMMA =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gamma"));
    public static final VarHandle VH_DQN_TARGET_TAU =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("target_tau"));
    public static final VarHandle VH_DQN_HUBER_DELTA =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("huber_delta"));
    public static final VarHandle VH_DQN_EPS_START =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps_start"));
    public static final VarHandle VH_DQN_EPS_END =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps_end"));
    public static final VarHandle VH_DQN_PER_ALPHA =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_alpha"));
    public static final VarHandle VH_DQN_PER_BETA =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_beta"));
    public static final VarHandle VH_DQN_SEED =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_DQN_OBS_DIM =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("obs_dim"));
    public static final VarHandle VH_DQN_NUM_ACTIONS =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_actions"));
    public static final VarHandle VH_DQN_BATCH_SIZE =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("batch_size"));
    public static final VarHandle VH_DQN_LEARNING_STARTS =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_starts"));
    public static final VarHandle VH_DQN_TARGET_UPDATE_EVERY =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("target_update_every"));
    public static final VarHandle VH_DQN_EPS_DECAY_STEPS =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps_decay_steps"));
    public static final VarHandle VH_DQN_REPLAY_CAPACITY =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("replay_capacity"));
    public static final VarHandle VH_DQN_USE_PER =
            DQN_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_prioritized_replay"));

    /** 5. {@code SynopRlDreamerConfig}: 96 bytes, align 8. */
    public static final StructLayout DREAMER_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("world_model_lr"),
            ValueLayout.JAVA_DOUBLE.withName("gamma"),
            ValueLayout.JAVA_DOUBLE.withName("gae_lambda"),
            ValueLayout.JAVA_DOUBLE.withName("per_alpha"),
            ValueLayout.JAVA_DOUBLE.withName("per_beta"),
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_INT.withName("obs_dim"),
            ValueLayout.JAVA_INT.withName("action_dim"),
            ValueLayout.JAVA_INT.withName("latent_dim"),
            ValueLayout.JAVA_INT.withName("batch_size"),
            ValueLayout.JAVA_INT.withName("learning_starts"),
            ValueLayout.JAVA_INT.withName("imagination_horizon"),
            ValueLayout.JAVA_INT.withName("replay_capacity"),
            ValueLayout.JAVA_BYTE.withName("use_prioritized_replay"),
            MemoryLayout.paddingLayout(3L)
    );

    public static final VarHandle VH_DREAMER_LEARNING_RATE =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_DREAMER_MAX_GRAD_NORM =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_DREAMER_WORLD_MODEL_LR =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("world_model_lr"));
    public static final VarHandle VH_DREAMER_GAMMA =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gamma"));
    public static final VarHandle VH_DREAMER_GAE_LAMBDA =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gae_lambda"));
    public static final VarHandle VH_DREAMER_PER_ALPHA =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_alpha"));
    public static final VarHandle VH_DREAMER_PER_BETA =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("per_beta"));
    public static final VarHandle VH_DREAMER_SEED =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_DREAMER_OBS_DIM =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("obs_dim"));
    public static final VarHandle VH_DREAMER_ACTION_DIM =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("action_dim"));
    public static final VarHandle VH_DREAMER_LATENT_DIM =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("latent_dim"));
    public static final VarHandle VH_DREAMER_BATCH_SIZE =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("batch_size"));
    public static final VarHandle VH_DREAMER_LEARNING_STARTS =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_starts"));
    public static final VarHandle VH_DREAMER_IMAGINATION_HORIZON =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("imagination_horizon"));
    public static final VarHandle VH_DREAMER_REPLAY_CAPACITY =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("replay_capacity"));
    public static final VarHandle VH_DREAMER_USE_PER =
            DREAMER_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_prioritized_replay"));

    /** 6. {@code SynopRlFlowGrpoConfig}: 80 bytes, align 8. */
    public static final StructLayout FLOW_GRPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("clip_low"),
            ValueLayout.JAVA_DOUBLE.withName("clip_high"),
            ValueLayout.JAVA_DOUBLE.withName("kl_beta"),
            ValueLayout.JAVA_FLOAT.withName("video_early_step_boost"),
            ValueLayout.JAVA_INT.withName("group_size"),
            ValueLayout.JAVA_INT.withName("ppo_epochs"),
            ValueLayout.JAVA_INT.withName("kl_kind"),
            ValueLayout.JAVA_INT.withName("advantage_kind"),
            ValueLayout.JAVA_INT.withName("max_steps"),
            ValueLayout.JAVA_INT.withName("max_sample_len"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(7L)
    );

    public static final VarHandle VH_FLOW_GRPO_LEARNING_RATE =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_FLOW_GRPO_MAX_GRAD_NORM =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_FLOW_GRPO_CLIP_LOW =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_low"));
    public static final VarHandle VH_FLOW_GRPO_CLIP_HIGH =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_high"));
    public static final VarHandle VH_FLOW_GRPO_KL_BETA =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_beta"));
    public static final VarHandle VH_FLOW_GRPO_VIDEO_EARLY_STEP_BOOST =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("video_early_step_boost"));
    public static final VarHandle VH_FLOW_GRPO_GROUP_SIZE =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("group_size"));
    public static final VarHandle VH_FLOW_GRPO_PPO_EPOCHS =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ppo_epochs"));
    public static final VarHandle VH_FLOW_GRPO_KL_KIND =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_kind"));
    public static final VarHandle VH_FLOW_GRPO_ADVANTAGE_KIND =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("advantage_kind"));
    public static final VarHandle VH_FLOW_GRPO_MAX_STEPS =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_steps"));
    public static final VarHandle VH_FLOW_GRPO_MAX_SAMPLE_LEN =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_sample_len"));
    public static final VarHandle VH_FLOW_GRPO_WEIGHT_SYNC_EVERY =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_FLOW_GRPO_USE_CACHED_REF =
            FLOW_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** 7. {@code SynopRlDiffusionDpoConfig}: 24 bytes, align 8. */
    public static final StructLayout DIFFUSION_DPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("beta")
    );

    public static final VarHandle VH_DIFF_DPO_LEARNING_RATE =
            DIFFUSION_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_DIFF_DPO_MAX_GRAD_NORM =
            DIFFUSION_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_DIFF_DPO_BETA =
            DIFFUSION_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta"));

    /** 8. {@code SynopRlReflConfig}: 40 bytes, align 8. */
    public static final StructLayout REFL_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("reward_scale"),
            ValueLayout.JAVA_DOUBLE.withName("anchor_weight"),
            ValueLayout.JAVA_INT.withName("trunc_backprop_steps"),
            MemoryLayout.paddingLayout(4L)
    );

    public static final VarHandle VH_REFL_LEARNING_RATE =
            REFL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_REFL_MAX_GRAD_NORM =
            REFL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_REFL_REWARD_SCALE =
            REFL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("reward_scale"));
    public static final VarHandle VH_REFL_ANCHOR_WEIGHT =
            REFL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("anchor_weight"));
    public static final VarHandle VH_REFL_TRUNC_BACKPROP_STEPS =
            REFL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("trunc_backprop_steps"));

    /** 9. {@code SynopRlVideoGrpoConfig}: 96 bytes, align 8. */
    public static final StructLayout VIDEO_GRPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("clip_low"),
            ValueLayout.JAVA_DOUBLE.withName("clip_high"),
            ValueLayout.JAVA_DOUBLE.withName("kl_beta"),
            ValueLayout.JAVA_DOUBLE.withName("temporal_smoothness_penalty"),
            ValueLayout.JAVA_DOUBLE.withName("flicker_penalty"),
            ValueLayout.JAVA_FLOAT.withName("early_chunk_weight"),
            ValueLayout.JAVA_INT.withName("group_size"),
            ValueLayout.JAVA_INT.withName("ppo_epochs"),
            ValueLayout.JAVA_INT.withName("kl_kind"),
            ValueLayout.JAVA_INT.withName("advantage_kind"),
            ValueLayout.JAVA_INT.withName("max_chunks"),
            ValueLayout.JAVA_INT.withName("max_frames"),
            ValueLayout.JAVA_INT.withName("frame_latent_dim"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(3L)
    );

    public static final VarHandle VH_VIDEO_GRPO_LEARNING_RATE =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_VIDEO_GRPO_MAX_GRAD_NORM =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_VIDEO_GRPO_CLIP_LOW =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_low"));
    public static final VarHandle VH_VIDEO_GRPO_CLIP_HIGH =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_high"));
    public static final VarHandle VH_VIDEO_GRPO_KL_BETA =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_beta"));
    public static final VarHandle VH_VIDEO_GRPO_TEMPORAL_SMOOTHNESS_PENALTY =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("temporal_smoothness_penalty"));
    public static final VarHandle VH_VIDEO_GRPO_FLICKER_PENALTY =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("flicker_penalty"));
    public static final VarHandle VH_VIDEO_GRPO_EARLY_CHUNK_WEIGHT =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("early_chunk_weight"));
    public static final VarHandle VH_VIDEO_GRPO_GROUP_SIZE =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("group_size"));
    public static final VarHandle VH_VIDEO_GRPO_PPO_EPOCHS =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ppo_epochs"));
    public static final VarHandle VH_VIDEO_GRPO_KL_KIND =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_kind"));
    public static final VarHandle VH_VIDEO_GRPO_ADVANTAGE_KIND =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("advantage_kind"));
    public static final VarHandle VH_VIDEO_GRPO_MAX_CHUNKS =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_chunks"));
    public static final VarHandle VH_VIDEO_GRPO_MAX_FRAMES =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_frames"));
    public static final VarHandle VH_VIDEO_GRPO_FRAME_LATENT_DIM =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("frame_latent_dim"));
    public static final VarHandle VH_VIDEO_GRPO_WEIGHT_SYNC_EVERY =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_VIDEO_GRPO_USE_CACHED_REF =
            VIDEO_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** 10. {@code SynopRlSelfForcingConfig}: 48 bytes, align 8. */
    public static final StructLayout SELF_FORCING_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("fake_score_lr"),
            ValueLayout.JAVA_DOUBLE.withName("boundary_continuity_weight"),
            ValueLayout.JAVA_INT.withName("fake_score_steps_per_gen_step"),
            ValueLayout.JAVA_INT.withName("grad_horizon_chunks"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("normalize_dmd_grad"),
            MemoryLayout.paddingLayout(3L)
    );

    public static final VarHandle VH_SF_LEARNING_RATE =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_SF_MAX_GRAD_NORM =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_SF_FAKE_SCORE_LR =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("fake_score_lr"));
    public static final VarHandle VH_SF_BOUNDARY_CONTINUITY_WEIGHT =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("boundary_continuity_weight"));
    public static final VarHandle VH_SF_FAKE_SCORE_STEPS =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("fake_score_steps_per_gen_step"));
    public static final VarHandle VH_SF_GRAD_HORIZON_CHUNKS =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("grad_horizon_chunks"));
    public static final VarHandle VH_SF_WEIGHT_SYNC_EVERY =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_SF_NORMALIZE_DMD_GRAD =
            SELF_FORCING_CONFIG_LAYOUT.varHandle(PathElement.groupElement("normalize_dmd_grad"));

    /** 11. {@code SynopRlAudioLmGrpoConfig}: 176 bytes, align 8. */
    public static final StructLayout AUDIO_LM_GRPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("clip_low"),
            ValueLayout.JAVA_DOUBLE.withName("clip_high"),
            ValueLayout.JAVA_DOUBLE.withName("kl_beta"),
            ValueLayout.JAVA_DOUBLE.withName("text_weight"),
            ValueLayout.JAVA_DOUBLE.withName("alignment_penalty_weight"),
            ValueLayout.JAVA_DOUBLE.withName("min_frames_per_tok"),
            ValueLayout.JAVA_DOUBLE.withName("max_frames_per_tok"),
            MemoryLayout.sequenceLayout(MAX_AUDIO_CODEBOOKS, ValueLayout.JAVA_DOUBLE).withName("codebook_weights"),
            ValueLayout.JAVA_INT.withName("num_codebooks"),
            ValueLayout.JAVA_INT.withName("group_size"),
            ValueLayout.JAVA_INT.withName("ppo_epochs"),
            ValueLayout.JAVA_INT.withName("kl_kind"),
            ValueLayout.JAVA_INT.withName("advantage_kind"),
            ValueLayout.JAVA_INT.withName("max_text_len"),
            ValueLayout.JAVA_INT.withName("max_audio_frames"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(7L)
    );

    public static final VarHandle VH_AUDIO_GRPO_LEARNING_RATE =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_AUDIO_GRPO_MAX_GRAD_NORM =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_AUDIO_GRPO_CLIP_LOW =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_low"));
    public static final VarHandle VH_AUDIO_GRPO_CLIP_HIGH =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_high"));
    public static final VarHandle VH_AUDIO_GRPO_KL_BETA =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_beta"));
    public static final VarHandle VH_AUDIO_GRPO_TEXT_WEIGHT =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("text_weight"));
    public static final VarHandle VH_AUDIO_GRPO_ALIGNMENT_PENALTY_WEIGHT =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("alignment_penalty_weight"));
    public static final VarHandle VH_AUDIO_GRPO_MIN_FRAMES_PER_TOK =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("min_frames_per_tok"));
    public static final VarHandle VH_AUDIO_GRPO_MAX_FRAMES_PER_TOK =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_frames_per_tok"));
    public static final long OFF_AUDIO_GRPO_CODEBOOK_WEIGHTS =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("codebook_weights"));
    public static final VarHandle VH_AUDIO_GRPO_NUM_CODEBOOKS =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_codebooks"));
    public static final VarHandle VH_AUDIO_GRPO_GROUP_SIZE =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("group_size"));
    public static final VarHandle VH_AUDIO_GRPO_PPO_EPOCHS =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ppo_epochs"));
    public static final VarHandle VH_AUDIO_GRPO_KL_KIND =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_kind"));
    public static final VarHandle VH_AUDIO_GRPO_ADVANTAGE_KIND =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("advantage_kind"));
    public static final VarHandle VH_AUDIO_GRPO_MAX_TEXT_LEN =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_text_len"));
    public static final VarHandle VH_AUDIO_GRPO_MAX_AUDIO_FRAMES =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_audio_frames"));
    public static final VarHandle VH_AUDIO_GRPO_WEIGHT_SYNC_EVERY =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_AUDIO_GRPO_USE_CACHED_REF =
            AUDIO_LM_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** 12. {@code SynopRlAudioLmDpoConfig}: 128 bytes, align 8. */
    public static final StructLayout AUDIO_LM_DPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("beta"),
            ValueLayout.JAVA_DOUBLE.withName("label_smoothing"),
            ValueLayout.JAVA_DOUBLE.withName("simpo_gamma"),
            ValueLayout.JAVA_DOUBLE.withName("text_weight"),
            MemoryLayout.sequenceLayout(MAX_AUDIO_CODEBOOKS, ValueLayout.JAVA_DOUBLE).withName("codebook_weights"),
            ValueLayout.JAVA_INT.withName("dpo_kind"),
            ValueLayout.JAVA_INT.withName("num_codebooks"),
            ValueLayout.JAVA_BYTE.withName("length_normalize"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(6L)
    );

    public static final VarHandle VH_AUDIO_DPO_LEARNING_RATE =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_AUDIO_DPO_MAX_GRAD_NORM =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_AUDIO_DPO_BETA =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta"));
    public static final VarHandle VH_AUDIO_DPO_LABEL_SMOOTHING =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("label_smoothing"));
    public static final VarHandle VH_AUDIO_DPO_SIMPO_GAMMA =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("simpo_gamma"));
    public static final VarHandle VH_AUDIO_DPO_TEXT_WEIGHT =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("text_weight"));
    public static final long OFF_AUDIO_DPO_CODEBOOK_WEIGHTS =
            AUDIO_LM_DPO_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("codebook_weights"));
    public static final VarHandle VH_AUDIO_DPO_DPO_KIND =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("dpo_kind"));
    public static final VarHandle VH_AUDIO_DPO_NUM_CODEBOOKS =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_codebooks"));
    public static final VarHandle VH_AUDIO_DPO_LENGTH_NORMALIZE =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("length_normalize"));
    public static final VarHandle VH_AUDIO_DPO_USE_CACHED_REF =
            AUDIO_LM_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** 13. {@code SynopRlAudioLmOpdConfig}: 144 bytes, align 8. */
    public static final StructLayout AUDIO_LM_OPD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("text_weight"),
            ValueLayout.JAVA_DOUBLE.withName("acoustic_anchor_weight"),
            ValueLayout.JAVA_DOUBLE.withName("jsd_beta"),
            ValueLayout.JAVA_DOUBLE.withName("skew_alpha"),
            MemoryLayout.sequenceLayout(MAX_AUDIO_CODEBOOKS, ValueLayout.JAVA_DOUBLE).withName("codebook_weights"),
            ValueLayout.JAVA_INT.withName("mode"),
            ValueLayout.JAVA_INT.withName("opd_kind"),
            ValueLayout.JAVA_INT.withName("num_codebooks"),
            ValueLayout.JAVA_INT.withName("group_size"),
            ValueLayout.JAVA_INT.withName("max_text_len"),
            ValueLayout.JAVA_INT.withName("max_audio_frames"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            MemoryLayout.paddingLayout(4L)
    );

    public static final VarHandle VH_AUDIO_OPD_LEARNING_RATE =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_AUDIO_OPD_MAX_GRAD_NORM =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_AUDIO_OPD_TEXT_WEIGHT =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("text_weight"));
    public static final VarHandle VH_AUDIO_OPD_ACOUSTIC_ANCHOR_WEIGHT =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("acoustic_anchor_weight"));
    public static final VarHandle VH_AUDIO_OPD_JSD_BETA =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("jsd_beta"));
    public static final VarHandle VH_AUDIO_OPD_SKEW_ALPHA =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("skew_alpha"));
    public static final long OFF_AUDIO_OPD_CODEBOOK_WEIGHTS =
            AUDIO_LM_OPD_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("codebook_weights"));
    public static final VarHandle VH_AUDIO_OPD_MODE =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("mode"));
    public static final VarHandle VH_AUDIO_OPD_OPD_KIND =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("opd_kind"));
    public static final VarHandle VH_AUDIO_OPD_NUM_CODEBOOKS =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("num_codebooks"));
    public static final VarHandle VH_AUDIO_OPD_GROUP_SIZE =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("group_size"));
    public static final VarHandle VH_AUDIO_OPD_MAX_TEXT_LEN =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_text_len"));
    public static final VarHandle VH_AUDIO_OPD_MAX_AUDIO_FRAMES =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_audio_frames"));
    public static final VarHandle VH_AUDIO_OPD_WEIGHT_SYNC_EVERY =
            AUDIO_LM_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));

    /** 14. {@code SynopRlDmdConfig}: 56 bytes, align 8. */
    public static final StructLayout DMD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("fake_score_lr"),
            ValueLayout.JAVA_DOUBLE.withName("gan_weight"),
            ValueLayout.JAVA_DOUBLE.withName("regression_anchor_weight"),
            ValueLayout.JAVA_INT.withName("fake_score_steps_per_gen_step"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("normalize_dmd_grad"),
            MemoryLayout.paddingLayout(7L)
    );

    public static final VarHandle VH_DMD_LEARNING_RATE =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_DMD_MAX_GRAD_NORM =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_DMD_FAKE_SCORE_LR =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("fake_score_lr"));
    public static final VarHandle VH_DMD_GAN_WEIGHT =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gan_weight"));
    public static final VarHandle VH_DMD_REGRESSION_ANCHOR_WEIGHT =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("regression_anchor_weight"));
    public static final VarHandle VH_DMD_FAKE_SCORE_STEPS =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("fake_score_steps_per_gen_step"));
    public static final VarHandle VH_DMD_WEIGHT_SYNC_EVERY =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_DMD_NORMALIZE_DMD_GRAD =
            DMD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("normalize_dmd_grad"));

    /** 15. {@code SynopRlScmConfig}: 32 bytes, align 8. */
    public static final StructLayout SCM_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("huber_c"),
            ValueLayout.JAVA_INT.withName("tangent_warmup_steps"),
            MemoryLayout.paddingLayout(4L)
    );

    public static final VarHandle VH_SCM_LEARNING_RATE =
            SCM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_SCM_MAX_GRAD_NORM =
            SCM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_SCM_HUBER_C =
            SCM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("huber_c"));
    public static final VarHandle VH_SCM_TANGENT_WARMUP_STEPS =
            SCM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("tangent_warmup_steps"));

    // =========================================================================
    // Callback Upcall FunctionDescriptors (4 shared + 29 trainer-specific = 33)
    // =========================================================================

    /** {@code void (*SynopRlDropFn)(void* user_data)} */
    public static final FunctionDescriptor DROP_FN_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopRlApplyStepFn)(...)} */
    public static final FunctionDescriptor APPLY_STEP_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* grads_flat
            ValueLayout.ADDRESS,      // const size_t* sample_grad_lens
            ValueLayout.JAVA_LONG,    // size_t num_samples
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.JAVA_BOOLEAN, // bool has_max_grad_norm
            ValueLayout.JAVA_DOUBLE,  // double max_grad_norm
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** {@code SynopStatus (*SynopRlEnvResetFn)(...)} */
    public static final FunctionDescriptor ENV_RESET_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // size_t env_idx
            ValueLayout.JAVA_BOOLEAN, // bool has_seed
            ValueLayout.JAVA_LONG,    // uint64_t seed
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_obs
            ValueLayout.JAVA_LONG     // size_t obs_dim
    );

    /** {@code SynopStatus (*SynopRlEnvStepFn)(...)} */
    public static final FunctionDescriptor ENV_STEP_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // size_t env_idx
            ValueLayout.ADDRESS,      // const float* action
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // float* out_reward
            ValueLayout.ADDRESS,      // bool* out_terminated
            ValueLayout.ADDRESS       // bool* out_truncated
    );

    /** 1. {@code SynopRlControlActFn} */
    public static final FunctionDescriptor CONTROL_ACT_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_action
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // float* out_log_prob
            ValueLayout.ADDRESS       // float* out_value
    );

    /** 2. {@code SynopRlControlValueFn} */
    public static final FunctionDescriptor CONTROL_VALUE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // float* out_value
    );

    /** 3. {@code SynopRlControlEvalFn} */
    public static final FunctionDescriptor CONTROL_EVAL_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // const float* action
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_log_prob
            ValueLayout.ADDRESS,      // float* out_value
            ValueLayout.ADDRESS       // float* out_entropy
    );

    /** 4. {@code SynopRlControlUpdateFn} */
    public static final FunctionDescriptor CONTROL_UPDATE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs_flat
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // const float* actions_flat
            ValueLayout.JAVA_LONG,    // size_t action_stride
            ValueLayout.ADDRESS,      // const float* log_prob_grads
            ValueLayout.ADDRESS,      // const float* returns
            ValueLayout.JAVA_LONG,    // size_t count
            ValueLayout.JAVA_DOUBLE,  // double vf_coef
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.JAVA_BOOLEAN, // bool has_max_grad_norm
            ValueLayout.JAVA_DOUBLE,  // double max_grad_norm
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** 5. {@code SynopRlSacSampleFn} */
    public static final FunctionDescriptor SAC_SAMPLE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.JAVA_BOOLEAN, // bool deterministic
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_action
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS       // float* out_log_prob
    );

    /** 6. {@code SynopRlSacEvalQFn} */
    public static final FunctionDescriptor SAC_EVAL_Q_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // const float* action
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_q1
            ValueLayout.ADDRESS       // float* out_q2
    );

    /** 7. {@code SynopRlSacUpdateCriticsFn} */
    public static final FunctionDescriptor SAC_UPDATE_CRITICS_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs_flat
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // const float* actions_flat
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // const float* targets
            ValueLayout.ADDRESS,      // const float* is_weights
            ValueLayout.JAVA_LONG,    // size_t count
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** 8. {@code SynopRlSacUpdateActorFn} */
    public static final FunctionDescriptor SAC_UPDATE_ACTOR_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs_flat
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.JAVA_LONG,    // size_t count
            ValueLayout.JAVA_DOUBLE,  // double alpha
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** 9. {@code SynopRlSoftTargetUpdateFn} */
    public static final FunctionDescriptor SOFT_TARGET_UPDATE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_DOUBLE,  // double tau
            ValueLayout.ADDRESS       // void* user_data
    );

    /** 10. {@code SynopRlDqnQValuesFn} */
    public static final FunctionDescriptor DQN_Q_VALUES_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_q_values
            ValueLayout.JAVA_LONG     // size_t num_actions
    );

    /** 11. {@code SynopRlDqnUpdateFn} */
    public static final FunctionDescriptor DQN_UPDATE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs_flat
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // const uint32_t* actions
            ValueLayout.ADDRESS,      // const float* targets
            ValueLayout.ADDRESS,      // const float* is_weights
            ValueLayout.JAVA_LONG,    // size_t count
            ValueLayout.JAVA_DOUBLE,  // double huber_delta
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** 12. {@code SynopRlWorldUpdateFn} */
    public static final FunctionDescriptor WORLD_UPDATE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* obs_flat
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.ADDRESS,      // const float* actions_flat
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // const float* rewards
            ValueLayout.ADDRESS,      // const float* next_obs_flat
            ValueLayout.ADDRESS,      // const uint8_t* terminated
            ValueLayout.JAVA_LONG,    // size_t count
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // SynopRlWorldModelUpdateStats* out_stats
    );

    /** 13. {@code SynopRlWorldImagineFn} */
    public static final FunctionDescriptor WORLD_IMAGINE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* start_obs_flat
            ValueLayout.JAVA_LONG,    // size_t batch_size
            ValueLayout.JAVA_LONG,    // size_t obs_dim
            ValueLayout.JAVA_LONG,    // size_t horizon
            ValueLayout.JAVA_LONG,    // size_t latent_dim
            ValueLayout.JAVA_LONG,    // size_t action_dim
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_latents_flat
            ValueLayout.ADDRESS,      // float* out_actions_flat
            ValueLayout.ADDRESS,      // float* out_rewards_flat
            ValueLayout.ADDRESS,      // float* out_continues_flat
            ValueLayout.ADDRESS,      // float* out_values_flat
            ValueLayout.ADDRESS       // float* out_log_probs_flat
    );

    /** 14. {@code SynopRlWorldUpdateAcFn} */
    public static final FunctionDescriptor WORLD_UPDATE_AC_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* latents_flat
            ValueLayout.ADDRESS,      // const float* lambda_returns_flat
            ValueLayout.ADDRESS,      // const float* advantages_flat
            ValueLayout.JAVA_LONG,    // size_t batch_size
            ValueLayout.JAVA_LONG,    // size_t horizon
            ValueLayout.JAVA_LONG,    // size_t latent_dim
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_actor_loss
            ValueLayout.ADDRESS,      // double* out_critic_loss
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** 15. {@code SynopRlDenoisingVecFn} */
    public static final FunctionDescriptor DENOISING_VEC_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t sample_id
            ValueLayout.JAVA_LONG,    // uint64_t group_id
            ValueLayout.ADDRESS,      // const float* timesteps
            ValueLayout.JAVA_LONG,    // size_t num_steps
            ValueLayout.ADDRESS,      // const float* step_log_probs
            ValueLayout.ADDRESS,      // const float* final_sample
            ValueLayout.JAVA_LONG,    // size_t sample_len
            ValueLayout.ADDRESS,      // const float* prompt_embedding
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_values
            ValueLayout.JAVA_LONG     // size_t out_len
    );

    /** 16. {@code SynopRlDenoisingRolloutFn} */
    public static final FunctionDescriptor DENOISING_ROLLOUT_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t prompt_id
            ValueLayout.ADDRESS,      // const float* conditioning
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.JAVA_LONG,    // size_t group_member_idx
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // size_t* out_latent_shape
            ValueLayout.ADDRESS,      // float* out_timesteps
            ValueLayout.ADDRESS,      // float* out_step_log_probs
            ValueLayout.ADDRESS,      // float* out_step_ref_log_probs
            ValueLayout.JAVA_LONG,    // size_t max_steps
            ValueLayout.ADDRESS,      // size_t* out_num_steps
            ValueLayout.ADDRESS,      // bool* out_has_ref_log_probs
            ValueLayout.ADDRESS,      // float* out_final_sample
            ValueLayout.JAVA_LONG,    // size_t max_sample_len
            ValueLayout.ADDRESS       // size_t* out_sample_len
    );

    /** 17. {@code SynopRlDenoisingRewardFn} */
    public static final FunctionDescriptor DENOISING_REWARD_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t sample_id
            ValueLayout.JAVA_LONG,    // uint64_t group_id
            ValueLayout.ADDRESS,      // const float* final_sample
            ValueLayout.JAVA_LONG,    // size_t sample_len
            ValueLayout.ADDRESS,      // const float* prompt_embedding
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // float* out_score
    );

    /** 18. {@code SynopRlDiffRewardFn} */
    public static final FunctionDescriptor DIFF_REWARD_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* pred
            ValueLayout.JAVA_LONG,    // size_t pred_len
            ValueLayout.ADDRESS,      // const float* final_sample
            ValueLayout.JAVA_LONG,    // size_t sample_len
            ValueLayout.ADDRESS,      // const float* prompt_embedding
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_reward
            ValueLayout.ADDRESS       // float* out_grad
    );

    /** 19. {@code SynopRlVideoRolloutFn} */
    public static final FunctionDescriptor VIDEO_ROLLOUT_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t prompt_id
            ValueLayout.ADDRESS,      // const float* conditioning
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.JAVA_LONG,    // size_t group_member_idx
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // size_t* out_latent_shape
            ValueLayout.ADDRESS,      // float* out_chunk_log_probs
            ValueLayout.ADDRESS,      // float* out_chunk_ref_log_probs
            ValueLayout.JAVA_LONG,    // size_t max_chunks
            ValueLayout.ADDRESS,      // size_t* out_num_chunks
            ValueLayout.ADDRESS,      // bool* out_has_ref_log_probs
            ValueLayout.ADDRESS,      // float* out_frame_latents_flat
            ValueLayout.JAVA_LONG,    // size_t max_frames
            ValueLayout.JAVA_LONG,    // size_t frame_latent_dim
            ValueLayout.ADDRESS,      // size_t* out_num_frames
            ValueLayout.ADDRESS       // float* out_fps
    );

    /** 20. {@code SynopRlVideoVecFn} */
    public static final FunctionDescriptor VIDEO_VEC_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t sample_id
            ValueLayout.JAVA_LONG,    // uint64_t group_id
            ValueLayout.ADDRESS,      // const float* chunk_log_probs
            ValueLayout.JAVA_LONG,    // size_t num_chunks
            ValueLayout.ADDRESS,      // const float* frame_latents_flat
            ValueLayout.JAVA_LONG,    // size_t num_frames
            ValueLayout.JAVA_LONG,    // size_t frame_latent_dim
            ValueLayout.ADDRESS,      // const float* conditioning
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_values
            ValueLayout.JAVA_LONG     // size_t out_len
    );

    /** 21. {@code SynopRlVideoRewardFn} */
    public static final FunctionDescriptor VIDEO_REWARD_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t sample_id
            ValueLayout.JAVA_LONG,    // uint64_t group_id
            ValueLayout.ADDRESS,      // const float* frame_latents_flat
            ValueLayout.JAVA_LONG,    // size_t num_frames
            ValueLayout.JAVA_LONG,    // size_t frame_latent_dim
            ValueLayout.ADDRESS,      // const float* conditioning
            ValueLayout.JAVA_LONG,    // size_t cond_len
            ValueLayout.JAVA_FLOAT,   // float fps
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // float* out_score
    );

    /** 22. {@code SynopRlAudioLmRolloutFn} */
    public static final FunctionDescriptor AUDIO_LM_ROLLOUT_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t prompt_id
            ValueLayout.ADDRESS,      // const uint32_t* prompt_tokens
            ValueLayout.JAVA_LONG,    // size_t prompt_len
            ValueLayout.JAVA_LONG,    // size_t group_member_idx
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // uint32_t* out_text_ids
            ValueLayout.ADDRESS,      // float* out_text_old_lps
            ValueLayout.ADDRESS,      // float* out_text_ref_lps
            ValueLayout.JAVA_LONG,    // size_t max_text_len
            ValueLayout.ADDRESS,      // size_t* out_text_len
            ValueLayout.ADDRESS,      // uint32_t* out_cb_tokens_flat
            ValueLayout.ADDRESS,      // float* out_cb_old_lps_flat
            ValueLayout.ADDRESS,      // float* out_cb_ref_lps_flat
            ValueLayout.JAVA_LONG,    // size_t num_codebooks
            ValueLayout.JAVA_LONG,    // size_t max_audio_frames
            ValueLayout.ADDRESS,      // size_t* out_audio_frames
            ValueLayout.ADDRESS,      // bool* out_has_ref_log_probs
            ValueLayout.ADDRESS,      // uint32_t* out_sample_rate_hz
            ValueLayout.ADDRESS       // float* out_frame_rate_hz
    );

    /** 23. {@code SynopRlAudioLmVecFn} */
    public static final FunctionDescriptor AUDIO_LM_VEC_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t sample_id
            ValueLayout.JAVA_LONG,    // uint64_t group_id
            ValueLayout.ADDRESS,      // const uint32_t* text_ids
            ValueLayout.JAVA_LONG,    // size_t text_len
            ValueLayout.ADDRESS,      // const uint32_t* cb_tokens_flat
            ValueLayout.JAVA_LONG,    // size_t num_codebooks
            ValueLayout.JAVA_LONG,    // size_t audio_frames
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_values
            ValueLayout.JAVA_LONG     // size_t out_len
    );

    /** 24. {@code SynopRlAudioLmRewardFn} */
    public static final FunctionDescriptor AUDIO_LM_REWARD_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,    // uint64_t sample_id
            ValueLayout.JAVA_LONG,    // uint64_t group_id
            ValueLayout.ADDRESS,      // const uint32_t* text_ids
            ValueLayout.JAVA_LONG,    // size_t text_len
            ValueLayout.ADDRESS,      // const uint32_t* cb_tokens_flat
            ValueLayout.JAVA_LONG,    // size_t num_codebooks
            ValueLayout.JAVA_LONG,    // size_t audio_frames
            ValueLayout.JAVA_INT,     // uint32_t sample_rate_hz
            ValueLayout.JAVA_FLOAT,   // float frame_rate_hz
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // float* out_score
    );

    /** 25. {@code SynopRlGeneratorFn} */
    public static final FunctionDescriptor GENERATOR_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* input
            ValueLayout.JAVA_LONG,    // size_t latent_dim
            ValueLayout.ADDRESS,      // const float* conditioning
            ValueLayout.JAVA_LONG,    // size_t cond_dim
            ValueLayout.JAVA_FLOAT,   // float timestep
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // float* out_sample
            ValueLayout.JAVA_LONG     // size_t out_len
    );

    /** 26. {@code SynopRlGeneratorApplyStepFn} */
    public static final FunctionDescriptor GENERATOR_APPLY_STEP_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* noise_flat
            ValueLayout.ADDRESS,      // const size_t* noise_lens
            ValueLayout.ADDRESS,      // const float* conds_flat
            ValueLayout.ADDRESS,      // const size_t* cond_lens
            ValueLayout.ADDRESS,      // const float* timesteps
            ValueLayout.ADDRESS,      // const float* output_grads_flat
            ValueLayout.ADDRESS,      // const size_t* grad_lens
            ValueLayout.JAVA_LONG,    // size_t batch_size
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.JAVA_BOOLEAN, // bool has_max_grad_norm
            ValueLayout.JAVA_DOUBLE,  // double max_grad_norm
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS,      // double* out_grad_norm
            ValueLayout.ADDRESS       // uint64_t* inout_weight_generation
    );

    /** 27. {@code SynopRlScoreCriticUpdateFn} */
    public static final FunctionDescriptor SCORE_CRITIC_UPDATE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* noisy_flat
            ValueLayout.ADDRESS,      // const size_t* noisy_lens
            ValueLayout.ADDRESS,      // const float* conds_flat
            ValueLayout.ADDRESS,      // const size_t* cond_lens
            ValueLayout.ADDRESS,      // const float* timesteps
            ValueLayout.ADDRESS,      // const float* targets_flat
            ValueLayout.JAVA_LONG,    // size_t batch_size
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // double* out_grad_norm
    );

    /** 28. {@code SynopRlGanLogitFn} */
    public static final FunctionDescriptor GAN_LOGIT_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* noisy_x
            ValueLayout.JAVA_LONG,    // size_t latent_dim
            ValueLayout.ADDRESS,      // const float* conditioning
            ValueLayout.JAVA_LONG,    // size_t cond_dim
            ValueLayout.JAVA_FLOAT,   // float timestep
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // float* out_logit
    );

    /** 29. {@code SynopRlGanUpdateFn} */
    public static final FunctionDescriptor GAN_UPDATE_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,      // const float* real_noisy_flat
            ValueLayout.ADDRESS,      // const float* fake_noisy_flat
            ValueLayout.ADDRESS,      // const size_t* latent_lens
            ValueLayout.ADDRESS,      // const float* conds_flat
            ValueLayout.ADDRESS,      // const size_t* cond_lens
            ValueLayout.ADDRESS,      // const float* timesteps
            ValueLayout.JAVA_LONG,    // size_t batch_size
            ValueLayout.JAVA_DOUBLE,  // double learning_rate
            ValueLayout.ADDRESS,      // void* user_data
            ValueLayout.ADDRESS       // double* out_grad_norm
    );

    // =========================================================================
    // 1. Control & World RL Trainers (12 functions): EnvPPO, SAC, DQN, Dreamer
    // =========================================================================

    private static final FunctionDescriptor FREE_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    private static final FunctionDescriptor STEP_COLLECT_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS
    );

    private static final FunctionDescriptor STEP_PROMPTS_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS
    );

    public static final MethodHandle SYNOP_RL_ENV_PPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_env_ppo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // act_fn
                    ValueLayout.ADDRESS, // value_fn
                    ValueLayout.ADDRESS, // eval_fn
                    ValueLayout.ADDRESS, // update_fn
                    ValueLayout.ADDRESS, // env_reset_fn
                    ValueLayout.ADDRESS, // env_step_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_ENV_PPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_env_ppo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_ENV_PPO_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_env_ppo_trainer_step",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SAC_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_sac_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // sample_fn
                    ValueLayout.ADDRESS, // eval_q_fn
                    ValueLayout.ADDRESS, // eval_target_q_fn
                    ValueLayout.ADDRESS, // update_critics_fn
                    ValueLayout.ADDRESS, // update_actor_fn
                    ValueLayout.ADDRESS, // soft_update_fn
                    ValueLayout.ADDRESS, // env_reset_fn
                    ValueLayout.ADDRESS, // env_step_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_SAC_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_sac_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_SAC_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_sac_trainer_step", STEP_COLLECT_DESC);

    public static final MethodHandle SYNOP_RL_DQN_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_dqn_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // q_values_fn
                    ValueLayout.ADDRESS, // target_q_values_fn
                    ValueLayout.ADDRESS, // update_q_fn
                    ValueLayout.ADDRESS, // sync_target_fn
                    ValueLayout.ADDRESS, // env_reset_fn
                    ValueLayout.ADDRESS, // env_step_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_DQN_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_dqn_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_DQN_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_dqn_trainer_step", STEP_COLLECT_DESC);

    public static final MethodHandle SYNOP_RL_DREAMER_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_dreamer_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // update_wm_fn
                    ValueLayout.ADDRESS, // imagine_fn
                    ValueLayout.ADDRESS, // update_ac_fn
                    ValueLayout.ADDRESS, // act_real_fn
                    ValueLayout.ADDRESS, // env_reset_fn
                    ValueLayout.ADDRESS, // env_step_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_DREAMER_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_dreamer_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_DREAMER_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_dreamer_trainer_step", STEP_COLLECT_DESC);

    // =========================================================================
    // 2. Diffusion / Flow RL Trainers (9 functions): FlowGRPO, DiffusionDPO, ReFL
    // =========================================================================

    public static final MethodHandle SYNOP_RL_FLOW_GRPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_flow_grpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // policy_log_probs_fn
                    ValueLayout.ADDRESS, // policy_apply_step_fn
                    ValueLayout.ADDRESS, // rollout_fn
                    ValueLayout.ADDRESS, // reward_fn
                    ValueLayout.ADDRESS, // ref_log_probs_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_FLOW_GRPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_flow_grpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_FLOW_GRPO_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_flow_grpo_trainer_step", STEP_PROMPTS_DESC);

    public static final MethodHandle SYNOP_RL_DIFFUSION_DPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_diffusion_dpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // policy_pred_fn
                    ValueLayout.ADDRESS, // policy_apply_step_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_DIFFUSION_DPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_diffusion_dpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_DIFFUSION_DPO_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_diffusion_dpo_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // handle
                    ValueLayout.ADDRESS, // prompt_ids
                    ValueLayout.ADDRESS, // chosen_pred_flat
                    ValueLayout.ADDRESS, // chosen_target_flat
                    ValueLayout.ADDRESS, // chosen_ref_flat
                    ValueLayout.ADDRESS, // chosen_lens
                    ValueLayout.ADDRESS, // rejected_pred_flat
                    ValueLayout.ADDRESS, // rejected_target_flat
                    ValueLayout.ADDRESS, // rejected_ref_flat
                    ValueLayout.ADDRESS, // rejected_lens
                    ValueLayout.JAVA_LONG, // pair_count
                    ValueLayout.ADDRESS  // out_summary
            ));

    public static final MethodHandle SYNOP_RL_REFL_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_refl_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // policy_pred_fn
                    ValueLayout.ADDRESS, // policy_apply_step_fn
                    ValueLayout.ADDRESS, // diff_reward_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_REFL_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_refl_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_REFL_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_refl_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // handle
                    ValueLayout.ADDRESS, // pred_flat
                    ValueLayout.ADDRESS, // ref_flat
                    ValueLayout.ADDRESS, // pred_lens
                    ValueLayout.ADDRESS, // final_sample_flat
                    ValueLayout.ADDRESS, // final_sample_lens
                    ValueLayout.ADDRESS, // prompt_emb_flat
                    ValueLayout.ADDRESS, // prompt_emb_lens
                    ValueLayout.JAVA_LONG, // traj_count
                    ValueLayout.ADDRESS  // out_summary
            ));

    // =========================================================================
    // 3. Video RL & Self-Forcing Trainers (6 functions): VideoGRPO, SelfForcingVideo
    // =========================================================================

    public static final MethodHandle SYNOP_RL_VIDEO_GRPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_video_grpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // policy_log_probs_fn
                    ValueLayout.ADDRESS, // policy_apply_step_fn
                    ValueLayout.ADDRESS, // rollout_fn
                    ValueLayout.ADDRESS, // reward_fn
                    ValueLayout.ADDRESS, // ref_log_probs_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_VIDEO_GRPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_video_grpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_VIDEO_GRPO_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_video_grpo_trainer_step", STEP_PROMPTS_DESC);

    public static final MethodHandle SYNOP_RL_SELF_FORCING_VIDEO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_self_forcing_video_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // generator_fn
                    ValueLayout.ADDRESS, // generator_apply_step_fn
                    ValueLayout.ADDRESS, // real_score_fn
                    ValueLayout.ADDRESS, // fake_score_fn
                    ValueLayout.ADDRESS, // update_fake_score_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_SELF_FORCING_VIDEO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_self_forcing_video_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_SELF_FORCING_VIDEO_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_self_forcing_video_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,   // handle
                    ValueLayout.ADDRESS,   // chunk_noises_flat
                    ValueLayout.ADDRESS,   // chunk_diff_noises_flat
                    ValueLayout.ADDRESS,   // chunk_timesteps_flat
                    ValueLayout.ADDRESS,   // chunks_per_item
                    ValueLayout.JAVA_LONG, // chunk_latent_dim
                    ValueLayout.ADDRESS,   // prompt_conds_flat
                    ValueLayout.ADDRESS,   // prompt_cond_lens
                    ValueLayout.JAVA_LONG, // item_count
                    ValueLayout.ADDRESS    // out_summary
            ));

    // =========================================================================
    // 4. Audio LM Trainers (9 functions): AudioLmGRPO, AudioLmDPO, AudioLmOPD
    // =========================================================================

    public static final MethodHandle SYNOP_RL_AUDIO_LM_GRPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_audio_lm_grpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // policy_log_probs_fn
                    ValueLayout.ADDRESS, // policy_apply_step_fn
                    ValueLayout.ADDRESS, // rollout_fn
                    ValueLayout.ADDRESS, // reward_fn
                    ValueLayout.ADDRESS, // ref_log_probs_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_AUDIO_LM_GRPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_audio_lm_grpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_AUDIO_LM_GRPO_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_audio_lm_grpo_trainer_step", STEP_PROMPTS_DESC);

    public static final MethodHandle SYNOP_RL_AUDIO_LM_DPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_audio_lm_dpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // policy_log_probs_fn
                    ValueLayout.ADDRESS, // policy_apply_step_fn
                    ValueLayout.ADDRESS, // ref_log_probs_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_AUDIO_LM_DPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_audio_lm_dpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_AUDIO_LM_DPO_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_audio_lm_dpo_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,   // handle
                    ValueLayout.ADDRESS,   // prompt_ids
                    ValueLayout.ADDRESS,   // chosen_text_ids_flat
                    ValueLayout.ADDRESS,   // chosen_text_lens
                    ValueLayout.ADDRESS,   // chosen_cb_tokens_flat
                    ValueLayout.ADDRESS,   // chosen_audio_frames
                    ValueLayout.ADDRESS,   // rejected_text_ids_flat
                    ValueLayout.ADDRESS,   // rejected_text_lens
                    ValueLayout.ADDRESS,   // rejected_cb_tokens_flat
                    ValueLayout.ADDRESS,   // rejected_audio_frames
                    ValueLayout.JAVA_LONG, // pair_count
                    ValueLayout.ADDRESS    // out_summary
            ));

    public static final MethodHandle SYNOP_RL_AUDIO_LM_OPD_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_audio_lm_opd_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // student_log_probs_fn
                    ValueLayout.ADDRESS, // student_apply_step_fn
                    ValueLayout.ADDRESS, // rollout_fn
                    ValueLayout.ADDRESS, // teacher_log_probs_fn
                    ValueLayout.ADDRESS, // acoustic_ref_log_probs_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_AUDIO_LM_OPD_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_audio_lm_opd_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_AUDIO_LM_OPD_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_audio_lm_opd_trainer_step", STEP_PROMPTS_DESC);

    // =========================================================================
    // 5. Distillation Trainers (6 functions): DMD / DMD2 & sCM
    // =========================================================================

    public static final MethodHandle SYNOP_RL_DMD_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_dmd_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // generator_fn
                    ValueLayout.ADDRESS, // generator_apply_step_fn
                    ValueLayout.ADDRESS, // real_score_fn
                    ValueLayout.ADDRESS, // fake_score_fn
                    ValueLayout.ADDRESS, // update_fake_score_fn
                    ValueLayout.ADDRESS, // gan_logit_fn
                    ValueLayout.ADDRESS, // update_gan_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_DMD_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_dmd_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_DMD_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_dmd_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,   // handle
                    ValueLayout.ADDRESS,   // noises_flat
                    ValueLayout.ADDRESS,   // diff_noises_flat
                    ValueLayout.ADDRESS,   // latent_lens
                    ValueLayout.ADDRESS,   // conds_flat
                    ValueLayout.ADDRESS,   // cond_lens
                    ValueLayout.ADDRESS,   // timesteps
                    ValueLayout.ADDRESS,   // real_samples_flat
                    ValueLayout.ADDRESS,   // ode_anchors_flat
                    ValueLayout.JAVA_LONG, // batch_size
                    ValueLayout.ADDRESS    // out_summary
            ));

    public static final MethodHandle SYNOP_RL_SCM_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_scm_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS, // config
                    ValueLayout.ADDRESS, // generator_fn
                    ValueLayout.ADDRESS, // generator_apply_step_fn
                    ValueLayout.ADDRESS, // user_data
                    ValueLayout.ADDRESS, // drop_fn
                    ValueLayout.ADDRESS  // out_handle
            ));

    public static final MethodHandle SYNOP_RL_SCM_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_scm_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_SCM_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_scm_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,   // handle
                    ValueLayout.ADDRESS,   // clean_samples_flat
                    ValueLayout.ADDRESS,   // noises_flat
                    ValueLayout.ADDRESS,   // latent_lens
                    ValueLayout.ADDRESS,   // conds_flat
                    ValueLayout.ADDRESS,   // cond_lens
                    ValueLayout.ADDRESS,   // t_highs
                    ValueLayout.ADDRESS,   // t_lows
                    ValueLayout.JAVA_LONG, // batch_size
                    ValueLayout.ADDRESS    // out_summary
            ));
}
