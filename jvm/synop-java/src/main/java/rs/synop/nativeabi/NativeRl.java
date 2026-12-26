package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts, upcall {@link FunctionDescriptor}s, and downcall
 * {@link MethodHandle} bindings for {@code cpp/include/synop/synop_c_rl.h}
 * (19 C99 POD structs, 7 callback descriptors, 113 functions).
 */
public final class NativeRl {
    private NativeRl() {}

    // =========================================================================
    // Fixed-Width Enum Tag Constants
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

    public static final int PREF_ALGO_DPO_SIGMOID = 0;
    public static final int PREF_ALGO_DPO_IPO = 1;
    public static final int PREF_ALGO_DPO_CDPO = 2;
    public static final int PREF_ALGO_DPO_SIMPO = 3;
    public static final int PREF_ALGO_ORPO = 4;
    public static final int PREF_ALGO_KTO = 5;

    public static final int SCORING_LOG = 0;
    public static final int SCORING_BRIER = 1;
    public static final int SCORING_SPHERICAL = 2;
    public static final int SCORING_HYBRID = 3;

    public static final int DISTILL_MODE_LADDER = 0;
    public static final int DISTILL_MODE_TOP_TEACHER = 1;

    public static final int DISTILL_DIV_FORWARD_KL = 0;
    public static final int DISTILL_DIV_REVERSE_KL = 1;
    public static final int DISTILL_DIV_JENSEN_SHANNON = 2;
    public static final int DISTILL_DIV_SKEW_KL = 3;

    // =========================================================================
    // Panama Upcall FunctionDescriptors (7/7 C99 RL callback typedefs)
    // =========================================================================

    /** {@code void (*SynopRlDropFn)(void* user_data)} */
    public static final FunctionDescriptor CB_DROP_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopRlRewardSampleFn)(u64, u64, u32*, usize, u32*, usize, f32*, usize, void*, f32*)} */
    public static final FunctionDescriptor CB_REWARD_SAMPLE_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopRlSampleVecFn)(u64, u64, u32*, usize, u32*, usize, f32*, usize, void*, f32*, usize)} */
    public static final FunctionDescriptor CB_SAMPLE_VEC_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    /** {@code SynopStatus (*SynopRlApplyStepFn)(f32*, usize*, usize, f64, bool, f64, void*, f64*, u64*)} */
    public static final FunctionDescriptor CB_APPLY_STEP_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_DOUBLE,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.JAVA_DOUBLE,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /**
     * {@code SynopStatus (*SynopRlRolloutSampleFn)(u64, u32*, usize, usize, void*,
     * u32*, f32*, f32*, f32*, usize, usize*, bool*, bool*)}
     */
    public static final FunctionDescriptor CB_ROLLOUT_SAMPLE_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopRlEnvResetFn)(usize, bool, u64, void*, f32*, usize)} */
    public static final FunctionDescriptor CB_ENV_RESET_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    /** {@code SynopStatus (*SynopRlEnvStepFn)(usize, f32*, usize, void*, f32*, usize, f32*, bool*, bool*)} */
    public static final FunctionDescriptor CB_ENV_STEP_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    // =========================================================================
    // C99 POD Struct Layouts (17/17 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopRlPolicyLossSummary}: 48 bytes, align 8. */
    public static final StructLayout POLICY_LOSS_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("total_loss"),
            ValueLayout.JAVA_DOUBLE.withName("policy_loss"),
            ValueLayout.JAVA_DOUBLE.withName("kl_loss"),
            ValueLayout.JAVA_DOUBLE.withName("entropy_bonus"),
            ValueLayout.JAVA_DOUBLE.withName("clip_fraction"),
            ValueLayout.JAVA_DOUBLE.withName("approx_kl")
    );

    public static final VarHandle VH_POL_TOTAL_LOSS =
            POLICY_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("total_loss"));
    public static final VarHandle VH_POL_POLICY_LOSS =
            POLICY_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("policy_loss"));
    public static final VarHandle VH_POL_KL_LOSS =
            POLICY_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("kl_loss"));
    public static final VarHandle VH_POL_ENTROPY_BONUS =
            POLICY_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("entropy_bonus"));
    public static final VarHandle VH_POL_CLIP_FRACTION =
            POLICY_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("clip_fraction"));
    public static final VarHandle VH_POL_APPROX_KL =
            POLICY_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("approx_kl"));

    /** {@code SynopRlPreferenceLossSummary}: 40 bytes, align 8. */
    public static final StructLayout PREFERENCE_LOSS_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("chosen_reward_mean"),
            ValueLayout.JAVA_DOUBLE.withName("rejected_reward_mean"),
            ValueLayout.JAVA_DOUBLE.withName("margin_mean"),
            ValueLayout.JAVA_DOUBLE.withName("accuracy")
    );

    public static final VarHandle VH_PREF_LOSS =
            PREFERENCE_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_PREF_CHOSEN_REWARD_MEAN =
            PREFERENCE_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("chosen_reward_mean"));
    public static final VarHandle VH_PREF_REJECTED_REWARD_MEAN =
            PREFERENCE_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("rejected_reward_mean"));
    public static final VarHandle VH_PREF_MARGIN_MEAN =
            PREFERENCE_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("margin_mean"));
    public static final VarHandle VH_PREF_ACCURACY =
            PREFERENCE_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("accuracy"));

    /** {@code SynopRlOpdLossSummary}: 16 bytes, align 8. */
    public static final StructLayout OPD_LOSS_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("mean_log_ratio")
    );

    public static final VarHandle VH_OPD_LOSS =
            OPD_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_OPD_MEAN_LOG_RATIO =
            OPD_LOSS_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("mean_log_ratio"));

    /** {@code SynopRlDiffusionDpoSummary}: 16 bytes, align 8. */
    public static final StructLayout DIFFUSION_DPO_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("implicit_margin")
    );

    public static final VarHandle VH_DIFF_DPO_LOSS =
            DIFFUSION_DPO_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_DIFF_DPO_IMPLICIT_MARGIN =
            DIFFUSION_DPO_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("implicit_margin"));

    /** {@code SynopRlSacAlphaSummary}: 16 bytes, align 8. */
    public static final StructLayout SAC_ALPHA_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("grad_log_alpha")
    );

    public static final VarHandle VH_SAC_ALPHA_LOSS =
            SAC_ALPHA_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_SAC_ALPHA_GRAD_LOG_ALPHA =
            SAC_ALPHA_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("grad_log_alpha"));

    /** {@code SynopRlAlignmentSpan}: 32 bytes, align 8. */
    public static final StructLayout ALIGNMENT_SPAN_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("text_start"),
            ValueLayout.JAVA_LONG.withName("text_end"),
            ValueLayout.JAVA_LONG.withName("audio_frame_start"),
            ValueLayout.JAVA_LONG.withName("audio_frame_end")
    );

    public static final VarHandle VH_SPAN_TEXT_START =
            ALIGNMENT_SPAN_LAYOUT.varHandle(PathElement.groupElement("text_start"));
    public static final VarHandle VH_SPAN_TEXT_END =
            ALIGNMENT_SPAN_LAYOUT.varHandle(PathElement.groupElement("text_end"));
    public static final VarHandle VH_SPAN_AUDIO_FRAME_START =
            ALIGNMENT_SPAN_LAYOUT.varHandle(PathElement.groupElement("audio_frame_start"));
    public static final VarHandle VH_SPAN_AUDIO_FRAME_END =
            ALIGNMENT_SPAN_LAYOUT.varHandle(PathElement.groupElement("audio_frame_end"));

    /** {@code SynopRlReplayTransitionInfo}: 40 bytes, align 8. */
    public static final StructLayout REPLAY_TRANSITION_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("index"),
            ValueLayout.JAVA_FLOAT.withName("weight"),
            ValueLayout.JAVA_FLOAT.withName("reward"),
            ValueLayout.JAVA_FLOAT.withName("log_prob"),
            ValueLayout.JAVA_FLOAT.withName("value"),
            ValueLayout.JAVA_INT.withName("obs_len"),
            ValueLayout.JAVA_INT.withName("action_len"),
            ValueLayout.JAVA_INT.withName("next_obs_len"),
            ValueLayout.JAVA_BYTE.withName("terminated"),
            ValueLayout.JAVA_BYTE.withName("truncated"),
            ValueLayout.JAVA_BYTE.withName("done"),
            MemoryLayout.paddingLayout(1)
    );

    public static final VarHandle VH_REPLAY_INDEX =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("index"));
    public static final VarHandle VH_REPLAY_WEIGHT =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("weight"));
    public static final VarHandle VH_REPLAY_REWARD =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("reward"));
    public static final VarHandle VH_REPLAY_LOG_PROB =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("log_prob"));
    public static final VarHandle VH_REPLAY_VALUE =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("value"));
    public static final VarHandle VH_REPLAY_OBS_LEN =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("obs_len"));
    public static final VarHandle VH_REPLAY_ACTION_LEN =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("action_len"));
    public static final VarHandle VH_REPLAY_NEXT_OBS_LEN =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("next_obs_len"));
    public static final VarHandle VH_REPLAY_TERMINATED =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("terminated"));
    public static final VarHandle VH_REPLAY_TRUNCATED =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("truncated"));
    public static final VarHandle VH_REPLAY_DONE =
            REPLAY_TRANSITION_INFO_LAYOUT.varHandle(PathElement.groupElement("done"));

    /** {@code SynopRlCatalog}: 32 bytes, align 4. */
    public static final StructLayout RL_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("rl_pub_use_symbol_count"),
            ValueLayout.JAVA_INT.withName("loss_kernel_count"),
            ValueLayout.JAVA_INT.withName("advantage_estimator_count"),
            ValueLayout.JAVA_INT.withName("trainer_family_count"),
            ValueLayout.JAVA_INT.withName("replay_buffer_count"),
            ValueLayout.JAVA_INT.withName("adapter_count"),
            ValueLayout.JAVA_INT.withName("kl_estimator_count"),
            ValueLayout.JAVA_INT.withName("opd_divergence_count")
    );

    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("rl_pub_use_symbol_count"));
    public static final VarHandle VH_CAT_LOSS_KERNEL_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("loss_kernel_count"));
    public static final VarHandle VH_CAT_ADVANTAGE_ESTIMATOR_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("advantage_estimator_count"));
    public static final VarHandle VH_CAT_TRAINER_FAMILY_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("trainer_family_count"));
    public static final VarHandle VH_CAT_REPLAY_BUFFER_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("replay_buffer_count"));
    public static final VarHandle VH_CAT_ADAPTER_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("adapter_count"));
    public static final VarHandle VH_CAT_KL_ESTIMATOR_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("kl_estimator_count"));
    public static final VarHandle VH_CAT_OPD_DIVERGENCE_COUNT =
            RL_CATALOG_LAYOUT.varHandle(PathElement.groupElement("opd_divergence_count"));

    /** {@code SynopRlWeightSyncReceipt}: 48 bytes, align 8. */
    public static final StructLayout WEIGHT_SYNC_RECEIPT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("generation"),
            ValueLayout.JAVA_LONG.withName("synced_tensors"),
            MemoryLayout.sequenceLayout(32L, ValueLayout.JAVA_BYTE).withName("backend_tag")
    );

    public static final VarHandle VH_WS_GENERATION =
            WEIGHT_SYNC_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("generation"));
    public static final VarHandle VH_WS_SYNCED_TENSORS =
            WEIGHT_SYNC_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("synced_tensors"));
    public static final long OFF_WS_BACKEND_TAG =
            WEIGHT_SYNC_RECEIPT_LAYOUT.byteOffset(PathElement.groupElement("backend_tag"));
    public static final long LEN_WS_BACKEND_TAG = 32L;

    /** {@code SynopRlEnvStepInfo}: 16 bytes, align 4. */
    public static final StructLayout ENV_STEP_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("reward"),
            ValueLayout.JAVA_INT.withName("obs_len"),
            ValueLayout.JAVA_BYTE.withName("terminated"),
            ValueLayout.JAVA_BYTE.withName("truncated"),
            ValueLayout.JAVA_BYTE.withName("done"),
            ValueLayout.JAVA_BYTE.withName("episode_done"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_ENV_REWARD =
            ENV_STEP_INFO_LAYOUT.varHandle(PathElement.groupElement("reward"));
    public static final VarHandle VH_ENV_OBS_LEN =
            ENV_STEP_INFO_LAYOUT.varHandle(PathElement.groupElement("obs_len"));
    public static final VarHandle VH_ENV_TERMINATED =
            ENV_STEP_INFO_LAYOUT.varHandle(PathElement.groupElement("terminated"));
    public static final VarHandle VH_ENV_TRUNCATED =
            ENV_STEP_INFO_LAYOUT.varHandle(PathElement.groupElement("truncated"));
    public static final VarHandle VH_ENV_DONE =
            ENV_STEP_INFO_LAYOUT.varHandle(PathElement.groupElement("done"));
    public static final VarHandle VH_ENV_EPISODE_DONE =
            ENV_STEP_INFO_LAYOUT.varHandle(PathElement.groupElement("episode_done"));

    /** {@code SynopRlStepSummary}: 64 bytes, align 8. */
    public static final StructLayout RL_STEP_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("step"),
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("grad_norm"),
            ValueLayout.JAVA_LONG.withName("weight_generation"),
            MemoryLayout.sequenceLayout(4L, ValueLayout.JAVA_DOUBLE).withName("aux_metrics")
    );

    public static final VarHandle VH_SUM_STEP =
            RL_STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("step"));
    public static final VarHandle VH_SUM_LOSS =
            RL_STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_SUM_GRAD_NORM =
            RL_STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("grad_norm"));
    public static final VarHandle VH_SUM_WEIGHT_GENERATION =
            RL_STEP_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("weight_generation"));
    public static final long OFF_SUM_AUX_METRICS =
            RL_STEP_SUMMARY_LAYOUT.byteOffset(PathElement.groupElement("aux_metrics"));

    /** {@code SynopRlGrpoConfig}: 72 bytes, align 8. */
    public static final StructLayout RL_GRPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("clip_low"),
            ValueLayout.JAVA_DOUBLE.withName("clip_high"),
            ValueLayout.JAVA_DOUBLE.withName("kl_beta"),
            ValueLayout.JAVA_INT.withName("group_size"),
            ValueLayout.JAVA_INT.withName("ppo_epochs"),
            ValueLayout.JAVA_INT.withName("kl_kind"),
            ValueLayout.JAVA_INT.withName("advantage_kind"),
            ValueLayout.JAVA_INT.withName("max_response_len"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_GRPO_CFG_LR =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_GRPO_CFG_MAX_GRAD_NORM =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_GRPO_CFG_CLIP_LOW =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_low"));
    public static final VarHandle VH_GRPO_CFG_CLIP_HIGH =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_high"));
    public static final VarHandle VH_GRPO_CFG_KL_BETA =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_beta"));
    public static final VarHandle VH_GRPO_CFG_GROUP_SIZE =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("group_size"));
    public static final VarHandle VH_GRPO_CFG_PPO_EPOCHS =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ppo_epochs"));
    public static final VarHandle VH_GRPO_CFG_KL_KIND =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_kind"));
    public static final VarHandle VH_GRPO_CFG_ADVANTAGE_KIND =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("advantage_kind"));
    public static final VarHandle VH_GRPO_CFG_MAX_RESPONSE_LEN =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_response_len"));
    public static final VarHandle VH_GRPO_CFG_WEIGHT_SYNC_EVERY =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_GRPO_CFG_USE_CACHED_REF =
            RL_GRPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** {@code SynopRlPpoConfig}: 88 bytes, align 8. */
    public static final StructLayout RL_PPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("gamma"),
            ValueLayout.JAVA_DOUBLE.withName("gae_lambda"),
            ValueLayout.JAVA_DOUBLE.withName("clip_range"),
            ValueLayout.JAVA_DOUBLE.withName("vf_coef"),
            ValueLayout.JAVA_DOUBLE.withName("entropy_coef"),
            ValueLayout.JAVA_DOUBLE.withName("kl_coef"),
            ValueLayout.JAVA_INT.withName("ppo_epochs"),
            ValueLayout.JAVA_INT.withName("kl_kind"),
            ValueLayout.JAVA_INT.withName("max_response_len"),
            ValueLayout.JAVA_INT.withName("weight_sync_every"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_PPO_CFG_LR =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_PPO_CFG_MAX_GRAD_NORM =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_PPO_CFG_GAMMA =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gamma"));
    public static final VarHandle VH_PPO_CFG_GAE_LAMBDA =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gae_lambda"));
    public static final VarHandle VH_PPO_CFG_CLIP_RANGE =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_range"));
    public static final VarHandle VH_PPO_CFG_VF_COEF =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("vf_coef"));
    public static final VarHandle VH_PPO_CFG_ENTROPY_COEF =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("entropy_coef"));
    public static final VarHandle VH_PPO_CFG_KL_COEF =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_coef"));
    public static final VarHandle VH_PPO_CFG_PPO_EPOCHS =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ppo_epochs"));
    public static final VarHandle VH_PPO_CFG_KL_KIND =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_kind"));
    public static final VarHandle VH_PPO_CFG_MAX_RESPONSE_LEN =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_response_len"));
    public static final VarHandle VH_PPO_CFG_WEIGHT_SYNC_EVERY =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));
    public static final VarHandle VH_PPO_CFG_USE_CACHED_REF =
            RL_PPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** {@code SynopRlDpoConfig}: 72 bytes, align 8. */
    public static final StructLayout RL_DPO_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("beta"),
            ValueLayout.JAVA_DOUBLE.withName("label_smoothing"),
            ValueLayout.JAVA_DOUBLE.withName("simpo_gamma"),
            ValueLayout.JAVA_DOUBLE.withName("orpo_lambda"),
            ValueLayout.JAVA_DOUBLE.withName("kto_desirable_w"),
            ValueLayout.JAVA_DOUBLE.withName("kto_undesirable_w"),
            ValueLayout.JAVA_INT.withName("algorithm"),
            ValueLayout.JAVA_BYTE.withName("length_normalize"),
            ValueLayout.JAVA_BYTE.withName("use_cached_ref"),
            MemoryLayout.paddingLayout(2)
    );

    public static final VarHandle VH_DPO_CFG_LR =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_DPO_CFG_MAX_GRAD_NORM =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_DPO_CFG_BETA =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta"));
    public static final VarHandle VH_DPO_CFG_LABEL_SMOOTHING =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("label_smoothing"));
    public static final VarHandle VH_DPO_CFG_SIMPO_GAMMA =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("simpo_gamma"));
    public static final VarHandle VH_DPO_CFG_ORPO_LAMBDA =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("orpo_lambda"));
    public static final VarHandle VH_DPO_CFG_KTO_DESIRABLE_W =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kto_desirable_w"));
    public static final VarHandle VH_DPO_CFG_KTO_UNDESIRABLE_W =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kto_undesirable_w"));
    public static final VarHandle VH_DPO_CFG_ALGORITHM =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("algorithm"));
    public static final VarHandle VH_DPO_CFG_LENGTH_NORMALIZE =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("length_normalize"));
    public static final VarHandle VH_DPO_CFG_USE_CACHED_REF =
            RL_DPO_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_cached_ref"));

    /** {@code SynopRlSftConfig}: 24 bytes, align 8. */
    public static final StructLayout RL_SFT_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_BYTE.withName("completion_only"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_SFT_CFG_LR =
            RL_SFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_SFT_CFG_MAX_GRAD_NORM =
            RL_SFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_SFT_CFG_COMPLETION_ONLY =
            RL_SFT_CONFIG_LAYOUT.varHandle(PathElement.groupElement("completion_only"));

    /** {@code SynopRlOpdConfig}: 72 bytes, align 8. */
    public static final StructLayout RL_OPD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("distill_weight"),
            ValueLayout.JAVA_DOUBLE.withName("rl_weight"),
            ValueLayout.JAVA_DOUBLE.withName("clip_range"),
            ValueLayout.JAVA_DOUBLE.withName("jsd_beta"),
            ValueLayout.JAVA_DOUBLE.withName("skew_alpha"),
            ValueLayout.JAVA_INT.withName("group_size"),
            ValueLayout.JAVA_INT.withName("opd_kind"),
            ValueLayout.JAVA_INT.withName("max_response_len"),
            ValueLayout.JAVA_INT.withName("weight_sync_every")
    );

    public static final VarHandle VH_OPD_CFG_LR =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_OPD_CFG_MAX_GRAD_NORM =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_OPD_CFG_DISTILL_WEIGHT =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("distill_weight"));
    public static final VarHandle VH_OPD_CFG_RL_WEIGHT =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("rl_weight"));
    public static final VarHandle VH_OPD_CFG_CLIP_RANGE =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_range"));
    public static final VarHandle VH_OPD_CFG_JSD_BETA =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("jsd_beta"));
    public static final VarHandle VH_OPD_CFG_SKEW_ALPHA =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("skew_alpha"));
    public static final VarHandle VH_OPD_CFG_GROUP_SIZE =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("group_size"));
    public static final VarHandle VH_OPD_CFG_OPD_KIND =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("opd_kind"));
    public static final VarHandle VH_OPD_CFG_MAX_RESPONSE_LEN =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_response_len"));
    public static final VarHandle VH_OPD_CFG_WEIGHT_SYNC_EVERY =
            RL_OPD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_sync_every"));

    /** {@code SynopRlRewardConfig}: 24 bytes, align 8. */
    public static final StructLayout RL_REWARD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("learning_rate"),
            ValueLayout.JAVA_DOUBLE.withName("max_grad_norm"),
            ValueLayout.JAVA_DOUBLE.withName("margin")
    );

    public static final VarHandle VH_REW_CFG_LR =
            RL_REWARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("learning_rate"));
    public static final VarHandle VH_REW_CFG_MAX_GRAD_NORM =
            RL_REWARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_grad_norm"));
    public static final VarHandle VH_REW_CFG_MARGIN =
            RL_REWARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("margin"));

    /** {@code SynopRlCalibratedLossResult}: 80 bytes, align 8. */
    public static final StructLayout RL_CALIBRATED_LOSS_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("total_loss"),
            ValueLayout.JAVA_DOUBLE.withName("scoring_loss"),
            ValueLayout.JAVA_DOUBLE.withName("nll"),
            ValueLayout.JAVA_DOUBLE.withName("brier"),
            ValueLayout.JAVA_DOUBLE.withName("spherical"),
            ValueLayout.JAVA_DOUBLE.withName("margin_loss"),
            ValueLayout.JAVA_DOUBLE.withName("kl_anchor"),
            ValueLayout.JAVA_DOUBLE.withName("confidence"),
            ValueLayout.JAVA_LONG.withName("predicted_class"),
            ValueLayout.JAVA_BYTE.withName("is_correct"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_CAL_TOTAL_LOSS =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_loss"));
    public static final VarHandle VH_CAL_SCORING_LOSS =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("scoring_loss"));
    public static final VarHandle VH_CAL_NLL =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("nll"));
    public static final VarHandle VH_CAL_BRIER =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("brier"));
    public static final VarHandle VH_CAL_SPHERICAL =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("spherical"));
    public static final VarHandle VH_CAL_MARGIN_LOSS =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("margin_loss"));
    public static final VarHandle VH_CAL_KL_ANCHOR =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("kl_anchor"));
    public static final VarHandle VH_CAL_CONFIDENCE =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("confidence"));
    public static final VarHandle VH_CAL_PREDICTED_CLASS =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("predicted_class"));
    public static final VarHandle VH_CAL_IS_CORRECT =
            RL_CALIBRATED_LOSS_RESULT_LAYOUT.varHandle(PathElement.groupElement("is_correct"));

    /** {@code SynopDepthDistillationResult}: 56 bytes, align 8. */
    public static final StructLayout DEPTH_DISTILLATION_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("kl_loss"),
            ValueLayout.JAVA_DOUBLE.withName("ce_loss"),
            ValueLayout.JAVA_DOUBLE.withName("anchor_kl_loss"),
            ValueLayout.JAVA_DOUBLE.withName("total_loss"),
            ValueLayout.JAVA_DOUBLE.withName("self_spec_accept_prob"),
            ValueLayout.JAVA_INT.withName("student_depth"),
            ValueLayout.JAVA_INT.withName("teacher_depth"),
            ValueLayout.JAVA_BYTE.withName("teacher_student_top1_match"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_DD_KL_LOSS =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("kl_loss"));
    public static final VarHandle VH_DD_CE_LOSS =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("ce_loss"));
    public static final VarHandle VH_DD_ANCHOR_KL_LOSS =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("anchor_kl_loss"));
    public static final VarHandle VH_DD_TOTAL_LOSS =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_loss"));
    public static final VarHandle VH_DD_SELF_SPEC_ACCEPT_PROB =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("self_spec_accept_prob"));
    public static final VarHandle VH_DD_STUDENT_DEPTH =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("student_depth"));
    public static final VarHandle VH_DD_TEACHER_DEPTH =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("teacher_depth"));
    public static final VarHandle VH_DD_TEACHER_STUDENT_TOP1_MATCH =
            DEPTH_DISTILLATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("teacher_student_top1_match"));

    /** {@code SynopMeanFlowResult}: 64 bytes, align 8. */
    public static final StructLayout MEAN_FLOW_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("r"),
            ValueLayout.JAVA_DOUBLE.withName("t"),
            ValueLayout.JAVA_DOUBLE.withName("interval_span"),
            ValueLayout.JAVA_DOUBLE.withName("adaptive_weight"),
            ValueLayout.JAVA_DOUBLE.withName("mse_loss"),
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("effective_potential_loss"),
            ValueLayout.JAVA_DOUBLE.withName("one_step_nfe_residual")
    );

    public static final VarHandle VH_MF_R =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("r"));
    public static final VarHandle VH_MF_T =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("t"));
    public static final VarHandle VH_MF_INTERVAL_SPAN =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("interval_span"));
    public static final VarHandle VH_MF_ADAPTIVE_WEIGHT =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("adaptive_weight"));
    public static final VarHandle VH_MF_MSE_LOSS =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("mse_loss"));
    public static final VarHandle VH_MF_LOSS =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_MF_EFFECTIVE_POTENTIAL_LOSS =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("effective_potential_loss"));
    public static final VarHandle VH_MF_ONE_STEP_NFE_RESIDUAL =
            MEAN_FLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("one_step_nfe_residual"));

    /** {@code SynopShortcutScfmResult}: 48 bytes, align 8. */
    public static final StructLayout SHORTCUT_SCFM_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("t"),
            ValueLayout.JAVA_DOUBLE.withName("step_size_d"),
            ValueLayout.JAVA_DOUBLE.withName("sc_loss"),
            ValueLayout.JAVA_DOUBLE.withName("fm_loss"),
            ValueLayout.JAVA_DOUBLE.withName("cumulative_loss"),
            ValueLayout.JAVA_DOUBLE.withName("total_loss")
    );

    public static final VarHandle VH_SCFM_T =
            SHORTCUT_SCFM_RESULT_LAYOUT.varHandle(PathElement.groupElement("t"));
    public static final VarHandle VH_SCFM_STEP_SIZE_D =
            SHORTCUT_SCFM_RESULT_LAYOUT.varHandle(PathElement.groupElement("step_size_d"));
    public static final VarHandle VH_SCFM_SC_LOSS =
            SHORTCUT_SCFM_RESULT_LAYOUT.varHandle(PathElement.groupElement("sc_loss"));
    public static final VarHandle VH_SCFM_FM_LOSS =
            SHORTCUT_SCFM_RESULT_LAYOUT.varHandle(PathElement.groupElement("fm_loss"));
    public static final VarHandle VH_SCFM_CUMULATIVE_LOSS =
            SHORTCUT_SCFM_RESULT_LAYOUT.varHandle(PathElement.groupElement("cumulative_loss"));
    public static final VarHandle VH_SCFM_TOTAL_LOSS =
            SHORTCUT_SCFM_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_loss"));

    /** {@code SynopGrpoGuardConfig}: 40 bytes, align 8. */
    public static final StructLayout GRPO_GUARD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("target_std"),
            ValueLayout.JAVA_DOUBLE.withName("variance_eps"),
            ValueLayout.JAVA_DOUBLE.withName("eps_low"),
            ValueLayout.JAVA_DOUBLE.withName("eps_high"),
            ValueLayout.JAVA_BYTE.withName("center_log_ratios"),
            ValueLayout.JAVA_BYTE.withName("always_normalize"),
            MemoryLayout.paddingLayout(6)
    );

    public static final VarHandle VH_GG_CFG_TARGET_STD =
            GRPO_GUARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("target_std"));
    public static final VarHandle VH_GG_CFG_VARIANCE_EPS =
            GRPO_GUARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("variance_eps"));
    public static final VarHandle VH_GG_CFG_EPS_LOW =
            GRPO_GUARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps_low"));
    public static final VarHandle VH_GG_CFG_EPS_HIGH =
            GRPO_GUARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps_high"));
    public static final VarHandle VH_GG_CFG_CENTER_LOG_RATIOS =
            GRPO_GUARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("center_log_ratios"));
    public static final VarHandle VH_GG_CFG_ALWAYS_NORMALIZE =
            GRPO_GUARD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("always_normalize"));

    /** {@code SynopGrpoGuardResult}: 32 bytes, align 8. */
    public static final StructLayout GRPO_GUARD_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("raw_mean"),
            ValueLayout.JAVA_DOUBLE.withName("raw_std"),
            ValueLayout.JAVA_DOUBLE.withName("normalization_scale"),
            ValueLayout.JAVA_DOUBLE.withName("clip_fraction")
    );

    public static final VarHandle VH_GG_RAW_MEAN =
            GRPO_GUARD_RESULT_LAYOUT.varHandle(PathElement.groupElement("raw_mean"));
    public static final VarHandle VH_GG_RAW_STD =
            GRPO_GUARD_RESULT_LAYOUT.varHandle(PathElement.groupElement("raw_std"));
    public static final VarHandle VH_GG_NORMALIZATION_SCALE =
            GRPO_GUARD_RESULT_LAYOUT.varHandle(PathElement.groupElement("normalization_scale"));
    public static final VarHandle VH_GG_CLIP_FRACTION =
            GRPO_GUARD_RESULT_LAYOUT.varHandle(PathElement.groupElement("clip_fraction"));

    /** {@code SynopReinFlowConfig}: 56 bytes, align 8. */
    public static final StructLayout REINFLOW_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("clip_low"),
            ValueLayout.JAVA_DOUBLE.withName("clip_high"),
            ValueLayout.JAVA_DOUBLE.withName("entropy_coef"),
            ValueLayout.JAVA_DOUBLE.withName("kl_beta"),
            ValueLayout.JAVA_DOUBLE.withName("min_log_sigma"),
            ValueLayout.JAVA_DOUBLE.withName("max_log_sigma"),
            ValueLayout.JAVA_INT.withName("kl_kind"),
            ValueLayout.JAVA_BYTE.withName("use_dr_grpo"),
            MemoryLayout.paddingLayout(3)
    );

    public static final VarHandle VH_RF_CFG_CLIP_LOW =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_low"));
    public static final VarHandle VH_RF_CFG_CLIP_HIGH =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_high"));
    public static final VarHandle VH_RF_CFG_ENTROPY_COEF =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("entropy_coef"));
    public static final VarHandle VH_RF_CFG_KL_BETA =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_beta"));
    public static final VarHandle VH_RF_CFG_MIN_LOG_SIGMA =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("min_log_sigma"));
    public static final VarHandle VH_RF_CFG_MAX_LOG_SIGMA =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_log_sigma"));
    public static final VarHandle VH_RF_CFG_KL_KIND =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("kl_kind"));
    public static final VarHandle VH_RF_CFG_USE_DR_GRPO =
            REINFLOW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("use_dr_grpo"));

    /** {@code SynopReinFlowResult}: 64 bytes, align 8. */
    public static final StructLayout REINFLOW_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("total_log_prob"),
            ValueLayout.JAVA_DOUBLE.withName("importance_ratio"),
            ValueLayout.JAVA_DOUBLE.withName("policy_loss"),
            ValueLayout.JAVA_DOUBLE.withName("entropy"),
            ValueLayout.JAVA_DOUBLE.withName("kl_loss"),
            ValueLayout.JAVA_DOUBLE.withName("approx_kl"),
            ValueLayout.JAVA_DOUBLE.withName("total_loss"),
            ValueLayout.JAVA_BYTE.withName("clipped"),
            MemoryLayout.paddingLayout(7)
    );

    public static final VarHandle VH_RF_TOTAL_LOG_PROB =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_log_prob"));
    public static final VarHandle VH_RF_IMPORTANCE_RATIO =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("importance_ratio"));
    public static final VarHandle VH_RF_POLICY_LOSS =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("policy_loss"));
    public static final VarHandle VH_RF_ENTROPY =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("entropy"));
    public static final VarHandle VH_RF_KL_LOSS =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("kl_loss"));
    public static final VarHandle VH_RF_APPROX_KL =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("approx_kl"));
    public static final VarHandle VH_RF_TOTAL_LOSS =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_loss"));
    public static final VarHandle VH_RF_CLIPPED =
            REINFLOW_RESULT_LAYOUT.varHandle(PathElement.groupElement("clipped"));

    /** {@code SynopFqlConfig}: 40 bytes, align 8. */
    public static final StructLayout FQL_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("gamma"),
            ValueLayout.JAVA_DOUBLE.withName("alpha_distill"),
            ValueLayout.JAVA_DOUBLE.withName("bc_weight"),
            ValueLayout.JAVA_DOUBLE.withName("critic_weight"),
            ValueLayout.JAVA_DOUBLE.withName("actor_weight")
    );

    public static final VarHandle VH_FQL_CFG_GAMMA =
            FQL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("gamma"));
    public static final VarHandle VH_FQL_CFG_ALPHA_DISTILL =
            FQL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("alpha_distill"));
    public static final VarHandle VH_FQL_CFG_BC_WEIGHT =
            FQL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("bc_weight"));
    public static final VarHandle VH_FQL_CFG_CRITIC_WEIGHT =
            FQL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("critic_weight"));
    public static final VarHandle VH_FQL_CFG_ACTOR_WEIGHT =
            FQL_CONFIG_LAYOUT.varHandle(PathElement.groupElement("actor_weight"));

    /** {@code SynopFqlResult}: 64 bytes, align 8. */
    public static final StructLayout FQL_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("bc_loss"),
            ValueLayout.JAVA_DOUBLE.withName("td_target"),
            ValueLayout.JAVA_DOUBLE.withName("td_error"),
            ValueLayout.JAVA_DOUBLE.withName("critic_loss"),
            ValueLayout.JAVA_DOUBLE.withName("distill_mse"),
            ValueLayout.JAVA_DOUBLE.withName("actor_loss"),
            ValueLayout.JAVA_DOUBLE.withName("total_loss"),
            ValueLayout.JAVA_DOUBLE.withName("d_q_pred")
    );

    public static final VarHandle VH_FQL_BC_LOSS =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("bc_loss"));
    public static final VarHandle VH_FQL_TD_TARGET =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("td_target"));
    public static final VarHandle VH_FQL_TD_ERROR =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("td_error"));
    public static final VarHandle VH_FQL_CRITIC_LOSS =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("critic_loss"));
    public static final VarHandle VH_FQL_DISTILL_MSE =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("distill_mse"));
    public static final VarHandle VH_FQL_ACTOR_LOSS =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("actor_loss"));
    public static final VarHandle VH_FQL_TOTAL_LOSS =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("total_loss"));
    public static final VarHandle VH_FQL_D_Q_PRED =
            FQL_RESULT_LAYOUT.varHandle(PathElement.groupElement("d_q_pred"));

    // =========================================================================
    // Shared Descriptors
    // =========================================================================

    private static final FunctionDescriptor OUT_ONLY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS);

    private static final FunctionDescriptor FREE_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);

    private static final FunctionDescriptor HANDLE_OUT_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    private static final FunctionDescriptor REPLAY_PUSH_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.JAVA_BOOLEAN,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT);

    private static final FunctionDescriptor REPLAY_SAMPLE_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    private static final FunctionDescriptor REPLAY_COPY_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG);

    private static final FunctionDescriptor PROMPT_TRAINER_STEP_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS);

    // =========================================================================
    // 1. Advantages & Returns (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_GRPO_ADVANTAGES = SynopNativeLib.downcall(
            "synop_rl_grpo_advantages",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_RLOO_ADVANTAGES = SynopNativeLib.downcall(
            "synop_rl_rloo_advantages",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GAE_ADVANTAGES = SynopNativeLib.downcall(
            "synop_rl_gae_advantages",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_MONTE_CARLO_RETURNS = SynopNativeLib.downcall(
            "synop_rl_monte_carlo_returns",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_N_STEP_TD_TARGETS = SynopNativeLib.downcall(
            "synop_rl_n_step_td_targets",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. Policy / Preference / LLM / SFT / Reward Modeling (8 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_KL_DIVERGENCE = SynopNativeLib.downcall(
            "synop_rl_kl_divergence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_PPO_CLIP_LOSS = SynopNativeLib.downcall(
            "synop_rl_ppo_clip_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GRPO_LOSS_EX = SynopNativeLib.downcall(
            "synop_rl_grpo_loss_ex",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SFT_MASKED_CE_LOSS = SynopNativeLib.downcall(
            "synop_rl_sft_masked_ce_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DPO_LOSS = SynopNativeLib.downcall(
            "synop_rl_dpo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_KTO_LOSS = SynopNativeLib.downcall(
            "synop_rl_kto_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_ORPO_LOSS = SynopNativeLib.downcall(
            "synop_rl_orpo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_BRADLEY_TERRY_REWARD_LOSS = SynopNativeLib.downcall(
            "synop_rl_bradley_terry_reward_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. On-Policy Distillation (OPD / GKD) (2 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_OPD_DIVERGENCE_LOSS_EX = SynopNativeLib.downcall(
            "synop_rl_opd_divergence_loss_ex",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_OPD_HYBRID_ADVANTAGE = SynopNativeLib.downcall(
            "synop_rl_opd_hybrid_advantage",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM) (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_DMD_SCORE_MATCHING_GRAD = SynopNativeLib.downcall(
            "synop_rl_dmd_score_matching_grad",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_FAKE_SCORE_DENOISING_LOSS = SynopNativeLib.downcall(
            "synop_rl_fake_score_denoising_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DMD2_GAN_CRITIC_LOSS = SynopNativeLib.downcall(
            "synop_rl_dmd2_gan_critic_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DMD2_GAN_GENERATOR_LOSS = SynopNativeLib.downcall(
            "synop_rl_dmd2_gan_generator_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DMD_REGRESSION_ANCHOR_LOSS = SynopNativeLib.downcall(
            "synop_rl_dmd_regression_anchor_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SCM_CONSISTENCY_LOSS = SynopNativeLib.downcall(
            "synop_rl_scm_consistency_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Image / Video Diffusion & Flow RL + Audio LM RL (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_DDPO_FLOW_GRPO_LOSS = SynopNativeLib.downcall(
            "synop_rl_ddpo_flow_grpo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DIFFUSION_DPO_LOSS = SynopNativeLib.downcall(
            "synop_rl_diffusion_dpo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_REFL_DIRECT_REWARD_LOSS = SynopNativeLib.downcall(
            "synop_rl_refl_direct_reward_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_VIDEO_TEMPORAL_CONSISTENCY_LOSS = SynopNativeLib.downcall(
            "synop_rl_video_temporal_consistency_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_RVQ_MULTI_CODEBOOK_GRPO_LOSS = SynopNativeLib.downcall(
            "synop_rl_rvq_multi_codebook_grpo_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_AUDIO_TEXT_ALIGNMENT_LOSS = SynopNativeLib.downcall(
            "synop_rl_audio_text_alignment_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Classic Control / Offline / World Model (DreamerV3) RL (11 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_SAC_CRITIC_LOSS = SynopNativeLib.downcall(
            "synop_rl_sac_critic_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SAC_ACTOR_LOSS = SynopNativeLib.downcall(
            "synop_rl_sac_actor_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SAC_ALPHA_LOSS = SynopNativeLib.downcall(
            "synop_rl_sac_alpha_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_TD3_ACTOR_LOSS = SynopNativeLib.downcall(
            "synop_rl_td3_actor_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DOUBLE_DQN_HUBER_LOSS = SynopNativeLib.downcall(
            "synop_rl_double_dqn_huber_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_CQL_CONSERVATIVE_PENALTY = SynopNativeLib.downcall(
            "synop_rl_cql_conservative_penalty",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_IQL_EXPECTILE_LOSS = SynopNativeLib.downcall(
            "synop_rl_iql_expectile_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DREAMER_LAMBDA_RETURNS = SynopNativeLib.downcall(
            "synop_rl_dreamer_lambda_returns",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_WORLD_DYNAMICS_KL_LOSS = SynopNativeLib.downcall(
            "synop_rl_world_dynamics_kl_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SYMLOG = SynopNativeLib.downcall(
            "synop_rl_symlog",
            FunctionDescriptor.of(ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE));

    public static final MethodHandle SYNOP_RL_SYMEXP = SynopNativeLib.downcall(
            "synop_rl_symexp",
            FunctionDescriptor.of(ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE));

    // =========================================================================
    // 7. Replay Buffers (20 functions: Uniform 6 + Prioritized 8 + Batch 6)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_UNIFORM_REPLAY_NEW = SynopNativeLib.downcall(
            "synop_rl_uniform_replay_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_UNIFORM_REPLAY_FREE =
            SynopNativeLib.downcall("synop_rl_uniform_replay_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_UNIFORM_REPLAY_CAPACITY =
            SynopNativeLib.downcall("synop_rl_uniform_replay_capacity", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_UNIFORM_REPLAY_LEN =
            SynopNativeLib.downcall("synop_rl_uniform_replay_len", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_UNIFORM_REPLAY_PUSH =
            SynopNativeLib.downcall("synop_rl_uniform_replay_push", REPLAY_PUSH_DESC);

    public static final MethodHandle SYNOP_RL_UNIFORM_REPLAY_SAMPLE =
            SynopNativeLib.downcall("synop_rl_uniform_replay_sample", REPLAY_SAMPLE_DESC);

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_NEW = SynopNativeLib.downcall(
            "synop_rl_prioritized_replay_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_FREE =
            SynopNativeLib.downcall("synop_rl_prioritized_replay_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_CAPACITY =
            SynopNativeLib.downcall("synop_rl_prioritized_replay_capacity", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_LEN =
            SynopNativeLib.downcall("synop_rl_prioritized_replay_len", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_SET_BETA = SynopNativeLib.downcall(
            "synop_rl_prioritized_replay_set_beta",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_DOUBLE));

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_PUSH =
            SynopNativeLib.downcall("synop_rl_prioritized_replay_push", REPLAY_PUSH_DESC);

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_SAMPLE =
            SynopNativeLib.downcall("synop_rl_prioritized_replay_sample", REPLAY_SAMPLE_DESC);

    public static final MethodHandle SYNOP_RL_PRIORITIZED_REPLAY_UPDATE_PRIORITIES = SynopNativeLib.downcall(
            "synop_rl_prioritized_replay_update_priorities",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_RL_REPLAY_BATCH_FREE =
            SynopNativeLib.downcall("synop_rl_replay_batch_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_REPLAY_BATCH_LEN =
            SynopNativeLib.downcall("synop_rl_replay_batch_len", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_REPLAY_BATCH_ITEM_INFO = SynopNativeLib.downcall(
            "synop_rl_replay_batch_item_info",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_REPLAY_BATCH_COPY_OBS =
            SynopNativeLib.downcall("synop_rl_replay_batch_copy_obs", REPLAY_COPY_DESC);

    public static final MethodHandle SYNOP_RL_REPLAY_BATCH_COPY_ACTION =
            SynopNativeLib.downcall("synop_rl_replay_batch_copy_action", REPLAY_COPY_DESC);

    public static final MethodHandle SYNOP_RL_REPLAY_BATCH_COPY_NEXT_OBS =
            SynopNativeLib.downcall("synop_rl_replay_batch_copy_next_obs", REPLAY_COPY_DESC);

    // =========================================================================
    // 8. Full 141-Symbol RL Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_CATALOG =
            SynopNativeLib.downcall("synop_rl_catalog", OUT_ONLY_DESC);

    // =========================================================================
    // 9. Live Estimators & Adapters (29 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_GRPO_NORMALIZER_NEW = SynopNativeLib.downcall(
            "synop_rl_grpo_normalizer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GRPO_NORMALIZER_FREE =
            SynopNativeLib.downcall("synop_rl_grpo_normalizer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_GRPO_NORMALIZER_COMPUTE = SynopNativeLib.downcall(
            "synop_rl_grpo_normalizer_compute",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_RLOO_ESTIMATOR_NEW =
            SynopNativeLib.downcall("synop_rl_rloo_estimator_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_RL_RLOO_ESTIMATOR_FREE =
            SynopNativeLib.downcall("synop_rl_rloo_estimator_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_RLOO_ESTIMATOR_COMPUTE = SynopNativeLib.downcall(
            "synop_rl_rloo_estimator_compute",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GAE_ESTIMATOR_NEW = SynopNativeLib.downcall(
            "synop_rl_gae_estimator_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GAE_ESTIMATOR_FREE =
            SynopNativeLib.downcall("synop_rl_gae_estimator_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_GAE_ESTIMATOR_COMPUTE = SynopNativeLib.downcall(
            "synop_rl_gae_estimator_compute",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_NOOP_WEIGHT_SYNC_NEW =
            SynopNativeLib.downcall("synop_rl_noop_weight_sync_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_RL_NOOP_WEIGHT_SYNC_FREE =
            SynopNativeLib.downcall("synop_rl_noop_weight_sync_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_NOOP_WEIGHT_SYNC_SYNC = SynopNativeLib.downcall(
            "synop_rl_noop_weight_sync_sync",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_CACHED_REF_POLICY_NEW =
            SynopNativeLib.downcall("synop_rl_cached_ref_policy_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_RL_CACHED_REF_POLICY_FREE =
            SynopNativeLib.downcall("synop_rl_cached_ref_policy_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_CACHED_REF_POLICY_INSERT_TOKEN_SAMPLE = SynopNativeLib.downcall(
            "synop_rl_cached_ref_policy_insert_token_sample",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_RL_CACHED_REF_POLICY_LEN =
            SynopNativeLib.downcall("synop_rl_cached_ref_policy_len", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_CACHED_REF_POLICY_LOOKUP = SynopNativeLib.downcall(
            "synop_rl_cached_ref_policy_lookup",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_COMPOSITE_REWARD_NEW =
            SynopNativeLib.downcall("synop_rl_composite_reward_new", OUT_ONLY_DESC);

    public static final MethodHandle SYNOP_RL_COMPOSITE_REWARD_FREE =
            SynopNativeLib.downcall("synop_rl_composite_reward_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_COMPOSITE_REWARD_LEN =
            SynopNativeLib.downcall("synop_rl_composite_reward_len", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_COMPOSITE_REWARD_ADD_FN = SynopNativeLib.downcall(
            "synop_rl_composite_reward_add_fn",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_COMPOSITE_REWARD_SCORE_TOKENS = SynopNativeLib.downcall(
            "synop_rl_composite_reward_score_tokens",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_NEW = SynopNativeLib.downcall(
            "synop_rl_sync_vec_env_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_FREE =
            SynopNativeLib.downcall("synop_rl_sync_vec_env_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_NUM_ENVS =
            SynopNativeLib.downcall("synop_rl_sync_vec_env_num_envs", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_OBS_DIM =
            SynopNativeLib.downcall("synop_rl_sync_vec_env_obs_dim", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_ACTION_DIM =
            SynopNativeLib.downcall("synop_rl_sync_vec_env_action_dim", HANDLE_OUT_DESC);

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_RESET_ALL = SynopNativeLib.downcall(
            "synop_rl_sync_vec_env_reset_all",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_RL_SYNC_VEC_ENV_STEP_ALL = SynopNativeLib.downcall(
            "synop_rl_sync_vec_env_step_all",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    // =========================================================================
    // 10. Live Callback-Bridged RL Trainers (19 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_GRPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_grpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GRPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_grpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_GRPO_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_grpo_trainer_step", PROMPT_TRAINER_STEP_DESC);

    public static final MethodHandle SYNOP_RL_PPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_ppo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_PPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_ppo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_PPO_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_ppo_trainer_step", PROMPT_TRAINER_STEP_DESC);

    public static final MethodHandle SYNOP_RL_DPO_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_dpo_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DPO_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_dpo_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_DPO_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_dpo_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_DPO_TRAINER_KTO_STEP = SynopNativeLib.downcall(
            "synop_rl_dpo_trainer_kto_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SFT_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_sft_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_SFT_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_sft_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_SFT_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_sft_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_OPD_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_opd_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_OPD_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_opd_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_OPD_TRAINER_STEP =
            SynopNativeLib.downcall("synop_rl_opd_trainer_step", PROMPT_TRAINER_STEP_DESC);

    public static final MethodHandle SYNOP_RL_REWARD_TRAINER_NEW = SynopNativeLib.downcall(
            "synop_rl_reward_trainer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_REWARD_TRAINER_FREE =
            SynopNativeLib.downcall("synop_rl_reward_trainer_free", FREE_DESC);

    public static final MethodHandle SYNOP_RL_REWARD_TRAINER_STEP = SynopNativeLib.downcall(
            "synop_rl_reward_trainer_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 11. RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO) (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_RL_CALIBRATED_DECISION_LOSS = SynopNativeLib.downcall(
            "synop_rl_calibrated_decision_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_RLCD_REWARD = SynopNativeLib.downcall(
            "synop_rl_rlcd_reward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_PPO_CLIP_LOSS_MASKED = SynopNativeLib.downcall(
            "synop_rl_ppo_clip_loss_masked",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_CISPO_LOSS_MASKED = SynopNativeLib.downcall(
            "synop_rl_cispo_loss_masked",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_RL_GSPO_LOSS_MASKED = SynopNativeLib.downcall(
            "synop_rl_gspo_loss_masked",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 12. Model-Agnostic Elastic Depth Distillation (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_DISTILL_DEPTH_STEP = SynopNativeLib.downcall(
            "synop_distill_depth_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 13. Multimodal & Physical AI Distillation / RL Primitives (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_MEAN_FLOW_STEP = SynopNativeLib.downcall(
            "synop_mean_flow_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SHORTCUT_SCFM_STEP = SynopNativeLib.downcall(
            "synop_shortcut_scfm_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GRPO_GUARD_REGULATED_RATIO = SynopNativeLib.downcall(
            "synop_grpo_guard_regulated_ratio",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_NEGATIVE_WER_REWARD = SynopNativeLib.downcall(
            "synop_negative_wer_reward",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_REINFLOW_STEP_LOSS = SynopNativeLib.downcall(
            "synop_reinflow_step_loss",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_FQL_STEP = SynopNativeLib.downcall(
            "synop_fql_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));
}
