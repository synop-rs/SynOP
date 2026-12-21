package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_inspect.h} (22 C99 POD structs, 76 functions).
 */
public final class NativeInspect {
    private NativeInspect() {}

    // =========================================================================
    // Fixed-Width Enum & Bitmask Constants (matching synop_c_inspect.h)
    // =========================================================================

    public static final byte SYNOP_GRAD_STAGE_PRE_SYNC = 0;
    public static final byte SYNOP_GRAD_STAGE_POST_SYNC = 1;

    public static final byte SYNOP_SEVERITY_INFO = 0;
    public static final byte SYNOP_SEVERITY_WARN = 1;
    public static final byte SYNOP_SEVERITY_CRITICAL = 2;

    public static final byte SYNOP_PROBE_POINT_FORWARD = 0;
    public static final byte SYNOP_PROBE_POINT_BACKWARD_PRE_SYNC = 1;
    public static final byte SYNOP_PROBE_POINT_BACKWARD_POST_SYNC = 2;
    public static final byte SYNOP_PROBE_POINT_PARAM_SNAPSHOT = 3;
    public static final byte SYNOP_PROBE_POINT_STEP_BOUNDARY = 4;

    public static final long SYNOP_PROBE_SIG_EMPTY = 0L;
    public static final long SYNOP_PROBE_SIG_FORWARD_TAP = 1L << 0;
    public static final long SYNOP_PROBE_SIG_GRAD_PRE_SYNC = 1L << 1;
    public static final long SYNOP_PROBE_SIG_GRAD_POST_SYNC = 1L << 2;
    public static final long SYNOP_PROBE_SIG_PARAM_GEOMETRY = 1L << 3;
    public static final long SYNOP_PROBE_SIG_QUANT_SHADOW = 1L << 4;
    public static final long SYNOP_PROBE_SIG_HIGHER_ORDER = 1L << 5;
    public static final long SYNOP_PROBE_SIG_HW_TELEMETRY = 1L << 6;

    // =========================================================================
    // C99 POD Struct Layouts (22/22 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** 1. {@code SynopNonFiniteCounts}: 16 bytes, align 8. */
    public static final StructLayout NON_FINITE_COUNTS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("nan_count"),
            ValueLayout.JAVA_LONG.withName("inf_count")
    );
    public static final VarHandle VH_NF_NAN_COUNT =
            NON_FINITE_COUNTS_LAYOUT.varHandle(PathElement.groupElement("nan_count"));
    public static final VarHandle VH_NF_INF_COUNT =
            NON_FINITE_COUNTS_LAYOUT.varHandle(PathElement.groupElement("inf_count"));

    /** 2. {@code SynopParamSpectralInfo}: 88 bytes, align 8. */
    public static final StructLayout PARAM_SPECTRAL_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("sigma_max"),
            ValueLayout.JAVA_DOUBLE.withName("sigma_min"),
            ValueLayout.JAVA_DOUBLE.withName("condition_number"),
            ValueLayout.JAVA_DOUBLE.withName("frobenius_norm"),
            ValueLayout.JAVA_DOUBLE.withName("stable_rank"),
            ValueLayout.JAVA_DOUBLE.withName("effective_rank"),
            ValueLayout.JAVA_DOUBLE.withName("orthogonality_error"),
            ValueLayout.JAVA_DOUBLE.withName("heavy_tail_alpha"),
            ValueLayout.JAVA_DOUBLE.withName("mp_lambda_plus"),
            ValueLayout.JAVA_INT.withName("path_id"),
            ValueLayout.JAVA_INT.withName("rows"),
            ValueLayout.JAVA_INT.withName("cols"),
            ValueLayout.JAVA_INT.withName("mp_outlier_count")
    );
    public static final VarHandle VH_SPEC_SIGMA_MAX = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("sigma_max"));
    public static final VarHandle VH_SPEC_SIGMA_MIN = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("sigma_min"));
    public static final VarHandle VH_SPEC_CONDITION_NUMBER = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("condition_number"));
    public static final VarHandle VH_SPEC_FROBENIUS_NORM = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("frobenius_norm"));
    public static final VarHandle VH_SPEC_STABLE_RANK = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("stable_rank"));
    public static final VarHandle VH_SPEC_EFFECTIVE_RANK = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("effective_rank"));
    public static final VarHandle VH_SPEC_ORTHOGONALITY_ERROR = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("orthogonality_error"));
    public static final VarHandle VH_SPEC_HEAVY_TAIL_ALPHA = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("heavy_tail_alpha"));
    public static final VarHandle VH_SPEC_MP_LAMBDA_PLUS = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("mp_lambda_plus"));
    public static final VarHandle VH_SPEC_PATH_ID = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final VarHandle VH_SPEC_ROWS = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("rows"));
    public static final VarHandle VH_SPEC_COLS = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("cols"));
    public static final VarHandle VH_SPEC_MP_OUTLIER_COUNT = PARAM_SPECTRAL_INFO_LAYOUT.varHandle(PathElement.groupElement("mp_outlier_count"));

    /** 3. {@code SynopParamDistributionInfo}: 88 bytes, align 8. */
    public static final StructLayout PARAM_DISTRIBUTION_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("numel"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_DOUBLE.withName("mean"),
            ValueLayout.JAVA_DOUBLE.withName("std_dev"),
            ValueLayout.JAVA_DOUBLE.withName("skewness"),
            ValueLayout.JAVA_DOUBLE.withName("excess_kurtosis"),
            ValueLayout.JAVA_DOUBLE.withName("l1_norm"),
            ValueLayout.JAVA_DOUBLE.withName("l2_norm"),
            ValueLayout.JAVA_DOUBLE.withName("linf_norm"),
            ValueLayout.JAVA_DOUBLE.withName("near_zero_ratio"),
            ValueLayout.JAVA_INT.withName("path_id"),
            ValueLayout.JAVA_INT.withName("dead_channels")
    );
    public static final VarHandle VH_DIST_NUMEL = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("numel"));
    public static final VarHandle VH_DIST_NON_FINITE_COUNT = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_DIST_MEAN = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("mean"));
    public static final VarHandle VH_DIST_STD_DEV = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("std_dev"));
    public static final VarHandle VH_DIST_SKEWNESS = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("skewness"));
    public static final VarHandle VH_DIST_EXCESS_KURTOSIS = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("excess_kurtosis"));
    public static final VarHandle VH_DIST_L1_NORM = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("l1_norm"));
    public static final VarHandle VH_DIST_L2_NORM = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("l2_norm"));
    public static final VarHandle VH_DIST_LINF_NORM = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("linf_norm"));
    public static final VarHandle VH_DIST_NEAR_ZERO_RATIO = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("near_zero_ratio"));
    public static final VarHandle VH_DIST_PATH_ID = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final VarHandle VH_DIST_DEAD_CHANNELS = PARAM_DISTRIBUTION_INFO_LAYOUT.varHandle(PathElement.groupElement("dead_channels"));

    /** 4. {@code SynopParamDeltaInfo}: 48 bytes, align 8. */
    public static final StructLayout PARAM_DELTA_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("step_a"),
            ValueLayout.JAVA_LONG.withName("step_b"),
            ValueLayout.JAVA_DOUBLE.withName("delta_fro_norm"),
            ValueLayout.JAVA_DOUBLE.withName("relative_update_ratio"),
            ValueLayout.JAVA_DOUBLE.withName("cosine_similarity"),
            ValueLayout.JAVA_INT.withName("path_id"),
            ValueLayout.JAVA_INT.withName("angle_count")
    );
    public static final VarHandle VH_DELTA_STEP_A = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("step_a"));
    public static final VarHandle VH_DELTA_STEP_B = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("step_b"));
    public static final VarHandle VH_DELTA_FRO_NORM = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("delta_fro_norm"));
    public static final VarHandle VH_DELTA_REL_UPDATE_RATIO = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("relative_update_ratio"));
    public static final VarHandle VH_DELTA_COSINE_SIM = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("cosine_similarity"));
    public static final VarHandle VH_DELTA_PATH_ID = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final VarHandle VH_DELTA_ANGLE_COUNT = PARAM_DELTA_INFO_LAYOUT.varHandle(PathElement.groupElement("angle_count"));

    /** 5. {@code SynopHessianSpectrumInfo}: 24 bytes, align 8. */
    public static final StructLayout HESSIAN_SPECTRUM_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("sharpness_lambda_max"),
            ValueLayout.JAVA_DOUBLE.withName("hutchinson_trace"),
            ValueLayout.JAVA_INT.withName("negative_curvature_count"),
            ValueLayout.JAVA_INT.withName("eigenvalue_count")
    );
    public static final VarHandle VH_HESS_LAMBDA_MAX = HESSIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("sharpness_lambda_max"));
    public static final VarHandle VH_HESS_TRACE = HESSIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("hutchinson_trace"));
    public static final VarHandle VH_HESS_NEG_CURVATURE_COUNT = HESSIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("negative_curvature_count"));
    public static final VarHandle VH_HESS_EIGENVALUE_COUNT = HESSIAN_SPECTRUM_INFO_LAYOUT.varHandle(PathElement.groupElement("eigenvalue_count"));

    /** 6. {@code SynopActivationStatsInfo}: 64 bytes, align 8. */
    public static final StructLayout ACTIVATION_STATS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("count"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_DOUBLE.withName("mean"),
            ValueLayout.JAVA_DOUBLE.withName("std_dev"),
            ValueLayout.JAVA_DOUBLE.withName("min_val"),
            ValueLayout.JAVA_DOUBLE.withName("max_val"),
            ValueLayout.JAVA_DOUBLE.withName("outlier_ratio"),
            ValueLayout.JAVA_INT.withName("path_id"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_ACT_COUNT = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("count"));
    public static final VarHandle VH_ACT_NON_FINITE_COUNT = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_ACT_MEAN = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("mean"));
    public static final VarHandle VH_ACT_STD_DEV = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("std_dev"));
    public static final VarHandle VH_ACT_MIN_VAL = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("min_val"));
    public static final VarHandle VH_ACT_MAX_VAL = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_val"));
    public static final VarHandle VH_ACT_OUTLIER_RATIO = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("outlier_ratio"));
    public static final VarHandle VH_ACT_PATH_ID = ACTIVATION_STATS_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));

    /** 7. {@code SynopChannelEqualizationInfo}: 24 bytes, align 4. */
    public static final StructLayout CHANNEL_EQUALIZATION_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("path_id"),
            ValueLayout.JAVA_INT.withName("guarded_zero_channels"),
            ValueLayout.JAVA_INT.withName("scale_count"),
            ValueLayout.JAVA_FLOAT.withName("migration_alpha"),
            ValueLayout.JAVA_FLOAT.withName("eps_guard"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_CEQ_PATH_ID = CHANNEL_EQUALIZATION_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final VarHandle VH_CEQ_GUARDED_ZERO = CHANNEL_EQUALIZATION_INFO_LAYOUT.varHandle(PathElement.groupElement("guarded_zero_channels"));
    public static final VarHandle VH_CEQ_SCALE_COUNT = CHANNEL_EQUALIZATION_INFO_LAYOUT.varHandle(PathElement.groupElement("scale_count"));
    public static final VarHandle VH_CEQ_MIGRATION_ALPHA = CHANNEL_EQUALIZATION_INFO_LAYOUT.varHandle(PathElement.groupElement("migration_alpha"));
    public static final VarHandle VH_CEQ_EPS_GUARD = CHANNEL_EQUALIZATION_INFO_LAYOUT.varHandle(PathElement.groupElement("eps_guard"));

    /** 8. {@code SynopGradConflictInfo}: 24 bytes, align 8. */
    public static final StructLayout GRAD_CONFLICT_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("cosine_similarity"),
            ValueLayout.JAVA_INT.withName("lhs_path_id"),
            ValueLayout.JAVA_INT.withName("rhs_path_id"),
            ValueLayout.JAVA_BYTE.withName("is_conflicting"),
            MemoryLayout.paddingLayout(7)
    );
    public static final VarHandle VH_GCONF_COSINE_SIM = GRAD_CONFLICT_INFO_LAYOUT.varHandle(PathElement.groupElement("cosine_similarity"));
    public static final VarHandle VH_GCONF_LHS_PATH_ID = GRAD_CONFLICT_INFO_LAYOUT.varHandle(PathElement.groupElement("lhs_path_id"));
    public static final VarHandle VH_GCONF_RHS_PATH_ID = GRAD_CONFLICT_INFO_LAYOUT.varHandle(PathElement.groupElement("rhs_path_id"));
    public static final VarHandle VH_GCONF_IS_CONFLICTING = GRAD_CONFLICT_INFO_LAYOUT.varHandle(PathElement.groupElement("is_conflicting"));

    /** 9. {@code SynopGradSnrInfo}: 40 bytes, align 8. */
    public static final StructLayout GRAD_SNR_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("mean_grad_l2"),
            ValueLayout.JAVA_DOUBLE.withName("noise_std_l2"),
            ValueLayout.JAVA_DOUBLE.withName("snr"),
            ValueLayout.JAVA_DOUBLE.withName("update_to_weight_ratio"),
            ValueLayout.JAVA_INT.withName("path_id"),
            ValueLayout.JAVA_INT.withName("sample_count")
    );
    public static final VarHandle VH_GSNR_MEAN_GRAD_L2 = GRAD_SNR_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_grad_l2"));
    public static final VarHandle VH_GSNR_NOISE_STD_L2 = GRAD_SNR_INFO_LAYOUT.varHandle(PathElement.groupElement("noise_std_l2"));
    public static final VarHandle VH_GSNR_SNR = GRAD_SNR_INFO_LAYOUT.varHandle(PathElement.groupElement("snr"));
    public static final VarHandle VH_GSNR_UPDATE_RATIO = GRAD_SNR_INFO_LAYOUT.varHandle(PathElement.groupElement("update_to_weight_ratio"));
    public static final VarHandle VH_GSNR_PATH_ID = GRAD_SNR_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final VarHandle VH_GSNR_SAMPLE_COUNT = GRAD_SNR_INFO_LAYOUT.varHandle(PathElement.groupElement("sample_count"));

    /** 10. {@code SynopLayerQuantMetricsInfo}: 48 bytes, align 8. */
    public static final StructLayout LAYER_QUANT_METRICS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("sqnr_db"),
            ValueLayout.JAVA_DOUBLE.withName("max_abs_err"),
            ValueLayout.JAVA_DOUBLE.withName("signal_energy"),
            ValueLayout.JAVA_DOUBLE.withName("noise_energy"),
            ValueLayout.JAVA_LONG.withName("sample_count"),
            ValueLayout.JAVA_INT.withName("path_id"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_LQM_SQNR_DB = LAYER_QUANT_METRICS_INFO_LAYOUT.varHandle(PathElement.groupElement("sqnr_db"));
    public static final VarHandle VH_LQM_MAX_ABS_ERR = LAYER_QUANT_METRICS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_abs_err"));
    public static final VarHandle VH_LQM_SIGNAL_ENERGY = LAYER_QUANT_METRICS_INFO_LAYOUT.varHandle(PathElement.groupElement("signal_energy"));
    public static final VarHandle VH_LQM_NOISE_ENERGY = LAYER_QUANT_METRICS_INFO_LAYOUT.varHandle(PathElement.groupElement("noise_energy"));
    public static final VarHandle VH_LQM_SAMPLE_COUNT = LAYER_QUANT_METRICS_INFO_LAYOUT.varHandle(PathElement.groupElement("sample_count"));
    public static final VarHandle VH_LQM_PATH_ID = LAYER_QUANT_METRICS_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));

    /** 11. {@code SynopQuantPathRecInfo}: 80 bytes, align 8. */
    public static final StructLayout QUANT_PATH_REC_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("measured_sqnr_db"),
            ValueLayout.JAVA_INT.withName("path_id"),
            MemoryLayout.paddingLayout(4),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("recommended_format")
    );
    public static final VarHandle VH_QREC_SQNR_DB = QUANT_PATH_REC_INFO_LAYOUT.varHandle(PathElement.groupElement("measured_sqnr_db"));
    public static final VarHandle VH_QREC_PATH_ID = QUANT_PATH_REC_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final long OFF_QREC_RECOMMENDED_FORMAT =
            QUANT_PATH_REC_INFO_LAYOUT.byteOffset(PathElement.groupElement("recommended_format"));

    /** 12. {@code SynopQuantRecommendationHeader}: 32 bytes, align 8. */
    public static final StructLayout QUANT_RECOMMENDATION_HEADER_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("report_epoch"),
            ValueLayout.JAVA_LONG.withName("fingerprint"),
            ValueLayout.JAVA_DOUBLE.withName("min_safe_sqnr_db"),
            ValueLayout.JAVA_INT.withName("recommendation_count"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_QHDR_REPORT_EPOCH = QUANT_RECOMMENDATION_HEADER_LAYOUT.varHandle(PathElement.groupElement("report_epoch"));
    public static final VarHandle VH_QHDR_FINGERPRINT = QUANT_RECOMMENDATION_HEADER_LAYOUT.varHandle(PathElement.groupElement("fingerprint"));
    public static final VarHandle VH_QHDR_MIN_SAFE_SQNR_DB = QUANT_RECOMMENDATION_HEADER_LAYOUT.varHandle(PathElement.groupElement("min_safe_sqnr_db"));
    public static final VarHandle VH_QHDR_REC_COUNT = QUANT_RECOMMENDATION_HEADER_LAYOUT.varHandle(PathElement.groupElement("recommendation_count"));

    /** 13. {@code SynopAttentionForensicsInfo}: 24 bytes, align 8. */
    public static final StructLayout ATTENTION_FORENSICS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("mean_entropy_nats"),
            ValueLayout.JAVA_DOUBLE.withName("sink_token_mass_pos0"),
            ValueLayout.JAVA_INT.withName("collapsed_head_count"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_ATTN_MEAN_ENTROPY = ATTENTION_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_entropy_nats"));
    public static final VarHandle VH_ATTN_SINK_MASS = ATTENTION_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("sink_token_mass_pos0"));
    public static final VarHandle VH_ATTN_COLLAPSED_HEADS = ATTENTION_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("collapsed_head_count"));

    /** 14. {@code SynopMoeRoutingForensicsInfo}: 24 bytes, align 8. */
    public static final StructLayout MOE_ROUTING_FORENSICS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("load_cv"),
            ValueLayout.JAVA_DOUBLE.withName("gini_coefficient"),
            ValueLayout.JAVA_INT.withName("num_experts"),
            ValueLayout.JAVA_INT.withName("dead_expert_count")
    );
    public static final VarHandle VH_MOE_LOAD_CV = MOE_ROUTING_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("load_cv"));
    public static final VarHandle VH_MOE_GINI = MOE_ROUTING_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("gini_coefficient"));
    public static final VarHandle VH_MOE_NUM_EXPERTS = MOE_ROUTING_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("num_experts"));
    public static final VarHandle VH_MOE_DEAD_EXPERTS = MOE_ROUTING_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("dead_expert_count"));

    /** 15. {@code SynopSpikeForensicsInfo}: 24 bytes, align 8. */
    public static final StructLayout SPIKE_FORENSICS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("mean_firing_rate"),
            ValueLayout.JAVA_DOUBLE.withName("silent_neuron_ratio"),
            ValueLayout.JAVA_DOUBLE.withName("saturated_neuron_ratio")
    );
    public static final VarHandle VH_SPIKE_FIRING_RATE = SPIKE_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_firing_rate"));
    public static final VarHandle VH_SPIKE_SILENT_RATIO = SPIKE_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("silent_neuron_ratio"));
    public static final VarHandle VH_SPIKE_SATURATED_RATIO = SPIKE_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("saturated_neuron_ratio"));

    /** 15b. {@code SynopLogitEntropyForensicsInfo}: 120 bytes, align 8, 0-pad. */
    public static final StructLayout LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("mean_entropy_nats"),
            ValueLayout.JAVA_DOUBLE.withName("min_entropy_nats"),
            ValueLayout.JAVA_DOUBLE.withName("max_entropy_nats"),
            ValueLayout.JAVA_DOUBLE.withName("normalized_entropy"),
            ValueLayout.JAVA_DOUBLE.withName("perplexity"),
            ValueLayout.JAVA_DOUBLE.withName("mean_top1_prob"),
            ValueLayout.JAVA_DOUBLE.withName("mean_top1_top2_margin"),
            ValueLayout.JAVA_DOUBLE.withName("max_abs_logit"),
            ValueLayout.JAVA_DOUBLE.withName("z_loss_mean"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_LONG.withName("overflow_risk_positions"),
            ValueLayout.JAVA_LONG.withName("low_entropy_positions"),
            ValueLayout.JAVA_LONG.withName("high_entropy_positions"),
            ValueLayout.JAVA_LONG.withName("num_positions"),
            ValueLayout.JAVA_LONG.withName("vocab_size")
    );
    public static final VarHandle VH_LOGIT_MEAN_ENT = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_entropy_nats"));
    public static final VarHandle VH_LOGIT_MIN_ENT = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("min_entropy_nats"));
    public static final VarHandle VH_LOGIT_MAX_ENT = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_entropy_nats"));
    public static final VarHandle VH_LOGIT_NORM_ENT = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("normalized_entropy"));
    public static final VarHandle VH_LOGIT_PPL = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("perplexity"));
    public static final VarHandle VH_LOGIT_TOP1_PROB = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_top1_prob"));
    public static final VarHandle VH_LOGIT_MARGIN = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("mean_top1_top2_margin"));
    public static final VarHandle VH_LOGIT_MAX_ABS = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("max_abs_logit"));
    public static final VarHandle VH_LOGIT_Z_LOSS = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("z_loss_mean"));
    public static final VarHandle VH_LOGIT_NON_FINITE = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_LOGIT_OVERFLOW_POS = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("overflow_risk_positions"));
    public static final VarHandle VH_LOGIT_LOW_ENT_POS = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("low_entropy_positions"));
    public static final VarHandle VH_LOGIT_HIGH_ENT_POS = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("high_entropy_positions"));
    public static final VarHandle VH_LOGIT_NUM_POS = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("num_positions"));
    public static final VarHandle VH_LOGIT_VOCAB_SIZE = LOGIT_ENTROPY_FORENSICS_INFO_LAYOUT.varHandle(PathElement.groupElement("vocab_size"));

    /** 16. {@code SynopHwTelemetrySampleInfo}: 40 bytes, align 8. */
    public static final StructLayout HW_TELEMETRY_SAMPLE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("timestamp_ns"),
            ValueLayout.JAVA_LONG.withName("allocated_bytes"),
            ValueLayout.JAVA_LONG.withName("peak_bytes"),
            ValueLayout.JAVA_LONG.withName("kernel_launches"),
            ValueLayout.JAVA_LONG.withName("elapsed_us")
    );
    public static final VarHandle VH_TEL_TIMESTAMP_NS = HW_TELEMETRY_SAMPLE_INFO_LAYOUT.varHandle(PathElement.groupElement("timestamp_ns"));
    public static final VarHandle VH_TEL_ALLOCATED_BYTES = HW_TELEMETRY_SAMPLE_INFO_LAYOUT.varHandle(PathElement.groupElement("allocated_bytes"));
    public static final VarHandle VH_TEL_PEAK_BYTES = HW_TELEMETRY_SAMPLE_INFO_LAYOUT.varHandle(PathElement.groupElement("peak_bytes"));
    public static final VarHandle VH_TEL_KERNEL_LAUNCHES = HW_TELEMETRY_SAMPLE_INFO_LAYOUT.varHandle(PathElement.groupElement("kernel_launches"));
    public static final VarHandle VH_TEL_ELAPSED_US = HW_TELEMETRY_SAMPLE_INFO_LAYOUT.varHandle(PathElement.groupElement("elapsed_us"));

    /** 17. {@code SynopProbeWeaveDirectiveInfo}: 32 bytes, align 8. */
    public static final StructLayout PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("field_mask"),
            ValueLayout.JAVA_LONG.withName("sink_tag"),
            ValueLayout.JAVA_INT.withName("target_path_id"),
            ValueLayout.JAVA_INT.withName("directive_id"),
            ValueLayout.JAVA_SHORT.withName("sample_every_n"),
            ValueLayout.JAVA_BYTE.withName("point_kind"),
            ValueLayout.JAVA_BYTE.withName("flags"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_DIR_FIELD_MASK = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("field_mask"));
    public static final VarHandle VH_DIR_SINK_TAG = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("sink_tag"));
    public static final VarHandle VH_DIR_TARGET_PATH_ID = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("target_path_id"));
    public static final VarHandle VH_DIR_DIRECTIVE_ID = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("directive_id"));
    public static final VarHandle VH_DIR_SAMPLE_EVERY_N = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("sample_every_n"));
    public static final VarHandle VH_DIR_POINT_KIND = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("point_kind"));
    public static final VarHandle VH_DIR_FLAGS = PROBE_WEAVE_DIRECTIVE_INFO_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** 18. {@code SynopGradTapInfo}: 32 bytes, align 8. */
    public static final StructLayout GRAD_TAP_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("field_mask"),
            ValueLayout.JAVA_LONG.withName("sink_tag"),
            ValueLayout.JAVA_INT.withName("grad_path_id"),
            ValueLayout.JAVA_INT.withName("ir_anchor_node"),
            ValueLayout.JAVA_INT.withName("directive_id"),
            ValueLayout.JAVA_BYTE.withName("stage"),
            ValueLayout.JAVA_BYTE.withName("capture_tier"),
            ValueLayout.JAVA_SHORT.withName("tap_flags")
    );
    public static final VarHandle VH_TAP_FIELD_MASK = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("field_mask"));
    public static final VarHandle VH_TAP_SINK_TAG = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("sink_tag"));
    public static final VarHandle VH_TAP_GRAD_PATH_ID = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("grad_path_id"));
    public static final VarHandle VH_TAP_IR_ANCHOR_NODE = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("ir_anchor_node"));
    public static final VarHandle VH_TAP_DIRECTIVE_ID = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("directive_id"));
    public static final VarHandle VH_TAP_STAGE = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("stage"));
    public static final VarHandle VH_TAP_CAPTURE_TIER = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("capture_tier"));
    public static final VarHandle VH_TAP_FLAGS = GRAD_TAP_INFO_LAYOUT.varHandle(PathElement.groupElement("tap_flags"));

    /** 19. {@code SynopProbeStreamRecordInfo}: 88 bytes, align 8. */
    public static final StructLayout PROBE_STREAM_RECORD_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("seq"),
            ValueLayout.JAVA_LONG.withName("step_index"),
            ValueLayout.JAVA_LONG.withName("sink_tag"),
            ValueLayout.JAVA_LONG.withName("non_finite_count"),
            ValueLayout.JAVA_DOUBLE.withName("mean"),
            ValueLayout.JAVA_DOUBLE.withName("std_dev"),
            ValueLayout.JAVA_DOUBLE.withName("l2_norm"),
            ValueLayout.JAVA_DOUBLE.withName("min_val"),
            ValueLayout.JAVA_DOUBLE.withName("max_val"),
            ValueLayout.JAVA_INT.withName("path_id"),
            ValueLayout.JAVA_INT.withName("payload_bytes"),
            ValueLayout.JAVA_BYTE.withName("point_kind"),
            MemoryLayout.paddingLayout(7)
    );
    public static final VarHandle VH_REC_SEQ = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("seq"));
    public static final VarHandle VH_REC_STEP_INDEX = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("step_index"));
    public static final VarHandle VH_REC_SINK_TAG = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("sink_tag"));
    public static final VarHandle VH_REC_NON_FINITE_COUNT = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("non_finite_count"));
    public static final VarHandle VH_REC_MEAN = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("mean"));
    public static final VarHandle VH_REC_STD_DEV = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("std_dev"));
    public static final VarHandle VH_REC_L2_NORM = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("l2_norm"));
    public static final VarHandle VH_REC_MIN_VAL = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("min_val"));
    public static final VarHandle VH_REC_MAX_VAL = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("max_val"));
    public static final VarHandle VH_REC_PATH_ID = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("path_id"));
    public static final VarHandle VH_REC_PAYLOAD_BYTES = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("payload_bytes"));
    public static final VarHandle VH_REC_POINT_KIND = PROBE_STREAM_RECORD_INFO_LAYOUT.varHandle(PathElement.groupElement("point_kind"));

    /** 20. {@code SynopStepBoundaryMarkerInfo}: 32 bytes, align 8. */
    public static final StructLayout STEP_BOUNDARY_MARKER_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("step_index"),
            ValueLayout.JAVA_LONG.withName("micro_batch_idx"),
            ValueLayout.JAVA_LONG.withName("epoch"),
            ValueLayout.JAVA_LONG.withName("flags")
    );
    public static final VarHandle VH_STEP_INDEX = STEP_BOUNDARY_MARKER_INFO_LAYOUT.varHandle(PathElement.groupElement("step_index"));
    public static final VarHandle VH_STEP_MICRO_BATCH_IDX = STEP_BOUNDARY_MARKER_INFO_LAYOUT.varHandle(PathElement.groupElement("micro_batch_idx"));
    public static final VarHandle VH_STEP_EPOCH = STEP_BOUNDARY_MARKER_INFO_LAYOUT.varHandle(PathElement.groupElement("epoch"));
    public static final VarHandle VH_STEP_FLAGS = STEP_BOUNDARY_MARKER_INFO_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** 21. {@code SynopPluginSummaryInfo}: 192 bytes, align 1. */
    public static final StructLayout PLUGIN_SUMMARY_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("name"),
            MemoryLayout.sequenceLayout(128, ValueLayout.JAVA_BYTE).withName("description")
    );
    public static final long OFF_PLUGIN_NAME =
            PLUGIN_SUMMARY_INFO_LAYOUT.byteOffset(PathElement.groupElement("name"));
    public static final long OFF_PLUGIN_DESCRIPTION =
            PLUGIN_SUMMARY_INFO_LAYOUT.byteOffset(PathElement.groupElement("description"));

    /** 22. {@code SynopInspectRuntimeCatalog}: 24 bytes, align 4. */
    public static final StructLayout INSPECT_RUNTIME_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("exported_symbol_count"),
            ValueLayout.JAVA_INT.withName("grad_tap_bytes"),
            ValueLayout.JAVA_INT.withName("probe_weave_directive_bytes"),
            ValueLayout.JAVA_INT.withName("step_boundary_marker_bytes"),
            ValueLayout.JAVA_INT.withName("hw_telemetry_sample_bytes"),
            ValueLayout.JAVA_INT.withName("param_geometry_config_bytes")
    );
    public static final VarHandle VH_CAT_EXPORTED_SYMBOL_COUNT =
            INSPECT_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("exported_symbol_count"));
    public static final VarHandle VH_CAT_GRAD_TAP_BYTES =
            INSPECT_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("grad_tap_bytes"));
    public static final VarHandle VH_CAT_PROBE_WEAVE_DIRECTIVE_BYTES =
            INSPECT_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("probe_weave_directive_bytes"));
    public static final VarHandle VH_CAT_STEP_BOUNDARY_MARKER_BYTES =
            INSPECT_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("step_boundary_marker_bytes"));
    public static final VarHandle VH_CAT_HW_TELEMETRY_SAMPLE_BYTES =
            INSPECT_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("hw_telemetry_sample_bytes"));
    public static final VarHandle VH_CAT_PARAM_GEOMETRY_CONFIG_BYTES =
            INSPECT_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("param_geometry_config_bytes"));

    // =========================================================================
    // Reusable FunctionDescriptors
    // =========================================================================

    private static final FunctionDescriptor VOID_PTR_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);
    private static final FunctionDescriptor PTR_OUT_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    // =========================================================================
    // 1. Non-Finite Scanner & Parameter Geometry (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_SCAN_NON_FINITE =
            SynopNativeLib.downcall("synop_inspect_scan_non_finite", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_ANALYZE_PARAM_SPECTRAL = SynopNativeLib.downcall(
            "synop_inspect_analyze_param_spectral",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ANALYZE_PARAM_DISTRIBUTION = SynopNativeLib.downcall(
            "synop_inspect_analyze_param_distribution",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ANALYZE_PARAM_DELTA = SynopNativeLib.downcall(
            "synop_inspect_analyze_param_delta",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    // =========================================================================
    // 2. Hessian Eigenspectrum & Representation Similarity (3 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_ANALYZE_HESSIAN_MATRIX = SynopNativeLib.downcall(
            "synop_inspect_analyze_hessian_matrix",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_INSPECT_LINEAR_CKA = SynopNativeLib.downcall(
            "synop_inspect_linear_cka",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ORTHOGONAL_PROCRUSTES = SynopNativeLib.downcall(
            "synop_inspect_orthogonal_procrustes",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Activation Distribution Probe & SmoothQuant Equalization (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_ACTIVATION_PROBE_NEW = SynopNativeLib.downcall(
            "synop_inspect_activation_probe_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ACTIVATION_PROBE_FREE =
            SynopNativeLib.downcall("synop_inspect_activation_probe_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_ACTIVATION_PROBE_OBSERVE = SynopNativeLib.downcall(
            "synop_inspect_activation_probe_observe",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ACTIVATION_PROBE_FINALIZE_PATH = SynopNativeLib.downcall(
            "synop_inspect_activation_probe_finalize_path",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ACTIVATION_PROBE_CHANNEL_EQUALIZATION = SynopNativeLib.downcall(
            "synop_inspect_activation_probe_channel_equalization",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    // =========================================================================
    // 4. Gradient Conflict Barrier, Streaming SNR & GradTap (10 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_GRAD_CONFLICT_NEW = SynopNativeLib.downcall(
            "synop_inspect_grad_conflict_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_BYTE, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_GRAD_CONFLICT_FREE =
            SynopNativeLib.downcall("synop_inspect_grad_conflict_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_GRAD_CONFLICT_SUBMIT = SynopNativeLib.downcall(
            "synop_inspect_grad_conflict_submit",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_BYTE, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_GRAD_CONFLICT_FINALIZE_TASK = SynopNativeLib.downcall(
            "synop_inspect_grad_conflict_finalize_task",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_GRAD_CONFLICT_COPY_RESULTS = SynopNativeLib.downcall(
            "synop_inspect_grad_conflict_copy_results",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_INSPECT_GRAD_SNR_NEW = SynopNativeLib.downcall(
            "synop_inspect_grad_snr_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_GRAD_SNR_FREE =
            SynopNativeLib.downcall("synop_inspect_grad_snr_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_GRAD_SNR_OBSERVE = SynopNativeLib.downcall(
            "synop_inspect_grad_snr_observe",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_GRAD_SNR_FINALIZE_PATH = SynopNativeLib.downcall(
            "synop_inspect_grad_snr_finalize_path",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_INSPECT_GRAD_TAP_VALIDATE =
            SynopNativeLib.downcall("synop_inspect_grad_tap_validate", PTR_OUT_DESC);

    // =========================================================================
    // 5. N-Shadow Quantization Sensitivity Forensics (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_QUANT_FORENSICS_NEW = SynopNativeLib.downcall(
            "synop_inspect_quant_forensics_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_QUANT_FORENSICS_FREE =
            SynopNativeLib.downcall("synop_inspect_quant_forensics_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_QUANT_FORENSICS_OBSERVE = SynopNativeLib.downcall(
            "synop_inspect_quant_forensics_observe",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_QUANT_FORENSICS_METRICS_FOR = SynopNativeLib.downcall(
            "synop_inspect_quant_forensics_metrics_for",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_QUANT_FORENSICS_RECOMMEND = SynopNativeLib.downcall(
            "synop_inspect_quant_forensics_recommend",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    // =========================================================================
    // 6. Domain Forensics (Attention / MoE / SNN) (3 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_ANALYZE_ATTENTION_WEIGHTS =
            SynopNativeLib.downcall("synop_inspect_analyze_attention_weights", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_ANALYZE_MOE_ROUTING = SynopNativeLib.downcall(
            "synop_inspect_analyze_moe_routing",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_ANALYZE_SPIKE_RATES =
            SynopNativeLib.downcall("synop_inspect_analyze_spike_rates", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_ANALYZE_LOGIT_ENTROPY = SynopNativeLib.downcall(
            "synop_inspect_analyze_logit_entropy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 7. Online Welford, TelemetryCollector & InspectReport (20 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_WELFORD_NEW = SynopNativeLib.downcall(
            "synop_inspect_welford_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_WELFORD_FREE =
            SynopNativeLib.downcall("synop_inspect_welford_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_UPDATE_F32 = SynopNativeLib.downcall(
            "synop_inspect_welford_update_f32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_INSPECT_WELFORD_COUNT =
            SynopNativeLib.downcall("synop_inspect_welford_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_MEAN =
            SynopNativeLib.downcall("synop_inspect_welford_mean", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_VARIANCE =
            SynopNativeLib.downcall("synop_inspect_welford_variance", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_STD =
            SynopNativeLib.downcall("synop_inspect_welford_std", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_L2_NORM =
            SynopNativeLib.downcall("synop_inspect_welford_l2_norm", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_SKEWNESS =
            SynopNativeLib.downcall("synop_inspect_welford_skewness", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_WELFORD_EXCESS_KURTOSIS =
            SynopNativeLib.downcall("synop_inspect_welford_excess_kurtosis", PTR_OUT_DESC);

    public static final MethodHandle SYNOP_INSPECT_TELEMETRY_NEW = SynopNativeLib.downcall(
            "synop_inspect_telemetry_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_TELEMETRY_FREE =
            SynopNativeLib.downcall("synop_inspect_telemetry_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_TELEMETRY_RECORD = SynopNativeLib.downcall(
            "synop_inspect_telemetry_record",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_INSPECT_TELEMETRY_MAX_PEAK_BYTES =
            SynopNativeLib.downcall("synop_inspect_telemetry_max_peak_bytes", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_TELEMETRY_SNAPSHOT = SynopNativeLib.downcall(
            "synop_inspect_telemetry_snapshot",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_INSPECT_REPORT_NEW = SynopNativeLib.downcall(
            "synop_inspect_report_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REPORT_FREE =
            SynopNativeLib.downcall("synop_inspect_report_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_REPORT_PUSH_FINDING = SynopNativeLib.downcall(
            "synop_inspect_report_push_finding",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_BYTE, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REPORT_HAS_CRITICAL =
            SynopNativeLib.downcall("synop_inspect_report_has_critical", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_REPORT_COUNT_BY_SEVERITY = SynopNativeLib.downcall(
            "synop_inspect_report_count_by_severity",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_BYTE, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REPORT_FORMAT_WARNINGS = SynopNativeLib.downcall(
            "synop_inspect_report_format_warnings",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REPORT_EMIT_WARNINGS_STDERR = SynopNativeLib.downcall(
            "synop_inspect_report_emit_warnings_stderr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_BYTE, ValueLayout.ADDRESS));

    // =========================================================================
    // 8. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry (25 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_STREAM_FREE =
            SynopNativeLib.downcall("synop_inspect_stream_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_SESSION_ID =
            SynopNativeLib.downcall("synop_inspect_stream_session_id", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_IS_CLOSED =
            SynopNativeLib.downcall("synop_inspect_stream_is_closed", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_ACTIVE_SIGNATURE_BITS =
            SynopNativeLib.downcall("synop_inspect_stream_active_signature_bits", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_PUBLISHED_COUNT =
            SynopNativeLib.downcall("synop_inspect_stream_published_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_DROPPED_COUNT =
            SynopNativeLib.downcall("synop_inspect_stream_dropped_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_PUBLISH_RECORD = SynopNativeLib.downcall(
            "synop_inspect_stream_publish_record",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_STREAM_DRAIN_RECORDS =
            SynopNativeLib.downcall("synop_inspect_stream_drain_records", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_STREAM_COPY_DRAINED_RECORDS = SynopNativeLib.downcall(
            "synop_inspect_stream_copy_drained_records",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_INSPECT_SESSION_FREE =
            SynopNativeLib.downcall("synop_inspect_session_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_SESSION_ID =
            SynopNativeLib.downcall("synop_inspect_session_id", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_SESSION_ACTIVE_SIGNATURE_BITS =
            SynopNativeLib.downcall("synop_inspect_session_active_signature_bits", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_SESSION_STREAM =
            SynopNativeLib.downcall("synop_inspect_session_stream", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_SESSION_DETACH =
            SynopNativeLib.downcall("synop_inspect_session_detach", PTR_OUT_DESC);

    public static final MethodHandle SYNOP_INSPECT_REGISTRY_NEW = SynopNativeLib.downcall(
            "synop_inspect_registry_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_FREE =
            SynopNativeLib.downcall("synop_inspect_registry_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_IS_DETACHED =
            SynopNativeLib.downcall("synop_inspect_registry_is_detached", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_ACTIVE_SESSION_COUNT =
            SynopNativeLib.downcall("synop_inspect_registry_active_session_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_ATTACH_GLOBAL = SynopNativeLib.downcall(
            "synop_inspect_registry_attach_global",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_EMIT_TAP = SynopNativeLib.downcall(
            "synop_inspect_registry_emit_tap",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_PUSH_STEP_BOUNDARY =
            SynopNativeLib.downcall("synop_inspect_registry_push_step_boundary", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_INSPECT_REGISTRY_LATEST_STEP_BOUNDARY =
            SynopNativeLib.downcall("synop_inspect_registry_latest_step_boundary", PTR_OUT_DESC);

    public static final MethodHandle SYNOP_INSPECT_PLUGIN_REGISTRY_NEW = SynopNativeLib.downcall(
            "synop_inspect_plugin_registry_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_INSPECT_PLUGIN_REGISTRY_FREE =
            SynopNativeLib.downcall("synop_inspect_plugin_registry_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_INSPECT_PLUGIN_REGISTRY_SUMMARIES = SynopNativeLib.downcall(
            "synop_inspect_plugin_registry_summaries",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    // =========================================================================
    // 9. Live 53-Symbol Runtime Capability Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_INSPECT_RUNTIME_CATALOG = SynopNativeLib.downcall(
            "synop_inspect_runtime_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
