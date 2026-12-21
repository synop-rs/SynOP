/* Pure ISO C99 ABI subheader for SynOP Layer 3b Introspection & Forensics
 * (`synop-inspect`, 53/53 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_INSPECT_H_
#define SYNOP_C_INSPECT_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopActivationProbeHandle SynopActivationProbeHandle;
typedef struct SynopGradConflictAnalyzerHandle SynopGradConflictAnalyzerHandle;
typedef struct SynopGradSnrAnalyzerHandle SynopGradSnrAnalyzerHandle;
typedef struct SynopQuantForensicsHandle SynopQuantForensicsHandle;
typedef struct SynopOnlineWelfordHandle SynopOnlineWelfordHandle;
typedef struct SynopTelemetryCollectorHandle SynopTelemetryCollectorHandle;
typedef struct SynopInspectReportHandle SynopInspectReportHandle;
typedef struct SynopProbeSessionStreamHandle SynopProbeSessionStreamHandle;
typedef struct SynopProbeSessionHandle SynopProbeSessionHandle;
typedef struct SynopActiveSessionRegistryHandle SynopActiveSessionRegistryHandle;
typedef struct SynopPluginRegistryHandle SynopPluginRegistryHandle;

/* Fixed-width enum tag macros (no raw C enum >= 0x80000000). */
#define SYNOP_GRAD_STAGE_PRE_SYNC  0u
#define SYNOP_GRAD_STAGE_POST_SYNC 1u

#define SYNOP_SEVERITY_INFO     0u
#define SYNOP_SEVERITY_WARN     1u
#define SYNOP_SEVERITY_CRITICAL 2u

#define SYNOP_PROBE_POINT_FORWARD            0u
#define SYNOP_PROBE_POINT_BACKWARD_PRE_SYNC  1u
#define SYNOP_PROBE_POINT_BACKWARD_POST_SYNC 2u
#define SYNOP_PROBE_POINT_PARAM_SNAPSHOT     3u
#define SYNOP_PROBE_POINT_STEP_BOUNDARY      4u

#define SYNOP_PROBE_SIG_EMPTY          UINT64_C(0)
#define SYNOP_PROBE_SIG_FORWARD_TAP    (UINT64_C(1) << 0)
#define SYNOP_PROBE_SIG_GRAD_PRE_SYNC  (UINT64_C(1) << 1)
#define SYNOP_PROBE_SIG_GRAD_POST_SYNC (UINT64_C(1) << 2)
#define SYNOP_PROBE_SIG_PARAM_GEOMETRY (UINT64_C(1) << 3)
#define SYNOP_PROBE_SIG_QUANT_SHADOW   (UINT64_C(1) << 4)
#define SYNOP_PROBE_SIG_HIGHER_ORDER   (UINT64_C(1) << 5)
#define SYNOP_PROBE_SIG_HW_TELEMETRY   (UINT64_C(1) << 6)

/* Fixed-layout POD structs matching `crates/synop-ffi/src/inspect.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopNonFiniteCounts {
    uint64_t nan_count;
    uint64_t inf_count;
} SynopNonFiniteCounts;
SYNOP_STATIC_ASSERT(sizeof(SynopNonFiniteCounts) == 16, "SynopNonFiniteCounts size");

typedef struct SynopParamSpectralInfo {
    double sigma_max;
    double sigma_min;
    double condition_number;
    double frobenius_norm;
    double stable_rank;
    double effective_rank;
    double orthogonality_error;
    double heavy_tail_alpha;
    double mp_lambda_plus;
    uint32_t path_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t mp_outlier_count;
} SynopParamSpectralInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopParamSpectralInfo) == 88, "SynopParamSpectralInfo size");

typedef struct SynopParamDistributionInfo {
    uint64_t numel;
    uint64_t non_finite_count;
    double mean;
    double std_dev;
    double skewness;
    double excess_kurtosis;
    double l1_norm;
    double l2_norm;
    double linf_norm;
    double near_zero_ratio;
    uint32_t path_id;
    uint32_t dead_channels;
} SynopParamDistributionInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopParamDistributionInfo) == 88, "SynopParamDistributionInfo size");

typedef struct SynopParamDeltaInfo {
    uint64_t step_a;
    uint64_t step_b;
    double delta_fro_norm;
    double relative_update_ratio;
    double cosine_similarity;
    uint32_t path_id;
    uint32_t angle_count;
} SynopParamDeltaInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopParamDeltaInfo) == 48, "SynopParamDeltaInfo size");

typedef struct SynopHessianSpectrumInfo {
    double sharpness_lambda_max;
    double hutchinson_trace;
    uint32_t negative_curvature_count;
    uint32_t eigenvalue_count;
} SynopHessianSpectrumInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopHessianSpectrumInfo) == 24, "SynopHessianSpectrumInfo size");

typedef struct SynopActivationStatsInfo {
    uint64_t count;
    uint64_t non_finite_count;
    double mean;
    double std_dev;
    double min_val;
    double max_val;
    double outlier_ratio;
    uint32_t path_id;
    uint32_t _pad0;
} SynopActivationStatsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopActivationStatsInfo) == 64, "SynopActivationStatsInfo size");

typedef struct SynopChannelEqualizationInfo {
    uint32_t path_id;
    uint32_t guarded_zero_channels;
    uint32_t scale_count;
    float migration_alpha;
    float eps_guard;
    uint32_t _pad0;
} SynopChannelEqualizationInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopChannelEqualizationInfo) == 24, "SynopChannelEqualizationInfo size");

typedef struct SynopGradConflictInfo {
    double cosine_similarity;
    uint32_t lhs_path_id;
    uint32_t rhs_path_id;
    uint8_t is_conflicting;
    uint8_t _pad0[7];
} SynopGradConflictInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopGradConflictInfo) == 24, "SynopGradConflictInfo size");

typedef struct SynopGradSnrInfo {
    double mean_grad_l2;
    double noise_std_l2;
    double snr;
    double update_to_weight_ratio;
    uint32_t path_id;
    uint32_t sample_count;
} SynopGradSnrInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopGradSnrInfo) == 40, "SynopGradSnrInfo size");

typedef struct SynopLayerQuantMetricsInfo {
    double sqnr_db;
    double max_abs_err;
    double signal_energy;
    double noise_energy;
    uint64_t sample_count;
    uint32_t path_id;
    uint32_t _pad0;
} SynopLayerQuantMetricsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopLayerQuantMetricsInfo) == 48, "SynopLayerQuantMetricsInfo size");

typedef struct SynopQuantPathRecInfo {
    double measured_sqnr_db;
    uint32_t path_id;
    uint32_t _pad0;
    char recommended_format[64];
} SynopQuantPathRecInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopQuantPathRecInfo) == 80, "SynopQuantPathRecInfo size");

typedef struct SynopQuantRecommendationHeader {
    uint64_t report_epoch;
    uint64_t fingerprint;
    double min_safe_sqnr_db;
    uint32_t recommendation_count;
    uint32_t _pad0;
} SynopQuantRecommendationHeader;
SYNOP_STATIC_ASSERT(
    sizeof(SynopQuantRecommendationHeader) == 32,
    "SynopQuantRecommendationHeader size"
);

typedef struct SynopAttentionForensicsInfo {
    double mean_entropy_nats;
    double sink_token_mass_pos0;
    uint32_t collapsed_head_count;
    uint32_t _pad0;
} SynopAttentionForensicsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopAttentionForensicsInfo) == 24, "SynopAttentionForensicsInfo size");

typedef struct SynopMoeRoutingForensicsInfo {
    double load_cv;
    double gini_coefficient;
    uint32_t num_experts;
    uint32_t dead_expert_count;
} SynopMoeRoutingForensicsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopMoeRoutingForensicsInfo) == 24, "SynopMoeRoutingForensicsInfo size");

typedef struct SynopSpikeForensicsInfo {
    double mean_firing_rate;
    double silent_neuron_ratio;
    double saturated_neuron_ratio;
} SynopSpikeForensicsInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopSpikeForensicsInfo) == 24, "SynopSpikeForensicsInfo size");

typedef struct SynopLogitEntropyForensicsInfo {
    double mean_entropy_nats;
    double min_entropy_nats;
    double max_entropy_nats;
    double normalized_entropy;
    double perplexity;
    double mean_top1_prob;
    double mean_top1_top2_margin;
    double max_abs_logit;
    double z_loss_mean;
    uint64_t non_finite_count;
    uint64_t overflow_risk_positions;
    uint64_t low_entropy_positions;
    uint64_t high_entropy_positions;
    uint64_t num_positions;
    uint64_t vocab_size;
} SynopLogitEntropyForensicsInfo;
SYNOP_STATIC_ASSERT(
    sizeof(SynopLogitEntropyForensicsInfo) == 120,
    "SynopLogitEntropyForensicsInfo size"
);

typedef struct SynopHwTelemetrySampleInfo {
    uint64_t timestamp_ns;
    uint64_t allocated_bytes;
    uint64_t peak_bytes;
    uint64_t kernel_launches;
    uint64_t elapsed_us;
} SynopHwTelemetrySampleInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopHwTelemetrySampleInfo) == 40, "SynopHwTelemetrySampleInfo size");

typedef struct SynopProbeWeaveDirectiveInfo {
    uint64_t field_mask;
    uint64_t sink_tag;
    uint32_t target_path_id;
    uint32_t directive_id;
    uint16_t sample_every_n;
    uint8_t point_kind;
    uint8_t flags;
    uint8_t _pad0[4];
} SynopProbeWeaveDirectiveInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopProbeWeaveDirectiveInfo) == 32, "SynopProbeWeaveDirectiveInfo size");

typedef struct SynopGradTapInfo {
    uint64_t field_mask;
    uint64_t sink_tag;
    uint32_t grad_path_id;
    uint32_t ir_anchor_node;
    uint32_t directive_id;
    uint8_t stage;
    uint8_t capture_tier;
    uint16_t tap_flags;
} SynopGradTapInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopGradTapInfo) == 32, "SynopGradTapInfo size");

typedef struct SynopProbeStreamRecordInfo {
    uint64_t seq;
    uint64_t step_index;
    uint64_t sink_tag;
    uint64_t non_finite_count;
    double mean;
    double std_dev;
    double l2_norm;
    double min_val;
    double max_val;
    uint32_t path_id;
    uint32_t payload_bytes;
    uint8_t point_kind;
    uint8_t _pad0[7];
} SynopProbeStreamRecordInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopProbeStreamRecordInfo) == 88, "SynopProbeStreamRecordInfo size");

typedef struct SynopStepBoundaryMarkerInfo {
    uint64_t step_index;
    uint64_t micro_batch_idx;
    uint64_t epoch;
    uint64_t flags;
} SynopStepBoundaryMarkerInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopStepBoundaryMarkerInfo) == 32, "SynopStepBoundaryMarkerInfo size");

typedef struct SynopPluginSummaryInfo {
    char name[64];
    char description[128];
} SynopPluginSummaryInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopPluginSummaryInfo) == 192, "SynopPluginSummaryInfo size");

typedef struct SynopInspectRuntimeCatalog {
    uint32_t exported_symbol_count;
    uint32_t grad_tap_bytes;
    uint32_t probe_weave_directive_bytes;
    uint32_t step_boundary_marker_bytes;
    uint32_t hw_telemetry_sample_bytes;
    uint32_t param_geometry_config_bytes;
} SynopInspectRuntimeCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopInspectRuntimeCatalog) == 24, "SynopInspectRuntimeCatalog size");

/* 1. Non-Finite Scanner & Parameter Geometry */
SynopStatus synop_inspect_scan_non_finite(
    const SynopTensorHandle* tensor,
    SynopNonFiniteCounts* out
);
SynopStatus synop_inspect_analyze_param_spectral(
    const SynopTensorHandle* weight,
    uint32_t path_id,
    uint64_t seed,
    SynopParamSpectralInfo* out
);
SynopStatus synop_inspect_analyze_param_distribution(
    const SynopTensorHandle* weight,
    uint32_t path_id,
    uint64_t seed,
    SynopParamDistributionInfo* out
);
SynopStatus synop_inspect_analyze_param_delta(
    const SynopTensorHandle* weight_a,
    const SynopTensorHandle* weight_b,
    uint32_t path_id,
    uint64_t step_a,
    uint64_t step_b,
    uint64_t seed,
    SynopParamDeltaInfo* out_info,
    double* out_angles,
    size_t angles_cap
);

/* 2. Hessian Eigenspectrum & Representation Similarity */
SynopStatus synop_inspect_analyze_hessian_matrix(
    const SynopTensorHandle* hessian_matrix,
    size_t top_k,
    size_t trace_samples,
    uint64_t seed,
    SynopHessianSpectrumInfo* out_info,
    double* out_eigenvalues,
    size_t eigs_cap
);
SynopStatus synop_inspect_linear_cka(
    const SynopTensorHandle* x,
    const SynopTensorHandle* y,
    double eps_guard,
    double* out_cka
);
SynopStatus synop_inspect_orthogonal_procrustes(
    const SynopTensorHandle* x,
    const SynopTensorHandle* y,
    double eps_guard,
    double* out_dist
);

/* 3. Activation Distribution Probe & SmoothQuant Channel Equalization */
SynopStatus synop_inspect_activation_probe_new(
    double outlier_sigma,
    float migration_alpha,
    float eps_guard,
    SynopActivationProbeHandle** out_handle
);
void synop_inspect_activation_probe_free(SynopActivationProbeHandle* handle);
SynopStatus synop_inspect_activation_probe_observe(
    const SynopActivationProbeHandle* handle,
    uint32_t path_id,
    const SynopTensorHandle* activation
);
SynopStatus synop_inspect_activation_probe_finalize_path(
    const SynopActivationProbeHandle* handle,
    uint32_t path_id,
    SynopActivationStatsInfo* out
);
SynopStatus synop_inspect_activation_probe_channel_equalization(
    const SynopActivationProbeHandle* handle,
    uint32_t path_id,
    const SynopTensorHandle* weight,
    SynopChannelEqualizationInfo* out_info,
    float* out_scales,
    size_t scales_cap
);

/* 4. Gradient Conflict Barrier, Streaming SNR & GradTap */
SynopStatus synop_inspect_grad_conflict_new(
    uint8_t stage_tag,
    double eps,
    SynopGradConflictAnalyzerHandle** out_handle
);
void synop_inspect_grad_conflict_free(SynopGradConflictAnalyzerHandle* handle);
SynopStatus synop_inspect_grad_conflict_submit(
    const SynopGradConflictAnalyzerHandle* handle,
    uint64_t task_id,
    uint32_t path_id,
    uint8_t stage_tag,
    const SynopTensorHandle* grad
);
SynopStatus synop_inspect_grad_conflict_finalize_task(
    const SynopGradConflictAnalyzerHandle* handle,
    uint64_t task_id,
    size_t* out_count
);
SynopStatus synop_inspect_grad_conflict_copy_results(
    const SynopGradConflictAnalyzerHandle* handle,
    SynopGradConflictInfo* out_items,
    size_t cap,
    size_t* out_count
);

SynopStatus synop_inspect_grad_snr_new(
    double eps,
    SynopGradSnrAnalyzerHandle** out_handle
);
void synop_inspect_grad_snr_free(SynopGradSnrAnalyzerHandle* handle);
SynopStatus synop_inspect_grad_snr_observe(
    const SynopGradSnrAnalyzerHandle* handle,
    uint32_t path_id,
    const SynopTensorHandle* grad
);
SynopStatus synop_inspect_grad_snr_finalize_path(
    const SynopGradSnrAnalyzerHandle* handle,
    uint32_t path_id,
    double param_l2_norm,
    double lr_hint,
    SynopGradSnrInfo* out
);

SynopStatus synop_inspect_grad_tap_validate(
    const SynopGradTapInfo* input,
    SynopGradTapInfo* out
);

/* 5. N-Shadow Quantization Sensitivity Forensics */
SynopStatus synop_inspect_quant_forensics_new(
    const char* const* candidate_schemes,
    size_t scheme_count,
    const char* fallback_dtype_cstr,
    float min_safe_sqnr_db,
    SynopQuantForensicsHandle** out_handle
);
void synop_inspect_quant_forensics_free(SynopQuantForensicsHandle* handle);
SynopStatus synop_inspect_quant_forensics_observe(
    const SynopQuantForensicsHandle* handle,
    uint32_t path_id,
    const SynopTensorHandle* clean_tensor
);
SynopStatus synop_inspect_quant_forensics_metrics_for(
    const SynopQuantForensicsHandle* handle,
    uint32_t path_id,
    const char* scheme_cstr,
    SynopLayerQuantMetricsInfo* out_metrics,
    bool* out_found
);
SynopStatus synop_inspect_quant_forensics_recommend(
    const SynopQuantForensicsHandle* handle,
    bool has_min_sqnr_override,
    float min_safe_sqnr_db,
    uint64_t report_epoch,
    SynopQuantRecommendationHeader* out_header,
    SynopQuantPathRecInfo* out_recs,
    size_t recs_cap
);

/* 6. Domain Forensics (Attention / MoE / SNN) */
SynopStatus synop_inspect_analyze_attention_weights(
    const SynopTensorHandle* attn_probs,
    SynopAttentionForensicsInfo* out
);
SynopStatus synop_inspect_analyze_moe_routing(
    const uint64_t* expert_token_counts,
    size_t count,
    SynopMoeRoutingForensicsInfo* out
);
SynopStatus synop_inspect_analyze_spike_rates(
    const SynopTensorHandle* spikes,
    SynopSpikeForensicsInfo* out
);
SynopStatus synop_inspect_analyze_logit_entropy(
    const SynopTensorHandle* logits,
    double overflow_logit_threshold,
    double low_entropy_ratio_threshold,
    double high_entropy_ratio_threshold,
    SynopLogitEntropyForensicsInfo* out
);

/* 7. Online Welford, TelemetryCollector & InspectReport */
SynopStatus synop_inspect_welford_new(SynopOnlineWelfordHandle** out_handle);
void synop_inspect_welford_free(SynopOnlineWelfordHandle* handle);
SynopStatus synop_inspect_welford_update_f32(
    SynopOnlineWelfordHandle* handle,
    const float* values,
    size_t len
);
SynopStatus synop_inspect_welford_count(
    const SynopOnlineWelfordHandle* handle,
    uint64_t* out_count
);
SynopStatus synop_inspect_welford_mean(
    const SynopOnlineWelfordHandle* handle,
    double* out_val
);
SynopStatus synop_inspect_welford_variance(
    const SynopOnlineWelfordHandle* handle,
    double* out_val
);
SynopStatus synop_inspect_welford_std(
    const SynopOnlineWelfordHandle* handle,
    double* out_val
);
SynopStatus synop_inspect_welford_l2_norm(
    const SynopOnlineWelfordHandle* handle,
    double* out_val
);
SynopStatus synop_inspect_welford_skewness(
    const SynopOnlineWelfordHandle* handle,
    double* out_val
);
SynopStatus synop_inspect_welford_excess_kurtosis(
    const SynopOnlineWelfordHandle* handle,
    double* out_val
);

SynopStatus synop_inspect_telemetry_new(
    size_t max_samples,
    SynopTelemetryCollectorHandle** out_handle
);
void synop_inspect_telemetry_free(SynopTelemetryCollectorHandle* handle);
SynopStatus synop_inspect_telemetry_record(
    const SynopTelemetryCollectorHandle* handle,
    uint64_t allocated_bytes,
    uint64_t peak_bytes,
    uint64_t kernel_launches,
    uint64_t elapsed_us
);
SynopStatus synop_inspect_telemetry_max_peak_bytes(
    const SynopTelemetryCollectorHandle* handle,
    uint64_t* out_peak
);
SynopStatus synop_inspect_telemetry_snapshot(
    const SynopTelemetryCollectorHandle* handle,
    SynopHwTelemetrySampleInfo* out_samples,
    size_t cap,
    size_t* out_count
);

SynopStatus synop_inspect_report_new(
    uint64_t step_index,
    SynopInspectReportHandle** out_handle
);
void synop_inspect_report_free(SynopInspectReportHandle* handle);
SynopStatus synop_inspect_report_push_finding(
    SynopInspectReportHandle* handle,
    uint8_t severity_tag,
    uint32_t path_id,
    const char* message_cstr
);
SynopStatus synop_inspect_report_has_critical(
    const SynopInspectReportHandle* handle,
    bool* out_has_critical
);
SynopStatus synop_inspect_report_count_by_severity(
    const SynopInspectReportHandle* handle,
    uint8_t severity_tag,
    size_t* out_count
);
SynopStatus synop_inspect_report_format_warnings(
    const SynopInspectReportHandle* handle,
    uint8_t min_severity_tag,
    uint8_t* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_inspect_report_emit_warnings_stderr(
    const SynopInspectReportHandle* handle,
    uint8_t min_severity_tag,
    uint64_t* out_count
);

/* 8. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry */
void synop_inspect_stream_free(SynopProbeSessionStreamHandle* handle);
SynopStatus synop_inspect_stream_session_id(
    const SynopProbeSessionStreamHandle* handle,
    uint64_t* out_id
);
SynopStatus synop_inspect_stream_is_closed(
    const SynopProbeSessionStreamHandle* handle,
    bool* out_closed
);
SynopStatus synop_inspect_stream_active_signature_bits(
    const SynopProbeSessionStreamHandle* handle,
    uint64_t* out_bits
);
SynopStatus synop_inspect_stream_published_count(
    const SynopProbeSessionStreamHandle* handle,
    uint64_t* out_count
);
SynopStatus synop_inspect_stream_dropped_count(
    const SynopProbeSessionStreamHandle* handle,
    uint64_t* out_count
);
SynopStatus synop_inspect_stream_publish_record(
    const SynopProbeSessionStreamHandle* handle,
    const SynopProbeStreamRecordInfo* rec,
    bool* out_accepted
);
SynopStatus synop_inspect_stream_drain_records(
    const SynopProbeSessionStreamHandle* handle,
    size_t* out_count
);
SynopStatus synop_inspect_stream_copy_drained_records(
    const SynopProbeSessionStreamHandle* handle,
    SynopProbeStreamRecordInfo* out_records,
    size_t cap,
    size_t* out_count
);

void synop_inspect_session_free(SynopProbeSessionHandle* handle);
SynopStatus synop_inspect_session_id(
    const SynopProbeSessionHandle* handle,
    uint64_t* out_id
);
SynopStatus synop_inspect_session_active_signature_bits(
    const SynopProbeSessionHandle* handle,
    uint64_t* out_bits
);
SynopStatus synop_inspect_session_stream(
    const SynopProbeSessionHandle* handle,
    SynopProbeSessionStreamHandle** out_stream
);
SynopStatus synop_inspect_session_detach(
    SynopProbeSessionHandle* handle,
    uint64_t* out_published_count
);

SynopStatus synop_inspect_registry_new(SynopActiveSessionRegistryHandle** out_handle);
void synop_inspect_registry_free(SynopActiveSessionRegistryHandle* handle);
SynopStatus synop_inspect_registry_is_detached(
    const SynopActiveSessionRegistryHandle* handle,
    bool* out_detached
);
SynopStatus synop_inspect_registry_active_session_count(
    const SynopActiveSessionRegistryHandle* handle,
    size_t* out_count
);
SynopStatus synop_inspect_registry_attach_global(
    const SynopActiveSessionRegistryHandle* handle,
    uint64_t signature_bits,
    const SynopProbeWeaveDirectiveInfo* directives,
    size_t directive_count,
    size_t max_records,
    size_t max_bytes,
    SynopProbeSessionHandle** out_session
);
SynopStatus synop_inspect_registry_emit_tap(
    const SynopActiveSessionRegistryHandle* handle,
    uint64_t required_sig_bits,
    const SynopProbeStreamRecordInfo* rec,
    size_t* out_delivered
);
SynopStatus synop_inspect_registry_push_step_boundary(
    const SynopActiveSessionRegistryHandle* handle,
    const SynopStepBoundaryMarkerInfo* marker
);
SynopStatus synop_inspect_registry_latest_step_boundary(
    const SynopActiveSessionRegistryHandle* handle,
    SynopStepBoundaryMarkerInfo* out_marker
);

SynopStatus synop_inspect_plugin_registry_new(SynopPluginRegistryHandle** out_handle);
void synop_inspect_plugin_registry_free(SynopPluginRegistryHandle* handle);
SynopStatus synop_inspect_plugin_registry_summaries(
    const SynopPluginRegistryHandle* handle,
    SynopPluginSummaryInfo* out_summaries,
    size_t cap,
    size_t* out_count
);

/* 9. Live 53-Symbol Runtime Capability Catalog */
SynopStatus synop_inspect_runtime_catalog(SynopInspectRuntimeCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_INSPECT_H_ */
