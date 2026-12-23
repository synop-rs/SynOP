use std::sync::Arc;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_inspect::{
    analyze_attention_weights as rust_analyze_attention_weights,
    analyze_logit_entropy as rust_analyze_logit_entropy,
    analyze_moe_routing as rust_analyze_moe_routing,
    analyze_spike_rates as rust_analyze_spike_rates,
    InspectReport,
    LogitEntropyConfig,
    LogitEntropyForensics,
    OnlineWelfordState,
    ProbeSessionId,
    ProbeSessionStream,
    ProbeStreamRecord,
    ProbeWeaveDirective,
    TelemetryCollector,
};
use crate::{cpu_ctx, NativeTensor};

use super::analysis::{inspect_err, parse_probe_point_kind, parse_severity, to_l2};

#[napi(object)]
pub struct AttentionForensicsInfo {
    pub mean_entropy_nats: f64,
    pub sink_token_mass_pos0: f64,
    pub collapsed_head_count: u32,
}

#[napi]
pub fn inspect_analyze_attention_weights(attn_probs: &NativeTensor) -> Result<AttentionForensicsInfo> {
    let ctx = cpu_ctx()?;
    let f = rust_analyze_attention_weights(&ctx, &to_l2(attn_probs)?).map_err(inspect_err)?;
    Ok(AttentionForensicsInfo {
        mean_entropy_nats: f.mean_entropy_nats,
        sink_token_mass_pos0: f.sink_token_mass_pos0,
        collapsed_head_count: f.collapsed_head_count as u32,
    })
}

#[napi(object)]
pub struct MoeRoutingForensicsInfo {
    pub num_experts: u32,
    pub load_cv: f64,
    pub gini_coefficient: f64,
    pub dead_expert_count: u32,
}

#[napi]
pub fn inspect_analyze_moe_routing(expert_token_counts: Vec<BigInt>) -> Result<MoeRoutingForensicsInfo> {
    let counts: Vec<u64> = expert_token_counts.into_iter().map(|b| b.get_u64().1).collect();
    let f = rust_analyze_moe_routing(&counts).map_err(inspect_err)?;
    Ok(MoeRoutingForensicsInfo {
        num_experts: f.num_experts as u32,
        load_cv: f.load_cv,
        gini_coefficient: f.gini_coefficient,
        dead_expert_count: f.dead_expert_count as u32,
    })
}

#[napi(object)]
pub struct SpikeForensicsInfo {
    pub mean_firing_rate: f64,
    pub silent_neuron_ratio: f64,
    pub saturated_neuron_ratio: f64,
}

#[napi]
pub fn inspect_analyze_spike_rates(spikes: &NativeTensor) -> Result<SpikeForensicsInfo> {
    let ctx = cpu_ctx()?;
    let f = rust_analyze_spike_rates(&ctx, &to_l2(spikes)?).map_err(inspect_err)?;
    Ok(SpikeForensicsInfo {
        mean_firing_rate: f.mean_firing_rate,
        silent_neuron_ratio: f.silent_neuron_ratio,
        saturated_neuron_ratio: f.saturated_neuron_ratio,
    })
}

#[napi(object)]
pub struct LogitEntropyForensicsInfo {
    pub mean_entropy_nats: f64,
    pub min_entropy_nats: f64,
    pub max_entropy_nats: f64,
    pub normalized_entropy: f64,
    pub perplexity: f64,
    pub mean_top1_prob: f64,
    pub mean_top1_top2_margin: f64,
    pub max_abs_logit: f64,
    pub z_loss_mean: f64,
    pub non_finite_count: BigInt,
    pub overflow_risk_positions: BigInt,
    pub low_entropy_positions: BigInt,
    pub high_entropy_positions: BigInt,
    pub num_positions: BigInt,
    pub vocab_size: BigInt,
    pub has_alerts: bool,
}

#[napi]
pub fn inspect_analyze_logit_entropy(
    logits: &NativeTensor,
    overflow_logit_threshold: Option<f64>,
    low_entropy_ratio_threshold: Option<f64>,
    high_entropy_ratio_threshold: Option<f64>,
) -> Result<LogitEntropyForensicsInfo> {
    let ctx = cpu_ctx()?;
    let cfg = LogitEntropyConfig {
        overflow_logit_threshold: overflow_logit_threshold.unwrap_or(80.0),
        low_entropy_ratio_threshold: low_entropy_ratio_threshold.unwrap_or(0.02),
        high_entropy_ratio_threshold: high_entropy_ratio_threshold.unwrap_or(0.98),
    };
    let f: LogitEntropyForensics =
        rust_analyze_logit_entropy(&ctx, &to_l2(logits)?, cfg).map_err(inspect_err)?;
    Ok(LogitEntropyForensicsInfo {
        mean_entropy_nats: f.mean_entropy_nats,
        min_entropy_nats: f.min_entropy_nats,
        max_entropy_nats: f.max_entropy_nats,
        normalized_entropy: f.normalized_entropy,
        perplexity: f.perplexity,
        mean_top1_prob: f.mean_top1_prob,
        mean_top1_top2_margin: f.mean_top1_top2_margin,
        max_abs_logit: f.max_abs_logit,
        z_loss_mean: f.z_loss_mean,
        non_finite_count: BigInt::from(f.non_finite_count),
        overflow_risk_positions: BigInt::from(f.overflow_risk_positions),
        low_entropy_positions: BigInt::from(f.low_entropy_positions),
        high_entropy_positions: BigInt::from(f.high_entropy_positions),
        num_positions: BigInt::from(f.num_positions),
        vocab_size: BigInt::from(f.vocab_size),
        has_alerts: f.has_alerts(),
    })
}

#[napi]
pub struct NativeOnlineWelfordState {
    inner: OnlineWelfordState,
}

#[napi]
impl NativeOnlineWelfordState {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: OnlineWelfordState::new(),
        }
    }
    #[napi]
    pub fn update(&mut self, values: Float32Array) {
        self.inner.update_slice(values.as_ref());
    }
    #[napi(getter)]
    pub fn count(&self) -> BigInt {
        BigInt::from(self.inner.count)
    }
    #[napi(getter)]
    pub fn mean(&self) -> f64 {
        self.inner.mean
    }
    #[napi]
    pub fn variance(&self) -> f64 {
        self.inner.variance()
    }
    #[napi]
    pub fn std(&self) -> f64 {
        self.inner.std()
    }
    #[napi]
    pub fn l2_norm(&self) -> f64 {
        self.inner.l2_norm()
    }
    #[napi]
    pub fn skewness(&self) -> f64 {
        self.inner.skewness()
    }
    #[napi]
    pub fn excess_kurtosis(&self) -> f64 {
        self.inner.excess_kurtosis()
    }
}

impl Default for NativeOnlineWelfordState {
    fn default() -> Self {
        Self::new()
    }
}

#[napi(object)]
pub struct HwTelemetrySampleInfo {
    pub timestamp_ns: BigInt,
    pub allocated_bytes: BigInt,
    pub peak_bytes: BigInt,
    pub kernel_launches: BigInt,
    pub elapsed_us: BigInt,
}

#[napi]
pub struct NativeTelemetryCollector {
    inner: TelemetryCollector,
}

#[napi]
impl NativeTelemetryCollector {
    #[napi(constructor)]
    pub fn new(max_samples: Option<u32>) -> Self {
        Self {
            inner: TelemetryCollector::new(max_samples.unwrap_or(256) as usize),
        }
    }

    #[napi]
    pub fn record(
        &self,
        allocated_bytes: BigInt,
        peak_bytes: BigInt,
        kernel_launches: BigInt,
        elapsed_us: BigInt,
    ) -> Result<()> {
        let ctx = cpu_ctx()?;
        let _ = self.inner.record(
            ctx.device().handle(),
            allocated_bytes.get_u64().1,
            peak_bytes.get_u64().1,
            kernel_launches.get_u64().1,
            elapsed_us.get_u64().1,
        );
        Ok(())
    }

    #[napi]
    pub fn max_peak_bytes(&self) -> BigInt {
        BigInt::from(self.inner.max_peak_bytes())
    }

    #[napi]
    pub fn snapshot(&self) -> Vec<HwTelemetrySampleInfo> {
        self.inner
            .snapshot()
            .into_iter()
            .map(|s| HwTelemetrySampleInfo {
                timestamp_ns: BigInt::from(s.timestamp_ns),
                allocated_bytes: BigInt::from(s.allocated_bytes),
                peak_bytes: BigInt::from(s.peak_bytes),
                kernel_launches: BigInt::from(s.kernel_launches),
                elapsed_us: BigInt::from(s.elapsed_us),
            })
            .collect()
    }
}

#[napi]
pub struct NativeInspectReport {
    inner: InspectReport,
}

#[napi]
impl NativeInspectReport {
    #[napi(constructor)]
    pub fn new(step_index: BigInt) -> Self {
        Self {
            inner: InspectReport::new(step_index.get_u64().1),
        }
    }
    #[napi]
    pub fn push_finding(&mut self, severity: String, path_id: u32, message: String) -> Result<()> {
        let sev = parse_severity(&severity)?;
        self.inner
            .push_finding(sev, "ts_diagnostic", path_id, message);
        Ok(())
    }
    #[napi]
    pub fn has_critical(&self) -> bool {
        self.inner.has_critical()
    }
    #[napi]
    pub fn count_by_severity(&self, severity: String) -> Result<u32> {
        Ok(self.inner.count_by_severity(parse_severity(&severity)?) as u32)
    }
    #[napi]
    pub fn format_warnings(&self, min_severity: Option<String>) -> Result<String> {
        let sev = parse_severity(min_severity.as_deref().unwrap_or("warning"))?;
        Ok(self.inner.format_warnings(sev))
    }
    #[napi]
    pub fn warning_messages(&self, min_severity: Option<String>) -> Result<Vec<String>> {
        let sev = parse_severity(min_severity.as_deref().unwrap_or("warning"))?;
        Ok(self.inner.warning_messages(sev))
    }
    #[napi]
    pub fn emit_warnings_stderr(&self, min_severity: Option<String>) -> Result<u32> {
        let sev = parse_severity(min_severity.as_deref().unwrap_or("warning"))?;
        Ok(self.inner.emit_warnings_stderr(sev) as u32)
    }
}

/// Probe weave directive (`synop_inspect::ProbeWeaveDirective`).
#[napi]
pub struct NativeProbeWeaveDirective {
    pub(crate) inner: ProbeWeaveDirective,
}

#[napi]
impl NativeProbeWeaveDirective {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        target_path_id: u32,
        point_kind: Option<String>,
        field_mask: Option<BigInt>,
        sink_tag: Option<BigInt>,
        sample_every_n: Option<u32>,
        directive_id: Option<u32>,
        flags: Option<u32>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ProbeWeaveDirective {
                field_mask: field_mask.map_or(1u64, |b| b.get_u64().1),
                sink_tag: sink_tag.map_or(0u64, |b| b.get_u64().1),
                target_path_id,
                directive_id: directive_id.unwrap_or(0),
                sample_every_n: sample_every_n.unwrap_or(1) as u16,
                point_kind: parse_probe_point_kind(point_kind.as_deref().unwrap_or("forward"))?,
                flags: flags.unwrap_or(0) as u8,
                _pad: [0; 4],
            },
        })
    }

    #[napi(getter)]
    pub fn target_path_id(&self) -> u32 {
        self.inner.target_path_id
    }

    #[napi(getter)]
    pub fn field_mask(&self) -> BigInt {
        BigInt::from(self.inner.field_mask)
    }

    #[napi(getter)]
    pub fn sink_tag(&self) -> BigInt {
        BigInt::from(self.inner.sink_tag)
    }

    #[napi(getter)]
    pub fn sample_every_n(&self) -> u32 {
        self.inner.sample_every_n as u32
    }

    #[napi(getter)]
    pub fn directive_id(&self) -> u32 {
        self.inner.directive_id
    }

    #[napi(getter)]
    pub fn flags(&self) -> u32 {
        self.inner.flags as u32
    }

    #[napi(getter)]
    pub fn point_kind(&self) -> String {
        format!("{:?}", self.inner.point_kind)
    }
}

#[napi(object)]
pub struct ProbeStreamRecordInfo {
    pub seq: BigInt,
    pub step_index: BigInt,
    pub path_id: u32,
    pub sink_tag: BigInt,
    pub point_kind: String,
    pub mean: f64,
    pub std: f64,
    pub l2_norm: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub non_finite_count: BigInt,
    pub payload_bytes: u32,
}

#[napi]
pub struct NativeProbeSessionStream {
    pub(super) inner: Arc<ProbeSessionStream>,
}

#[napi]
impl NativeProbeSessionStream {
    #[napi(getter)]
    pub fn session_id(&self) -> BigInt {
        let sid: ProbeSessionId = self.inner.session_id();
        BigInt::from(sid.raw())
    }
    #[napi(getter)]
    pub fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }
    #[napi(getter)]
    pub fn active_signature_bits(&self) -> BigInt {
        BigInt::from(self.inner.active_signature().0)
    }
    #[napi(getter)]
    pub fn published_count(&self) -> BigInt {
        BigInt::from(self.inner.published_count())
    }
    #[napi(getter)]
    pub fn dropped_count(&self) -> BigInt {
        BigInt::from(self.inner.dropped_count())
    }
    #[napi]
    pub fn drain_count(&self) -> u32 {
        self.inner.drain_records().len() as u32
    }
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn publish_record(
        &self,
        step_index: BigInt,
        path_id: u32,
        mean: Option<f64>,
        std: Option<f64>,
        l2_norm: Option<f64>,
        min_val: Option<f64>,
        max_val: Option<f64>,
        non_finite_count: Option<BigInt>,
        point_kind: Option<String>,
        sink_tag: Option<BigInt>,
        payload_bytes: Option<u32>,
    ) -> Result<bool> {
        let rec = ProbeStreamRecord {
            seq: 0,
            step_index: step_index.get_u64().1,
            path_id,
            sink_tag: sink_tag.map_or(0u64, |b| b.get_u64().1),
            point_kind: parse_probe_point_kind(point_kind.as_deref().unwrap_or("forward"))?,
            mean: mean.unwrap_or(0.0),
            std: std.unwrap_or(0.0),
            l2_norm: l2_norm.unwrap_or(0.0),
            min_val: min_val.unwrap_or(0.0),
            max_val: max_val.unwrap_or(0.0),
            non_finite_count: non_finite_count.map_or(0u64, |b| b.get_u64().1),
            payload_bytes: payload_bytes.unwrap_or(64) as usize,
        };
        Ok(self.inner.publish_record(rec))
    }
    #[napi]
    pub fn drain_records(&self) -> Vec<ProbeStreamRecordInfo> {
        self.inner
            .drain_records()
            .into_iter()
            .map(|r| ProbeStreamRecordInfo {
                seq: BigInt::from(r.seq),
                step_index: BigInt::from(r.step_index),
                path_id: r.path_id,
                sink_tag: BigInt::from(r.sink_tag),
                point_kind: format!("{:?}", r.point_kind),
                mean: r.mean,
                std: r.std,
                l2_norm: r.l2_norm,
                min_val: r.min_val,
                max_val: r.max_val,
                non_finite_count: BigInt::from(r.non_finite_count),
                payload_bytes: r.payload_bytes as u32,
            })
            .collect()
    }
}
