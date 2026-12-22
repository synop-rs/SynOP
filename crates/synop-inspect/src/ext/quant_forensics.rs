use std::collections::HashMap;
use std::sync::RwLock;

use synop_compute::ComputeContext;
use synop_dtype::{
    CustomQuantId, CustomQuantRegistry, QuantBlockRegistry, QuantCodecPair, QuantScheme,
    RoundingMode, ScalarDType, StorageFormat,
};
use synop_tensor::Tensor;

use crate::session::{InspectError, InspectResult};

/// Per-(path, QuantScheme) O(1) N-Shadow SQNR telemetry record.
#[derive(Debug, Clone, Copy)]
pub struct LayerQuantMetrics {
    pub path_id: u32,
    pub scheme: QuantScheme,
    pub signal_energy: f64,
    pub noise_energy: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub sample_count: u64,
}

/// Per-(path, CustomQuantId) O(1) N-Shadow SQNR telemetry record for open Layer 0 OOT codecs.
#[derive(Debug, Clone, Copy)]
pub struct CustomQuantMetrics {
    pub path_id: u32,
    pub custom_id: CustomQuantId,
    pub signal_energy: f64,
    pub noise_energy: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub sample_count: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantPathRecommendation {
    pub path_id: u32,
    pub recommended_format: StorageFormat,
    pub measured_sqnr_db: f64,
}

/// Downward feedback payload produced by Layer 3b [`QuantSensitivityForensics`] and consumed
/// by Layer 4 `synop-model::PrecisionMapManager`!
#[derive(Debug, Clone)]
pub struct QuantRecommendationReport {
    pub report_epoch: u64,
    pub min_safe_sqnr_db: f32,
    pub fingerprint: u64,
    pub recommendations: Vec<QuantPathRecommendation>,
}

fn measure_codec_shadow_sqnr(
    codec: &dyn QuantCodecPair,
    src: &[f32],
) -> InspectResult<(f64, f64, f64)> {
    let n = src.len();
    let blk = codec.block_elements().max(1);
    let padded_len = n.div_ceil(blk) * blk;
    let mut padded = vec![0.0f32; padded_len];
    padded[..n].copy_from_slice(src);

    let dst_bytes = codec
        .required_dst_bytes(padded_len)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;
    let scale_len = codec
        .required_scale_f32s(padded_len)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;
    let mut q_buf = vec![0u8; dst_bytes];
    let mut s_buf = vec![0.0f32; scale_len];
    let mut recon = vec![0.0f32; padded_len];

    codec
        .encode_from_f32(&padded, &mut q_buf, &mut s_buf, RoundingMode::NearestEven)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;
    codec
        .decode_to_f32(&q_buf, &s_buf, &mut recon)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;

    let mut sig_e = 0.0f64;
    let mut noise_e = 0.0f64;
    let mut max_err = 0.0f64;
    for i in 0..n {
        let a = src[i] as f64;
        let b = recon[i] as f64;
        sig_e += a * a;
        let d = a - b;
        noise_e += d * d;
        max_err = max_err.max(d.abs());
    }
    Ok((sig_e, noise_e, max_err))
}

/// N-Shadow O(1)-Memory Quantization Sensitivity Forensics using real `synop-dtype::QuantBlockRegistry`
/// (all 26 built-in `QuantScheme`s) AND open Layer 0 `CustomQuantRegistry` OOT codecs (`CustomQuantId`)!
pub struct QuantSensitivityForensics {
    candidate_schemes: Box<[QuantScheme]>,
    candidate_custom_quants: Vec<CustomQuantId>,
    fallback_dense_dtype: ScalarDType,
    sqnr_eps: f64,
    default_min_safe_sqnr_db: f32,
    accumulators: RwLock<HashMap<(u32, u16), LayerQuantMetrics>>,
    custom_accumulators: RwLock<HashMap<(u32, u16), CustomQuantMetrics>>,
}

impl QuantSensitivityForensics {
    pub fn new(
        candidate_schemes: Vec<QuantScheme>,
        fallback_dense_dtype: ScalarDType,
        min_safe_sqnr_db: f32,
    ) -> InspectResult<Self> {
        if candidate_schemes.is_empty() {
            return Err(InspectError::InvalidArgument("candidate_schemes cannot be empty"));
        }
        Ok(Self {
            candidate_schemes: candidate_schemes.into_boxed_slice(),
            candidate_custom_quants: Vec::new(),
            fallback_dense_dtype,
            sqnr_eps: 1e-12,
            default_min_safe_sqnr_db: min_safe_sqnr_db,
            accumulators: RwLock::new(HashMap::new()),
            custom_accumulators: RwLock::new(HashMap::new()),
        })
    }

    /// Attaches open Layer 0 [`CustomQuantId`] candidates (resolved from [`CustomQuantRegistry`])
    /// so N-Shadow SQNR evaluation & recommendations seamlessly include OOT quantization schemes!
    pub fn with_custom_quants(mut self, custom_ids: Vec<CustomQuantId>) -> Self {
        self.candidate_custom_quants = custom_ids;
        self
    }

    /// Convenience overload accepting a Layer 1 [`synop_compute::DenseTensor`] directly.
    pub fn observe_n_shadow_dense_tap(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        clean_dense: &synop_compute::DenseTensor,
    ) -> InspectResult<()> {
        let t = Tensor::from_dense(clean_dense.clone());
        self.observe_n_shadow_tap(ctx, path_id, &t)
    }

    /// Evaluates all N candidate built-in `QuantScheme`s and registered OOT `CustomQuantId`s on
    /// `clean_tensor` using real `synop-dtype` block codecs, accumulates signal/noise energy,
    /// and discards shadows immediately.
    pub fn observe_n_shadow_tap(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        clean_tensor: &Tensor,
    ) -> InspectResult<()> {
        let src = clean_tensor.to_f32_vec(ctx)?;
        if src.is_empty() {
            return Ok(());
        }
        {
            let mut acc_map = self.accumulators.write().unwrap_or_else(|e| e.into_inner());
            for &scheme in self.candidate_schemes.iter() {
                let codec = QuantBlockRegistry::codec(scheme);
                let (sig_e, noise_e, max_err) = measure_codec_shadow_sqnr(codec, &src)?;
                let entry = acc_map.entry((path_id, scheme as u16)).or_insert(LayerQuantMetrics {
                    path_id,
                    scheme,
                    signal_energy: 0.0,
                    noise_energy: 0.0,
                    sqnr_db: 0.0,
                    max_abs_err: 0.0,
                    sample_count: 0,
                });
                entry.signal_energy += sig_e;
                entry.noise_energy += noise_e;
                entry.max_abs_err = entry.max_abs_err.max(max_err);
                entry.sample_count += 1;
                entry.sqnr_db = 10.0
                    * ((entry.signal_energy + self.sqnr_eps) / (entry.noise_energy + self.sqnr_eps))
                        .log10();
            }
        }
        if !self.candidate_custom_quants.is_empty() {
            let mut c_map = self.custom_accumulators.write().unwrap_or_else(|e| e.into_inner());
            for &cid in &self.candidate_custom_quants {
                let entry_reg = CustomQuantRegistry::lookup(cid).ok_or_else(|| {
                    InspectError::InvalidArgumentDetail(format!(
                        "unregistered CustomQuantId(0x{:04x})",
                        cid.raw()
                    ))
                })?;
                let (sig_e, noise_e, max_err) =
                    measure_codec_shadow_sqnr(entry_reg.codec.as_ref(), &src)?;
                let entry = c_map.entry((path_id, cid.raw())).or_insert(CustomQuantMetrics {
                    path_id,
                    custom_id: cid,
                    signal_energy: 0.0,
                    noise_energy: 0.0,
                    sqnr_db: 0.0,
                    max_abs_err: 0.0,
                    sample_count: 0,
                });
                entry.signal_energy += sig_e;
                entry.noise_energy += noise_e;
                entry.max_abs_err = entry.max_abs_err.max(max_err);
                entry.sample_count += 1;
                entry.sqnr_db = 10.0
                    * ((entry.signal_energy + self.sqnr_eps) / (entry.noise_energy + self.sqnr_eps))
                        .log10();
            }
        }
        Ok(())
    }

    pub fn metrics_for(&self, path_id: u32, scheme: QuantScheme) -> Option<LayerQuantMetrics> {
        self.accumulators
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(path_id, scheme as u16))
            .copied()
    }

    pub fn custom_metrics_for(&self, path_id: u32, id: CustomQuantId) -> Option<CustomQuantMetrics> {
        self.custom_accumulators
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(path_id, id.raw()))
            .copied()
    }

    /// Picks the most compact candidate (`QuantScheme` OR registered OOT `CustomQuantId`, fewest
    /// bytes/elem) meeting `min_safe_sqnr_db` for each observed path, falling back to
    /// `fallback_dense_dtype` when no quantized format is safe!
    pub fn recommend_precision_map(
        &self,
        min_safe_sqnr_db: Option<f32>,
        report_epoch: u64,
    ) -> QuantRecommendationReport {
        let min_db = min_safe_sqnr_db.unwrap_or(self.default_min_safe_sqnr_db) as f64;
        let map = self.accumulators.read().unwrap_or_else(|e| e.into_inner());
        let cmap = self.custom_accumulators.read().unwrap_or_else(|e| e.into_inner());
        let mut by_path: HashMap<u32, Vec<(StorageFormat, f64, f64)>> = HashMap::new();
        for m in map.values() {
            let c = QuantBlockRegistry::codec(m.scheme);
            let bpe = (c.block_bytes() as f64) / (c.block_elements().max(1) as f64);
            by_path
                .entry(m.path_id)
                .or_default()
                .push((StorageFormat::BlockQuantized(m.scheme), bpe, m.sqnr_db));
        }
        for cm in cmap.values() {
            let bpe = CustomQuantRegistry::lookup(cm.custom_id)
                .map(|e| (e.codec.block_bytes() as f64) / (e.codec.block_elements().max(1) as f64))
                .unwrap_or(f64::INFINITY);
            by_path
                .entry(cm.path_id)
                .or_default()
                .push((StorageFormat::CustomQuant(cm.custom_id), bpe, cm.sqnr_db));
        }
        let mut path_ids: Vec<u32> = by_path.keys().copied().collect();
        path_ids.sort();

        let mut recs = Vec::with_capacity(path_ids.len());
        let mut fp = 0xcbf2_9ce4_8422_2325u64 ^ report_epoch;
        for pid in path_ids {
            let candidates = &by_path[&pid];
            let best = candidates
                .iter()
                .filter(|(_, _, sqnr)| *sqnr >= min_db)
                .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.2.total_cmp(&a.2)));
            let rec = match best {
                Some(&(fmt, _, sqnr)) => QuantPathRecommendation {
                    path_id: pid,
                    recommended_format: fmt,
                    measured_sqnr_db: sqnr,
                },
                None => {
                    let max_sqnr = candidates
                        .iter()
                        .map(|(_, _, sqnr)| *sqnr)
                        .fold(f64::NEG_INFINITY, f64::max);
                    QuantPathRecommendation {
                        path_id: pid,
                        recommended_format: StorageFormat::Dense(self.fallback_dense_dtype),
                        measured_sqnr_db: max_sqnr,
                    }
                }
            };
            fp = fp.wrapping_mul(0x0100_0000_01b3) ^ (pid as u64);
            recs.push(rec);
        }
        QuantRecommendationReport {
            report_epoch,
            min_safe_sqnr_db: min_db as f32,
            fingerprint: fp,
            recommendations: recs,
        }
    }
}
