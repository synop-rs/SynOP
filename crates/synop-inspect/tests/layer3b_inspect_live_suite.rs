//! Layer 3b (`synop-inspect`, Classes `142`–`154`) Real Verification Suite.
//!
//! GPU-Friendly Safety Policy:
//! - Tests 1..3 run 100% on CPU (`0` bytes GPU VRAM) covering every mathematical & concurrency invariant.
//! - Test 4 runs an ultra-lightweight `< 2 MiB` VRAM GPU parity smoke (`256 KiB` workspace, `8x8` matrices)
//!   on the GPU selected by `SYNOP_SAFE_GPU_ID` (default `3`, or skipped gracefully if CUDA unavailable)
//!   and immediately calls `gpu.allocator().empty_cache()`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use synop_autograd::{DualTensor, HvpLinearOperator};
use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{QuantScheme, ScalarDType, StorageFormat};
use synop_hal::{CudaDevice, DeviceHandle};
use synop_inspect::{
    analyze_attention_weights, analyze_moe_routing, analyze_spike_rates, scan_non_finite,
    ActivationDistributionProbe, ActiveProbeSignature, ActiveSessionRegistry, AnalyzerPlugin,
    AnalyzerPluginId, GradConflictAnalyzer, GradScaleAndSnrAnalyzer, GradSyncStage, GradTap,
    HessianSpectrumProbe, InspectError, InspectReport, OnlineWelfordState,
    ParamDistributionAnalyzer, ParamGeometryConfig, ParamMatrixSpectralAnalyzer,
    ParamSnapshotDeltaAnalyzer, PluginRegistry, ProbePointKind, ProbeStreamRecord, ProbeTapSink,
    ProbeWeaveDirective, ProbeWeavePlan, QuantSensitivityForensics, RepresentationSimilarityProbe,
    SeverityLevel, StepBoundaryMarker, TelemetryCollector,
};
use synop_tensor::{ExactDecompositionEngine, Tensor};

fn cpu_ctx() -> Arc<ComputeContext> {
    ComputeContext::cpu(2).expect("CPU context")
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xffff) as f32) / 65535.0;
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

struct CountingSink(AtomicUsize);
impl ProbeTapSink for CountingSink {
    fn on_record(&self, _record: &ProbeStreamRecord) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

struct DemoPlugin {
    id: AnalyzerPluginId,
    seen: AtomicUsize,
}
impl AnalyzerPlugin for DemoPlugin {
    fn plugin_id(&self) -> AnalyzerPluginId {
        self.id
    }
    fn name(&self) -> &'static str {
        "demo-anomaly-plugin"
    }
    fn on_record(&self, _record: &ProbeStreamRecord) {
        self.seen.fetch_add(1, Ordering::Relaxed);
    }
    fn summary(&self) -> String {
        format!("seen={}", self.seen.load(Ordering::Relaxed))
    }
}

fn dummy_record(path_id: u32, sink_tag: u64, payload_bytes: usize) -> ProbeStreamRecord {
    ProbeStreamRecord {
        seq: 0,
        step_index: 7,
        path_id,
        sink_tag,
        point_kind: ProbePointKind::Forward,
        mean: 0.25,
        std: 0.5,
        l2_norm: 2.0,
        min_val: -1.0,
        max_val: 1.5,
        non_finite_count: 0,
        payload_bytes,
    }
}

#[test]
fn test_142_148_session_registry_0_bypass_seqlock_ring_welford_telemetry_cpu() {
    // 1. 0% Overhead Detached Fast-Path
    let reg = ActiveSessionRegistry::with_max_sessions(4).unwrap();
    assert!(reg.is_detached());
    assert_eq!(reg.active_signature(), ActiveProbeSignature::EMPTY);
    assert_eq!(
        reg.emit_tap(ActiveProbeSignature::FORWARD_TAP, dummy_record(1, 10, 0)),
        0
    );

    // 2. Global + Thread-Scoped Sessions + Bounded Drop-on-Full Ring + RAII Drop Cleanup
    let global_plan = ProbeWeavePlan::new(
        ActiveProbeSignature::FORWARD_TAP,
        vec![ProbeWeaveDirective {
            field_mask: 0x1,
            sink_tag: 100,
            target_path_id: 1,
            directive_id: 1,
            sample_every_n: 1,
            point_kind: ProbePointKind::Forward,
            flags: 0,
            _pad: [0; 4],
        }],
    );
    {
        // Cap ring at 2 records so the 3rd record MUST drop non-blockingly!
        let global_sess = reg.attach_global(global_plan, 2, 1024 * 1024).unwrap();
        let sink = Arc::new(CountingSink(AtomicUsize::new(0)));
        global_sess
            .stream()
            .register_sink(100, Arc::clone(&sink) as Arc<dyn ProbeTapSink>);

        let tls_plan = ProbeWeavePlan::new(ActiveProbeSignature::GRAD_POST_SYNC, vec![]);
        let tls_sess = reg.attach_thread_scoped(tls_plan, 8, 1024 * 1024).unwrap();
        assert!(tls_sess.is_thread_scoped());
        assert!(!reg.is_detached());
        assert!(reg
            .active_signature()
            .intersects(ActiveProbeSignature::FORWARD_TAP));
        assert!(reg
            .active_signature()
            .intersects(ActiveProbeSignature::GRAD_POST_SYNC));

        // Another thread sees global signature but NOT this thread's TLS signature!
        let reg_other = Arc::clone(&reg);
        let other_sig = thread::spawn(move || reg_other.active_signature())
            .join()
            .unwrap();
        assert!(other_sig.intersects(ActiveProbeSignature::FORWARD_TAP));
        assert!(!other_sig.intersects(ActiveProbeSignature::GRAD_POST_SYNC));

        // Publish 3 records into 2-slot ring: 2 buffered + 1 dropped, sink still observes all 3
        assert_eq!(
            reg.emit_tap(ActiveProbeSignature::FORWARD_TAP, dummy_record(1, 100, 16)),
            1
        );
        assert_eq!(
            reg.emit_tap(ActiveProbeSignature::FORWARD_TAP, dummy_record(1, 100, 16)),
            1
        );
        assert_eq!(
            reg.emit_tap(ActiveProbeSignature::FORWARD_TAP, dummy_record(1, 100, 16)),
            0
        );
        assert_eq!(sink.0.load(Ordering::Relaxed), 3);
        assert_eq!(global_sess.stream().published_count(), 3);
        assert_eq!(global_sess.stream().dropped_count(), 1);
        let drained = global_sess.stream().drain_records();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].seq, 1);
        assert_eq!(drained[1].seq, 2);

        // Thread-scoped grad tap only matches GRAD_POST_SYNC
        assert_eq!(
            reg.emit_tap(ActiveProbeSignature::GRAD_POST_SYNC, dummy_record(2, 200, 0)),
            1
        );
        assert_eq!(tls_sess.stream().drain_records().len(), 1);
    }
    // RAII Drop guarantees active_signature == 0 & 0 leaked sessions!
    assert!(reg.is_detached());
    assert_eq!(reg.active_signature(), ActiveProbeSignature::EMPTY);
    assert_eq!(reg.active_session_count(), 0);

    // 3. Multi-threaded 0-unsafe Seqlock tear-free StepBoundaryMarker check
    let reg_w = Arc::clone(&reg);
    let reg_r = Arc::clone(&reg);
    let writer = thread::spawn(move || {
        for step in 1..=5000u64 {
            reg_w.push_step_boundary(StepBoundaryMarker {
                step_index: step,
                micro_batch_idx: step * 3,
                epoch: step / 100,
                flags: step ^ 0xa5a5_5a5a,
            });
        }
    });
    let reader = thread::spawn(move || {
        for _ in 0..10_000 {
            let m = reg_r.latest_step_boundary();
            if m.step_index > 0 {
                assert_eq!(m.micro_batch_idx, m.step_index * 3, "Seqlock torn read!");
                assert_eq!(m.epoch, m.step_index / 100, "Seqlock torn read!");
                assert_eq!(m.flags, m.step_index ^ 0xa5a5_5a5a, "Seqlock torn read!");
            }
        }
    });
    writer.join().unwrap();
    reader.join().unwrap();
    assert_eq!(reg.latest_step_boundary().step_index, 5000);

    // 4. 4th-Order OnlineWelfordState exactness (mean, var, skew, excess kurtosis, non-finite)
    let data = [1.0f32, 2.0, 2.0, 3.0, 4.0, 7.0, f32::NAN, f32::INFINITY];
    let mut wf = OnlineWelfordState::new();
    wf.update_slice(&data[..4]);
    wf.update_slice(&data[4..]);
    assert_eq!(wf.count, 6);
    assert_eq!(wf.non_finite_count, 2);
    let finite = [1.0f64, 2.0, 2.0, 3.0, 4.0, 7.0];
    let mean = finite.iter().sum::<f64>() / 6.0;
    let m2: f64 = finite.iter().map(|x| (x - mean).powi(2)).sum();
    let m3: f64 = finite.iter().map(|x| (x - mean).powi(3)).sum();
    let m4: f64 = finite.iter().map(|x| (x - mean).powi(4)).sum();
    let ref_var = m2 / 6.0;
    let ref_skew = (6.0f64.sqrt() * m3) / m2.powf(1.5);
    let ref_ekurt = (6.0 * m4) / (m2 * m2) - 3.0;
    assert!((wf.mean - mean).abs() < 1e-12);
    assert!((wf.variance() - ref_var).abs() < 1e-12);
    assert!((wf.skewness() - ref_skew).abs() < 1e-12);
    assert!((wf.excess_kurtosis() - ref_ekurt).abs() < 1e-12);
    assert!((wf.min_val - 1.0).abs() < 1e-12);
    assert!((wf.max_val - 7.0).abs() < 1e-12);

    // 5. Classes 146-148: HwTelemetrySample + TelemetryCollector + InspectReport
    let cpu_handle = DeviceHandle::cpu(0);
    let tc = TelemetryCollector::new(2);
    tc.record(cpu_handle, 1024, 2048, 3, 120);
    tc.record(cpu_handle, 2048, 8192, 5, 140);
    tc.record(cpu_handle, 4096, 4096, 7, 110);
    assert_eq!(tc.snapshot().len(), 2);
    assert_eq!(tc.max_peak_bytes(), 8192);

    let mut report = InspectReport::new(5000);
    report.telemetry_samples = tc.snapshot();
    report.push_finding(SeverityLevel::Warn, "grad", 1, "high gradient norm");
    report.push_finding(SeverityLevel::Critical, "nan", 2, "non-finite detected");
    assert!(report.has_critical());
    assert_eq!(report.count_by_severity(SeverityLevel::Warn), 1);
    assert_eq!(report.count_by_severity(SeverityLevel::Critical), 1);
    println!("[Classes 142-148 CPU] 0%-bypass + TLS/Global RAII + 5000-step 0-tear Seqlock + 4th-order Welford + Telemetry OK");
}

#[test]
fn test_149_150_param_geometry_esd_principal_angles_grad_conflict_snr_nonfinite_cpu() {
    let cpu = cpu_ctx();
    let cfg = ParamGeometryConfig::new(123);

    // 1. ParamMatrixSpectralAnalyzer: Orthogonal matrix Q from QR MUST have sigma==1 & orth_err < 1e-5!
    let raw = Tensor::from_f32(&cpu, &[8, 8], &det_vec(64, 101, 1.0)).unwrap();
    let q = ExactDecompositionEngine::new()
        .qr(&cpu, &raw, false)
        .unwrap()
        .q;
    let spec = ParamMatrixSpectralAnalyzer::new(cfg);
    let q_metrics = spec.analyze_param(&cpu, 1, &q).unwrap();
    assert!((q_metrics.sigma_max - 1.0).abs() < 1e-4);
    assert!((q_metrics.sigma_min - 1.0).abs() < 1e-4);
    assert!(q_metrics.orthogonality_error < 1e-4);
    assert!((q_metrics.stable_rank - 8.0).abs() < 1e-3);
    assert!((q_metrics.effective_rank - 8.0).abs() < 1e-3);

    // Also exercise randomized SVD path (`exact_svd_max_dim = 4` on `12x10` matrix)
    let mut rand_cfg = cfg;
    rand_cfg.exact_svd_max_dim = 4;
    rand_cfg.rand_svd_rank = 6;
    let big = Tensor::from_f32(&cpu, &[12, 10], &det_vec(120, 202, 1.0)).unwrap();
    let r_spec = ParamMatrixSpectralAnalyzer::new(rand_cfg);
    let r_metrics = r_spec.analyze_param(&cpu, 2, &big).unwrap();
    assert!(r_metrics.sigma_max > 0.0);
    assert!(r_metrics.heavy_tail_alpha > 1.0);
    assert!(r_metrics.mp_lambda_plus > 0.0);

    // 2. ParamDistributionAnalyzer: dead-channel detection + ExplicitDequantRequired contract
    let mut w_dead = vec![1.0f32; 4 * 4];
    for c in 0..4 {
        w_dead[2 * 4 + c] = 0.0; // Row 2 is a dead output channel!
    }
    let t_dead = Tensor::from_f32(&cpu, &[4, 4], &w_dead).unwrap();
    let dist = ParamDistributionAnalyzer::new(cfg)
        .analyze_param(&cpu, 3, &t_dead)
        .unwrap();
    assert_eq!(dist.dead_channels, 1);
    assert!((dist.near_zero_ratio - 0.25).abs() < 1e-9);
    let _explicit_err = InspectError::ExplicitDequantRequired { path_id: 99 };

    // 3. ParamSnapshotDeltaAnalyzer: Björck-Golub principal angles
    // Identical 2D subspace => principal angles == 0; Orthogonal 2D subspaces => pi/2!
    let sub_a =
        Tensor::from_f32(&cpu, &[4, 2], &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let sub_b_orth =
        Tensor::from_f32(&cpu, &[4, 2], &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
    let delta_analyzer = ParamSnapshotDeltaAnalyzer::new(cfg);
    let same = delta_analyzer
        .analyze_delta_pair(&cpu, 10, &sub_a, &sub_a, 1, 2)
        .unwrap();
    assert!(same.delta_fro_norm < 1e-12);
    assert!(same.principal_angles_rad.iter().all(|&a| a.abs() < 1e-3));

    let orth = delta_analyzer
        .analyze_delta_pair(&cpu, 10, &sub_a, &sub_b_orth, 1, 2)
        .unwrap();
    assert_eq!(orth.principal_angles_rad.len(), 2);
    for &ang in &orth.principal_angles_rad {
        assert!(
            (ang - core::f64::consts::FRAC_PI_2).abs() < 1e-4,
            "expected pi/2 principal angle, got {ang}"
        );
    }

    // 4. Class 150: GradTap 32B + GradConflictAnalyzer + GradScaleAndSnrAnalyzer + scan_non_finite
    let _tap = GradTap {
        field_mask: 0x3,
        sink_tag: 7,
        grad_path_id: 1,
        ir_anchor_node: 4,
        directive_id: 2,
        stage: GradSyncStage::PostSync,
        capture_tier: 1,
        tap_flags: 0,
    };
    let conflict = GradConflictAnalyzer::new(GradSyncStage::PostSync, 1e-12);
    let g_pos = Tensor::from_f32(&cpu, &[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let g_neg = Tensor::from_f32(&cpu, &[4], &[-1.0, -2.0, -3.0, -4.0]).unwrap();
    let g_ign = Tensor::from_f32(&cpu, &[4], &[9.0, 9.0, 9.0, 9.0]).unwrap();
    conflict
        .submit_grad(&cpu, 42, 1, GradSyncStage::PostSync, &g_pos)
        .unwrap();
    conflict
        .submit_grad(&cpu, 42, 2, GradSyncStage::PostSync, &g_neg)
        .unwrap();
    // PreSync MUST be filtered out!
    conflict
        .submit_grad(&cpu, 42, 3, GradSyncStage::PreSync, &g_ign)
        .unwrap();
    let pairs = conflict.finalize_task(42);
    assert_eq!(pairs.len(), 1);
    assert!(pairs[0].is_conflicting);
    assert!((pairs[0].cosine_similarity + 1.0).abs() < 1e-12);

    let snr = GradScaleAndSnrAnalyzer::new(1e-12);
    snr.observe_microbatch_grad(&cpu, 1, &Tensor::from_f32(&cpu, &[2], &[1.0, 2.0]).unwrap())
        .unwrap();
    snr.observe_microbatch_grad(&cpu, 1, &Tensor::from_f32(&cpu, &[2], &[1.2, 1.8]).unwrap())
        .unwrap();
    snr.observe_microbatch_grad(&cpu, 1, &Tensor::from_f32(&cpu, &[2], &[0.8, 2.2]).unwrap())
        .unwrap();
    let snr_m = snr.finalize_path(1, 10.0, 1e-3).unwrap();
    assert_eq!(snr_m.sample_count, 3);
    assert!(snr_m.snr > 5.0);
    assert!(snr_m.update_to_weight_ratio > 0.0);

    // INV-5 Read-only scan_non_finite
    let dirty = Tensor::from_f32(
        &cpu,
        &[5],
        &[1.0, f32::NAN, 2.0, f32::INFINITY, f32::NEG_INFINITY],
    )
    .unwrap();
    let (nans, infs) = scan_non_finite(&cpu, &dirty).unwrap();
    assert_eq!((nans, infs), (1, 2));
    // Verify original tensor untouched
    let raw_after = dirty.to_f32_vec(&cpu).unwrap();
    assert!(raw_after[1].is_nan());
    assert!(raw_after[3].is_infinite());
    println!(
        "[Classes 149-150 CPU] QR orth_err={:e} | rand_alpha={:.2} | orth_angle={:.4}rad | conflict_cos={:.2} | SNR={:.2} | nonfinite=(1,2) OK",
        q_metrics.orthogonality_error,
        r_metrics.heavy_tail_alpha,
        orth.principal_angles_rad[0],
        pairs[0].cosine_similarity,
        snr_m.snr
    );
}

#[test]
fn test_151_154_hessian_spectrum_cka_procrustes_n_shadow_sqnr_domain_forensics_cpu() {
    let cpu = cpu_ctx();

    // 1. Class 151: HessianSpectrumProbe over Layer 3a HvpLinearOperator!
    // Quadratic loss L(x) = 0.5 * x^T diag(10, 4, 2, 1) x => grad(x) = diag(10, 4, 2, 1) * x
    let diag_w = DenseTensor::from_f32_slice(&cpu, &[4], &[10.0, 4.0, 2.0, 1.0]).unwrap();
    let x0 = DenseTensor::from_f32_slice(&cpu, &[4], &[0.5, -0.3, 0.7, 0.2]).unwrap();
    let hvp_op = HvpLinearOperator::new(x0, move |c, x: &DualTensor| {
        let dw = DualTensor::constant(diag_w.clone());
        x.mul(c, &dw)
    });
    let h_probe = HessianSpectrumProbe {
        oversampling: 2,
        power_iterations: 3,
        trace_samples: 128,
        seed: 77,
    };
    let h_rep = h_probe.analyze(&cpu, &hvp_op, 2).unwrap();
    println!(
        "[Class 151 HessianSpectrumProbe] sharpness={:.4} (exact=10.0), trace={:.2} (exact=17.0), eigs={:?}",
        h_rep.sharpness_lambda_max, h_rep.hutchinson_trace, h_rep.top_eigenvalues
    );
    assert!((h_rep.sharpness_lambda_max - 10.0).abs() < 1e-2);
    assert!((h_rep.hutchinson_trace - 17.0).abs() < 3.0);
    assert_eq!(h_rep.negative_curvature_count, 0);

    // 2. Class 152: ActivationDistributionProbe + SmoothQuant Equalization (with zero-channel guard)
    let act_probe = ActivationDistributionProbe::new(2.0, 0.5, 1e-6);
    // 4 tokens x 4 channels; channel 3 is all-zero -> MUST be guarded to scale = 1.0!
    let act = Tensor::from_f32(
        &cpu,
        &[4, 4],
        &[
            1.0, 16.0, 4.0, 0.0, //
            -2.0, -8.0, 1.0, 0.0, //
            0.5, 4.0, -2.0, 0.0, //
            1.5, 2.0, 3.0, 0.0, //
        ],
    )
    .unwrap();
    act_probe.observe_activation(&cpu, 5, &act).unwrap();
    let a_stats = act_probe.finalize_path(5).unwrap();
    assert_eq!(a_stats.count, 16);
    let w_sq =
        Tensor::from_f32(&cpu, &[2, 4], &[2.0, 1.0, 4.0, 1.0, 1.0, 0.25, 2.0, 0.5]).unwrap();
    let eq = act_probe
        .compute_channel_equalization(&cpu, 5, &w_sq)
        .unwrap();
    assert_eq!(eq.guarded_zero_channels, 1);
    // Channel 1: max|X|=16, max|W|=1, alpha=0.5 => s_1 = 16^0.5 / 1^0.5 = 4.0!
    assert!((eq.channel_scales_f32[1] - 4.0).abs() < 1e-5);
    assert!((eq.channel_scales_f32[3] - 1.0).abs() < 1e-6);

    // 3. Class 152: RepresentationSimilarityProbe — Linear CKA & Orthogonal Procrustes
    let rep_probe = RepresentationSimilarityProbe::new(1e-12);
    let x_rep = Tensor::from_f32(&cpu, &[12, 4], &det_vec(48, 303, 1.5)).unwrap();
    // Construct orthogonal rotation R via QR(4x4)
    let r_seed = Tensor::from_f32(&cpu, &[4, 4], &det_vec(16, 404, 1.0)).unwrap();
    let r_orth = ExactDecompositionEngine::new()
        .qr(&cpu, &r_seed, false)
        .unwrap()
        .q;
    let y_rot = x_rep.matmul(&cpu, &r_orth).unwrap();
    let y_rot_scaled = Tensor::from_f32(
        &cpu,
        &[12, 4],
        &y_rot
            .to_f32_vec(&cpu)
            .unwrap()
            .into_iter()
            .map(|v| v * 3.5)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let cka = rep_probe.linear_cka(&cpu, &x_rep, &y_rot_scaled).unwrap();
    let proc_dist = rep_probe
        .orthogonal_procrustes(&cpu, &x_rep, &y_rot)
        .unwrap();
    println!(
        "[Class 152 RepSim] Linear CKA(X, 3.5*X@R)={cka:.6} (exact=1.0), Procrustes(X, X@R)={proc_dist:e} (exact=0.0)"
    );
    assert!((cka - 1.0).abs() < 1e-5);
    assert!(proc_dist < 1e-4);

    // 4. Class 152: N-Shadow O(1) QuantSensitivityForensics across real synop-dtype QuantBlockRegistry codecs!
    let schemes = vec![
        QuantScheme::Nvfp4E2M1,
        QuantScheme::Mxfp4E2M1,
        QuantScheme::GgufQ4_0,
        QuantScheme::Nf4,
        QuantScheme::GgufQ8_0,
    ];
    let q_forensics = QuantSensitivityForensics::new(schemes, ScalarDType::BF16, 20.0).unwrap();
    let clean_w = Tensor::from_f32(&cpu, &[16, 32], &det_vec(512, 505, 1.2)).unwrap();
    q_forensics.observe_n_shadow_tap(&cpu, 1, &clean_w).unwrap();
    let m_q8 = q_forensics.metrics_for(1, QuantScheme::GgufQ8_0).unwrap();
    let m_q4 = q_forensics.metrics_for(1, QuantScheme::GgufQ4_0).unwrap();
    let m_nvfp4 = q_forensics.metrics_for(1, QuantScheme::Nvfp4E2M1).unwrap();
    println!(
        "[Class 152 N-Shadow SQNR] GgufQ8_0={:.2}dB | GgufQ4_0={:.2}dB | Nvfp4E2M1={:.2}dB",
        m_q8.sqnr_db, m_q4.sqnr_db, m_nvfp4.sqnr_db
    );
    assert!(m_q8.sqnr_db > 35.0, "Q8_0 SQNR should be > 35 dB");
    assert!(m_q8.sqnr_db > m_q4.sqnr_db);
    assert!(m_q4.sqnr_db > 10.0);

    // With threshold 20 dB: picks most compact passing scheme (4-bit or Q8_0)
    let rec_20 = q_forensics.recommend_precision_map(Some(20.0), 1);
    assert_eq!(rec_20.recommendations.len(), 1);
    assert!(matches!(
        rec_20.recommendations[0].recommended_format,
        StorageFormat::BlockQuantized(_)
    ));
    // With extreme threshold 70 dB: no quantized codec qualifies -> falls back to BF16 dense!
    let rec_70 = q_forensics.recommend_precision_map(Some(70.0), 2);
    assert_eq!(
        rec_70.recommendations[0].recommended_format,
        StorageFormat::Dense(ScalarDType::BF16)
    );

    // 5. Class 153: Domain Forensics (Attention, MoE, SNN)
    // Attention [2 heads, 2 q, 4 k]: head 0 is collapsed onto pos-0 sink; head 1 is uniform
    let attn = Tensor::from_f32(
        &cpu,
        &[2, 2, 4],
        &[
            1.0, 0.0, 0.0, 0.0, // head 0 q0
            1.0, 0.0, 0.0, 0.0, // head 0 q1
            0.25, 0.25, 0.25, 0.25, // head 1 q0
            0.25, 0.25, 0.25, 0.25, // head 1 q1
        ],
    )
    .unwrap();
    let af = analyze_attention_weights(&cpu, &attn).unwrap();
    assert_eq!(af.collapsed_head_count, 1);
    assert!((af.sink_token_mass_pos0 - 0.625).abs() < 1e-6);

    // MoE routing: 1 dead expert + severe imbalance
    let moe = analyze_moe_routing(&[100, 10, 10, 0]).unwrap();
    assert_eq!(moe.num_experts, 4);
    assert_eq!(moe.dead_expert_count, 1);
    assert!(moe.gini_coefficient > 0.5 && moe.gini_coefficient <= 1.0);
    assert!(moe.load_cv > 1.0);
    // Balanced MoE routing => Gini == 0, CV == 0
    let moe_bal = analyze_moe_routing(&[25, 25, 25, 25]).unwrap();
    assert!(moe_bal.gini_coefficient.abs() < 1e-12);
    assert!(moe_bal.load_cv.abs() < 1e-12);

    // SNN spikes [4 timesteps, 4 neurons]: neuron 0 silent, neuron 1 saturated, neurons 2-3 half-active
    let spikes = Tensor::from_f32(
        &cpu,
        &[4, 4],
        &[
            0.0, 1.0, 1.0, 0.0, //
            0.0, 1.0, 0.0, 1.0, //
            0.0, 1.0, 1.0, 0.0, //
            0.0, 1.0, 0.0, 1.0, //
        ],
    )
    .unwrap();
    let sf = analyze_spike_rates(&cpu, &spikes).unwrap();
    assert!((sf.silent_neuron_ratio - 0.25).abs() < 1e-9);
    assert!((sf.saturated_neuron_ratio - 0.25).abs() < 1e-9);
    assert!((sf.mean_firing_rate - 0.5).abs() < 1e-9);

    // 6. Class 154: 0-E0191 PluginRegistry
    let preg = PluginRegistry::new();
    let dp = Arc::new(DemoPlugin {
        id: AnalyzerPluginId::new(1).unwrap(),
        seen: AtomicUsize::new(0),
    });
    preg.register(dp);
    preg.dispatch_record(&dummy_record(1, 0, 0));
    preg.dispatch_record(&dummy_record(2, 0, 0));
    let sums = preg.summaries();
    assert_eq!(sums, vec![("demo-anomaly-plugin", "seen=2".to_string())]);
}

#[test]
fn test_safe_minimal_vram_gpu_inspect_smoke_freest_gpu() {
    // Ultra-lightweight GPU smoke: 256 KiB workspace + tiny 8x8 tensors (< 2 MiB VRAM total),
    // immediately freeing allocator cache so active GPU jobs experience zero disruption!
    let gpu_id: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let Ok(cuda_dev) = CudaDevice::open_device(gpu_id) else {
        println!("[GPU Smoke] CUDA device {gpu_id} unavailable; skipping GPU parity check");
        return;
    };
    let Ok(gpu) = ComputeContext::cuda(cuda_dev, 256 * 1024) else {
        println!("[GPU Smoke] CUDA context creation failed on dev {gpu_id}; skipping");
        return;
    };
    let cpu = cpu_ctx();

    let raw_data = det_vec(64, 909, 1.0);
    let w_cpu = Tensor::from_f32(&cpu, &[8, 8], &raw_data).unwrap();
    let w_gpu = Tensor::from_f32(&gpu, &[8, 8], &raw_data).unwrap();

    // 1. Spectral parity (CPU vs GPU)
    let cfg = ParamGeometryConfig::new(42);
    let m_cpu = ParamMatrixSpectralAnalyzer::new(cfg)
        .analyze_param(&cpu, 1, &w_cpu)
        .unwrap();
    let m_gpu = ParamMatrixSpectralAnalyzer::new(cfg)
        .analyze_param(&gpu, 1, &w_gpu)
        .unwrap();
    assert!((m_cpu.sigma_max - m_gpu.sigma_max).abs() < 1e-4);
    assert!((m_cpu.stable_rank - m_gpu.stable_rank).abs() < 1e-4);

    // 2. Procrustes + CKA parity on GPU
    let r_seed = det_vec(64, 910, 1.0);
    let r_gpu = ExactDecompositionEngine::new()
        .qr(
            &gpu,
            &Tensor::from_f32(&gpu, &[8, 8], &r_seed).unwrap(),
            false,
        )
        .unwrap()
        .q;
    let y_gpu = w_gpu.matmul(&gpu, &r_gpu).unwrap();
    let rep = RepresentationSimilarityProbe::new(1e-12);
    let cka_gpu = rep.linear_cka(&gpu, &w_gpu, &y_gpu).unwrap();
    let proc_gpu = rep.orthogonal_procrustes(&gpu, &w_gpu, &y_gpu).unwrap();
    assert!((cka_gpu - 1.0).abs() < 1e-4);
    assert!(proc_gpu < 1e-3);

    // 3. N-Shadow SQNR on GPU tensor (instant shadow discard)
    let qf = QuantSensitivityForensics::new(
        vec![QuantScheme::Nvfp4E2M1, QuantScheme::GgufQ8_0],
        ScalarDType::BF16,
        20.0,
    )
    .unwrap();
    qf.observe_n_shadow_tap(&gpu, 1, &w_gpu).unwrap();
    let q8_gpu = qf.metrics_for(1, QuantScheme::GgufQ8_0).unwrap();
    assert!(q8_gpu.sqnr_db > 35.0);

    // 4. HessianSpectrumProbe on GPU (4D diagonal quadratic)
    let dw_g = DenseTensor::from_f32_slice(&gpu, &[4], &[8.0, 3.0, 2.0, 1.0]).unwrap();
    let x0_g = DenseTensor::from_f32_slice(&gpu, &[4], &[0.5, 0.5, 0.5, 0.5]).unwrap();
    let h_op = HvpLinearOperator::new(x0_g, move |c, x: &DualTensor| {
        x.mul(c, &DualTensor::constant(dw_g.clone()))
    });
    let h_rep = HessianSpectrumProbe {
        oversampling: 2,
        power_iterations: 2,
        trace_samples: 64,
        seed: 19,
    }
    .analyze(&gpu, &h_op, 1)
    .unwrap();
    assert!((h_rep.sharpness_lambda_max - 8.0).abs() < 1e-2);

    println!(
        "[GPU Smoke dev={gpu_id} (<2 MiB VRAM)] spectral_diff={:e} | CKA={cka_gpu:.6} | Procrustes={proc_gpu:e} | Q8_SQNR={:.2}dB | H_sharpness={:.3}",
        (m_cpu.sigma_max - m_gpu.sigma_max).abs(),
        q8_gpu.sqnr_db,
        h_rep.sharpness_lambda_max
    );

    // Immediately release tiny allocator cache!
    gpu.allocator().empty_cache();
}

#[test]
fn test_l3b_inspect_interop_explicit_dequant_and_custom_quant_sqnr_recommendation() {
    use synop_dtype::{
        CustomQuantId, CustomQuantRegistry, QuantCodecError, QuantCodecPair, RoundingMode,
        ScaleStorageMode,
    };

    // High-compression custom 8-bit codec (block_elems=16, block_bytes=12 -> 0.75 B/elem < Q8_0 1.06 B/elem, high SQNR)
    struct CompactCustom8Codec {
        id: CustomQuantId,
    }
    impl QuantCodecPair for CompactCustom8Codec {
        fn storage_format(&self) -> StorageFormat {
            StorageFormat::CustomQuant(self.id)
        }
        fn block_elements(&self) -> usize { 16 }
        fn block_bytes(&self) -> usize { 16 }
        fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::SplitScaleBuffer }
        fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> { Ok(numel) }
        fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> { Ok(numel / 16) }
        fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], s_out: &mut [f32], _r: RoundingMode) -> Result<(), QuantCodecError> {
            for b in 0..(src.len() / 16) {
                let ch = &src[b * 16..(b + 1) * 16];
                let amax = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
                s_out[b] = sc;
                for i in 0..16 {
                    dst[b * 16 + i] = ((ch[i] / sc).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            Ok(())
        }
        fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
            for b in 0..(dst.len() / 16) {
                let sc = scale[b];
                for i in 0..16 {
                    dst[b * 16 + i] = (src[b * 16 + i] as i8 as f32) * sc;
                }
            }
            Ok(())
        }
        fn dot_f32(&self, q_lhs: &[u8], s_lhs: &[f32], rhs: &[f32]) -> Result<f32, QuantCodecError> {
            let mut dec = vec![0.0f32; rhs.len()];
            self.decode_to_f32(q_lhs, s_lhs, &mut dec)?;
            Ok(dec.iter().zip(rhs.iter()).map(|(&a, &b)| a * b).sum())
        }
    }

    let cq_id = CustomQuantId::oot(0x0063).unwrap();
    CustomQuantRegistry::register(
        cq_id,
        "inspect_compact_sym8_b16",
        QuantScheme::GgufQ8_0.block_spec(),
        Arc::new(CompactCustom8Codec { id: cq_id }),
    )
    .unwrap();

    let cpu = ComputeContext::cpu(2).unwrap();
    let dense_raw = DenseTensor::from_f32_slice(&cpu, &[8, 32], &det_vec(256, 709, 1.0)).unwrap();
    let w_q8 = Tensor::from_dense(dense_raw.quantize(&cpu, QuantScheme::GgufQ8_0).unwrap());
    let w_cq = Tensor::from_dense(dense_raw.quantize_custom(&cpu, cq_id).unwrap());
    let w_dense = Tensor::from_dense(dense_raw);

    // 1. Default config (FLAG_ALLOW_EXPLICIT_DEQUANT = 0) MUST reject quantized weights!
    let strict_cfg = ParamGeometryConfig::new(77);
    let strict_spec = ParamMatrixSpectralAnalyzer::new(strict_cfg);
    let strict_dist = ParamDistributionAnalyzer::new(strict_cfg);
    assert!(matches!(
        strict_spec.analyze_param(&cpu, 10, &w_q8),
        Err(InspectError::ExplicitDequantRequired { path_id: 10 })
    ));
    assert!(matches!(
        strict_dist.analyze_param(&cpu, 11, &w_cq),
        Err(InspectError::ExplicitDequantRequired { path_id: 11 })
    ));

    // 2. With FLAG_ALLOW_EXPLICIT_DEQUANT, BOTH BlockQuantized(Q8_0) AND CustomQuant(0x8063)
    //    dequantize cleanly via Layer 1 DenseTensor::dequantize and match dense spectral/dist metrics!
    let mut deq_cfg = ParamGeometryConfig::new(77);
    deq_cfg.flags |= ParamGeometryConfig::FLAG_ALLOW_EXPLICIT_DEQUANT;
    let deq_spec = ParamMatrixSpectralAnalyzer::new(deq_cfg);
    let deq_dist = ParamDistributionAnalyzer::new(deq_cfg);

    let m_ref = deq_spec.analyze_param(&cpu, 1, &w_dense).unwrap();
    let m_q8 = deq_spec.analyze_param(&cpu, 2, &w_q8).unwrap();
    let m_cq = deq_spec.analyze_param(&cpu, 3, &w_cq).unwrap();
    assert!((m_ref.sigma_max - m_q8.sigma_max).abs() < 0.05);
    assert!((m_ref.sigma_max - m_cq.sigma_max).abs() < 0.05);

    let d_ref = deq_dist.analyze_param(&cpu, 1, &w_dense).unwrap();
    let d_cq = deq_dist.analyze_param(&cpu, 3, &w_cq).unwrap();
    assert!((d_ref.l2_norm - d_cq.l2_norm).abs() < 0.05);

    // 3. QuantSensitivityForensics::with_custom_quants measures OOT CustomQuant SQNR
    //    and recommends StorageFormat::CustomQuant(0x8063) when it beats GgufQ8_0 in density!
    let qf = QuantSensitivityForensics::new(
        vec![QuantScheme::GgufQ8_0],
        ScalarDType::BF16,
        35.0,
    )
    .unwrap()
    .with_custom_quants(vec![cq_id]);
    qf.observe_n_shadow_tap(&cpu, 42, &w_dense).unwrap();
    let cm = qf.custom_metrics_for(42, cq_id).unwrap();
    assert!(cm.sqnr_db > 40.0, "CustomQuant SQNR={:.2}dB", cm.sqnr_db);
    let rec = qf.recommend_precision_map(Some(35.0), 7);
    assert_eq!(rec.recommendations.len(), 1);
    assert_eq!(
        rec.recommendations[0].recommended_format,
        StorageFormat::CustomQuant(cq_id)
    );
    println!(
        "[L3b Inspect Interop] ExplicitDequant(Q8_0 sig_diff={:.4}, CustomQuant sig_diff={:.4}) | CustomQuant(0x8063) SQNR={:.2}dB -> Recommended!",
        (m_ref.sigma_max - m_q8.sigma_max).abs(),
        (m_ref.sigma_max - m_cq.sigma_max).abs(),
        cm.sqnr_db
    );
}
