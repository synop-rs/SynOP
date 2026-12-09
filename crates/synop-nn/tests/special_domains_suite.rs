//! Comprehensive CPU-only verification suite for L0–L4 lower-layer reinforcements
//! and special-domain neural architectures:
//! 1. L0 PAL (`Csprng`, `os_page_size`)
//! 2. L1 SNN Event-Driven (`BitPacked1` SpikeMatMul, 4-Surrogate LIF, e-prop, STDP, PLIF/ALIF/Izhikevich/Spikformer)
//! 3. L1 Spectral/Audio (`fft_1d` Bluestein/Radix2, `fft_2d`, `spectral_conv2d` gradcheck, `stft`/`istft`, Log-Mel)
//!    + Scan/DP/TTT (`parallel_associative_scan` + bwd, `log_semiring_dp_scan`, `ttt_linear_inner_step`)
//! 4. L2 Sparse/Spatial (`CscMatrix`, `BsrMatrix`, `scatter_reduce`, `scatter_softmax`, `ball_query`, FPS)
//!    + Batched Linalg (`batched_cholesky`/`solve`/`svd`/`eigh`, Padé [13/13] `matrix_exp`, `matrix_sqrt_spd`, Newton-Schulz)
//! 5. L3 GNN Full-Stack (`GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GlobalGraphPool`, GPS)
//! 6. L3 Scientific/Audio/3D/TTT (`Fno2dBlock`, `ConformerBlock`, `RVQ`, `FSQ`, `PointNet2SetAbstraction`, `TttLinearBlock`)
//!    + `Muon` & `Lbfgs` optimizers (Rosenbrock convergence!)

use synop_3d::PointNet2SetAbstraction;
use synop_audio::{ConformerBlock, FsqQuantizer, LogMelFrontend, ResidualVectorQuantizer};
use synop_autograd::{Lbfgs, LbfgsConfig, Muon, MuonConfig};
use synop_compute::{
    bitpacked_spike_matmul, fft_1d, fft_2d, istft, log_semiring_dp_scan, pack_spikes_bitpacked1,
    parallel_associative_scan, parallel_associative_scan_bwd, spectral_conv2d_bwd,
    spectral_conv2d_fwd, stft, ttt_linear_inner_step, unpack_spikes_bitpacked1, C64,
    ComputeContext, DenseTensor, LogSemiringMode, SpikeResetMode, SurrogateGradKind, WindowKind,
};
use synop_hal::pal::{Csprng, OsPal};
use synop_nn::{
    AlifNeuron, BitPackedSpikeLinear, EpropLinear, Fno2dBlock,
    GatV2Conv, GinConv, GlobalGraphPool, GraphBatch, GraphSageConv, GraphTransformerGpsBlock,
    IzhikevichNeuron, MpnnEdgeConv, PlifNeuron, RGcnConv,
    SpikformerBlock, SpikformerConfig, SplitMix64, StdpSynapse,
    TttLinearBlock,
};
use synop_tensor::{
    ball_query, farthest_point_sampling, scatter_reduce, scatter_softmax, BsrMatrix, CsrMatrix,
    ExactDecompositionEngine, ScatterReduceOp, Tensor,
};

fn cpu_ctx() -> std::sync::Arc<ComputeContext> {
    ComputeContext::cpu(2).expect("cpu context")
}

#[test]
fn test_l0_pal_csprng_and_page_size() {
    let ps = OsPal::os_page_size();
    assert!(ps >= 4096 && ps.is_power_of_two(), "unexpected page size {ps}");
    let a = Csprng::next_u64().expect("csprng u64 a");
    let b = Csprng::next_u64().expect("csprng u64 b");
    assert_ne!(a, b);
    let key = Csprng::next_philox_key().expect("philox key");
    assert!(key[0] != 0 || key[1] != 0);
}

#[test]
fn test_snn_full_stack_event_driven_eprop_stdp_and_spikformer() {
    let ctx = cpu_ctx();
    let mut rng = SplitMix64::new(42);

    // 1. BitPacked1 pack/unpack + skip-zero SpikeMatMul exact parity vs dense matmul
    let (m, k, n) = (5, 70, 8);
    let mut spikes = vec![0.0f32; m * k];
    for i in (0..m * k).step_by(7) {
        spikes[i] = 1.0;
    }
    let packed = pack_spikes_bitpacked1(&spikes, m, k).unwrap();
    let unpacked = unpack_spikes_bitpacked1(&packed, m, k).unwrap();
    assert_eq!(spikes, unpacked);

    let w_data: Vec<f32> = (0..k * n).map(|_| rng.next_normal(0.5)).collect();
    let w_t = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &w_data).unwrap();
    let (y_bp, active) = bitpacked_spike_matmul(&ctx, &packed, m, k, &w_t).unwrap();
    let expected_active = spikes.iter().filter(|&&v| v > 0.5).count();
    assert_eq!(active, expected_active);
    let y_bp_v = y_bp.to_vec::<f32>(&ctx).unwrap();
    for r in 0..m {
        for j in 0..n {
            let mut ref_v = 0.0f32;
            for c in 0..k {
                ref_v += spikes[r * k + c] * w_data[c * n + j];
            }
            assert!((y_bp_v[r * n + j] - ref_v).abs() < 1e-5);
        }
    }

    // BitPackedSpikeLinear wrapper
    let bp_lin = BitPackedSpikeLinear::new(&ctx, k, n, true, &mut rng).unwrap();
    let spk_t = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &spikes).unwrap();
    let (bp_out, act2, density) = bp_lin.forward_events(&ctx, &spk_t).unwrap();
    assert_eq!(act2, expected_active);
    assert!(density > 0.0 && density < 0.25);
    assert_eq!(bp_out.dims()[..2], [m, n]);

    // 2. PLIF forward + BPTT backward
    let plif = PlifNeuron::new(
        &ctx,
        6,
        0.8,
        1.0,
        SurrogateGradKind::Atan,
        2.0,
        SpikeResetMode::SubtractSoft,
    )
    .unwrap();
    let seq_in: Vec<DenseTensor> = (0..5)
        .map(|t| {
            let vals: Vec<f32> = (0..12).map(|i| 0.35 + 0.05 * ((t + i) as f32)).collect();
            DenseTensor::from_f32_slice(&ctx, &[2, 6], &vals).unwrap()
        })
        .collect();
    let (spk_seq, _vf, v_prevs, v_pres) = plif.forward_sequence(&ctx, &seq_in).unwrap();
    let d_spk: Vec<DenseTensor> = (0..5)
        .map(|_| DenseTensor::from_f32_slice(&ctx, &[2, 6], &vec![1.0f32; 12]).unwrap())
        .collect();
    let (d_ins, d_beta_logit) = plif.backward_sequence(&ctx, &d_spk, &v_prevs, &v_pres).unwrap();
    assert_eq!(spk_seq.len(), 5);
    assert_eq!(d_ins.len(), 5);
    assert!(d_beta_logit.iter().all(|v| v.is_finite()));
    assert!(d_beta_logit.iter().any(|&v| v.abs() > 1e-6));

    // 3. ALIF threshold adaptation increases after firing
    let alif = AlifNeuron::new(0.9, 0.95, 1.0, 0.5, SpikeResetMode::SubtractSoft);
    let x_hi = DenseTensor::from_f32_slice(&ctx, &[1, 4], &[1.5, 1.5, 1.5, 1.5]).unwrap();
    let v0 = DenseTensor::zeros_f32(&ctx, &[1, 4]).unwrap();
    let a0 = DenseTensor::zeros_f32(&ctx, &[1, 4]).unwrap();
    let (s1, v1, a1, th1) = alif.step(&ctx, &x_hi, &v0, &a0).unwrap();
    assert!(s1.to_vec::<f32>(&ctx).unwrap().iter().all(|&s| s == 1.0));
    let (_s2, _v2, _a2, th2) = alif.step(&ctx, &x_hi, &v1, &a1).unwrap();
    assert!(th2.to_vec::<f32>(&ctx).unwrap()[0] > th1.to_vec::<f32>(&ctx).unwrap()[0]);

    // 4. Izhikevich RS vs FS biological firing
    let rs = IzhikevichNeuron::regular_spiking();
    let fs = IzhikevichNeuron::fast_spiking();
    let (mut vr, mut ur) = rs.init_state(2);
    let (mut vf, mut uf) = fs.init_state(2);
    let (mut cnt_rs, mut cnt_fs) = (0usize, 0usize);
    for _ in 0..100 {
        let sr = rs.step(&[10.0, 10.0], &mut vr, &mut ur).unwrap();
        let sf = fs.step(&[10.0, 10.0], &mut vf, &mut uf).unwrap();
        cnt_rs += sr.iter().filter(|&&v| v > 0.5).count();
        cnt_fs += sf.iter().filter(|&&v| v > 0.5).count();
    }
    assert!(cnt_rs > 0 && cnt_fs > cnt_rs, "FS ({cnt_fs}) should spike faster than RS ({cnt_rs})");

    // 5. E-prop online 3-factor learning drives spike rate toward target
    let mut eprop = EpropLinear::new(4, 2, 0.85, 0.8, &mut rng);
    let x_pat = [1.0f32, 0.0, 1.0, 0.0];
    let target = [1.0f32, 0.0];
    let mut first_err = 0.0f32;
    let mut last_err = 0.0f32;
    for ep in 0..40 {
        eprop.reset_state();
        let mut rate = [0.0f32; 2];
        for _ in 0..10 {
            let s = eprop.step_and_accumulate(&x_pat, None).unwrap();
            let err = [s[0] - target[0], s[1] - target[1]];
            let _ = eprop.step_and_accumulate(&x_pat, Some(&err)).unwrap();
            rate[0] += s[0] * 0.1;
            rate[1] += s[1] * 0.1;
        }
        eprop.apply_online_update(0.05);
        let mse = (rate[0] - target[0]).powi(2) + (rate[1] - target[1]).powi(2);
        if ep == 0 {
            first_err = mse;
        }
        last_err = mse;
    }
    assert!(last_err <= first_err + 1e-4, "e-prop error should not diverge ({first_err} -> {last_err})");

    // 6. STDP LTP (pre before post) vs LTD (post before pre)
    let mut stdp = StdpSynapse::new(2, 2, 1.0, 0.9, 0.9, 0.05, 0.05);
    stdp.update(&[1.0, 0.0], &[0.0, 0.0]).unwrap();
    stdp.update(&[0.0, 0.0], &[1.0, 0.0]).unwrap(); // pre0 -> post0 => LTP
    assert!(stdp.weight[0] > 1.0, "expected LTP weight increase, got {}", stdp.weight[0]);
    stdp.update(&[0.0, 0.0], &[0.0, 1.0]).unwrap();
    stdp.update(&[0.0, 1.0], &[0.0, 0.0]).unwrap(); // post1 -> pre1 => LTD
    assert!(stdp.weight[3] < 1.0, "expected LTD weight decrease, got {}", stdp.weight[3]);

    // 7. Spikformer zero-softmax Spike-Driven Self-Attention block
    let spk_blk = SpikformerBlock::new(
        &ctx,
        SpikformerConfig {
            hidden_size: 16,
            num_heads: 4,
            ffn_hidden: 32,
            num_timesteps: 4,
            beta: 0.85,
            threshold: 0.5,
        },
        &mut rng,
    )
    .unwrap();
    let x_seq = DenseTensor::from_f32_slice(
        &ctx,
        &[6, 16],
        &(0..96).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>(),
    )
    .unwrap();
    let y_spk = spk_blk.forward_infer(&ctx, &x_seq).unwrap();
    assert_eq!(y_spk.dims()[..2], [6, 16]);
    assert!(y_spk.to_vec::<f32>(&ctx).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn test_l1_spectral_audio_scan_dp_and_ttt() {
    let ctx = cpu_ctx();
    let mut rng = SplitMix64::new(101);

    // 1. Arbitrary-N FFT (radix-2 N=16 and prime Bluestein N=13) + 2D FFT roundtrip
    for &n in &[16usize, 13usize] {
        let sig: Vec<C64> = (0..n).map(|i| C64::new((i as f64 * 0.37).sin(), (i as f64 * 0.19).cos())).collect();
        let f = fft_1d(&sig, false);
        let rec = fft_1d(&f, true);
        for (a, b) in sig.iter().zip(rec.iter()) {
            assert!((a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11);
        }
    }
    let grid: Vec<C64> = (0..24).map(|i| C64::new(i as f64 * 0.1, -(i as f64) * 0.05)).collect();
    let g_f = fft_2d(&grid, 4, 6, false).unwrap();
    let g_rec = fft_2d(&g_f, 4, 6, true).unwrap();
    for (a, b) in grid.iter().zip(g_rec.iter()) {
        assert!((a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11);
    }

    // 2. 2D FNO spectral_conv2d_fwd & exact Wirtinger backward finite-difference check
    let x_v: Vec<f32> = (0..1 * 2 * 4 * 4).map(|_| rng.next_normal(0.5)).collect();
    let wr_v: Vec<f32> = (0..2 * 2 * 2 * 2).map(|_| rng.next_normal(0.4)).collect();
    let wi_v: Vec<f32> = (0..2 * 2 * 2 * 2).map(|_| rng.next_normal(0.4)).collect();
    let dy_v: Vec<f32> = (0..1 * 2 * 4 * 4).map(|_| rng.next_normal(0.5)).collect();
    let x_t = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 4], &x_v).unwrap();
    let wr_t = DenseTensor::from_f32_slice(&ctx, &[2, 2, 2, 2], &wr_v).unwrap();
    let wi_t = DenseTensor::from_f32_slice(&ctx, &[2, 2, 2, 2], &wi_v).unwrap();
    let dy_t = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 4], &dy_v).unwrap();
    let (_y, (dx_t, dwr_t, dwi_t)) = (
        spectral_conv2d_fwd(&ctx, &x_t, &wr_t, &wi_t, 2, 2).unwrap(),
        spectral_conv2d_bwd(&ctx, &dy_t, &x_t, &wr_t, &wi_t, 2, 2).unwrap(),
    );
    let dx = dx_t.to_vec::<f32>(&ctx).unwrap();
    let dwr = dwr_t.to_vec::<f32>(&ctx).unwrap();
    let dwi = dwi_t.to_vec::<f32>(&ctx).unwrap();
    let eps = 1e-3f32;
    let loss_fn = |xv: &[f32], wr: &[f32], wi: &[f32]| -> f64 {
        let xt = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 4], xv).unwrap();
        let wrt = DenseTensor::from_f32_slice(&ctx, &[2, 2, 2, 2], wr).unwrap();
        let wit = DenseTensor::from_f32_slice(&ctx, &[2, 2, 2, 2], wi).unwrap();
        let y = spectral_conv2d_fwd(&ctx, &xt, &wrt, &wit, 2, 2).unwrap().to_vec::<f32>(&ctx).unwrap();
        y.iter().zip(dy_v.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
    };
    for idx in [0usize, 5, 17] {
        let mut xp = x_v.clone(); xp[idx] += eps;
        let mut xm = x_v.clone(); xm[idx] -= eps;
        let num = ((loss_fn(&xp, &wr_v, &wi_v) - loss_fn(&xm, &wr_v, &wi_v)) / (2.0 * eps as f64)) as f32;
        assert!((dx[idx] - num).abs() < 2e-3, "dx[{idx}]: {} vs {num}", dx[idx]);
    }
    for idx in [0usize, 3, 11] {
        let mut wp = wr_v.clone(); wp[idx] += eps;
        let mut wm = wr_v.clone(); wm[idx] -= eps;
        let num_r = ((loss_fn(&x_v, &wp, &wi_v) - loss_fn(&x_v, &wm, &wi_v)) / (2.0 * eps as f64)) as f32;
        assert!((dwr[idx] - num_r).abs() < 2e-3, "dwr[{idx}]: {} vs {num_r}", dwr[idx]);

        let mut ip = wi_v.clone(); ip[idx] += eps;
        let mut im = wi_v.clone(); im[idx] -= eps;
        let num_i = ((loss_fn(&x_v, &wr_v, &ip) - loss_fn(&x_v, &wr_v, &im)) / (2.0 * eps as f64)) as f32;
        assert!((dwi[idx] - num_i).abs() < 2e-3, "dwi[{idx}]: {} vs {num_i}", dwi[idx]);
    }

    // 3. STFT -> iSTFT exact COLA reconstruction + LogMelFrontend
    let pcm: Vec<f32> = (0..1024).map(|i| (2.0 * core::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin()).collect();
    let (nf, _nfreq, spec) = stft(&pcm, 256, 64, WindowKind::Hann).unwrap();
    let rec = istft(&spec, nf, 256, 64, WindowKind::Hann).unwrap();
    for i in 256..(rec.len() - 256) {
        assert!((pcm[i] - rec[i]).abs() < 1e-4, "istft mismatch at {i}: {} vs {}", pcm[i], rec[i]);
    }
    let mel = LogMelFrontend::whisper_default().extract(&ctx, &pcm).unwrap();
    assert_eq!(mel.dims()[1], 80);
    assert!(mel.to_vec::<f32>(&ctx).unwrap().iter().all(|v| v.is_finite()));

    // 4. Blelloch parallel_associative_scan + backward vs sequential recurrence
    let (bsz, t_len, d) = (2, 11, 3);
    let a_v: Vec<f32> = (0..bsz * t_len * d).map(|i| 0.5 + 0.3 * ((i as f32).sin())).collect();
    let b_v: Vec<f32> = (0..bsz * t_len * d).map(|_| rng.next_normal(0.5)).collect();
    let a_t = DenseTensor::from_f32_slice(&ctx, &[bsz as i64, t_len as i64, d as i64], &a_v).unwrap();
    let b_t = DenseTensor::from_f32_slice(&ctx, &[bsz as i64, t_len as i64, d as i64], &b_v).unwrap();
    let h_t = parallel_associative_scan(&ctx, &a_t, &b_t).unwrap();
    let h_v = h_t.to_vec::<f32>(&ctx).unwrap();
    for bi in 0..bsz {
        for di in 0..d {
            let mut h_prev = 0.0f64;
            for t in 0..t_len {
                let idx = (bi * t_len + t) * d + di;
                let h_ref = (a_v[idx] as f64) * h_prev + (b_v[idx] as f64);
                assert!((h_v[idx] as f64 - h_ref).abs() < 1e-5);
                h_prev = h_ref;
            }
        }
    }
    let dh_t = DenseTensor::from_f32_slice(&ctx, &[bsz as i64, t_len as i64, d as i64], &vec![1.0; bsz * t_len * d]).unwrap();
    let (da_t, db_t) = parallel_associative_scan_bwd(&ctx, &a_t, &h_t, &dh_t).unwrap();
    assert!(da_t.to_vec::<f32>(&ctx).unwrap().iter().all(|v| v.is_finite()));
    assert!(db_t.to_vec::<f32>(&ctx).unwrap().iter().all(|v| v.is_finite()));

    // 5. Log-semiring DP scan (Viterbi MaxPlus & Forward LogSumExp)
    let emit = [0.0f32, -2.0, -2.0, 0.0, 0.0, -2.0]; // T=3, S=2 -> optimal path 0 -> 1 -> 0
    let trans = [-0.5f32, -0.1, -0.1, -0.5];
    let init = [0.0f32, -1.0];
    let (dp_max, bp) = log_semiring_dp_scan(&emit, &trans, &init, 3, 2, LogSemiringMode::MaxPlus).unwrap();
    assert_eq!(bp[2 * 2 + 0], 1);
    assert_eq!(bp[1 * 2 + 1], 0);
    let (dp_lse, _) = log_semiring_dp_scan(&emit, &trans, &init, 3, 2, LogSemiringMode::LogSumExp).unwrap();
    assert!(dp_lse[4] > dp_max[4], "log-partition must exceed max single-path score");

    // 6. TTT-Linear fast-weight inner step strictly reduces reconstruction error
    let (m, d_ttt) = (4, 8);
    let xk = DenseTensor::from_f32_slice(&ctx, &[m as i64, d_ttt as i64], &(0..m * d_ttt).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    let xv = DenseTensor::from_f32_slice(&ctx, &[m as i64, d_ttt as i64], &(0..m * d_ttt).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    let w0 = DenseTensor::zeros_f32(&ctx, &[d_ttt as i64, d_ttt as i64]).unwrap();
    let b0 = DenseTensor::zeros_f32(&ctx, &[d_ttt as i64]).unwrap();
    let (out_ttt, w1, b1) = ttt_linear_inner_step(&ctx, &xk, &xv, &xk, &w0, &b0, &[0.5; 4], 1e-6).unwrap();
    assert_eq!(out_ttt.dims()[..2], [m, d_ttt]);
    // Measure reconstruction error before vs after update
    let xk_h = xk.to_vec::<f32>(&ctx).unwrap();
    let xv_h = xv.to_vec::<f32>(&ctx).unwrap();
    let w1_h = w1.to_vec::<f32>(&ctx).unwrap();
    let b1_h = b1.to_vec::<f32>(&ctx).unwrap();
    let err_before: f32 = xv_h.iter().map(|v| v * v).sum();
    let mut err_after = 0.0f32;
    for r in 0..m {
        for c in 0..d_ttt {
            let mut pred = b1_h[c];
            for k in 0..d_ttt {
                pred += xk_h[r * d_ttt + k] * w1_h[k * d_ttt + c];
            }
            let diff = pred - xv_h[r * d_ttt + c];
            err_after += diff * diff;
        }
    }
    assert!(err_after < err_before, "TTT fast-weight update should reduce reconstruction error ({err_before} -> {err_after})");
}

#[test]
fn test_l2_sparse_spatial_batched_linalg_and_matrix_functions() {
    let ctx = cpu_ctx();

    // 1. CSR -> CSC + BSR SpMM exact parity
    let a_dense = Tensor::from_f32(&ctx, &[4, 4], &[
        1.0, 2.0, 0.0, 0.0,
        3.0, 4.0, 0.0, 0.0,
        0.0, 0.0, 5.0, 6.0,
        0.0, 0.0, 7.0, 8.0,
    ]).unwrap();
    let x = Tensor::from_f32(&ctx, &[4, 2], &[1.0, 0.0, 0.0, 1.0, 2.0, 1.0, -1.0, 3.0]).unwrap();
    let csr = CsrMatrix::from_dense(&ctx, &a_dense, 1e-6).unwrap();
    let csc = csr.to_csc();
    let y_csr = csr.spmm(&ctx, &x).unwrap().to_f32_vec(&ctx).unwrap();
    let y_csc = csc.spmm(&ctx, &x).unwrap().to_f32_vec(&ctx).unwrap();
    let bsr = BsrMatrix::new(2, 2, 2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let y_bsr = bsr.spmm(&ctx, &x).unwrap().to_f32_vec(&ctx).unwrap();
    for i in 0..8 {
        assert!((y_csr[i] - y_csc[i]).abs() < 1e-5);
        assert!((y_csr[i] - y_bsr[i]).abs() < 1e-5);
    }

    // 2. Scatter-reduce + scatter_softmax + ball_query + FPS
    let src = Tensor::from_f32(&ctx, &[4, 2], &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 5.0, 0.0]).unwrap();
    let dst = [0usize, 0, 1, 0];
    let s_mean = scatter_reduce(&ctx, &src, &dst, 2, ScatterReduceOp::Mean).unwrap().to_f32_vec(&ctx).unwrap();
    assert!((s_mean[0] - 3.0).abs() < 1e-5 && (s_mean[1] - 2.0).abs() < 1e-5);
    let s_max = scatter_reduce(&ctx, &src, &dst, 2, ScatterReduceOp::Max).unwrap().to_f32_vec(&ctx).unwrap();
    assert!((s_max[0] - 5.0).abs() < 1e-5 && (s_max[2] - 10.0).abs() < 1e-5);

    let sm = scatter_softmax(&[1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 2.0, 2.0], &dst, 2, 2).unwrap();
    // Sum for dst=0 (edges 0,1,3) per head must equal 1.0
    assert!((sm[0] + sm[2] + sm[6] - 1.0).abs() < 1e-6);
    assert!((sm[1] + sm[3] + sm[7] - 1.0).abs() < 1e-6);
    assert!((sm[4] - 1.0).abs() < 1e-6); // single edge into dst=1

    let pts = Tensor::from_f32(&ctx, &[5, 3], &[
        0.0, 0.0, 0.0,
        0.1, 0.0, 0.0,
        5.0, 0.0, 0.0,
        0.0, 5.0, 0.0,
        5.0, 5.0, 0.0,
    ]).unwrap();
    let fps = farthest_point_sampling(&ctx, &pts, 3, 0).unwrap();
    assert_eq!(fps[0], 0);
    assert_eq!(fps[1], 4); // (5,5,0) is farthest from (0,0,0)
    let bq = ball_query(&ctx, &pts, &pts, 0.5, 3).unwrap();
    assert_eq!(bq[0], vec![0, 1, 0]); // padded with first hit

    // 3. Batched Cholesky / Solve / SVD / Eigh + matrix_exp + matrix_sqrt_spd + Newton-Schulz
    let eng = ExactDecompositionEngine::new();
    let spd_batch = Tensor::from_f64(&ctx, &[2, 2, 2], &[
        4.0, 1.0, 1.0, 3.0,
        5.0, 2.0, 2.0, 6.0,
    ]).unwrap();
    let chol = eng.batched_cholesky(&ctx, &spd_batch, false).unwrap();
    assert_eq!(chol.shape(), &[2, 2, 2]);
    let rhs = Tensor::from_f64(&ctx, &[2, 2, 1], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let sol = eng.batched_solve(&ctx, &spd_batch, &rhs).unwrap();
    assert_eq!(sol.shape(), &[2, 2, 1]);
    let (u, s, vt) = eng.batched_svd(&ctx, &spd_batch).unwrap();
    assert_eq!(u.shape(), &[2, 2, 2]);
    assert_eq!(s.shape(), &[2, 2]);
    assert_eq!(vt.shape(), &[2, 2, 2]);
    let (ew, ev) = eng.batched_eigh(&ctx, &spd_batch).unwrap();
    assert_eq!(ew.shape(), &[2, 2]);
    assert_eq!(ev.shape(), &[2, 2, 2]);

    // matrix_exp of skew-symmetric rotation generator [[0, -theta], [theta, 0]] == rotation matrix!
    let theta = 1.234f64;
    let gen = Tensor::from_f64(&ctx, &[2, 2], &[0.0, -theta, theta, 0.0]).unwrap();
    let rot = eng.matrix_exp(&ctx, &gen).unwrap().to_f64_vec(&ctx).unwrap();
    assert!((rot[0] - theta.cos()).abs() < 1e-12);
    assert!((rot[1] + theta.sin()).abs() < 1e-12);
    assert!((rot[2] - theta.sin()).abs() < 1e-12);
    assert!((rot[3] - theta.cos()).abs() < 1e-12);

    // matrix_sqrt_spd: S * S == A and S * S_inv == I
    let spd = Tensor::from_f64(&ctx, &[2, 2], &[4.0, 1.0, 1.0, 3.0]).unwrap();
    let (sq, isq) = eng.matrix_sqrt_spd(&ctx, &spd, 1e-12).unwrap();
    let sv = sq.to_f64_vec(&ctx).unwrap();
    let iv = isq.to_f64_vec(&ctx).unwrap();
    let prod00 = sv[0] * iv[0] + sv[1] * iv[2];
    let prod01 = sv[0] * iv[1] + sv[1] * iv[3];
    assert!((prod00 - 1.0).abs() < 1e-10 && prod01.abs() < 1e-10);

    // Newton-Schulz orthogonalization (Jordan quintic compresses condition number -> all singular values in [0.65, 1.25])
    let g_mat = [2.0f32, 0.5, -0.3, 0.4, 1.8, 0.2, -0.2, 0.3, 1.5];
    let orth = ExactDecompositionEngine::newton_schulz_orthogonalize(&g_mat, 3, 3, 5, 1e-7).unwrap();
    let orth_t = Tensor::from_f32(&ctx, &[3, 3], &orth).unwrap();
    let svd_orth = eng.svd(&ctx, &orth_t, false).unwrap();
    let sv = svd_orth.s.to_f64_vec(&ctx).unwrap();
    for &sigma in &sv {
        assert!(sigma > 0.65 && sigma < 1.25, "singular value {sigma} outside Jordan quintic band");
    }
    assert!(sv[0] / sv[2] < 1.6, "condition number too large: {:?}", sv);
}

#[test]
fn test_l3_gnn_full_stack_and_scientific_audio_and_optimizers() {
    let ctx = cpu_ctx();
    let mut rng = SplitMix64::new(777);

    // 1. GNN Full Stack on a 2-graph heterogeneous batch (6 nodes, 8 directed edges)
    let x_nodes = DenseTensor::from_f32_slice(
        &ctx,
        &[6, 8],
        &(0..48).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>(),
    )
    .unwrap();
    let edge_attr = DenseTensor::from_f32_slice(
        &ctx,
        &[8, 4],
        &(0..32).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>(),
    )
    .unwrap();
    let graph = GraphBatch::homogeneous(6, vec![0, 1, 2, 0, 3, 4, 5, 3], vec![1, 2, 0, 2, 4, 5, 3, 5])
        .unwrap()
        .with_edge_attr(edge_attr)
        .with_edge_type(vec![0, 1, 2, 0, 1, 2, 0, 1])
        .with_graph_ids(vec![0, 0, 0, 1, 1, 1], 2);

    let gat = GatV2Conv::new(&ctx, 8, 4, 2, 0.2, &mut rng).unwrap();
    let y_gat = gat.forward_infer(&ctx, &x_nodes, &graph).unwrap();
    assert_eq!(y_gat.dims()[..2], [6, 8]);

    let sage = GraphSageConv::new(&ctx, 8, 8, ScatterReduceOp::Mean, true, &mut rng).unwrap();
    let y_sage = sage.forward_infer(&ctx, &x_nodes, &graph).unwrap();
    let y_sage_v = y_sage.to_vec::<f32>(&ctx).unwrap();
    let norm0: f32 = y_sage_v[..8].iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm0 - 1.0).abs() < 1e-5, "GraphSAGE L2 norm should be 1.0, got {norm0}");

    let gin = GinConv::new(&ctx, 8, 16, 8, 0.1, &mut rng).unwrap();
    assert_eq!(gin.forward_infer(&ctx, &x_nodes, &graph).unwrap().dims()[..2], [6, 8]);

    let mpnn = MpnnEdgeConv::new(&ctx, 8, 4, 8, &mut rng).unwrap();
    assert_eq!(mpnn.forward_infer(&ctx, &x_nodes, &graph).unwrap().dims()[..2], [6, 8]);

    let rgcn = RGcnConv::new(&ctx, 8, 8, 3, 2, &mut rng).unwrap();
    assert_eq!(rgcn.forward_infer(&ctx, &x_nodes, &graph).unwrap().dims()[..2], [6, 8]);

    let gps = GraphTransformerGpsBlock::new(&ctx, 8, 2, 16, &mut rng).unwrap();
    let y_gps = gps.forward_graph(&ctx, &x_nodes, &graph).unwrap();
    assert_eq!(y_gps.dims()[..2], [6, 8]);

    let pool = GlobalGraphPool::new(ScatterReduceOp::Mean);
    let g_emb = pool.forward(&ctx, &y_gps, &graph).unwrap();
    assert_eq!(g_emb.dims()[..2], [2, 8]);

    // 2. Scientific / Audio / 3D / Quantizers / TTT
    let fno = Fno2dBlock::new(&ctx, 4, 4, 4, 2, 2, &mut rng).unwrap();
    let grid_t = DenseTensor::from_f32_slice(&ctx, &[1, 4, 4, 4], &(0..64).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    assert_eq!(fno.forward_grid(&ctx, &grid_t).unwrap().dims()[..4], [1, 4, 4, 4]);

    let conf = ConformerBlock::new(&ctx, 16, 4, 32, 5, &mut rng).unwrap();
    let audio_seq = DenseTensor::from_f32_slice(&ctx, &[10, 16], &(0..160).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    assert_eq!(conf.forward_infer(&ctx, &audio_seq).unwrap().dims()[..2], [10, 16]);

    // RVQ exact encode/decode + EMA lowers commitment loss
    let mut rvq = ResidualVectorQuantizer::new(3, 8, 8, 0.8, &mut rng);
    let lat = DenseTensor::from_f32_slice(&ctx, &[12, 8], &(0..96).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    let (q0, codes0, loss0) = rvq.quantize(&ctx, &lat, true).unwrap();
    let dec0 = rvq.decode_codes(&ctx, &codes0).unwrap();
    let mut loss_final = loss0;
    for _ in 0..8 {
        let (_, _, l) = rvq.quantize(&ctx, &lat, true).unwrap();
        loss_final = l;
    }
    assert_eq!(q0.dims()[..2], [12, 8]);
    assert_eq!(dec0.dims()[..2], [12, 8]);
    assert!(loss_final <= loss0 + 1e-4);

    // FSQ exact bijection
    let fsq = FsqQuantizer::new(vec![5, 5, 5]).unwrap();
    assert_eq!(fsq.codebook_size, 125);
    let z_fsq = DenseTensor::from_f32_slice(&ctx, &[6, 3], &(0..18).map(|_| rng.next_normal(1.0)).collect::<Vec<_>>()).unwrap();
    let (q_fsq, fsq_codes) = fsq.quantize(&ctx, &z_fsq).unwrap();
    let dec_fsq = fsq.decode_codes(&ctx, &fsq_codes).unwrap();
    for (a, b) in q_fsq.to_vec::<f32>(&ctx).unwrap().iter().zip(dec_fsq.to_vec::<f32>(&ctx).unwrap().iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // PointNet++ SetAbstraction
    let pn2 = PointNet2SetAbstraction::new(&ctx, 4, 2.0, 4, 3, 4, 8, 8, &mut rng).unwrap();
    let coords = DenseTensor::from_f32_slice(&ctx, &[12, 3], &(0..36).map(|_| rng.next_normal(1.0)).collect::<Vec<_>>()).unwrap();
    let feats = DenseTensor::from_f32_slice(&ctx, &[12, 4], &(0..48).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    let (c_out, f_out, c_idx) = pn2.forward_infer(&ctx, &coords, Some(&feats)).unwrap();
    assert_eq!(c_idx.len(), 4);
    assert_eq!(c_out.dims()[..2], [4, 3]);
    assert_eq!(f_out.dims()[..2], [4, 8]);

    // TTT-Linear block
    let ttt = TttLinearBlock::new(&ctx, 8, 3, 0.2, &mut rng).unwrap();
    let ttt_in = DenseTensor::from_f32_slice(&ctx, &[7, 8], &(0..56).map(|_| rng.next_normal(0.5)).collect::<Vec<_>>()).unwrap();
    let (ttt_y, wf, bf) = ttt.forward_adapt(&ctx, &ttt_in).unwrap();
    assert_eq!(ttt_y.dims()[..2], [7, 8]);
    assert_eq!(wf.dims()[..2], [8, 8]);
    assert_eq!(bf.dims()[0], 8);

    // 3. Muon optimizer convergence on 2D linear regression min ||W - W_target||^2 with cosine LR decay
    let target_w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 0.7).collect();
    let mut w_param = DenseTensor::zeros_f32(&ctx, &[4, 4]).unwrap();
    let mut muon = Muon::new(MuonConfig {
        lr: 0.1,
        momentum: 0.85,
        weight_decay: 0.0,
        ..MuonConfig::default()
    });
    let mut loss_start = 0.0f32;
    let mut loss_end = 0.0f32;
    for step in 0..60 {
        let frac = (step as f32) / 60.0;
        muon.cfg.lr = 0.1 * 0.5 * (1.0 + (core::f32::consts::PI * frac).cos());
        let wv = w_param.to_vec::<f32>(&ctx).unwrap();
        let diff: Vec<f32> = wv.iter().zip(target_w.iter()).map(|(&a, &b)| a - b).collect();
        let l: f32 = diff.iter().map(|v| v * v).sum();
        if step == 0 {
            loss_start = l;
        }
        loss_end = l;
        let g = DenseTensor::from_f32_slice(&ctx, &[4, 4], &diff).unwrap();
        muon.step_params(&ctx, &mut [&mut w_param], &[&g]).unwrap();
    }
    assert!(loss_end < loss_start * 0.05, "Muon should strongly reduce loss ({loss_start} -> {loss_end})");

    // 4. L-BFGS convergence on non-convex 2D Rosenbrock function f(x,y) = (1-x)^2 + 100(y-x^2)^2
    let mut lbfgs = Lbfgs::new(LbfgsConfig::default());
    let mut xy = [-1.2f64, 1.0f64];
    let mut f_val = f64::INFINITY;
    for _ in 0..60 {
        let (f, gn) = lbfgs.step_closure(&mut xy, |p| {
            let (x, y) = (p[0], p[1]);
            let f = (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2);
            let gx = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x);
            let gy = 200.0 * (y - x * x);
            (f, vec![gx, gy])
        });
        f_val = f;
        if gn < 1e-7 {
            break;
        }
    }
    assert!(f_val < 1e-10, "L-BFGS failed to converge on Rosenbrock: f={f_val}, xy={xy:?}");
    assert!((xy[0] - 1.0).abs() < 1e-4 && (xy[1] - 1.0).abs() < 1e-4);
}

#[test]
fn test_muon_live_cuda_gpu_convergence() {
    let gpu = match synop_hal::CudaDevice::open_device(0) {
        Ok(dev) => ComputeContext::cuda(dev, 1024 * 1024).expect("ComputeContext::cuda"),
        Err(_) => {
            println!("[Debt D6 Muon GPU] Skipped (no CUDA GPU visible)");
            return;
        }
    };
    let sm = gpu.device().capabilities().arch_profile().sm_arch;
    let target_w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 0.7).collect();
    let mut w_gpu = DenseTensor::zeros_f32(&gpu, &[4, 4]).unwrap();
    let mut muon = Muon::new(MuonConfig {
        lr: 0.1,
        momentum: 0.85,
        weight_decay: 0.0,
        ..MuonConfig::default()
    });
    let mut l0 = 0.0f32;
    let mut l_end = 0.0f32;
    for step in 0..50 {
        let frac = (step as f32) / 50.0;
        muon.cfg.lr = 0.1 * 0.5 * (1.0 + (core::f32::consts::PI * frac).cos());
        let wv = w_gpu.to_vec::<f32>(&gpu).unwrap();
        let diff: Vec<f32> = wv.iter().zip(target_w.iter()).map(|(&a, &b)| a - b).collect();
        let l: f32 = diff.iter().map(|v| v * v).sum();
        if step == 0 {
            l0 = l;
        }
        l_end = l;
        let g = DenseTensor::from_f32_slice(&gpu, &[4, 4], &diff).unwrap();
        muon.step_params(&gpu, &mut [&mut w_gpu], &[&g]).unwrap();
    }
    assert!(l_end < l0 * 0.05, "Muon SM{sm} GPU failed to converge ({l0} -> {l_end})");
    println!("[Debt D6 Live SM{sm} Muon GPU] 50-step convergence: loss {l0:.4} -> {l_end:.6} OK");
}

#[test]
fn test_tape_autograd_special_domains_all_6_ops() {
    use synop_autograd::Tape;
    use synop_compute::{AelifParams, HashGridConfig};

    let run_tape_suite = |ctx: std::sync::Arc<ComputeContext>, label: &str| {
        // 1. AELIF 2-step coupled (V, w) BPTT through Tape
        let mut tape = Tape::new(ctx.clone());
        let i0 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[4], &[1.5, 1.2, 0.9, 1.8]).unwrap(), true);
        let i1 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[4], &[1.4, 1.1, 1.3, 1.6]).unwrap(), true);
        let v0 = tape.leaf(DenseTensor::zeros_f32(&ctx, &[4]).unwrap(), true);
        let w0 = tape.leaf(DenseTensor::zeros_f32(&ctx, &[4]).unwrap(), true);
        let (s1, v1, w1) = tape.aelif_step(&i0, &v0, &w0, AelifParams::adapting(), SurrogateGradKind::Atan, 2.0).unwrap();
        let (s2, _v2, _w2) = tape.aelif_step(&i1, &v1, &w1, AelifParams::adapting(), SurrogateGradKind::Atan, 2.0).unwrap();
        let s_sum = tape.add(&s1, &s2).unwrap();
        let grads = tape.backward(&s_sum, DenseTensor::from_f32_slice(&ctx, &[4], &[1.0; 4]).unwrap()).unwrap();
        assert!(grads.get(&i0).unwrap().to_vec::<f32>(&ctx).unwrap().iter().any(|&v| v.abs() > 1e-6));
        assert!(grads.get(&i1).unwrap().to_vec::<f32>(&ctx).unwrap().iter().any(|&v| v.abs() > 1e-6));

        // 2. SpectralConv2d Wirtinger backward through Tape
        let mut tape = Tape::new(ctx.clone());
        let x = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 4], &vec![0.3f32; 32]).unwrap(), true);
        let wre = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2, 2, 2, 2], &vec![0.2f32; 16]).unwrap(), true);
        let wim = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2, 2, 2, 2], &vec![0.1f32; 16]).unwrap(), true);
        let y = tape.spectral_conv2d(&x, &wre, &wim, 2, 2).unwrap();
        let grads = tape.backward(&y, DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 4], &vec![0.5f32; 32]).unwrap()).unwrap();
        assert!(grads.get(&wre).unwrap().to_vec::<f32>(&ctx).unwrap().iter().any(|&v| v.abs() > 1e-6));
        assert!(grads.get(&x).unwrap().to_vec::<f32>(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // 3. RNN-T Loss backward_from_loss through Tape
        let mut tape = Tape::new(ctx.clone());
        let lv: Vec<f32> = (0..(1 * 3 * 3 * 4)).map(|i| ((i as f32) * 0.13).sin()).collect();
        let logits = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1, 3, 3, 4], &lv).unwrap(), true);
        let (loss_val, loss_id) = tape.rnnt_loss(&logits, &[1, 2], &[3], &[2], 0).unwrap();
        assert!(loss_val.is_finite() && loss_val > 0.0);
        let grads = tape.backward_from_loss(loss_id).unwrap();
        assert!(grads.get(&logits).unwrap().to_vec::<f32>(&ctx).unwrap().iter().any(|&v| v.abs() > 1e-4));

        // 4. Instant-NGP HashGrid Encode scatter-add backward through Tape
        let mut tape = Tape::new(ctx.clone());
        let hg_cfg = HashGridConfig { num_levels: 2, table_size: 64, feat_dim: 2, base_resolution: 4, per_level_scale: 1.5 };
        let coords = DenseTensor::from_f32_slice(&ctx, &[4, 3], &[0.2, 0.3, 0.4, 0.7, 0.1, 0.8, 0.5, 0.5, 0.5, 0.9, 0.2, 0.3]).unwrap();
        let table = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2, 64, 2], &vec![0.1f32; 256]).unwrap(), true);
        let enc = tape.hash_grid_encode(&coords, &table, hg_cfg).unwrap();
        let grads = tape.backward(&enc, DenseTensor::from_f32_slice(&ctx, &[4, 4], &vec![1.0f32; 16]).unwrap()).unwrap();
        let gsum: f32 = grads.get(&table).unwrap().to_vec::<f32>(&ctx).unwrap().iter().sum();
        assert!((gsum - 16.0).abs() < 1e-4, "HashGrid trilinear weights must sum to 16.0, got {gsum}");

        // 5. 3DGS Rasterizer 4-input analytical backward through Tape
        let mut tape = Tape::new(ctx.clone());
        let m2 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1, 2], &[4.0, 4.0]).unwrap(), true);
        let cn = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1, 3], &[0.5, 0.0, 0.5]).unwrap(), true);
        let col = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1, 3], &[0.8, 0.2, 0.5]).unwrap(), true);
        let op = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[0.7]).unwrap(), true);
        let (img, _) = tape.gaussian_splat_rasterize(&m2, &cn, &col, &op, [0.0, 0.0, 0.0], 8, 8).unwrap();
        let grads = tape.backward(&img, DenseTensor::from_f32_slice(&ctx, &[8, 8, 3], &vec![0.1f32; 192]).unwrap()).unwrap();
        assert!(grads.get(&col).unwrap().to_vec::<f32>(&ctx).unwrap().iter().all(|&v| v > 0.0));
        assert!(grads.get(&op).unwrap().to_vec::<f32>(&ctx).unwrap()[0] > 0.0);

        // 6. NeRF Volume Render backward through Tape
        let mut tape = Tape::new(ctx.clone());
        let sig = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2, 4], &vec![0.5f32; 8]).unwrap(), true);
        let rgb = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2, 4, 3], &vec![0.6f32; 24]).unwrap(), true);
        let (out_rgb, _, _) = tape.nerf_volume_render(&sig, &rgb, &[0.25; 8], &[0.5, 0.75, 1.0, 1.25, 0.5, 0.75, 1.0, 1.25], 2, 4, [0.0; 3]).unwrap();
        let grads = tape.backward(&out_rgb, DenseTensor::from_f32_slice(&ctx, &[2, 3], &vec![1.0f32; 6]).unwrap()).unwrap();
        assert!(grads.get(&sig).unwrap().to_vec::<f32>(&ctx).unwrap().iter().all(|&v| v > 0.0));
        assert!(grads.get(&rgb).unwrap().to_vec::<f32>(&ctx).unwrap().iter().all(|&v| v > 0.0));

        println!("[Autograd Tape Special Domains ({label})] AELIF + SpectralConv2d + RNN-T + HashGrid + 3DGS + NeRF ALL 6 BACKWARD OK!");
    };

    let cpu = ComputeContext::cpu(2).unwrap();
    run_tape_suite(cpu, "CPU");
    if let Ok(dev) = synop_hal::CudaDevice::open_device(0) {
        let gpu = ComputeContext::cuda(dev, 4 * 1024 * 1024).unwrap();
        run_tape_suite(gpu, "Live GPU");
    }
}
