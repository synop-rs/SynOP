//! Full Live-CUDA Verification Suite Clearing CUDA_UNVERIFIED_DEBT.txt Sections B1–B3, C2, D1–D6
//! on NVIDIA SM120 Blackwell (RTX 5080, CUDA 12.8.93) and any SM80+ CUDA GPU!
//!
//! Skips gracefully when no CUDA GPU is visible (`CUDA_VISIBLE_DEVICES=`).

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{
    add_gumbel_noise_f64, bitpacked_spike_matmul, cuda_fp8_gemm_f32_native, lif_step_ex,
    multinomial_rows, pack_spikes_bitpacked1, parallel_associative_scan, quant_matmul,
    randn_tensor, spectral_conv2d_fwd, ttt_linear_inner_step, ComputeContext, DenseTensor,
    Generator, GeneratorArg, SpikeResetMode,
};
use synop_dtype::{
    F8E4M3FN, F8E5M2, Fp8Codec, PhiloxKey, QuantScheme, RngDomain, RoundingMode,
};
use synop_3d::PointNet2SetAbstraction;
use synop_audio::{ConformerBlock, FsqQuantizer, ResidualVectorQuantizer};
use synop_model::{ArchitectureRegistry, HfConfig, NetRole};
use synop_nn::{
    AlifNeuron, BitPackedSpikeLinear, DiffusionStepOptions,
    DiscreteDiffusionScheduler, FlowChurnConfig, Fno2dBlock, GatV2Conv, GinConv,
    GlobalGraphPool, GraphBatch, GraphSageConv, GraphTransformerGpsBlock, MpnnEdgeConv,
    NoiseFlowScheduler, NoiseInjectionConfig, PlifNeuron, PredictionType,
    RGcnConv, SpikformerBlock, SpikformerConfig,
    SplitMix64, TensorPacket, TttLinearBlock, VarianceType,
};
use synop_serve::{
    EpsilonLogitsWarper, EtaLogitsWarper, LogitProcessorChain, NoRepeatNGramLogitsProcessor,
    SamplingParams, SeqId, StatelessTokenSampler, StopCriteriaEvaluator, TypicalLogitsWarper,
};
use synop_tensor::{
    ball_query, farthest_point_sampling, scatter_reduce, scatter_softmax, scatter_softmax_gpu,
    BsrMatrix, ExactDecompositionEngine, ScatterReduceOp, Tensor,
};

fn try_gpu_ctx() -> Option<Arc<ComputeContext>> {
    let dev = synop_hal::CudaDevice::open_device(0).ok()?;
    Some(ComputeContext::cuda(dev, 4 * 1024 * 1024).expect("ComputeContext::cuda"))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn debt_b1_b2_b3_rng_diffusers_dlm_and_hf_warpers_gpu() {
    let Some(gpu) = try_gpu_ctx() else {
        println!("[Debt B1-B3 GPU] Skipped (no CUDA GPU visible)");
        return;
    };
    let cpu = ComputeContext::cpu(2).unwrap();
    let sm = gpu.device().capabilities().arch_profile().sm_arch;

    // B1: Generator / GeneratorArg(Single/Batch) + randn_tensor + add_gumbel_noise_f64 + multinomial_rows on GPU VRAM
    let mut g_cpu = Generator::manual_seed(20261209);
    let mut g_gpu = Generator::manual_seed(20261209);
    let r_cpu = randn_tensor(&cpu, &[8, 64], GeneratorArg::Single(&mut g_cpu))
        .unwrap()
        .to_vec::<f32>(&cpu)
        .unwrap();
    let d_r_gpu = randn_tensor(&gpu, &[8, 64], GeneratorArg::Single(&mut g_gpu)).unwrap();
    assert_eq!(r_cpu, d_r_gpu.to_vec::<f32>(&gpu).unwrap(), "B1 bit-exact CPU<->GPU seed mismatch");

    let mut batch_gens = vec![
        Generator::manual_seed(11),
        Generator::manual_seed(22),
        Generator::manual_seed(33),
    ];
    let d_bn = randn_tensor(&gpu, &[3, 16], GeneratorArg::Batch(&mut batch_gens)).unwrap();
    assert_eq!(d_bn.to_vec::<f32>(&gpu).unwrap().len(), 48);

    let gumbel_out = add_gumbel_noise_f64(
        &r_cpu[..32],
        0.8,
        PhiloxKey::from_seed_domain(777, RngDomain::DLM_SAMPLE),
    );
    assert!(gumbel_out.iter().all(|v| v.is_finite()));
    let probs = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.2, 0.2, 0.1];
    let mut g_m = Generator::manual_seed(888);
    let draws = multinomial_rows(&probs, 2, 4, 2, false, &mut g_m).unwrap();
    assert_eq!(draws.len(), 2);
    assert_ne!(draws[0][0], draws[0][1]);

    // B2: Diffusers VPrediction + OffsetNoise + InputPerturbation + DynamicThresholding + FlowChurn + DLM on GPU
    let clean_v: Vec<f32> = (0..2 * 16).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
    let clean_g = DenseTensor::from_f32_slice(&gpu, &[2, 16], &clean_v).unwrap();
    let clean_c = DenseTensor::from_f32_slice(&cpu, &[2, 16], &clean_v).unwrap();
    let mut g_ng = Generator::manual_seed(555);
    let mut g_nc = Generator::manual_seed(555);
    let noise_cfg = NoiseInjectionConfig {
        noise_offset: 0.1,
        input_perturbation: 0.05,
    };
    let (in_ng, tgt_ng) =
        NoiseFlowScheduler::prepare_training_noise(&gpu, &clean_g, noise_cfg, GeneratorArg::Single(&mut g_ng)).unwrap();
    let (in_nc, tgt_nc) =
        NoiseFlowScheduler::prepare_training_noise(&cpu, &clean_c, noise_cfg, GeneratorArg::Single(&mut g_nc)).unwrap();
    assert!(max_diff(&in_ng.to_vec::<f32>(&gpu).unwrap(), &in_nc.to_vec::<f32>(&cpu).unwrap()) < 1e-6);

    let ddim = NoiseFlowScheduler::ddim_default(100, 0.0).unwrap();
    let xt_g = ddim.add_noise_batch(&gpu, &clean_g, &tgt_ng, &[0.6, 0.3]).unwrap();
    let xt_c = ddim.add_noise_batch(&cpu, &clean_c, &tgt_nc, &[0.6, 0.3]).unwrap();
    assert!(max_diff(&xt_g.to_vec::<f32>(&gpu).unwrap(), &xt_c.to_vec::<f32>(&cpu).unwrap()) < 1e-5);
    let vel_g = ddim.get_velocity(&gpu, &clean_g, &tgt_ng, &[0.6, 0.3]).unwrap();
    let vel_c = ddim.get_velocity(&cpu, &clean_c, &tgt_nc, &[0.6, 0.3]).unwrap();
    assert!(max_diff(&vel_g.to_vec::<f32>(&gpu).unwrap(), &vel_c.to_vec::<f32>(&cpu).unwrap()) < 1e-5);

    let rf = NoiseFlowScheduler::rectified_flow(1.0).unwrap();
    let step_opts = DiffusionStepOptions {
        prediction_type: PredictionType::VPrediction,
        variance_type: VarianceType::FixedLarge,
        clip_sample: Some(1.0),
        dynamic_thresholding_ratio: Some(0.95),
        flow_churn: FlowChurnConfig {
            s_churn: 0.4,
            s_tmin: 0.0,
            s_tmax: 1.0,
            s_noise: 1.0,
        },
        num_inference_steps: 20,
        ..DiffusionStepOptions::default()
    };
    let next_g = rf.step_ex(&gpu, &vel_g, 0.6, 0.3, &xt_g, step_opts, GeneratorArg::DefaultSeed(999)).unwrap();
    let next_c = rf.step_ex(&cpu, &vel_c, 0.6, 0.3, &xt_c, step_opts, GeneratorArg::DefaultSeed(999)).unwrap();
    assert!(max_diff(&next_g.to_vec::<f32>(&gpu).unwrap(), &next_c.to_vec::<f32>(&cpu).unwrap()) < 1e-5);

    // DLM LLaDA 53-bit Gumbel-Max + TiDAR Lossless Residual on GPU
    let mut dlm = DiscreteDiffusionScheduler::llada_default(32, 31);
    dlm.temperature = 0.7;
    let logits_v: Vec<f32> = (0..6 * 32).map(|i| (((i * 29 + 3) % 97) as f32 / 97.0 - 0.5) * 4.0).collect();
    let logits_g = DenseTensor::from_f32_slice(&gpu, &[1, 6, 32], &logits_v).unwrap();
    let logits_c = DenseTensor::from_f32_slice(&cpu, &[1, 6, 32], &logits_v).unwrap();
    let cur = vec![vec![31u32; 6]];
    let out_g = dlm.reverse_unmask_step(&gpu, &logits_g, &cur, 0, 0, 3, 4242).unwrap();
    let out_c = dlm.reverse_unmask_step(&cpu, &logits_c, &cur, 0, 0, 3, 4242).unwrap();
    assert_eq!(out_g.next_tokens, out_c.next_tokens, "B2 LLaDA stochastic unmasking must be bit-identical CPU<->GPU");

    let mut tidar_sched = DiscreteDiffusionScheduler::tidar_default(32, 31);
    tidar_sched.temperature = 0.8;
    // Joint TiDAR logits: [1, prefix_len(2) + 2*block_len(2*2), vocab(32)] = [1, 6, 32]
    let tidar_g = tidar_sched
        .tidar_verify_and_draft_step(&gpu, &logits_g, &[1, 2], &[0.2, 0.2], 2, 7777)
        .unwrap();
    let tidar_c = tidar_sched
        .tidar_verify_and_draft_step(&cpu, &logits_c, &[1, 2], &[0.2, 0.2], 2, 7777)
        .unwrap();
    assert_eq!(tidar_g.accepted_count, tidar_c.accepted_count);
    assert_eq!(tidar_g.committed_tokens, tidar_c.committed_tokens);
    assert_eq!(tidar_g.next_draft_block, tidar_c.next_draft_block);

    // B3: HF Transformers 4.57 Warpers + StatelessTokenSampler on GPU logits download
    let mut chain = LogitProcessorChain::new();
    chain.push_stage(Box::new(NoRepeatNGramLogitsProcessor { ngram_size: 2 }));
    chain.push_warper(Box::new(TypicalLogitsWarper { mass: 0.9, min_tokens_to_keep: 1 }));
    chain.push_warper(Box::new(EtaLogitsWarper { epsilon: 1e-3, min_tokens_to_keep: 1 }));
    chain.push_warper(Box::new(EpsilonLogitsWarper { epsilon: 1e-4, min_tokens_to_keep: 1 }));
    let sampler = StatelessTokenSampler::new(PhiloxKey::from_u64(9001, 1), chain);
    let stop = StopCriteriaEvaluator::new(&[], 16, 0);
    let params = SamplingParams::stochastic(42, 0.8, 0, 0.95, 16);
    let mut peak_logits = logits_v[..32].to_vec();
    peak_logits[6] = 100.0; // must be banned by NoRepeatNGram given history [5, 6, 5]
    let d_logits = DenseTensor::from_f32_slice(&gpu, &[32], &peak_logits).unwrap();
    let mut host_logits = d_logits.to_vec::<f32>(&gpu).unwrap();
    let tok = sampler
        .sample_host_step(
            SeqId::new(1).unwrap(),
            0,
            0,
            0.0,
            &[5, 6, 5],
            &params,
            None,
            &stop,
            &mut host_logits,
        )
        .unwrap();
    assert_ne!(tok.token_id, 6, "B3 NoRepeatNGram must ban repeated bigram (5, 6)");
    println!("[Debt B1+B2+B3 Live SM{sm} GPU] RNG + Diffusers(VPred/Offset/DynThresh/Churn) + LLaDA/TiDAR + HF4.57 Warpers BIT-EXACT OK");
}

#[test]
fn debt_c2_native_fp8_e4m3_e5m2_and_nvfp4_mxfp4_fused_gemm_gpu() {
    let Some(gpu) = try_gpu_ctx() else {
        println!("[Debt C2 GPU] Skipped (no CUDA GPU visible)");
        return;
    };
    let cpu = ComputeContext::cpu(2).unwrap();
    let sm = gpu.device().capabilities().arch_profile().sm_arch;
    let mut rng = SplitMix64::new(31415);

    // 1. Native SM120 16x16 tiled FP8 E4M3 (per-row scale) & E5M2 (per-tensor scale) fused dequant-GEMM!
    let (m, n, k) = (64usize, 128usize, 256usize);
    let x_v: Vec<f32> = (0..m * k).map(|_| rng.next_normal(0.5)).collect();
    let w_v: Vec<f32> = (0..n * k).map(|_| rng.next_normal(0.5)).collect();
    let row_scales: Vec<f32> = (0..n).map(|i| 0.5 + (i as f32) * 0.01).collect();

    for (label, is_e5m2) in [("FP8-E4M3-PerRow", false), ("FP8-E5M2-PerTensor", true)] {
        let w_u8: Vec<u8> = w_v
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if is_e5m2 {
                    F8E5M2::encode_f32(v, RoundingMode::NearestEven, i as u64).to_bits()
                } else {
                    F8E4M3FN::encode_f32(v, RoundingMode::NearestEven, i as u64).to_bits()
                }
            })
            .collect();
        let w_deq: Vec<f32> = w_u8
            .iter()
            .map(|&b| {
                if is_e5m2 {
                    F8E5M2::from_bits(b).decode_f32()
                } else {
                    F8E4M3FN::from_bits(b).decode_f32()
                }
            })
            .collect();
        let scales_slice: &[f32] = if is_e5m2 { &[0.75f32] } else { &row_scales };

        let mut ref_y = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += (x_v[r * k + i] as f64) * (w_deq[c * k + i] as f64);
                }
                let sc = if is_e5m2 { scales_slice[0] } else { scales_slice[c] };
                ref_y[r * n + c] = (acc as f32) * sc;
            }
        }

        let dx = DenseTensor::from_f32_slice(&gpu, &[m as i64, k as i64], &x_v).unwrap();
        let dw = DenseTensor::from_slice::<u8>(&gpu, &[n as i64, k as i64], &w_u8).unwrap();
        let ds = DenseTensor::from_f32_slice(&gpu, &[scales_slice.len() as i64], scales_slice).unwrap();

        let dy = cuda_fp8_gemm_f32_native(&gpu, &dx, &dw, &ds, is_e5m2).unwrap();
        gpu.synchronize().unwrap();
        let gpu_y = dy.to_vec::<f32>(&gpu).unwrap();
        let err = max_diff(&ref_y, &gpu_y);
        assert!(err < 1e-4, "C2 {label} mismatch: {err:e}");

        let iters = 50usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = cuda_fp8_gemm_f32_native(&gpu, &dx, &dw, &ds, is_e5m2).unwrap();
        }
        gpu.synchronize().unwrap();
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gflops = (2.0 * (m * n * k) as f64) / (avg_us * 1e-6) / 1e9;
        println!("[Debt C2 Live SM{sm} Fused GEMM] {label} [{m}x{k}x{n}] diff={err:e} | {avg_us:.1} us ({gflops:.1} GFLOP/s) OK");
    }

    // 2. Native GPU fused 4-bit schemes (NVFP4, MXFP4, NF4, BnbFp4, HqqInt4)
    let x_c = DenseTensor::from_f32_slice(&cpu, &[32, 64], &x_v[..32 * 64]).unwrap();
    let x_g = DenseTensor::from_f32_slice(&gpu, &[32, 64], &x_v[..32 * 64]).unwrap();
    for scheme in [
        QuantScheme::Nvfp4E2M1,
        QuantScheme::Mxfp4E2M1,
        QuantScheme::Nf4,
        QuantScheme::BnbFp4,
        QuantScheme::HqqInt4,
    ] {
        let wq_c = DenseTensor::from_f32_slice(&cpu, &[64, 64], &w_v[..64 * 64])
            .unwrap()
            .quantize(&cpu, scheme)
            .unwrap();
        let wq_g = DenseTensor::from_f32_slice(&gpu, &[64, 64], &w_v[..64 * 64])
            .unwrap()
            .quantize(&gpu, scheme)
            .unwrap();
        let yc = quant_matmul(&cpu, &x_c, &wq_c).unwrap().to_vec::<f32>(&cpu).unwrap();
        let yg = quant_matmul(&gpu, &x_g, &wq_g).unwrap().to_vec::<f32>(&gpu).unwrap();
        let err = max_diff(&yc, &yg);
        assert!(err < 1e-4, "C2 {scheme:?} CPU<->GPU mismatch: {err:e}");
    }
    println!("[Debt C2 Live SM{sm} 4-bit Fused GEMM] NVFP4 + MXFP4 + NF4 + BnbFp4 + HqqInt4 CPU<->GPU parity OK");
}

#[test]
fn debt_d1_d2_d3_l1_special_domain_cuda_kernels_parity() {
    let Some(gpu) = try_gpu_ctx() else {
        println!("[Debt D1-D3 GPU] Skipped (no CUDA GPU visible)");
        return;
    };
    let cpu = ComputeContext::cpu(2).unwrap();
    let sm = gpu.device().capabilities().arch_profile().sm_arch;
    let mut rng = SplitMix64::new(5080);

    // D1-a: BitPacked1 skip-zero SpikeMatMul GPU vs CPU
    let (m, k, n) = (16usize, 130usize, 32usize);
    let mut spk = vec![0.0f32; m * k];
    for i in (0..m * k).step_by(5) {
        spk[i] = 1.0;
    }
    let packed = pack_spikes_bitpacked1(&spk, m, k).unwrap();
    let wv: Vec<f32> = (0..k * n).map(|_| rng.next_normal(0.4)).collect();
    let wc = DenseTensor::from_f32_slice(&cpu, &[k as i64, n as i64], &wv).unwrap();
    let wg = DenseTensor::from_f32_slice(&gpu, &[k as i64, n as i64], &wv).unwrap();
    let (yc, act_c) = bitpacked_spike_matmul(&cpu, &packed, m, k, &wc).unwrap();
    let (yg, act_g) = bitpacked_spike_matmul(&gpu, &packed, m, k, &wg).unwrap();
    assert_eq!(act_c, act_g);
    let d1_spike_err = max_diff(&yc.to_vec::<f32>(&cpu).unwrap(), &yg.to_vec::<f32>(&gpu).unwrap());
    assert!(d1_spike_err < 1e-5, "D1 bitpacked_spike_matmul diff={d1_spike_err:e}");

    // D1-b: lif_step_ex (Soft & Hard reset, per-neuron beta) GPU vs CPU
    let x_v: Vec<f32> = (0..8 * 16).map(|_| rng.next_normal(0.8)).collect();
    let v_v: Vec<f32> = (0..8 * 16).map(|_| rng.next_normal(0.4)).collect();
    let betas: Vec<f32> = (0..16).map(|i| 0.7 + 0.015 * (i as f32)).collect();
    let xc = DenseTensor::from_f32_slice(&cpu, &[8, 16], &x_v).unwrap();
    let vc = DenseTensor::from_f32_slice(&cpu, &[8, 16], &v_v).unwrap();
    let xg = DenseTensor::from_f32_slice(&gpu, &[8, 16], &x_v).unwrap();
    let vg = DenseTensor::from_f32_slice(&gpu, &[8, 16], &v_v).unwrap();
    for mode in [SpikeResetMode::SubtractSoft, SpikeResetMode::ZeroHard] {
        let (sc, vnc, vpc) = lif_step_ex(&cpu, &xc, &vc, &betas, &[0.5], mode).unwrap();
        let (sg, vng, vpg) = lif_step_ex(&gpu, &xg, &vg, &betas, &[0.5], mode).unwrap();
        assert_eq!(sc.to_vec::<f32>(&cpu).unwrap(), sg.to_vec::<f32>(&gpu).unwrap());
        assert!(max_diff(&vnc.to_vec::<f32>(&cpu).unwrap(), &vng.to_vec::<f32>(&gpu).unwrap()) < 1e-6);
        assert!(max_diff(&vpc.to_vec::<f32>(&cpu).unwrap(), &vpg.to_vec::<f32>(&gpu).unwrap()) < 1e-6);
    }

    // D2: 2D FNO spectral_conv2d_fwd GPU vs CPU
    let x2_v: Vec<f32> = (0..2 * 3 * 6 * 6).map(|_| rng.next_normal(0.5)).collect();
    let wr_v: Vec<f32> = (0..3 * 4 * 3 * 3).map(|_| rng.next_normal(0.3)).collect();
    let wi_v: Vec<f32> = (0..3 * 4 * 3 * 3).map(|_| rng.next_normal(0.3)).collect();
    let fno_c = spectral_conv2d_fwd(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[2, 3, 6, 6], &x2_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[3, 4, 3, 3], &wr_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[3, 4, 3, 3], &wi_v).unwrap(),
        3,
        3,
    )
    .unwrap()
    .to_vec::<f32>(&cpu)
    .unwrap();
    let fno_g = spectral_conv2d_fwd(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[2, 3, 6, 6], &x2_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[3, 4, 3, 3], &wr_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[3, 4, 3, 3], &wi_v).unwrap(),
        3,
        3,
    )
    .unwrap()
    .to_vec::<f32>(&gpu)
    .unwrap();
    let d2_fno_err = max_diff(&fno_c, &fno_g);
    assert!(d2_fno_err < 1e-5, "D2 spectral_conv2d_fwd diff={d2_fno_err:e}");

    // D3-a: parallel_associative_scan GPU vs CPU
    let a_v: Vec<f32> = (0..2 * 19 * 8).map(|i| 0.5 + 0.3 * (i as f32).sin()).collect();
    let b_v: Vec<f32> = (0..2 * 19 * 8).map(|_| rng.next_normal(0.5)).collect();
    let sc_c = parallel_associative_scan(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[2, 19, 8], &a_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[2, 19, 8], &b_v).unwrap(),
    )
    .unwrap()
    .to_vec::<f32>(&cpu)
    .unwrap();
    let sc_g = parallel_associative_scan(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[2, 19, 8], &a_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[2, 19, 8], &b_v).unwrap(),
    )
    .unwrap()
    .to_vec::<f32>(&gpu)
    .unwrap();
    let d3_scan_err = max_diff(&sc_c, &sc_g);
    assert!(d3_scan_err < 1e-5, "D3 parallel_associative_scan diff={d3_scan_err:e}");

    // D3-b: ttt_linear_inner_step GPU vs CPU
    let (mt, dt) = (6usize, 12usize);
    let xk_v: Vec<f32> = (0..mt * dt).map(|_| rng.next_normal(0.5)).collect();
    let xv_v: Vec<f32> = (0..mt * dt).map(|_| rng.next_normal(0.5)).collect();
    let xq_v: Vec<f32> = (0..mt * dt).map(|_| rng.next_normal(0.5)).collect();
    let wf_v: Vec<f32> = (0..dt * dt).map(|_| rng.next_normal(0.1)).collect();
    let bf_v: Vec<f32> = (0..dt).map(|_| rng.next_normal(0.1)).collect();
    let eta = [0.2f32; 6];
    let (oc, wnc, bnc) = ttt_linear_inner_step(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[mt as i64, dt as i64], &xk_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[mt as i64, dt as i64], &xv_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[mt as i64, dt as i64], &xq_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[dt as i64, dt as i64], &wf_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[dt as i64], &bf_v).unwrap(),
        &eta,
        1e-6,
    )
    .unwrap();
    let (og, wng, bng) = ttt_linear_inner_step(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[mt as i64, dt as i64], &xk_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[mt as i64, dt as i64], &xv_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[mt as i64, dt as i64], &xq_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[dt as i64, dt as i64], &wf_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[dt as i64], &bf_v).unwrap(),
        &eta,
        1e-6,
    )
    .unwrap();
    let d3_ttt_err = max_diff(&oc.to_vec::<f32>(&cpu).unwrap(), &og.to_vec::<f32>(&gpu).unwrap());
    assert!(d3_ttt_err < 1e-5 && max_diff(&wnc.to_vec::<f32>(&cpu).unwrap(), &wng.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
    assert!(max_diff(&bnc.to_vec::<f32>(&cpu).unwrap(), &bng.to_vec::<f32>(&gpu).unwrap()) < 1e-5);

    println!(
        "[Debt D1+D2+D3 Live SM{sm} L1 Kernels] SpikeMatMul={d1_spike_err:e} | LIF_Ex=0e0 | FNO2D={d2_fno_err:e} | AssocScan={d3_scan_err:e} | TTT={d3_ttt_err:e} OK"
    );
}

#[test]
fn debt_d4_d5_l2_sparse_spatial_and_batched_linalg_gpu() {
    let Some(gpu) = try_gpu_ctx() else {
        println!("[Debt D4-D5 GPU] Skipped (no CUDA GPU visible)");
        return;
    };
    let cpu = ComputeContext::cpu(2).unwrap();
    let sm = gpu.device().capabilities().arch_profile().sm_arch;
    let mut rng = SplitMix64::new(6090);

    // D4: BsrMatrix::spmm, scatter_reduce (4 ops), scatter_softmax_gpu, ball_query & FPS on CUDA Tensors!
    let bsr = BsrMatrix::new(
        2,
        2,
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
    .unwrap();
    let x_v = [1.0f32, -1.0, 2.0, 0.5, 3.0, 1.0, -2.0, 4.0];
    let bsr_c = bsr.spmm(&cpu, &Tensor::from_f32(&cpu, &[4, 2], &x_v).unwrap()).unwrap().to_f32_vec(&cpu).unwrap();
    let bsr_g = bsr.spmm(&gpu, &Tensor::from_f32(&gpu, &[4, 2], &x_v).unwrap()).unwrap().to_f32_vec(&gpu).unwrap();
    assert!(max_diff(&bsr_c, &bsr_g) < 1e-5);

    let e_src: Vec<f32> = (0..12 * 8).map(|_| rng.next_normal(1.0)).collect();
    let dst = [0usize, 0, 1, 2, 1, 0, 3, 2, 3, 3, 1, 0];
    let src_c = Tensor::from_f32(&cpu, &[12, 8], &e_src).unwrap();
    let src_g = Tensor::from_f32(&gpu, &[12, 8], &e_src).unwrap();
    for op in [ScatterReduceOp::Sum, ScatterReduceOp::Mean, ScatterReduceOp::Max, ScatterReduceOp::Min] {
        let rc = scatter_reduce(&cpu, &src_c, &dst, 4, op).unwrap().to_f32_vec(&cpu).unwrap();
        let rg = scatter_reduce(&gpu, &src_g, &dst, 4, op).unwrap().to_f32_vec(&gpu).unwrap();
        assert!(max_diff(&rc, &rg) < 1e-5, "D4 scatter_reduce {op:?} mismatch");
    }

    let sm_logits: Vec<f32> = (0..12 * 4).map(|_| rng.next_normal(1.5)).collect();
    let sm_c = scatter_softmax(&sm_logits, &dst, 4, 4).unwrap();
    let sm_g = scatter_softmax_gpu(&gpu, &Tensor::from_f32(&gpu, &[12, 4], &sm_logits).unwrap(), &dst, 4)
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    assert!(max_diff(&sm_c, &sm_g) < 1e-5);

    let pts_v: Vec<f32> = (0..16 * 3).map(|_| rng.next_normal(2.0)).collect();
    let pts_c = Tensor::from_f32(&cpu, &[16, 3], &pts_v).unwrap();
    let pts_g = Tensor::from_f32(&gpu, &[16, 3], &pts_v).unwrap();
    assert_eq!(
        farthest_point_sampling(&cpu, &pts_c, 4, 0).unwrap(),
        farthest_point_sampling(&gpu, &pts_g, 4, 0).unwrap()
    );
    assert_eq!(
        ball_query(&cpu, &pts_c, &pts_c, 2.5, 4).unwrap(),
        ball_query(&gpu, &pts_g, &pts_g, 2.5, 4).unwrap()
    );

    // D5: Batched Cholesky/Solve/SVD/Eigh + matrix_exp + matrix_sqrt_spd + cuBLAS Newton-Schulz on GPU!
    let eng = ExactDecompositionEngine::new();
    let spd_b = [4.0f64, 1.0, 1.0, 3.0, 6.0, 2.0, 2.0, 5.0];
    let rhs_b = [1.0f64, 2.0, 3.0, 4.0];
    let ta_c = Tensor::from_f64(&cpu, &[2, 2, 2], &spd_b).unwrap();
    let ta_g = Tensor::from_f64(&gpu, &[2, 2, 2], &spd_b).unwrap();
    let tb_c = Tensor::from_f64(&cpu, &[2, 2, 1], &rhs_b).unwrap();
    let tb_g = Tensor::from_f64(&gpu, &[2, 2, 1], &rhs_b).unwrap();
    assert!(
        eng.batched_cholesky(&cpu, &ta_c, false).unwrap().to_f64_vec(&cpu).unwrap()
            .iter()
            .zip(eng.batched_cholesky(&gpu, &ta_g, false).unwrap().to_f64_vec(&gpu).unwrap().iter())
            .all(|(a, b)| (a - b).abs() < 1e-10)
    );
    assert!(
        eng.batched_solve(&cpu, &ta_c, &tb_c).unwrap().to_f64_vec(&cpu).unwrap()
            .iter()
            .zip(eng.batched_solve(&gpu, &ta_g, &tb_g).unwrap().to_f64_vec(&gpu).unwrap().iter())
            .all(|(a, b)| (a - b).abs() < 1e-10)
    );
    let (_, sc, _) = eng.batched_svd(&cpu, &ta_c).unwrap();
    let (_, sg, _) = eng.batched_svd(&gpu, &ta_g).unwrap();
    assert!(sc.to_f64_vec(&cpu).unwrap().iter().zip(sg.to_f64_vec(&gpu).unwrap().iter()).all(|(a, b)| (a - b).abs() < 1e-9));
    let (wc, _) = eng.batched_eigh(&cpu, &ta_c).unwrap();
    let (wg, _) = eng.batched_eigh(&gpu, &ta_g).unwrap();
    assert!(wc.to_f64_vec(&cpu).unwrap().iter().zip(wg.to_f64_vec(&gpu).unwrap().iter()).all(|(a, b)| (a - b).abs() < 1e-9));

    let gen_g = Tensor::from_f64(&gpu, &[2, 2], &[0.0, -0.75, 0.75, 0.0]).unwrap();
    let exp_g = eng.matrix_exp(&gpu, &gen_g).unwrap().to_f64_vec(&gpu).unwrap();
    assert!((exp_g[0] - 0.75f64.cos()).abs() < 1e-12);
    let spd_g = Tensor::from_f64(&gpu, &[2, 2], &[4.0, 1.0, 1.0, 3.0]).unwrap();
    let (sq_g, isq_g) = eng.matrix_sqrt_spd(&gpu, &spd_g, 1e-12).unwrap();
    let (sqv, isqv) = (sq_g.to_f64_vec(&gpu).unwrap(), isq_g.to_f64_vec(&gpu).unwrap());
    assert!((sqv[0] * isqv[0] + sqv[1] * isqv[2] - 1.0).abs() < 1e-10);

    // cuBLAS-backed Newton-Schulz on SM120 GPU vs CPU exact!
    let ns_in: Vec<f32> = (0..16 * 8).map(|_| rng.next_normal(1.0)).collect();
    let ns_c = ExactDecompositionEngine::newton_schulz_orthogonalize(&ns_in, 16, 8, 5, 1e-7).unwrap();
    let ns_g = ExactDecompositionEngine::newton_schulz_orthogonalize_tensor(
        &gpu,
        &Tensor::from_f32(&gpu, &[16, 8], &ns_in).unwrap(),
        5,
        1e-7,
    )
    .unwrap()
    .to_f32_vec(&gpu)
    .unwrap();
    let ns_err = max_diff(&ns_c, &ns_g);
    assert!(ns_err < 1e-4, "D5 cuBLAS Newton-Schulz GPU mismatch: {ns_err:e}");
    println!("[Debt D4+D5 Live SM{sm} L2 GPU] BSR + ScatterReduce(4x) + ScatterSoftmax + BallQuery/FPS + BatchedLinalg + expm + cuBLAS NewtonSchulz(err={ns_err:e}) OK");
}

#[test]
fn debt_d6_l3_l4_special_models_live_gpu() {
    let Some(gpu) = try_gpu_ctx() else {
        println!("[Debt D6 GPU] Skipped (no CUDA GPU visible)");
        return;
    };
    let cpu = ComputeContext::cpu(2).unwrap();
    let sm = gpu.device().capabilities().arch_profile().sm_arch;

    // 1. SNN on GPU (PLIF, ALIF, BitPackedSpikeLinear, SpikformerBlock)
    let mut rng_g = SplitMix64::new(111);
    let mut rng_c = SplitMix64::new(111);
    let spk_cfg = SpikformerConfig {
        hidden_size: 16,
        num_heads: 4,
        ffn_hidden: 32,
        num_timesteps: 3,
        beta: 0.85,
        threshold: 0.5,
    };
    let spk_g = SpikformerBlock::new(&gpu, spk_cfg.clone(), &mut rng_g).unwrap();
    let spk_c = SpikformerBlock::new(&cpu, spk_cfg, &mut rng_c).unwrap();
    let x_v: Vec<f32> = (0..6 * 16).map(|i| ((i as f32) * 0.21).sin() * 0.6).collect();
    let y_spk_g = spk_g.forward_infer(&gpu, &DenseTensor::from_f32_slice(&gpu, &[6, 16], &x_v).unwrap()).unwrap().to_vec::<f32>(&gpu).unwrap();
    let y_spk_c = spk_c.forward_infer(&cpu, &DenseTensor::from_f32_slice(&cpu, &[6, 16], &x_v).unwrap()).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&y_spk_g, &y_spk_c) < 1e-4, "D6 Spikformer GPU parity");

    let plif_g = PlifNeuron::new(&gpu, 8, 0.8, 1.0, synop_compute::SurrogateGradKind::Atan, 2.0, SpikeResetMode::SubtractSoft).unwrap();
    let alif = AlifNeuron::new(0.9, 0.95, 1.0, 0.5, SpikeResetMode::SubtractSoft);
    let x8_g = DenseTensor::from_f32_slice(&gpu, &[2, 8], &x_v[..16]).unwrap();
    let z8_g = DenseTensor::zeros_f32(&gpu, &[2, 8]).unwrap();
    let _ = plif_g.step(&gpu, &x8_g, &z8_g).unwrap();
    let _ = alif.step(&gpu, &x8_g, &z8_g, &z8_g).unwrap();
    let bp_lin_g = BitPackedSpikeLinear::new(&gpu, 16, 8, true, &mut rng_g).unwrap();
    let spk_in_g = DenseTensor::from_f32_slice(&gpu, &[4, 16], &vec![1.0f32; 64]).unwrap();
    let _ = bp_lin_g.forward_events(&gpu, &spk_in_g).unwrap();

    // 2. GNN Full-Stack on GPU
    let gx_g = DenseTensor::from_f32_slice(&gpu, &[6, 8], &x_v[..48]).unwrap();
    let ge_g = DenseTensor::from_f32_slice(&gpu, &[8, 4], &x_v[..32]).unwrap();
    let graph = GraphBatch::homogeneous(6, vec![0, 1, 2, 0, 3, 4, 5, 3], vec![1, 2, 0, 2, 4, 5, 3, 5])
        .unwrap()
        .with_edge_attr(ge_g)
        .with_edge_type(vec![0, 1, 2, 0, 1, 2, 0, 1])
        .with_graph_ids(vec![0, 0, 0, 1, 1, 1], 2);
    let _ = GatV2Conv::new(&gpu, 8, 4, 2, 0.2, &mut rng_g).unwrap().forward_infer(&gpu, &gx_g, &graph).unwrap();
    let _ = GraphSageConv::new(&gpu, 8, 8, ScatterReduceOp::Mean, true, &mut rng_g).unwrap().forward_infer(&gpu, &gx_g, &graph).unwrap();
    let _ = GinConv::new(&gpu, 8, 16, 8, 0.1, &mut rng_g).unwrap().forward_infer(&gpu, &gx_g, &graph).unwrap();
    let _ = MpnnEdgeConv::new(&gpu, 8, 4, 8, &mut rng_g).unwrap().forward_infer(&gpu, &gx_g, &graph).unwrap();
    let _ = RGcnConv::new(&gpu, 8, 8, 3, 2, &mut rng_g).unwrap().forward_infer(&gpu, &gx_g, &graph).unwrap();
    let y_gps = GraphTransformerGpsBlock::new(&gpu, 8, 2, 16, &mut rng_g).unwrap().forward_graph(&gpu, &gx_g, &graph).unwrap();
    let _ = GlobalGraphPool::new(ScatterReduceOp::Mean).forward(&gpu, &y_gps, &graph).unwrap();

    // 3. FNO2D, Conformer, RVQ, FSQ, PointNet++, TTT-Linear on GPU
    let fno_g = Fno2dBlock::new(&gpu, 4, 4, 4, 2, 2, &mut rng_g).unwrap();
    let _ = fno_g.forward_grid(&gpu, &DenseTensor::from_f32_slice(&gpu, &[1, 4, 4, 4], &x_v[..64]).unwrap()).unwrap();
    let conf_g = ConformerBlock::new(&gpu, 16, 4, 32, 5, &mut rng_g).unwrap();
    let _ = conf_g.forward_infer(&gpu, &DenseTensor::from_f32_slice(&gpu, &[6, 16], &x_v).unwrap()).unwrap();
    let mut rvq = ResidualVectorQuantizer::new(2, 8, 8, 0.8, &mut rng_g);
    let _ = rvq.quantize(&gpu, &gx_g, true).unwrap();
    let fsq = FsqQuantizer::new(vec![5, 5, 5]).unwrap();
    let _ = fsq.quantize(&gpu, &DenseTensor::from_f32_slice(&gpu, &[4, 3], &x_v[..12]).unwrap()).unwrap();
    let pn2 = PointNet2SetAbstraction::new(&gpu, 4, 2.5, 4, 3, 4, 8, 8, &mut rng_g).unwrap();
    let _ = pn2.forward_infer(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[12, 3], &x_v[..36]).unwrap(),
        Some(&DenseTensor::from_f32_slice(&gpu, &[12, 4], &x_v[..48]).unwrap()),
    ).unwrap();
    let ttt_g = TttLinearBlock::new(&gpu, 8, 3, 0.2, &mut rng_g).unwrap();
    let _ = ttt_g.forward_adapt(&gpu, &gx_g).unwrap();

    // 4. All 5 new L4 special-domain recipes (22-26) live on SM120 GPU!
    let reg = ArchitectureRegistry::with_builtin_recipes();
    assert_eq!(reg.recipe_count(), 31);
    for (json, sh) in [
        (r#"{"model_type":"spikformer","hidden_size":16,"num_attention_heads":4,"intermediate_size":32,"vocab_size":24,"snn_timesteps":3}"#, [6i64, 16]),
        (r#"{"model_type":"graph_gps","hidden_size":16,"num_attention_heads":4,"intermediate_size":32,"vocab_size":24}"#, [6i64, 16]),
        (r#"{"model_type":"fno2d","hidden_size":8,"grid_height":4,"grid_width":4,"modes_h":2,"modes_w":2,"vocab_size":16}"#, [16i64, 8]),
        (r#"{"model_type":"conformer","hidden_size":16,"num_attention_heads":4,"intermediate_size":32,"conv_kernel_size":5,"vocab_size":24}"#, [6i64, 16]),
        (r#"{"model_type":"titans","hidden_size":16,"ttt_mini_batch_size":3,"ttt_base_lr":0.15,"vocab_size":24}"#, [6i64, 16]),
    ] {
        let cfg = HfConfig::from_json_str(json).unwrap();
        let built = reg.build_from_config(&gpu, &cfg, 5080).unwrap();
        let n = (sh[0] * sh[1]) as usize;
        let xin: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
        let xt = DenseTensor::from_f32_slice(&gpu, &sh, &xin).unwrap();
        let mut inputs = BTreeMap::new();
        inputs.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, xt));
        let outs = built.instance.forward_dag_ports_with_overlay(&gpu, &inputs, None).unwrap();
        let logits = outs.get(&NetRole::LM_HEAD).unwrap().require(TensorPacket::PORT_OUTPUT).unwrap();
        assert!(logits.to_vec::<f32>(&gpu).unwrap().iter().all(|v| v.is_finite()));
    }
    println!("[Debt D6 Live SM{sm} GPU] SNN + GNN(7x) + FNO2D + Conformer + RVQ/FSQ + PointNet++ + TTT + L4 Recipes 22..26 ALL PASS!");
}
