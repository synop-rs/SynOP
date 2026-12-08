//! Comprehensive Physical GPU + CPU Verification Suite for all 5 Frontier 2026 Architecture Pillars:
//! 1. `Connections` SPI (Raon Helmert-Radial closed-form mHC, Sinkhorn mHC, GatedResidual, AttnRes)
//! 2. `SparseAttention` & `MSA2` CUDA kernels (SoftmaxPool, Exp-Free Max-Max + packed u32 TopK,
//!    Shared-KV Rotary-Free Value fwd + `dKVAccm` finite-diff bwd gradcheck, Shared-LSE KL, FPS L2 K-Means)
//! 3. `UniversalMoeBlock` 6-SPI (CUDA permute/combine parity, Latent MoE 4x compression, Aux-Loss-Free Bias)
//! 4. `Engram` Conditional Memory (Canonicalizer LUT, DeviceHbm CUDA vs HostOffload exact parity)
//! 5. `SpeculativeDrafter` SPI (`MTP` training CE + draft, `DFlash` 1-pass KV-injected block diffusion,
//!    `DSpark` semi-AR confidence drafter + `HardwareAwareConfidenceScheduler`)

use std::sync::Arc;

use synop_compute::{
    mhc_branch_mix_fwd, moe_topk_permute_fwd, moe_unpermute_combine_fwd,
    msa2_exp_free_block_score_topk, msa2_shared_kv_sparse_attn_bwd, msa2_shared_kv_sparse_attn_fwd,
    msa2_shared_lse_window_kl_loss, msa2_softmax_pool_keys_fwd, pack_msa2_score_block_u32,
    unpack_msa2_block_id, ComputeContext, DenseTensor,
};
use synop_hal::CudaDevice;
use synop_nn::{
    build_helmert_basis, AffinityKind, AttentionResidualConnection, AvgPoolCompressor,
    BirkhoffProjector, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DraftContext,
    DrafterKind, EngramConfig, EngramMemoryBlock, FpsL2KMeansCompressor, GatedResidualConnection,
    HardwareAwareConfidenceScheduler, HeavyKvCompressor, KvSequenceCompressor,
    LutTokenCanonicalizer, ManifoldHyperConnection, MemoryTableResidency, MoeBalancePolicy,
    MoeDispatchPolicy, MtpModuleChain, NoopParamOverlay, PortModule, RaonHelmertRadialProjector,
    ResidualConnection, ResidualStreamState, RoutingSelection, SinkhornKnoppProjector,
    SoftmaxPoolCompressor, SparseAttentionBlock, SparseAttentionConfig, SpeculativeDrafter,
    SplitMix64, StaticVerificationScheduler, TensorPacket, TokenCanonicalizer, TokenDropPolicy,
    UniversalMoeBlock, UniversalMoeConfig, VerificationLengthScheduler, PORT_AUX_KL_LOSS,
    PORT_LOOKAHEAD_HIDDEN, PORT_SELECTED_TOPK,
};

fn try_gpu_ctx() -> Option<Arc<ComputeContext>> {
    let dev = CudaDevice::open_device(0).ok()?;
    ComputeContext::cuda(dev, 1024 * 1024).ok()
}

fn cpu_ctx() -> Arc<ComputeContext> {
    ComputeContext::cpu(2).unwrap()
}

fn shape_slice(t: &DenseTensor) -> Vec<usize> {
    t.dims()[..t.rank()].to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn pillar1_raon_helmert_exact_math_and_connections_gpu_parity() {
    let cpu = cpu_ctx();
    let gpu = try_gpu_ctx();

    // 1. Verify Helmert basis Q (4x3): Q^T 1 == 0 and Q^T Q == I.
    let n = 4usize;
    let m = n - 1;
    let q = build_helmert_basis(n).unwrap();
    assert_eq!(q.len(), n * m);
    for col in 0..m {
        let sum: f32 = (0..n).map(|r| q[r * m + col]).sum();
        assert!(sum.abs() < 1e-6, "Q^T 1 col {col} = {sum}");
    }
    for c1 in 0..m {
        for c2 in 0..m {
            let dot: f32 = (0..n).map(|r| q[r * m + c1] * q[r * m + c2]).sum();
            let expected = if c1 == c2 { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-6, "Q^T Q [{c1},{c2}] = {dot}");
        }
    }

    // 2. Verify KRAFTON Raon exact closed-form slide example (n=4, eta=0 -> gamma=0.5).
    let z = vec![
        0.17f32, -0.08, 0.34, //
        -0.07, 0.01, 0.54, //
        0.19, -0.18, -0.06,
    ];
    let raon = RaonHelmertRadialProjector::new(n, 0.0).unwrap();
    let (h_mat, phi, e_mat, rho, gamma) = raon.project_detailed(&z, None).unwrap();
    assert!((gamma - 0.5).abs() < 1e-6);

    // E = Q Z Q^T has exact zero row and column sums.
    for i in 0..n {
        let rsum: f32 = (0..n).map(|j| e_mat[i * n + j]).sum();
        let csum: f32 = (0..n).map(|j| e_mat[j * n + i]).sum();
        assert!(rsum.abs() < 1e-6, "E row {i} sum = {rsum}");
        assert!(csum.abs() < 1e-6, "E col {i} sum = {csum}");
    }
    // Check rho matches the slide (~3.045), Phi and H are strictly positive doubly stochastic.
    assert!(
        (rho - 3.045).abs() < 0.05,
        "Raon radial shrinkage rho expected ~3.045, got {rho}"
    );
    for mat in [&phi, &h_mat] {
        for &v in mat {
            assert!(
                v > 0.0,
                "expected strictly interior doubly stochastic entry > 0, got {v}"
            );
        }
        for i in 0..n {
            let rsum: f32 = (0..n).map(|j| mat[i * n + j]).sum();
            let csum: f32 = (0..n).map(|j| mat[j * n + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-6, "row {i} sum = {rsum}");
            assert!((csum - 1.0).abs() < 1e-6, "col {i} sum = {csum}");
        }
    }
    assert!(max_abs_diff(&raon.project(&z).unwrap(), &h_mat) < 1e-7);

    // 3. SinkhornKnoppProjector doubly stochasticity check.
    let sinkhorn = SinkhornKnoppProjector::new(n, 20).unwrap();
    let h_sink = sinkhorn
        .project(&[
            1.2, -0.3, 0.1, 0.4, -0.2, 0.9, 0.5, -0.1, 0.0, 0.2, 1.1, -0.4, 0.3, -0.2, 0.2, 0.8,
        ])
        .unwrap();
    for i in 0..n {
        let rsum: f32 = (0..n).map(|j| h_sink[i * n + j]).sum();
        let csum: f32 = (0..n).map(|j| h_sink[j * n + i]).sum();
        assert!((rsum - 1.0).abs() < 1e-4, "Sinkhorn row {i} sum = {rsum}");
        assert!((csum - 1.0).abs() < 1e-4, "Sinkhorn col {i} sum = {csum}");
    }

    // 4. CUDA `mhc_branch_mix_fwd` CPU <-> GPU parity + all Connections SPI variants on GPU.
    let mut rng = SplitMix64::new(42);
    let (b, t, d) = (2usize, 8usize, 32usize);
    let x_data = rng.normal_vec(b * t * d, 0.5);
    let sub_data = rng.normal_vec(b * t * d, 0.3);
    let beta = vec![0.4f32, 0.6, 0.5, 0.7];

    let x_cpu =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, t as i64, d as i64], &x_data).unwrap();
    let sub_cpu =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, t as i64, d as i64], &sub_data).unwrap();
    let st_cpu = ResidualStreamState::init_multi_branch(&cpu, &x_cpu, n).unwrap();
    let mhc_raon = ManifoldHyperConnection::new_raon_helmert(n, 0.0, 99).unwrap();
    let merged_cpu = mhc_raon
        .merge_sublayer_output(&cpu, &st_cpu, &sub_cpu)
        .unwrap();
    let collapsed_cpu = mhc_raon.collapse_to_single(&cpu, &merged_cpu).unwrap();

    if let Some(ref gpu) = gpu {
        let h_gpu = DenseTensor::from_f32_slice(gpu, &[n as i64, n as i64], &h_mat).unwrap();
        let beta_gpu = DenseTensor::from_f32_slice(gpu, &[n as i64], &beta).unwrap();
        let h_cpu = DenseTensor::from_f32_slice(&cpu, &[n as i64, n as i64], &h_mat).unwrap();
        let beta_cpu = DenseTensor::from_f32_slice(&cpu, &[n as i64], &beta).unwrap();
        let st_vec = rng.normal_vec(b * t * n * d, 0.5);
        let st_c =
            DenseTensor::from_f32_slice(&cpu, &[(b * t) as i64, n as i64, d as i64], &st_vec)
                .unwrap();
        let st_g =
            DenseTensor::from_f32_slice(gpu, &[(b * t) as i64, n as i64, d as i64], &st_vec)
                .unwrap();
        let sub_c2 =
            DenseTensor::from_f32_slice(&cpu, &[(b * t) as i64, d as i64], &sub_data).unwrap();
        let sub_g2 =
            DenseTensor::from_f32_slice(gpu, &[(b * t) as i64, d as i64], &sub_data).unwrap();
        let out_c = mhc_branch_mix_fwd(&cpu, &st_c, &sub_c2, &h_cpu, &beta_cpu).unwrap();
        let out_g = mhc_branch_mix_fwd(gpu, &st_g, &sub_g2, &h_gpu, &beta_gpu).unwrap();
        let diff = max_abs_diff(&out_c.to_f32_vec(&cpu).unwrap(), &out_g.to_f32_vec(gpu).unwrap());
        assert!(diff < 1e-5, "mhc_branch_mix_fwd CPU vs GPU diff = {diff}");

        let x_gpu =
            DenseTensor::from_f32_slice(gpu, &[b as i64, t as i64, d as i64], &x_data).unwrap();
        let sub_gpu =
            DenseTensor::from_f32_slice(gpu, &[b as i64, t as i64, d as i64], &sub_data).unwrap();
        let st_gpu = ResidualStreamState::init_multi_branch(gpu, &x_gpu, n).unwrap();
        let merged_gpu = mhc_raon
            .merge_sublayer_output(gpu, &st_gpu, &sub_gpu)
            .unwrap();
        let collapsed_gpu = mhc_raon.collapse_to_single(gpu, &merged_gpu).unwrap();
        let diff_mhc = max_abs_diff(
            &collapsed_cpu.to_f32_vec(&cpu).unwrap(),
            &collapsed_gpu.to_f32_vec(gpu).unwrap(),
        );
        assert!(diff_mhc < 1e-5, "Raon mHC full CPU vs GPU diff = {diff_mhc}");

        let gated = GatedResidualConnection::new(gpu, d, 4, 101).unwrap();
        let g_st = gated.merge_sublayer_output(gpu, &st_gpu, &sub_gpu).unwrap();
        let g_out = gated.collapse_to_single(gpu, &g_st).unwrap();
        assert_eq!(shape_slice(&g_out), &[b, t, d]);

        let attn_res = AttentionResidualConnection::block_attn_res(d, 202);
        let mut h_st = ResidualStreamState::init_depth_history(gpu, &x_gpu, 2).unwrap();
        for _ in 0..3 {
            let inp = attn_res.prepare_sublayer_input(gpu, &h_st).unwrap();
            assert_eq!(shape_slice(&inp), &[b, t, d]);
            h_st = attn_res.merge_sublayer_output(gpu, &h_st, &sub_gpu).unwrap();
        }
        let ar_out = attn_res.collapse_to_single(gpu, &h_st).unwrap();
        assert_eq!(shape_slice(&ar_out), &[b, t, d]);
        println!(
            "[Pillar 1 Connections GPU OK] Raon rho={rho:.4}, mhc_cuda_diff={diff:.2e}, full_mhc_diff={diff_mhc:.2e}"
        );
    }
}

#[test]
fn pillar2_msa2_kernels_gradcheck_compressors_and_lookahead_gpu() {
    let cpu = cpu_ctx();
    let gpu = try_gpu_ctx();

    // 1. Order-preserving `u32` (16b FP16 score + 16b block ID) monotonicity test.
    let scores = [-100.0f32, -3.5, -0.01, 0.0, 0.01, 2.5, 42.0];
    let mut prev_key = 0u32;
    for (i, &sc) in scores.iter().enumerate() {
        let bid = (i as u16) * 1000 + 7;
        let k = pack_msa2_score_block_u32(sc, bid);
        assert_eq!(unpack_msa2_block_id(k), bid);
        if i > 0 {
            assert!(k > prev_key, "u32 packed order violated at idx {i}: {k} <= {prev_key}");
        }
        prev_key = k;
    }

    // 2. MSA2 SoftmaxPool + Exp-Free Max-Max TopK + Shared-KV Fwd + `dKVAccm` Bwd finite-diff check!
    let mut rng = SplitMix64::new(777);
    let (b, h_q, h_i, s, d_h, d_r, d_i) = (1usize, 4usize, 2usize, 16usize, 16usize, 4usize, 8usize);
    let d_v = d_h - d_r;
    let block_tokens = 4usize;
    let win_c = 2usize;
    let top_k = 3usize;

    let q_v = rng.normal_vec(b * h_q * s * d_h, 0.4);
    let kv_v = rng.normal_vec(b * s * d_h, 0.4);
    let qi_v = rng.normal_vec(b * h_i * s * d_i, 0.4);
    let ki_v = rng.normal_vec(b * s * d_i, 0.4);
    let probe_v = rng.normal_vec(d_i, 0.4);
    let dout_v = rng.normal_vec(b * h_q * s * d_v, 0.3);

    let q_c =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, h_q as i64, s as i64, d_h as i64], &q_v)
            .unwrap();
    let kv_c =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, s as i64, d_h as i64], &kv_v).unwrap();
    let qi_c =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, h_i as i64, s as i64, d_i as i64], &qi_v)
            .unwrap();
    let ki_c =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, s as i64, d_i as i64], &ki_v).unwrap();
    let probe_c = DenseTensor::from_f32_slice(&cpu, &[d_i as i64], &probe_v).unwrap();
    let dout_c =
        DenseTensor::from_f32_slice(&cpu, &[b as i64, h_q as i64, s as i64, d_v as i64], &dout_v)
            .unwrap();

    let kcomp_c = msa2_softmax_pool_keys_fwd(&cpu, &ki_c, &probe_c, win_c).unwrap();
    let (sc_c, topk_c) =
        msa2_exp_free_block_score_topk(&cpu, &qi_c, &kcomp_c, block_tokens, win_c, top_k).unwrap();
    let (out_c, lse_c) =
        msa2_shared_kv_sparse_attn_fwd(&cpu, &q_c, &kv_c, &topk_c, d_r, block_tokens).unwrap();
    let (dq_c, dkv_c) = msa2_shared_kv_sparse_attn_bwd(
        &cpu, &q_c, &kv_c, &out_c, &lse_c, &dout_c, &topk_c, d_r, block_tokens,
    )
    .unwrap();
    let (kl_distill, kl_head) = msa2_shared_lse_window_kl_loss(
        &cpu, &q_c, &kv_c, &qi_c, &kcomp_c, &topk_c, block_tokens, win_c,
    )
    .unwrap();
    assert!(kl_distill.is_finite() && kl_distill >= -1e-5, "kl_distill = {kl_distill}");
    assert!(kl_head.is_finite() && kl_head >= -1e-5, "kl_head = {kl_head}");

    // Finite-difference check on merged `dKVAccm`!
    let eps = 1e-3f32;
    let dkv_analytic = dkv_c.to_f32_vec(&cpu).unwrap();
    let mut max_fd_err = 0.0f32;
    for &idx in &[0usize, 2, 4, 7, 15, 20, 35, 63] {
        let mut kv_p = kv_v.clone();
        let mut kv_m = kv_v.clone();
        kv_p[idx] += eps;
        kv_m[idx] -= eps;
        let t_p =
            DenseTensor::from_f32_slice(&cpu, &[b as i64, s as i64, d_h as i64], &kv_p).unwrap();
        let t_m =
            DenseTensor::from_f32_slice(&cpu, &[b as i64, s as i64, d_h as i64], &kv_m).unwrap();
        let (op, _) =
            msa2_shared_kv_sparse_attn_fwd(&cpu, &q_c, &t_p, &topk_c, d_r, block_tokens).unwrap();
        let (om, _) =
            msa2_shared_kv_sparse_attn_fwd(&cpu, &q_c, &t_m, &topk_c, d_r, block_tokens).unwrap();
        let opv = op.to_f32_vec(&cpu).unwrap();
        let omv = om.to_f32_vec(&cpu).unwrap();
        let lp: f32 = opv.iter().zip(dout_v.iter()).map(|(a, b)| a * b).sum();
        let lm: f32 = omv.iter().zip(dout_v.iter()).map(|(a, b)| a * b).sum();
        let fd = (lp - lm) / (2.0 * eps);
        max_fd_err = max_fd_err.max((fd - dkv_analytic[idx]).abs());
    }
    assert!(max_fd_err < 2e-3, "MSA2 merged dKVAccm finite-diff error = {max_fd_err}");

    if let Some(ref gpu) = gpu {
        let q_g =
            DenseTensor::from_f32_slice(gpu, &[b as i64, h_q as i64, s as i64, d_h as i64], &q_v)
                .unwrap();
        let kv_g =
            DenseTensor::from_f32_slice(gpu, &[b as i64, s as i64, d_h as i64], &kv_v).unwrap();
        let qi_g =
            DenseTensor::from_f32_slice(gpu, &[b as i64, h_i as i64, s as i64, d_i as i64], &qi_v)
                .unwrap();
        let ki_g =
            DenseTensor::from_f32_slice(gpu, &[b as i64, s as i64, d_i as i64], &ki_v).unwrap();
        let probe_g = DenseTensor::from_f32_slice(gpu, &[d_i as i64], &probe_v).unwrap();
        let dout_g =
            DenseTensor::from_f32_slice(gpu, &[b as i64, h_q as i64, s as i64, d_v as i64], &dout_v)
                .unwrap();

        let kcomp_g = msa2_softmax_pool_keys_fwd(gpu, &ki_g, &probe_g, win_c).unwrap();
        let d_pool = max_abs_diff(&kcomp_c.to_f32_vec(&cpu).unwrap(), &kcomp_g.to_f32_vec(gpu).unwrap());
        assert!(d_pool < 1e-5, "SoftmaxPool GPU diff = {d_pool}");

        let (sc_g, topk_g) =
            msa2_exp_free_block_score_topk(gpu, &qi_g, &kcomp_g, block_tokens, win_c, top_k).unwrap();
        let d_sc = max_abs_diff(&sc_c.to_f32_vec(&cpu).unwrap(), &sc_g.to_f32_vec(gpu).unwrap());
        assert!(d_sc < 1e-5, "ExpFree BlockScore GPU diff = {d_sc}");

        let (out_g, lse_g) =
            msa2_shared_kv_sparse_attn_fwd(gpu, &q_g, &kv_g, &topk_g, d_r, block_tokens).unwrap();
        let d_fwd = max_abs_diff(&out_c.to_f32_vec(&cpu).unwrap(), &out_g.to_f32_vec(gpu).unwrap());
        assert!(d_fwd < 1e-5, "MSA2 Fwd GPU diff = {d_fwd}");

        let (dq_g, dkv_g) = msa2_shared_kv_sparse_attn_bwd(
            gpu, &q_g, &kv_g, &out_g, &lse_g, &dout_g, &topk_g, d_r, block_tokens,
        )
        .unwrap();
        let d_dq = max_abs_diff(&dq_c.to_f32_vec(&cpu).unwrap(), &dq_g.to_f32_vec(gpu).unwrap());
        let d_dkv = max_abs_diff(&dkv_c.to_f32_vec(&cpu).unwrap(), &dkv_g.to_f32_vec(gpu).unwrap());
        assert!(d_dq < 1e-4 && d_dkv < 1e-4, "MSA2 Bwd GPU diff dq={d_dq} dkv={d_dkv}");

        let mut sp = SoftmaxPoolCompressor::new(gpu, 4, d_i, 123).unwrap();
        sp.calibrate_from_queries(gpu, &qi_g).unwrap();
        assert_eq!(shape_slice(&sp.compress_keys(gpu, &ki_g).unwrap()), &[b, s / 4, d_i]);

        let fps = FpsL2KMeansCompressor::new(8, 2, 4).unwrap();
        assert_eq!(shape_slice(&fps.compress_keys(gpu, &ki_g).unwrap()), &[b, 4, d_i]);

        let avg = AvgPoolCompressor::new(4).unwrap();
        assert_eq!(shape_slice(&avg.compress_keys(gpu, &ki_g).unwrap()), &[b, 4, d_i]);
        let heavy = HeavyKvCompressor::new(4, 0.25).unwrap();
        assert_eq!(shape_slice(&heavy.compress_keys(gpu, &ki_g).unwrap()), &[b, 4, d_i]);

        let x_g =
            DenseTensor::from_f32_slice(gpu, &[1, 16, 32], &rng.normal_vec(16 * 32, 0.5)).unwrap();
        let la_g =
            DenseTensor::from_f32_slice(gpu, &[1, 16, 32], &rng.normal_vec(16 * 32, 0.5)).unwrap();
        let msa2_blk = SparseAttentionBlock::new(
            gpu,
            SparseAttentionConfig::msa2(32, 4, 16, 4, 2, 8, 4, 2),
            None,
            501,
        )
        .unwrap();
        let mut pkt = TensorPacket::single(TensorPacket::PORT_INPUT, x_g.clone());
        pkt.insert(PORT_LOOKAHEAD_HIDDEN, la_g);
        let out_pkt = msa2_blk
            .forward_ports_with_overlay(gpu, &pkt, "msa2", &NoopParamOverlay)
            .unwrap();
        assert_eq!(
            shape_slice(out_pkt.get(TensorPacket::PORT_OUTPUT).unwrap()),
            &[1, 16, 32]
        );
        assert!(out_pkt.get(PORT_SELECTED_TOPK).is_some());
        assert!(out_pkt.get(PORT_AUX_KL_LOSS).is_some());

        let gmla = SparseAttentionBlock::new(
            gpu,
            SparseAttentionConfig::gated_mla(32, 4, 16, 4, 4, 2),
            None,
            502,
        )
        .unwrap();
        let (gmla_out, _, _) = gmla
            .forward_detailed(gpu, &x_g, None, None, "gmla", &NoopParamOverlay)
            .unwrap();
        assert_eq!(shape_slice(&gmla_out), &[1, 16, 32]);
        println!(
            "[Pillar 2 MSA2 GPU OK] pool={d_pool:.2e} score={d_sc:.2e} fwd={d_fwd:.2e} dq={d_dq:.2e} dkv={d_dkv:.2e} fd_err={max_fd_err:.2e} kl=({kl_distill:.4},{kl_head:.4})"
        );
    }
}

#[test]
fn pillar3_universal_moe_latent_bias_balancing_and_cuda_permute_parity() {
    let cpu = cpu_ctx();
    let gpu = try_gpu_ctx();
    let mut rng = SplitMix64::new(303);

    let (n_tok, d) = (16usize, 32usize);
    let x_v = rng.normal_vec(n_tok * d, 0.5);
    let src_ids: Vec<i32> = (0..n_tok)
        .flat_map(|t| [t as i32, ((t + 3) % n_tok) as i32])
        .collect();
    let weights: Vec<f32> = (0..src_ids.len())
        .map(|i| if i % 2 == 0 { 0.6 } else { 0.4 })
        .collect();

    let x_c = DenseTensor::from_f32_slice(&cpu, &[n_tok as i64, d as i64], &x_v).unwrap();
    let ids_c =
        synop_compute::i32_tensor_from_slice(&cpu, &[src_ids.len() as i64], &src_ids).unwrap();
    let w_c = DenseTensor::from_f32_slice(&cpu, &[weights.len() as i64], &weights).unwrap();
    let perm_c = moe_topk_permute_fwd(&cpu, &x_c, &ids_c).unwrap();
    let comb_c = moe_unpermute_combine_fwd(&cpu, &perm_c, &ids_c, &w_c, n_tok).unwrap();

    if let Some(ref gpu) = gpu {
        let x_g = DenseTensor::from_f32_slice(gpu, &[n_tok as i64, d as i64], &x_v).unwrap();
        let ids_g =
            synop_compute::i32_tensor_from_slice(gpu, &[src_ids.len() as i64], &src_ids).unwrap();
        let w_g = DenseTensor::from_f32_slice(gpu, &[weights.len() as i64], &weights).unwrap();
        let perm_g = moe_topk_permute_fwd(gpu, &x_g, &ids_g).unwrap();
        let comb_g = moe_unpermute_combine_fwd(gpu, &perm_g, &ids_g, &w_g, n_tok).unwrap();
        let d_p = max_abs_diff(&perm_c.to_f32_vec(&cpu).unwrap(), &perm_g.to_f32_vec(gpu).unwrap());
        let d_u = max_abs_diff(&comb_c.to_f32_vec(&cpu).unwrap(), &comb_g.to_f32_vec(gpu).unwrap());
        assert!(d_p < 1e-5 && d_u < 1e-5, "MoE CUDA permute/combine diff: {d_p} / {d_u}");
    }

    let active_ctx = gpu.as_deref().unwrap_or(&cpu);
    let cfg = UniversalMoeConfig {
        d_model: 64,
        latent_dim: Some(16),
        use_latent_norm: true,
        num_routed_experts: 8,
        top_k: 2,
        d_ffn_routed: 32,
        num_shared_experts: 1,
        d_ffn_shared: 64,
        gated_shared_expert: true,
        affinity: AffinityKind::Sigmoid,
        selection: RoutingSelection::GroupLimitedTopK {
            num_groups: 4,
            topk_groups: 2,
        },
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        balance_policy: MoeBalancePolicy::default(),
        dispatch_policy: MoeDispatchPolicy::Dropless,
        bias_update_gamma: 0.02,
    };
    let mut moe = UniversalMoeBlock::new(active_ctx, cfg, 909).unwrap();
    assert_eq!(moe.projector.model_dim(), 64);
    assert_eq!(moe.projector.expert_dim(), 16);

    moe.router.bias_state.expert_bias = vec![0.8, 0.4, -0.2, -0.2, -0.2, -0.2, -0.2, -0.2];
    let batch_x =
        DenseTensor::from_f32_slice(active_ctx, &[2, 32, 64], &rng.normal_vec(2 * 32 * 64, 0.5))
            .unwrap();
    let (_, tel0) = moe.forward_moe(active_ctx, &batch_x).unwrap();
    let mut last_cv = tel0.load_cv;
    for _ in 0..80 {
        let (_, tel) = moe.forward_moe(active_ctx, &batch_x).unwrap();
        moe.update_load_balance_bias(&tel);
        last_cv = tel.load_cv;
    }
    assert!(
        last_cv < tel0.load_cv * 0.5,
        "Aux-Loss-Free Bias Balancing failed to reduce load_cv: {} -> {}",
        tel0.load_cv,
        last_cv
    );

    let mut cap_cfg = moe.cfg.clone();
    cap_cfg.dispatch_policy = MoeDispatchPolicy::CapacityFactor {
        factor: 0.75,
        drop_policy: TokenDropPolicy::HighestProb,
    };
    let cap_moe = UniversalMoeBlock::new(active_ctx, cap_cfg, 910).unwrap();
    let (cap_out, cap_tel) = cap_moe.forward_moe(active_ctx, &batch_x).unwrap();
    assert_eq!(shape_slice(&cap_out), &[2, 32, 64]);
    assert!(cap_tel.dropped_assignments > 0);
    println!(
        "[Pillar 3 UniversalMoE GPU OK] Latent 64->16 (4x), BiasBalance load_cv {:.3} -> {:.3}, cap_dropped={}",
        tel0.load_cv, last_cv, cap_tel.dropped_assignments
    );
}

#[test]
fn pillar4_engram_canonicalizer_and_hbm_vs_host_offload_gpu_parity() {
    let cpu = cpu_ctx();
    let gpu = try_gpu_ctx();
    let active_ctx = gpu.as_deref().unwrap_or(&cpu);

    let canon = Arc::new(LutTokenCanonicalizer::from_vocab_surfaces(&[
        "Hello", " hello", "ĠHELLO", "▁hello", "World", "Ġworld",
    ]));
    assert_eq!(canon.unique_canonical_count(), 2);
    assert_eq!(canon.canonicalize_ids(&[0, 1, 2, 3, 4, 5]), vec![0, 0, 0, 0, 1, 1]);

    let mut rng = SplitMix64::new(404);
    let h_data = rng.normal_vec(2 * 6 * 32, 0.5);
    let h_t = DenseTensor::from_f32_slice(active_ctx, &[2, 6, 32], &h_data).unwrap();
    let ids = vec![0u32, 1, 2, 4, 5, 3, 4, 5, 0, 1, 2, 3];

    let cfg_hbm = EngramConfig {
        d_model: 32,
        d_mem: 16,
        ngram_orders: vec![2, 3],
        heads_per_order: 2,
        base_buckets_per_head: 67,
        residency: MemoryTableResidency::DeviceHbm,
    };
    let mut cfg_host = cfg_hbm.clone();
    cfg_host.residency = MemoryTableResidency::HostOffload;

    let eng_hbm = EngramMemoryBlock::new(active_ctx, cfg_hbm, canon.clone(), 888).unwrap();
    let eng_host = EngramMemoryBlock::new(active_ctx, cfg_host, canon, 888).unwrap();

    let (out_hbm, gate_hbm) = eng_hbm.forward_engram(active_ctx, &h_t, &ids).unwrap();
    let (out_host, gate_host) = eng_host.forward_engram(active_ctx, &h_t, &ids).unwrap();
    let diff = max_abs_diff(
        &out_hbm.to_f32_vec(active_ctx).unwrap(),
        &out_host.to_f32_vec(active_ctx).unwrap(),
    );
    assert!(diff < 1e-5, "Engram DeviceHbm vs HostOffload diff = {diff}");
    assert!((gate_hbm - gate_host).abs() < 1e-5);
    println!(
        "[Pillar 4 Engram GPU OK] HBM vs HostOffload diff={diff:.2e}, mean_gate={gate_hbm:.4}"
    );
}

#[test]
fn pillar5_mtp_dflash_dspark_speculative_drafters_gpu() {
    let cpu = cpu_ctx();
    let gpu = try_gpu_ctx();
    let ctx = gpu.as_deref().unwrap_or(&cpu);
    let mut rng = SplitMix64::new(505);

    let (b, d, v) = (2usize, 32usize, 64usize);
    let last_h =
        DenseTensor::from_f32_slice(ctx, &[b as i64, d as i64], &rng.normal_vec(b * d, 0.5))
            .unwrap();
    let tgt_l1 =
        DenseTensor::from_f32_slice(ctx, &[b as i64, 6, d as i64], &rng.normal_vec(b * 6 * d, 0.4))
            .unwrap();
    let tgt_l2 =
        DenseTensor::from_f32_slice(ctx, &[b as i64, 6, d as i64], &rng.normal_vec(b * 6 * d, 0.4))
            .unwrap();
    let dctx = DraftContext {
        last_hidden: last_h,
        anchor_tokens: vec![5, 11],
        target_layer_contexts: vec![tgt_l1, tgt_l2],
    };

    let mtp = MtpModuleChain::new(ctx, v, d, 3, 0.3, 111).unwrap();
    let h_seq =
        DenseTensor::from_f32_slice(ctx, &[2, 8, d as i64], &rng.normal_vec(2 * 8 * d, 0.5))
            .unwrap();
    let tok_seq = vec![vec![1, 2, 3, 4, 5, 6, 7, 8], vec![8, 7, 6, 5, 4, 3, 2, 1]];
    let (mtp_loss, per_depth) = mtp.compute_mtp_training_loss(ctx, &h_seq, &tok_seq).unwrap();
    assert!(mtp_loss.is_finite() && mtp_loss > 0.0);
    assert_eq!(per_depth.len(), 3);

    let static_sched = StaticVerificationScheduler { draft_len: 3 };
    let mtp_prop = mtp
        .propose_draft(ctx, &dctx, &static_sched, "mtp", &NoopParamOverlay)
        .unwrap();
    assert_eq!(mtp_prop.kind, DrafterKind::MtpChain);
    assert_eq!(mtp_prop.drafter_forward_passes, 3);
    assert_eq!(mtp_prop.draft_tokens[0].len(), 3);

    let dflash = DFlashBlockDiffusionDrafter::new(ctx, v, d, 8, 2, 222).unwrap();
    let static8 = StaticVerificationScheduler { draft_len: 8 };
    let df_prop = dflash
        .propose_draft(ctx, &dctx, &static8, "dflash", &NoopParamOverlay)
        .unwrap();
    assert_eq!(df_prop.kind, DrafterKind::DFlashBlockDiffusion);
    assert_eq!(df_prop.drafter_forward_passes, 1);
    assert_eq!(df_prop.draft_tokens[0].len(), 8);

    let hw_sched = HardwareAwareConfidenceScheduler {
        min_len: 1,
        max_len: 8,
        target_base_latency: 1.0,
        target_per_token_latency: 0.04,
        draft_per_token_latency: 0.05,
        survival_stop_threshold: 0.35,
    };
    let dspark_high = DSparkConfidenceDrafter::new(ctx, v, d, 12, 8, 333)
        .unwrap()
        .with_confidence_bias(4.0);
    let dspark_low = DSparkConfidenceDrafter::new(ctx, v, d, 12, 8, 333)
        .unwrap()
        .with_confidence_bias(-4.0);

    let prop_hi = dspark_high
        .propose_draft(ctx, &dctx, &hw_sched, "dspark", &NoopParamOverlay)
        .unwrap();
    let prop_lo = dspark_low
        .propose_draft(ctx, &dctx, &hw_sched, "dspark", &NoopParamOverlay)
        .unwrap();
    let len_hi = hw_sched.choose_verify_length(&prop_hi.step_confidences[0]);
    let len_lo = hw_sched.choose_verify_length(&prop_lo.step_confidences[0]);
    assert!(
        len_hi > len_lo && prop_hi.draft_tokens[0].len() > prop_lo.draft_tokens[0].len(),
        "DSpark dynamic verify scheduler must adapt: hi={len_hi} vs lo={len_lo}"
    );
    println!(
        "[Pillar 5 Speculative GPU OK] MTP loss={mtp_loss:.4}, DFlash passes={} (K=8), DSpark verify len hi={len_hi} vs lo={len_lo}",
        df_prop.drafter_forward_passes
    );
}

#[test]
fn autograd_tape_msa2_sparse_attn_vjp_gpu() {
    let cpu = cpu_ctx();
    let gpu = try_gpu_ctx();
    let ctx = gpu.clone().unwrap_or(cpu);
    let mut rng = SplitMix64::new(3030);
    let q_t =
        DenseTensor::from_f32_slice(&ctx, &[1, 2, 8, 12], &rng.normal_vec(2 * 8 * 12, 0.4))
            .unwrap();
    let kv_t =
        DenseTensor::from_f32_slice(&ctx, &[1, 8, 12], &rng.normal_vec(8 * 12, 0.4)).unwrap();
    let topk_t = synop_compute::i32_tensor_from_slice(
        &ctx,
        &[1, 8, 2],
        &[0, -1, 0, -1, 0, -1, 0, -1, 1, 0, 1, 0, 1, 0, 1, 0],
    )
    .unwrap();
    let dout_t =
        DenseTensor::from_f32_slice(&ctx, &[1, 2, 8, 8], &rng.normal_vec(2 * 8 * 8, 0.3)).unwrap();

    let mut tape = synop_autograd::Tape::new(Arc::clone(&ctx));
    let q_leaf = tape.leaf(q_t, true);
    let kv_leaf = tape.leaf(kv_t, true);
    let out = tape.msa2_sparse_attn(&q_leaf, &kv_leaf, &topk_t, 4, 4).unwrap();
    let grads = tape.backward(&out, dout_t).unwrap();
    let dq = grads
        .get(&q_leaf)
        .expect("dQ missing")
        .to_f32_vec(&ctx)
        .unwrap();
    let dkv = grads
        .get(&kv_leaf)
        .expect("dKVAccm missing")
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(dq.iter().any(|&v| v.abs() > 1e-5) && dq.iter().all(|v| v.is_finite()));
    assert!(dkv.iter().any(|&v| v.abs() > 1e-5) && dkv.iter().all(|v| v.is_finite()));
    println!(
        "[Autograd Tape::msa2_sparse_attn GPU={} OK] dQ & merged dKVAccm live VJP verified",
        gpu.is_some()
    );
}
