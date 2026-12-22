use std::sync::Arc;

use synop_compute::{cat_dim, permute_nd, sdpa, slice_dim, ComputeContext, DenseTensor};
use synop_dist::{
    init_device_mesh, CfgParallelExecutor, CollectiveBackend, DTypeCompatibilityResolver,
    DTypeConflictReason, DTypeFallbackPolicy, DistriFusionPatchCache, DynamicAxialParallelPair,
    HybridUlyssesRingCp, InProcessCollectiveBackend, RuntimeSystemProfile, SpatialHaloExchange,
    ZigZagRingAttentionCp,
};
use synop_dtype::ScalarDType;

fn cpu_ctxs(n: usize) -> Vec<Arc<ComputeContext>> {
    (0..n).map(|_| ComputeContext::cpu(2).expect("cpu ctx")).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn bf16_and_f16_domain_parallel_end_to_end() {
    for dtype in [ScalarDType::BF16, ScalarDType::F16] {
        // 1. SpatialHaloExchange in BF16 / F16
        let ctxs4 = cpu_ctxs(4);
        let b4: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
        let mesh4 = init_device_mesh(&ctxs4, &[4], &["spatial"], b4).unwrap();
        let halo = SpatialHaloExchange::new(Arc::clone(&mesh4), "spatial", 2, 1).unwrap();

        let data: Vec<f32> = (0..24).map(|i| (i + 1) as f32).collect();
        let full_f32 = DenseTensor::from_f32_slice(&ctxs4[0], &[1, 1, 12, 2], &data).unwrap();
        let full_dt = full_f32.cast(&ctxs4[0], dtype).unwrap();
        let tiles: Vec<DenseTensor> = (0..4)
            .map(|r| slice_dim(&ctxs4[r], &full_dt, 2, r * 3, (r + 1) * 3).unwrap())
            .collect();
        let ex = halo.exchange(&ctxs4, &tiles).unwrap();
        assert_eq!(ex[0].dtype(), dtype);
        let r1_f32 = ex[1].cast(&ctxs4[1], ScalarDType::F32).unwrap().to_f32_vec(&ctxs4[1]).unwrap();
        assert_eq!(r1_f32, vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]);

        // 2. DynamicAxialParallelPair in BF16 / F16
        let dap = DynamicAxialParallelPair::new(mesh4, "dap_unused").err();
        assert!(dap.is_some());
        let b4b: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
        let mesh_dap = init_device_mesh(&ctxs4, &[4], &["dap"], b4b).unwrap();
        let dap = DynamicAxialParallelPair::new(mesh_dap, "dap").unwrap();
        let p_data: Vec<f32> = (0..8 * 8 * 4).map(|i| (i % 17) as f32 * 0.5).collect();
        let p_full = DenseTensor::from_f32_slice(&ctxs4[0], &[1, 8, 8, 4], &p_data)
            .unwrap()
            .cast(&ctxs4[0], dtype)
            .unwrap();
        let rows: Vec<DenseTensor> = (0..4)
            .map(|r| slice_dim(&ctxs4[r], &p_full, 1, r * 2, (r + 1) * 2).unwrap())
            .collect();
        let cols = dap.row_to_col(&ctxs4, &rows).unwrap();
        assert_eq!(cols[0].dtype(), dtype);
        let back = dap.col_to_row(&ctxs4, &cols).unwrap();
        let refs: Vec<&DenseTensor> = back.iter().collect();
        let reassembled = cat_dim(&ctxs4[0], &refs, 1)
            .unwrap()
            .cast(&ctxs4[0], ScalarDType::F32)
            .unwrap()
            .to_f32_vec(&ctxs4[0])
            .unwrap();
        assert!(max_abs_diff(&p_data, &reassembled) < 1e-2);

        // 3. CfgParallelExecutor in BF16 / F16
        let ctxs2 = cpu_ctxs(2);
        let b2: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);
        let mesh2 = init_device_mesh(&ctxs2, &[2], &["cfg"], b2).unwrap();
        let cfg = CfgParallelExecutor::new(mesh2, "cfg").unwrap();
        let cond_v: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 + 1.0).collect();
        let uncond_v: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let t_cond = DenseTensor::from_f32_slice(&ctxs2[0], &[1, 4, 4], &cond_v)
            .unwrap()
            .cast(&ctxs2[0], dtype)
            .unwrap();
        let t_uncond = DenseTensor::from_f32_slice(&ctxs2[1], &[1, 4, 4], &uncond_v)
            .unwrap()
            .cast(&ctxs2[1], dtype)
            .unwrap();
        let guided = cfg.combine(&ctxs2, &[t_cond, t_uncond], 4.0).unwrap();
        assert_eq!(guided[0].dtype(), dtype);
        let got = guided[0]
            .cast(&ctxs2[0], ScalarDType::F32)
            .unwrap()
            .to_f32_vec(&ctxs2[0])
            .unwrap();
        let exp: Vec<f32> = cond_v.iter().zip(uncond_v.iter()).map(|(c, u)| u + 4.0 * (c - u)).collect();
        assert!(max_abs_diff(&got, &exp) < 0.2, "CFG {dtype:?} diff too large");
    }
}

#[test]
fn bf16_zigzag_ring_and_2d_hybrid_cp_and_distrifusion() {
    let ctxs = cpu_ctxs(4);
    let b4: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh = init_device_mesh(&ctxs, &[4], &["cp"], b4).unwrap();
    let zz = ZigZagRingAttentionCp::new(mesh, "cp", true).unwrap();

    let (b, s, h, d) = (1usize, 16usize, 2usize, 8usize);
    let q_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
    let k_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
    let v_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.07).sin() * 0.5).collect();

    let q_bf16 = DenseTensor::from_f32_slice(&ctxs[0], &[1, 16, 2, 8], &q_data)
        .unwrap()
        .cast(&ctxs[0], ScalarDType::BF16)
        .unwrap();
    let k_bf16 = DenseTensor::from_f32_slice(&ctxs[0], &[1, 16, 2, 8], &k_data)
        .unwrap()
        .cast(&ctxs[0], ScalarDType::BF16)
        .unwrap();
    let v_bf16 = DenseTensor::from_f32_slice(&ctxs[0], &[1, 16, 2, 8], &v_data)
        .unwrap()
        .cast(&ctxs[0], ScalarDType::BF16)
        .unwrap();

    let q_ref = permute_nd(&ctxs[0], &q_bf16, &[0, 2, 1, 3]).unwrap();
    let k_ref = permute_nd(&ctxs[0], &k_bf16, &[0, 2, 1, 3]).unwrap();
    let v_ref = permute_nd(&ctxs[0], &v_bf16, &[0, 2, 1, 3]).unwrap();
    let (ref_bhsd, _) = sdpa(&ctxs[0], &q_ref, &k_ref, &v_ref, true).unwrap();
    let ref_f32 = permute_nd(&ctxs[0], &ref_bhsd, &[0, 2, 1, 3])
        .unwrap()
        .cast(&ctxs[0], ScalarDType::F32)
        .unwrap()
        .to_f32_vec(&ctxs[0])
        .unwrap();

    let q_zz = ZigZagRingAttentionCp::pack_zigzag_chunks(&ctxs, &q_bf16, 4).unwrap();
    let k_zz = ZigZagRingAttentionCp::pack_zigzag_chunks(&ctxs, &k_bf16, 4).unwrap();
    let v_zz = ZigZagRingAttentionCp::pack_zigzag_chunks(&ctxs, &v_bf16, 4).unwrap();
    let out_zz = zz.forward(&ctxs, &q_zz, &k_zz, &v_zz).unwrap();
    assert_eq!(out_zz[0].dtype(), ScalarDType::BF16);
    let out_f32 = ZigZagRingAttentionCp::unpack_zigzag_chunks(&ctxs[0], &out_zz)
        .unwrap()
        .cast(&ctxs[0], ScalarDType::F32)
        .unwrap()
        .to_f32_vec(&ctxs[0])
        .unwrap();
    assert!(max_abs_diff(&ref_f32, &out_f32) < 2e-2);

    // 2D Hybrid CP in BF16
    let b4h: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh2d = init_device_mesh(&ctxs, &[2, 2], &["cp_ring", "cp_ulysses"], b4h).unwrap();
    let usp = HybridUlyssesRingCp::new(mesh2d, "cp_ring", "cp_ulysses", true).unwrap();
    let qs: Vec<DenseTensor> = (0..4).map(|r| slice_dim(&ctxs[r], &q_bf16, 1, r * 4, (r + 1) * 4).unwrap()).collect();
    let ks: Vec<DenseTensor> = (0..4).map(|r| slice_dim(&ctxs[r], &k_bf16, 1, r * 4, (r + 1) * 4).unwrap()).collect();
    let vs: Vec<DenseTensor> = (0..4).map(|r| slice_dim(&ctxs[r], &v_bf16, 1, r * 4, (r + 1) * 4).unwrap()).collect();
    let usp_out = usp.forward(&ctxs, &qs, &ks, &vs).unwrap();
    assert_eq!(usp_out[0].dtype(), ScalarDType::BF16);

    // DistriFusionPatchCache in BF16
    let ctxs2 = cpu_ctxs(2);
    let b2: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);
    let mesh_p = init_device_mesh(&ctxs2, &[2], &["patch"], b2).unwrap();
    let mut df = DistriFusionPatchCache::new(mesh_p, "patch").unwrap();
    let qs2 = vec![slice_dim(&ctxs2[0], &q_bf16, 1, 0, 8).unwrap(), slice_dim(&ctxs2[1], &q_bf16, 1, 8, 16).unwrap()];
    let ks2 = vec![slice_dim(&ctxs2[0], &k_bf16, 1, 0, 8).unwrap(), slice_dim(&ctxs2[1], &k_bf16, 1, 8, 16).unwrap()];
    let vs2 = vec![slice_dim(&ctxs2[0], &v_bf16, 1, 0, 8).unwrap(), slice_dim(&ctxs2[1], &v_bf16, 1, 8, 16).unwrap()];
    let df_out = df.forward_step(&ctxs2, &qs2, &ks2, &vs2).unwrap();
    assert_eq!(df_out[0].dtype(), ScalarDType::BF16);
}

#[test]
fn gpu_generation_cuda_nccl_and_heterogeneous_cluster_dtype_guard() {
    let volta = RuntimeSystemProfile::from_cuda(7, 0, (12, 4), (2, 24));
    let ampere = RuntimeSystemProfile::from_cuda(8, 0, (12, 4), (2, 24));
    let ada_old_cuda = RuntimeSystemProfile::from_cuda(8, 9, (11, 7), (2, 24));
    let ada_old_nccl = RuntimeSystemProfile::from_cuda(8, 9, (12, 4), (2, 21));
    let hopper = RuntimeSystemProfile::from_cuda(9, 0, (12, 8), (2, 27));
    let blackwell_old_cuda = RuntimeSystemProfile::from_cuda(10, 0, (12, 6), (2, 27));
    let blackwell_new = RuntimeSystemProfile::from_cuda(10, 0, (12, 8), (2, 27));
    let metal_m1 = RuntimeSystemProfile::metal(false);
    let rocm_mi250 = RuntimeSystemProfile::rocm(90, true, false);
    let rocm_mi300 = RuntimeSystemProfile::rocm(94, true, true);

    // 1. Volta lacks BF16 -> falls back to F16 + recommends GradScaler; StrictError rejects!
    let r_v = DTypeCompatibilityResolver::resolve_rank(&volta, ScalarDType::BF16, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(r_v.resolved_compute, ScalarDType::F16);
    assert_eq!(r_v.reason, DTypeConflictReason::HardwareLacksBf16);
    assert!(r_v.recommend_grad_scaler);
    assert!(DTypeCompatibilityResolver::resolve_rank(&volta, ScalarDType::BF16, DTypeFallbackPolicy::StrictError).is_err());

    // 2. Ampere lacks FP8 -> BF16
    let r_a = DTypeCompatibilityResolver::resolve_rank(&ampere, ScalarDType::F8E4M3, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(r_a.resolved_compute, ScalarDType::BF16);
    assert_eq!(r_a.reason, DTypeConflictReason::HardwareLacksFp8);

    // 3. Ada with CUDA 11.7 (< 11.8) -> CudaVersionTooOldForFp8
    let r_ac = DTypeCompatibilityResolver::resolve_rank(&ada_old_cuda, ScalarDType::F8E4M3, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(r_ac.resolved_compute, ScalarDType::BF16);
    assert_eq!(r_ac.reason, DTypeConflictReason::CudaVersionTooOldForFp8);

    // 4. Ada with CUDA 12.4 + NCCL 2.21 (< 2.24) -> compute FP8 OK, wire promoted to BF16!
    let r_an = DTypeCompatibilityResolver::resolve_rank(&ada_old_nccl, ScalarDType::F8E4M3, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(r_an.resolved_compute, ScalarDType::F8E4M3);
    assert_eq!(r_an.resolved_collective_wire, ScalarDType::BF16);
    assert_eq!(r_an.reason, DTypeConflictReason::NcclVersionTooOldForFp8);

    // 5. Blackwell NVFP4 requires CUDA >= 12.8
    let (ok_old, fb_old, rsn_old) = DTypeCompatibilityResolver::resolve_nvfp4(&blackwell_old_cuda, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert!(!ok_old && fb_old == ScalarDType::F8E4M3 && rsn_old == DTypeConflictReason::CudaVersionTooOldForNvfp4);
    let (ok_new, _, rsn_new) = DTypeCompatibilityResolver::resolve_nvfp4(&blackwell_new, DTypeFallbackPolicy::StrictError).unwrap();
    assert!(ok_new && rsn_new == DTypeConflictReason::None);

    // 6. Metal M1 lacks BF16 & FP64; ROCm MI250 lacks FP8 while MI300 supports it
    assert_eq!(DTypeCompatibilityResolver::resolve_rank(&metal_m1, ScalarDType::F64, DTypeFallbackPolicy::AutoFallback).unwrap().resolved_compute, ScalarDType::F32);
    assert_eq!(DTypeCompatibilityResolver::resolve_rank(&rocm_mi250, ScalarDType::F8E4M3, DTypeFallbackPolicy::AutoFallback).unwrap().resolved_compute, ScalarDType::BF16);
    assert_eq!(DTypeCompatibilityResolver::resolve_rank(&rocm_mi300, ScalarDType::F8E4M3, DTypeFallbackPolicy::StrictError).unwrap().resolved_compute, ScalarDType::F8E4M3);

    // 7. Heterogeneous Cluster Negotiation: {Hopper H100, Ampere A100} requesting FP8 -> BF16 (bottleneck rank 1)
    let c1 = DTypeCompatibilityResolver::negotiate_cluster_dtype(&[hopper, ampere], ScalarDType::F8E4M3, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(c1.resolved_compute, ScalarDType::BF16);
    assert_eq!(c1.resolved_collective_wire, ScalarDType::BF16);
    assert_eq!(c1.bottleneck_rank, Some(1));

    // 8. Heterogeneous Cluster Negotiation: {Hopper H100, Volta V100} requesting BF16 -> F16 + GradScaler
    let c2 = DTypeCompatibilityResolver::negotiate_cluster_dtype(&[hopper, volta], ScalarDType::BF16, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(c2.resolved_compute, ScalarDType::F16);
    assert_eq!(c2.resolved_collective_wire, ScalarDType::F16);
    assert!(c2.recommend_grad_scaler);
    assert_eq!(c2.bottleneck_rank, Some(1));

    // 9. Heterogeneous NCCL versions: {Blackwell NCCL 2.27, Ada NCCL 2.21} requesting FP8 -> compute FP8, wire BF16
    let c3 = DTypeCompatibilityResolver::negotiate_cluster_dtype(&[blackwell_new, ada_old_nccl], ScalarDType::F8E4M3, DTypeFallbackPolicy::AutoFallback).unwrap();
    assert_eq!(c3.resolved_compute, ScalarDType::F8E4M3);
    assert_eq!(c3.resolved_collective_wire, ScalarDType::BF16);
    assert_eq!(c3.bottleneck_rank, Some(1));
    assert_eq!(c3.reason, DTypeConflictReason::NcclVersionTooOldForFp8);
}
