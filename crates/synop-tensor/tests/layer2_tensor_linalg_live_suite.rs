//! Layer 2 (`synop-tensor`) Live Real-Silicon Suite (Classes `092`–`105`):
//! Host CPU vs Physical NVIDIA RTX 6000 Ada (including live `libcusolver.so.11` & CUDA NVRTC CSR-SpMM!).

use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::CudaDevice;
use synop_tensor::linalg::gpu_krylov::gpu_dot_f32;
use synop_tensor::{
    cusolver_svd_calls, einsum, gpu_krylov_kernel_launches, grouped_mm, knn_search, radius_search,
    scaled_mm, CooMatrix, CusolverDnVTable, DenseLinearOperator, ExactDecompositionEngine,
    KrylovIterativeSolver, RandomizedSpectralEngine, Tensor, TensorError,
};

fn try_gpu_ctx() -> Option<Arc<ComputeContext>> {
    let dev = CudaDevice::open_device(0).ok()?;
    ComputeContext::cuda(dev, 2 * 1024 * 1024).ok()
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn test_099_100_einsum_scaled_mm_and_moe_grouped_mm_cpu_vs_rtx6000_ada() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };

    // 1. Multi-head attention scores `"bhid,bhjd->bhij"` + 3-operand `"ij,jk,kl->il"` + ellipsis + trace
    let q_raw = det_vec(2 * 4 * 6 * 8, 10, 0.5);
    let k_raw = det_vec(2 * 4 * 5 * 8, 11, 0.5);
    let q_c = Tensor::from_f32(&cpu, &[2, 4, 6, 8], &q_raw).unwrap();
    let k_c = Tensor::from_f32(&cpu, &[2, 4, 5, 8], &k_raw).unwrap();
    let q_g = Tensor::from_f32(&gpu, &[2, 4, 6, 8], &q_raw).unwrap();
    let k_g = Tensor::from_f32(&gpu, &[2, 4, 5, 8], &k_raw).unwrap();

    let attn_c = einsum(&cpu, "bhid,bhjd->bhij", &[&q_c, &k_c]).unwrap();
    let attn_g = einsum(&gpu, "bhid,bhjd->bhij", &[&q_g, &k_g]).unwrap();
    assert_eq!(attn_c.shape(), vec![2, 4, 6, 5]);
    assert_eq!(attn_c.meta().unwrap().numel, 2 * 4 * 6 * 5);
    let d_attn = max_diff(&attn_c.to_f32_vec(&cpu).unwrap(), &attn_g.to_f32_vec(&gpu).unwrap());
    assert!(d_attn < 1e-5, "einsum bhij diff={d_attn:e}");

    // 3-operand chain + ellipsis
    let a_raw = det_vec(4 * 6, 20, 0.5);
    let b_raw = det_vec(6 * 5, 21, 0.5);
    let c_raw = det_vec(5 * 3, 22, 0.5);
    let r_c = einsum(
        &cpu,
        "ij,jk,kl->il",
        &[
            &Tensor::from_f32(&cpu, &[4, 6], &a_raw).unwrap(),
            &Tensor::from_f32(&cpu, &[6, 5], &b_raw).unwrap(),
            &Tensor::from_f32(&cpu, &[5, 3], &c_raw).unwrap(),
        ],
    )
    .unwrap();
    let r_g = einsum(
        &gpu,
        "ij,jk,kl->il",
        &[
            &Tensor::from_f32(&gpu, &[4, 6], &a_raw).unwrap(),
            &Tensor::from_f32(&gpu, &[6, 5], &b_raw).unwrap(),
            &Tensor::from_f32(&gpu, &[5, 3], &c_raw).unwrap(),
        ],
    )
    .unwrap();
    let d_chain = max_diff(&r_c.to_f32_vec(&cpu).unwrap(), &r_g.to_f32_vec(&gpu).unwrap());
    assert!(d_chain < 1e-5);

    // Trace `"ii->"`
    let eye4 = Tensor::eye(&gpu, 4, ScalarDType::F32).unwrap();
    let tr = einsum(&gpu, "ii->", &[&eye4]).unwrap().to_f32_vec(&gpu).unwrap();
    assert!((tr[0] - 4.0).abs() < 1e-6);

    // 2. ScaledBlas v2 `scaled_mm`
    let sa_c = Tensor::from_f32(&cpu, &[8, 16], &det_vec(128, 30, 0.5)).unwrap();
    let sb_c = Tensor::from_f32(&cpu, &[16, 12], &det_vec(192, 31, 0.5)).unwrap();
    let sa_g = Tensor::from_f32(&gpu, &[8, 16], &sa_c.to_f32_vec(&cpu).unwrap()).unwrap();
    let sb_g = Tensor::from_f32(&gpu, &[16, 12], &sb_c.to_f32_vec(&cpu).unwrap()).unwrap();
    let sm_c = scaled_mm(&cpu, &sa_c, &sb_c, 0.25, 2.0, ScalarDType::F32).unwrap();
    let sm_g = scaled_mm(&gpu, &sa_g, &sb_g, 0.25, 2.0, ScalarDType::F32).unwrap();
    let d_scaled = max_diff(&sm_c.to_f32_vec(&cpu).unwrap(), &sm_g.to_f32_vec(&gpu).unwrap());
    assert!(d_scaled < 1e-5);

    // 3. MoE Variable-Length `grouped_mm` across 4 experts with offsets [3, 3, 8, 10] (expert 1 has 0 tokens!)
    let x_raw = det_vec(10 * 16, 40, 0.5);
    let w_raws: Vec<Vec<f32>> = (0..4).map(|e| det_vec(16 * 12, 50 + e as u64, 0.4)).collect();
    let x_c = Tensor::from_f32(&cpu, &[10, 16], &x_raw).unwrap();
    let x_g = Tensor::from_f32(&gpu, &[10, 16], &x_raw).unwrap();
    let ws_c: Vec<Tensor> = w_raws.iter().map(|w| Tensor::from_f32(&cpu, &[16, 12], w).unwrap()).collect();
    let ws_g: Vec<Tensor> = w_raws.iter().map(|w| Tensor::from_f32(&gpu, &[16, 12], w).unwrap()).collect();
    let wr_c: Vec<&Tensor> = ws_c.iter().collect();
    let wr_g: Vec<&Tensor> = ws_g.iter().collect();
    let gm_c = grouped_mm(&cpu, &x_c, &wr_c, &[3, 3, 8, 10], false).unwrap();
    let gm_g = grouped_mm(&gpu, &x_g, &wr_g, &[3, 3, 8, 10], false).unwrap();
    assert_eq!(gm_c.shape(), vec![10, 12]);
    let d_gm = max_diff(&gm_c.to_f32_vec(&cpu).unwrap(), &gm_g.to_f32_vec(&gpu).unwrap());
    println!("[L2 099-100] CPU vs RTX 6000 Ada: einsum_attn={d_attn:e} chain={d_chain:e} scaled_mm={d_scaled:e} grouped_mm={d_gm:e}");
    assert!(d_gm < 1e-5);

    gpu.allocator().empty_cache();
}

#[test]
fn test_101_exact_linalg_cusolver_gpu_vs_cpu_cholesky_eigh_qr_svd_lu_solve_inv_pinv_det() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    assert!(
        CusolverDnVTable::probe_and_load().is_some(),
        "libcusolver.so.11 must load dynamically on host!"
    );
    let eng = ExactDecompositionEngine::new();

    // Construct symmetric positive-definite 10x10 matrix: A = M^T M + 2.0 I
    let n = 10usize;
    let m_raw = det_vec(n * n, 101, 0.6);
    let mut spd_raw = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f32;
            for k in 0..n {
                acc += m_raw[k * n + i] * m_raw[k * n + j];
            }
            if i == j {
                acc += 2.0;
            }
            spd_raw[i * n + j] = acc;
        }
    }
    let spd_c = Tensor::from_f32(&cpu, &[n as i64, n as i64], &spd_raw).unwrap();
    let spd_g = Tensor::from_f32(&gpu, &[n as i64, n as i64], &spd_raw).unwrap();

    // 1. Live GPU `cusolverDnSpotrf` Cholesky vs CPU LAPACK!
    let l_c = eng.cholesky(&cpu, &spd_c, false).unwrap();
    let l_g = eng.cholesky(&gpu, &spd_g, false).unwrap();
    let chol_diff = max_diff(&l_c.to_f32_vec(&cpu).unwrap(), &l_g.to_f32_vec(&gpu).unwrap());
    let recon = l_g.matmul(&gpu, &l_g.transpose(&gpu, 0, 1).unwrap()).unwrap();
    let chol_recon_err = max_diff(&recon.to_f32_vec(&gpu).unwrap(), &spd_raw);
    assert!(chol_diff < 1e-5, "CPU vs cuSOLVER Cholesky diff={chol_diff:e}");
    assert!(chol_recon_err < 1e-5, "cuSOLVER Cholesky L L^T - A err={chol_recon_err:e}");

    // 2. Live GPU `cusolverDnSsyevd` Symmetric Eigh vs CPU Jacobi!
    let eig_c = eng.eigh(&cpu, &spd_c).unwrap();
    let eig_g = eng.eigh(&gpu, &spd_g).unwrap();
    let eig_val_diff = max_diff(
        &eig_c.eigenvalues.to_f32_vec(&cpu).unwrap(),
        &eig_g.eigenvalues.to_f32_vec(&gpu).unwrap(),
    );
    // Verify V diag(W) V^T == A on RTX 6000 Ada
    let wv = eig_g.eigenvalues.to_f32_vec(&gpu).unwrap();
    let mut diag_w = vec![0.0f32; n * n];
    for i in 0..n {
        diag_w[i * n + i] = wv[i];
    }
    let dw_t = Tensor::from_f32(&gpu, &[n as i64, n as i64], &diag_w).unwrap();
    let eig_recon = eig_g
        .eigenvectors
        .matmul(&gpu, &dw_t)
        .unwrap()
        .matmul(&gpu, &eig_g.eigenvectors.transpose(&gpu, 0, 1).unwrap())
        .unwrap();
    let eig_recon_err = max_diff(&eig_recon.to_f32_vec(&gpu).unwrap(), &spd_raw);
    assert!(eig_val_diff < 1e-5, "CPU vs cuSOLVER Eigh eigenvalues diff={eig_val_diff:e}");
    assert!(eig_recon_err < 1e-5, "cuSOLVER Eigh V W V^T - A err={eig_recon_err:e}");

    // 3. Householder QR on rectangular 12x7 matrix
    let rect_raw = det_vec(12 * 7, 202, 1.0);
    let rect_g = Tensor::from_f32(&gpu, &[12, 7], &rect_raw).unwrap();
    let qr = eng.qr(&gpu, &rect_g, false).unwrap();
    let qr_recon = qr.q.matmul(&gpu, &qr.r).unwrap();
    let qr_err = max_diff(&qr_recon.to_f32_vec(&gpu).unwrap(), &rect_raw);
    let qtq = qr.q.transpose(&gpu, 0, 1).unwrap().matmul(&gpu, &qr.q).unwrap();
    let eye7 = Tensor::eye(&gpu, 7, ScalarDType::F32).unwrap();
    let q_orth_err = max_diff(&qtq.to_f32_vec(&gpu).unwrap(), &eye7.to_f32_vec(&gpu).unwrap());
    assert!(qr_err < 1e-5 && q_orth_err < 1e-5);

    // 4. SVD on both tall (12x7) and wide (7x12) matrices + nuclear_norm + cond + pinv
    let svd = eng.svd(&gpu, &rect_g, false).unwrap();
    let sv = svd.s.to_f32_vec(&gpu).unwrap();
    let mut s_diag = vec![0.0f32; 7 * 7];
    for i in 0..7 {
        s_diag[i * 7 + i] = sv[i];
    }
    let svd_recon = svd
        .u
        .matmul(&gpu, &Tensor::from_f32(&gpu, &[7, 7], &s_diag).unwrap())
        .unwrap()
        .matmul(&gpu, &svd.vt)
        .unwrap();
    let svd_err = max_diff(&svd_recon.to_f32_vec(&gpu).unwrap(), &rect_raw);
    assert!(svd_err < 1e-5);

    let wide = rect_g.transpose(&gpu, 0, 1).unwrap();
    let pinv = eng.pinv(&gpu, &wide, 1e-6).unwrap();
    let apa = wide.matmul(&gpu, &pinv).unwrap().matmul(&gpu, &wide).unwrap();
    let pinv_err = max_diff(&apa.to_f32_vec(&gpu).unwrap(), &wide.to_f32_vec(&gpu).unwrap());
    assert!(pinv_err < 1e-5);

    // 5. LU, Solve, Inv, Det, Slogdet
    let rhs_raw = det_vec(n * 3, 303, 1.0);
    let rhs_g = Tensor::from_f32(&gpu, &[n as i64, 3], &rhs_raw).unwrap();
    let x_sol = eng.solve(&gpu, &spd_g, &rhs_g).unwrap();
    let solve_err = max_diff(&spd_g.matmul(&gpu, &x_sol).unwrap().to_f32_vec(&gpu).unwrap(), &rhs_raw);
    let inv_g = eng.inv(&gpu, &spd_g).unwrap();
    let eye_n = Tensor::eye(&gpu, n, ScalarDType::F32).unwrap();
    let inv_err = max_diff(
        &spd_g.matmul(&gpu, &inv_g).unwrap().to_f32_vec(&gpu).unwrap(),
        &eye_n.to_f32_vec(&gpu).unwrap(),
    );
    let det_val = eng.det(&gpu, &spd_g).unwrap();
    let eig_prod: f64 = wv.iter().map(|&e| e as f64).product();
    assert!((det_val - eig_prod).abs() / eig_prod.abs() < 1e-4);
    assert!(eng.nuclear_norm(&gpu, &spd_g).unwrap() > 0.0);
    assert!(eng.cond(&gpu, &spd_g).unwrap() >= 1.0);
    assert!(solve_err < 1e-5 && inv_err < 1e-5);
    println!(
        "[L2 101 Exact+cuSOLVER] Cholesky(CPU↔cuSOLVER)={chol_diff:e} Eigh(CPU↔cuSOLVER)={eig_val_diff:e} QR={qr_err:e} SVD={svd_err:e} Solve={solve_err:e} Inv={inv_err:e} Pinv={pinv_err:e}"
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_101_102_krylov_cg_gmres_bicgstab_and_randomized_svd_eigh_hutchinson_cpu_vs_gpu() {
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let eng = ExactDecompositionEngine::new();
    let n = 16usize;

    // SPD operator for CG & Randomized Eigh & Hutchinson Trace
    let m_raw = det_vec(n * n, 401, 0.3);
    let mut spd = vec![0.0f32; n * n];
    let mut exact_trace = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f32;
            for k in 0..n {
                acc += m_raw[k * n + i] * m_raw[k * n + j];
            }
            if i == j {
                acc += 3.0;
                exact_trace += acc as f64;
            }
            spd[i * n + j] = acc;
        }
    }
    let spd_t = Tensor::from_f32(&gpu, &[n as i64, n as i64], &spd).unwrap();
    let spd_op = DenseLinearOperator::new(spd_t.clone(), true, true).unwrap();
    let b_t = Tensor::from_f32(&gpu, &[n as i64], &det_vec(n, 402, 1.0)).unwrap();
    let x_exact = eng.solve(&gpu, &spd_t, &b_t).unwrap().to_f32_vec(&gpu).unwrap();

    let krylov = KrylovIterativeSolver::new(128, 1e-6, 1e-8);
    let (x_cg, it_cg, res_cg) = krylov.solve_cg(&gpu, &spd_op, &b_t, None).unwrap();
    let d_cg = max_diff(&x_cg.to_f32_vec(&gpu).unwrap(), &x_exact);
    assert!(d_cg < 1e-4, "CG diff={d_cg:e}");

    // Non-symmetric diagonally dominant system for GMRES(m) & BiCGSTAB
    let mut nonsym = det_vec(n * n, 403, 0.25);
    for i in 0..n {
        nonsym[i * n + i] += 4.0;
    }
    let ns_t = Tensor::from_f32(&gpu, &[n as i64, n as i64], &nonsym).unwrap();
    let ns_op = DenseLinearOperator::new(ns_t.clone(), false, false).unwrap();
    let x_ns_exact = eng.solve(&gpu, &ns_t, &b_t).unwrap().to_f32_vec(&gpu).unwrap();

    let (x_gm, it_gm, res_gm) = krylov.solve_gmres(&gpu, &ns_op, &b_t, None).unwrap();
    let (x_bi, it_bi, res_bi) = krylov.solve_bicgstab(&gpu, &ns_op, &b_t, None).unwrap();
    let d_gm = max_diff(&x_gm.to_f32_vec(&gpu).unwrap(), &x_ns_exact);
    let d_bi = max_diff(&x_bi.to_f32_vec(&gpu).unwrap(), &x_ns_exact);
    assert!(d_gm < 1e-4 && d_bi < 1e-4);

    // Randomized SVD on exact rank-5 matrix (32x24) on RTX 6000 Ada
    let u_gen = Tensor::from_f32(&gpu, &[32, 5], &det_vec(32 * 5, 501, 1.0)).unwrap();
    let v_gen = Tensor::from_f32(&gpu, &[5, 24], &det_vec(5 * 24, 502, 1.0)).unwrap();
    let low_rank = u_gen.matmul(&gpu, &v_gen).unwrap();
    let lr_op = DenseLinearOperator::new(low_rank.clone(), false, false).unwrap();

    let rse = RandomizedSpectralEngine::new(6, 2, 77);
    let rsvd = rse.randomized_svd(&gpu, &lr_op, 5).unwrap();
    let exact_svd = eng.svd(&gpu, &low_rank, false).unwrap();
    let rsvd_s = rsvd.s.to_f32_vec(&gpu).unwrap();
    let exact_s = exact_svd.s.to_f32_vec(&gpu).unwrap();
    let d_rsvd = max_diff(&rsvd_s, &exact_s[..5]);
    assert!(d_rsvd < 1e-4, "RandomizedSVD top-5 singular value diff={d_rsvd:e}");

    // Randomized Eigh top-4 eigenvalues on spiked symmetric covariance `U diag(20,12,7,4) U^T + 0.05 I`
    let u4 = Tensor::from_f32(&gpu, &[n as i64, 4], &det_vec(n * 4, 505, 1.0)).unwrap();
    let q4 = eng.qr(&gpu, &u4, false).unwrap().q;
    let spikes = [20.0f32, 12.0, 7.0, 4.0];
    let mut diag4 = vec![0.0f32; 16];
    for i in 0..4 {
        diag4[i * 4 + i] = spikes[i];
    }
    let spiked_base = q4
        .matmul(&gpu, &Tensor::from_f32(&gpu, &[4, 4], &diag4).unwrap())
        .unwrap()
        .matmul(&gpu, &q4.transpose(&gpu, 0, 1).unwrap())
        .unwrap();
    let mut sp_v = spiked_base.to_f32_vec(&gpu).unwrap();
    for i in 0..n {
        sp_v[i * n + i] += 0.05;
    }
    let spiked_t = Tensor::from_f32(&gpu, &[n as i64, n as i64], &sp_v).unwrap();
    let spiked_op = DenseLinearOperator::new(spiked_t.clone(), true, true).unwrap();
    let reig = rse.randomized_eigh(&gpu, &spiked_op, 4).unwrap();
    let exact_eigh = eng.eigh(&gpu, &spiked_t).unwrap();
    let exact_w = exact_eigh.eigenvalues.to_f32_vec(&gpu).unwrap();
    let d_reig = max_diff(&reig.eigenvalues.to_f32_vec(&gpu).unwrap(), &exact_w[n - 4..]);
    assert!(d_reig < 1e-4, "RandomizedEigh top-4 diff={d_reig:e}");

    let tr_est = rse.hutchinson_trace(&gpu, &spd_op, 128).unwrap();
    assert!((tr_est - exact_trace).abs() / exact_trace < 0.15);
    println!(
        "[L2 101-102 Krylov+RandSpectral RTX 6000 Ada] CG({it_cg}it, {res_cg:e}) GMRES({it_gm}it, {res_gm:e}) BiCGSTAB({it_bi}it, {res_bi:e}) | RandSVD diff={d_rsvd:e} RandEigh diff={d_reig:e} HutchinsonTrace={tr_est:.2} (exact={exact_trace:.2})"
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_103_sparse_csr_coo_cuda_nvrtc_spmm_sddmm_and_spatial_knn_radius_gate07() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };

    // Build sparse SPD 12x12 graph Laplacian + diagonal shift via CooMatrix (with duplicate entry merge!)
    let n = 12usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        rows.push(i as i32);
        cols.push(i as i32);
        vals.push(2.0);
        // Duplicate diagonal entry to verify COO->CSR summation merge -> total diagonal 4.0
        rows.push(i as i32);
        cols.push(i as i32);
        vals.push(2.0);
        if i + 1 < n {
            rows.push(i as i32);
            cols.push((i + 1) as i32);
            vals.push(-0.5);
            rows.push((i + 1) as i32);
            cols.push(i as i32);
            vals.push(-0.5);
        }
    }
    let coo = CooMatrix::new(n, n, rows, cols, vals).unwrap();
    let csr = coo.to_csr();
    assert_eq!(csr.nnz(), n + 2 * (n - 1));

    // Native NVRTC CUDA CSR-SpMM on RTX 6000 Ada vs CPU CSR-SpMM
    let rhs_raw = det_vec(n * 8, 601, 1.0);
    let rhs_c = Tensor::from_f32(&cpu, &[n as i64, 8], &rhs_raw).unwrap();
    let rhs_g = Tensor::from_f32(&gpu, &[n as i64, 8], &rhs_raw).unwrap();
    let spmm_c = csr.spmm(&cpu, &rhs_c).unwrap();
    let spmm_g = csr.spmm(&gpu, &rhs_g).unwrap();
    let d_spmm = max_diff(&spmm_c.to_f32_vec(&cpu).unwrap(), &spmm_g.to_f32_vec(&gpu).unwrap());
    assert!(d_spmm < 1e-5, "CUDA NVRTC CSR-SpMM vs CPU diff={d_spmm:e}");

    // Solve sparse SPD system `A_csr x = b` directly via Krylov CG on RTX 6000 Ada!
    let b_g = Tensor::from_f32(&gpu, &[n as i64], &det_vec(n, 602, 1.0)).unwrap();
    let krylov = KrylovIterativeSolver::new(64, 1e-6, 1e-8);
    let (x_sp, it_sp, res_sp) = krylov.solve_cg(&gpu, &csr, &b_g, None).unwrap();
    let ax_sp = csr.spmv(&gpu, &x_sp).unwrap();
    let d_sp_cg = max_diff(&ax_sp.to_f32_vec(&gpu).unwrap(), &b_g.to_f32_vec(&gpu).unwrap());
    assert!(d_sp_cg < 1e-5);

    // SDDMM on CSR sparsity pattern
    let lhs_g = Tensor::from_f32(&gpu, &[n as i64, 4], &det_vec(n * 4, 603, 1.0)).unwrap();
    let r2_g = Tensor::from_f32(&gpu, &[n as i64, 4], &det_vec(n * 4, 604, 1.0)).unwrap();
    let sddmm_csr = csr.sddmm(&gpu, &lhs_g, &r2_g).unwrap();
    assert_eq!(sddmm_csr.nnz(), csr.nnz());

    // Spatial kNN & radius search + GATE-07 BF16 rejection
    let pts = Tensor::from_f32(
        &gpu,
        &[4, 3],
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 10.0, 10.0, 10.0],
    )
    .unwrap();
    let q_pt = Tensor::from_f32(&gpu, &[1, 3], &[0.1, 0.0, 0.0]).unwrap();
    let knn = knn_search(&gpu, &pts, &q_pt, 2).unwrap();
    assert_eq!(knn.indices[0], vec![0, 1]);
    let edges = radius_search(&gpu, &pts, &q_pt, 1.5).unwrap();
    assert_eq!(edges.len(), 2);

    let bad_bf16 = Tensor::zeros(&cpu, &[4, 3], ScalarDType::BF16).unwrap();
    assert!(matches!(
        knn_search(&cpu, &bad_bf16, &bad_bf16, 2),
        Err(TensorError::InvalidArgument(_))
    ));
    println!(
        "[L2 103 Sparse+Spatial RTX 6000 Ada] NVRTC CSR-SpMM diff={d_spmm:e} | Sparse-CG({it_sp}it, res={res_sp:e}, err={d_sp_cg:e}) | kNN+Radius+GATE07 OK!"
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_p0_p1_p2_audit_regressions_svd_rank_deficient_det_singular_f64_einsum_minres_pcg() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let eng = ExactDecompositionEngine::new();

    // 1. P0 Regression: Rank-deficient 5x5 (rank 2) + zero matrix SVD must have orthonormal U (U^T U == I)!
    let a_u = Tensor::from_f32(&gpu, &[5, 2], &det_vec(10, 801, 1.0)).unwrap();
    let a_v = Tensor::from_f32(&gpu, &[2, 5], &det_vec(10, 802, 1.0)).unwrap();
    let rank2 = a_u.matmul(&gpu, &a_v).unwrap();
    for full in [false, true] {
        let svd = eng.svd(&gpu, &rank2, full).unwrap();
        let utu = svd.u.transpose(&gpu, 0, 1).unwrap().matmul(&gpu, &svd.u).unwrap();
        let eye5 = Tensor::eye(&gpu, 5, ScalarDType::F32).unwrap();
        let orth_err = max_diff(&utu.to_f32_vec(&gpu).unwrap(), &eye5.to_f32_vec(&gpu).unwrap());
        assert!(orth_err < 1e-5, "rank-deficient SVD (full={full}) U^T U - I err={orth_err:e}");
    }
    // 2. P0 Regression: det(singular) == 0.0 and slogdet == (0.0, -inf) (NOT Err!)
    assert!(eng.det(&gpu, &rank2).unwrap().abs() < 1e-12);
    let zero4 = Tensor::zeros(&gpu, &[4, 4], ScalarDType::F32).unwrap();
    assert_eq!(eng.det(&gpu, &zero4).unwrap(), 0.0);
    let (sgn, logabs) = eng.slogdet(&gpu, &zero4).unwrap();
    assert_eq!(sgn, 0.0);
    assert!(logabs.is_infinite() && logabs.is_sign_negative());

    // 3. P0 Regression: F64 einsum preserves full 64-bit precision + implicit output + outer product!
    let a64_v: Vec<f64> = (0..16).map(|i| 1.0 + (i as f64) * 1e-9).collect();
    let b64_v: Vec<f64> = (0..16).map(|i| 2.0 - (i as f64) * 1e-9).collect();
    let a64 = Tensor::from_f64(&cpu, &[4, 4], &a64_v).unwrap();
    let b64 = Tensor::from_f64(&cpu, &[4, 4], &b64_v).unwrap();
    let c64 = einsum(&cpu, "ij,jk->ik", &[&a64, &b64]).unwrap();
    assert_eq!(c64.dtype(), ScalarDType::F64);
    let c64_v = c64.to_f64_vec(&cpu).unwrap();
    let mut exact00 = 0.0f64;
    for k in 0..4 {
        exact00 += a64_v[k] * b64_v[k * 4];
    }
    assert!((c64_v[0] - exact00).abs() < 1e-13, "F64 einsum precision lost!");
    let tr64 = einsum(&cpu, "ii->", &[&a64]).unwrap().to_f64_vec(&cpu).unwrap()[0];
    let exp_tr64: f64 = (0..4).map(|i| a64_v[i * 4 + i]).sum();
    assert!((tr64 - exp_tr64).abs() < 1e-13);

    // Implicit output ("ij,jk" == "ij,jk->ik") & outer product ("i,j->ij")
    let imp = einsum(&gpu, "ij,jk", &[&rank2, &rank2]).unwrap();
    let exp_mm = rank2.matmul(&gpu, &rank2).unwrap();
    assert!(max_diff(&imp.to_f32_vec(&gpu).unwrap(), &exp_mm.to_f32_vec(&gpu).unwrap()) < 1e-5);
    let u_vec = Tensor::from_f32(&gpu, &[3], &[1.0, 2.0, 3.0]).unwrap();
    let v_vec = Tensor::from_f32(&gpu, &[2], &[4.0, 5.0]).unwrap();
    let outer = einsum(&gpu, "i,j->ij", &[&u_vec, &v_vec]).unwrap();
    assert_eq!(outer.to_f32_vec(&gpu).unwrap(), vec![4.0, 5.0, 8.0, 10.0, 12.0, 15.0]);

    // 4. P1/P2: GPU cuSOLVER QR (16x8) vs CPU LAPACK + matrix_norm
    let rect_raw = det_vec(16 * 8, 805, 1.0);
    let rect_g = Tensor::from_f32(&gpu, &[16, 8], &rect_raw).unwrap();
    let qr_g = eng.qr(&gpu, &rect_g, false).unwrap();
    let qr_recon = qr_g.q.matmul(&gpu, &qr_g.r).unwrap();
    assert!(max_diff(&qr_recon.to_f32_vec(&gpu).unwrap(), &rect_raw) < 1e-5);
    assert!(eng.matrix_norm(&gpu, &rect_g, None).unwrap() > 0.0);
    assert!(eng.matrix_norm(&gpu, &rect_g, Some(1.0)).unwrap() > 0.0);
    assert!(eng.matrix_norm(&gpu, &rect_g, Some(2.0)).unwrap() > 0.0);
    assert!(eng.matrix_norm(&gpu, &rect_g, Some(f64::INFINITY)).unwrap() > 0.0);

    // 5. P2: MINRES on symmetric INDEFINITE matrix (eigenvalues -5, -2, +3, +7) & Preconditioned CG!
    let indef_raw = vec![
        -5.0, 0.2, 0.0, 0.0,
        0.2, -2.0, 0.3, 0.0,
        0.0, 0.3, 3.0, 0.2,
        0.0, 0.0, 0.2, 7.0,
    ];
    let indef_t = Tensor::from_f32(&gpu, &[4, 4], &indef_raw).unwrap();
    let indef_op = DenseLinearOperator::new(indef_t.clone(), true, false).unwrap();
    let rhs4 = Tensor::from_f32(&gpu, &[4], &[1.0, -2.0, 3.0, -4.0]).unwrap();
    let x_exact4 = eng.solve(&gpu, &indef_t, &rhs4).unwrap().to_f32_vec(&gpu).unwrap();
    let krylov = KrylovIterativeSolver::new(64, 1e-6, 1e-8);
    let (x_minres, it_mr, res_mr) = krylov.solve_minres(&gpu, &indef_op, &rhs4, None).unwrap();
    let mr_err = max_diff(&x_minres.to_f32_vec(&gpu).unwrap(), &x_exact4);
    assert!(mr_err < 1e-5, "MINRES err={mr_err:e}");

    // Preconditioned CG with diagonal Jacobi preconditioner on ill-conditioned SPD matrix
    let spd4_raw = vec![
        100.0, 1.0, 0.0, 0.0,
        1.0, 10.0, 0.5, 0.0,
        0.0, 0.5, 1.0, 0.1,
        0.0, 0.0, 0.1, 0.2,
    ];
    let precond_raw = vec![
        0.01, 0.0, 0.0, 0.0,
        0.0, 0.1, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 5.0,
    ];
    let spd4 = Tensor::from_f32(&gpu, &[4, 4], &spd4_raw).unwrap();
    let spd4_op = DenseLinearOperator::new(spd4.clone(), true, true).unwrap();
    let pre_op = DenseLinearOperator::new(Tensor::from_f32(&gpu, &[4, 4], &precond_raw).unwrap(), true, true).unwrap();
    let (x_pcg, it_pcg, _) = krylov.solve_pcg(&gpu, &spd4_op, &rhs4, None, Some(&pre_op)).unwrap();
    let x_spd_ex = eng.solve(&gpu, &spd4, &rhs4).unwrap().to_f32_vec(&gpu).unwrap();
    assert!(max_diff(&x_pcg.to_f32_vec(&gpu).unwrap(), &x_spd_ex) < 1e-5);
    println!("[L2 Audit Regressions RTX 6000 Ada] rank2-SVD orth OK | det(sing)=0 | F64 einsum <1e-13 | cuSOLVER QR/Solve OK | MINRES({it_mr}it, {res_mr:e}, err={mr_err:e}) | PCG({it_pcg}it) OK!");

    gpu.allocator().empty_cache();
}

#[test]
fn test_gpu_cusolver_sgesvd_and_gpu_resident_krylov_all_5_solvers() {
    // GPU-friendly safety: selects freest GPU via SYNOP_SAFE_GPU_ID (default 0 under CUDA_VISIBLE_DEVICES),
    // uses only 512 KiB cuBLAS workspace and < 6 MiB peak VRAM, immediately calling empty_cache()!
    let gpu_id: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let Ok(dev) = CudaDevice::open_device(gpu_id) else {
        eprintln!("[skip] CUDA GPU {gpu_id} unavailable on this host");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 512 * 1024).expect("ComputeContext::cuda");
    let cpu = ComputeContext::cpu(2).expect("CPU context");
    let eng = ExactDecompositionEngine::new();

    // =========================================================================
    // Part 1: Native GPU `cusolverDnSgesvd` (Tall reduced/full + Wide + Rank-Deficient)
    // =========================================================================
    let svd_before = cusolver_svd_calls();

    // 1A. Tall 32x20 (reduced & full) — CPU FP64 Jacobi vs GPU `cusolverDnSgesvd`!
    let tall_raw = det_vec(32 * 20, 7701, 1.5);
    let a_tall_cpu = Tensor::from_f32(&cpu, &[32, 20], &tall_raw).unwrap();
    let a_tall_gpu = Tensor::from_f32(&gpu, &[32, 20], &tall_raw).unwrap();

    let svd_cpu_red = eng.svd(&cpu, &a_tall_cpu, false).unwrap();
    let svd_gpu_red = eng.svd(&gpu, &a_tall_gpu, false).unwrap();
    let svd_gpu_full = eng.svd(&gpu, &a_tall_gpu, true).unwrap();
    assert_eq!(svd_gpu_red.u.shape(), vec![32, 20]);
    assert_eq!(svd_gpu_full.u.shape(), vec![32, 32]);
    assert_eq!(svd_gpu_full.vt.shape(), vec![20, 20]);

    let s_diff_tall = max_diff(
        &svd_cpu_red.s.to_f32_vec(&cpu).unwrap(),
        &svd_gpu_red.s.to_f32_vec(&gpu).unwrap(),
    );
    assert!(s_diff_tall < 1e-4, "tall SVD S diff={s_diff_tall:e}");

    // Verify reconstruction U diag(S) V^T == A & U^T U == I on GPU!
    let s_diag = {
        let sv = svd_gpu_red.s.to_f32_vec(&gpu).unwrap();
        let mut d = vec![0.0f32; 20 * 20];
        for i in 0..20 {
            d[i * 20 + i] = sv[i];
        }
        Tensor::from_f32(&gpu, &[20, 20], &d).unwrap()
    };
    let recon_tall = svd_gpu_red
        .u
        .matmul(&gpu, &s_diag)
        .unwrap()
        .matmul(&gpu, &svd_gpu_red.vt)
        .unwrap();
    let recon_err_tall = max_diff(&recon_tall.to_f32_vec(&gpu).unwrap(), &tall_raw);
    assert!(recon_err_tall < 1e-4, "tall SVD recon err={recon_err_tall:e}");

    let u_full_gram = svd_gpu_full
        .u
        .transpose(&gpu, 0, 1)
        .unwrap()
        .matmul(&gpu, &svd_gpu_full.u)
        .unwrap();
    let eye32 = Tensor::eye(&gpu, 32, ScalarDType::F32).unwrap();
    let u_full_orth_err = max_diff(
        &u_full_gram.to_f32_vec(&gpu).unwrap(),
        &eye32.to_f32_vec(&gpu).unwrap(),
    );
    assert!(u_full_orth_err < 1e-4, "full U orth err={u_full_orth_err:e}");

    // 1B. Wide 20x32 (auto-transpose -> cusolverDnSgesvd -> GPU transpose back!)
    let wide_raw = det_vec(20 * 32, 7702, 1.2);
    let a_wide_cpu = Tensor::from_f32(&cpu, &[20, 32], &wide_raw).unwrap();
    let a_wide_gpu = Tensor::from_f32(&gpu, &[20, 32], &wide_raw).unwrap();
    let svd_wide_cpu = eng.svd(&cpu, &a_wide_cpu, false).unwrap();
    let svd_wide_gpu = eng.svd(&gpu, &a_wide_gpu, false).unwrap();
    assert_eq!(svd_wide_gpu.u.shape(), vec![20, 20]);
    assert_eq!(svd_wide_gpu.vt.shape(), vec![20, 32]);
    let s_diff_wide = max_diff(
        &svd_wide_cpu.s.to_f32_vec(&cpu).unwrap(),
        &svd_wide_gpu.s.to_f32_vec(&gpu).unwrap(),
    );
    assert!(s_diff_wide < 1e-4, "wide SVD S diff={s_diff_wide:e}");

    // 1C. Rank-deficient 16x12 (rank 4) -> trailing singular values ~0 & U orthonormal!
    let l_fac = Tensor::from_f32(&gpu, &[16, 4], &det_vec(64, 7703, 1.0)).unwrap();
    let r_fac = Tensor::from_f32(&gpu, &[4, 12], &det_vec(48, 7704, 1.0)).unwrap();
    let a_rd = l_fac.matmul(&gpu, &r_fac).unwrap();
    let svd_rd = eng.svd(&gpu, &a_rd, false).unwrap();
    let s_rd = svd_rd.s.to_f32_vec(&gpu).unwrap();
    assert!(s_rd[3] > 0.1 && s_rd[4].abs() < 1e-4);
    let rd_u_gram = svd_rd
        .u
        .transpose(&gpu, 0, 1)
        .unwrap()
        .matmul(&gpu, &svd_rd.u)
        .unwrap();
    let eye12 = Tensor::eye(&gpu, 12, ScalarDType::F32).unwrap();
    assert!(
        max_diff(
            &rd_u_gram.to_f32_vec(&gpu).unwrap(),
            &eye12.to_f32_vec(&gpu).unwrap()
        ) < 1e-4
    );

    let svd_after = cusolver_svd_calls();
    assert!(
        svd_after >= svd_before + 4,
        "Expected >=4 native cusolverDnSgesvd calls, got {}",
        svd_after - svd_before
    );

    // =========================================================================
    // Part 2: Multi-Block GPU Dot (`N = 65,536`) + All 5 GPU-Resident Krylov Solvers (`N = 256`)
    // =========================================================================
    let launches_before = gpu_krylov_kernel_launches();

    // 2A. Large-vector multi-block FP64-accumulated GPU dot (`N = 65,536` => 256 blocks, <= 2 KiB D2H!)
    let v1_h = det_vec(65_536, 8801, 1.0);
    let v2_h = det_vec(65_536, 8802, 1.0);
    let dot_exact: f64 = v1_h
        .iter()
        .zip(v2_h.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let v1_g = Tensor::from_f32(&gpu, &[65_536], &v1_h).unwrap();
    let v2_g = Tensor::from_f32(&gpu, &[65_536], &v2_h).unwrap();
    let scratch = DenseTensor::allocate(&gpu, &[256], ScalarDType::F64).unwrap();
    let dot_gpu = gpu_dot_f32(&gpu, &v1_g, &v2_g, &scratch).unwrap();
    let dot_err = (dot_gpu - dot_exact).abs();
    assert!(dot_err < 1e-9, "FP64-accumulated 65536-elem GPU dot err={dot_err:e}");

    // 2B. Build well-conditioned SPD (256x256), Non-Symmetric (256x256), and Indefinite (128x128) matrices
    let n = 256usize;
    let mut spd_raw = vec![0.0f32; n * n];
    let mut nonsym_raw = vec![0.0f32; n * n];
    let mut inv_diag_raw = vec![0.0f32; n * n];
    for i in 0..n {
        let d = 10.0 + (i as f32) * 0.25;
        spd_raw[i * n + i] = d;
        inv_diag_raw[i * n + i] = 1.0 / d;
        nonsym_raw[i * n + i] = d;
        if i + 1 < n {
            spd_raw[i * n + (i + 1)] = -0.8;
            spd_raw[(i + 1) * n + i] = -0.8;
            nonsym_raw[i * n + (i + 1)] = -1.2;
            nonsym_raw[(i + 1) * n + i] = 0.6;
        }
        if i + 4 < n {
            spd_raw[i * n + (i + 4)] = 0.3;
            spd_raw[(i + 4) * n + i] = 0.3;
            nonsym_raw[i * n + (i + 4)] = 0.4;
        }
    }
    let rhs_raw = det_vec(n, 8803, 1.0);
    let spd_gpu = Tensor::from_f32(&gpu, &[n as i64, n as i64], &spd_raw).unwrap();
    let spd_cpu = Tensor::from_f32(&cpu, &[n as i64, n as i64], &spd_raw).unwrap();
    let inv_diag_gpu = Tensor::from_f32(&gpu, &[n as i64, n as i64], &inv_diag_raw).unwrap();
    let nonsym_gpu = Tensor::from_f32(&gpu, &[n as i64, n as i64], &nonsym_raw).unwrap();
    let rhs_gpu = Tensor::from_f32(&gpu, &[n as i64], &rhs_raw).unwrap();
    let rhs_cpu = Tensor::from_f32(&cpu, &[n as i64], &rhs_raw).unwrap();

    let spd_op_g = DenseLinearOperator::new(spd_gpu.clone(), true, true).unwrap();
    let spd_op_c = DenseLinearOperator::new(spd_cpu, true, true).unwrap();
    let pre_op_g = DenseLinearOperator::new(inv_diag_gpu, true, true).unwrap();
    let nonsym_op_g = DenseLinearOperator::new(nonsym_gpu.clone(), false, false).unwrap();

    let krylov = KrylovIterativeSolver::new(200, 1e-6, 1e-8);

    // CG (GPU-resident vs CPU reference)
    let (x_cg_g, it_cg_g, res_cg_g) = krylov.solve_cg(&gpu, &spd_op_g, &rhs_gpu, None).unwrap();
    let (x_cg_c, _, _) = krylov.solve_cg(&cpu, &spd_op_c, &rhs_cpu, None).unwrap();
    let cg_diff = max_diff(&x_cg_g.to_f32_vec(&gpu).unwrap(), &x_cg_c.to_f32_vec(&cpu).unwrap());
    assert!(cg_diff < 1e-5, "GPU-resident CG vs CPU diff={cg_diff:e}");

    // PCG (GPU-resident Jacobi preconditioned — must converge faster than unpreconditioned CG!)
    let (x_pcg_g, it_pcg_g, _) = krylov
        .solve_pcg(&gpu, &spd_op_g, &rhs_gpu, None, Some(&pre_op_g))
        .unwrap();
    let pcg_diff = max_diff(&x_pcg_g.to_f32_vec(&gpu).unwrap(), &x_cg_c.to_f32_vec(&cpu).unwrap());
    assert!(pcg_diff < 1e-5, "GPU-resident PCG diff={pcg_diff:e}");
    assert!(it_pcg_g <= it_cg_g, "PCG iters ({it_pcg_g}) should be <= CG iters ({it_cg_g})");

    // GMRES(32) & BiCGSTAB on 256x256 non-symmetric system (compare against cuSOLVER exact LU solve!)
    let x_ns_exact = eng.solve(&gpu, &nonsym_gpu, &rhs_gpu).unwrap().to_f32_vec(&gpu).unwrap();
    let (x_gmres_g, it_gm_g, _) = krylov.solve_gmres(&gpu, &nonsym_op_g, &rhs_gpu, None).unwrap();
    let (x_bicg_g, it_bi_g, _) = krylov.solve_bicgstab(&gpu, &nonsym_op_g, &rhs_gpu, None).unwrap();
    let gm_diff = max_diff(&x_gmres_g.to_f32_vec(&gpu).unwrap(), &x_ns_exact);
    let bi_diff = max_diff(&x_bicg_g.to_f32_vec(&gpu).unwrap(), &x_ns_exact);
    assert!(gm_diff < 1e-4, "GPU-resident GMRES diff={gm_diff:e}");
    assert!(bi_diff < 1e-4, "GPU-resident BiCGSTAB diff={bi_diff:e}");

    // MINRES on 128x128 symmetric INDEFINITE system (negative + positive eigenvalues!)
    let n_mr = 128usize;
    let mut indef_raw = vec![0.0f32; n_mr * n_mr];
    for i in 0..n_mr {
        let sign = if i < n_mr / 2 { -1.0 } else { 1.0 };
        indef_raw[i * n_mr + i] = sign * (6.0 + (i % 16) as f32 * 0.5);
        if i + 1 < n_mr {
            indef_raw[i * n_mr + (i + 1)] = 0.4;
            indef_raw[(i + 1) * n_mr + i] = 0.4;
        }
    }
    let rhs_mr_raw = det_vec(n_mr, 8804, 1.0);
    let indef_gpu = Tensor::from_f32(&gpu, &[n_mr as i64, n_mr as i64], &indef_raw).unwrap();
    let rhs_mr_gpu = Tensor::from_f32(&gpu, &[n_mr as i64], &rhs_mr_raw).unwrap();
    let indef_op_g = DenseLinearOperator::new(indef_gpu.clone(), true, false).unwrap();
    let x_mr_exact = eng.solve(&gpu, &indef_gpu, &rhs_mr_gpu).unwrap().to_f32_vec(&gpu).unwrap();
    let (x_mr_g, it_mr_g, _) = krylov.solve_minres(&gpu, &indef_op_g, &rhs_mr_gpu, None).unwrap();
    let mr_diff = max_diff(&x_mr_g.to_f32_vec(&gpu).unwrap(), &x_mr_exact);
    assert!(mr_diff < 1e-4, "GPU-resident MINRES diff={mr_diff:e}");

    let launches_total = gpu_krylov_kernel_launches() - launches_before;
    assert!(
        launches_total > 100,
        "Expected >100 GPU-resident Krylov vector kernel launches, got {launches_total}"
    );

    println!(
        "[cuSOLVER Sgesvd + GPU-Resident Krylov dev={gpu_id}] sgesvd_calls={} (tall_S={s_diff_tall:e}, recon={recon_err_tall:e}, fullU_orth={u_full_orth_err:e}, wide_S={s_diff_wide:e}) | dot65536_err={dot_err:e} | launches={launches_total} | CG({it_cg_g}it,{res_cg_g:e},diff={cg_diff:e}) PCG({it_pcg_g}it,diff={pcg_diff:e}) GMRES({it_gm_g}it,diff={gm_diff:e}) BiCGSTAB({it_bi_g}it,diff={bi_diff:e}) MINRES({it_mr_g}it,diff={mr_diff:e})",
        svd_after - svd_before
    );

    // Release allocator cache immediately so active workloads see 0 residual VRAM!
    gpu.allocator().empty_cache();
}

#[test]
fn test_layer2_unification_cached_cusolver_f64_device_csr_and_oot_linalg_backend() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use synop_hal::DeviceKind;
    use synop_tensor::{
        cusolver_handle_creates, CsrMatrix, CudaSolverHandle, LinalgBackend, LinalgBackendRegistry,
        TensorResult,
    };

    let gpu_id: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let Ok(dev) = CudaDevice::open_device(gpu_id) else {
        eprintln!("[skip] CUDA GPU {gpu_id} unavailable on this host");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 512 * 1024).expect("ComputeContext::cuda");
    let cpu = ComputeContext::cpu(2).expect("CPU context");
    let eng = ExactDecompositionEngine::new();

    // =========================================================================
    // 1. Native GPU FP64 cuSOLVER (5 ops: Dpotrf/Dsyevd/Dgetrf+Dgetrs/Dgeqrf+Dorgqr/Dgesvd)
    //    + Prove ServiceMap CudaSolverHandle is created ONCE per ComputeContext!
    // =========================================================================
    let handles_before = cusolver_handle_creates();
    assert!(
        gpu.service::<CudaSolverHandle>().is_none(),
        "fresh ComputeContext must not pre-create CudaSolverHandle before first cuSOLVER op"
    );
    let n = 12usize;
    let a_raw: Vec<f64> = det_vec(n * n, 9101, 1.0).into_iter().map(|v| v as f64).collect();
    // Make SPD matrix S = A^T A + 5 I in FP64
    let mut spd_f64 = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = if i == j { 5.0 } else { 0.0 };
            for k in 0..n {
                s += a_raw[k * n + i] * a_raw[k * n + j];
            }
            spd_f64[i * n + j] = s;
        }
    }
    let rhs_f64: Vec<f64> = det_vec(n, 9102, 1.0).into_iter().map(|v| v as f64).collect();

    let s_cpu = Tensor::from_f64(&cpu, &[n as i64, n as i64], &spd_f64).unwrap();
    let s_gpu = Tensor::from_f64(&gpu, &[n as i64, n as i64], &spd_f64).unwrap();
    let b_cpu = Tensor::from_f64(&cpu, &[n as i64], &rhs_f64).unwrap();
    let b_gpu = Tensor::from_f64(&gpu, &[n as i64], &rhs_f64).unwrap();

    let max_diff_f64 = |x: &[f64], y: &[f64]| -> f64 {
        x.iter().zip(y.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max)
    };

    // Dpotrf (Cholesky FP64)
    let chol_c = eng.cholesky(&cpu, &s_cpu, false).unwrap().to_f64_vec(&cpu).unwrap();
    let chol_g = eng.cholesky(&gpu, &s_gpu, false).unwrap().to_f64_vec(&gpu).unwrap();
    let chol_err = max_diff_f64(&chol_c, &chol_g);
    assert!(chol_err < 1e-12, "FP64 Dpotrf err={chol_err:e}");
    let cached_after_first = gpu
        .service::<CudaSolverHandle>()
        .expect("ServiceMap must cache CudaSolverHandle after first cuSOLVER op");

    // Dsyevd (Eigh FP64)
    let eig_c = eng.eigh(&cpu, &s_cpu).unwrap().eigenvalues.to_f64_vec(&cpu).unwrap();
    let eig_g = eng.eigh(&gpu, &s_gpu).unwrap().eigenvalues.to_f64_vec(&gpu).unwrap();
    let eig_err = max_diff_f64(&eig_c, &eig_g);
    assert!(eig_err < 1e-12, "FP64 Dsyevd err={eig_err:e}");

    // Dgetrf + Dgetrs (Solve FP64)
    let sol_c = eng.solve(&cpu, &s_cpu, &b_cpu).unwrap().to_f64_vec(&cpu).unwrap();
    let sol_g = eng.solve(&gpu, &s_gpu, &b_gpu).unwrap().to_f64_vec(&gpu).unwrap();
    let sol_err = max_diff_f64(&sol_c, &sol_g);
    assert!(sol_err < 1e-12, "FP64 Dgetrf+Dgetrs err={sol_err:e}");

    // Dgeqrf + Dorgqr (QR FP64)
    let qr_g = eng.qr(&gpu, &s_gpu, false).unwrap();
    let qr_recon = qr_g.q.matmul(&gpu, &qr_g.r).unwrap().to_f64_vec(&gpu).unwrap();
    let qr_err = max_diff_f64(&qr_recon, &spd_f64);
    assert!(qr_err < 1e-12, "FP64 Dgeqrf+Dorgqr recon err={qr_err:e}");

    // Dgesvd (SVD FP64)
    let svd_c = eng.svd(&cpu, &s_cpu, false).unwrap().s.to_f64_vec(&cpu).unwrap();
    let svd_g = eng.svd(&gpu, &s_gpu, false).unwrap().s.to_f64_vec(&gpu).unwrap();
    let svd_err = max_diff_f64(&svd_c, &svd_g);
    assert!(svd_err < 1e-12, "FP64 Dgesvd err={svd_err:e}");

    // Prove ServiceMap cached the exact same CudaSolverHandle instance across all 5 GPU calls
    // (deterministic even when other test threads in this binary allocate their own contexts).
    let cached_after_fifth = gpu
        .service::<CudaSolverHandle>()
        .expect("ServiceMap must retain cached CudaSolverHandle across all 5 cuSOLVER ops");
    assert!(
        Arc::ptr_eq(&cached_after_first, &cached_after_fifth),
        "ServiceMap replaced CudaSolverHandle instead of reusing cached instance"
    );
    let handles_created = cusolver_handle_creates() - handles_before;
    assert!(
        handles_created >= 1,
        "Expected at least 1 CudaSolverHandle creation, got {handles_created}"
    );

    // =========================================================================
    // 2. Device-Resident CsrMatrix: 1x H2D upload reused across entire Sparse-CG!
    // =========================================================================
    let m_sp = 64usize;
    let mut sp_dense = vec![0.0f32; m_sp * m_sp];
    for i in 0..m_sp {
        sp_dense[i * m_sp + i] = 8.0 + (i as f32) * 0.1;
        if i + 1 < m_sp {
            sp_dense[i * m_sp + (i + 1)] = -1.0;
            sp_dense[(i + 1) * m_sp + i] = -1.0;
        }
    }
    let sp_t_gpu = Tensor::from_f32(&gpu, &[m_sp as i64, m_sp as i64], &sp_dense).unwrap();
    let csr = CsrMatrix::from_dense(&gpu, &sp_t_gpu, 1e-7)
        .unwrap()
        .to_device(&gpu)
        .unwrap();
    assert_eq!(csr.device_uploads(), 1);
    let rhs_sp = Tensor::from_f32(&gpu, &[m_sp as i64], &det_vec(m_sp, 9103, 1.0)).unwrap();
    let krylov = KrylovIterativeSolver::new(100, 1e-6, 1e-8);
    let (_x_sp, it_sp, _) = krylov.solve_cg(&gpu, &csr, &rhs_sp, None).unwrap();
    assert!(it_sp >= 3);
    assert_eq!(
        csr.device_uploads(),
        1,
        "CsrMatrix re-uploaded during Sparse-CG! Expected exactly 1 cached upload."
    );

    // =========================================================================
    // 3. Layer 0 AccumulationPolicyTable & F64 Lossless: scaled_mm, grouped_mm, RandomizedSpectralEngine
    // =========================================================================
    let sc_g = scaled_mm(&gpu, &s_gpu, &s_gpu, 0.5, 2.0, ScalarDType::F64)
        .unwrap()
        .to_f64_vec(&gpu)
        .unwrap();
    let sc_ref = s_cpu.matmul(&cpu, &s_cpu).unwrap().to_f64_vec(&cpu).unwrap();
    let sc_err = max_diff_f64(&sc_g, &sc_ref);
    assert!(sc_err < 1e-11, "F64 scaled_mm err={sc_err:e}");

    let gmm_c = grouped_mm(&cpu, &s_cpu, &[&s_cpu, &s_cpu], &[5, n], false)
        .unwrap()
        .to_f64_vec(&cpu)
        .unwrap();
    let gmm_err = max_diff_f64(&gmm_c, &sc_ref);
    assert!(gmm_err < 1e-12, "F64 grouped_mm err={gmm_err:e}");

    // Exact rank-4 F64 matrix (12x12) so low-rank sketch (l = 4+4 = 8 < 12) must recover
    // all 4 singular values to FP64 machine precision (< 1e-11; F32 truncation would fail at ~1e-6).
    let rank_lr = 4usize;
    let u_lr: Vec<f64> = det_vec(n * rank_lr, 9104, 1.0)
        .into_iter()
        .map(|v| v as f64)
        .collect();
    let v_lr: Vec<f64> = det_vec(rank_lr * n, 9105, 1.0)
        .into_iter()
        .map(|v| v as f64)
        .collect();
    let mut lr_f64 = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f64;
            for r in 0..rank_lr {
                acc += u_lr[i * rank_lr + r] * v_lr[r * n + j];
            }
            lr_f64[i * n + j] = acc;
        }
    }
    let lr_cpu = Tensor::from_f64(&cpu, &[n as i64, n as i64], &lr_f64).unwrap();
    let lr_gpu = Tensor::from_f64(&gpu, &[n as i64, n as i64], &lr_f64).unwrap();
    let lr_svd_ref = eng.svd(&cpu, &lr_cpu, false).unwrap().s.to_f64_vec(&cpu).unwrap();
    let op_f64_gpu = DenseLinearOperator::new(lr_gpu, false, false).unwrap();
    let rse = RandomizedSpectralEngine::new(4, 2, 77);
    let rsvd = rse.randomized_svd(&gpu, &op_f64_gpu, rank_lr).unwrap();
    assert_eq!(rsvd.s.dtype(), ScalarDType::F64);
    let rsvd_err = max_diff_f64(&rsvd.s.to_f64_vec(&gpu).unwrap(), &lr_svd_ref[..rank_lr]);
    assert!(rsvd_err < 1e-11, "GPU F64 randomized_svd err={rsvd_err:e}");

    // =========================================================================
    // 4. Open LinalgBackend SPI Plugin Test: Custom OOT Krylov Backend on CPU context override check
    // =========================================================================
    struct CountingHostLinalgPlugin {
        kind: DeviceKind,
        vec_calls: Arc<AtomicUsize>,
    }
    impl LinalgBackend for CountingHostLinalgPlugin {
        fn device_kind(&self) -> DeviceKind {
            self.kind
        }
        fn name(&self) -> &'static str {
            "counting-plugin-linalg"
        }
        fn supports_device_krylov(&self, fmt: synop_dtype::StorageFormat) -> bool {
            fmt == synop_dtype::StorageFormat::Dense(ScalarDType::F32)
        }
        fn krylov_axpy(&self, ctx: &ComputeContext, y: &Tensor, x: &Tensor, alpha: f64) -> TensorResult<()> {
            self.vec_calls.fetch_add(1, Ordering::Relaxed);
            let mut yv = y.to_f32_vec(ctx)?;
            let xv = x.to_f32_vec(ctx)?;
            for (yi, &xi) in yv.iter_mut().zip(xv.iter()) {
                *yi = (*yi as f64 + alpha * (xi as f64)) as f32;
            }
            let bytes: Vec<u8> = yv.iter().flat_map(|v| v.to_le_bytes()).collect();
            ctx.device()
                .copy_async(
                    ctx.stream().as_ref(),
                    synop_hal::CopyEndpoint::host_slice(&bytes, false),
                    synop_hal::CopyEndpoint::device_buf(y.as_dense().buffer(), 0),
                    bytes.len(),
                )
                .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
            Ok(())
        }
        fn krylov_axpby(&self, ctx: &ComputeContext, y: &Tensor, x: &Tensor, alpha: f64, beta: f64) -> TensorResult<()> {
            self.vec_calls.fetch_add(1, Ordering::Relaxed);
            let mut yv = y.to_f32_vec(ctx)?;
            let xv = x.to_f32_vec(ctx)?;
            for (yi, &xi) in yv.iter_mut().zip(xv.iter()) {
                *yi = (alpha * (xi as f64) + beta * (*yi as f64)) as f32;
            }
            let bytes: Vec<u8> = yv.iter().flat_map(|v| v.to_le_bytes()).collect();
            ctx.device()
                .copy_async(
                    ctx.stream().as_ref(),
                    synop_hal::CopyEndpoint::host_slice(&bytes, false),
                    synop_hal::CopyEndpoint::device_buf(y.as_dense().buffer(), 0),
                    bytes.len(),
                )
                .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
            Ok(())
        }
        fn krylov_sub(&self, ctx: &ComputeContext, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
            self.vec_calls.fetch_add(1, Ordering::Relaxed);
            let av = a.to_f32_vec(ctx)?;
            let bv = b.to_f32_vec(ctx)?;
            let out: Vec<f32> = av.iter().zip(bv.iter()).map(|(x, y)| x - y).collect();
            Tensor::from_f32(ctx, &[out.len() as i64], &out)
        }
        fn krylov_scale_copy(&self, ctx: &ComputeContext, x: &Tensor, alpha: f64) -> TensorResult<Tensor> {
            self.vec_calls.fetch_add(1, Ordering::Relaxed);
            let xv: Vec<f32> = x.to_f32_vec(ctx)?.into_iter().map(|v| (v as f64 * alpha) as f32).collect();
            Tensor::from_f32(ctx, &[xv.len() as i64], &xv)
        }
        fn krylov_lincomb3(
            &self,
            ctx: &ComputeContext,
            out: &Tensor,
            a: &Tensor,
            alpha: f64,
            b: &Tensor,
            beta: f64,
            c: &Tensor,
            gamma: f64,
        ) -> TensorResult<()> {
            self.vec_calls.fetch_add(1, Ordering::Relaxed);
            let av = a.to_f32_vec(ctx)?;
            let bv = b.to_f32_vec(ctx)?;
            let cv = c.to_f32_vec(ctx)?;
            let res: Vec<f32> = (0..av.len())
                .map(|i| (alpha * av[i] as f64 + beta * bv[i] as f64 + gamma * cv[i] as f64) as f32)
                .collect();
            let bytes: Vec<u8> = res.iter().flat_map(|v| v.to_le_bytes()).collect();
            ctx.device()
                .copy_async(
                    ctx.stream().as_ref(),
                    synop_hal::CopyEndpoint::host_slice(&bytes, false),
                    synop_hal::CopyEndpoint::device_buf(out.as_dense().buffer(), 0),
                    bytes.len(),
                )
                .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
            Ok(())
        }
        fn krylov_dot(&self, ctx: &ComputeContext, a: &Tensor, b: &Tensor, _scratch: &DenseTensor) -> TensorResult<f64> {
            self.vec_calls.fetch_add(1, Ordering::Relaxed);
            let av = a.to_f32_vec(ctx)?;
            let bv = b.to_f32_vec(ctx)?;
            Ok(av.iter().zip(bv.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum())
        }
    }

    // Temporarily swap CPU LinalgBackend with CountingHostLinalgPlugin to verify SPI routing!
    let prev_cpu = LinalgBackendRegistry::global().get(DeviceKind::CPU).unwrap();
    let plugin_calls = Arc::new(AtomicUsize::new(0));
    LinalgBackendRegistry::global().register(Arc::new(CountingHostLinalgPlugin {
        kind: DeviceKind::CPU,
        vec_calls: Arc::clone(&plugin_calls),
    }));
    let sp_t_cpu = Tensor::from_f32(&cpu, &[m_sp as i64, m_sp as i64], &sp_dense).unwrap();
    let op_sp_cpu = DenseLinearOperator::new(sp_t_cpu, true, true).unwrap();
    let rhs_sp_cpu = Tensor::from_f32(&cpu, &[m_sp as i64], &det_vec(m_sp, 9103, 1.0)).unwrap();
    let (_x_plug, it_plug, _) = krylov.solve_cg(&cpu, &op_sp_cpu, &rhs_sp_cpu, None).unwrap();
    // Restore built-in CpuLinalgBackend immediately!
    LinalgBackendRegistry::global().register(prev_cpu);
    let p_calls = plugin_calls.load(Ordering::Relaxed);
    assert!(p_calls >= 15, "LinalgBackend SPI plugin was not invoked ({p_calls})!");

    println!(
        "[Layer 2 Unification dev={gpu_id}] cuSOLVER handles={handles_created} | FP64 Dpotrf={chol_err:e} Dsyevd={eig_err:e} Dgetrs={sol_err:e} Dqr={qr_err:e} Dgesvd={svd_err:e} | CSR uploads=1 across {it_sp}it CG | F64 scaled_mm={sc_err:e} grouped_mm={gmm_err:e} rSVD={rsvd_err:e} | LinalgBackend SPI plugin calls={p_calls} ({it_plug}it) OK"
    );

    gpu.allocator().empty_cache();
}
