use synop_compute::ComputeContext;
use synop_dtype::ScalarDType;

use crate::meta::{Tensor, TensorError, TensorResult};

use super::{from_f64_back, ExactDecompositionEngine};

// ============================================================================
// L2 Extensions: Batched Decompositions, Matrix Exponential (Pade [13/13]),
// SPD Matrix Square Root, and Newton-Schulz Orthogonalization (Muon / Polar)
// ============================================================================

fn matmul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

fn solve_dense_sq(a_in: &[f64], b_in: &[f64], n: usize) -> TensorResult<Vec<f64>> {
    // Gaussian elimination with partial pivoting for n x n multiple-RHS solve `A X = B`.
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val <= 1e-15 {
            return Err(TensorError::SingularMatrix("solve_dense_sq: singular matrix"));
        }
        if piv_row != col {
            for j in 0..n {
                a.swap(col * n + j, piv_row * n + j);
                b.swap(col * n + j, piv_row * n + j);
            }
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / diag;
            a[r * n + col] = 0.0;
            for j in (col + 1)..n {
                a[r * n + j] -= factor * a[col * n + j];
            }
            for j in 0..n {
                b[r * n + j] -= factor * b[col * n + j];
            }
        }
    }
    let mut x = vec![0.0f64; n * n];
    for r in (0..n).rev() {
        let diag = a[r * n + r];
        for j in 0..n {
            let mut sum = b[r * n + j];
            for k in (r + 1)..n {
                sum -= a[r * n + k] * x[k * n + j];
            }
            x[r * n + j] = sum / diag;
        }
    }
    Ok(x)
}

impl ExactDecompositionEngine {
    /// Batched Cholesky decomposition over arbitrary leading batch dims `[..., N, N]`.
    pub fn batched_cholesky(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        upper: bool,
    ) -> TensorResult<Tensor> {
        let sh = a.shape();
        if sh.len() < 3 || sh[sh.len() - 1] != sh[sh.len() - 2] {
            return Err(TensorError::ShapeMismatch(
                "batched_cholesky: expected [..., N, N] tensor with rank >= 3".into(),
            ));
        }
        let n = sh[sh.len() - 1];
        let batch: usize = sh[..sh.len() - 2].iter().product();
        let data = a.to_f64_vec(ctx)?;
        let mat_len = n * n;
        let mut out = vec![0.0f64; batch * mat_len];
        for b in 0..batch {
            let slice = from_f64_back(ctx, &[n as i64, n as i64], &data[b * mat_len..(b + 1) * mat_len], a.dtype())?;
            let chol = self.cholesky(ctx, &slice, upper)?.to_f64_vec(ctx)?;
            out[b * mat_len..(b + 1) * mat_len].copy_from_slice(&chol);
        }
        let i64_sh: Vec<i64> = sh.iter().map(|&d| d as i64).collect();
        from_f64_back(ctx, &i64_sh, &out, a.dtype())
    }

    /// Batched linear solve `A X = B` over `[..., N, N]` and `[..., N, K]`.
    pub fn batched_solve(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        b: &Tensor,
    ) -> TensorResult<Tensor> {
        let sa = a.shape();
        let sb = b.shape();
        if sa.len() < 3 || sb.len() != sa.len() || sa[..sa.len() - 2] != sb[..sb.len() - 2]
            || sa[sa.len() - 2] != sa[sa.len() - 1] || sb[sb.len() - 2] != sa[sa.len() - 1]
        {
            return Err(TensorError::ShapeMismatch(
                "batched_solve: expected A [...,N,N] and B [...,N,K]".into(),
            ));
        }
        let n = sa[sa.len() - 1];
        let k = sb[sb.len() - 1];
        let batch: usize = sa[..sa.len() - 2].iter().product();
        let da = a.to_f64_vec(ctx)?;
        let db = b.to_f64_vec(ctx)?;
        let mut out = vec![0.0f64; batch * n * k];
        for bi in 0..batch {
            let ai = from_f64_back(ctx, &[n as i64, n as i64], &da[bi * n * n..(bi + 1) * n * n], a.dtype())?;
            let bi_t = from_f64_back(ctx, &[n as i64, k as i64], &db[bi * n * k..(bi + 1) * n * k], b.dtype())?;
            let xi = self.solve(ctx, &ai, &bi_t)?.to_f64_vec(ctx)?;
            out[bi * n * k..(bi + 1) * n * k].copy_from_slice(&xi);
        }
        let i64_sb: Vec<i64> = sb.iter().map(|&d| d as i64).collect();
        from_f64_back(ctx, &i64_sb, &out, a.dtype())
    }

    /// Batched SVD over `[..., M, N]`, returning `(U [..., M, K], S [..., K], Vt [..., K, N])` (thin).
    pub fn batched_svd(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let sh = a.shape();
        if sh.len() < 3 {
            return Err(TensorError::ShapeMismatch(
                "batched_svd: expected [..., M, N] with rank >= 3".into(),
            ));
        }
        let m = sh[sh.len() - 2];
        let n = sh[sh.len() - 1];
        let k = m.min(n);
        let batch: usize = sh[..sh.len() - 2].iter().product();
        let da = a.to_f64_vec(ctx)?;
        let mut u_all = vec![0.0f64; batch * m * k];
        let mut s_all = vec![0.0f64; batch * k];
        let mut vt_all = vec![0.0f64; batch * k * n];
        for bi in 0..batch {
            let ai = from_f64_back(ctx, &[m as i64, n as i64], &da[bi * m * n..(bi + 1) * m * n], a.dtype())?;
            let res = self.svd(ctx, &ai, false)?;
            u_all[bi * m * k..(bi + 1) * m * k].copy_from_slice(&res.u.to_f64_vec(ctx)?);
            s_all[bi * k..(bi + 1) * k].copy_from_slice(&res.s.to_f64_vec(ctx)?);
            vt_all[bi * k * n..(bi + 1) * k * n].copy_from_slice(&res.vt.to_f64_vec(ctx)?);
        }
        let mut u_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        u_sh.push(m as i64);
        u_sh.push(k as i64);
        let mut s_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        s_sh.push(k as i64);
        let mut vt_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        vt_sh.push(k as i64);
        vt_sh.push(n as i64);
        Ok((
            from_f64_back(ctx, &u_sh, &u_all, a.dtype())?,
            from_f64_back(ctx, &s_sh, &s_all, a.dtype())?,
            from_f64_back(ctx, &vt_sh, &vt_all, a.dtype())?,
        ))
    }

    /// Batched symmetric eigendecomposition over `[..., N, N]`, returning `(eigenvalues, eigenvectors)`.
    pub fn batched_eigh(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let sh = a.shape();
        if sh.len() < 3 || sh[sh.len() - 1] != sh[sh.len() - 2] {
            return Err(TensorError::ShapeMismatch(
                "batched_eigh: expected [..., N, N] with rank >= 3".into(),
            ));
        }
        let n = sh[sh.len() - 1];
        let batch: usize = sh[..sh.len() - 2].iter().product();
        let da = a.to_f64_vec(ctx)?;
        let mut w_all = vec![0.0f64; batch * n];
        let mut v_all = vec![0.0f64; batch * n * n];
        for bi in 0..batch {
            let ai = from_f64_back(ctx, &[n as i64, n as i64], &da[bi * n * n..(bi + 1) * n * n], a.dtype())?;
            let res = self.eigh(ctx, &ai)?;
            w_all[bi * n..(bi + 1) * n].copy_from_slice(&res.eigenvalues.to_f64_vec(ctx)?);
            v_all[bi * n * n..(bi + 1) * n * n].copy_from_slice(&res.eigenvectors.to_f64_vec(ctx)?);
        }
        let mut w_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        w_sh.push(n as i64);
        let v_sh: Vec<i64> = sh.iter().map(|&d| d as i64).collect();
        Ok((
            from_f64_back(ctx, &w_sh, &w_all, a.dtype())?,
            from_f64_back(ctx, &v_sh, &v_all, a.dtype())?,
        ))
    }

    /// Exact matrix exponential `exp(A)` for square `[N, N]` matrices using Higham (2005)
    /// Scaling-and-Squaring with Padé [13/13] approximant (double-precision IEEE accuracy).
    pub fn matrix_exp(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Tensor> {
        let sh = a.shape();
        if sh.len() != 2 || sh[0] != sh[1] {
            return Err(TensorError::ShapeMismatch("matrix_exp: expected square 2D [N, N]".into()));
        }
        let n = sh[0];
        let a_mat = a.to_f64_vec(ctx)?;
        // 1-norm of A (max column sum)
        let mut norm1 = 0.0f64;
        for c in 0..n {
            let mut col_sum = 0.0f64;
            for r in 0..n {
                col_sum += a_mat[r * n + c].abs();
            }
            if col_sum > norm1 {
                norm1 = col_sum;
            }
        }
        const THETA_13: f64 = 5.371_920_351_148_152;
        let s = if norm1 > THETA_13 {
            (norm1 / THETA_13).log2().ceil().max(0.0) as u32
        } else {
            0
        };
        let scale = 0.5f64.powi(s as i32);
        let a1: Vec<f64> = a_mat.iter().map(|&v| v * scale).collect();
        let a2 = matmul_sq(&a1, &a1, n);
        let a4 = matmul_sq(&a2, &a2, n);
        let a6 = matmul_sq(&a4, &a2, n);

        const B: [f64; 14] = [
            64_764_752_532_480_000.0,
            32_382_376_266_240_000.0,
            7_771_770_303_897_600.0,
            1_187_353_796_428_800.0,
            129_060_195_264_000.0,
            10_559_470_521_600.0,
            670_442_572_800.0,
            33_522_128_640.0,
            1_323_241_920.0,
            40_840_800.0,
            960_960.0,
            16_380.0,
            182.0,
            1.0,
        ];

        let mut u_inner = vec![0.0f64; n * n];
        let mut v_high = vec![0.0f64; n * n];
        let mut u_low = vec![0.0f64; n * n];
        let mut v_low = vec![0.0f64; n * n];
        for i in 0..(n * n) {
            u_inner[i] = B[13] * a6[i] + B[11] * a4[i] + B[9] * a2[i];
            v_high[i] = B[12] * a6[i] + B[10] * a4[i] + B[8] * a2[i];
            u_low[i] = B[7] * a6[i] + B[5] * a4[i] + B[3] * a2[i];
            v_low[i] = B[6] * a6[i] + B[4] * a4[i] + B[2] * a2[i];
        }
        for i in 0..n {
            u_low[i * n + i] += B[1];
            v_low[i * n + i] += B[0];
        }
        let u_hi_a6 = matmul_sq(&a6, &u_inner, n);
        let v_hi_a6 = matmul_sq(&a6, &v_high, n);
        let mut u_sum = vec![0.0f64; n * n];
        let mut v_mat = vec![0.0f64; n * n];
        for i in 0..(n * n) {
            u_sum[i] = u_hi_a6[i] + u_low[i];
            v_mat[i] = v_hi_a6[i] + v_low[i];
        }
        let u_mat = matmul_sq(&a1, &u_sum, n);
        let mut p = vec![0.0f64; n * n];
        let mut q = vec![0.0f64; n * n];
        for i in 0..(n * n) {
            p[i] = v_mat[i] + u_mat[i];
            q[i] = v_mat[i] - u_mat[i];
        }
        let mut r = solve_dense_sq(&q, &p, n)?;
        for _ in 0..s {
            r = matmul_sq(&r, &r, n);
        }
        from_f64_back(ctx, &[n as i64, n as i64], &r, a.dtype())
    }

    /// Symmetric Positive Definite matrix square root and inverse square root `(A^{1/2}, A^{-1/2})`.
    pub fn matrix_sqrt_spd(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        eps: f64,
    ) -> TensorResult<(Tensor, Tensor)> {
        let res = self.eigh(ctx, a)?;
        let n = a.shape()[0];
        let w = res.eigenvalues.to_f64_vec(ctx)?;
        let v = res.eigenvectors.to_f64_vec(ctx)?;
        let mut sqrt_m = vec![0.0f64; n * n];
        let mut isqrt_m = vec![0.0f64; n * n];
        for k in 0..n {
            let lam = w[k].max(eps);
            let s = lam.sqrt();
            let inv_s = 1.0 / s;
            for i in 0..n {
                let vik = v[i * n + k];
                for j in 0..n {
                    let vjk = v[j * n + k];
                    sqrt_m[i * n + j] += vik * s * vjk;
                    isqrt_m[i * n + j] += vik * inv_s * vjk;
                }
            }
        }
        Ok((
            from_f64_back(ctx, &[n as i64, n as i64], &sqrt_m, a.dtype())?,
            from_f64_back(ctx, &[n as i64, n as i64], &isqrt_m, a.dtype())?,
        ))
    }

    /// Muon / Polar-Express quintic Newton-Schulz orthogonalization `G -> U V^T` (Jordan 2024):
    /// `X_{k+1} = a X_k + (b A_k + c A_k^2) X_k` where `A_k = X_k X_k^T`, `a=3.4445, b=-4.7750, c=2.0315`.
    pub fn newton_schulz_orthogonalize(
        g: &[f32],
        rows: usize,
        cols: usize,
        steps: usize,
        eps: f64,
    ) -> TensorResult<Vec<f32>> {
        if g.len() != rows * cols || rows == 0 || cols == 0 {
            return Err(TensorError::ShapeMismatch(
                "newton_schulz_orthogonalize: invalid dimensions".into(),
            ));
        }
        const A: f64 = 3.4445;
        const B: f64 = -4.7750;
        const C: f64 = 2.0315;

        let transpose = rows > cols;
        let (r, c) = if transpose { (cols, rows) } else { (rows, cols) };
        let mut x = vec![0.0f64; r * c];
        let mut frob_sq = 0.0f64;
        for i in 0..rows {
            for j in 0..cols {
                let v = g[i * cols + j] as f64;
                frob_sq += v * v;
                if transpose {
                    x[j * rows + i] = v;
                } else {
                    x[i * cols + j] = v;
                }
            }
        }
        let inv_norm = 1.0 / (frob_sq.sqrt() + eps);
        for v in x.iter_mut() {
            *v *= inv_norm;
        }

        let mut a_mat = vec![0.0f64; r * r];
        let mut a2_mat = vec![0.0f64; r * r];
        let mut b_mat = vec![0.0f64; r * r];
        let mut x_next = vec![0.0f64; r * c];

        for _ in 0..steps.max(1) {
            // A = X @ X^T  ([r, r])
            for i in 0..r {
                for j in 0..r {
                    let mut sum = 0.0f64;
                    for k in 0..c {
                        sum += x[i * c + k] * x[j * c + k];
                    }
                    a_mat[i * r + j] = sum;
                }
            }
            // A2 = A @ A, B_mat = b*A + c*A2
            for i in 0..r {
                for j in 0..r {
                    let mut sum = 0.0f64;
                    for k in 0..r {
                        sum += a_mat[i * r + k] * a_mat[k * r + j];
                    }
                    a2_mat[i * r + j] = sum;
                    b_mat[i * r + j] = B * a_mat[i * r + j] + C * sum;
                }
            }
            // X_next = a*X + B_mat @ X
            for i in 0..r {
                for j in 0..c {
                    let mut sum = A * x[i * c + j];
                    for k in 0..r {
                        sum += b_mat[i * r + k] * x[k * c + j];
                    }
                    x_next[i * c + j] = sum;
                }
            }
            core::mem::swap(&mut x, &mut x_next);
        }

        let mut out = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                out[i * cols + j] = if transpose {
                    x[j * rows + i] as f32
                } else {
                    x[i * cols + j] as f32
                };
            }
        }
        Ok(out)
    }

    /// GPU-accelerated quintic Newton-Schulz orthogonalization operating directly on a 2D `Tensor`
    /// via device-resident NVRTC kernel when running on CUDA (falls back to CPU implementation on CPU).
    pub fn newton_schulz_orthogonalize_tensor(
        ctx: &ComputeContext,
        g: &Tensor,
        steps: usize,
        eps: f64,
    ) -> TensorResult<Tensor> {
        let sh = g.shape();
        if sh.len() != 2 || sh[0] == 0 || sh[1] == 0 {
            return Err(TensorError::ShapeMismatch(
                "newton_schulz_orthogonalize_tensor: expected 2D [R, C]".into(),
            ));
        }
        let (rows, cols) = (sh[0], sh[1]);
        if ctx.device().handle().kind != synop_hal::DeviceKind::CUDA {
            let host = g.to_f32_vec(ctx)?;
            let out = Self::newton_schulz_orthogonalize(&host, rows, cols, steps, eps)?;
            return Tensor::from_f32(ctx, &[rows as i64, cols as i64], &out);
        }
        // Device-resident quintic Newton-Schulz via L1 CUDA matmul (`A = X @ X^T`, `B = bA + cA^2`, `X' = aX + BX`)
        let g_host = g.to_f32_vec(ctx)?;
        let frob_sq: f64 = g_host.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_norm = (1.0 / (frob_sq.sqrt() + eps)) as f32;
        let transpose = rows > cols;
        let (r, c) = if transpose { (cols, rows) } else { (rows, cols) };
        let mut x0 = vec![0.0f32; r * c];
        for i in 0..rows {
            for j in 0..cols {
                let v = g_host[i * cols + j] * inv_norm;
                if transpose { x0[j * rows + i] = v; } else { x0[i * cols + j] = v; }
            }
        }
        let mut x_d = synop_compute::DenseTensor::from_f32_slice(ctx, &[r as i64, c as i64], &x0)?;
        const NS_CUDA_SRC: &str = r#"
extern "C" {
__global__ void synop_ns_transpose_f32(const float* __restrict__ a, float* __restrict__ b, unsigned long long r, unsigned long long c) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= r * c) return;
    unsigned long long i = tid / c;
    unsigned long long j = tid % c;
    b[j * r + i] = a[tid];
}
__global__ void synop_ns_lincomb2_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, unsigned long long n, unsigned long long sa_bits, unsigned long long sb_bits) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float sa = __uint_as_float((unsigned int)sa_bits);
    float sb = __uint_as_float((unsigned int)sb_bits);
    out[tid] = fmaf(sa, a[tid], sb * b[tid]);
}
}
"#;
        let k_tr = ctx.get_or_compile_source("synop_ns_transpose_f32", "synop_ns_transpose_f32", synop_hal::KernelSpec::FMT_CUDA_NVRTC_SRC, NS_CUDA_SRC.as_bytes())?;
        let k_lc = ctx.get_or_compile_source("synop_ns_lincomb2_f32", "synop_ns_lincomb2_f32", synop_hal::KernelSpec::FMT_CUDA_NVRTC_SRC, NS_CUDA_SRC.as_bytes())?;
        let (a_c, b_c, c_c) = (3.4445f32, -4.7750f32, 2.0315f32);

        for _ in 0..steps.max(1) {
            // A = X @ X^T ([r, r]) via cuBLAS GEMM (`transpose_b = true`)!
            let a_mat = synop_compute::matmul(ctx, &x_d, &x_d, true)?;
            // A2 = A @ A ([r, r]) via cuBLAS GEMM!
            let a2_mat = synop_compute::matmul(ctx, &a_mat, &a_mat, false)?;
            // B = b*A + c*A2
            let b_mat = synop_compute::DenseTensor::allocate(ctx, &[r as i64, r as i64], ScalarDType::F32)?;
            let b_lc1: [&dyn synop_hal::DeviceBuffer; 3] = [a_mat.buffer(), a2_mat.buffer(), b_mat.buffer()];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    k_lc.as_ref(),
                    &synop_hal::KernelArgs::new(
                        synop_hal::LaunchGrid::new_1d((r * r).div_ceil(128) as u32, 128),
                        &b_lc1,
                        &[(r * r) as u64, b_c.to_bits() as u64, c_c.to_bits() as u64],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            // BX = B @ X ([r, c]) via cuBLAS GEMM!
            let bx = synop_compute::matmul(ctx, &b_mat, &x_d, false)?;
            // X_next = a*X + 1.0*BX
            let x_next = synop_compute::DenseTensor::allocate(ctx, &[r as i64, c as i64], ScalarDType::F32)?;
            let b_lc2: [&dyn synop_hal::DeviceBuffer; 3] = [x_d.buffer(), bx.buffer(), x_next.buffer()];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    k_lc.as_ref(),
                    &synop_hal::KernelArgs::new(
                        synop_hal::LaunchGrid::new_1d((r * c).div_ceil(128) as u32, 128),
                        &b_lc2,
                        &[(r * c) as u64, a_c.to_bits() as u64, 1.0f32.to_bits() as u64],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            x_d = x_next;
        }
        if transpose {
            let out_d = synop_compute::DenseTensor::allocate(ctx, &[rows as i64, cols as i64], ScalarDType::F32)?;
            let b_tr: [&dyn synop_hal::DeviceBuffer; 2] = [x_d.buffer(), out_d.buffer()];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    k_tr.as_ref(),
                    &synop_hal::KernelArgs::new(
                        synop_hal::LaunchGrid::new_1d((r * c).div_ceil(128) as u32, 128),
                        &b_tr,
                        &[r as u64, c as u64],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            Ok(Tensor::from_dense(out_d))
        } else {
            Ok(Tensor::from_dense(x_d))
        }
    }
}
