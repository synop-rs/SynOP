//! High-throughput GEMM-backed CUDA backward kernels for `Conv3d` and `ConvTranspose2d`.
//!
//! Replaces O(N*C*K*S) scalar nested loops with coalesced 32-bit `im2col` / gather `col2im`
//! (zero `atomicAdd`) + `matmul_ex` (cuBLAS / Tensor Core TF32).

use synop_dtype::ScalarDType;
use synop_hal::{KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::universal_cuda::cuda_bias_bwd_f32;
use crate::ops::matmul_ex;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CONV_BWD_GEMM_CUDA_SRC: &str = r#"
extern "C" {

// Permute [N, C, S] -> [C, N * S]
__global__ void synop_ncs_to_cns_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long n_u64,
    unsigned long long c_u64,
    unsigned long long s_u64
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N = (unsigned int)n_u64;
    unsigned int C = (unsigned int)c_u64;
    unsigned int S = (unsigned int)s_u64;
    unsigned int NS = N * S;
    unsigned int total = C * NS;
    if (idx >= total) return;
    unsigned int ns = idx % NS;
    unsigned int c = idx / NS;
    unsigned int n = ns / S;
    unsigned int s = ns % S;
    dst[idx] = src[(n * C + c) * S + s];
}

// Permute [C, N * S] -> [N, C, S] with optional per-channel bias
__global__ void synop_cns_to_ncs_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    unsigned long long n_u64,
    unsigned long long c_u64,
    unsigned long long s_u64,
    unsigned long long has_bias_u64
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N = (unsigned int)n_u64;
    unsigned int C = (unsigned int)c_u64;
    unsigned int S = (unsigned int)s_u64;
    unsigned int NS = N * S;
    unsigned int total = N * C * S;
    if (idx >= total) return;
    unsigned int s = idx % S;
    unsigned int tmp = idx / S;
    unsigned int c = tmp % C;
    unsigned int n = tmp / C;
    float v = src[c * NS + n * S + s];
    if (has_bias_u64) v += bias[c];
    dst[idx] = v;
}

// 2D gather col2im for ConvTranspose2d forward (ZERO atomicAdd) with optional per-channel bias
__global__ void synop_col2im_2d_convt_fwd_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long N_u, unsigned long long Cout_u,
    unsigned long long Hi_u, unsigned long long Wi_u,
    unsigned long long Kh_u, unsigned long long Kw_u,
    unsigned long long Ho_u, unsigned long long Wo_u,
    unsigned long long Sh_u, unsigned long long Sw_u,
    unsigned long long Ph_u, unsigned long long Pw_u,
    unsigned long long has_bias_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N = (unsigned int)N_u, Cout = (unsigned int)Cout_u;
    unsigned int Hi = (unsigned int)Hi_u, Wi = (unsigned int)Wi_u;
    unsigned int Kh = (unsigned int)Kh_u, Kw = (unsigned int)Kw_u;
    unsigned int Ho = (unsigned int)Ho_u, Wo = (unsigned int)Wo_u;
    int Sh = (int)Sh_u, Sw = (int)Sw_u, Ph = (int)Ph_u, Pw = (int)Pw_u;

    unsigned int total = N * Cout * Ho * Wo;
    if (idx >= total) return;
    unsigned int ow = idx % Wo; unsigned int t = idx / Wo;
    unsigned int oh = t % Ho; t /= Ho;
    unsigned int oc = t % Cout;
    unsigned int n = t / Cout;

    unsigned int S_in = Hi * Wi;
    unsigned int NS = N * S_in;
    unsigned int n_off = n * S_in;
    unsigned int oc_base = oc * Kh * Kw;
    int oh_p = (int)oh + Ph;
    int ow_p = (int)ow + Pw;

    float acc = has_bias_u ? bias[oc] : 0.0f;
    for (unsigned int kh = 0; kh < Kh; ++kh) {
        int nh = oh_p - (int)kh;
        if (nh < 0 || (nh % Sh) != 0) continue;
        unsigned int ih = (unsigned int)(nh / Sh);
        if (ih >= Hi) continue;
        unsigned int k_h = oc_base + kh * Kw;
        unsigned int s_h = n_off + ih * Wi;
        for (unsigned int kw = 0; kw < Kw; ++kw) {
            int nw = ow_p - (int)kw;
            if (nw < 0 || (nw % Sw) != 0) continue;
            unsigned int iw = (unsigned int)(nw / Sw);
            if (iw >= Wi) continue;
            acc += col[(k_h + kw) * NS + (s_h + iw)];
        }
    }
    out[idx] = acc;
}

// 3D im2col: x[N, Cin, D, H, W] -> col[Cin * Kd * Kh * Kw, N * Od * Oh * Ow]
__global__ void synop_im2col_3d_f32(
    const float* __restrict__ x,
    float* __restrict__ col,
    unsigned long long N_u, unsigned long long Cin_u,
    unsigned long long D_u, unsigned long long H_u, unsigned long long W_u,
    unsigned long long Kd_u, unsigned long long Kh_u, unsigned long long Kw_u,
    unsigned long long Od_u, unsigned long long Oh_u, unsigned long long Ow_u,
    unsigned long long Sd_u, unsigned long long Sh_u, unsigned long long Sw_u,
    unsigned long long Pd_u, unsigned long long Ph_u, unsigned long long Pw_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N = (unsigned int)N_u, Cin = (unsigned int)Cin_u;
    unsigned int D = (unsigned int)D_u, H = (unsigned int)H_u, W = (unsigned int)W_u;
    unsigned int Kd = (unsigned int)Kd_u, Kh = (unsigned int)Kh_u, Kw = (unsigned int)Kw_u;
    unsigned int Od = (unsigned int)Od_u, Oh = (unsigned int)Oh_u, Ow = (unsigned int)Ow_u;
    int Sd = (int)Sd_u, Sh = (int)Sh_u, Sw = (int)Sw_u;
    int Pd = (int)Pd_u, Ph = (int)Ph_u, Pw = (int)Pw_u;

    unsigned int K = Cin * Kd * Kh * Kw;
    unsigned int S_out = Od * Oh * Ow;
    unsigned int NS = N * S_out;
    unsigned int total = K * NS;
    if (idx >= total) return;

    unsigned int ns = idx % NS;
    unsigned int k = idx / NS;

    unsigned int kw = k % Kw; unsigned int tk = k / Kw;
    unsigned int kh = tk % Kh; tk /= Kh;
    unsigned int kd = tk % Kd;
    unsigned int ic = tk / Kd;

    unsigned int n = ns / S_out;
    unsigned int s = ns % S_out;
    unsigned int ow = s % Ow; unsigned int ts = s / Ow;
    unsigned int oh = ts % Oh;
    unsigned int od = ts / Oh;

    int id = (int)od * Sd - Pd + (int)kd;
    int ih = (int)oh * Sh - Ph + (int)kh;
    int iw = (int)ow * Sw - Pw + (int)kw;

    float v = 0.0f;
    if ((unsigned int)id < D && (unsigned int)ih < H && (unsigned int)iw < W) {
        v = x[(((n * Cin + ic) * D + (unsigned int)id) * H + (unsigned int)ih) * W + (unsigned int)iw];
    }
    col[idx] = v;
}

// 3D gather col2im (ZERO atomicAdd): dcol[Cin * Kd * Kh * Kw, N * Od * Oh * Ow] -> dx[N, Cin, D, H, W]
__global__ void synop_col2im_3d_f32(
    const float* __restrict__ dcol,
    float* __restrict__ dx,
    unsigned long long N_u, unsigned long long Cin_u,
    unsigned long long D_u, unsigned long long H_u, unsigned long long W_u,
    unsigned long long Kd_u, unsigned long long Kh_u, unsigned long long Kw_u,
    unsigned long long Od_u, unsigned long long Oh_u, unsigned long long Ow_u,
    unsigned long long Sd_u, unsigned long long Sh_u, unsigned long long Sw_u,
    unsigned long long Pd_u, unsigned long long Ph_u, unsigned long long Pw_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N = (unsigned int)N_u, Cin = (unsigned int)Cin_u;
    unsigned int D = (unsigned int)D_u, H = (unsigned int)H_u, W = (unsigned int)W_u;
    unsigned int Kd = (unsigned int)Kd_u, Kh = (unsigned int)Kh_u, Kw = (unsigned int)Kw_u;
    unsigned int Od = (unsigned int)Od_u, Oh = (unsigned int)Oh_u, Ow = (unsigned int)Ow_u;
    int Sd = (int)Sd_u, Sh = (int)Sh_u, Sw = (int)Sw_u;
    int Pd = (int)Pd_u, Ph = (int)Ph_u, Pw = (int)Pw_u;

    unsigned int total = N * Cin * D * H * W;
    if (idx >= total) return;

    unsigned int iw = idx % W; unsigned int t = idx / W;
    unsigned int ih = t % H; t /= H;
    unsigned int id = t % D; t /= D;
    unsigned int ic = t % Cin;
    unsigned int n = t / Cin;

    unsigned int S_out = Od * Oh * Ow;
    unsigned int NS = N * S_out;
    unsigned int n_off = n * S_out;
    unsigned int ic_base = ic * Kd * Kh * Kw;

    int id_p = (int)id + Pd;
    int ih_p = (int)ih + Ph;
    int iw_p = (int)iw + Pw;

    float acc = 0.0f;
    for (unsigned int kd = 0; kd < Kd; ++kd) {
        int nd = id_p - (int)kd;
        if (nd < 0 || (nd % Sd) != 0) continue;
        unsigned int od = (unsigned int)(nd / Sd);
        if (od >= Od) continue;
        for (unsigned int kh = 0; kh < Kh; ++kh) {
            int nh = ih_p - (int)kh;
            if (nh < 0 || (nh % Sh) != 0) continue;
            unsigned int oh = (unsigned int)(nh / Sh);
            if (oh >= Oh) continue;
            unsigned int k_dh = ic_base + (kd * Kh + kh) * Kw;
            unsigned int s_dh = n_off + (od * Oh + oh) * Ow;
            for (unsigned int kw = 0; kw < Kw; ++kw) {
                int nw = iw_p - (int)kw;
                if (nw < 0 || (nw % Sw) != 0) continue;
                unsigned int ow = (unsigned int)(nw / Sw);
                if (ow >= Ow) continue;
                acc += dcol[(k_dh + kw) * NS + (s_dh + ow)];
            }
        }
    }
    dx[idx] = acc;
}

// 2D im2col for ConvTranspose2d backward:
// dy[N, Cout, Ho, Wo] -> dy_col[Cout * Kh * Kw, N * Hi * Wi]
// where dy_col[(oc*Kh*Kw + kh*Kw + kw), n*Hi*Wi + ih*Wi + iw] = dy[n, oc, ih*Sh - Ph + kh, iw*Sw - Pw + kw]
__global__ void synop_im2col_2d_convt_bwd_f32(
    const float* __restrict__ dy,
    float* __restrict__ dy_col,
    unsigned long long N_u, unsigned long long Cout_u,
    unsigned long long Hi_u, unsigned long long Wi_u,
    unsigned long long Kh_u, unsigned long long Kw_u,
    unsigned long long Ho_u, unsigned long long Wo_u,
    unsigned long long Sh_u, unsigned long long Sw_u,
    unsigned long long Ph_u, unsigned long long Pw_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N = (unsigned int)N_u, Cout = (unsigned int)Cout_u;
    unsigned int Hi = (unsigned int)Hi_u, Wi = (unsigned int)Wi_u;
    unsigned int Kh = (unsigned int)Kh_u, Kw = (unsigned int)Kw_u;
    unsigned int Ho = (unsigned int)Ho_u, Wo = (unsigned int)Wo_u;
    int Sh = (int)Sh_u, Sw = (int)Sw_u;
    int Ph = (int)Ph_u, Pw = (int)Pw_u;

    unsigned int K = Cout * Kh * Kw;
    unsigned int S_in = Hi * Wi;
    unsigned int NS = N * S_in;
    unsigned int total = K * NS;
    if (idx >= total) return;

    unsigned int ns = idx % NS;
    unsigned int k = idx / NS;

    unsigned int kw = k % Kw; unsigned int tk = k / Kw;
    unsigned int kh = tk % Kh;
    unsigned int oc = tk / Kh;

    unsigned int n = ns / S_in;
    unsigned int s = ns % S_in;
    unsigned int iw = s % Wi;
    unsigned int ih = s / Wi;

    int oh = (int)ih * Sh - Ph + (int)kh;
    int ow = (int)iw * Sw - Pw + (int)kw;

    float v = 0.0f;
    if ((unsigned int)oh < Ho && (unsigned int)ow < Wo) {
        v = dy[((n * Cout + oc) * Ho + (unsigned int)oh) * Wo + (unsigned int)ow];
    }
    dy_col[idx] = v;
}

}
"#;

fn compile_bwd_fn(ctx: &ComputeContext, name: &'static str) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(name, name, KernelSpec::FMT_CUDA_NVRTC_SRC, CONV_BWD_GEMM_CUDA_SRC.as_bytes())
}

/// Clean cuBLASLt GEMM-backed `Conv3d` forward (replaces 1,850-line hand-rolled PTX).
#[allow(clippy::too_many_arguments)]
pub fn cuda_conv3d_fwd_fast(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    padding: [usize; 3],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, c_in, d, h, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (c_out, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
    let (od_sz, oh_sz, ow_sz) = (od[2], od[3], od[4]);
    let k_col = c_in * kd * kh * kw;
    let s_out = od_sz * oh_sz * ow_sz;
    let ns = n * s_out;

    let col = DenseTensor::allocate(ctx, &[k_col as i64, ns as i64], ScalarDType::F32)?;
    let k_im2col = compile_bwd_fn(ctx, "synop_im2col_3d_f32")?;
    let im2col_scalars = [
        n as u64, c_in as u64, d as u64, h as u64, w_in as u64,
        kd as u64, kh as u64, kw as u64,
        od_sz as u64, oh_sz as u64, ow_sz as u64,
        stride[0] as u64, stride[1] as u64, stride[2] as u64,
        padding[0] as u64, padding[1] as u64, padding[2] as u64,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_im2col.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((k_col * ns).div_ceil(256) as u32, 256),
            &[x.buffer(), col.buffer()],
            &im2col_scalars,
        ),
        &ctx.exec_ctx(),
    )?;

    let w_mat = w.reshape(&[c_out as i64, k_col as i64])?;
    let y_cns = matmul_ex(ctx, &w_mat, &col, false, false)?;

    let k_unperm = compile_bwd_fn(ctx, "synop_cns_to_ncs_f32")?;
    let bias_buf = bias.map_or(out.buffer(), |b| b.buffer());
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_unperm.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &[y_cns.buffer(), bias_buf, out.buffer()],
            &[n as u64, c_out as u64, s_out as u64, u64::from(bias.is_some())],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

/// Clean cuBLASLt GEMM-backed `ConvTranspose2d` forward (replaces hand-rolled PTX).
#[allow(clippy::too_many_arguments)]
pub fn cuda_conv_transpose2d_fwd_fast(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, c_in, hi, wi) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[1], wd[2], wd[3]);
    let (ho, wo) = (od[2], od[3]);
    let k_col = c_out * kh * kw;
    let s_in = hi * wi;
    let ns = n * s_in;

    let x_cns = DenseTensor::allocate(ctx, &[c_in as i64, ns as i64], ScalarDType::F32)?;
    let k_perm = compile_bwd_fn(ctx, "synop_ncs_to_cns_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_perm.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((c_in * ns).div_ceil(256) as u32, 256),
            &[x.buffer(), x_cns.buffer()],
            &[n as u64, c_in as u64, s_in as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    let w_mat = w.reshape(&[c_in as i64, k_col as i64])?;
    let col = matmul_ex(ctx, &w_mat, &x_cns, true, false)?;

    let k_col2im = compile_bwd_fn(ctx, "synop_col2im_2d_convt_fwd_f32")?;
    let bias_buf = bias.map_or(out.buffer(), |b| b.buffer());
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_col2im.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &[col.buffer(), bias_buf, out.buffer()],
            &[
                n as u64, c_out as u64, hi as u64, wi as u64,
                kh as u64, kw as u64, ho as u64, wo as u64,
                stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
                u64::from(bias.is_some()),
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

/// High-speed cuBLAS GEMM-backed `Conv3d` backward (`dx`, `dw`, optional `dbias`).
#[allow(clippy::too_many_arguments)]
pub fn cuda_conv3d_bwd_fast(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 3],
    padding: [usize; 3],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n, c_in, d, h, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (c_out, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
    let (od_sz, oh_sz, ow_sz) = (od[2], od[3], od[4]);
    let k_col = c_in * kd * kh * kw;
    let s_out = od_sz * oh_sz * ow_sz;
    let ns = n * s_out;

    // 1. Permute dy: [N, Cout, S_out] -> dy_cns: [Cout, N * S_out]
    let dy_cns = DenseTensor::allocate(ctx, &[c_out as i64, ns as i64], ScalarDType::F32)?;
    let k_perm = compile_bwd_fn(ctx, "synop_ncs_to_cns_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_perm.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((c_out * ns).div_ceil(256) as u32, 256),
            &[dy.buffer(), dy_cns.buffer()],
            &[n as u64, c_out as u64, s_out as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    // 2. im2col_3d: x -> col[K_col, N * S_out]
    let col = DenseTensor::allocate(ctx, &[k_col as i64, ns as i64], ScalarDType::F32)?;
    let k_im2col = compile_bwd_fn(ctx, "synop_im2col_3d_f32")?;
    let im2col_scalars = [
        n as u64, c_in as u64, d as u64, h as u64, w_in as u64,
        kd as u64, kh as u64, kw as u64,
        od_sz as u64, oh_sz as u64, ow_sz as u64,
        stride[0] as u64, stride[1] as u64, stride[2] as u64,
        padding[0] as u64, padding[1] as u64, padding[2] as u64,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_im2col.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((k_col * ns).div_ceil(256) as u32, 256),
            &[x.buffer(), col.buffer()],
            &im2col_scalars,
        ),
        &ctx.exec_ctx(),
    )?;

    // 3. dw = dy_cns @ col^T ([Cout, NS] @ [NS, K_col] -> [Cout, K_col]) — zero-copy reshape into dw
    let dw_2d = matmul_ex(ctx, &dy_cns, &col, false, true)?;
    *dw = dw_2d.reshape(&[c_out as i64, c_in as i64, kd as i64, kh as i64, kw as i64])?;

    // 4. dcol = w_mat^T @ dy_cns ([K_col, Cout] @ [Cout, NS] -> [K_col, NS])
    let w_mat = w.reshape(&[c_out as i64, k_col as i64])?;
    let dcol = matmul_ex(ctx, &w_mat, &dy_cns, true, false)?;

    // 5. col2im_3d (gather, zero atomics): dcol -> dx[N, Cin, D, H, W]
    let k_col2im = compile_bwd_fn(ctx, "synop_col2im_3d_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_col2im.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256),
            &[dcol.buffer(), dx.buffer()],
            &im2col_scalars,
        ),
        &ctx.exec_ctx(),
    )?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, c_out, s_out, db)?;
    }
    Ok(())
}

/// High-speed cuBLAS GEMM-backed `ConvTranspose2d` backward (`dx`, `dw`, optional `dbias`).
#[allow(clippy::too_many_arguments)]
pub fn cuda_conv_transpose2d_bwd_fast(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n, c_in, hi, wi) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[1], wd[2], wd[3]);
    let (ho, wo) = (od[2], od[3]);
    let k_col = c_out * kh * kw;
    let s_in = hi * wi;
    let ns = n * s_in;

    // 1. im2col_2d on dy: dy[N, Cout, Ho, Wo] -> dy_col[Cout * Kh * Kw, N * Hi * Wi]
    let dy_col = DenseTensor::allocate(ctx, &[k_col as i64, ns as i64], ScalarDType::F32)?;
    let k_im2col = compile_bwd_fn(ctx, "synop_im2col_2d_convt_bwd_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_im2col.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((k_col * ns).div_ceil(256) as u32, 256),
            &[dy.buffer(), dy_col.buffer()],
            &[
                n as u64, c_out as u64, hi as u64, wi as u64,
                kh as u64, kw as u64, ho as u64, wo as u64,
                stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;

    // 2. dx_cns = w_mat @ dy_col ([Cin, K_col] @ [K_col, NS] -> [Cin, NS])
    let w_mat = w.reshape(&[c_in as i64, k_col as i64])?;
    let dx_cns = matmul_ex(ctx, &w_mat, &dy_col, false, false)?;

    // Unpermute [Cin, N * S_in] -> dx[N, Cin, Hi, Wi]
    let k_unperm = compile_bwd_fn(ctx, "synop_cns_to_ncs_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_unperm.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256),
            &[dx_cns.buffer(), dx.buffer(), dx.buffer()],
            &[n as u64, c_in as u64, s_in as u64, 0u64],
        ),
        &ctx.exec_ctx(),
    )?;

    // 3. Permute x[N, Cin, Hi, Wi] -> x_cns[Cin, NS], then dw = x_cns @ dy_col^T
    let x_cns = DenseTensor::allocate(ctx, &[c_in as i64, ns as i64], ScalarDType::F32)?;
    let k_perm = compile_bwd_fn(ctx, "synop_ncs_to_cns_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_perm.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((c_in * ns).div_ceil(256) as u32, 256),
            &[x.buffer(), x_cns.buffer()],
            &[n as u64, c_in as u64, s_in as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    let dw_2d = matmul_ex(ctx, &x_cns, &dy_col, false, true)?;
    *dw = dw_2d.reshape(&[c_in as i64, c_out as i64, kh as i64, kw as i64])?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, c_out, ho * wo, db)?;
    }
    Ok(())
}
