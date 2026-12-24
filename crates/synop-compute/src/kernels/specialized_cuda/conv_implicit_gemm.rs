//! Zero-Scratch TF32 Implicit-GEMM and BLAS-backed CUDA kernels for
//! `conv_transpose2d` and `conv3d` forward.

use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::ops::matmul_ex;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CONV_IMPLICIT_GEMM_CUDA_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ void conv_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// 1. Zero-Scratch TF32 Implicit-GEMM ConvTranspose2d (phase-grouped, 0 B col buffer, fused bias)
__global__ void synop_conv_transpose2d_implicit_tf32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n_u, unsigned long long ci_u, unsigned long long co_u,
    unsigned long long hi_u, unsigned long long wi_u,
    unsigned long long ho_u, unsigned long long wo_u,
    unsigned long long kh_u, unsigned long long kw_u,
    unsigned long long sh_u, unsigned long long sw_u,
    unsigned long long ph_u, unsigned long long pw_u,
    unsigned long long has_bias
) {
    unsigned int n = (unsigned int)n_u, ci = (unsigned int)ci_u, co = (unsigned int)co_u;
    unsigned int hi = (unsigned int)hi_u, wi = (unsigned int)wi_u;
    unsigned int ho = (unsigned int)ho_u, wo = (unsigned int)wo_u;
    unsigned int kh = (unsigned int)kh_u, kw = (unsigned int)kw_u;
    unsigned int sh = (unsigned int)sh_u, sw = (unsigned int)sw_u;
    int ph = (int)ph_u, pw = (int)pw_u;

    unsigned int phase = blockIdx.z;
    unsigned int ph_y = phase / sw;
    unsigned int ph_x = phase - ph_y * sw;

    unsigned int ho_cnt = (ho > ph_y) ? ((ho - 1U - ph_y) / sh + 1U) : 0U;
    unsigned int wo_cnt = (wo > ph_x) ? ((wo - 1U - ph_x) / sw + 1U) : 0U;
    unsigned int m_total = n * ho_cnt * wo_cnt;
    unsigned int m_base = blockIdx.x * 64U;
    unsigned int co_base = blockIdx.y * 32U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int r_start = (unsigned int)(((int)ph_y + ph) % (int)sh + (int)sh) % sh;
    unsigned int s_start = (unsigned int)(((int)ph_x + pw) % (int)sw + (int)sw) % sw;
    unsigned int nr = (kh > r_start) ? ((kh - 1U - r_start) / sh + 1U) : 0U;
    unsigned int ns = (kw > s_start) ? ((kw - 1U - s_start) / sw + 1U) : 0U;
    unsigned int n_taps = nr * ns;
    unsigned int k_total = ci * n_taps;

    __shared__ float sm_a[64 * 9];
    __shared__ float sm_b[32 * 9];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    int load_m = tid >> 3;
    int load_k = tid & 7;
    unsigned int row_bi[4], row_oh[4], row_ow[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        unsigned int m_idx = m_base + (unsigned int)(p * 16 + load_m);
        if (m_idx < m_total) {
            unsigned int t1 = m_idx / wo_cnt;
            unsigned int wx = m_idx - t1 * wo_cnt;
            unsigned int bi = t1 / ho_cnt;
            unsigned int wy = t1 - bi * ho_cnt;
            row_bi[p] = bi;
            row_oh[p] = wy * sh + ph_y;
            row_ow[p] = wx * sw + ph_x;
        } else {
            row_bi[p] = n;
            row_oh[p] = 0U;
            row_ow[p] = 0U;
        }
    }

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (unsigned int k_base = 0U; k_base < k_total; k_base += 8U) {
        unsigned int k_idx = k_base + (unsigned int)load_k;
        bool k_ok = k_idx < k_total;
        unsigned int c_in = 0U, r_tap = 0U, s_tap = 0U;
        if (k_ok) {
            c_in = k_idx / n_taps;
            unsigned int tap = k_idx - c_in * n_taps;
            unsigned int ir = tap / ns;
            unsigned int is = tap - ir * ns;
            r_tap = r_start + ir * sh;
            s_tap = s_start + is * sw;
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int mr = p * 16 + load_m;
            float val = 0.0f;
            if (k_ok && row_bi[p] < n) {
                int h_num = (int)row_oh[p] + ph - (int)r_tap;
                int w_num = (int)row_ow[p] + pw - (int)s_tap;
                if (h_num >= 0 && w_num >= 0) {
                    unsigned int ih = (unsigned int)h_num / sh;
                    unsigned int iw = (unsigned int)w_num / sw;
                    if (ih < hi && iw < wi) {
                        val = input[((row_bi[p] * ci + c_in) * hi + ih) * wi + iw];
                    }
                }
            }
            sm_a[mr * 9 + load_k] = val;
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int nr_loc = p * 16 + load_m;
            unsigned int c_out = co_base + (unsigned int)nr_loc;
            float wv = 0.0f;
            if (k_ok && c_out < co) {
                wv = weight[((c_in * co + c_out) * kh + r_tap) * kw + s_tap];
            }
            sm_b[nr_loc * 9 + load_k] = wv;
        }
        __syncthreads();

        int a_r0 = warp_id * 16 + group_id;
        int a_r1 = a_r0 + 8;
        unsigned int a0 = __float_as_uint(sm_a[a_r0 * 9 + t_in_g]);
        unsigned int a1 = __float_as_uint(sm_a[a_r1 * 9 + t_in_g]);
        unsigned int a2 = __float_as_uint(sm_a[a_r0 * 9 + t_in_g + 4]);
        unsigned int a3 = __float_as_uint(sm_a[a_r1 * 9 + t_in_g + 4]);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int b_r = nt * 8 + group_id;
            unsigned int b0 = __float_as_uint(sm_b[b_r * 9 + t_in_g]);
            unsigned int b1 = __float_as_uint(sm_b[b_r * 9 + t_in_g + 4]);
            conv_mma_m16n8k8_tf32(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
            );
        }
        __syncthreads();
    }

    unsigned int out_m0 = m_base + (unsigned int)(warp_id * 16 + group_id);
    unsigned int out_m1 = out_m0 + 8U;
    if (out_m0 < m_total) {
        unsigned int t1 = out_m0 / wo_cnt;
        unsigned int wx = out_m0 - t1 * wo_cnt;
        unsigned int bi = t1 / ho_cnt;
        unsigned int wy = t1 - bi * ho_cnt;
        unsigned int oh = wy * sh + ph_y;
        unsigned int ow = wx * sw + ph_x;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned int c0 = co_base + (unsigned int)(nt * 8 + t_in_g * 2);
            if (c0 < co) out[((bi * co + c0) * ho + oh) * wo + ow] = acc[nt][0] + (has_bias ? bias[c0] : 0.0f);
            if (c0 + 1U < co) out[((bi * co + c0 + 1U) * ho + oh) * wo + ow] = acc[nt][1] + (has_bias ? bias[c0 + 1U] : 0.0f);
        }
    }
    if (out_m1 < m_total) {
        unsigned int t1 = out_m1 / wo_cnt;
        unsigned int wx = out_m1 - t1 * wo_cnt;
        unsigned int bi = t1 / ho_cnt;
        unsigned int wy = t1 - bi * ho_cnt;
        unsigned int oh = wy * sh + ph_y;
        unsigned int ow = wx * sw + ph_x;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned int c0 = co_base + (unsigned int)(nt * 8 + t_in_g * 2);
            if (c0 < co) out[((bi * co + c0) * ho + oh) * wo + ow] = acc[nt][2] + (has_bias ? bias[c0] : 0.0f);
            if (c0 + 1U < co) out[((bi * co + c0 + 1U) * ho + oh) * wo + ow] = acc[nt][3] + (has_bias ? bias[c0 + 1U] : 0.0f);
        }
    }
}

// 2. Zero-Scratch TF32 Implicit-GEMM Conv3d (0 B im2col buffer, 0 epilogue transpose, fused bias)
__global__ void synop_conv3d_implicit_tf32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n_u, unsigned long long ci_u, unsigned long long co_u,
    unsigned long long id_u, unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long od_u, unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long kd_u, unsigned long long kh_u, unsigned long long kw_u,
    unsigned long long sd_u, unsigned long long sh_u, unsigned long long sw_u,
    unsigned long long pd_u, unsigned long long ph_u, unsigned long long pw_u,
    unsigned long long has_bias
) {
    unsigned int n = (unsigned int)n_u, ci = (unsigned int)ci_u, co = (unsigned int)co_u;
    unsigned int id = (unsigned int)id_u, ih = (unsigned int)ih_u, iw = (unsigned int)iw_u;
    unsigned int od = (unsigned int)od_u, oh = (unsigned int)oh_u, ow = (unsigned int)ow_u;
    unsigned int kd = (unsigned int)kd_u, kh = (unsigned int)kh_u, kw = (unsigned int)kw_u;
    unsigned int sd = (unsigned int)sd_u, sh = (unsigned int)sh_u, sw = (unsigned int)sw_u;
    int pd = (int)pd_u, ph = (int)ph_u, pw = (int)pw_u;

    unsigned int spatial = od * oh * ow;
    unsigned int m_total = n * spatial;
    unsigned int m_base = blockIdx.x * 64U;
    unsigned int co_base = blockIdx.y * 32U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int k_vol = kd * kh * kw;
    unsigned int k_total = ci * k_vol;

    __shared__ float sm_a[64 * 9];
    __shared__ float sm_b[32 * 9];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    int load_m = tid >> 3;
    int load_k = tid & 7;
    unsigned int row_bi[4], row_od[4], row_oh[4], row_ow[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        unsigned int m_idx = m_base + (unsigned int)(p * 16 + load_m);
        if (m_idx < m_total) {
            unsigned int t1 = m_idx / ow;
            unsigned int w_o = m_idx - t1 * ow;
            unsigned int t2 = t1 / oh;
            unsigned int h_o = t1 - t2 * oh;
            unsigned int bi = t2 / od;
            unsigned int d_o = t2 - bi * od;
            row_bi[p] = bi; row_od[p] = d_o; row_oh[p] = h_o; row_ow[p] = w_o;
        } else {
            row_bi[p] = n; row_od[p] = 0U; row_oh[p] = 0U; row_ow[p] = 0U;
        }
    }

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (unsigned int k_base = 0U; k_base < k_total; k_base += 8U) {
        unsigned int k_idx = k_base + (unsigned int)load_k;
        bool k_ok = k_idx < k_total;
        unsigned int c_in = 0U, dk = 0U, hk = 0U, wk = 0U;
        if (k_ok) {
            unsigned int tc = k_idx / kw;
            wk = k_idx - tc * kw;
            unsigned int tc2 = tc / kh;
            hk = tc - tc2 * kh;
            c_in = tc2 / kd;
            dk = tc2 - c_in * kd;
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int mr = p * 16 + load_m;
            float val = 0.0f;
            if (k_ok && row_bi[p] < n) {
                int d_i = (int)(row_od[p] * sd + dk) - pd;
                int h_i = (int)(row_oh[p] * sh + hk) - ph;
                int w_i = (int)(row_ow[p] * sw + wk) - pw;
                if ((unsigned int)d_i < id && (unsigned int)h_i < ih && (unsigned int)w_i < iw) {
                    val = input[(((row_bi[p] * ci + c_in) * id + (unsigned int)d_i) * ih + (unsigned int)h_i) * iw + (unsigned int)w_i];
                }
            }
            sm_a[mr * 9 + load_k] = val;
        }

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int nr_loc = p * 16 + load_m;
            unsigned int c_out = co_base + (unsigned int)nr_loc;
            sm_b[nr_loc * 9 + load_k] = (k_ok && c_out < co) ? weight[(unsigned long long)c_out * (unsigned long long)k_total + (unsigned long long)k_idx] : 0.0f;
        }
        __syncthreads();

        int a_r0 = warp_id * 16 + group_id;
        int a_r1 = a_r0 + 8;
        unsigned int a0 = __float_as_uint(sm_a[a_r0 * 9 + t_in_g]);
        unsigned int a1 = __float_as_uint(sm_a[a_r1 * 9 + t_in_g]);
        unsigned int a2 = __float_as_uint(sm_a[a_r0 * 9 + t_in_g + 4]);
        unsigned int a3 = __float_as_uint(sm_a[a_r1 * 9 + t_in_g + 4]);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int b_r = nt * 8 + group_id;
            unsigned int b0 = __float_as_uint(sm_b[b_r * 9 + t_in_g]);
            unsigned int b1 = __float_as_uint(sm_b[b_r * 9 + t_in_g + 4]);
            conv_mma_m16n8k8_tf32(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
            );
        }
        __syncthreads();
    }

    unsigned int out_m0 = m_base + (unsigned int)(warp_id * 16 + group_id);
    unsigned int out_m1 = out_m0 + 8U;
    if (out_m0 < m_total) {
        unsigned int bi = out_m0 / spatial;
        unsigned int s_idx = out_m0 - bi * spatial;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned int c0 = co_base + (unsigned int)(nt * 8 + t_in_g * 2);
            if (c0 < co) out[(bi * co + c0) * spatial + s_idx] = acc[nt][0] + (has_bias ? bias[c0] : 0.0f);
            if (c0 + 1U < co) out[(bi * co + c0 + 1U) * spatial + s_idx] = acc[nt][1] + (has_bias ? bias[c0 + 1U] : 0.0f);
        }
    }
    if (out_m1 < m_total) {
        unsigned int bi = out_m1 / spatial;
        unsigned int s_idx = out_m1 - bi * spatial;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned int c0 = co_base + (unsigned int)(nt * 8 + t_in_g * 2);
            if (c0 < co) out[(bi * co + c0) * spatial + s_idx] = acc[nt][2] + (has_bias ? bias[c0] : 0.0f);
            if (c0 + 1U < co) out[(bi * co + c0 + 1U) * spatial + s_idx] = acc[nt][3] + (has_bias ? bias[c0 + 1U] : 0.0f);
        }
    }
}

// 3. Fallback gather-style col2im for strict FP32 (TF32=OFF) ConvTranspose2d
__global__ void synop_col2im_2d_gather_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n_u, unsigned long long co_u,
    unsigned long long hi_u, unsigned long long wi_u,
    unsigned long long ho_u, unsigned long long wo_u,
    unsigned long long kh_u, unsigned long long kw_u,
    unsigned long long sh_u, unsigned long long sw_u,
    unsigned long long ph_u, unsigned long long pw_u,
    unsigned long long has_bias
) {
    unsigned int co = (unsigned int)co_u, hi = (unsigned int)hi_u, wi = (unsigned int)wi_u;
    unsigned int ho = (unsigned int)ho_u, wo = (unsigned int)wo_u;
    unsigned int kh = (unsigned int)kh_u, kw = (unsigned int)kw_u;
    unsigned int sh = (unsigned int)sh_u, sw = (unsigned int)sw_u;
    int ph = (int)ph_u, pw = (int)pw_u;
    unsigned int total = (unsigned int)n_u * co * ho * wo;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned int tmp = idx / wo;
    unsigned int ow = idx - tmp * wo;
    unsigned int tmp2 = tmp / ho;
    unsigned int oh = tmp - tmp2 * ho;
    unsigned int bi = tmp2 / co;
    unsigned int c_out = tmp2 - bi * co;

    unsigned int col_stride = co * kh * kw;
    float sum = has_bias ? bias[c_out] : 0.0f;
    for (unsigned int r = 0U; r < kh; ++r) {
        int h_num = (int)oh + ph - (int)r;
        if (h_num < 0) continue;
        unsigned int ih = (unsigned int)h_num / sh;
        if (ih * sh != (unsigned int)h_num || ih >= hi) continue;
        for (unsigned int s = 0U; s < kw; ++s) {
            int w_num = (int)ow + pw - (int)s;
            if (w_num < 0) continue;
            unsigned int iw = (unsigned int)w_num / sw;
            if (iw * sw != (unsigned int)w_num || iw >= wi) continue;
            unsigned int row = (bi * hi + ih) * wi + iw;
            unsigned int col_c = (c_out * kh + r) * kw + s;
            sum += col[(unsigned long long)row * (unsigned long long)col_stride + (unsigned long long)col_c];
        }
    }
    out[idx] = sum;
}

// 4. Fallback 3D im2col + epilogue for strict FP32 (TF32=OFF) Conv3d
__global__ void synop_im2col_3d_f32(
    const float* __restrict__ input,
    float* __restrict__ col,
    unsigned long long n_u, unsigned long long ci_u,
    unsigned long long id_u, unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long od_u, unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long kd_u, unsigned long long kh_u, unsigned long long kw_u,
    unsigned long long sd_u, unsigned long long sh_u, unsigned long long sw_u,
    unsigned long long pd_u, unsigned long long ph_u, unsigned long long pw_u
) {
    unsigned int ci = (unsigned int)ci_u;
    unsigned int id = (unsigned int)id_u, ih = (unsigned int)ih_u, iw = (unsigned int)iw_u;
    unsigned int od = (unsigned int)od_u, oh = (unsigned int)oh_u, ow = (unsigned int)ow_u;
    unsigned int kd = (unsigned int)kd_u, kh = (unsigned int)kh_u, kw = (unsigned int)kw_u;
    unsigned int sd = (unsigned int)sd_u, sh = (unsigned int)sh_u, sw = (unsigned int)sw_u;
    int pd = (int)pd_u, ph = (int)ph_u, pw = (int)pw_u;
    unsigned int rows = (unsigned int)n_u * od * oh * ow;
    unsigned int k_dim = ci * kd * kh * kw;
    unsigned int total = rows * k_dim;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned int row = idx / k_dim;
    unsigned int col_c = idx - row * k_dim;
    unsigned int tc = col_c / kw;
    unsigned int wk = col_c - tc * kw;
    unsigned int tc2 = tc / kh;
    unsigned int hk = tc - tc2 * kh;
    unsigned int c_in = tc2 / kd;
    unsigned int dk = tc2 - c_in * kd;

    unsigned int tr = row / ow;
    unsigned int w_o = row - tr * ow;
    unsigned int tr2 = tr / oh;
    unsigned int h_o = tr - tr2 * oh;
    unsigned int bi = tr2 / od;
    unsigned int d_o = tr2 - bi * od;

    int d_i = (int)(d_o * sd + dk) - pd;
    int h_i = (int)(h_o * sh + hk) - ph;
    int w_i = (int)(w_o * sw + wk) - pw;

    if ((unsigned int)d_i < id && (unsigned int)h_i < ih && (unsigned int)w_i < iw) {
        unsigned int in_idx = (((bi * ci + c_in) * id + (unsigned int)d_i) * ih + (unsigned int)h_i) * iw + (unsigned int)w_i;
        col[idx] = input[in_idx];
    } else {
        col[idx] = 0.0f;
    }
}

__global__ void synop_conv3d_epilogue_f32(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n_u, unsigned long long co_u, unsigned long long spatial_u,
    unsigned long long has_bias
) {
    unsigned int co = (unsigned int)co_u, spatial = (unsigned int)spatial_u;
    unsigned int total = (unsigned int)n_u * co * spatial;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int tmp = idx / spatial;
    unsigned int s_idx = idx - tmp * spatial;
    unsigned int bi = tmp / co;
    unsigned int c_out = tmp - bi * co;
    float v = gemm_out[(bi * spatial + s_idx) * co + c_out];
    if (has_bias) v += bias[c_out];
    out[idx] = v;
}

} // extern "C"
"#;

fn compile_conv_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CONV_IMPLICIT_GEMM_CUDA_SRC.as_bytes(),
    )
}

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
    if out.numel() == 0 {
        return Ok(());
    }
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, ci, hi, wi) = (xd[0], xd[1], xd[2], xd[3]);
    let (co, kh, kw) = (wd[1], wd[2], wd[3]);
    let (ho, wo) = (od[2], od[3]);
    let (sh, sw) = (stride[0], stride[1]);
    let (ph, pw) = (padding[0], padding[1]);

    if ctx.allow_tf32() && ctx.device().capabilities().arch_profile().sm_arch >= 80 {
        let max_ho_cnt = ho.div_ceil(sh);
        let max_wo_cnt = wo.div_ceil(sw);
        let max_m = n * max_ho_cnt * max_wo_cnt;
        let kern = compile_conv_fn(ctx, "synop_conv_transpose2d_implicit_tf32")?;
        let bias_buf: &dyn DeviceBuffer = match bias {
            Some(b) => b.buffer(),
            None => out.buffer(),
        };
        let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), bias_buf, out.buffer()];
        let scalars = [
            n as u64, ci as u64, co as u64, hi as u64, wi as u64, ho as u64, wo as u64,
            kh as u64, kw as u64, sh as u64, sw as u64, ph as u64, pw as u64,
            if bias.is_some() { 1u64 } else { 0u64 },
        ];
        let grid = LaunchGrid::new_3d(
            [max_m.div_ceil(64) as u32, co.div_ceil(32) as u32, (sh * sw) as u32],
            [128, 1, 1],
            0,
        );
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    // Strict FP32 fallback: BLAS GEMM + gather col2im
    let inp_nhwc = x.permute_view(&[0, 2, 3, 1])?.contiguous(ctx)?;
    let inp_2d = inp_nhwc.reshape(&[(n * hi * wi) as i64, ci as i64])?;
    let w_2d = w.reshape(&[ci as i64, (co * kh * kw) as i64])?;
    let col = matmul_ex(ctx, &inp_2d, &w_2d, false, false)?;
    let kern = compile_conv_fn(ctx, "synop_col2im_2d_gather_f32")?;
    let bias_buf: &dyn DeviceBuffer = match bias {
        Some(b) => b.buffer(),
        None => out.buffer(),
    };
    let bufs: [&dyn DeviceBuffer; 3] = [col.buffer(), bias_buf, out.buffer()];
    let scalars = [
        n as u64, co as u64, hi as u64, wi as u64, ho as u64, wo as u64,
        kh as u64, kw as u64, sh as u64, sw as u64, ph as u64, pw as u64,
        if bias.is_some() { 1u64 } else { 0u64 },
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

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
    if out.numel() == 0 {
        return Ok(());
    }
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, ci, id, ih, iw) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (co, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
    let (od_s, oh_s, ow_s) = (od[2], od[3], od[4]);
    let (sd, sh, sw) = (stride[0], stride[1], stride[2]);
    let (pd, ph, pw) = (padding[0], padding[1], padding[2]);
    let spatial = od_s * oh_s * ow_s;
    let rows = n * spatial;

    if ctx.allow_tf32() && ctx.device().capabilities().arch_profile().sm_arch >= 80 {
        let kern = compile_conv_fn(ctx, "synop_conv3d_implicit_tf32")?;
        let bias_buf: &dyn DeviceBuffer = match bias {
            Some(b) => b.buffer(),
            None => out.buffer(),
        };
        let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), bias_buf, out.buffer()];
        let scalars = [
            n as u64, ci as u64, co as u64,
            id as u64, ih as u64, iw as u64,
            od_s as u64, oh_s as u64, ow_s as u64,
            kd as u64, kh as u64, kw as u64,
            sd as u64, sh as u64, sw as u64,
            pd as u64, ph as u64, pw as u64,
            if bias.is_some() { 1u64 } else { 0u64 },
        ];
        let grid = LaunchGrid::new_3d(
            [rows.div_ceil(64) as u32, co.div_ceil(32) as u32, 1],
            [128, 1, 1],
            0,
        );
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    // Strict FP32 fallback: 3D im2col + BLAS GEMM + epilogue
    let k_dim = ci * kd * kh * kw;
    let col = DenseTensor::allocate(ctx, &[rows as i64, k_dim as i64], ScalarDType::F32)?;
    let k_im2col = compile_conv_fn(ctx, "synop_im2col_3d_f32")?;
    let b_im: [&dyn DeviceBuffer; 2] = [x.buffer(), col.buffer()];
    let s_im = [
        n as u64, ci as u64, id as u64, ih as u64, iw as u64,
        od_s as u64, oh_s as u64, ow_s as u64, kd as u64, kh as u64, kw as u64,
        sd as u64, sh as u64, sw as u64, pd as u64, ph as u64, pw as u64,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_im2col.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((rows * k_dim).div_ceil(256) as u32, 256), &b_im, &s_im),
        &ctx.exec_ctx(),
    )?;

    let w_2d = w.reshape(&[co as i64, k_dim as i64])?;
    let gemm_out = matmul_ex(ctx, &col, &w_2d, false, true)?;
    let k_epi = compile_conv_fn(ctx, "synop_conv3d_epilogue_f32")?;
    let bias_buf: &dyn DeviceBuffer = match bias {
        Some(b) => b.buffer(),
        None => out.buffer(),
    };
    let b_epi: [&dyn DeviceBuffer; 3] = [gemm_out.buffer(), bias_buf, out.buffer()];
    let s_epi = [n as u64, co as u64, spatial as u64, if bias.is_some() { 1u64 } else { 0u64 }];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_epi.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &b_epi, &s_epi),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
