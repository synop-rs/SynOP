//! Non-contiguous Strided Views (`make_contiguous`, `strided_binary_op`) and
//! High-Impact Long-Tail Operators (`grid_sample_2d`, `conv_transpose2d`, `conv3d`, `flip`, `roll`, `pad_nd`).
//!
//! All operators provide native CUDA kernels (compiled once via NVRTC) and parallel CPU paths.

use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::domains::parallel_for_ctx;
use crate::ops::matmul_ex;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const LONGTAIL_CUDA_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float lt_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short lt_f32_to_bf16_rn(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return (unsigned short)(bits >> 16);
}

// 1. General N-D strided-to-contiguous copy (rank 1..8, supports 0-stride expand & arbitrary offset)
__global__ void synop_strided_copy_nd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank,
    unsigned long long numel,
    unsigned long long offset,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5, unsigned long long s6, unsigned long long s7
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= numel) return;
    unsigned long long dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    long long strides[8] = {
        (long long)s0, (long long)s1, (long long)s2, (long long)s3,
        (long long)s4, (long long)s5, (long long)s6, (long long)s7
    };
    unsigned long long rem = idx;
    long long src_off = (long long)offset;
    for (int i = (int)rank - 1; i >= 0; --i) {
        unsigned long long dim = dims[i];
        unsigned long long c = rem % dim;
        rem /= dim;
        src_off += (long long)c * strides[i];
    }
    dst[idx] = src[src_off];
}

__global__ void synop_strided_copy_nd_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned long long rank,
    unsigned long long numel,
    unsigned long long offset,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5, unsigned long long s6, unsigned long long s7
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= numel) return;
    unsigned long long dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    long long strides[8] = {
        (long long)s0, (long long)s1, (long long)s2, (long long)s3,
        (long long)s4, (long long)s5, (long long)s6, (long long)s7
    };
    unsigned long long rem = idx;
    long long src_off = (long long)offset;
    for (int i = (int)rank - 1; i >= 0; --i) {
        unsigned long long dim = dims[i];
        unsigned long long c = rem % dim;
        rem /= dim;
        src_off += (long long)c * strides[i];
    }
    dst[idx] = src[src_off];
}

// 2. Fast 32-bit strided binary elementwise (rank 1..4, op: 0=add, 1=sub, 2=mul, 3=div)
__global__ void synop_strided_binary_4d_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long rank_u,
    unsigned long long numel_u,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long sa0, unsigned long long sa1, unsigned long long sa2, unsigned long long sa3,
    unsigned long long sb0, unsigned long long sb1, unsigned long long sb2, unsigned long long sb3
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int numel = (unsigned int)numel_u;
    if (idx >= numel) return;
    unsigned int dims[4] = {(unsigned int)d0, (unsigned int)d1, (unsigned int)d2, (unsigned int)d3};
    int sa[4] = {(int)sa0, (int)sa1, (int)sa2, (int)sa3};
    int sb[4] = {(int)sb0, (int)sb1, (int)sb2, (int)sb3};
    unsigned int rem = idx;
    int ia = (int)off_a;
    int ib = (int)off_b;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int dim = dims[i];
        unsigned int q = rem / dim;
        unsigned int c = rem - q * dim;
        rem = q;
        ia += (int)c * sa[i];
        ib += (int)c * sb[i];
    }
    float va = a[ia];
    float vb = b[ib];
    float res = (op_code == 0ULL) ? (va + vb) : (op_code == 1ULL) ? (va - vb) : (op_code == 2ULL) ? (va * vb) : (va / vb);
    out[idx] = res;
}

// 2b. Vectorized float4 2D row-broadcast / contiguous-last-dim strided binary (covers expand + mul, bias, etc. at full HBM BW!)
__global__ void synop_strided_binary_2d_vec4_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long rows_u,
    unsigned long long cols_vec4_u,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b,
    unsigned long long sa0_u,
    unsigned long long sb0_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int cols_v4 = (unsigned int)cols_vec4_u;
    unsigned int total = (unsigned int)rows_u * cols_v4;
    if (idx >= total) return;
    unsigned int r = idx / cols_v4;
    unsigned int cv = idx - r * cols_v4;
    float4 va = ((const float4*)(a + off_a + (long long)r * (long long)sa0_u))[cv];
    float4 vb = ((const float4*)(b + off_b + (long long)r * (long long)sb0_u))[cv];
    float4 res;
    if (op_code == 0ULL) {
        res = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    } else if (op_code == 1ULL) {
        res = make_float4(va.x - vb.x, va.y - vb.y, va.z - vb.z, va.w - vb.w);
    } else if (op_code == 2ULL) {
        res = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
    } else {
        res = make_float4(va.x / vb.x, va.y / vb.y, va.z / vb.z, va.w / vb.w);
    }
    ((float4*)out)[idx] = res;
}

// 2c. 32x32 SMEM-tiled coalesced transpose-binary (A.T op B, 100% coalesced HBM reads & writes!)
__global__ void synop_strided_binary_2d_trans_a_f32(
    const float* __restrict__ a_base,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long rows_u,
    unsigned long long cols_u,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b
) {
    __shared__ float tile[32][33];
    unsigned int rows = (unsigned int)rows_u;
    unsigned int cols = (unsigned int)cols_u;
    unsigned int bx = blockIdx.x * 32U;
    unsigned int by = blockIdx.y * 32U;
    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;

    // Coalesced load of a_base[cols, rows]: tile[ty][tx] = a_base[(bx + ty) * rows + (by + tx)]
    #pragma unroll
    for (unsigned int k = 0; k < 32U; k += 8U) {
        unsigned int ar = bx + ty + k;
        unsigned int ac = by + tx;
        if (ar < cols && ac < rows) {
            tile[ty + k][tx] = a_base[off_a + (unsigned long long)ar * (unsigned long long)rows + (unsigned long long)ac];
        }
    }
    __syncthreads();

    // Coalesced store of out[rows, cols]: out[(by + ty) * cols + (bx + tx)] = tile[tx][ty] op b[...]
    #pragma unroll
    for (unsigned int k = 0; k < 32U; k += 8U) {
        unsigned int orow = by + ty + k;
        unsigned int ocol = bx + tx;
        if (orow < rows && ocol < cols) {
            unsigned long long oidx = (unsigned long long)orow * (unsigned long long)cols + (unsigned long long)ocol;
            float va = tile[tx][ty + k];
            float vb = b[off_b + oidx];
            float res = (op_code == 0ULL) ? (va + vb) : (op_code == 1ULL) ? (va - vb) : (op_code == 2ULL) ? (va * vb) : (va / vb);
            out[oidx] = res;
        }
    }
}

__global__ void synop_strided_binary_4d_bf16(
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ out,
    unsigned long long rank,
    unsigned long long numel,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long sa0, unsigned long long sa1, unsigned long long sa2, unsigned long long sa3,
    unsigned long long sb0, unsigned long long sb1, unsigned long long sb2, unsigned long long sb3
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= numel) return;
    unsigned long long dims[4] = {d0, d1, d2, d3};
    long long sa[4] = {(long long)sa0, (long long)sa1, (long long)sa2, (long long)sa3};
    long long sb[4] = {(long long)sb0, (long long)sb1, (long long)sb2, (long long)sb3};
    unsigned long long rem = idx;
    long long ia = (long long)off_a;
    long long ib = (long long)off_b;
    for (int i = (int)rank - 1; i >= 0; --i) {
        unsigned long long dim = dims[i];
        unsigned long long c = rem % dim;
        rem /= dim;
        ia += (long long)c * sa[i];
        ib += (long long)c * sb[i];
    }
    float va = lt_bf16_to_f32(a[ia]);
    float vb = lt_bf16_to_f32(b[ib]);
    float res = 0.0f;
    if (op_code == 0ULL) res = va + vb;
    else if (op_code == 1ULL) res = va - vb;
    else if (op_code == 2ULL) res = va * vb;
    else res = va / vb;
    out[idx] = lt_f32_to_bf16_rn(res);
}

// 3. 2D grid_sample (PyTorch exact bilinear=0 / nearest=1, zeros=0 / border=1, align_corners)
__device__ __forceinline__ float lt_sample_2d(
    const float* __restrict__ img,
    long long ih, long long iw,
    long long y, long long x,
    unsigned long long pad_mode
) {
    if (pad_mode == 1ULL) {
        if (y < 0) y = 0; else if (y >= ih) y = ih - 1;
        if (x < 0) x = 0; else if (x >= iw) x = iw - 1;
        return img[y * iw + x];
    } else {
        if (y >= 0 && y < ih && x >= 0 && x < iw) {
            return img[y * iw + x];
        }
        return 0.0f;
    }
}

__global__ void synop_grid_sample_2d_f32(
    const float* __restrict__ input,
    const float* __restrict__ grid,
    float* __restrict__ out,
    unsigned long long n, unsigned long long c,
    unsigned long long ih, unsigned long long iw,
    unsigned long long oh, unsigned long long ow,
    unsigned long long mode,
    unsigned long long pad_mode,
    unsigned long long align_corners
) {
    unsigned long long total = n * c * oh * ow;
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= total) return;

    unsigned long long x_out = idx % ow;
    unsigned long long tmp = idx / ow;
    unsigned long long y_out = tmp % oh;
    tmp /= oh;
    unsigned long long ch = tmp % c;
    unsigned long long bi = tmp / c;

    unsigned long long g_idx = ((bi * oh + y_out) * ow + x_out) * 2ULL;
    float gx = grid[g_idx];
    float gy = grid[g_idx + 1ULL];

    float ix, iy;
    if (align_corners) {
        ix = ((gx + 1.0f) * 0.5f) * (float)(iw - 1ULL);
        iy = ((gy + 1.0f) * 0.5f) * (float)(ih - 1ULL);
    } else {
        ix = ((gx + 1.0f) * (float)iw - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * (float)ih - 1.0f) * 0.5f;
    }

    const float* img = input + (bi * c + ch) * ih * iw;
    if (mode == 1ULL) {
        long long rx = (long long)nearbyintf(ix);
        long long ry = (long long)nearbyintf(iy);
        out[idx] = lt_sample_2d(img, (long long)ih, (long long)iw, ry, rx, pad_mode);
    } else {
        long long ix_nw = (long long)floorf(ix);
        long long iy_nw = (long long)floorf(iy);
        long long ix_ne = ix_nw + 1;
        long long iy_sw = iy_nw + 1;

        float nw = (float)(ix_ne - ix) * (float)(iy_sw - iy);
        float ne = (float)(ix - ix_nw) * (float)(iy_sw - iy);
        float sw = (float)(ix_ne - ix) * (float)(iy - iy_nw);
        float se = (float)(ix - ix_nw) * (float)(iy - iy_nw);

        float v_nw = lt_sample_2d(img, (long long)ih, (long long)iw, iy_nw, ix_nw, pad_mode);
        float v_ne = lt_sample_2d(img, (long long)ih, (long long)iw, iy_nw, ix_ne, pad_mode);
        float v_sw = lt_sample_2d(img, (long long)ih, (long long)iw, iy_sw, ix_nw, pad_mode);
        float v_se = lt_sample_2d(img, (long long)ih, (long long)iw, iy_sw, ix_ne, pad_mode);
        out[idx] = nw * v_nw + ne * v_ne + sw * v_sw + se * v_se;
    }
}

__device__ __forceinline__ void lt_mma_m16n8k8_tf32(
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

// 4b. Zero-Scratch TF32 Implicit-GEMM ConvTranspose2d (phase-grouped: 0 B col buffer, 0 permute, fused bias!)
//     grid = (ceil(M_phase / 64), ceil(Co / 32), sh * sw), block = 128 (4 warps)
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

    // Valid filter taps (r, s) for this output phase: (ph_y + ph - r) % sh == 0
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

    // Precompute (bi, oh, ow) for this thread's 4 loader rows (64 rows / 16 threads = 4 rows/lane, 8 cols)
    int load_m = tid >> 3;      // 0..15 (16 rows per pass, 4 passes = 64 rows)
    int load_k = tid & 7;       // 0..7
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

    unsigned int hi_wi = hi * wi;
    unsigned int kh_kw = kh * kw;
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

        // Load sm_a[64][9]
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

        // Load sm_b[32][9] from weight[Ci, Co, Kh, Kw]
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
            lt_mma_m16n8k8_tf32(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
            );
        }
        __syncthreads();
    }

    // Store directly to out[N, Co, Ho, Wo] with fused bias!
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
            if (c0 < co) {
                float v0 = acc[nt][0] + (has_bias ? bias[c0] : 0.0f);
                out[((bi * co + c0) * ho + oh) * wo + ow] = v0;
            }
            if (c0 + 1U < co) {
                float v1 = acc[nt][1] + (has_bias ? bias[c0 + 1U] : 0.0f);
                out[((bi * co + c0 + 1U) * ho + oh) * wo + ow] = v1;
            }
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
            if (c0 < co) {
                float v2 = acc[nt][2] + (has_bias ? bias[c0] : 0.0f);
                out[((bi * co + c0) * ho + oh) * wo + ow] = v2;
            }
            if (c0 + 1U < co) {
                float v3 = acc[nt][3] + (has_bias ? bias[c0 + 1U] : 0.0f);
                out[((bi * co + c0 + 1U) * ho + oh) * wo + ow] = v3;
            }
        }
    }
}

// 5c. Zero-Scratch TF32 Implicit-GEMM Conv3d (0 B im2col buffer, 0 epilogue transpose, fused bias!)
//     grid = (ceil(N*Od*Oh*Ow / 64), ceil(Co / 32), 1), block = 128 (4 warps)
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

    int load_m = tid >> 3; // 0..15
    int load_k = tid & 7;  // 0..7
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
            lt_mma_m16n8k8_tf32(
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

// 8b. Zero-division 3D-grid spatial NCHW pad (pad = [left, right, top, bottom])
__global__ void synop_pad_nchw_3d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long nc_u,
    unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long pt_u, unsigned long long pl_u,
    unsigned long long val_bits
) {
    unsigned int ow = (unsigned int)ow_u, oh = (unsigned int)oh_u;
    unsigned int ox = blockIdx.x * 32U + threadIdx.x;
    unsigned int oy = blockIdx.y * 8U + threadIdx.y;
    unsigned int ch = blockIdx.z;
    if (ox >= ow || oy >= oh || ch >= (unsigned int)nc_u) return;
    unsigned int iw = (unsigned int)iw_u, ih = (unsigned int)ih_u;
    unsigned int pl = (unsigned int)pl_u, pt = (unsigned int)pt_u;
    unsigned int rx = ox - pl;
    unsigned int ry = oy - pt;
    float v = (ox >= pl && rx < iw && oy >= pt && ry < ih)
        ? src[((unsigned long long)ch * (unsigned long long)ih + (unsigned long long)ry) * (unsigned long long)iw + (unsigned long long)rx]
        : __uint_as_float((unsigned int)val_bits);
    dst[((unsigned long long)ch * (unsigned long long)oh + (unsigned long long)oy) * (unsigned long long)ow + (unsigned long long)ox] = v;
}

// 4. Gather-style col2im for ConvTranspose2d (32-bit div/mod, ZERO atomicAdds, coalesced output writes + fused bias!)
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

// 5. 3D im2col for Conv3d (fast 32-bit div/mod): input [N, C_in, D, H, W] -> col [N*Do*Ho*Wo, C_in*Kd*Kh*Kw]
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

// 5b. Transpose [N, Do*Ho*Wo, Co] -> [N, Co, Do, Ho, Wo] + optional bias (fast 32-bit div/mod)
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

// 6. Flip N-D (fast 32-bit div/mod)
__global__ void synop_flip_nd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long numel_u,
    unsigned long long flip_mask,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int dims[8] = {(unsigned int)d0, (unsigned int)d1, (unsigned int)d2, (unsigned int)d3,
                            (unsigned int)d4, (unsigned int)d5, (unsigned int)d6, (unsigned int)d7};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int stride = 1U;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int dim = dims[i];
        unsigned int q = rem / dim;
        unsigned int c = rem - q * dim;
        rem = q;
        if ((flip_mask >> i) & 1ULL) c = (dim - 1U) - c;
        src_idx += c * stride;
        stride *= dim;
    }
    dst[idx] = src[src_idx];
}

// 7. Roll along a single dim (fast 32-bit div/mod)
__global__ void synop_roll_dim_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long numel_u,
    unsigned long long inner_u,
    unsigned long long dim_len_u,
    unsigned long long shift_pos_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int inner = (unsigned int)inner_u;
    unsigned int dim_len = (unsigned int)dim_len_u;
    unsigned int tmp = idx / inner;
    unsigned int in_off = idx - tmp * inner;
    unsigned int outer = tmp / dim_len;
    unsigned int c = tmp - outer * dim_len;
    unsigned int src_c = (c + dim_len - (unsigned int)shift_pos_u) % dim_len;
    dst[idx] = src[(outer * dim_len + src_c) * inner + in_off];
}

// 8. Constant N-D pad (fast 32-bit div/mod, up to 4D)
__global__ void synop_pad_4d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long out_numel_u,
    unsigned long long val_bits,
    unsigned long long id0, unsigned long long id1, unsigned long long id2, unsigned long long id3,
    unsigned long long od0, unsigned long long od1, unsigned long long od2, unsigned long long od3,
    unsigned long long pb0, unsigned long long pb1, unsigned long long pb2, unsigned long long pb3
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)out_numel_u) return;
    unsigned int in_d[4] = {(unsigned int)id0, (unsigned int)id1, (unsigned int)id2, (unsigned int)id3};
    unsigned int out_d[4] = {(unsigned int)od0, (unsigned int)od1, (unsigned int)od2, (unsigned int)od3};
    unsigned int pb[4] = {(unsigned int)pb0, (unsigned int)pb1, (unsigned int)pb2, (unsigned int)pb3};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int src_stride = 1U;
    bool in_bounds = true;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int q = rem / out_d[i];
        unsigned int c = rem - q * out_d[i];
        rem = q;
        unsigned int rel = c - pb[i];
        if (c < pb[i] || rel >= in_d[i]) {
            in_bounds = false;
        } else {
            src_idx += rel * src_stride;
        }
        src_stride *= in_d[i];
    }
    dst[idx] = in_bounds ? src[src_idx] : __uint_as_float((unsigned int)val_bits);
}

} // extern "C"
"#;

fn compile_lt_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        LONGTAIL_CUDA_SRC.as_bytes(),
    )
}

/// Materializes a non-contiguous strided `DenseTensor` into a contiguous `DenseTensor`.
pub fn make_contiguous(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    if x.is_contiguous() {
        return Ok(x.clone());
    }
    let rank = x.rank();
    let dims = x.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();
    let numel = x.numel();
    let out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    if numel == 0 {
        return Ok(out);
    }

    let strides = x.strides_slice();
    let offset = x.storage_offset();

    if ctx.device_kind() == DeviceKind::CUDA && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16) {
        let entry = if x.dtype() == ScalarDType::F32 {
            "synop_strided_copy_nd_f32"
        } else {
            "synop_strided_copy_nd_bf16"
        };
        let kern = compile_lt_fn(ctx, entry)?;
        let mut d_arr = [1u64; 8];
        let mut s_arr = [0u64; 8];
        for i in 0..rank {
            d_arr[i] = dims[i] as u64;
            s_arr[i] = strides[i] as u64;
        }
        let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
        let scalars = [
            rank as u64, numel as u64, offset as u64,
            d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4], d_arr[5], d_arr[6], d_arr[7],
            s_arr[0], s_arr[1], s_arr[2], s_arr[3], s_arr[4], s_arr[5], s_arr[6], s_arr[7],
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    // CPU path (supports any dense dtype via element byte size!)
    let bsz = x.dtype().byte_size();
    let src_addr = x.buffer().raw_ptr() as usize;
    let dst_addr = out.buffer().raw_ptr() as usize;
    let mut d_arr = [1usize; 8];
    let mut s_arr = [0isize; 8];
    for i in 0..rank {
        d_arr[i] = dims[i];
        s_arr[i] = strides[i] as isize;
    }
    let off_i = offset as isize;
    parallel_for_ctx(ctx, numel, 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_off = off_i;
            for i in (0..rank).rev() {
                let c = rem % d_arr[i];
                rem /= d_arr[i];
                src_off += (c as isize) * s_arr[i];
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (src_addr as *const u8).add((src_off as usize) * bsz),
                    (dst_addr as *mut u8).add(idx * bsz),
                    bsz,
                );
            }
        }
    });
    Ok(out)
}

/// Zero-copy strided binary elementwise op (`op_code`: `0=add, 1=sub, 2=mul, 3=div`).
pub fn strided_binary_op(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    op_code: u64,
) -> ComputeResult<DenseTensor> {
    if a.rank() != b.rank() || a.dims()[..a.rank()] != b.dims()[..b.rank()] {
        return Err(ComputeError::InvalidArgument(
            "strided_binary_op requires matching tensor shapes",
        ));
    }
    if a.dtype() != b.dtype() {
        return Err(ComputeError::InvalidArgument(
            "strided_binary_op requires matching dtypes",
        ));
    }
    let rank = a.rank();
    let dims = a.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();
    let numel = a.numel();
    let out = DenseTensor::allocate(ctx, &out_dims, a.dtype())?;
    if numel == 0 {
        return Ok(out);
    }

    if ctx.device_kind() == DeviceKind::CUDA
        && rank <= 4
        && matches!(a.dtype(), ScalarDType::F32 | ScalarDType::BF16)
    {
        let a_st = a.strides_slice();
        let b_st = b.strides_slice();
        // Fast path 1: 2D float4 vectorized row-broadcast (expand + mul/add/sub/div at full HBM bandwidth!)
        if a.dtype() == ScalarDType::F32
            && rank == 2
            && a_st[1] == 1
            && b_st[1] == 1
            && dims[1] % 4 == 0
            && a.storage_offset() % 4 == 0
            && b.storage_offset() % 4 == 0
            && a_st[0] % 4 == 0
            && b_st[0] % 4 == 0
        {
            let cols_v4 = dims[1] / 4;
            let total_v4 = dims[0] * cols_v4;
            let kern = compile_lt_fn(ctx, "synop_strided_binary_2d_vec4_f32")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            let scalars = [
                dims[0] as u64, cols_v4 as u64, op_code,
                a.storage_offset() as u64, b.storage_offset() as u64,
                a_st[0] as u64, b_st[0] as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(total_v4.div_ceil(256) as u32, 256), &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            return Ok(out);
        }
        // Fast path 2: 2D 32x32 SMEM-tiled coalesced transpose-binary (A.T op B, 100% coalesced HBM!)
        if a.dtype() == ScalarDType::F32
            && rank == 2
            && a_st[0] == 1
            && a_st[1] == dims[0] as i64
            && b_st[0] == dims[1] as i64
            && b_st[1] == 1
        {
            let kern = compile_lt_fn(ctx, "synop_strided_binary_2d_trans_a_f32")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            let scalars = [
                dims[0] as u64, dims[1] as u64, op_code,
                a.storage_offset() as u64, b.storage_offset() as u64,
            ];
            let grid = LaunchGrid::new_3d(
                [dims[1].div_ceil(32) as u32, dims[0].div_ceil(32) as u32, 1],
                [32, 8, 1],
                0,
            );
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            return Ok(out);
        }

        let entry = if a.dtype() == ScalarDType::F32 {
            "synop_strided_binary_4d_f32"
        } else {
            "synop_strided_binary_4d_bf16"
        };
        let kern = compile_lt_fn(ctx, entry)?;
        let mut d_arr = [1u64; 4];
        let mut sa = [0u64; 4];
        let mut sb = [0u64; 4];
        for i in 0..rank {
            d_arr[i] = dims[i] as u64;
            sa[i] = a_st[i] as u64;
            sb[i] = b_st[i] as u64;
        }
        let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
        let scalars = [
            rank as u64, numel as u64, op_code,
            a.storage_offset() as u64, b.storage_offset() as u64,
            d_arr[0], d_arr[1], d_arr[2], d_arr[3],
            sa[0], sa[1], sa[2], sa[3],
            sb[0], sb[1], sb[2], sb[3],
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    // CPU strided binary path (F32)
    if ctx.device_kind() == DeviceKind::CPU && a.dtype() == ScalarDType::F32 {
        let a_ptr = a.buffer().raw_ptr() as usize;
        let b_ptr = b.buffer().raw_ptr() as usize;
        let o_ptr = out.buffer().raw_ptr() as usize;
        let mut d_arr = [1usize; 8];
        let mut sa = [0isize; 8];
        let mut sb = [0isize; 8];
        let a_st = a.strides_slice();
        let b_st = b.strides_slice();
        for i in 0..rank {
            d_arr[i] = dims[i];
            sa[i] = a_st[i] as isize;
            sb[i] = b_st[i] as isize;
        }
        let oa = a.storage_offset() as isize;
        let ob = b.storage_offset() as isize;
        parallel_for_ctx(ctx, numel, 256, move |start, end| {
            for idx in start..end {
                let mut rem = idx;
                let mut ia = oa;
                let mut ib = ob;
                for i in (0..rank).rev() {
                    let c = rem % d_arr[i];
                    rem /= d_arr[i];
                    ia += (c as isize) * sa[i];
                    ib += (c as isize) * sb[i];
                }
                unsafe {
                    let va = *(a_ptr as *const f32).add(ia as usize);
                    let vb = *(b_ptr as *const f32).add(ib as usize);
                    let res = match op_code {
                        0 => va + vb,
                        1 => va - vb,
                        2 => va * vb,
                        _ => va / vb,
                    };
                    *(o_ptr as *mut f32).add(idx) = res;
                }
            }
        });
        return Ok(out);
    }

    // Generic fallback for rank > 4 or other dtypes: materialize contiguous and dispatch
    let ac = a.contiguous(ctx)?;
    let bc = b.contiguous(ctx)?;
    match op_code {
        0 => crate::ops::add(ctx, &ac, &bc),
        1 => crate::universal_ops::sub(ctx, &ac, &bc),
        2 => crate::universal_ops::mul(ctx, &ac, &bc),
        _ => crate::tensor_core_ops::binary_broadcast(ctx, &ac, &bc, crate::BinaryBroadcastOp::Div),
    }
}

/// 2D `grid_sample` (`input: [N, C, H_in, W_in]`, `grid: [N, H_out, W_out, 2]`).
/// `mode`: `0 = bilinear`, `1 = nearest`. `padding_mode`: `0 = zeros`, `1 = border`.
pub fn grid_sample_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    grid: &DenseTensor,
    mode: u64,
    padding_mode: u64,
    align_corners: bool,
) -> ComputeResult<DenseTensor> {
    if input.rank() != 4 || grid.rank() != 4 || grid.dims()[3] != 2 || input.dims()[0] != grid.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "grid_sample_2d expects input [N,C,Hi,Wi] and grid [N,Ho,Wo,2]",
        ));
    }
    let inp_c = input.contiguous(ctx)?;
    let grd_c = grid.contiguous(ctx)?;
    let io_dtype = inp_c.dtype();
    if io_dtype != ScalarDType::F32 || grd_c.dtype() != ScalarDType::F32 {
        let i32 = inp_c.cast(ctx, ScalarDType::F32)?;
        let g32 = grd_c.cast(ctx, ScalarDType::F32)?;
        let y32 = grid_sample_2d(ctx, &i32, &g32, mode, padding_mode, align_corners)?;
        return y32.cast(ctx, io_dtype);
    }

    let (n, c, ih, iw) = (inp_c.dims()[0], inp_c.dims()[1], inp_c.dims()[2], inp_c.dims()[3]);
    let (oh, ow) = (grd_c.dims()[1], grd_c.dims()[2]);
    let out = DenseTensor::allocate(ctx, &[n as i64, c as i64, oh as i64, ow as i64], ScalarDType::F32)?;
    let total = n * c * oh * ow;
    if total == 0 {
        return Ok(out);
    }

    if ctx.device_kind() == DeviceKind::CUDA {
        let kern = compile_lt_fn(ctx, "synop_grid_sample_2d_f32")?;
        let bufs: [&dyn DeviceBuffer; 3] = [inp_c.buffer(), grd_c.buffer(), out.buffer()];
        let scalars = [
            n as u64, c as u64, ih as u64, iw as u64, oh as u64, ow as u64,
            mode, padding_mode, if align_corners { 1u64 } else { 0u64 },
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let inp_ptr = inp_c.buffer().raw_ptr() as usize;
    let grd_ptr = grd_c.buffer().raw_ptr() as usize;
    let out_ptr = out.buffer().raw_ptr() as usize;
    let sample = |img: *const f32, y: isize, x: isize| -> f32 {
        let ih_i = ih as isize;
        let iw_i = iw as isize;
        if padding_mode == 1 {
            let cy = y.clamp(0, ih_i - 1) as usize;
            let cx = x.clamp(0, iw_i - 1) as usize;
            unsafe { *img.add(cy * iw + cx) }
        } else if y >= 0 && y < ih_i && x >= 0 && x < iw_i {
            unsafe { *img.add((y as usize) * iw + (x as usize)) }
        } else {
            0.0
        }
    };
    parallel_for_ctx(ctx, total, 256, move |start, end| {
        for idx in start..end {
            let x_out = idx % ow;
            let tmp = idx / ow;
            let y_out = tmp % oh;
            let tmp = tmp / oh;
            let ch = tmp % c;
            let bi = tmp / c;
            unsafe {
                let g_base = ((bi * oh + y_out) * ow + x_out) * 2;
                let gx = *(grd_ptr as *const f32).add(g_base);
                let gy = *(grd_ptr as *const f32).add(g_base + 1);
                let (ix, iy) = if align_corners {
                    (((gx + 1.0) * 0.5) * ((iw - 1) as f32), ((gy + 1.0) * 0.5) * ((ih - 1) as f32))
                } else {
                    (((gx + 1.0) * (iw as f32) - 1.0) * 0.5, ((gy + 1.0) * (ih as f32) - 1.0) * 0.5)
                };
                let img = (inp_ptr as *const f32).add((bi * c + ch) * ih * iw);
                let val = if mode == 1 {
                    sample(img, iy.round_ties_even() as isize, ix.round_ties_even() as isize)
                } else {
                    let ix_nw = ix.floor() as isize;
                    let iy_nw = iy.floor() as isize;
                    let ix_ne = ix_nw + 1;
                    let iy_sw = iy_nw + 1;
                    let nw = (ix_ne as f32 - ix) * (iy_sw as f32 - iy);
                    let ne = (ix - ix_nw as f32) * (iy_sw as f32 - iy);
                    let sw = (ix_ne as f32 - ix) * (iy - iy_nw as f32);
                    let se = (ix - ix_nw as f32) * (iy - iy_nw as f32);
                    nw * sample(img, iy_nw, ix_nw)
                        + ne * sample(img, iy_nw, ix_ne)
                        + sw * sample(img, iy_sw, ix_nw)
                        + se * sample(img, iy_sw, ix_ne)
                };
                *(out_ptr as *mut f32).add(idx) = val;
            }
        }
    });
    Ok(out)
}

/// 2D Transposed Convolution (`conv_transpose2d`):
/// `input: [N, C_in, H_in, W_in]`, `weight: [C_in, C_out, Kh, Kw]`, optional `bias: [C_out]`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    output_padding: (usize, usize),
) -> ComputeResult<DenseTensor> {
    if input.rank() != 4 || weight.rank() != 4 || input.dims()[1] != weight.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "conv_transpose2d expects input [N,Ci,Hi,Wi] and weight [Ci,Co,Kh,Kw]",
        ));
    }
    let io_dtype = input.dtype();
    if io_dtype != ScalarDType::F32 {
        let i32 = input.contiguous(ctx)?.cast(ctx, ScalarDType::F32)?;
        let w32 = weight.contiguous(ctx)?.cast(ctx, ScalarDType::F32)?;
        let b32 = match bias {
            Some(b) => Some(b.contiguous(ctx)?.cast(ctx, ScalarDType::F32)?),
            None => None,
        };
        let y32 = conv_transpose2d(ctx, &i32, &w32, b32.as_ref(), stride, padding, output_padding)?;
        return y32.cast(ctx, io_dtype);
    }
    let inp = input.contiguous(ctx)?;
    let w = weight.contiguous(ctx)?;
    let (n, ci, hi, wi) = (inp.dims()[0], inp.dims()[1], inp.dims()[2], inp.dims()[3]);
    let (co, kh, kw) = (w.dims()[1], w.dims()[2], w.dims()[3]);
    let (sh, sw) = stride;
    let (ph, pw) = padding;
    let (oph, opw) = output_padding;
    if sh == 0 || sw == 0 {
        return Err(ComputeError::InvalidArgument("conv_transpose2d: stride must be >= 1"));
    }
    let ho = (hi - 1) * sh + kh + oph - 2 * ph;
    let wo = (wi - 1) * sw + kw + opw - 2 * pw;

    // Fast path: Zero-Scratch TF32 Implicit-GEMM ConvTranspose2d (0 B col buffer, 0 permute, fused bias!)
    if ctx.device_kind() == DeviceKind::CUDA
        && ctx.allow_tf32()
        && ctx.device().capabilities().arch_profile().sm_arch >= 80
    {
        let out = DenseTensor::allocate(ctx, &[n as i64, co as i64, ho as i64, wo as i64], ScalarDType::F32)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let max_ho_cnt = ho.div_ceil(sh);
        let max_wo_cnt = wo.div_ceil(sw);
        let max_m = n * max_ho_cnt * max_wo_cnt;
        let kern = compile_lt_fn(ctx, "synop_conv_transpose2d_implicit_tf32")?;
        let bias_buf: &dyn DeviceBuffer = match bias {
            Some(b) => b.buffer(),
            None => out.buffer(),
        };
        let bufs: [&dyn DeviceBuffer; 4] = [inp.buffer(), w.buffer(), bias_buf, out.buffer()];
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
        return Ok(out);
    }

    // 1. Hardware BLAS GEMM: inp_nhwc [N*Hi*Wi, Ci] @ w_2d [Ci, Co*Kh*Kw] -> col [N*Hi*Wi, Co*Kh*Kw]
    let inp_nhwc = inp.permute_view(&[0, 2, 3, 1])?.contiguous(ctx)?;
    let inp_2d = inp_nhwc.reshape(&[(n * hi * wi) as i64, ci as i64])?;
    let w_2d = w.reshape(&[ci as i64, (co * kh * kw) as i64])?;
    let col = matmul_ex(ctx, &inp_2d, &w_2d, false, false)?;

    let out = DenseTensor::allocate(ctx, &[n as i64, co as i64, ho as i64, wo as i64], ScalarDType::F32)?;
    let total = n * co * ho * wo;
    if total == 0 {
        return Ok(out);
    }

    if ctx.device_kind() == DeviceKind::CUDA {
        let kern = compile_lt_fn(ctx, "synop_col2im_2d_gather_f32")?;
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
            &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let col_ptr = col.buffer().raw_ptr() as usize;
    let out_ptr = out.buffer().raw_ptr() as usize;
    let b_ptr = bias.map(|b| b.buffer().raw_ptr() as usize);
    let col_stride = co * kh * kw;
    parallel_for_ctx(ctx, total, 256, move |start, end| {
        for idx in start..end {
            let ow = idx % wo;
            let tmp = idx / wo;
            let oh = tmp % ho;
            let tmp = tmp / ho;
            let c_out = tmp % co;
            let bi = tmp / co;
            let mut sum = match b_ptr {
                Some(bp) => unsafe { *(bp as *const f32).add(c_out) },
                None => 0.0,
            };
            for r in 0..kh {
                let h_num = oh as isize + ph as isize - r as isize;
                if h_num < 0 || (h_num % sh as isize) != 0 {
                    continue;
                }
                let ih = (h_num / sh as isize) as usize;
                if ih >= hi {
                    continue;
                }
                for s in 0..kw {
                    let w_num = ow as isize + pw as isize - s as isize;
                    if w_num < 0 || (w_num % sw as isize) != 0 {
                        continue;
                    }
                    let iw = (w_num / sw as isize) as usize;
                    if iw >= wi {
                        continue;
                    }
                    let row = (bi * hi + ih) * wi + iw;
                    let col_c = (c_out * kh + r) * kw + s;
                    sum += unsafe { *(col_ptr as *const f32).add(row * col_stride + col_c) };
                }
            }
            unsafe { *(out_ptr as *mut f32).add(idx) = sum };
        }
    });
    Ok(out)
}

/// 3D Convolution (`conv3d`):
/// `input: [N, C_in, D, H, W]`, `weight: [C_out, C_in, Kd, Kh, Kw]`, optional `bias: [C_out]`.
pub fn conv3d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: (usize, usize, usize),
    padding: (usize, usize, usize),
) -> ComputeResult<DenseTensor> {
    if input.rank() != 5 || weight.rank() != 5 || input.dims()[1] != weight.dims()[1] {
        return Err(ComputeError::InvalidArgument(
            "conv3d expects input [N,Ci,D,H,W] and weight [Co,Ci,Kd,Kh,Kw]",
        ));
    }
    let io_dtype = input.dtype();
    if io_dtype != ScalarDType::F32 {
        let i32 = input.contiguous(ctx)?.cast(ctx, ScalarDType::F32)?;
        let w32 = weight.contiguous(ctx)?.cast(ctx, ScalarDType::F32)?;
        let b32 = match bias {
            Some(b) => Some(b.contiguous(ctx)?.cast(ctx, ScalarDType::F32)?),
            None => None,
        };
        let y32 = conv3d(ctx, &i32, &w32, b32.as_ref(), stride, padding)?;
        return y32.cast(ctx, io_dtype);
    }
    let inp = input.contiguous(ctx)?;
    let w = weight.contiguous(ctx)?;
    let (n, ci, id, ih, iw) = (inp.dims()[0], inp.dims()[1], inp.dims()[2], inp.dims()[3], inp.dims()[4]);
    let (co, kd, kh, kw) = (w.dims()[0], w.dims()[2], w.dims()[3], w.dims()[4]);
    let (sd, sh, sw) = stride;
    let (pd, ph, pw) = padding;
    let od = (id + 2 * pd - kd) / sd + 1;
    let oh = (ih + 2 * ph - kh) / sh + 1;
    let ow = (iw + 2 * pw - kw) / sw + 1;
    let spatial = od * oh * ow;
    let rows = n * spatial;
    let k_dim = ci * kd * kh * kw;

    // Fast path: Zero-Scratch TF32 Implicit-GEMM Conv3d (0 B im2col buffer, 0 epilogue transpose, fused bias!)
    if ctx.device_kind() == DeviceKind::CUDA
        && ctx.allow_tf32()
        && ctx.device().capabilities().arch_profile().sm_arch >= 80
    {
        let out = DenseTensor::allocate(ctx, &[n as i64, co as i64, od as i64, oh as i64, ow as i64], ScalarDType::F32)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let kern = compile_lt_fn(ctx, "synop_conv3d_implicit_tf32")?;
        let bias_buf: &dyn DeviceBuffer = match bias {
            Some(b) => b.buffer(),
            None => out.buffer(),
        };
        let bufs: [&dyn DeviceBuffer; 4] = [inp.buffer(), w.buffer(), bias_buf, out.buffer()];
        let scalars = [
            n as u64, ci as u64, co as u64,
            id as u64, ih as u64, iw as u64,
            od as u64, oh as u64, ow as u64,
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
        return Ok(out);
    }

    let col = DenseTensor::allocate(ctx, &[rows as i64, k_dim as i64], ScalarDType::F32)?;
    if ctx.device_kind() == DeviceKind::CUDA {
        let k_im2col = compile_lt_fn(ctx, "synop_im2col_3d_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [inp.buffer(), col.buffer()];
        let scalars = [
            n as u64, ci as u64, id as u64, ih as u64, iw as u64,
            od as u64, oh as u64, ow as u64, kd as u64, kh as u64, kw as u64,
            sd as u64, sh as u64, sw as u64, pd as u64, ph as u64, pw as u64,
        ];
        let total = rows * k_dim;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_im2col.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
    } else {
        let inp_ptr = inp.buffer().raw_ptr() as usize;
        let col_ptr = col.buffer().raw_ptr() as usize;
        parallel_for_ctx(ctx, rows, 32, move |start, end| {
            for row in start..end {
                let w_o = row % ow;
                let tr = row / ow;
                let h_o = tr % oh;
                let tr = tr / oh;
                let d_o = tr % od;
                let bi = tr / od;
                let mut col_c = 0usize;
                for c_in in 0..ci {
                    for dk in 0..kd {
                        let d_i = (d_o * sd + dk) as isize - pd as isize;
                        for hk in 0..kh {
                            let h_i = (h_o * sh + hk) as isize - ph as isize;
                            for wk in 0..kw {
                                let w_i = (w_o * sw + wk) as isize - pw as isize;
                                let val = if d_i >= 0 && d_i < id as isize && h_i >= 0 && h_i < ih as isize && w_i >= 0 && w_i < iw as isize {
                                    let in_idx = (((bi * ci + c_in) * id + d_i as usize) * ih + h_i as usize) * iw + w_i as usize;
                                    unsafe { *(inp_ptr as *const f32).add(in_idx) }
                                } else {
                                    0.0
                                };
                                unsafe { *(col_ptr as *mut f32).add(row * k_dim + col_c) = val };
                                col_c += 1;
                            }
                        }
                    }
                }
            }
        });
    }

    let w_2d = w.reshape(&[co as i64, k_dim as i64])?;
    let gemm_out = matmul_ex(ctx, &col, &w_2d, false, true)?;
    let out = DenseTensor::allocate(ctx, &[n as i64, co as i64, od as i64, oh as i64, ow as i64], ScalarDType::F32)?;
    let total_out = n * co * spatial;

    if ctx.device_kind() == DeviceKind::CUDA {
        let k_epi = compile_lt_fn(ctx, "synop_conv3d_epilogue_f32")?;
        let bias_buf: &dyn DeviceBuffer = match bias {
            Some(b) => b.buffer(),
            None => out.buffer(),
        };
        let bufs: [&dyn DeviceBuffer; 3] = [gemm_out.buffer(), bias_buf, out.buffer()];
        let scalars = [n as u64, co as u64, spatial as u64, if bias.is_some() { 1u64 } else { 0u64 }];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_epi.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(total_out.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let g_ptr = gemm_out.buffer().raw_ptr() as usize;
    let o_ptr = out.buffer().raw_ptr() as usize;
    let b_ptr = bias.map(|b| b.buffer().raw_ptr() as usize);
    parallel_for_ctx(ctx, total_out, 256, move |start, end| {
        for idx in start..end {
            let s_idx = idx % spatial;
            let tmp = idx / spatial;
            let c_out = tmp % co;
            let bi = tmp / co;
            let mut v = unsafe { *(g_ptr as *const f32).add((bi * spatial + s_idx) * co + c_out) };
            if let Some(bp) = b_ptr {
                v += unsafe { *(bp as *const f32).add(c_out) };
            }
            unsafe { *(o_ptr as *mut f32).add(idx) = v };
        }
    });
    Ok(out)
}

/// Reverses the order of elements along the specified `dims` (native CUDA + parallel CPU).
pub fn flip(ctx: &ComputeContext, x: &DenseTensor, dims: &[usize]) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    if io_dtype != ScalarDType::F32 {
        return flip(ctx, &xc.cast(ctx, ScalarDType::F32)?, dims)?.cast(ctx, io_dtype);
    }
    let rank = xc.rank();
    let mut flip_mask = 0u64;
    for &d in dims {
        if d >= rank {
            return Err(ComputeError::InvalidArgument("flip: dim out of range"));
        }
        flip_mask ^= 1u64 << d;
    }
    let shape = xc.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| shape[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    let numel = xc.numel();
    if numel == 0 {
        return Ok(out);
    }

    if ctx.device_kind() == DeviceKind::CUDA {
        let kern = compile_lt_fn(ctx, "synop_flip_nd_f32")?;
        let mut d_arr = [1u64; 8];
        for i in 0..rank {
            d_arr[i] = shape[i] as u64;
        }
        let bufs: [&dyn DeviceBuffer; 2] = [xc.buffer(), out.buffer()];
        let scalars = [
            rank as u64, numel as u64, flip_mask,
            d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4], d_arr[5], d_arr[6], d_arr[7],
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    let mut d_arr = [1usize; 8];
    for i in 0..rank {
        d_arr[i] = shape[i];
    }
    parallel_for_ctx(ctx, numel, 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_idx = 0usize;
            let mut stride = 1usize;
            for i in (0..rank).rev() {
                let dim = d_arr[i];
                let mut c = rem % dim;
                rem /= dim;
                if ((flip_mask >> i) & 1) != 0 {
                    c = (dim - 1) - c;
                }
                src_idx += c * stride;
                stride *= dim;
            }
            unsafe { *(d_ptr as *mut f32).add(idx) = *(s_ptr as *const f32).add(src_idx) };
        }
    });
    Ok(out)
}

/// Cyclically shifts elements along `dim` by `shift` (positive or negative).
pub fn roll(ctx: &ComputeContext, x: &DenseTensor, shift: isize, dim: usize) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    if io_dtype != ScalarDType::F32 {
        return roll(ctx, &xc.cast(ctx, ScalarDType::F32)?, shift, dim)?.cast(ctx, io_dtype);
    }
    let rank = xc.rank();
    if dim >= rank {
        return Err(ComputeError::InvalidArgument("roll: dim out of range"));
    }
    let shape = xc.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| shape[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    let numel = xc.numel();
    let dim_len = shape[dim];
    if numel == 0 || dim_len == 0 {
        return Ok(out);
    }
    let inner: usize = shape[dim + 1..rank].iter().product();
    let shift_pos = shift.rem_euclid(dim_len as isize) as usize;

    if ctx.device_kind() == DeviceKind::CUDA {
        let kern = compile_lt_fn(ctx, "synop_roll_dim_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [xc.buffer(), out.buffer()];
        let scalars = [numel as u64, inner as u64, dim_len as u64, shift_pos as u64];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    parallel_for_ctx(ctx, numel, 256, move |start, end| {
        for idx in start..end {
            let in_off = idx % inner;
            let tmp = idx / inner;
            let c = tmp % dim_len;
            let outer = tmp / dim_len;
            let src_c = (c + dim_len - shift_pos) % dim_len;
            unsafe { *(d_ptr as *mut f32).add(idx) = *(s_ptr as *const f32).add((outer * dim_len + src_c) * inner + in_off) };
        }
    });
    Ok(out)
}

/// Constant N-D padding (PyTorch `F.pad` convention: `pad_pairs` from last dim backwards `(left, right, top, bottom, ...)`).
pub fn pad_nd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pad: &[usize],
    value: f32,
) -> ComputeResult<DenseTensor> {
    if pad.len() % 2 != 0 {
        return Err(ComputeError::InvalidArgument("pad_nd: pad length must be even"));
    }
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    if io_dtype != ScalarDType::F32 {
        return pad_nd(ctx, &xc.cast(ctx, ScalarDType::F32)?, pad, value)?.cast(ctx, io_dtype);
    }
    let rank = xc.rank();
    let n_pad_dims = pad.len() / 2;
    if n_pad_dims > rank || rank > 4 {
        return Err(ComputeError::InvalidArgument("pad_nd: supports rank <= 4 and pad pairs <= rank"));
    }
    let in_dims = xc.dims();
    let mut pb = [0usize; 4];
    let mut od = [1usize; 4];
    let mut id = [1usize; 4];
    for i in 0..rank {
        id[i] = in_dims[i];
        od[i] = in_dims[i];
    }
    for p in 0..n_pad_dims {
        let d = rank - 1 - p;
        let left = pad[p * 2];
        let right = pad[p * 2 + 1];
        pb[d] = left;
        od[d] = in_dims[d] + left + right;
    }
    let out_dims: Vec<i64> = (0..rank).map(|i| od[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    let out_numel = out.numel();
    if out_numel == 0 {
        return Ok(out);
    }

    if ctx.device_kind() == DeviceKind::CUDA {
        // Fast path: 4D spatial NCHW pad with 0 integer divisions!
        if rank == 4 && pb[0] == 0 && pb[1] == 0 && od[0] == id[0] && od[1] == id[1] {
            let nc = id[0] * id[1];
            let kern = compile_lt_fn(ctx, "synop_pad_nchw_3d_f32")?;
            let bufs: [&dyn DeviceBuffer; 2] = [xc.buffer(), out.buffer()];
            let scalars = [
                nc as u64, id[2] as u64, id[3] as u64, od[2] as u64, od[3] as u64,
                pb[2] as u64, pb[3] as u64, value.to_bits() as u64,
            ];
            let grid = LaunchGrid::new_3d(
                [od[3].div_ceil(32) as u32, od[2].div_ceil(8) as u32, nc as u32],
                [32, 8, 1],
                0,
            );
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            return Ok(out);
        }
        let kern = compile_lt_fn(ctx, "synop_pad_4d_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [xc.buffer(), out.buffer()];
        let scalars = [
            rank as u64, out_numel as u64, value.to_bits() as u64,
            id[0] as u64, id[1] as u64, id[2] as u64, id[3] as u64,
            od[0] as u64, od[1] as u64, od[2] as u64, od[3] as u64,
            pb[0] as u64, pb[1] as u64, pb[2] as u64, pb[3] as u64,
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(out_numel.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    parallel_for_ctx(ctx, out_numel, 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_idx = 0usize;
            let mut src_stride = 1usize;
            let mut in_bounds = true;
            for i in (0..rank).rev() {
                let c = rem % od[i];
                rem /= od[i];
                if c < pb[i] || c >= pb[i] + id[i] {
                    in_bounds = false;
                } else {
                    src_idx += (c - pb[i]) * src_stride;
                }
                src_stride *= id[i];
            }
            let v = if in_bounds {
                unsafe { *(s_ptr as *const f32).add(src_idx) }
            } else {
                value
            };
            unsafe { *(d_ptr as *mut f32).add(idx) = v };
        }
    });
    Ok(out)
}
