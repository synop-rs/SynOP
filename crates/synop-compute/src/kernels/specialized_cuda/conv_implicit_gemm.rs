//! Zero-Scratch TF32 Implicit-GEMM (`ldmatrix.x4` + 2-stage `cp.async` double-buffering +
//! `BN=64` / `64x32` warp tiling + coalesced SMEM epilogue + zero-division K-loop)
//! and strict-FP32 BLAS-backed CUDA kernels for `conv_transpose2d` and `conv3d` forward.

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::ops::matmul_ex;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CONV_IMPLICIT_GEMM_BODY_SRC: &str = r#"
__device__ __forceinline__ int swz16(int row, int col) {
    return (col & 3) | (((col >> 2) ^ ((row >> 1) & 3)) << 2);
}

// 1. Zero-Scratch TF32 Implicit-GEMM ConvTranspose2d (BM=64, BN=64, BK=16, 4 warps = 2x2, true 2-stage overlap + ldmatrix.x4)
__global__ void synop_conv_transpose2d_implicit_tf32_64x64(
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
    unsigned int co_base = blockIdx.y * 64U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int r_start = (unsigned int)(((int)ph_y + ph) % (int)sh + (int)sh) % sh;
    unsigned int s_start = (unsigned int)(((int)ph_x + pw) % (int)sw + (int)sw) % sw;
    unsigned int nr = (kh > r_start) ? ((kh - 1U - r_start) / sh + 1U) : 0U;
    unsigned int ns = (kw > s_start) ? ((kw - 1U - s_start) / sw + 1U) : 0U;
    unsigned int n_taps = nr * ns;
    unsigned int k_total = ci * n_taps;
    if (k_total == 0U) return;

    int ih_bias = ((int)ph_y + ph - (int)r_start) / (int)sh;
    int iw_bias = ((int)ph_x + pw - (int)s_start) / (int)sw;

    __shared__ float sm_a[2][64][16];
    __shared__ float sm_b[2][64][16];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wm = warp_id >> 1;
    int wn = warp_id & 1;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    int load_mn = lane;
    int load_k0 = warp_id * 4;
    unsigned int row_bi[2];
    int row_bih[2], row_biw[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned int m_idx = m_base + (unsigned int)(p * 32 + load_mn);
        if (m_idx < m_total) {
            unsigned int t1 = m_idx / wo_cnt;
            unsigned int wx = m_idx - t1 * wo_cnt;
            unsigned int bi = t1 / ho_cnt;
            unsigned int wy = t1 - bi * ho_cnt;
            row_bi[p] = bi;
            row_bih[p] = (int)wy + ih_bias;
            row_biw[p] = (int)wx + iw_bias;
        } else {
            row_bi[p] = n;
            row_bih[p] = 0;
            row_biw[p] = 0;
        }
    }

    auto load_tile = [&](unsigned int k_base, int stage) {
        unsigned int k_ci[4], k_ir[4], k_is[4];
        bool k_ok[4];
        unsigned int k0 = k_base + (unsigned int)load_k0;
        unsigned int cur_ci = 0U, cur_ir = 0U, cur_is = 0U;
        if (k0 < k_total) {
            cur_ci = k0 / n_taps;
            unsigned int tap = k0 - cur_ci * n_taps;
            cur_ir = tap / ns;
            cur_is = tap - cur_ir * ns;
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k_ok[kk] = (k0 + (unsigned int)kk) < k_total;
            k_ci[kk] = cur_ci; k_ir[kk] = cur_ir; k_is[kk] = cur_is;
            cur_is += 1U;
            if (cur_is == ns) {
                cur_is = 0U; cur_ir += 1U;
                if (cur_ir == nr) { cur_ir = 0U; cur_ci += 1U; }
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int mr = p * 32 + load_mn;
            unsigned int bi = row_bi[p];
            int bih = row_bih[p];
            int biw = row_biw[p];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float val = 0.0f;
                if (k_ok[kk] && bi < n) {
                    int ih = bih - (int)k_ir[kk];
                    int iw = biw - (int)k_is[kk];
                    if ((unsigned int)ih < hi && (unsigned int)iw < wi) {
                        val = input[((bi * ci + k_ci[kk]) * hi + (unsigned int)ih) * wi + (unsigned int)iw];
                    }
                }
                sm_a[stage][mr][swz16(mr, load_k0 + kk)] = val;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int nr_loc = p * 32 + load_mn;
            unsigned int c_out = co_base + (unsigned int)nr_loc;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float wv = 0.0f;
                if (k_ok[kk] && c_out < co) {
                    unsigned int r_tap = r_start + k_ir[kk] * sh;
                    unsigned int s_tap = s_start + k_is[kk] * sw;
                    wv = weight[((k_ci[kk] * co + c_out) * kh + r_tap) * kw + s_tap];
                }
                sm_b[stage][nr_loc][swz16(nr_loc, load_k0 + kk)] = wv;
            }
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    load_tile(0U, 0);
    __syncthreads();

    int cur_stage = 0;
    for (unsigned int k_base = 0U; k_base < k_total; k_base += 16U) {
        int next_stage = cur_stage ^ 1;
        unsigned int next_k = k_base + 16U;

        // Overlap: prefetch next_stage into separate SMEM buffer BEFORE MMA on cur_stage!
        if (next_k < k_total) {
            load_tile(next_k, next_stage);
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 16; k_sub += 8) {
            unsigned int a_f[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m_loc = wm * 32 + mt * 16 + (lane & 15);
                int k_loc = k_sub + ((lane >> 4) << 2);
                synop_ldmatrix_x4(
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    &sm_a[cur_stage][m_loc][swz16(m_loc, k_loc)]
                );
            }
            unsigned int b_f[4][2];
            #pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                int n_loc = wn * 32 + ng * 16 + ((lane >> 4) << 3) + (lane & 7);
                int k_loc = k_sub + (((lane >> 3) & 1) << 2);
                synop_ldmatrix_x4(
                    b_f[ng * 2][0], b_f[ng * 2][1], b_f[ng * 2 + 1][0], b_f[ng * 2 + 1][1],
                    &sm_b[cur_stage][n_loc][swz16(n_loc, k_loc)]
                );
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    synop_mma_m16n8k8_tf32(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                        b_f[nt][0], b_f[nt][1],
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]
                    );
                }
            }
        }

        if (next_k < k_total) {
            __syncthreads();
            cur_stage = next_stage;
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        unsigned int out_m0 = m_base + (unsigned int)(wm * 32 + mt * 16 + group_id);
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
                unsigned int c0 = co_base + (unsigned int)(wn * 32 + nt * 8 + t_in_g * 2);
                if (c0 < co) out[((bi * co + c0) * ho + oh) * wo + ow] = acc[mt][nt][0] + (has_bias ? bias[c0] : 0.0f);
                if (c0 + 1U < co) out[((bi * co + c0 + 1U) * ho + oh) * wo + ow] = acc[mt][nt][1] + (has_bias ? bias[c0 + 1U] : 0.0f);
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
                unsigned int c0 = co_base + (unsigned int)(wn * 32 + nt * 8 + t_in_g * 2);
                if (c0 < co) out[((bi * co + c0) * ho + oh) * wo + ow] = acc[mt][nt][2] + (has_bias ? bias[c0] : 0.0f);
                if (c0 + 1U < co) out[((bi * co + c0 + 1U) * ho + oh) * wo + ow] = acc[mt][nt][3] + (has_bias ? bias[c0 + 1U] : 0.0f);
            }
        }
    }
}

// 2a. Zero-Scratch TF32 Implicit-GEMM Conv3d (BM=128, BN=32, BK=16, 8 warps=256 threads, 4x2 warp tile, LDG->MMA->STS + Split-K)
__global__ void synop_conv3d_implicit_tf32_128x32(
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
    unsigned long long has_bias,
    unsigned long long split_k_u
) {
    unsigned int n = (unsigned int)n_u, ci = (unsigned int)ci_u, co = (unsigned int)co_u;
    unsigned int id = (unsigned int)id_u, ih = (unsigned int)ih_u, iw = (unsigned int)iw_u;
    unsigned int od = (unsigned int)od_u, oh = (unsigned int)oh_u, ow = (unsigned int)ow_u;
    unsigned int kd = (unsigned int)kd_u, kh = (unsigned int)kh_u, kw = (unsigned int)kw_u;
    unsigned int sd = (unsigned int)sd_u, sh = (unsigned int)sh_u, sw = (unsigned int)sw_u;
    int pd = (int)pd_u, ph = (int)ph_u, pw = (int)pw_u;
    unsigned int split_k = (unsigned int)split_k_u;

    unsigned int spatial = od * oh * ow;
    unsigned int m_total = n * spatial;
    unsigned int m_base = blockIdx.x * 128U;
    unsigned int co_base = blockIdx.y * 32U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int k_total = ci * kd * kh * kw;
    unsigned int k_tiles = (k_total + 15U) >> 4;
    unsigned int tiles_per_split = (k_tiles + split_k - 1U) / split_k;
    unsigned int k_start = (blockIdx.z * tiles_per_split) << 4;
    unsigned int k_end = ((blockIdx.z + 1U) * tiles_per_split) << 4;
    if (k_end > k_total) k_end = k_total;
    if (k_start >= k_end) return;

    bool k_vec4 = ((k_total & 3U) == 0U);

    union {
        struct {
            float a[2][128][16];
            float b[2][32][16];
        } ab;
        float epi[32][129];
    } __shared__ sm;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wm = warp_id >> 1;    // 0..3 (32 M rows/warp -> 128 M)
    int wn = warp_id & 1;     // 0..1 (16 N cols/warp -> 32 N)
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    // 8 warps load 128x16 A: (warp_id >> 2) picks M half (0 or 64), (warp_id & 3) picks K4 (0,4,8,12) -> 2x4 = 8 floats/thread!
    int load_m_base = (warp_id >> 2) * 64 + lane;
    int load_k0 = (warp_id & 3) * 4;
    unsigned int row_bi[2];
    int row_bd[2], row_bh[2], row_bw[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned int m_idx = m_base + (unsigned int)(load_m_base + p * 32);
        if (m_idx < m_total) {
            unsigned int t1 = m_idx / ow;
            unsigned int w_o = m_idx - t1 * ow;
            unsigned int t2 = t1 / oh;
            unsigned int h_o = t1 - t2 * oh;
            unsigned int bi = t2 / od;
            unsigned int d_o = t2 - bi * od;
            row_bi[p] = bi;
            row_bd[p] = (int)(d_o * sd) - pd;
            row_bh[p] = (int)(h_o * sh) - ph;
            row_bw[p] = (int)(w_o * sw) - pw;
        } else {
            row_bi[p] = n; row_bd[p] = 0; row_bh[p] = 0; row_bw[p] = 0;
        }
    }

    auto issue_b = [&](unsigned int k_base, int stage) {
        if (tid < 128) {
            int b_n = tid >> 2;
            int b_cg = tid & 3;
            unsigned int c_out = co_base + (unsigned int)b_n;
            unsigned int k_col = k_base + (unsigned int)(b_cg * 4);
            int dst_c = (b_cg ^ ((b_n >> 1) & 3)) << 2;
            if (k_vec4) {
                bool ok = (c_out < co) && (k_col < k_end);
                const float* gptr = weight + (unsigned long long)(ok ? c_out : 0U) * (unsigned long long)k_total + (unsigned long long)(ok ? k_col : 0U);
                synop_cp_async_16b_zero(&sm.ab.b[stage][b_n][dst_c], gptr, ok);
            } else {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    unsigned int ki = k_col + (unsigned int)kk;
                    sm.ab.b[stage][b_n][dst_c + kk] = (c_out < co && ki < k_end)
                        ? weight[(unsigned long long)c_out * (unsigned long long)k_total + (unsigned long long)ki]
                        : 0.0f;
                }
            }
        }
        synop_cp_async_commit();
    };

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    unsigned int in_hw = ih * iw;
    unsigned int in_dhw = id * in_hw;
    unsigned int row_bi_off[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        row_bi_off[p] = row_bi[p] * ci * in_dhw;
    }

    unsigned int s12_t = 12U / kw;
    unsigned int s12_wk = 12U - s12_t * kw;
    unsigned int s12_t2 = s12_t / kh;
    unsigned int s12_hk = s12_t - s12_t2 * kh;
    unsigned int s12_ci = s12_t2 / kd;
    unsigned int s12_dk = s12_t2 - s12_ci * kd;

    unsigned int cur_k = k_start + (unsigned int)load_k0;
    unsigned int cur_ci = 0U, cur_dk = 0U, cur_hk = 0U, cur_wk = 0U;
    if (cur_k < k_end) {
        unsigned int tc = cur_k / kw;
        cur_wk = cur_k - tc * kw;
        unsigned int tc2 = tc / kh;
        cur_hk = tc - tc2 * kh;
        cur_ci = tc2 / kd;
        cur_dk = tc2 - cur_ci * kd;
    }

    auto prefetch_a_regs = [&](float reg_a[2][4]) {
        unsigned int k_ci_off[4], k_dk[4], k_hk[4], k_wk[4];
        bool k_ok[4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k_ok[kk] = (cur_k + (unsigned int)kk) < k_end;
            k_ci_off[kk] = cur_ci * in_dhw;
            k_dk[kk] = cur_dk; k_hk[kk] = cur_hk; k_wk[kk] = cur_wk;
            cur_wk += 1U;
            if (cur_wk == kw) {
                cur_wk = 0U; cur_hk += 1U;
                if (cur_hk == kh) {
                    cur_hk = 0U; cur_dk += 1U;
                    if (cur_dk == kd) { cur_dk = 0U; cur_ci += 1U; }
                }
            }
        }
        cur_k += 16U;
        cur_wk += s12_wk; if (cur_wk >= kw) { cur_wk -= kw; cur_hk += 1U; }
        cur_hk += s12_hk; if (cur_hk >= kh) { cur_hk -= kh; cur_dk += 1U; }
        cur_dk += s12_dk; if (cur_dk >= kd) { cur_dk -= kd; cur_ci += 1U; }
        cur_ci += s12_ci;

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            unsigned int bi_off = row_bi_off[p];
            bool bi_ok = row_bi[p] < n;
            int bd = row_bd[p], bh = row_bh[p], bw = row_bw[p];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float val = 0.0f;
                if (k_ok[kk] && bi_ok) {
                    int d_i = bd + (int)k_dk[kk];
                    int h_i = bh + (int)k_hk[kk];
                    int w_i = bw + (int)k_wk[kk];
                    if ((unsigned int)d_i < id && (unsigned int)h_i < ih && (unsigned int)w_i < iw) {
                        val = input[bi_off + k_ci_off[kk] + (unsigned int)d_i * in_hw + (unsigned int)h_i * iw + (unsigned int)w_i];
                    }
                }
                reg_a[p][kk] = val;
            }
        }
    };

    auto store_a_regs = [&](const float reg_a[2][4], int stage) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int mr = load_m_base + p * 32;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                sm.ab.a[stage][mr][swz16(mr, load_k0 + kk)] = reg_a[p][kk];
            }
        }
    };

    float reg_a[2][4];
    issue_b(k_start, 0);
    prefetch_a_regs(reg_a);
    store_a_regs(reg_a, 0);
    synop_cp_async_wait_0();
    __syncthreads();

    int cur_stage = 0;
    for (unsigned int k_base = k_start; k_base < k_end; k_base += 16U) {
        int next_stage = cur_stage ^ 1;
        unsigned int next_k = k_base + 16U;
        if (next_k < k_end) {
            issue_b(next_k, next_stage);
            prefetch_a_regs(reg_a);
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 16; k_sub += 8) {
            unsigned int a_f[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m_loc = wm * 32 + mt * 16 + (lane & 15);
                int k_loc = k_sub + ((lane >> 4) << 2);
                synop_ldmatrix_x4(
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    &sm.ab.a[cur_stage][m_loc][swz16(m_loc, k_loc)]
                );
            }
            unsigned int b0_0, b1_0, b0_1, b1_1;
            int n_loc = wn * 16 + ((lane >> 4) << 3) + (lane & 7);
            int k_loc = k_sub + (((lane >> 3) & 1) << 2);
            synop_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b[cur_stage][n_loc][swz16(n_loc, k_loc)]);

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                synop_mma_m16n8k8_tf32(
                    acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    b0_0, b1_0,
                    acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3]
                );
                synop_mma_m16n8k8_tf32(
                    acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    b0_1, b1_1,
                    acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3]
                );
            }
        }

        if (next_k < k_end) {
            store_a_regs(reg_a, next_stage);
            synop_cp_async_wait_0();
            __syncthreads();
            cur_stage = next_stage;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m0 = wm * 32 + mt * 16 + group_id;
        int m1 = m0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int c0 = wn * 16 + nt * 8 + t_in_g * 2;
            sm.epi[c0][m0] = acc[mt][nt][0];
            sm.epi[c0 + 1][m0] = acc[mt][nt][1];
            sm.epi[c0][m1] = acc[mt][nt][2];
            sm.epi[c0 + 1][m1] = acc[mt][nt][3];
        }
    }
    __syncthreads();

    // 8 warps = 256 threads: warp_id >> 2 picks M half (0 or 64), warp_id & 3 picks channel stride 4
    unsigned int epi_base[2];
    bool epi_ok[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned int m_abs = m_base + (unsigned int)(load_m_base + p * 32);
        epi_ok[p] = m_abs < m_total;
        if (epi_ok[p]) {
            unsigned int bi = m_abs / spatial;
            unsigned int s_idx = m_abs - bi * spatial;
            epi_base[p] = bi * co * spatial + s_idx;
        } else {
            epi_base[p] = 0U;
        }
    }
    bool add_b = (has_bias != 0ULL) && (blockIdx.z == 0U);
    for (int ch_off = (warp_id & 3); ch_off < 32; ch_off += 4) {
        unsigned int c_abs = co_base + (unsigned int)ch_off;
        if (c_abs >= co) continue;
        float bv = add_b ? bias[c_abs] : 0.0f;
        unsigned int c_off = c_abs * spatial;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (epi_ok[p]) {
                float v = sm.epi[ch_off][load_m_base + p * 32] + bv;
                if (split_k == 1U) {
                    out[epi_base[p] + c_off] = v;
                } else {
                    atomicAdd(&out[epi_base[p] + c_off], v);
                }
            }
        }
    }
}

// 2b. Zero-Scratch TF32 Implicit-GEMM Conv3d (BM=128, BN=64, BK=16, 8 warps=256 threads, 4x2 warp tile, LDG->MMA->STS + Split-K)
__global__ void synop_conv3d_implicit_tf32_128x64(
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
    unsigned long long has_bias,
    unsigned long long split_k_u
) {
    unsigned int n = (unsigned int)n_u, ci = (unsigned int)ci_u, co = (unsigned int)co_u;
    unsigned int id = (unsigned int)id_u, ih = (unsigned int)ih_u, iw = (unsigned int)iw_u;
    unsigned int od = (unsigned int)od_u, oh = (unsigned int)oh_u, ow = (unsigned int)ow_u;
    unsigned int kd = (unsigned int)kd_u, kh = (unsigned int)kh_u, kw = (unsigned int)kw_u;
    unsigned int sd = (unsigned int)sd_u, sh = (unsigned int)sh_u, sw = (unsigned int)sw_u;
    int pd = (int)pd_u, ph = (int)ph_u, pw = (int)pw_u;
    unsigned int split_k = (unsigned int)split_k_u;

    unsigned int spatial = od * oh * ow;
    unsigned int m_total = n * spatial;
    unsigned int m_base = blockIdx.x * 128U;
    unsigned int co_base = blockIdx.y * 64U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int k_total = ci * kd * kh * kw;
    unsigned int k_tiles = (k_total + 15U) >> 4;
    unsigned int tiles_per_split = (k_tiles + split_k - 1U) / split_k;
    unsigned int k_start = (blockIdx.z * tiles_per_split) << 4;
    unsigned int k_end = ((blockIdx.z + 1U) * tiles_per_split) << 4;
    if (k_end > k_total) k_end = k_total;
    if (k_start >= k_end) return;

    bool k_vec4 = ((k_total & 3U) == 0U);

    union {
        struct {
            float a[2][128][16];
            float b[2][64][16];
        } ab;
        float epi[32][129];
    } __shared__ sm;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wm = warp_id >> 1; // 0..3 (32 M/warp -> 128 M)
    int wn = warp_id & 1;  // 0..1 (32 N/warp -> 64 N)
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    int load_m_base = (warp_id >> 2) * 64 + lane;
    int load_k0 = (warp_id & 3) * 4;
    unsigned int row_bi[2];
    int row_bd[2], row_bh[2], row_bw[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned int m_idx = m_base + (unsigned int)(load_m_base + p * 32);
        if (m_idx < m_total) {
            unsigned int t1 = m_idx / ow;
            unsigned int w_o = m_idx - t1 * ow;
            unsigned int t2 = t1 / oh;
            unsigned int h_o = t1 - t2 * oh;
            unsigned int bi = t2 / od;
            unsigned int d_o = t2 - bi * od;
            row_bi[p] = bi;
            row_bd[p] = (int)(d_o * sd) - pd;
            row_bh[p] = (int)(h_o * sh) - ph;
            row_bw[p] = (int)(w_o * sw) - pw;
        } else {
            row_bi[p] = n; row_bd[p] = 0; row_bh[p] = 0; row_bw[p] = 0;
        }
    }

    auto issue_b = [&](unsigned int k_base, int stage) {
        // 256 threads = 64 N rows * 4 k-vec4 chunks -> EXACTLY 1 cp.async 16B per thread!
        int b_n = tid >> 2;
        int b_cg = tid & 3;
        unsigned int c_out = co_base + (unsigned int)b_n;
        unsigned int k_col = k_base + (unsigned int)(b_cg * 4);
        int dst_c = (b_cg ^ ((b_n >> 1) & 3)) << 2;
        if (k_vec4) {
            bool ok = (c_out < co) && (k_col < k_end);
            const float* gptr = weight + (unsigned long long)(ok ? c_out : 0U) * (unsigned long long)k_total + (unsigned long long)(ok ? k_col : 0U);
            synop_cp_async_16b_zero(&sm.ab.b[stage][b_n][dst_c], gptr, ok);
        } else {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                unsigned int ki = k_col + (unsigned int)kk;
                sm.ab.b[stage][b_n][dst_c + kk] = (c_out < co && ki < k_end)
                    ? weight[(unsigned long long)c_out * (unsigned long long)k_total + (unsigned long long)ki]
                    : 0.0f;
            }
        }
        synop_cp_async_commit();
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    unsigned int in_hw = ih * iw;
    unsigned int in_dhw = id * in_hw;
    unsigned int row_bi_off[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        row_bi_off[p] = row_bi[p] * ci * in_dhw;
    }

    unsigned int s12_t = 12U / kw;
    unsigned int s12_wk = 12U - s12_t * kw;
    unsigned int s12_t2 = s12_t / kh;
    unsigned int s12_hk = s12_t - s12_t2 * kh;
    unsigned int s12_ci = s12_t2 / kd;
    unsigned int s12_dk = s12_t2 - s12_ci * kd;

    unsigned int cur_k = k_start + (unsigned int)load_k0;
    unsigned int cur_ci = 0U, cur_dk = 0U, cur_hk = 0U, cur_wk = 0U;
    if (cur_k < k_end) {
        unsigned int tc = cur_k / kw;
        cur_wk = cur_k - tc * kw;
        unsigned int tc2 = tc / kh;
        cur_hk = tc - tc2 * kh;
        cur_ci = tc2 / kd;
        cur_dk = tc2 - cur_ci * kd;
    }

    auto prefetch_a_regs = [&](float reg_a[2][4]) {
        unsigned int k_ci_off[4], k_dk[4], k_hk[4], k_wk[4];
        bool k_ok[4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            k_ok[kk] = (cur_k + (unsigned int)kk) < k_end;
            k_ci_off[kk] = cur_ci * in_dhw;
            k_dk[kk] = cur_dk; k_hk[kk] = cur_hk; k_wk[kk] = cur_wk;
            cur_wk += 1U;
            if (cur_wk == kw) {
                cur_wk = 0U; cur_hk += 1U;
                if (cur_hk == kh) {
                    cur_hk = 0U; cur_dk += 1U;
                    if (cur_dk == kd) { cur_dk = 0U; cur_ci += 1U; }
                }
            }
        }
        cur_k += 16U;
        cur_wk += s12_wk; if (cur_wk >= kw) { cur_wk -= kw; cur_hk += 1U; }
        cur_hk += s12_hk; if (cur_hk >= kh) { cur_hk -= kh; cur_dk += 1U; }
        cur_dk += s12_dk; if (cur_dk >= kd) { cur_dk -= kd; cur_ci += 1U; }
        cur_ci += s12_ci;

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            unsigned int bi_off = row_bi_off[p];
            bool bi_ok = row_bi[p] < n;
            int bd = row_bd[p], bh = row_bh[p], bw = row_bw[p];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float val = 0.0f;
                if (k_ok[kk] && bi_ok) {
                    int d_i = bd + (int)k_dk[kk];
                    int h_i = bh + (int)k_hk[kk];
                    int w_i = bw + (int)k_wk[kk];
                    if ((unsigned int)d_i < id && (unsigned int)h_i < ih && (unsigned int)w_i < iw) {
                        val = input[bi_off + k_ci_off[kk] + (unsigned int)d_i * in_hw + (unsigned int)h_i * iw + (unsigned int)w_i];
                    }
                }
                reg_a[p][kk] = val;
            }
        }
    };

    auto store_a_regs = [&](const float reg_a[2][4], int stage) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int mr = load_m_base + p * 32;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                sm.ab.a[stage][mr][swz16(mr, load_k0 + kk)] = reg_a[p][kk];
            }
        }
    };

    float reg_a[2][4];
    issue_b(k_start, 0);
    prefetch_a_regs(reg_a);
    store_a_regs(reg_a, 0);
    synop_cp_async_wait_0();
    __syncthreads();

    int cur_stage = 0;
    for (unsigned int k_base = k_start; k_base < k_end; k_base += 16U) {
        int next_stage = cur_stage ^ 1;
        unsigned int next_k = k_base + 16U;
        if (next_k < k_end) {
            issue_b(next_k, next_stage);
            prefetch_a_regs(reg_a);
        }

        #pragma unroll
        for (int k_sub = 0; k_sub < 16; k_sub += 8) {
            unsigned int a_f[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m_loc = wm * 32 + mt * 16 + (lane & 15);
                int k_loc = k_sub + ((lane >> 4) << 2);
                synop_ldmatrix_x4(
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    &sm.ab.a[cur_stage][m_loc][swz16(m_loc, k_loc)]
                );
            }
            unsigned int b_f[4][2];
            #pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                int n_loc = wn * 32 + ng * 16 + ((lane >> 4) << 3) + (lane & 7);
                int k_loc = k_sub + (((lane >> 3) & 1) << 2);
                synop_ldmatrix_x4(
                    b_f[ng * 2][0], b_f[ng * 2][1], b_f[ng * 2 + 1][0], b_f[ng * 2 + 1][1],
                    &sm.ab.b[cur_stage][n_loc][swz16(n_loc, k_loc)]
                );
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    synop_mma_m16n8k8_tf32(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                        b_f[nt][0], b_f[nt][1],
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]
                    );
                }
            }
        }

        if (next_k < k_end) {
            store_a_regs(reg_a, next_stage);
            synop_cp_async_wait_0();
            __syncthreads();
            cur_stage = next_stage;
        }
    }

    // 2-pass coalesced SMEM epilogue (32 channels/pass -> keeps SMEM at 24 KiB!)
    unsigned int epi_base[2];
    bool epi_ok[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        unsigned int m_abs = m_base + (unsigned int)(load_m_base + p * 32);
        epi_ok[p] = m_abs < m_total;
        if (epi_ok[p]) {
            unsigned int bi = m_abs / spatial;
            unsigned int s_idx = m_abs - bi * spatial;
            epi_base[p] = bi * co * spatial + s_idx;
        } else {
            epi_base[p] = 0U;
        }
    }
    bool add_b = (has_bias != 0ULL) && (blockIdx.z == 0U);
    #pragma unroll
    for (int n_half = 0; n_half < 2; ++n_half) {
        __syncthreads();
        if (wn == n_half) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m0 = wm * 32 + mt * 16 + group_id;
                int m1 = m0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c0 = nt * 8 + t_in_g * 2;
                    sm.epi[c0][m0] = acc[mt][nt][0];
                    sm.epi[c0 + 1][m0] = acc[mt][nt][1];
                    sm.epi[c0][m1] = acc[mt][nt][2];
                    sm.epi[c0 + 1][m1] = acc[mt][nt][3];
                }
            }
        }
        __syncthreads();
        for (int ch_off = (warp_id & 3); ch_off < 32; ch_off += 4) {
            unsigned int c_abs = co_base + (unsigned int)(n_half * 32 + ch_off);
            if (c_abs >= co) continue;
            float bv = add_b ? bias[c_abs] : 0.0f;
            unsigned int c_off = c_abs * spatial;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (epi_ok[p]) {
                    float v = sm.epi[ch_off][load_m_base + p * 32] + bv;
                    if (split_k == 1U) {
                        out[epi_base[p] + c_off] = v;
                    } else {
                        atomicAdd(&out[epi_base[p] + c_off], v);
                    }
                }
            }
        }
    }
}

// 2c. Ultra-fast NCDHW W-contiguous cp.async 16B (Input + Weight) BK=24 Conv3d (kw==3, sw==1, ow%32==0, iw%4==0, pw<=2)
//     BM=128, BN=32 (8 warps=256 threads, 4x2 warp tile), 10 KiB sm_in + 7 KiB sm_b = 17 KiB SMEM!
__global__ void synop_conv3d_kw3_cpasync_128x32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n_u, unsigned long long ci_u, unsigned long long co_u,
    unsigned long long id_u, unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long od_u, unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long kd_u, unsigned long long kh_u,
    unsigned long long sd_u, unsigned long long sh_u,
    unsigned long long pd_u, unsigned long long ph_u, unsigned long long pw_u,
    unsigned long long has_bias,
    unsigned long long split_k_u
) {
    unsigned int n = (unsigned int)n_u, ci = (unsigned int)ci_u, co = (unsigned int)co_u;
    unsigned int id = (unsigned int)id_u, ih = (unsigned int)ih_u, iw = (unsigned int)iw_u;
    unsigned int od = (unsigned int)od_u, oh = (unsigned int)oh_u, ow = (unsigned int)ow_u;
    unsigned int kd = (unsigned int)kd_u, kh = (unsigned int)kh_u;
    unsigned int sd = (unsigned int)sd_u, sh = (unsigned int)sh_u;
    int pd = (int)pd_u, ph = (int)ph_u, pw = (int)pw_u;
    unsigned int split_k = (unsigned int)split_k_u;

    unsigned int spatial = od * oh * ow;
    unsigned int m_total = n * spatial;
    unsigned int m_base = blockIdx.x * 128U;
    unsigned int co_base = blockIdx.y * 32U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int total_slices = ci * kd * kh;
    unsigned int k_total = total_slices * 3U;
    unsigned int slice_tiles = (total_slices + 7U) >> 3;
    unsigned int tiles_per_split = (slice_tiles + split_k - 1U) / split_k;
    unsigned int s_start = (blockIdx.z * tiles_per_split) << 3;
    unsigned int s_end = ((blockIdx.z + 1U) * tiles_per_split) << 3;
    if (s_end > total_slices) s_end = total_slices;
    if (s_start >= s_end) return;

    union {
        struct {
            float in_buf[3][8][4][44]; // 33,792 B (3-stage cp.async, 0 bank conflicts!)
            float b_buf[3][32][28];    // 10,752 B -> Total 44,544 B (43.5 KiB, 2 blocks/SM!)
        } ab;
        float epi[32][128];            // 16,384 B (16B aligned for float4 STG.128 epilogue!)
    } __shared__ sm;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..7
    int lane = tid & 31;
    int wm = warp_id >> 1;    // 0..3 (row-group 0..3 -> 32 W pixels each)
    int wn = warp_id & 1;     // 0..1 (16 N cols/warp)
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    unsigned int in_hw = ih * iw;
    unsigned int in_dhw = id * in_hw;

    // Precompute the 4 uniform row-group descriptors (each owns 32 consecutive W pixels!)
    unsigned int r_bi[4], r_bi_off[4], r_wbase[4];
    int r_bd[4], r_bh[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int m_row = m_base + (unsigned int)(r * 32);
        if (m_row < m_total) {
            unsigned int t1 = m_row / ow;
            r_wbase[r] = m_row - t1 * ow;
            unsigned int t2 = t1 / oh;
            unsigned int h_o = t1 - t2 * oh;
            unsigned int bi = t2 / od;
            unsigned int d_o = t2 - bi * od;
            r_bi[r] = bi;
            r_bi_off[r] = bi * ci * in_dhw;
            r_bd[r] = (int)(d_o * sd) - pd;
            r_bh[r] = (int)(h_o * sh) - ph;
        } else {
            r_bi[r] = n; r_bi_off[r] = 0U; r_wbase[r] = 0U; r_bd[r] = 0; r_bh[r] = 0;
        }
    }

    // Zero-division slice coordinate iterator for warp_id (step by 8 slices)
    unsigned int s8_t = 8U / kh;
    unsigned int s8_hk = 8U - s8_t * kh;
    unsigned int s8_ci = s8_t / kd;
    unsigned int s8_dk = s8_t - s8_ci * kd;

    unsigned int w_slice = s_start + (unsigned int)warp_id;
    unsigned int w_ci = 0U, w_dk = 0U, w_hk = 0U;
    if (w_slice < s_end) {
        unsigned int t = w_slice / kh;
        w_hk = w_slice - t * kh;
        w_ci = t / kd;
        w_dk = t - w_ci * kd;
    }

    int load_r = lane >> 3;      // 0..3
    int load_j = lane & 7;       // 0..7 (8 float4s = 32 W pixels)

    // Halo loader: when pw <= 1, only 2 slots (-1, +32 -> indices 3, 36) are ever read (tid < 64)!
    bool halo_2slot = (pw <= 1);
    int halo_threads = halo_2slot ? 64 : 128;
    int h_s = halo_2slot ? (tid >> 3) : (tid >> 4);
    int h_r = halo_2slot ? ((tid >> 1) & 3) : ((tid >> 2) & 3);
    int h_slot = halo_2slot ? (tid & 1) : (tid & 3);
    int h_woff = halo_2slot ? ((h_slot == 0) ? -1 : 32) : ((h_slot == 0) ? -2 : (h_slot == 1) ? -1 : (h_slot == 2) ? 32 : 33);
    int h_sm_idx = halo_2slot ? ((h_slot == 0) ? 3 : 36) : ((h_slot == 0) ? 2 : (h_slot == 1) ? 3 : (h_slot == 2) ? 36 : 37);
    unsigned int h_slice_cur = s_start + (unsigned int)h_s;
    unsigned int h_ci = 0U, h_dk = 0U, h_hk = 0U;
    if (tid < halo_threads && h_slice_cur < s_end) {
        unsigned int t = h_slice_cur / kh;
        h_hk = h_slice_cur - t * kh;
        h_ci = t / kd;
        h_dk = t - h_ci * kd;
    }

    bool all_zero_halo = (ow == 32U) && (iw == 32U);
    if (all_zero_halo && tid < halo_threads) {
        sm.ab.in_buf[0][h_s][h_r][h_sm_idx] = 0.0f;
        sm.ab.in_buf[1][h_s][h_r][h_sm_idx] = 0.0f;
        sm.ab.in_buf[2][h_s][h_r][h_sm_idx] = 0.0f;
    }

    auto issue_stage = [&](unsigned int s_base, int stage, float& halo_reg) {
        // 1. Interior 32 W pixels via 16B cp.async (1 instruction per thread)
        {
            bool ok = false;
            const float* gptr = input;
            if (w_slice < s_end && r_bi[load_r] < n) {
                int d_i = r_bd[load_r] + (int)w_dk;
                int h_i = r_bh[load_r] + (int)w_hk;
                unsigned int w_col = r_wbase[load_r] + (unsigned int)(load_j * 4);
                if ((unsigned int)d_i < id && (unsigned int)h_i < ih && w_col < iw) {
                    ok = true;
                    gptr = input + r_bi_off[load_r] + w_ci * in_dhw + (unsigned int)d_i * in_hw + (unsigned int)h_i * iw + w_col;
                }
            }
            synop_cp_async_16b_zero(&sm.ab.in_buf[stage][warp_id][load_r][4 + load_j * 4], gptr, ok);
            w_slice += 8U;
            w_hk += s8_hk; if (w_hk >= kh) { w_hk -= kh; w_dk += 1U; }
            w_dk += s8_dk; if (w_dk >= kd) { w_dk -= kd; w_ci += 1U; }
            w_ci += s8_ci;
        }
        // 2. Weight [32, 24] via 16B cp.async (192 threads = 32 rows * 6 float4s)
        if (tid < 192) {
            int b_n = tid / 6;
            int b_cg = tid - b_n * 6;
            unsigned int c_out = co_base + (unsigned int)b_n;
            unsigned int k_col = s_base * 3U + (unsigned int)(b_cg * 4);
            unsigned int k_lim = s_end * 3U;
            bool ok = (c_out < co) && (k_col < k_lim);
            const float* gptr = weight + (unsigned long long)(ok ? c_out : 0U) * (unsigned long long)k_total + (unsigned long long)(ok ? k_col : 0U);
            synop_cp_async_16b_zero(&sm.ab.b_buf[stage][b_n][b_cg * 4], gptr, ok);
        }
        synop_cp_async_commit();
        // 3. Halo prefetch (skipped completely when ow==32 && iw==32!)
        if (!all_zero_halo && tid < halo_threads) {
            float hv = 0.0f;
            if (h_slice_cur < s_end && r_bi[h_r] < n) {
                int d_i = r_bd[h_r] + (int)h_dk;
                int h_i = r_bh[h_r] + (int)h_hk;
                int w_i = (int)r_wbase[h_r] + h_woff;
                if ((unsigned int)d_i < id && (unsigned int)h_i < ih && (unsigned int)w_i < iw) {
                    hv = input[r_bi_off[h_r] + h_ci * in_dhw + (unsigned int)d_i * in_hw + (unsigned int)h_i * iw + (unsigned int)w_i];
                }
            }
            halo_reg = hv;
            h_slice_cur += 8U;
            h_hk += s8_hk; if (h_hk >= kh) { h_hk -= kh; h_dk += 1U; }
            h_dk += s8_dk; if (h_dk >= kd) { h_dk -= kd; h_ci += 1U; }
            h_ci += s8_ci;
        }
    };

    // Hoist k_sub / 3 index math completely out of the K-loop
    int ks0[3], koff0[3], ks1[3], koff1[3];
    #pragma unroll
    for (int sub = 0; sub < 3; ++sub) {
        int k0 = sub * 8 + t_in_g;
        int k1 = k0 + 4;
        ks0[sub] = k0 / 3;
        koff0[sub] = 4 + (k0 - ks0[sub] * 3) - pw;
        ks1[sub] = k1 / 3;
        koff1[sub] = 4 + (k1 - ks1[sub] * 3) - pw;
    }

    // Precompute ldmatrix.x4 B row/col indices for this lane (N=16 per warp)
    int b_ldm_n = wn * 16 + ((lane >> 4) << 3) + (lane & 7);
    int b_ldm_k4 = ((lane >> 3) & 1) << 2;

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    unsigned int total_iters = (s_end - s_start + 7U) >> 3;
    float hv_cur = 0.0f, hv_nxt = 0.0f;
    issue_stage(s_start, 0, hv_cur);
    if (!all_zero_halo && tid < halo_threads) sm.ab.in_buf[0][h_s][h_r][h_sm_idx] = hv_cur;
    if (total_iters > 1U) {
        issue_stage(s_start + 8U, 1, hv_cur);
        synop_cp_async_wait_1();
    } else {
        synop_cp_async_wait_0();
    }
    __syncthreads();

    int st0 = 0, st1 = 1, st2 = 2;
    for (unsigned int it = 0U; it < total_iters; ++it) {
        if (it + 2U < total_iters) {
            issue_stage(s_start + (it + 2U) * 8U, st2, hv_nxt);
        }

        // 3 MMA k-substeps using ldmatrix.x4 for B (1 instruction loads both nt=0,1!)
        #pragma unroll
        for (int sub = 0; sub < 3; ++sub) {
            int s0 = ks0[sub], off0 = koff0[sub];
            int s1 = ks1[sub], off1 = koff1[sub];

            unsigned int a_f[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int w0 = mt * 16 + group_id;
                int w1 = w0 + 8;
                a_f[mt][0] = __float_as_uint(sm.ab.in_buf[st0][s0][wm][w0 + off0]);
                a_f[mt][1] = __float_as_uint(sm.ab.in_buf[st0][s0][wm][w1 + off0]);
                a_f[mt][2] = __float_as_uint(sm.ab.in_buf[st0][s1][wm][w0 + off1]);
                a_f[mt][3] = __float_as_uint(sm.ab.in_buf[st0][s1][wm][w1 + off1]);
            }
            unsigned int b0_0, b1_0, b0_1, b1_1;
            synop_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.ab.b_buf[st0][b_ldm_n][sub * 8 + b_ldm_k4]);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                synop_mma_m16n8k8_tf32(
                    acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    b0_0, b1_0,
                    acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3]
                );
                synop_mma_m16n8k8_tf32(
                    acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                    a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                    b0_1, b1_1,
                    acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3]
                );
            }
        }

        if (it + 1U < total_iters) {
            if (!all_zero_halo && tid < halo_threads) {
                sm.ab.in_buf[st1][h_s][h_r][h_sm_idx] = hv_cur;
                hv_cur = hv_nxt;
            }
            if (it + 2U < total_iters) {
                synop_cp_async_wait_1();
            } else {
                synop_cp_async_wait_0();
            }
            __syncthreads();
            int tmp = st0; st0 = st1; st1 = st2; st2 = tmp;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m0 = wm * 32 + mt * 16 + group_id;
        int m1 = m0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int c0 = wn * 16 + nt * 8 + t_in_g * 2;
            sm.epi[c0][m0] = acc[mt][nt][0];
            sm.epi[c0 + 1][m0] = acc[mt][nt][1];
            sm.epi[c0][m1] = acc[mt][nt][2];
            sm.epi[c0 + 1][m1] = acc[mt][nt][3];
        }
    }
    __syncthreads();

    // Vectorized float4 (STG.128) epilogue: 32 channels x 32 float4s = 1024 float4s / 256 threads = 4 STG.128/thread!
    int epi_m4 = lane; // 0..31 (each lane owns 4 consecutive W floats = 1 float4!)
    unsigned int m_abs4 = m_base + (unsigned int)(epi_m4 * 4);
    bool epi_ok = m_abs4 < m_total;
    unsigned int epi_base = 0U;
    if (epi_ok) {
        unsigned int bi = m_abs4 / spatial;
        unsigned int s_idx = m_abs4 - bi * spatial;
        epi_base = bi * co * spatial + s_idx;
    }
    bool add_b = (has_bias != 0ULL) && (blockIdx.z == 0U);
    #pragma unroll
    for (int ch_off = warp_id; ch_off < 32; ch_off += 8) {
        unsigned int c_abs = co_base + (unsigned int)ch_off;
        if (c_abs >= co || !epi_ok) continue;
        float bv = add_b ? bias[c_abs] : 0.0f;
        float4 v4 = ((const float4*)&sm.epi[ch_off][0])[epi_m4];
        v4.x += bv; v4.y += bv; v4.z += bv; v4.w += bv;
        unsigned int dst_off = epi_base + c_abs * spatial;
        if (split_k == 1U) {
            *(float4*)(out + dst_off) = v4;
        } else {
            atomicAdd(&out[dst_off + 0U], v4.x);
            atomicAdd(&out[dst_off + 1U], v4.y);
            atomicAdd(&out[dst_off + 2U], v4.z);
            atomicAdd(&out[dst_off + 3U], v4.w);
        }
    }
}

// 2d. Ultra-fast NCDHW W-contiguous cp.async 16B (Input + Weight) BK=24 Conv3d (BM=128, BN=64, 8 warps=256 threads)
__global__ void synop_conv3d_kw3_cpasync_128x64(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n_u, unsigned long long ci_u, unsigned long long co_u,
    unsigned long long id_u, unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long od_u, unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long kd_u, unsigned long long kh_u,
    unsigned long long sd_u, unsigned long long sh_u,
    unsigned long long pd_u, unsigned long long ph_u, unsigned long long pw_u,
    unsigned long long has_bias,
    unsigned long long split_k_u
) {
    unsigned int n = (unsigned int)n_u, ci = (unsigned int)ci_u, co = (unsigned int)co_u;
    unsigned int id = (unsigned int)id_u, ih = (unsigned int)ih_u, iw = (unsigned int)iw_u;
    unsigned int od = (unsigned int)od_u, oh = (unsigned int)oh_u, ow = (unsigned int)ow_u;
    unsigned int kd = (unsigned int)kd_u, kh = (unsigned int)kh_u;
    unsigned int sd = (unsigned int)sd_u, sh = (unsigned int)sh_u;
    int pd = (int)pd_u, ph = (int)ph_u, pw = (int)pw_u;
    unsigned int split_k = (unsigned int)split_k_u;

    unsigned int spatial = od * oh * ow;
    unsigned int m_total = n * spatial;
    unsigned int m_base = blockIdx.x * 128U;
    unsigned int co_base = blockIdx.y * 64U;
    if (m_base >= m_total || co_base >= co) return;

    unsigned int total_slices = ci * kd * kh;
    unsigned int k_total = total_slices * 3U;
    unsigned int slice_tiles = (total_slices + 7U) >> 3;
    unsigned int tiles_per_split = (slice_tiles + split_k - 1U) / split_k;
    unsigned int s_start = (blockIdx.z * tiles_per_split) << 3;
    unsigned int s_end = ((blockIdx.z + 1U) * tiles_per_split) << 3;
    if (s_end > total_slices) s_end = total_slices;
    if (s_start >= s_end) return;

    union {
        struct {
            float in_buf[2][8][4][44];   // 22,528 B (general 4x32 rows, 0 bank conflicts)
            float b_buf[2][64][28];      // 14,336 B (stride 28 = 16B aligned + 0 bank conflicts!)
        } ab;
        struct {
            float in64[2][8][2][76];     // 19,456 B (ow==64 && iw==64 contiguous 64-wide rows -> 0 halo loads!)
            float _pad[768];             // align b_buf at exact same offset (22,528 B)
            float b64[2][64][28];        // 14,336 B
        } ab64;
        float epi[32][128];
    } __shared__ sm;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int wm = warp_id >> 1;    // 0..3
    int wn = warp_id & 1;     // 0..1 (32 N cols/warp)
    int group_id = lane >> 2;
    int t_in_g = lane & 3;

    unsigned int in_hw = ih * iw;
    unsigned int in_dhw = id * in_hw;

    unsigned int r_bi[4], r_bi_off[4], r_wbase[4];
    int r_bd[4], r_bh[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int m_row = m_base + (unsigned int)(r * 32);
        if (m_row < m_total) {
            unsigned int t1 = m_row / ow;
            r_wbase[r] = m_row - t1 * ow;
            unsigned int t2 = t1 / oh;
            unsigned int h_o = t1 - t2 * oh;
            unsigned int bi = t2 / od;
            unsigned int d_o = t2 - bi * od;
            r_bi[r] = bi;
            r_bi_off[r] = bi * ci * in_dhw;
            r_bd[r] = (int)(d_o * sd) - pd;
            r_bh[r] = (int)(h_o * sh) - ph;
        } else {
            r_bi[r] = n; r_bi_off[r] = 0U; r_wbase[r] = 0U; r_bd[r] = 0; r_bh[r] = 0;
        }
    }

    unsigned int s8_t = 8U / kh;
    unsigned int s8_hk = 8U - s8_t * kh;
    unsigned int s8_ci = s8_t / kd;
    unsigned int s8_dk = s8_t - s8_ci * kd;

    unsigned int w_slice = s_start + (unsigned int)warp_id;
    unsigned int w_ci = 0U, w_dk = 0U, w_hk = 0U;
    if (w_slice < s_end) {
        unsigned int t = w_slice / kh;
        w_hk = w_slice - t * kh;
        w_ci = t / kd;
        w_dk = t - w_ci * kd;
    }

    int load_r = lane >> 3;
    int load_j = lane & 7;

    bool halo_2slot = (pw <= 1);
    int halo_threads = halo_2slot ? 64 : 128;
    int h_s = halo_2slot ? (tid >> 3) : (tid >> 4);
    int h_r = halo_2slot ? ((tid >> 1) & 3) : ((tid >> 2) & 3);
    int h_slot = halo_2slot ? (tid & 1) : (tid & 3);
    int h_woff = halo_2slot ? ((h_slot == 0) ? -1 : 32) : ((h_slot == 0) ? -2 : (h_slot == 1) ? -1 : (h_slot == 2) ? 32 : 33);
    int h_sm_idx = halo_2slot ? ((h_slot == 0) ? 3 : 36) : ((h_slot == 0) ? 2 : (h_slot == 1) ? 3 : (h_slot == 2) ? 36 : 37);
    unsigned int h_slice_cur = s_start + (unsigned int)h_s;
    unsigned int h_ci = 0U, h_dk = 0U, h_hk = 0U;
    if (tid < halo_threads && h_slice_cur < s_end) {
        unsigned int t = h_slice_cur / kh;
        h_hk = h_slice_cur - t * kh;
        h_ci = t / kd;
        h_dk = t - h_ci * kd;
    }

    bool all_zero_halo = (ow == 32U) && (iw == 32U);
    bool pair64_zero_halo = (ow == 64U) && (iw == 64U) && (pw <= 1);
    if (all_zero_halo && tid < halo_threads) {
        sm.ab.in_buf[0][h_s][h_r][h_sm_idx] = 0.0f;
        sm.ab.in_buf[1][h_s][h_r][h_sm_idx] = 0.0f;
    }
    if (pair64_zero_halo && tid < 32) {
        int s64 = tid >> 2;          // 0..7
        int p64 = (tid >> 1) & 1;    // 0..1 (row pair)
        int edge = (tid & 1) ? 68 : 3;
        sm.ab64.in64[0][s64][p64][edge] = 0.0f;
        sm.ab64.in64[1][s64][p64][edge] = 0.0f;
    }

    auto issue_stage = [&](unsigned int s_base, int stage, float& halo_reg) {
        {
            bool ok = false;
            const float* gptr = input;
            if (w_slice < s_end && r_bi[load_r] < n) {
                int d_i = r_bd[load_r] + (int)w_dk;
                int h_i = r_bh[load_r] + (int)w_hk;
                unsigned int w_col = r_wbase[load_r] + (unsigned int)(load_j * 4);
                if ((unsigned int)d_i < id && (unsigned int)h_i < ih && w_col < iw) {
                    ok = true;
                    gptr = input + r_bi_off[load_r] + w_ci * in_dhw + (unsigned int)d_i * in_hw + (unsigned int)h_i * iw + w_col;
                }
            }
            if (pair64_zero_halo) {
                synop_cp_async_16b_zero(&sm.ab64.in64[stage][warp_id][load_r >> 1][4 + (load_r & 1) * 32 + load_j * 4], gptr, ok);
            } else {
                synop_cp_async_16b_zero(&sm.ab.in_buf[stage][warp_id][load_r][4 + load_j * 4], gptr, ok);
            }
            w_slice += 8U;
            w_hk += s8_hk; if (w_hk >= kh) { w_hk -= kh; w_dk += 1U; }
            w_dk += s8_dk; if (w_dk >= kd) { w_dk -= kd; w_ci += 1U; }
            w_ci += s8_ci;
        }
        // Weight [64, 24] = 384 float4s -> 192 threads x 2 passes
        if (tid < 192) {
            int b_n0 = tid / 6;
            int b_cg = tid - b_n0 * 6;
            unsigned int k_col = s_base * 3U + (unsigned int)(b_cg * 4);
            unsigned int k_lim = s_end * 3U;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int b_n = p * 32 + b_n0;
                unsigned int c_out = co_base + (unsigned int)b_n;
                bool ok = (c_out < co) && (k_col < k_lim);
                const float* gptr = weight + (unsigned long long)(ok ? c_out : 0U) * (unsigned long long)k_total + (unsigned long long)(ok ? k_col : 0U);
                synop_cp_async_16b_zero(&sm.ab.b_buf[stage][b_n][b_cg * 4], gptr, ok);
            }
        }
        synop_cp_async_commit();
        if (!all_zero_halo && !pair64_zero_halo && tid < halo_threads) {
            float hv = 0.0f;
            if (h_slice_cur < s_end && r_bi[h_r] < n) {
                int d_i = r_bd[h_r] + (int)h_dk;
                int h_i = r_bh[h_r] + (int)h_hk;
                int w_i = (int)r_wbase[h_r] + h_woff;
                if ((unsigned int)d_i < id && (unsigned int)h_i < ih && (unsigned int)w_i < iw) {
                    hv = input[r_bi_off[h_r] + h_ci * in_dhw + (unsigned int)d_i * in_hw + (unsigned int)h_i * iw + (unsigned int)w_i];
                }
            }
            halo_reg = hv;
            h_slice_cur += 8U;
            h_hk += s8_hk; if (h_hk >= kh) { h_hk -= kh; h_dk += 1U; }
            h_dk += s8_dk; if (h_dk >= kd) { h_dk -= kd; h_ci += 1U; }
            h_ci += s8_ci;
        }
    };

    int ks0[3], koff0[3], ks1[3], koff1[3];
    #pragma unroll
    for (int sub = 0; sub < 3; ++sub) {
        int k0 = sub * 8 + t_in_g;
        int k1 = k0 + 4;
        ks0[sub] = k0 / 3;
        koff0[sub] = 4 + (k0 - ks0[sub] * 3) - pw;
        ks1[sub] = k1 / 3;
        koff1[sub] = 4 + (k1 - ks1[sub] * 3) - pw;
    }

    int b_ldm_n0 = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
    int b_ldm_k4 = ((lane >> 3) & 1) << 2;

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    float next_hv = 0.0f;
    issue_stage(s_start, 0, next_hv);
    if (!all_zero_halo && !pair64_zero_halo && tid < halo_threads) sm.ab.in_buf[0][h_s][h_r][h_sm_idx] = next_hv;
    synop_cp_async_wait_0();
    __syncthreads();

    int cur_stage = 0;
    int wm_p64 = wm >> 1;
    int wm_w64 = (wm & 1) * 32;
    for (unsigned int s_base = s_start; s_base < s_end; s_base += 8U) {
        int next_stage = cur_stage ^ 1;
        unsigned int next_s = s_base + 8U;
        if (next_s < s_end) {
            issue_stage(next_s, next_stage, next_hv);
        }

        #pragma unroll
        for (int sub = 0; sub < 3; ++sub) {
            int s0 = ks0[sub], off0 = koff0[sub];
            int s1 = ks1[sub], off1 = koff1[sub];

            unsigned int a_f[2][4];
            if (pair64_zero_halo) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int w0 = wm_w64 + mt * 16 + group_id;
                    int w1 = w0 + 8;
                    a_f[mt][0] = __float_as_uint(sm.ab64.in64[cur_stage][s0][wm_p64][w0 + off0]);
                    a_f[mt][1] = __float_as_uint(sm.ab64.in64[cur_stage][s0][wm_p64][w1 + off0]);
                    a_f[mt][2] = __float_as_uint(sm.ab64.in64[cur_stage][s1][wm_p64][w0 + off1]);
                    a_f[mt][3] = __float_as_uint(sm.ab64.in64[cur_stage][s1][wm_p64][w1 + off1]);
                }
            } else {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int w0 = mt * 16 + group_id;
                    int w1 = w0 + 8;
                    a_f[mt][0] = __float_as_uint(sm.ab.in_buf[cur_stage][s0][wm][w0 + off0]);
                    a_f[mt][1] = __float_as_uint(sm.ab.in_buf[cur_stage][s0][wm][w1 + off0]);
                    a_f[mt][2] = __float_as_uint(sm.ab.in_buf[cur_stage][s1][wm][w0 + off1]);
                    a_f[mt][3] = __float_as_uint(sm.ab.in_buf[cur_stage][s1][wm][w1 + off1]);
                }
            }
            unsigned int b_f[4][2];
            synop_ldmatrix_x4(b_f[0][0], b_f[0][1], b_f[1][0], b_f[1][1], &sm.ab.b_buf[cur_stage][b_ldm_n0][sub * 8 + b_ldm_k4]);
            synop_ldmatrix_x4(b_f[2][0], b_f[2][1], b_f[3][0], b_f[3][1], &sm.ab.b_buf[cur_stage][b_ldm_n0 + 16][sub * 8 + b_ldm_k4]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    synop_mma_m16n8k8_tf32(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                        b_f[nt][0], b_f[nt][1],
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]
                    );
                }
            }
        }

        if (next_s < s_end) {
            if (!all_zero_halo && !pair64_zero_halo && tid < halo_threads) sm.ab.in_buf[next_stage][h_s][h_r][h_sm_idx] = next_hv;
            synop_cp_async_wait_0();
            __syncthreads();
            cur_stage = next_stage;
        }
    }

    // 2-pass vectorized float4 (STG.128) epilogue
    int epi_m4 = lane;
    unsigned int m_abs4 = m_base + (unsigned int)(epi_m4 * 4);
    bool epi_ok = m_abs4 < m_total;
    unsigned int epi_base = 0U;
    if (epi_ok) {
        unsigned int bi = m_abs4 / spatial;
        unsigned int s_idx = m_abs4 - bi * spatial;
        epi_base = bi * co * spatial + s_idx;
    }
    bool add_b = (has_bias != 0ULL) && (blockIdx.z == 0U);
    #pragma unroll
    for (int n_half = 0; n_half < 2; ++n_half) {
        __syncthreads();
        if (wn == n_half) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int m0 = wm * 32 + mt * 16 + group_id;
                int m1 = m0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c0 = nt * 8 + t_in_g * 2;
                    sm.epi[c0][m0] = acc[mt][nt][0];
                    sm.epi[c0 + 1][m0] = acc[mt][nt][1];
                    sm.epi[c0][m1] = acc[mt][nt][2];
                    sm.epi[c0 + 1][m1] = acc[mt][nt][3];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ch_off = warp_id; ch_off < 32; ch_off += 8) {
            unsigned int c_abs = co_base + (unsigned int)(n_half * 32 + ch_off);
            if (c_abs >= co || !epi_ok) continue;
            float bv = add_b ? bias[c_abs] : 0.0f;
            float4 v4 = ((const float4*)&sm.epi[ch_off][0])[epi_m4];
            v4.x += bv; v4.y += bv; v4.z += bv; v4.w += bv;
            unsigned int dst_off = epi_base + c_abs * spatial;
            if (split_k == 1U) {
                *(float4*)(out + dst_off) = v4;
            } else {
                atomicAdd(&out[dst_off + 0U], v4.x);
                atomicAdd(&out[dst_off + 1U], v4.y);
                atomicAdd(&out[dst_off + 2U], v4.z);
                atomicAdd(&out[dst_off + 3U], v4.w);
            }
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
"#;

fn conv_cuda_source() -> &'static [u8] {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| {
        format!("extern \"C\" {{\n{CUDA_COMMON_PTX_HELPERS}\n{CONV_IMPLICIT_GEMM_BODY_SRC}\n}}\n")
    })
    .as_bytes()
}

fn compile_conv_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        conv_cuda_source(),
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
        let kern = compile_conv_fn(ctx, "synop_conv_transpose2d_implicit_tf32_64x64")?;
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
            [max_m.div_ceil(64) as u32, co.div_ceil(64) as u32, (sh * sw) as u32],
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
        let use_128x32 = co <= 32;
        let gx = rows.div_ceil(128) as u32;
        let gy = if use_128x32 { co.div_ceil(32) as u32 } else { co.div_ceil(64) as u32 };
        let k_total = ci * kd * kh * kw;
        let xy_blocks = gx.saturating_mul(gy).max(1);

        // Fast path: W-contiguous 16B cp.async (Input + Weight) BK=24 for kw==3, sw==1, pw<=2, ow%32==0, iw%4==0, k_total%4==0
        if kw == 3 && sw == 1 && pw <= 2 && (ow_s & 31) == 0 && (iw & 3) == 0 && (k_total & 3) == 0 {
            let total_slices = ci * kd * kh;
            let slice_tiles = total_slices.div_ceil(8) as u32;
            let split_k: u32 = if xy_blocks < 64 && slice_tiles >= 6 {
                (128 / xy_blocks).clamp(2, 8).min(slice_tiles)
            } else {
                1
            };
            if split_k > 1 {
                crate::kernels::cuda::cuda_zero_f32(ctx, out)?;
            }
            let entry = if use_128x32 {
                "synop_conv3d_kw3_cpasync_128x32"
            } else {
                "synop_conv3d_kw3_cpasync_128x64"
            };
            let kern = compile_conv_fn(ctx, entry)?;
            let bias_buf: &dyn DeviceBuffer = match bias {
                Some(b) => b.buffer(),
                None => out.buffer(),
            };
            let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), bias_buf, out.buffer()];
            let scalars = [
                n as u64, ci as u64, co as u64,
                id as u64, ih as u64, iw as u64,
                od_s as u64, oh_s as u64, ow_s as u64,
                kd as u64, kh as u64,
                sd as u64, sh as u64,
                pd as u64, ph as u64, pw as u64,
                if bias.is_some() { 1u64 } else { 0u64 },
                split_k as u64,
            ];
            let grid = LaunchGrid::new_3d([gx, gy, split_k], [256, 1, 1], 0);
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            return Ok(());
        }

        let entry = if use_128x32 {
            "synop_conv3d_implicit_tf32_128x32"
        } else {
            "synop_conv3d_implicit_tf32_128x64"
        };
        let k_tiles = k_total.div_ceil(16) as u32;
        let split_k: u32 = if xy_blocks < 64 && k_tiles >= 8 {
            (128 / xy_blocks).clamp(2, 8).min(k_tiles)
        } else {
            1
        };
        if split_k > 1 {
            crate::kernels::cuda::cuda_zero_f32(ctx, out)?;
        }
        let kern = compile_conv_fn(ctx, entry)?;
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
            split_k as u64,
        ];
        let grid = LaunchGrid::new_3d([gx, gy, split_k], [256, 1, 1], 0);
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
