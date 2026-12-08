//! Specialized CUDA NVRTC Kernels (Forward + Backward) matching `specialized_cpu.rs`
//! on NVIDIA GPUs (RTX 6000 Ada SM 8.9+):
//! - `Conv3d`, `ConvTranspose2d`, `DeformConv2d` (DCNv2 4-way backward),
//! - `SpectralConv1d` (FNO RFFT/IRFFT + Wirtinger adjoint),
//! - `SsmScan` (`Mamba2`-style selective scan forward + reverse-time BPTT adjoint),
//! - `TripletMarginLoss`.

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::kernels::universal_cuda::cuda_bias_bwd_f32;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CUDA_SPECIALIZED_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float warp_sum_s(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum_s(float v) {
    v = warp_sum_s(v);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = warp_sum_s(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

// 1. Conv3d Forward & Backward (dX, dW)
__global__ void synop_s_conv3d_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n, unsigned long long c_in,
    unsigned long long d_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out,
    unsigned long long kd, unsigned long long kh, unsigned long long kw,
    unsigned long long d_out, unsigned long long h_out, unsigned long long w_out,
    unsigned long long sd, unsigned long long sh, unsigned long long sw,
    unsigned long long pd, unsigned long long ph, unsigned long long pw,
    unsigned long long has_bias
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * c_out * d_out * h_out * w_out;
    if (idx >= total) return;
    unsigned long long owi = idx % w_out; unsigned long long t = idx / w_out;
    unsigned long long ohi = t % h_out;   t /= h_out;
    unsigned long long odi = t % d_out;   t /= d_out;
    unsigned long long oc  = t % c_out;
    unsigned long long ni  = t / c_out;

    float acc = has_bias ? bias[oc] : 0.0f;
    for (unsigned long long ic = 0; ic < c_in; ++ic) {
        unsigned long long x_ic = (ni * c_in + ic) * d_in * h_in * w_in;
        unsigned long long w_ic = (oc * c_in + ic) * kd * kh * kw;
        for (unsigned long long r0 = 0; r0 < kd; ++r0) {
            long long id = (long long)(odi * sd + r0) - (long long)pd;
            if (id < 0 || id >= (long long)d_in) continue;
            for (unsigned long long r1 = 0; r1 < kh; ++r1) {
                long long ih = (long long)(ohi * sh + r1) - (long long)ph;
                if (ih < 0 || ih >= (long long)h_in) continue;
                for (unsigned long long r2 = 0; r2 < kw; ++r2) {
                    long long iw = (long long)(owi * sw + r2) - (long long)pw;
                    if (iw < 0 || iw >= (long long)w_in) continue;
                    acc = fmaf(
                        x[x_ic + ((unsigned long long)id * h_in + (unsigned long long)ih) * w_in + (unsigned long long)iw],
                        w[w_ic + (r0 * kh + r1) * kw + r2],
                        acc
                    );
                }
            }
        }
    }
    out[idx] = acc;
}

__global__ void synop_s_conv3d_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ w,
    float* __restrict__ dx,
    unsigned long long n, unsigned long long c_in,
    unsigned long long d_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out,
    unsigned long long kd, unsigned long long kh, unsigned long long kw,
    unsigned long long d_out, unsigned long long h_out, unsigned long long w_out,
    unsigned long long sd, unsigned long long sh, unsigned long long sw,
    unsigned long long pd, unsigned long long ph, unsigned long long pw
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * c_in * d_in * h_in * w_in;
    if (idx >= total) return;
    unsigned long long iw = idx % w_in; unsigned long long t = idx / w_in;
    unsigned long long ih = t % h_in;   t /= h_in;
    unsigned long long id = t % d_in;   t /= d_in;
    unsigned long long ic = t % c_in;
    unsigned long long ni = t / c_in;

    float acc = 0.0f;
    for (unsigned long long oc = 0; oc < c_out; ++oc) {
        unsigned long long dy_b = (ni * c_out + oc) * d_out * h_out * w_out;
        unsigned long long w_b = (oc * c_in + ic) * kd * kh * kw;
        for (unsigned long long r0 = 0; r0 < kd; ++r0) {
            long long nd = (long long)id + (long long)pd - (long long)r0;
            if (nd < 0 || (nd % (long long)sd) != 0) continue;
            unsigned long long odi = (unsigned long long)(nd / (long long)sd);
            if (odi >= d_out) continue;
            for (unsigned long long r1 = 0; r1 < kh; ++r1) {
                long long nh = (long long)ih + (long long)ph - (long long)r1;
                if (nh < 0 || (nh % (long long)sh) != 0) continue;
                unsigned long long ohi = (unsigned long long)(nh / (long long)sh);
                if (ohi >= h_out) continue;
                for (unsigned long long r2 = 0; r2 < kw; ++r2) {
                    long long nw = (long long)iw + (long long)pw - (long long)r2;
                    if (nw < 0 || (nw % (long long)sw) != 0) continue;
                    unsigned long long owi = (unsigned long long)(nw / (long long)sw);
                    if (owi >= w_out) continue;
                    acc = fmaf(dy[dy_b + (odi * h_out + ohi) * w_out + owi], w[w_b + (r0 * kh + r1) * kw + r2], acc);
                }
            }
        }
    }
    dx[idx] = acc;
}

__global__ void synop_s_conv3d_bwd_dw(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dw,
    unsigned long long n, unsigned long long c_in,
    unsigned long long d_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out,
    unsigned long long kd, unsigned long long kh, unsigned long long kw,
    unsigned long long d_out, unsigned long long h_out, unsigned long long w_out,
    unsigned long long sd, unsigned long long sh, unsigned long long sw,
    unsigned long long pd, unsigned long long ph, unsigned long long pw
) {
    unsigned long long w_idx = (unsigned long long)blockIdx.x;
    if (w_idx >= c_out * c_in * kd * kh * kw) return;
    unsigned long long r2 = w_idx % kw; unsigned long long t = w_idx / kw;
    unsigned long long r1 = t % kh;     t /= kh;
    unsigned long long r0 = t % kd;     t /= kd;
    unsigned long long ic = t % c_in;
    unsigned long long oc = t / c_in;

    unsigned long long total_p = n * d_out * h_out * w_out;
    float acc = 0.0f;
    for (unsigned long long p = threadIdx.x; p < total_p; p += blockDim.x) {
        unsigned long long owi = p % w_out; unsigned long long tt = p / w_out;
        unsigned long long ohi = tt % h_out; tt /= h_out;
        unsigned long long odi = tt % d_out;
        unsigned long long ni = tt / d_out;
        long long id = (long long)(odi * sd + r0) - (long long)pd;
        long long ih = (long long)(ohi * sh + r1) - (long long)ph;
        long long iw = (long long)(owi * sw + r2) - (long long)pw;
        if (id >= 0 && id < (long long)d_in && ih >= 0 && ih < (long long)h_in && iw >= 0 && iw < (long long)w_in) {
            float g = dy[(((ni * c_out + oc) * d_out + odi) * h_out + ohi) * w_out + owi];
            float xv = x[(((ni * c_in + ic) * d_in + (unsigned long long)id) * h_in + (unsigned long long)ih) * w_in + (unsigned long long)iw];
            acc = fmaf(g, xv, acc);
        }
    }
    float tot = block_sum_s(acc);
    if (threadIdx.x == 0) dw[w_idx] = tot;
}

// 2. ConvTranspose2d Forward & Backward
__global__ void synop_s_convt2d_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n, unsigned long long c_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out, unsigned long long kh, unsigned long long kw,
    unsigned long long h_out, unsigned long long w_out,
    unsigned long long sh, unsigned long long sw, unsigned long long ph, unsigned long long pw,
    unsigned long long has_bias
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * c_out * h_out * w_out) return;
    unsigned long long ow = idx % w_out; unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;   t /= h_out;
    unsigned long long oc = t % c_out;
    unsigned long long ni = t / c_out;
    float acc = has_bias ? bias[oc] : 0.0f;
    for (unsigned long long ic = 0; ic < c_in; ++ic) {
        unsigned long long x_b = (ni * c_in + ic) * h_in * w_in;
        unsigned long long w_b = (ic * c_out + oc) * kh * kw;
        for (unsigned long long r = 0; r < kh; ++r) {
            long long nh = (long long)oh + (long long)ph - (long long)r;
            if (nh < 0 || (nh % (long long)sh) != 0) continue;
            unsigned long long ih = (unsigned long long)(nh / (long long)sh);
            if (ih >= h_in) continue;
            for (unsigned long long s = 0; s < kw; ++s) {
                long long nw = (long long)ow + (long long)pw - (long long)s;
                if (nw < 0 || (nw % (long long)sw) != 0) continue;
                unsigned long long iw = (unsigned long long)(nw / (long long)sw);
                if (iw >= w_in) continue;
                acc = fmaf(x[x_b + ih * w_in + iw], w[w_b + r * kw + s], acc);
            }
        }
    }
    out[idx] = acc;
}

__global__ void synop_s_convt2d_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ w,
    float* __restrict__ dx,
    unsigned long long n, unsigned long long c_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out, unsigned long long kh, unsigned long long kw,
    unsigned long long h_out, unsigned long long w_out,
    unsigned long long sh, unsigned long long sw, unsigned long long ph, unsigned long long pw
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * c_in * h_in * w_in) return;
    unsigned long long iw = idx % w_in; unsigned long long t = idx / w_in;
    unsigned long long ih = t % h_in;   t /= h_in;
    unsigned long long ic = t % c_in;
    unsigned long long ni = t / c_in;
    float acc = 0.0f;
    for (unsigned long long oc = 0; oc < c_out; ++oc) {
        unsigned long long dy_b = (ni * c_out + oc) * h_out * w_out;
        unsigned long long w_b = (ic * c_out + oc) * kh * kw;
        for (unsigned long long r = 0; r < kh; ++r) {
            long long oh = (long long)(ih * sh + r) - (long long)ph;
            if (oh < 0 || oh >= (long long)h_out) continue;
            for (unsigned long long s = 0; s < kw; ++s) {
                long long ow = (long long)(iw * sw + s) - (long long)pw;
                if (ow < 0 || ow >= (long long)w_out) continue;
                acc = fmaf(dy[dy_b + (unsigned long long)oh * w_out + (unsigned long long)ow], w[w_b + r * kw + s], acc);
            }
        }
    }
    dx[idx] = acc;
}

__global__ void synop_s_convt2d_bwd_dw(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dw,
    unsigned long long n, unsigned long long c_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out, unsigned long long kh, unsigned long long kw,
    unsigned long long h_out, unsigned long long w_out,
    unsigned long long sh, unsigned long long sw, unsigned long long ph, unsigned long long pw
) {
    unsigned long long w_idx = (unsigned long long)blockIdx.x;
    if (w_idx >= c_in * c_out * kh * kw) return;
    unsigned long long s = w_idx % kw; unsigned long long t = w_idx / kw;
    unsigned long long r = t % kh;     t /= kh;
    unsigned long long oc = t % c_out;
    unsigned long long ic = t / c_out;
    unsigned long long total_p = n * h_in * w_in;
    float acc = 0.0f;
    for (unsigned long long p = threadIdx.x; p < total_p; p += blockDim.x) {
        unsigned long long iw = p % w_in; unsigned long long tt = p / w_in;
        unsigned long long ih = tt % h_in;
        unsigned long long ni = tt / h_in;
        long long oh = (long long)(ih * sh + r) - (long long)ph;
        long long ow = (long long)(iw * sw + s) - (long long)pw;
        if (oh >= 0 && oh < (long long)h_out && ow >= 0 && ow < (long long)w_out) {
            float xv = x[((ni * c_in + ic) * h_in + ih) * w_in + iw];
            float g = dy[((ni * c_out + oc) * h_out + (unsigned long long)oh) * w_out + (unsigned long long)ow];
            acc = fmaf(xv, g, acc);
        }
    }
    float tot = block_sum_s(acc);
    if (threadIdx.x == 0) dw[w_idx] = tot;
}

// 3. DeformConv2d (DCNv2) Forward & Exact 4-Way Backward
__device__ __forceinline__ float bilinear_at(
    const float* img, unsigned long long h_in, unsigned long long w_in,
    float y, float x, float* dv_dy, float* dv_dx
) {
    long long y0 = (long long)floorf(y);
    long long x0 = (long long)floorf(x);
    float ly = y - (float)y0;
    float lx = x - (float)x0;
    float hy = 1.0f - ly;
    float hx = 1.0f - lx;
    float v00 = (y0 >= 0 && y0 < (long long)h_in && x0 >= 0 && x0 < (long long)w_in) ? img[(unsigned long long)y0 * w_in + (unsigned long long)x0] : 0.0f;
    float v01 = (y0 >= 0 && y0 < (long long)h_in && x0 + 1 >= 0 && x0 + 1 < (long long)w_in) ? img[(unsigned long long)y0 * w_in + (unsigned long long)(x0 + 1)] : 0.0f;
    float v10 = (y0 + 1 >= 0 && y0 + 1 < (long long)h_in && x0 >= 0 && x0 < (long long)w_in) ? img[(unsigned long long)(y0 + 1) * w_in + (unsigned long long)x0] : 0.0f;
    float v11 = (y0 + 1 >= 0 && y0 + 1 < (long long)h_in && x0 + 1 >= 0 && x0 + 1 < (long long)w_in) ? img[(unsigned long long)(y0 + 1) * w_in + (unsigned long long)(x0 + 1)] : 0.0f;
    *dv_dy = -hx * v00 - lx * v01 + hx * v10 + lx * v11;
    *dv_dx = -hy * v00 + hy * v01 - ly * v10 + ly * v11;
    return hy * hx * v00 + hy * lx * v01 + ly * hx * v10 + ly * lx * v11;
}

__global__ void synop_s_dcnv2_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ offset,
    const float* __restrict__ mask,
    float* __restrict__ out,
    unsigned long long n, unsigned long long c_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out, unsigned long long kh, unsigned long long kw,
    unsigned long long h_out, unsigned long long w_out,
    unsigned long long sh, unsigned long long sw, unsigned long long ph, unsigned long long pw
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * c_out * h_out * w_out) return;
    unsigned long long ow = idx % w_out; unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;   t /= h_out;
    unsigned long long oc = t % c_out;
    unsigned long long ni = t / c_out;
    unsigned long long kt = kh * kw;

    float acc = 0.0f;
    for (unsigned long long ic = 0; ic < c_in; ++ic) {
        const float* img = x + (ni * c_in + ic) * h_in * w_in;
        unsigned long long wb = (oc * c_in + ic) * kt;
        for (unsigned long long r = 0; r < kh; ++r) {
            for (unsigned long long s = 0; s < kw; ++s) {
                unsigned long long k = r * kw + s;
                float oy = offset[((ni * (2 * kt) + 2 * k) * h_out + oh) * w_out + ow];
                float ox = offset[((ni * (2 * kt) + 2 * k + 1) * h_out + oh) * w_out + ow];
                float mv = mask[((ni * kt + k) * h_out + oh) * w_out + ow];
                float h_im = (float)(oh * sh + r) - (float)ph + oy;
                float w_im = (float)(ow * sw + s) - (float)pw + ox;
                float d1, d2;
                float val = bilinear_at(img, h_in, w_in, h_im, w_im, &d1, &d2);
                acc = fmaf(w[wb + k] * mv, val, acc);
            }
        }
    }
    out[idx] = acc;
}

__global__ void synop_s_dcnv2_bwd_all(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ offset,
    const float* __restrict__ mask,
    float* __restrict__ dx,
    float* __restrict__ dw,
    float* __restrict__ doffset,
    float* __restrict__ dmask,
    unsigned long long n, unsigned long long c_in, unsigned long long h_in, unsigned long long w_in,
    unsigned long long c_out, unsigned long long kh, unsigned long long kw,
    unsigned long long h_out, unsigned long long w_out,
    unsigned long long sh, unsigned long long sw, unsigned long long ph, unsigned long long pw
) {
    unsigned long long kt = kh * kw;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * kt * h_out * w_out) return;
    unsigned long long ow = idx % w_out; unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;   t /= h_out;
    unsigned long long k  = t % kt;
    unsigned long long ni = t / kt;
    unsigned long long r = k / kw;
    unsigned long long s = k % kw;

    unsigned long long oy_idx = ((ni * (2 * kt) + 2 * k) * h_out + oh) * w_out + ow;
    unsigned long long ox_idx = ((ni * (2 * kt) + 2 * k + 1) * h_out + oh) * w_out + ow;
    unsigned long long m_idx  = ((ni * kt + k) * h_out + oh) * w_out + ow;
    float h_im = (float)(oh * sh + r) - (float)ph + offset[oy_idx];
    float w_im = (float)(ow * sw + s) - (float)pw + offset[ox_idx];
    float m_val = mask[m_idx];

    long long y0 = (long long)floorf(h_im);
    long long x0 = (long long)floorf(w_im);
    float ly = h_im - (float)y0;
    float lx = w_im - (float)x0;
    float hy = 1.0f - ly;
    float hx = 1.0f - lx;

    float dm_acc = 0.0f, doy_acc = 0.0f, dox_acc = 0.0f;
    for (unsigned long long ic = 0; ic < c_in; ++ic) {
        unsigned long long img_b = (ni * c_in + ic) * h_in * w_in;
        float dv_dy, dv_dx;
        float val = bilinear_at(x + img_b, h_in, w_in, h_im, w_im, &dv_dy, &dv_dx);
        float g_tap = 0.0f;
        for (unsigned long long oc = 0; oc < c_out; ++oc) {
            float go = dy[((ni * c_out + oc) * h_out + oh) * w_out + ow];
            unsigned long long w_idx = (oc * c_in + ic) * kt + k;
            g_tap += go * w[w_idx];
            atomicAdd(&dw[w_idx], go * m_val * val);
        }
        dm_acc  += g_tap * val;
        doy_acc += g_tap * m_val * dv_dy;
        dox_acc += g_tap * m_val * dv_dx;
        float gm = g_tap * m_val;
        if (y0 >= 0 && y0 < (long long)h_in && x0 >= 0 && x0 < (long long)w_in)
            atomicAdd(&dx[img_b + (unsigned long long)y0 * w_in + (unsigned long long)x0], gm * hy * hx);
        if (y0 >= 0 && y0 < (long long)h_in && x0 + 1 >= 0 && x0 + 1 < (long long)w_in)
            atomicAdd(&dx[img_b + (unsigned long long)y0 * w_in + (unsigned long long)(x0 + 1)], gm * hy * lx);
        if (y0 + 1 >= 0 && y0 + 1 < (long long)h_in && x0 >= 0 && x0 < (long long)w_in)
            atomicAdd(&dx[img_b + (unsigned long long)(y0 + 1) * w_in + (unsigned long long)x0], gm * ly * hx);
        if (y0 + 1 >= 0 && y0 + 1 < (long long)h_in && x0 + 1 >= 0 && x0 + 1 < (long long)w_in)
            atomicAdd(&dx[img_b + (unsigned long long)(y0 + 1) * w_in + (unsigned long long)(x0 + 1)], gm * ly * lx);
    }
    dmask[m_idx] = dm_acc;
    doffset[oy_idx] = doy_acc;
    doffset[ox_idx] = dox_acc;
}

// 4. SpectralConv1d (FNO) Forward & Wirtinger Backward
__global__ void synop_s_fno1d_rfft(
    const float* __restrict__ x,
    float* __restrict__ xr,
    float* __restrict__ xi,
    unsigned long long b, unsigned long long c, unsigned long long len, unsigned long long modes,
    unsigned long long mode_scale_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * c * modes) return;
    unsigned long long k = idx % modes;
    unsigned long long bc = idx / modes;
    const float* row = x + bc * len;
    float two_pi_k = 6.2831853071795864769f * (float)k / (float)len;
    float sr = 0.0f, si = 0.0f;
    for (unsigned long long t = 0; t < len; ++t) {
        float sn, cs;
        __sincosf(two_pi_k * (float)t, &sn, &cs);
        float v = row[t];
        sr = fmaf(v, cs, sr);
        si = fmaf(-v, sn, si);
    }
    if (mode_scale_flag) {
        float ck = (k == 0ULL || ((len % 2ULL == 0ULL) && k == len / 2ULL)) ? 1.0f : 2.0f;
        float sc = ck / (float)len;
        sr *= sc; si *= sc;
    }
    xr[idx] = sr;
    xi[idx] = si;
}

__global__ void synop_s_fno1d_cmul_irfft(
    const float* __restrict__ xr,
    const float* __restrict__ xi,
    const float* __restrict__ wr,
    const float* __restrict__ wi,
    float* __restrict__ out,
    unsigned long long b, unsigned long long c_in, unsigned long long c_out,
    unsigned long long len, unsigned long long modes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * c_out * len) return;
    unsigned long long t = idx % len;
    unsigned long long boc = idx / len;
    unsigned long long oc = boc % c_out;
    unsigned long long bi = boc / c_out;
    float two_pi_t = 6.2831853071795864769f * (float)t / (float)len;
    float acc = 0.0f;
    for (unsigned long long k = 0; k < modes; ++k) {
        float yr = 0.0f, yi = 0.0f;
        for (unsigned long long ic = 0; ic < c_in; ++ic) {
            unsigned long long xi_idx = (bi * c_in + ic) * modes + k;
            unsigned long long wi_idx = (oc * c_in + ic) * modes + k;
            float r = xr[xi_idx], im = xi[xi_idx];
            float wrv = wr[wi_idx], wiv = wi[wi_idx];
            yr = fmaf(r, wrv, yr) - im * wiv;
            yi = fmaf(r, wiv, yi) + im * wrv;
        }
        float sn, cs;
        __sincosf(two_pi_t * (float)k, &sn, &cs);
        float ck = (k == 0ULL || ((len % 2ULL == 0ULL) && k == len / 2ULL)) ? 1.0f : 2.0f;
        acc += ck * (yr * cs - yi * sn);
    }
    out[idx] = acc / (float)len;
}

__global__ void synop_s_fno1d_bwd_dw(
    const float* __restrict__ dyr, const float* __restrict__ dyi,
    const float* __restrict__ xr,  const float* __restrict__ xi,
    float* __restrict__ dwr,       float* __restrict__ dwi,
    unsigned long long b, unsigned long long c_in, unsigned long long c_out, unsigned long long modes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c_out * c_in * modes) return;
    unsigned long long k = idx % modes;
    unsigned long long tt = idx / modes;
    unsigned long long ic = tt % c_in;
    unsigned long long oc = tt / c_in;
    float ar = 0.0f, ai = 0.0f;
    for (unsigned long long bi = 0; bi < b; ++bi) {
        unsigned long long gi = (bi * c_out + oc) * modes + k;
        unsigned long long xi_i = (bi * c_in + ic) * modes + k;
        float gr = dyr[gi], gim = dyi[gi];
        float r = xr[xi_i], im = xi[xi_i];
        ar += gr * r + gim * im;
        ai += -gr * im + gim * r;
    }
    dwr[idx] = ar;
    dwi[idx] = ai;
}

__global__ void synop_s_fno1d_bwd_dx(
    const float* __restrict__ dyr, const float* __restrict__ dyi,
    const float* __restrict__ wr,  const float* __restrict__ wi,
    float* __restrict__ dx,
    unsigned long long b, unsigned long long c_in, unsigned long long c_out,
    unsigned long long len, unsigned long long modes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * c_in * len) return;
    unsigned long long t = idx % len;
    unsigned long long bic = idx / len;
    unsigned long long ic = bic % c_in;
    unsigned long long bi = bic / c_in;
    float two_pi_t = 6.2831853071795864769f * (float)t / (float)len;
    float acc = 0.0f;
    for (unsigned long long k = 0; k < modes; ++k) {
        float dxr = 0.0f, dxi = 0.0f;
        for (unsigned long long oc = 0; oc < c_out; ++oc) {
            unsigned long long gi = (bi * c_out + oc) * modes + k;
            unsigned long long wi_i = (oc * c_in + ic) * modes + k;
            float gr = dyr[gi], gim = dyi[gi];
            float wrv = wr[wi_i], wiv = wi[wi_i];
            dxr += gr * wrv + gim * wiv;
            dxi += -gr * wiv + gim * wrv;
        }
        float sn, cs;
        __sincosf(two_pi_t * (float)k, &sn, &cs);
        acc += dxr * cs - dxi * sn;
    }
    dx[idx] = acc;
}

// 4b. O(L log L) cuFFT-backed SpectralConv1d pack / complex-matmul / unpack kernels!
__global__ void synop_s_pack_r2c(const float* __restrict__ x, float* __restrict__ c64, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { c64[2 * i] = x[i]; c64[2 * i + 1] = 0.0f; }
}

__global__ void synop_s_unpack_c2r_scale(const float* __restrict__ c64, float* __restrict__ y, unsigned long long n, unsigned long long scale_bits) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = c64[2 * i] * __uint_as_float((unsigned int)scale_bits); }
}

__global__ void synop_s_cufft_fno_cmul_fwd(
    const float* __restrict__ x_c64,
    const float* __restrict__ wr,
    const float* __restrict__ wi,
    float* __restrict__ y_c64,
    unsigned long long b, unsigned long long c_in, unsigned long long c_out,
    unsigned long long len, unsigned long long modes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * c_out * modes) return;
    unsigned long long k = idx % modes;
    unsigned long long boc = idx / modes;
    unsigned long long oc = boc % c_out;
    unsigned long long bi = boc / c_out;
    float ar = 0.0f, ai = 0.0f;
    for (unsigned long long ic = 0; ic < c_in; ++ic) {
        unsigned long long xi = ((bi * c_in + ic) * len + k) * 2ULL;
        unsigned long long wi_i = (oc * c_in + ic) * modes + k;
        float r = x_c64[xi], im = x_c64[xi + 1];
        float wrv = wr[wi_i], wiv = wi[wi_i];
        ar = fmaf(r, wrv, ar) - im * wiv;
        ai = fmaf(r, wiv, ai) + im * wrv;
    }
    float ck = (k == 0ULL || ((len % 2ULL == 0ULL) && k == len / 2ULL)) ? 1.0f : 2.0f;
    unsigned long long yi = ((bi * c_out + oc) * len + k) * 2ULL;
    y_c64[yi] = ar * ck;
    y_c64[yi + 1] = ai * ck;
}

__global__ void synop_s_cufft_fno_bwd_dw(
    const float* __restrict__ dy_c64,
    const float* __restrict__ x_c64,
    float* __restrict__ dwr,
    float* __restrict__ dwi,
    unsigned long long b, unsigned long long c_in, unsigned long long c_out,
    unsigned long long len, unsigned long long modes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c_out * c_in * modes) return;
    unsigned long long k = idx % modes;
    unsigned long long tt = idx / modes;
    unsigned long long ic = tt % c_in;
    unsigned long long oc = tt / c_in;
    float ck = ((k == 0ULL || ((len % 2ULL == 0ULL) && k == len / 2ULL)) ? 1.0f : 2.0f) / (float)len;
    float ar = 0.0f, ai = 0.0f;
    for (unsigned long long bi = 0; bi < b; ++bi) {
        unsigned long long gi = ((bi * c_out + oc) * len + k) * 2ULL;
        unsigned long long xi = ((bi * c_in + ic) * len + k) * 2ULL;
        float gr = dy_c64[gi] * ck, gim = dy_c64[gi + 1] * ck;
        float r = x_c64[xi], im = x_c64[xi + 1];
        ar += gr * r + gim * im;
        ai += -gr * im + gim * r;
    }
    dwr[idx] = ar;
    dwi[idx] = ai;
}

__global__ void synop_s_cufft_fno_bwd_dx_spec(
    const float* __restrict__ dy_c64,
    const float* __restrict__ wr,
    const float* __restrict__ wi,
    float* __restrict__ dx_c64,
    unsigned long long b, unsigned long long c_in, unsigned long long c_out,
    unsigned long long len, unsigned long long modes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * c_in * modes) return;
    unsigned long long k = idx % modes;
    unsigned long long bic = idx / modes;
    unsigned long long ic = bic % c_in;
    unsigned long long bi = bic / c_in;
    float ck = ((k == 0ULL || ((len % 2ULL == 0ULL) && k == len / 2ULL)) ? 1.0f : 2.0f) / (float)len;
    float dxr = 0.0f, dxi = 0.0f;
    for (unsigned long long oc = 0; oc < c_out; ++oc) {
        unsigned long long gi = ((bi * c_out + oc) * len + k) * 2ULL;
        unsigned long long wi_i = (oc * c_in + ic) * modes + k;
        float gr = dy_c64[gi] * ck, gim = dy_c64[gi + 1] * ck;
        float wrv = wr[wi_i], wiv = wi[wi_i];
        dxr += gr * wrv + gim * wiv;
        dxi += -gr * wiv + gim * wrv;
    }
    unsigned long long out_i = ((bi * c_in + ic) * len + k) * 2ULL;
    dx_c64[out_i] = dxr;
    dx_c64[out_i + 1] = dxi;
}

// 5. Selective State Space Scan (`SsmScan`) Forward & Reverse-Time Adjoint
__global__ void synop_s_ssm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ a,
    const float* __restrict__ b_in,
    const float* __restrict__ c_out,
    float* __restrict__ y_out,
    float* __restrict__ h_states,
    unsigned long long b, unsigned long long t_len, unsigned long long d, unsigned long long n_state
) {
    unsigned long long bd = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bd >= b * d) return;
    unsigned long long bi = bd / d;
    unsigned long long di = bd % d;
    float h[32];
    for (unsigned long long n = 0; n < n_state; ++n) h[n] = 0.0f;
    for (unsigned long long t = 0; t < t_len; ++t) {
        unsigned long long x_idx = (bi * t_len + t) * d + di;
        float xv = x[x_idx], av = a[x_idx];
        unsigned long long bc_b = (bi * t_len + t) * n_state;
        unsigned long long h_b = ((bi * t_len + t) * d + di) * n_state;
        float yv = 0.0f;
        for (unsigned long long n = 0; n < n_state; ++n) {
            h[n] = fmaf(av, h[n], b_in[bc_b + n] * xv);
            h_states[h_b + n] = h[n];
            yv = fmaf(c_out[bc_b + n], h[n], yv);
        }
        y_out[x_idx] = yv;
    }
}

__global__ void synop_s_ssm_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ a,
    const float* __restrict__ b_in,
    const float* __restrict__ c_out,
    const float* __restrict__ h_states,
    float* __restrict__ dx,
    float* __restrict__ da,
    float* __restrict__ db,
    float* __restrict__ dc,
    unsigned long long b, unsigned long long t_len, unsigned long long d, unsigned long long n_state
) {
    unsigned long long bd = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bd >= b * d) return;
    unsigned long long bi = bd / d;
    unsigned long long di = bd % d;
    float dh_next[32];
    for (unsigned long long n = 0; n < n_state; ++n) dh_next[n] = 0.0f;
    for (long long t = (long long)t_len - 1; t >= 0; --t) {
        unsigned long long tu = (unsigned long long)t;
        unsigned long long x_idx = (bi * t_len + tu) * d + di;
        float go = dy[x_idx], xv = x[x_idx], av = a[x_idx];
        unsigned long long bc_b = (bi * t_len + tu) * n_state;
        unsigned long long h_b = ((bi * t_len + tu) * d + di) * n_state;
        float dx_acc = 0.0f, da_acc = 0.0f;
        for (unsigned long long n = 0; n < n_state; ++n) {
            float hn = h_states[h_b + n];
            float h_prev = (t > 0) ? h_states[((bi * t_len + (tu - 1ULL)) * d + di) * n_state + n] : 0.0f;
            atomicAdd(&dc[bc_b + n], go * hn);
            float dh = dh_next[n] + go * c_out[bc_b + n];
            atomicAdd(&db[bc_b + n], dh * xv);
            dx_acc = fmaf(dh, b_in[bc_b + n], dx_acc);
            da_acc = fmaf(dh, h_prev, da_acc);
            dh_next[n] = dh * av;
        }
        dx[x_idx] = dx_acc;
        da[x_idx] = da_acc;
    }
}

// 6. TripletMarginLoss Forward + Backward (1 block per batch item)
__global__ void synop_s_triplet_fwd_bwd(
    const float* __restrict__ a,
    const float* __restrict__ p,
    const float* __restrict__ n_t,
    float* __restrict__ da,
    float* __restrict__ dp,
    float* __restrict__ dn,
    float* __restrict__ row_losses,
    unsigned long long b, unsigned long long d,
    unsigned long long margin_bits, unsigned long long eps_bits
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    if (bi >= b) return;
    unsigned long long base = bi * d;
    float margin = __uint_as_float((unsigned int)margin_bits);
    float eps = __uint_as_float((unsigned int)eps_bits);
    float sap = 0.0f, san = 0.0f;
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) {
        float dap = a[base + j] - p[base + j];
        float dan = a[base + j] - n_t[base + j];
        sap = fmaf(dap, dap, sap);
        san = fmaf(dan, dan, san);
    }
    float d_ap = sqrtf(block_sum_s(sap) + eps);
    float d_an = sqrtf(block_sum_s(san) + eps);
    float raw = d_ap - d_an + margin;
    if (threadIdx.x == 0) row_losses[bi] = (raw > 0.0f) ? raw : 0.0f;
    float inv_b = 1.0f / (float)b;
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) {
        if (raw > 0.0f) {
            float g_ap = (a[base + j] - p[base + j]) / d_ap;
            float g_an = (a[base + j] - n_t[base + j]) / d_an;
            da[base + j] = (g_ap - g_an) * inv_b;
            dp[base + j] = -g_ap * inv_b;
            dn[base + j] = g_an * inv_b;
        } else {
            da[base + j] = 0.0f;
            dp[base + j] = 0.0f;
            dn[base + j] = 0.0f;
        }
    }
}

// ---------- 8. 3D Spherical Harmonics (l=0,1,2) & E(3)/SE(3) Clebsch-Gordan TP ----------

__global__ void synop_s_sh_l012(
    const float* __restrict__ coords,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = coords[i * 3];
    float y = coords[i * 3 + 1];
    float z = coords[i * 3 + 2];
    float inv_r = rsqrtf(x * x + y * y + z * z + 1e-12f);
    float ux = x * inv_r, uy = y * inv_r, uz = z * inv_r;
    unsigned long long o = i * 9;
    const float S3 = 1.7320508075688772f;
    const float S5_H = 1.118033988749895f;
    const float S15 = 3.872983346207417f;
    const float S15_H = 1.9364916731037085f;
    out[o]     = 1.0f;
    out[o + 1] = S3 * uy;
    out[o + 2] = S3 * uz;
    out[o + 3] = S3 * ux;
    out[o + 4] = S15 * ux * uy;
    out[o + 5] = S15 * uy * uz;
    out[o + 6] = S5_H * (2.0f * uz * uz - ux * ux - uy * uy);
    out[o + 7] = S15 * ux * uz;
    out[o + 8] = S15_H * (ux * ux - uy * uy);
}

__global__ void synop_s_e3_cg_tp_fwd(
    const float* __restrict__ x,
    const float* __restrict__ y_sh,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long n, unsigned long long c_in, unsigned long long c_out
) {
    unsigned long long no = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (no >= n * c_out) return;
    unsigned long long ni = no / c_out;
    unsigned long long oc = no % c_out;
    const float INV_S2 = 0.7071067811865475f;
    const float INV_S3 = 0.5773502691896258f;
    const float INV_S5 = 0.4472135954999579f;
    const float INV_S6 = 0.4082482904638631f;

    unsigned long long yb = ni * 9;
    float y0 = y_sh[yb], y1 = y_sh[yb+1], y2 = y_sh[yb+2], y3 = y_sh[yb+3];
    float y4 = y_sh[yb+4], y5 = y_sh[yb+5], y6 = y_sh[yb+6], y7 = y_sh[yb+7], y8 = y_sh[yb+8];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;

    for (unsigned long long ic = 0; ic < c_in; ++ic) {
        unsigned long long xb = (ni * c_in + ic) * 9;
        unsigned long long wb = (oc * c_in + ic) * 9;
        float x0 = x[xb], x1 = x[xb+1], x2 = x[xb+2], x3 = x[xb+3];
        float x4 = x[xb+4], x5 = x[xb+5], x6 = x[xb+6], x7 = x[xb+7], x8 = x[xb+8];
        float w0 = w[wb], w1 = w[wb+1], w2 = w[wb+2];
        float w3 = w[wb+3], w4 = w[wb+4], w5 = w[wb+5];
        float w6 = w[wb+6], w7 = w[wb+7], w8 = w[wb+8];

        float dot1 = (x1 * y1 + x2 * y2 + x3 * y3) * INV_S3;
        float dot2 = (x4 * y4 + x5 * y5 + x6 * y6 + x7 * y7 + x8 * y8) * INV_S5;
        a0 += w0 * (x0 * y0) + w1 * dot1 + w2 * dot2;

        float cy = (x2 * y3 - x3 * y2) * INV_S2;
        float cz = (x3 * y1 - x1 * y3) * INV_S2;
        float cx = (x1 * y2 - x2 * y1) * INV_S2;
        a1 += w3 * (x0 * y1) + w4 * (x1 * y0) + w5 * cy;
        a2 += w3 * (x0 * y2) + w4 * (x2 * y0) + w5 * cz;
        a3 += w3 * (x0 * y3) + w4 * (x3 * y0) + w5 * cx;

        float t4 = (x3 * y1 + x1 * y3) * INV_S2;
        float t5 = (x1 * y2 + x2 * y1) * INV_S2;
        float t6 = (2.0f * x2 * y2 - x3 * y3 - x1 * y1) * INV_S6;
        float t7 = (x3 * y2 + x2 * y3) * INV_S2;
        float t8 = (x3 * y3 - x1 * y1) * INV_S2;
        a4 += w6 * (x0 * y4) + w7 * (x4 * y0) + w8 * t4;
        a5 += w6 * (x0 * y5) + w7 * (x5 * y0) + w8 * t5;
        a6 += w6 * (x0 * y6) + w7 * (x6 * y0) + w8 * t6;
        a7 += w6 * (x0 * y7) + w7 * (x7 * y0) + w8 * t7;
        a8 += w6 * (x0 * y8) + w7 * (x8 * y0) + w8 * t8;
    }
    unsigned long long ob = no * 9;
    out[ob] = a0; out[ob+1] = a1; out[ob+2] = a2; out[ob+3] = a3;
    out[ob+4] = a4; out[ob+5] = a5; out[ob+6] = a6; out[ob+7] = a7; out[ob+8] = a8;
}

__global__ void synop_s_e3_cg_tp_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ y_sh,
    const float* __restrict__ w,
    float* __restrict__ dx,
    unsigned long long n, unsigned long long c_in, unsigned long long c_out
) {
    unsigned long long ni_ic = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (ni_ic >= n * c_in) return;
    unsigned long long ni = ni_ic / c_in;
    unsigned long long ic = ni_ic % c_in;
    const float INV_S2 = 0.7071067811865475f;
    const float INV_S3 = 0.5773502691896258f;
    const float INV_S5 = 0.4472135954999579f;
    const float INV_S6 = 0.4082482904638631f;

    unsigned long long yb = ni * 9;
    float y0 = y_sh[yb], y1 = y_sh[yb+1], y2 = y_sh[yb+2], y3 = y_sh[yb+3];
    float y4 = y_sh[yb+4], y5 = y_sh[yb+5], y6 = y_sh[yb+6], y7 = y_sh[yb+7], y8 = y_sh[yb+8];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f, d8 = 0.0f;

    for (unsigned long long oc = 0; oc < c_out; ++oc) {
        unsigned long long ob = (ni * c_out + oc) * 9;
        unsigned long long wb = (oc * c_in + ic) * 9;
        float g0 = dy[ob], g1 = dy[ob+1], g2 = dy[ob+2], g3 = dy[ob+3];
        float g4 = dy[ob+4], g5 = dy[ob+5], g6 = dy[ob+6], g7 = dy[ob+7], g8 = dy[ob+8];
        float w0 = w[wb], w1 = w[wb+1], w2 = w[wb+2];
        float w3 = w[wb+3], w4 = w[wb+4], w5 = w[wb+5];
        float w6 = w[wb+6], w7 = w[wb+7], w8 = w[wb+8];

        float gw1 = g0 * w1 * INV_S3;
        float gw2 = g0 * w2 * INV_S5;
        float gw5 = w5 * INV_S2;
        float gw8_2 = w8 * INV_S2;
        float gw8_6 = w8 * INV_S6;

        d0 += g0 * w0 * y0
            + w3 * (g1 * y1 + g2 * y2 + g3 * y3)
            + w6 * (g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7 + g8 * y8);
        d1 += gw1 * y1 + w4 * g1 * y0 + gw5 * (g3 * y2 - g2 * y3)
            + gw8_2 * (g4 * y3 + g5 * y2 - g8 * y1) - gw8_6 * g6 * y1;
        d2 += gw1 * y2 + w4 * g2 * y0 + gw5 * (g1 * y3 - g3 * y1)
            + gw8_2 * (g5 * y1 + g7 * y3) + gw8_6 * (2.0f * g6 * y2);
        d3 += gw1 * y3 + w4 * g3 * y0 + gw5 * (g2 * y1 - g1 * y2)
            + gw8_2 * (g4 * y1 + g7 * y2 + g8 * y3) - gw8_6 * g6 * y3;
        d4 += gw2 * y4 + w7 * g4 * y0;
        d5 += gw2 * y5 + w7 * g5 * y0;
        d6 += gw2 * y6 + w7 * g6 * y0;
        d7 += gw2 * y7 + w7 * g7 * y0;
        d8 += gw2 * y8 + w7 * g8 * y0;
    }
    unsigned long long xb = ni_ic * 9;
    dx[xb] = d0; dx[xb+1] = d1; dx[xb+2] = d2; dx[xb+3] = d3;
    dx[xb+4] = d4; dx[xb+5] = d5; dx[xb+6] = d6; dx[xb+7] = d7; dx[xb+8] = d8;
}

__global__ void synop_s_e3_cg_tp_bwd_dysh(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dy_sh,
    unsigned long long n, unsigned long long c_in, unsigned long long c_out
) {
    unsigned long long ni = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (ni >= n) return;
    const float INV_S2 = 0.7071067811865475f;
    const float INV_S3 = 0.5773502691896258f;
    const float INV_S5 = 0.4472135954999579f;
    const float INV_S6 = 0.4082482904638631f;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f, d8 = 0.0f;

    for (unsigned long long oc = 0; oc < c_out; ++oc) {
        unsigned long long ob = (ni * c_out + oc) * 9;
        float g0 = dy[ob], g1 = dy[ob+1], g2 = dy[ob+2], g3 = dy[ob+3];
        float g4 = dy[ob+4], g5 = dy[ob+5], g6 = dy[ob+6], g7 = dy[ob+7], g8 = dy[ob+8];
        for (unsigned long long ic = 0; ic < c_in; ++ic) {
            unsigned long long xb = (ni * c_in + ic) * 9;
            unsigned long long wb = (oc * c_in + ic) * 9;
            float x0 = x[xb], x1 = x[xb+1], x2 = x[xb+2], x3 = x[xb+3];
            float x4 = x[xb+4], x5 = x[xb+5], x6 = x[xb+6], x7 = x[xb+7], x8 = x[xb+8];
            float w0 = w[wb], w1 = w[wb+1], w2 = w[wb+2];
            float w3 = w[wb+3], w4 = w[wb+4], w5 = w[wb+5];
            float w6 = w[wb+6], w7 = w[wb+7], w8 = w[wb+8];

            float gw1 = g0 * w1 * INV_S3;
            float gw2 = g0 * w2 * INV_S5;
            float gw5 = w5 * INV_S2;
            float gw8_2 = w8 * INV_S2;
            float gw8_6 = w8 * INV_S6;

            d0 += g0 * w0 * x0
                + w4 * (g1 * x1 + g2 * x2 + g3 * x3)
                + w7 * (g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7 + g8 * x8);
            d1 += gw1 * x1 + w3 * g1 * x0 + gw5 * (g2 * x3 - g3 * x2)
                + gw8_2 * (g4 * x3 + g5 * x2 - g8 * x1) - gw8_6 * g6 * x1;
            d2 += gw1 * x2 + w3 * g2 * x0 + gw5 * (g3 * x1 - g1 * x3)
                + gw8_2 * (g5 * x1 + g7 * x3) + gw8_6 * (2.0f * g6 * x2);
            d3 += gw1 * x3 + w3 * g3 * x0 + gw5 * (g1 * x2 - g2 * x1)
                + gw8_2 * (g4 * x1 + g7 * x2 + g8 * x3) - gw8_6 * g6 * x3;
            d4 += gw2 * x4 + w6 * g4 * x0;
            d5 += gw2 * x5 + w6 * g5 * x0;
            d6 += gw2 * x6 + w6 * g6 * x0;
            d7 += gw2 * x7 + w6 * g7 * x0;
            d8 += gw2 * x8 + w6 * g8 * x0;
        }
    }
    unsigned long long yb = ni * 9;
    dy_sh[yb] = d0; dy_sh[yb+1] = d1; dy_sh[yb+2] = d2; dy_sh[yb+3] = d3;
    dy_sh[yb+4] = d4; dy_sh[yb+5] = d5; dy_sh[yb+6] = d6; dy_sh[yb+7] = d7; dy_sh[yb+8] = d8;
}

__global__ void synop_s_e3_cg_tp_bwd_dw(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ y_sh,
    float* __restrict__ dw,
    unsigned long long n, unsigned long long c_in, unsigned long long c_out
) {
    unsigned long long oc_ic = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oc_ic >= c_out * c_in) return;
    unsigned long long oc = oc_ic / c_in;
    unsigned long long ic = oc_ic % c_in;
    const float INV_S2 = 0.7071067811865475f;
    const float INV_S3 = 0.5773502691896258f;
    const float INV_S5 = 0.4472135954999579f;
    const float INV_S6 = 0.4082482904638631f;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    float w5 = 0.0f, w6 = 0.0f, w7 = 0.0f, w8 = 0.0f;
    for (unsigned long long ni = 0; ni < n; ++ni) {
        unsigned long long ob = (ni * c_out + oc) * 9;
        unsigned long long xb = (ni * c_in + ic) * 9;
        unsigned long long yb = ni * 9;
        float g0 = dy[ob], g1 = dy[ob+1], g2 = dy[ob+2], g3 = dy[ob+3];
        float g4 = dy[ob+4], g5 = dy[ob+5], g6 = dy[ob+6], g7 = dy[ob+7], g8 = dy[ob+8];
        float x0 = x[xb], x1 = x[xb+1], x2 = x[xb+2], x3 = x[xb+3];
        float x4 = x[xb+4], x5 = x[xb+5], x6 = x[xb+6], x7 = x[xb+7], x8 = x[xb+8];
        float y0 = y_sh[yb], y1 = y_sh[yb+1], y2 = y_sh[yb+2], y3 = y_sh[yb+3];
        float y4 = y_sh[yb+4], y5 = y_sh[yb+5], y6 = y_sh[yb+6], y7 = y_sh[yb+7], y8 = y_sh[yb+8];

        w0 += g0 * (x0 * y0);
        w1 += g0 * (x1 * y1 + x2 * y2 + x3 * y3) * INV_S3;
        w2 += g0 * (x4 * y4 + x5 * y5 + x6 * y6 + x7 * y7 + x8 * y8) * INV_S5;
        w3 += x0 * (g1 * y1 + g2 * y2 + g3 * y3);
        w4 += y0 * (g1 * x1 + g2 * x2 + g3 * x3);
        w5 += (g1 * (x2 * y3 - x3 * y2) + g2 * (x3 * y1 - x1 * y3) + g3 * (x1 * y2 - x2 * y1)) * INV_S2;
        w6 += x0 * (g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7 + g8 * y8);
        w7 += y0 * (g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7 + g8 * x8);
        w8 += g4 * (x3 * y1 + x1 * y3) * INV_S2
            + g5 * (x1 * y2 + x2 * y1) * INV_S2
            + g6 * (2.0f * x2 * y2 - x3 * y3 - x1 * y1) * INV_S6
            + g7 * (x3 * y2 + x2 * y3) * INV_S2
            + g8 * (x3 * y3 - x1 * y1) * INV_S2;
    }
    unsigned long long wb = oc_ic * 9;
    dw[wb] = w0; dw[wb+1] = w1; dw[wb+2] = w2; dw[wb+3] = w3; dw[wb+4] = w4;
    dw[wb+5] = w5; dw[wb+6] = w6; dw[wb+7] = w7; dw[wb+8] = w8;
}

// ---------- 9. 3D Sparse Voxel Rulebook Submanifold Convolution (Zero-Atomic) ----------

__global__ void synop_s_spconv3d_fwd(
    const float* __restrict__ feats,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const unsigned int* __restrict__ out_ptr,
    const unsigned int* __restrict__ out_in,
    const unsigned int* __restrict__ out_tap,
    float* __restrict__ out,
    unsigned long long n_active, unsigned long long c_in, unsigned long long c_out,
    unsigned long long has_bias
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active * c_out) return;
    unsigned long long oi = idx / c_out;
    unsigned long long oc = idx % c_out;
    unsigned int start = out_ptr[oi];
    unsigned int end = out_ptr[oi + 1];
    float acc = has_bias ? bias[oc] : 0.0f;
    for (unsigned int r = start; r < end; ++r) {
        unsigned long long ii = (unsigned long long)out_in[r];
        unsigned long long tap = (unsigned long long)out_tap[r];
        unsigned long long fb = ii * c_in;
        unsigned long long wb = tap * c_in * c_out;
        for (unsigned long long ic = 0; ic < c_in; ++ic) {
            acc = fmaf(feats[fb + ic], weight[wb + ic * c_out + oc], acc);
        }
    }
    out[idx] = acc;
}

__global__ void synop_s_spconv3d_bwd_df(
    const float* __restrict__ dy,
    const float* __restrict__ weight,
    const unsigned int* __restrict__ in_ptr,
    const unsigned int* __restrict__ in_out,
    const unsigned int* __restrict__ in_tap,
    float* __restrict__ dfeats,
    unsigned long long n_active, unsigned long long c_in, unsigned long long c_out
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active * c_in) return;
    unsigned long long ii = idx / c_in;
    unsigned long long ic = idx % c_in;
    unsigned int start = in_ptr[ii];
    unsigned int end = in_ptr[ii + 1];
    float acc = 0.0f;
    for (unsigned int r = start; r < end; ++r) {
        unsigned long long oi = (unsigned long long)in_out[r];
        unsigned long long tap = (unsigned long long)in_tap[r];
        unsigned long long dyb = oi * c_out;
        unsigned long long wb = (tap * c_in + ic) * c_out;
        for (unsigned long long oc = 0; oc < c_out; ++oc) {
            acc = fmaf(dy[dyb + oc], weight[wb + oc], acc);
        }
    }
    dfeats[idx] = acc;
}

__global__ void synop_s_spconv3d_bwd_dw(
    const float* __restrict__ dy,
    const float* __restrict__ feats,
    const unsigned int* __restrict__ tap_ptr,
    const unsigned int* __restrict__ tap_in,
    const unsigned int* __restrict__ tap_out,
    float* __restrict__ dweight,
    unsigned long long k_vol, unsigned long long c_in, unsigned long long c_out
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k_vol * c_in * c_out) return;
    unsigned long long oc = idx % c_out;
    unsigned long long ic = (idx / c_out) % c_in;
    unsigned long long tap = idx / (c_in * c_out);
    unsigned int start = tap_ptr[tap];
    unsigned int end = tap_ptr[tap + 1];
    float acc = 0.0f;
    for (unsigned int r = start; r < end; ++r) {
        unsigned long long ii = (unsigned long long)tap_in[r];
        unsigned long long oi = (unsigned long long)tap_out[r];
        acc = fmaf(feats[ii * c_in + ic], dy[oi * c_out + oc], acc);
    }
    dweight[idx] = acc;
}

__global__ void synop_s_spconv3d_bwd_db(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    unsigned long long n_active, unsigned long long c_out
) {
    unsigned long long oc = blockIdx.x;
    if (oc >= c_out) return;
    float s = 0.0f;
    for (unsigned long long oi = threadIdx.x; oi < n_active; oi += blockDim.x) {
        s += dy[oi * c_out + oc];
    }
    float tot = block_sum_s(s);
    if (threadIdx.x == 0) dbias[oc] = tot;
}

// ============================================================================
// Unified Linear Attention / GLA / Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA
// Fused CUDA Recurrence Kernel (1 thread per (b, h, vi) state column in registers)
// ============================================================================
__global__ void synop_s_linear_attn_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ k_erase,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    float* __restrict__ y_out,
    float* __restrict__ state_out,
    unsigned long long b,
    unsigned long long h,
    unsigned long long t_len,
    unsigned long long d_k,
    unsigned long long d_v,
    unsigned long long decay_is_vec,
    unsigned long long use_delta,
    unsigned long long has_init
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b * h * d_v;
    if (idx >= total) return;

    unsigned long long vi = idx % d_v;
    unsigned long long bh = idx / d_v;
    unsigned long long state_bh_base = bh * d_k * d_v;

    float col[256];
    if (has_init != 0ULL) {
        for (unsigned long long di = 0; di < d_k; ++di) {
            col[di] = state_in[state_bh_base + di * d_v + vi];
        }
    } else {
        for (unsigned long long di = 0; di < d_k; ++di) {
            col[di] = 0.0f;
        }
    }

    for (unsigned long long t = 0; t < t_len; ++t) {
        unsigned long long bht = bh * t_len + t;
        unsigned long long k_base = bht * d_k;
        float v_val = v[bht * d_v + vi];
        float beta_t = beta[bht];

        // 1. Decay S <- Diag(alpha_t) * S (scalar gate or channel-wise vector decay for KDA/GLA/GDN-2)
        if (decay_is_vec != 0ULL) {
            for (unsigned long long di = 0; di < d_k; ++di) {
                col[di] *= alpha[k_base + di];
            }
        } else {
            float g = alpha[bht];
            for (unsigned long long di = 0; di < d_k; ++di) {
                col[di] *= g;
            }
        }

        // 2. Delta-rule erasure (GDN / GDN-2 / KDA / DeltaNet) or additive write (GLA / SSD)
        float delta;
        if (use_delta != 0ULL) {
            float u = 0.0f;
            for (unsigned long long di = 0; di < d_k; ++di) {
                u = fmaf(k_erase[k_base + di], col[di], u);
            }
            delta = beta_t * (v_val - u);
        } else {
            delta = beta_t * v_val;
        }

        // 3. Rank-1 state update + query readout in registers
        float yv = 0.0f;
        for (unsigned long long di = 0; di < d_k; ++di) {
            float s_new = fmaf(k[k_base + di], delta, col[di]);
            col[di] = s_new;
            yv = fmaf(q[k_base + di], s_new, yv);
        }
        y_out[bht * d_v + vi] = yv;
    }

    for (unsigned long long di = 0; di < d_k; ++di) {
        state_out[state_bh_base + di * d_v + vi] = col[di];
    }
}

} // extern "C"
"#;

fn compile_s_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_SPECIALIZED_KERNELS_SRC.as_bytes(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv3d_fwd_f32(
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
    let (b_buf, hb): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (w.buffer(), 0),
    };
    let kern = compile_s_fn(ctx, "synop_s_conv3d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), b_buf, out.buffer()];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64, xd[4] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64, wd[4] as u64,
        od[2] as u64, od[3] as u64, od[4] as u64,
        stride[0] as u64, stride[1] as u64, stride[2] as u64,
        padding[0] as u64, padding[1] as u64, padding[2] as u64,
        hb,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv3d_bwd_f32(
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
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64, xd[4] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64, wd[4] as u64,
        od[2] as u64, od[3] as u64, od[4] as u64,
        stride[0] as u64, stride[1] as u64, stride[2] as u64,
        padding[0] as u64, padding[1] as u64, padding[2] as u64,
    ];
    let k_dx = compile_s_fn(ctx, "synop_s_conv3d_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 3] = [dy.buffer(), w.buffer(), dx.buffer()];
    let a_dx = KernelArgs::new(LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256), &b_dx, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dx.as_ref(), &a_dx, &ctx.exec_ctx())?;

    let k_dw = compile_s_fn(ctx, "synop_s_conv3d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dw.buffer()];
    let a_dw = KernelArgs::new(LaunchGrid::new_1d(dw.numel() as u32, 256), &b_dw, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dw.as_ref(), &a_dw, &ctx.exec_ctx())?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, wd[0], od[2] * od[3] * od[4], db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv_transpose2d_fwd_f32(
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
    let (b_buf, hb): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (w.buffer(), 0),
    };
    let kern = compile_s_fn(ctx, "synop_s_convt2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), b_buf, out.buffer()];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[1] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
        hb,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv_transpose2d_bwd_f32(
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
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[1] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
    ];
    let k_dx = compile_s_fn(ctx, "synop_s_convt2d_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 3] = [dy.buffer(), w.buffer(), dx.buffer()];
    let a_dx = KernelArgs::new(LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256), &b_dx, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dx.as_ref(), &a_dx, &ctx.exec_ctx())?;

    let k_dw = compile_s_fn(ctx, "synop_s_convt2d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dw.buffer()];
    let a_dw = KernelArgs::new(LaunchGrid::new_1d(dw.numel() as u32, 256), &b_dw, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dw.as_ref(), &a_dw, &ctx.exec_ctx())?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, wd[1], od[2] * od[3], db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_deform_conv2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let kern = compile_s_fn(ctx, "synop_s_dcnv2_fwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [x.buffer(), w.buffer(), offset.buffer(), mask.buffer(), out.buffer()];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_deform_conv2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    doffset: &mut DenseTensor,
    dmask: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    cuda_zero_f32(ctx, dw)?;
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let kern = compile_s_fn(ctx, "synop_s_dcnv2_bwd_all")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        dy.buffer(), x.buffer(), w.buffer(), offset.buffer(), mask.buffer(),
        dx.buffer(), dw.buffer(), doffset.buffer(), dmask.buffer(),
    ];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
    ];
    let total = xd[0] * wd[2] * wd[3] * od[2] * od[3];
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_spectral_conv1d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);

    // Fast O(L log L) path using cached `CudaFftService` (`libcufft.so.11`)!
    if let Some(fft) = ctx.cuda_fft() {
        let x_c64 = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let x_fft = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let mut y_fft = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;
        let y_c64 = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;

        let k_pack = compile_s_fn(ctx, "synop_s_pack_r2c")?;
        let n_in = b * c_in * len;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_pack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_in.div_ceil(256) as u32, 256),
                &[x.buffer(), x_c64.buffer()],
                &[n_in as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_in, false, x_c64.buffer(), x_fft.buffer())?;

        cuda_zero_f32(ctx, &mut y_fft)?;
        let k_cmul = compile_s_fn(ctx, "synop_s_cufft_fno_cmul_fwd")?;
        let n_m = b * c_out * modes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_cmul.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_m.div_ceil(256) as u32, 256),
                &[x_fft.buffer(), w_real.buffer(), w_imag.buffer(), y_fft.buffer()],
                &[b as u64, c_in as u64, c_out as u64, len as u64, modes as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_out, true, y_fft.buffer(), y_c64.buffer())?;

        let k_unpack = compile_s_fn(ctx, "synop_s_unpack_c2r_scale")?;
        let n_out = b * c_out * len;
        let inv_l = 1.0f32 / (len as f32);
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_unpack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_out.div_ceil(256) as u32, 256),
                &[y_c64.buffer(), out.buffer()],
                &[n_out as u64, inv_l.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    let xr = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;
    let xi = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;

    let k_rfft = compile_s_fn(ctx, "synop_s_fno1d_rfft")?;
    let b_rfft: [&dyn DeviceBuffer; 3] = [x.buffer(), xr.buffer(), xi.buffer()];
    let s_rfft = [b as u64, c_in as u64, len as u64, modes as u64, 0u64];
    let a_rfft = KernelArgs::new(LaunchGrid::new_1d((b * c_in * modes).div_ceil(256) as u32, 256), &b_rfft, &s_rfft);
    ctx.device().launch(ctx.stream().as_ref(), k_rfft.as_ref(), &a_rfft, &ctx.exec_ctx())?;

    let k_out = compile_s_fn(ctx, "synop_s_fno1d_cmul_irfft")?;
    let b_out: [&dyn DeviceBuffer; 5] = [xr.buffer(), xi.buffer(), w_real.buffer(), w_imag.buffer(), out.buffer()];
    let s_out = [b as u64, c_in as u64, c_out as u64, len as u64, modes as u64];
    let a_out = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &b_out, &s_out);
    ctx.device().launch(ctx.stream().as_ref(), k_out.as_ref(), &a_out, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_spectral_conv1d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    dx: &mut DenseTensor,
    dw_real: &mut DenseTensor,
    dw_imag: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);

    // Fast O(L log L) Wirtinger backward path using cached `CudaFftService`!
    if let Some(fft) = ctx.cuda_fft() {
        let x_c64 = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let x_fft = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let dy_c64 = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;
        let dy_fft = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;
        let mut dx_fft = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let dx_c64 = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;

        let k_pack = compile_s_fn(ctx, "synop_s_pack_r2c")?;
        let n_in = b * c_in * len;
        let n_out = b * c_out * len;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_pack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_in.div_ceil(256) as u32, 256),
                &[x.buffer(), x_c64.buffer()],
                &[n_in as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_pack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_out.div_ceil(256) as u32, 256),
                &[dy.buffer(), dy_c64.buffer()],
                &[n_out as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_in, false, x_c64.buffer(), x_fft.buffer())?;
        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_out, false, dy_c64.buffer(), dy_fft.buffer())?;

        let k_dw = compile_s_fn(ctx, "synop_s_cufft_fno_bwd_dw")?;
        let n_w = c_out * c_in * modes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_dw.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_w.div_ceil(256) as u32, 256),
                &[dy_fft.buffer(), x_fft.buffer(), dw_real.buffer(), dw_imag.buffer()],
                &[b as u64, c_in as u64, c_out as u64, len as u64, modes as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        cuda_zero_f32(ctx, &mut dx_fft)?;
        let k_dx_s = compile_s_fn(ctx, "synop_s_cufft_fno_bwd_dx_spec")?;
        let n_m = b * c_in * modes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_dx_s.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_m.div_ceil(256) as u32, 256),
                &[dy_fft.buffer(), w_real.buffer(), w_imag.buffer(), dx_fft.buffer()],
                &[b as u64, c_in as u64, c_out as u64, len as u64, modes as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_in, true, dx_fft.buffer(), dx_c64.buffer())?;

        let k_unpack = compile_s_fn(ctx, "synop_s_unpack_c2r_scale")?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_unpack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_in.div_ceil(256) as u32, 256),
                &[dx_c64.buffer(), dx.buffer()],
                &[n_in as u64, 1.0f32.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    let xr = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;
    let xi = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;
    let dyr = DenseTensor::allocate(ctx, &[b as i64, c_out as i64, modes as i64], x.dtype())?;
    let dyi = DenseTensor::allocate(ctx, &[b as i64, c_out as i64, modes as i64], x.dtype())?;

    let k_rfft = compile_s_fn(ctx, "synop_s_fno1d_rfft")?;
    let b1: [&dyn DeviceBuffer; 3] = [x.buffer(), xr.buffer(), xi.buffer()];
    let s1 = [b as u64, c_in as u64, len as u64, modes as u64, 0u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_rfft.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((b * c_in * modes).div_ceil(256) as u32, 256), &b1, &s1),
        &ctx.exec_ctx(),
    )?;

    let b2: [&dyn DeviceBuffer; 3] = [dy.buffer(), dyr.buffer(), dyi.buffer()];
    let s2 = [b as u64, c_out as u64, len as u64, modes as u64, 1u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_rfft.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((b * c_out * modes).div_ceil(256) as u32, 256), &b2, &s2),
        &ctx.exec_ctx(),
    )?;

    let k_dw = compile_s_fn(ctx, "synop_s_fno1d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 6] = [dyr.buffer(), dyi.buffer(), xr.buffer(), xi.buffer(), dw_real.buffer(), dw_imag.buffer()];
    let s_dw = [b as u64, c_in as u64, c_out as u64, modes as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dw.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((c_out * c_in * modes).div_ceil(256) as u32, 256), &b_dw, &s_dw),
        &ctx.exec_ctx(),
    )?;

    let k_dx = compile_s_fn(ctx, "synop_s_fno1d_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 5] = [dyr.buffer(), dyi.buffer(), w_real.buffer(), w_imag.buffer(), dx.buffer()];
    let s_dx = [b as u64, c_in as u64, c_out as u64, len as u64, modes as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dx.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256), &b_dx, &s_dx),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_ssm_scan_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    y_out: &mut DenseTensor,
    h_states: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];
    let kern = compile_s_fn(ctx, "synop_s_ssm_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(), a.buffer(), b_in.buffer(), c_out.buffer(), y_out.buffer(), h_states.buffer(),
    ];
    let scalars = [b as u64, t_len as u64, d as u64, n_state as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d((b * d).div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_ssm_scan_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    h_states: &DenseTensor,
    dx: &mut DenseTensor,
    da: &mut DenseTensor,
    db: &mut DenseTensor,
    dc: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, db)?;
    cuda_zero_f32(ctx, dc)?;
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];
    let kern = compile_s_fn(ctx, "synop_s_ssm_bwd")?;
    let bufs: [&dyn DeviceBuffer; 10] = [
        dy.buffer(), x.buffer(), a.buffer(), b_in.buffer(), c_out.buffer(), h_states.buffer(),
        dx.buffer(), da.buffer(), db.buffer(), dc.buffer(),
    ];
    let scalars = [b as u64, t_len as u64, d as u64, n_state as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d((b * d).div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_triplet_margin_fwd_bwd_f32(
    ctx: &ComputeContext,
    anchor: &DenseTensor,
    positive: &DenseTensor,
    negative: &DenseTensor,
    margin: f32,
    eps: f32,
    da: &mut DenseTensor,
    dp: &mut DenseTensor,
    dn: &mut DenseTensor,
) -> ComputeResult<f32> {
    let (b, d) = (anchor.dims()[0], anchor.dims()[1]);
    let row_losses = DenseTensor::allocate(ctx, &[b as i64], anchor.dtype())?;
    let kern = compile_s_fn(ctx, "synop_s_triplet_fwd_bwd")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        anchor.buffer(), positive.buffer(), negative.buffer(),
        da.buffer(), dp.buffer(), dn.buffer(), row_losses.buffer(),
    ];
    let scalars = [b as u64, d as u64, margin.to_bits() as u64, eps.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(b as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host = row_losses.to_f32_vec(ctx)?;
    Ok((host.into_iter().map(|v| v as f64).sum::<f64>() / b as f64) as f32)
}

pub fn cuda_spherical_harmonics_l012_f32(
    ctx: &ComputeContext,
    coords: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = coords.dims()[0];
    let kern = compile_s_fn(ctx, "synop_s_sh_l012")?;
    let bufs: [&dyn DeviceBuffer; 2] = [coords.buffer(), out.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_e3_cg_tp_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let kern = compile_s_fn(ctx, "synop_s_e3_cg_tp_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), y_sh.buffer(), w.buffer(), out.buffer()];
    let scalars = [n as u64, c_in as u64, c_out as u64];
    let args = KernelArgs::new(
        LaunchGrid::new_1d((n * c_out).div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_e3_cg_tp_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    dx: &mut DenseTensor,
    dy_sh: &mut DenseTensor,
    dw: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let scalars = [n as u64, c_in as u64, c_out as u64];

    let k_dx = compile_s_fn(ctx, "synop_s_e3_cg_tp_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 4] = [dy.buffer(), y_sh.buffer(), w.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dx.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((n * c_in).div_ceil(256) as u32, 256), &b_dx, &scalars),
        &ctx.exec_ctx(),
    )?;

    let k_dy = compile_s_fn(ctx, "synop_s_e3_cg_tp_bwd_dysh")?;
    let b_dy: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), w.buffer(), dy_sh.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dy.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &b_dy, &scalars),
        &ctx.exec_ctx(),
    )?;

    let k_dw = compile_s_fn(ctx, "synop_s_e3_cg_tp_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), y_sh.buffer(), dw.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dw.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((c_out * c_in).div_ceil(256) as u32, 256),
            &b_dw,
            &scalars,
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sparse_conv3d_fwd_f32(
    ctx: &ComputeContext,
    feats: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    out_ptr: &DenseTensor,
    out_in: &DenseTensor,
    out_tap: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let c_in = feats.dims()[1];
    let c_out = weight.dims()[2];
    let (b_buf, hb): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (weight.buffer(), 0),
    };
    let kern = compile_s_fn(ctx, "synop_s_spconv3d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        feats.buffer(),
        weight.buffer(),
        b_buf,
        out_ptr.buffer(),
        out_in.buffer(),
        out_tap.buffer(),
        out.buffer(),
    ];
    let scalars = [n_active as u64, c_in as u64, c_out as u64, hb];
    let args = KernelArgs::new(
        LaunchGrid::new_1d((n_active * c_out).div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sparse_conv3d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    feats: &DenseTensor,
    weight: &DenseTensor,
    in_ptr: &DenseTensor,
    in_out: &DenseTensor,
    in_tap: &DenseTensor,
    tap_ptr: &DenseTensor,
    tap_in: &DenseTensor,
    tap_out: &DenseTensor,
    dfeats: &mut DenseTensor,
    dweight: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let k_vol = weight.dims()[0];
    let c_in = weight.dims()[1];
    let c_out = weight.dims()[2];

    let k_df = compile_s_fn(ctx, "synop_s_spconv3d_bwd_df")?;
    let b_df: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        weight.buffer(),
        in_ptr.buffer(),
        in_out.buffer(),
        in_tap.buffer(),
        dfeats.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_df.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((n_active * c_in).div_ceil(256) as u32, 256),
            &b_df,
            &[n_active as u64, c_in as u64, c_out as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    let k_dw = compile_s_fn(ctx, "synop_s_spconv3d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        feats.buffer(),
        tap_ptr.buffer(),
        tap_in.buffer(),
        tap_out.buffer(),
        dweight.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dw.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((k_vol * c_in * c_out).div_ceil(256) as u32, 256),
            &b_dw,
            &[k_vol as u64, c_in as u64, c_out as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    if let Some(db) = dbias {
        let k_db = compile_s_fn(ctx, "synop_s_spconv3d_bwd_db")?;
        let b_db: [&dyn DeviceBuffer; 2] = [dy.buffer(), db.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_db.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(c_out as u32, 256),
                &b_db,
                &[n_active as u64, c_out as u64],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(())
}

/// Launches fused NVRTC CUDA kernel `synop_s_linear_attn_fwd` for Linear Attention / GLA /
/// Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA.
#[allow(clippy::too_many_arguments)]
pub fn cuda_linear_attn_recurrence_fwd_f32(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    k_erase: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
    y_out: &mut DenseTensor,
    final_state: &mut DenseTensor,
    decay_is_vec: bool,
    use_delta: bool,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h, t_len, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let d_v = v.dims()[3];
    let kern = compile_s_fn(ctx, "synop_s_linear_attn_fwd")?;
    let state_in_buf: &dyn DeviceBuffer = match init_state {
        Some(st) => st.buffer(),
        None => final_state.buffer(), // unread when has_init == 0
    };
    let bufs: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k.buffer(),
        k_erase.buffer(),
        v.buffer(),
        alpha.buffer(),
        beta.buffer(),
        state_in_buf,
        y_out.buffer(),
        final_state.buffer(),
    ];
    let scalars = [
        b as u64,
        h as u64,
        t_len as u64,
        d_k as u64,
        d_v as u64,
        if decay_is_vec { 1u64 } else { 0u64 },
        if use_delta { 1u64 } else { 0u64 },
        if init_state.is_some() { 1u64 } else { 0u64 },
    ];
    let total = b * h * d_v;
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
