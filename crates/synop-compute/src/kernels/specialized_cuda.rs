//! Specialized CUDA NVRTC Kernels (Forward + Backward) matching `specialized_cpu.rs`
//! on NVIDIA GPUs (RTX 6000 Ada SM 8.9+):
//! - `Conv3d`, `ConvTranspose2d`, `DeformConv2d` (DCNv2 4-way backward),
//! - `SpectralConv1d` (FNO RFFT/IRFFT + Wirtinger adjoint),
//! - `SsmScan` (`Mamba2`-style selective scan forward + reverse-time BPTT adjoint),
//! - `TripletMarginLoss`.

use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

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

} // extern "C"
"#;

fn compile_s_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_kernel(entry, |dev| {
        let spec = KernelSpec::new(
            entry,
            entry,
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_SPECIALIZED_KERNELS_SRC.as_bytes(),
        );
        dev.compile_kernel(&spec)
    })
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
