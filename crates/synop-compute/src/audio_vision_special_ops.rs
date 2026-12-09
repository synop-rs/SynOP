//! L1 Extended Special-Domain Compute Ops (`synop-compute::audio_vision_special_ops`).
//!
//! Covers 4 high-demand domains with zero external crates and live CUDA NVRTC acceleration:
//! 1. **SNN AELIF (AdEx)**: Brette-Gerstner Adaptive Exponential LIF forward (CUDA + CPU) &
//!    exact coupled 2D `(V, w)` surrogate-gradient backward.
//! 2. **`torchaudio` Primitives & RNN-T Loss**: Slaney/HTK Mel filterbank, `amplitude_to_db`,
//!    orthonormal DCT-II & `mfcc`, `compute_deltas`, momentum `griffin_lim`, Kaiser-windowed
//!    `resample_sinc`, `preemphasis`, `mu_law_encode`/`decode`, Philox `spec_augment`, and
//!    exact log-semiring 2D lattice `rnnt_loss_fwd_bwd` (CUDA + CPU).
//! 3. **`torchvision` / `timm` Vision Ops**: `roi_align_2d` (CUDA + CPU), `grid_sample_2d`
//!    (CUDA + CPU), `box_iou_matrix`, `nms_2d`, `giou_loss_boxes`, and Swin `window_partition_2d`
//!    / `window_reverse_2d` / `cyclic_shift_2d`.
//! 4. **3D Neural Rendering**: 3D Gaussian Splatting (`gaussian_3d_project_splats`,
//!    `gaussian_splat_rasterize_fwd` CUDA+CPU, `gaussian_splat_rasterize_bwd`) and Instant-NGP
//!    Multi-Resolution HashGrid (`hash_grid_encode_fwd` CUDA+CPU, `hash_grid_encode_bwd`,
//!    `nerf_volume_render_fwd`/`bwd`).

use core::f64::consts::PI;

use synop_dtype::{PhiloxKey, RngDomain, ScalarDType};
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::rng::PhiloxSampler;
use crate::special_domain_ops::{istft, stft, SurrogateGradKind, WindowKind};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Native CUDA NVRTC kernels for AELIF, RNN-T, RoIAlign2D, GridSample2D, 3DGS Rasterize, HashGrid.
pub const AUDIO_VISION_3D_CUDA_SRC: &str = r#"
extern "C" {

// 1. AELIF (Adaptive Exponential LIF / AdEx) forward step on GPU VRAM
// params[0..12] = [c_mem, g_leak, e_leak, v_thresh, delta_t, v_peak, v_reset, tau_w, a_subthresh, b_spike_adapt, dt, exp_clamp]
__global__ void synop_aelif_step_f32(
    const float* __restrict__ current,
    const float* __restrict__ v_prev,
    const float* __restrict__ w_prev,
    const float* __restrict__ params,
    float* __restrict__ spikes,
    float* __restrict__ v_next,
    float* __restrict__ w_next,
    float* __restrict__ v_pre_out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float c_mem = params[0];
    float g_leak = params[1];
    float e_leak = params[2];
    float v_thresh = params[3];
    float delta_t = params[4];
    float v_peak = params[5];
    float v_reset = params[6];
    float tau_w = params[7];
    float a_subthresh = params[8];
    float b_spike_adapt = params[9];
    float dt = params[10];
    float exp_clamp = params[11];

    float v = v_prev[i];
    float w = w_prev[i];
    float inp = current[i];

    float exp_arg = (v - v_thresh) / delta_t;
    if (exp_arg > exp_clamp) exp_arg = exp_clamp;
    if (exp_arg < -20.0f) exp_arg = -20.0f;
    float exp_term = g_leak * delta_t * expf(exp_arg);

    float dv = (-g_leak * (v - e_leak) + exp_term - w + inp) / c_mem;
    float v_pre = v + dt * dv;
    float dw = (a_subthresh * (v - e_leak) - w) / tau_w;
    float w_pre = w + dt * dw;

    float spk = (v_pre >= v_peak) ? 1.0f : 0.0f;
    v_pre_out[i] = v_pre;
    spikes[i] = spk;
    v_next[i] = (spk > 0.5f) ? v_reset : v_pre;
    w_next[i] = w_pre + spk * b_spike_adapt;
}

// 2. RoIAlign 2D Forward (torchvision.ops.roi_align, aligned=true/false, bilinear 4-point)
__global__ void synop_roi_align_2d_f32(
    const float* __restrict__ feat,
    const float* __restrict__ rois,
    float* __restrict__ out,
    unsigned long long num_rois,
    unsigned long long channels,
    unsigned long long height,
    unsigned long long width,
    unsigned long long pooled_h,
    unsigned long long pooled_w,
    unsigned long long spatial_scale_bits,
    unsigned long long sampling_ratio_u64,
    unsigned long long aligned_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_rois * channels * pooled_h * pooled_w;
    if (idx >= total) return;

    float spatial_scale = __uint_as_float((unsigned int)spatial_scale_bits);
    int sampling_ratio = (int)(long long)sampling_ratio_u64;
    int aligned = (int)aligned_u64;

    unsigned long long pw = idx % pooled_w;
    unsigned long long tmp = idx / pooled_w;
    unsigned long long ph = tmp % pooled_h;
    tmp /= pooled_h;
    unsigned long long c = tmp % channels;
    unsigned long long r = tmp / channels;

    const float* roi = rois + r * 5ULL;
    int batch_idx = (int)roi[0];
    float offset = aligned ? 0.5f : 0.0f;
    float roi_start_w = roi[1] * spatial_scale - offset;
    float roi_start_h = roi[2] * spatial_scale - offset;
    float roi_end_w = roi[3] * spatial_scale - offset;
    float roi_end_h = roi[4] * spatial_scale - offset;

    float roi_width = roi_end_w - roi_start_w;
    float roi_height = roi_end_h - roi_start_h;
    if (!aligned) {
        if (roi_width < 1.0f) roi_width = 1.0f;
        if (roi_height < 1.0f) roi_height = 1.0f;
    }

    float bin_size_h = roi_height / (float)pooled_h;
    float bin_size_w = roi_width / (float)pooled_w;

    int roi_bin_grid_h = (sampling_ratio > 0) ? sampling_ratio : (int)ceilf(roi_height / (float)pooled_h);
    int roi_bin_grid_w = (sampling_ratio > 0) ? sampling_ratio : (int)ceilf(roi_width / (float)pooled_w);
    if (roi_bin_grid_h < 1) roi_bin_grid_h = 1;
    if (roi_bin_grid_w < 1) roi_bin_grid_w = 1;

    const float* plane = feat + (((unsigned long long)batch_idx * channels + c) * height) * width;
    float acc = 0.0f;
    float count = (float)(roi_bin_grid_h * roi_bin_grid_w);

    for (int iy = 0; iy < roi_bin_grid_h; ++iy) {
        float y = roi_start_h + (float)ph * bin_size_h + ((float)iy + 0.5f) * bin_size_h / (float)roi_bin_grid_h;
        for (int ix = 0; ix < roi_bin_grid_w; ++ix) {
            float x = roi_start_w + (float)pw * bin_size_w + ((float)ix + 0.5f) * bin_size_w / (float)roi_bin_grid_w;
            if (y < -1.0f || y > (float)height || x < -1.0f || x > (float)width) {
                continue;
            }
            float yc = (y < 0.0f) ? 0.0f : y;
            float xc = (x < 0.0f) ? 0.0f : x;
            int y_low = (int)floorf(yc);
            int x_low = (int)floorf(xc);
            int y_high, x_high;
            if (y_low >= (int)height - 1) {
                y_high = y_low = (int)height - 1;
                yc = (float)y_low;
            } else {
                y_high = y_low + 1;
            }
            if (x_low >= (int)width - 1) {
                x_high = x_low = (int)width - 1;
                xc = (float)x_low;
            } else {
                x_high = x_low + 1;
            }
            float ly = yc - (float)y_low;
            float lx = xc - (float)x_low;
            float hy = 1.0f - ly;
            float hx = 1.0f - lx;
            float v1 = plane[(unsigned long long)y_low * width + (unsigned long long)x_low];
            float v2 = plane[(unsigned long long)y_low * width + (unsigned long long)x_high];
            float v3 = plane[(unsigned long long)y_high * width + (unsigned long long)x_low];
            float v4 = plane[(unsigned long long)y_high * width + (unsigned long long)x_high];
            acc += hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
        }
    }
    out[idx] = acc / count;
}

// 3. GridSample 2D Forward (F.grid_sample bilinear/nearest, Zeros/Border/Reflection, align_corners)
__device__ __forceinline__ float synop_reflect_coord(float v, float low, float high) {
    float span = high - low;
    if (span <= 0.0f) return low;
    float t = v - low;
    float two_span = 2.0f * span;
    t = fmodf(t, two_span);
    if (t < 0.0f) t += two_span;
    if (t > span) t = two_span - t;
    return low + t;
}

__device__ __forceinline__ float synop_sample_plane(
    const float* plane, int h, int w, int y, int x, int pad_mode
) {
    if (pad_mode == 0) {
        if (y < 0 || y >= h || x < 0 || x >= w) return 0.0f;
        return plane[(unsigned long long)y * (unsigned long long)w + (unsigned long long)x];
    } else if (pad_mode == 1) {
        int yc = (y < 0) ? 0 : ((y >= h) ? (h - 1) : y);
        int xc = (x < 0) ? 0 : ((x >= w) ? (w - 1) : x);
        return plane[(unsigned long long)yc * (unsigned long long)w + (unsigned long long)xc];
    } else {
        int yc = (int)floorf(synop_reflect_coord((float)y, 0.0f, (float)(h - 1)) + 0.5f);
        int xc = (int)floorf(synop_reflect_coord((float)x, 0.0f, (float)(w - 1)) + 0.5f);
        if (yc < 0) yc = 0; if (yc >= h) yc = h - 1;
        if (xc < 0) xc = 0; if (xc >= w) xc = w - 1;
        return plane[(unsigned long long)yc * (unsigned long long)w + (unsigned long long)xc];
    }
}

__global__ void synop_grid_sample_2d_f32(
    const float* __restrict__ input,
    const float* __restrict__ grid,
    float* __restrict__ out,
    unsigned long long n_batch,
    unsigned long long channels,
    unsigned long long in_h,
    unsigned long long in_w,
    unsigned long long out_h,
    unsigned long long out_w,
    unsigned long long nearest_u64,
    unsigned long long pad_mode_u64,
    unsigned long long align_corners_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_batch * channels * out_h * out_w;
    if (idx >= total) return;

    int nearest = (int)nearest_u64;
    int pad_mode = (int)pad_mode_u64;
    int align_corners = (int)align_corners_u64;

    unsigned long long ow = idx % out_w;
    unsigned long long tmp = idx / out_w;
    unsigned long long oh = tmp % out_h;
    tmp /= out_h;
    unsigned long long c = tmp % channels;
    unsigned long long b = tmp / channels;

    unsigned long long g_off = ((b * out_h + oh) * out_w + ow) * 2ULL;
    float gx = grid[g_off];
    float gy = grid[g_off + 1ULL];

    float ix, iy;
    if (align_corners) {
        ix = ((gx + 1.0f) * 0.5f) * (float)(in_w - 1ULL);
        iy = ((gy + 1.0f) * 0.5f) * (float)(in_h - 1ULL);
    } else {
        ix = ((gx + 1.0f) * (float)in_w - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * (float)in_h - 1.0f) * 0.5f;
    }

    const float* plane = input + ((b * channels + c) * in_h) * in_w;
    if (nearest) {
        int x0 = (int)floorf(ix + 0.5f);
        int y0 = (int)floorf(iy + 0.5f);
        out[idx] = synop_sample_plane(plane, (int)in_h, (int)in_w, y0, x0, pad_mode);
        return;
    }

    int x0 = (int)floorf(ix);
    int y0 = (int)floorf(iy);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    float wx1 = ix - (float)x0;
    float wy1 = iy - (float)y0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    float v00 = synop_sample_plane(plane, (int)in_h, (int)in_w, y0, x0, pad_mode);
    float v01 = synop_sample_plane(plane, (int)in_h, (int)in_w, y0, x1, pad_mode);
    float v10 = synop_sample_plane(plane, (int)in_h, (int)in_w, y1, x0, pad_mode);
    float v11 = synop_sample_plane(plane, (int)in_h, (int)in_w, y1, x1, pad_mode);
    out[idx] = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
}

// 4. 3D Gaussian Splatting Front-to-Back Alpha-Compositing Rasterizer Forward on GPU VRAM
__global__ void synop_gaussian_splat_rasterize_fwd_f32(
    const float* __restrict__ means2d,   // [N, 2]
    const float* __restrict__ conics,    // [N, 3] (inv_a, inv_b, inv_c)
    const float* __restrict__ colors,    // [N, 3]
    const float* __restrict__ opacities, // [N]
    const float* __restrict__ bg_rgb,    // [3]
    float* __restrict__ out_img,         // [H, W, 3]
    float* __restrict__ out_trans,       // [H, W] final transmittance T
    unsigned long long num_splats,
    unsigned long long height,
    unsigned long long width
) {
    unsigned long long px_idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = height * width;
    if (px_idx >= total) return;

    unsigned long long py = px_idx / width;
    unsigned long long px = px_idx % width;
    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;

    float t_rem = 1.0f;
    float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;

    for (unsigned long long i = 0ULL; i < num_splats; ++i) {
        float dx = fx - means2d[i * 2ULL];
        float dy = fy - means2d[i * 2ULL + 1ULL];
        float a = conics[i * 3ULL];
        float b = conics[i * 3ULL + 1ULL];
        float c = conics[i * 3ULL + 2ULL];
        float power = -0.5f * (a * dx * dx + 2.0f * b * dx * dy + c * dy * dy);
        if (power > 0.0f || power < -20.0f) continue;
        float alpha = opacities[i] * expf(power);
        if (alpha < (1.0f / 255.0f)) continue;
        if (alpha > 0.99f) alpha = 0.99f;

        float weight = t_rem * alpha;
        r_acc += weight * colors[i * 3ULL];
        g_acc += weight * colors[i * 3ULL + 1ULL];
        b_acc += weight * colors[i * 3ULL + 2ULL];
        t_rem *= (1.0f - alpha);
        if (t_rem < 1e-4f) break;
    }

    out_img[px_idx * 3ULL] = r_acc + t_rem * bg_rgb[0];
    out_img[px_idx * 3ULL + 1ULL] = g_acc + t_rem * bg_rgb[1];
    out_img[px_idx * 3ULL + 2ULL] = b_acc + t_rem * bg_rgb[2];
    out_trans[px_idx] = t_rem;
}

// 5. Instant-NGP Multi-Resolution HashGrid Trilinear Encoding Forward on GPU VRAM
__device__ __forceinline__ unsigned long long synop_ngp_spatial_hash(
    unsigned int x, unsigned int y, unsigned int z, unsigned long long table_size
) {
    unsigned int h = x ^ (y * 2654435761U) ^ (z * 805459861U);
    return (unsigned long long)h % table_size;
}

__global__ void synop_hash_grid_encode_fwd_f32(
    const float* __restrict__ coords,      // [N, 3] in [0, 1]^3
    const float* __restrict__ table,       // [num_levels * table_size * feat_dim]
    const unsigned int* __restrict__ ress, // [num_levels]
    float* __restrict__ out,               // [N, num_levels * feat_dim]
    unsigned long long n_pts,
    unsigned long long num_levels,
    unsigned long long table_size,
    unsigned long long feat_dim
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_pts * num_levels;
    if (tid >= total) return;

    unsigned long long pt = tid / num_levels;
    unsigned long long lvl = tid % num_levels;
    float res = (float)ress[lvl];

    float cx = coords[pt * 3ULL];
    float cy = coords[pt * 3ULL + 1ULL];
    float cz = coords[pt * 3ULL + 2ULL];
    if (cx < 0.0f) cx = 0.0f; if (cx > 1.0f) cx = 1.0f;
    if (cy < 0.0f) cy = 0.0f; if (cy > 1.0f) cy = 1.0f;
    if (cz < 0.0f) cz = 0.0f; if (cz > 1.0f) cz = 1.0f;

    float sx = cx * res;
    float sy = cy * res;
    float sz = cz * res;
    unsigned int x0 = (unsigned int)floorf(sx);
    unsigned int y0 = (unsigned int)floorf(sy);
    unsigned int z0 = (unsigned int)floorf(sz);
    float tx = sx - (float)x0;
    float ty = sy - (float)y0;
    float tz = sz - (float)z0;

    unsigned long long lvl_base = lvl * table_size * feat_dim;
    unsigned long long out_base = (pt * num_levels + lvl) * feat_dim;

    for (unsigned long long f = 0ULL; f < feat_dim; ++f) {
        float acc = 0.0f;
        for (unsigned int dz = 0U; dz < 2U; ++dz) {
            float wz = dz ? tz : (1.0f - tz);
            for (unsigned int dy = 0U; dy < 2U; ++dy) {
                float wy = dy ? ty : (1.0f - ty);
                for (unsigned int dx = 0U; dx < 2U; ++dx) {
                    float wx = dx ? tx : (1.0f - tx);
                    unsigned long long slot = synop_ngp_spatial_hash(x0 + dx, y0 + dy, z0 + dz, table_size);
                    acc += (wx * wy * wz) * table[lvl_base + slot * feat_dim + f];
                }
            }
        }
        out[out_base + f] = acc;
    }
}

// 6. RNN-Transducer (Warp-RNNT) Exact 2D Log-Semiring Forward-Backward + Gradients on GPU VRAM
__device__ __forceinline__ double synop_log_add_exp_d(double a, double b) {
    if (a <= -1e29) return b;
    if (b <= -1e29) return a;
    double m = (a > b) ? a : b;
    return m + log(exp(a - m) + exp(b - m));
}

__global__ void synop_rnnt_fwd_bwd_f32(
    const float* __restrict__ logits,      // [B, T_max, U_max, V]
    const int* __restrict__ targets,       // [B, U_max - 1]
    const int* __restrict__ logit_lens,    // [B]
    const int* __restrict__ target_lens,   // [B]
    float* __restrict__ grad_logits,       // [B, T_max, U_max, V]
    float* __restrict__ batch_losses,      // [B]
    double* __restrict__ alpha_buf,        // [B, T_max * U_max]
    double* __restrict__ beta_buf,         // [B, T_max * U_max]
    unsigned long long batch,
    unsigned long long t_max,
    unsigned long long u_max,
    unsigned long long vocab,
    unsigned long long blank_id_u64
) {
    unsigned long long b = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    int blank_id = (int)blank_id_u64;

    int t_len = logit_lens[b];
    int u_len = target_lens[b];
    int u_states = u_len + 1;
    double* alpha = alpha_buf + b * (t_max * u_max);
    double* beta = beta_buf + b * (t_max * u_max);
    const int* tgt = targets + b * (u_max - 1ULL);

    const double NEG_INF = -1e30;
    for (unsigned long long i = 0ULL; i < t_max * u_max; ++i) {
        alpha[i] = NEG_INF;
        beta[i] = NEG_INF;
    }

    alpha[0] = 0.0;
    for (int t = 0; t < t_len; ++t) {
        for (int u = 0; u < u_states; ++u) {
            if (t == 0 && u == 0) continue;
            double acc = NEG_INF;
            if (t > 0) {
                unsigned long long off = (((b * t_max + (unsigned long long)(t - 1)) * u_max + (unsigned long long)u) * vocab);
                float max_v = logits[off];
                for (unsigned long long v = 1ULL; v < vocab; ++v) {
                    if (logits[off + v] > max_v) max_v = logits[off + v];
                }
                double sum_e = 0.0;
                for (unsigned long long v = 0ULL; v < vocab; ++v) {
                    sum_e += exp((double)(logits[off + v] - max_v));
                }
                double lse = (double)max_v + log(sum_e);
                double lp_blank = (double)logits[off + (unsigned long long)blank_id] - lse;
                acc = synop_log_add_exp_d(acc, alpha[(unsigned long long)(t - 1) * u_max + (unsigned long long)u] + lp_blank);
            }
            if (u > 0) {
                unsigned long long off = (((b * t_max + (unsigned long long)t) * u_max + (unsigned long long)(u - 1)) * vocab);
                float max_v = logits[off];
                for (unsigned long long v = 1ULL; v < vocab; ++v) {
                    if (logits[off + v] > max_v) max_v = logits[off + v];
                }
                double sum_e = 0.0;
                for (unsigned long long v = 0ULL; v < vocab; ++v) {
                    sum_e += exp((double)(logits[off + v] - max_v));
                }
                double lse = (double)max_v + log(sum_e);
                int y_tok = tgt[u - 1];
                double lp_y = (double)logits[off + (unsigned long long)y_tok] - lse;
                acc = synop_log_add_exp_d(acc, alpha[(unsigned long long)t * u_max + (unsigned long long)(u - 1)] + lp_y);
            }
            alpha[(unsigned long long)t * u_max + (unsigned long long)u] = acc;
        }
    }

    unsigned long long term_off = (((b * t_max + (unsigned long long)(t_len - 1)) * u_max + (unsigned long long)u_len) * vocab);
    float tmax_v = logits[term_off];
    for (unsigned long long v = 1ULL; v < vocab; ++v) {
        if (logits[term_off + v] > tmax_v) tmax_v = logits[term_off + v];
    }
    double tsum = 0.0;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        tsum += exp((double)(logits[term_off + v] - tmax_v));
    }
    double tlse = (double)tmax_v + log(tsum);
    double term_blank_lp = (double)logits[term_off + (unsigned long long)blank_id] - tlse;
    double log_p_total = alpha[(unsigned long long)(t_len - 1) * u_max + (unsigned long long)u_len] + term_blank_lp;
    batch_losses[b] = (float)(-log_p_total);

    beta[(unsigned long long)(t_len - 1) * u_max + (unsigned long long)u_len] = term_blank_lp;
    for (int t = t_len - 1; t >= 0; --t) {
        for (int u = u_states - 1; u >= 0; --u) {
            if (t == t_len - 1 && u == u_len) continue;
            unsigned long long off = (((b * t_max + (unsigned long long)t) * u_max + (unsigned long long)u) * vocab);
            float max_v = logits[off];
            for (unsigned long long v = 1ULL; v < vocab; ++v) {
                if (logits[off + v] > max_v) max_v = logits[off + v];
            }
            double sum_e = 0.0;
            for (unsigned long long v = 0ULL; v < vocab; ++v) {
                sum_e += exp((double)(logits[off + v] - max_v));
            }
            double lse = (double)max_v + log(sum_e);
            double acc = NEG_INF;
            if (t + 1 < t_len) {
                double lp_blank = (double)logits[off + (unsigned long long)blank_id] - lse;
                acc = synop_log_add_exp_d(acc, beta[(unsigned long long)(t + 1) * u_max + (unsigned long long)u] + lp_blank);
            }
            if (u + 1 < u_states) {
                int y_tok = tgt[u];
                double lp_y = (double)logits[off + (unsigned long long)y_tok] - lse;
                acc = synop_log_add_exp_d(acc, beta[(unsigned long long)t * u_max + (unsigned long long)(u + 1)] + lp_y);
            }
            beta[(unsigned long long)t * u_max + (unsigned long long)u] = acc;
        }
    }

    double inv_b = 1.0 / (double)batch;
    for (int t = 0; t < t_len; ++t) {
        for (int u = 0; u < u_states; ++u) {
            unsigned long long off = (((b * t_max + (unsigned long long)t) * u_max + (unsigned long long)u) * vocab);
            float max_v = logits[off];
            for (unsigned long long v = 1ULL; v < vocab; ++v) {
                if (logits[off + v] > max_v) max_v = logits[off + v];
            }
            double sum_e = 0.0;
            for (unsigned long long v = 0ULL; v < vocab; ++v) {
                sum_e += exp((double)(logits[off + v] - max_v));
            }
            double lse = (double)max_v + log(sum_e);

            double a_tu = alpha[(unsigned long long)t * u_max + (unsigned long long)u];
            double b_tu = beta[(unsigned long long)t * u_max + (unsigned long long)u];
            double node_occ = exp(a_tu + b_tu - log_p_total);

            double blank_occ = 0.0;
            if (t + 1 < t_len) {
                double lp_b = (double)logits[off + (unsigned long long)blank_id] - lse;
                blank_occ = exp(a_tu + lp_b + beta[(unsigned long long)(t + 1) * u_max + (unsigned long long)u] - log_p_total);
            } else if (t == t_len - 1 && u == u_len) {
                double lp_b = (double)logits[off + (unsigned long long)blank_id] - lse;
                blank_occ = exp(a_tu + lp_b - log_p_total);
            }

            double y_occ = 0.0;
            int y_tok = -1;
            if (u + 1 < u_states) {
                y_tok = tgt[u];
                double lp_y = (double)logits[off + (unsigned long long)y_tok] - lse;
                y_occ = exp(a_tu + lp_y + beta[(unsigned long long)t * u_max + (unsigned long long)(u + 1)] - log_p_total);
            }

            for (unsigned long long v = 0ULL; v < vocab; ++v) {
                double p_v = exp((double)logits[off + v] - lse);
                double g = node_occ * p_v;
                if ((int)v == blank_id) g -= blank_occ;
                if ((int)v == y_tok) g -= y_occ;
                grad_logits[off + v] = (float)(g * inv_b);
            }
        }
    }
}

} // extern "C"
"#;

#[inline]
fn is_cuda_ctx(ctx: &ComputeContext) -> bool {
    ctx.device().handle().kind == DeviceKind::CUDA
}

#[inline]
fn tensor_dims(t: &DenseTensor) -> Vec<usize> {
    t.dims()[..t.rank()].to_vec()
}

#[inline]
fn to_i64_dims(dims: &[usize]) -> Vec<i64> {
    dims.iter().map(|&d| d as i64).collect()
}

#[inline]
fn log_add_exp_f64(a: f64, b: f64) -> f64 {
    if a <= -1e29 {
        return b;
    }
    if b <= -1e29 {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

// ============================================================================
// 1. SNN AELIF (Adaptive Exponential LIF / AdEx, Brette & Gerstner 2005)
// ============================================================================

/// Parameters for the Adaptive Exponential Leaky Integrate-and-Fire (AELIF / AdEx) neuron model:
/// `C dV/dt = -g_L (V - E_L) + g_L * Delta_T * exp((V - V_T) / Delta_T) - w + I`
/// `tau_w dw/dt = a (V - E_L) - w`; spike at `V >= V_peak` => `V <- V_reset, w <- w + b`.
#[derive(Debug, Clone, Copy)]
pub struct AelifParams {
    pub c_mem: f32,
    pub g_leak: f32,
    pub e_leak: f32,
    pub v_thresh: f32,
    pub delta_t: f32,
    pub v_peak: f32,
    pub v_reset: f32,
    pub tau_w: f32,
    pub a_subthresh: f32,
    pub b_spike_adapt: f32,
    pub dt: f32,
    pub exp_clamp: f32,
}

impl Default for AelifParams {
    fn default() -> Self {
        Self {
            c_mem: 1.0,
            g_leak: 0.2,
            e_leak: 0.0,
            v_thresh: 0.8,
            delta_t: 0.25,
            v_peak: 1.2,
            v_reset: 0.0,
            tau_w: 5.0,
            a_subthresh: 0.1,
            b_spike_adapt: 0.25,
            dt: 0.5,
            exp_clamp: 8.0,
        }
    }
}

impl AelifParams {
    pub fn adapting() -> Self {
        Self::default()
    }

    pub fn bursting() -> Self {
        Self {
            v_reset: 0.45,
            b_spike_adapt: 0.35,
            tau_w: 6.0,
            ..Self::default()
        }
    }

    pub fn tonic() -> Self {
        Self {
            a_subthresh: 0.02,
            b_spike_adapt: 0.02,
            tau_w: 4.0,
            ..Self::default()
        }
    }
}

/// Executes one AELIF (AdEx) step `(current, v_prev, w_prev) -> (spikes, v_next, w_next, v_pre)`.
/// Runs natively via NVRTC CUDA kernel on CUDA devices and scalar loop on CPU.
pub fn aelif_step(
    ctx: &ComputeContext,
    current: &DenseTensor,
    v_prev: &DenseTensor,
    w_prev: &DenseTensor,
    params: AelifParams,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let n = current.numel();
    if v_prev.numel() != n || w_prev.numel() != n {
        return Err(ComputeError::InvalidArgument("aelif_step: current, v_prev, w_prev numel mismatch"));
    }
    if params.c_mem <= 0.0 || params.delta_t <= 0.0 || params.tau_w <= 0.0 || params.dt <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "aelif_step: c_mem, delta_t, tau_w, dt must be positive",
        ));
    }
    let dims = tensor_dims(current);
    let i64_d = to_i64_dims(&dims);

    if is_cuda_ctx(ctx) {
        let p_vec = [
            params.c_mem,
            params.g_leak,
            params.e_leak,
            params.v_thresh,
            params.delta_t,
            params.v_peak,
            params.v_reset,
            params.tau_w,
            params.a_subthresh,
            params.b_spike_adapt,
            params.dt,
            params.exp_clamp,
        ];
        let p_t = DenseTensor::from_f32_slice(ctx, &[12], &p_vec)?;
        let out_s = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_vn = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_wn = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_vp = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;

        let kern = ctx.get_or_compile_source(
            "synop_aelif_step_f32",
            "synop_aelif_step_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 8] = [
            current.buffer(),
            v_prev.buffer(),
            w_prev.buffer(),
            p_t.buffer(),
            out_s.buffer(),
            out_vn.buffer(),
            out_wn.buffer(),
            out_vp.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[n as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((out_s, out_vn, out_wn, out_vp));
    }

    let xh = current.to_vec::<f32>(ctx)?;
    let vh = v_prev.to_vec::<f32>(ctx)?;
    let wh = w_prev.to_vec::<f32>(ctx)?;
    let mut spikes = vec![0.0f32; n];
    let mut v_next = vec![0.0f32; n];
    let mut w_next = vec![0.0f32; n];
    let mut v_pre_out = vec![0.0f32; n];

    for i in 0..n {
        let v = vh[i];
        let w = wh[i];
        let exp_arg = ((v - params.v_thresh) / params.delta_t).clamp(-20.0, params.exp_clamp);
        let exp_term = params.g_leak * params.delta_t * exp_arg.exp();
        let dv = (-params.g_leak * (v - params.e_leak) + exp_term - w + xh[i]) / params.c_mem;
        let vp = v + params.dt * dv;
        let dw = (params.a_subthresh * (v - params.e_leak) - w) / params.tau_w;
        let wp = w + params.dt * dw;
        let spk = if vp >= params.v_peak { 1.0 } else { 0.0 };
        v_pre_out[i] = vp;
        spikes[i] = spk;
        v_next[i] = if spk > 0.5 { params.v_reset } else { vp };
        w_next[i] = wp + spk * params.b_spike_adapt;
    }

    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &spikes)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &v_next)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &w_next)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &v_pre_out)?,
    ))
}

/// Exact analytical surrogate-gradient backward pass for [`aelif_step`].
/// Returns `(d_current, d_v_prev, d_w_prev)`.
#[allow(clippy::too_many_arguments)]
pub fn aelif_step_bwd(
    ctx: &ComputeContext,
    d_spikes: &DenseTensor,
    d_v_next: &DenseTensor,
    d_w_next: &DenseTensor,
    v_prev: &DenseTensor,
    v_pre: &DenseTensor,
    params: AelifParams,
    surrogate: SurrogateGradKind,
    surrogate_alpha: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let n = d_spikes.numel();
    let dims = tensor_dims(d_spikes);
    let i64_d = to_i64_dims(&dims);
    let ds = d_spikes.to_vec::<f32>(ctx)?;
    let dvn = d_v_next.to_vec::<f32>(ctx)?;
    let dwn = d_w_next.to_vec::<f32>(ctx)?;
    let vp_prev = v_prev.to_vec::<f32>(ctx)?;
    let vpre = v_pre.to_vec::<f32>(ctx)?;

    let mut d_curr = vec![0.0f32; n];
    let mut d_vp = vec![0.0f32; n];
    let mut d_wp = vec![0.0f32; n];

    let dt_over_c = params.dt / params.c_mem;
    let dt_over_tau = params.dt / params.tau_w;

    for i in 0..n {
        let v = vp_prev[i];
        let vp = vpre[i];
        let spk = if vp >= params.v_peak { 1.0f32 } else { 0.0f32 };
        let ds_dvpre = surrogate.derivative(vp - params.v_peak, surrogate_alpha);

        let d_s_total = ds[i] + dvn[i] * (params.v_reset - vp) + dwn[i] * params.b_spike_adapt;
        let d_vpre = d_s_total * ds_dvpre + dvn[i] * (1.0 - spk);
        let d_wpre = dwn[i];

        let raw_arg = (v - params.v_thresh) / params.delta_t;
        let d_exp_dv = if raw_arg >= -20.0 && raw_arg <= params.exp_clamp {
            params.g_leak * raw_arg.exp()
        } else {
            0.0
        };
        let dvpre_dv = 1.0 + dt_over_c * (-params.g_leak + d_exp_dv);
        let dvpre_dw = -dt_over_c;
        let dwpre_dv = dt_over_tau * params.a_subthresh;
        let dwpre_dw = 1.0 - dt_over_tau;

        d_curr[i] = d_vpre * dt_over_c;
        d_vp[i] = d_vpre * dvpre_dv + d_wpre * dwpre_dv;
        d_wp[i] = d_vpre * dvpre_dw + d_wpre * dwpre_dw;
    }

    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &d_curr)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &d_vp)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &d_wp)?,
    ))
}

// ============================================================================
// 2. torchaudio Primitives & RNN-T Loss (Warp-RNNT)
// ============================================================================

/// Mel frequency scale convention (`torchaudio.functional.melscale_fbanks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelScaleKind {
    Htk,
    Slaney,
}

#[inline]
fn hz_to_mel(hz: f64, scale: MelScaleKind) -> f64 {
    match scale {
        MelScaleKind::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
        MelScaleKind::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            let logstep = (6.4f64).ln() / 27.0;
            if hz >= min_log_hz {
                min_log_mel + (hz / min_log_hz).ln() / logstep
            } else {
                hz / f_sp
            }
        }
    }
}

#[inline]
fn mel_to_hz(mel: f64, scale: MelScaleKind) -> f64 {
    match scale {
        MelScaleKind::Htk => 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0),
        MelScaleKind::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            let logstep = (6.4f64).ln() / 27.0;
            if mel >= min_log_mel {
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            } else {
                mel * f_sp
            }
        }
    }
}

/// Builds a `[n_mels, n_fft / 2 + 1]` Mel filterbank matching `torchaudio.functional.melscale_fbanks`.
pub fn mel_filterbank_ex(
    sample_rate: f32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
    scale: MelScaleKind,
    slaney_norm: bool,
) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let fmax = if f_max <= 0.0 { sample_rate * 0.5 } else { f_max };
    let m_min = hz_to_mel(f_min as f64, scale);
    let m_max = hz_to_mel(fmax as f64, scale);
    let mut f_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
        f_pts.push(mel_to_hz(m, scale));
    }
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let fl = f_pts[m];
        let fc = f_pts[m + 1];
        let fr = f_pts[m + 2];
        let enorm = if slaney_norm { 2.0 / (fr - fl).max(1e-9) } else { 1.0 };
        for k in 0..n_freqs {
            let f = (k as f64) * (sample_rate as f64) / (n_fft as f64);
            let w = if f >= fl && f <= fc {
                (f - fl) / (fc - fl).max(1e-9)
            } else if f > fc && f <= fr {
                (fr - f) / (fr - fc).max(1e-9)
            } else {
                0.0
            };
            fb[m * n_freqs + k] = (w * enorm) as f32;
        }
    }
    fb
}

/// AmplitudeToDB scale mode (`torchaudio.transforms.AmplitudeToDB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DbScaleKind {
    Power,
    Magnitude,
}

/// Converts power (`10*log10`) or magnitude (`20*log10`) spectrogram to decibels with optional `top_db` clamp.
pub fn amplitude_to_db(data: &[f32], kind: DbScaleKind, amin: f32, top_db: Option<f32>) -> Vec<f32> {
    let mult = match kind {
        DbScaleKind::Power => 10.0f32,
        DbScaleKind::Magnitude => 20.0f32,
    };
    let floor = amin.max(1e-12);
    let mut out: Vec<f32> = data.iter().map(|&v| mult * v.max(floor).log10()).collect();
    if let Some(tdb) = top_db {
        let max_v = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_v - tdb.abs();
        for v in &mut out {
            if *v < cutoff {
                *v = cutoff;
            }
        }
    }
    out
}

/// Orthonormal Type-II DCT matrix `[n_mfcc, n_mels]` (`torchaudio.functional.create_dct(..., norm="ortho")`).
pub fn dct_ii_matrix(n_mfcc: usize, n_mels: usize) -> Vec<f32> {
    let mut mat = vec![0.0f32; n_mfcc * n_mels];
    let s0 = (1.0 / (n_mels as f64)).sqrt();
    let sk = (2.0 / (n_mels as f64)).sqrt();
    for k in 0..n_mfcc {
        let scale = if k == 0 { s0 } else { sk };
        for n in 0..n_mels {
            let angle = PI * (k as f64) * ((n as f64) + 0.5) / (n_mels as f64);
            mat[k * n_mels + n] = (scale * angle.cos()) as f32;
        }
    }
    mat
}

/// Computes MFCC features `[n_frames, n_mfcc]` from raw 1D waveform (STFT power -> Mel -> dB -> DCT-II).
#[allow(clippy::too_many_arguments)]
pub fn mfcc(
    signal: &[f32],
    sample_rate: f32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    n_mfcc: usize,
    f_min: f32,
    f_max: f32,
    scale: MelScaleKind,
    top_db: Option<f32>,
) -> ComputeResult<(Vec<f32>, usize)> {
    if n_mfcc == 0 || n_mfcc > n_mels {
        return Err(ComputeError::InvalidArgument("mfcc: require 1 <= n_mfcc <= n_mels"));
    }
    let (n_frames, n_bins, spec) = stft(signal, n_fft, hop_length, WindowKind::Hann)?;
    let fb = mel_filterbank_ex(sample_rate, n_fft, n_mels, f_min, f_max, scale, true);
    let dct = dct_ii_matrix(n_mfcc, n_mels);

    let mut mel_pow = vec![0.0f32; n_frames * n_mels];
    for t in 0..n_frames {
        for m in 0..n_mels {
            let mut acc = 0.0f32;
            for k in 0..n_bins {
                let c = spec[t * n_bins + k];
                let p = (c.re * c.re + c.im * c.im) as f32;
                acc += fb[m * n_bins + k] * p;
            }
            mel_pow[t * n_mels + m] = acc;
        }
    }
    let mel_db = amplitude_to_db(&mel_pow, DbScaleKind::Power, 1e-10, top_db);
    let mut out = vec![0.0f32; n_frames * n_mfcc];
    for t in 0..n_frames {
        for k in 0..n_mfcc {
            let mut acc = 0.0f32;
            for m in 0..n_mels {
                acc += dct[k * n_mels + m] * mel_db[t * n_mels + m];
            }
            out[t * n_mfcc + k] = acc;
        }
    }
    Ok((out, n_frames))
}

/// Computes linear-regression delta features (`torchaudio.functional.compute_deltas`) on `[n_frames, feat_dim]`.
pub fn compute_deltas(feats: &[f32], n_frames: usize, feat_dim: usize, win_length: usize) -> Vec<f32> {
    let n = (win_length.max(3) - 1) / 2;
    let denom: f32 = 2.0 * (1..=n).map(|k| (k * k) as f32).sum::<f32>().max(1.0);
    let mut out = vec![0.0f32; n_frames * feat_dim];
    for t in 0..n_frames {
        for f in 0..feat_dim {
            let mut acc = 0.0f32;
            for k in 1..=n {
                let tp = (t + k).min(n_frames - 1);
                let tm = t.saturating_sub(k);
                acc += (k as f32) * (feats[tp * feat_dim + f] - feats[tm * feat_dim + f]);
            }
            out[t * feat_dim + f] = acc / denom;
        }
    }
    out
}

/// Iterative momentum Griffin-Lim phase reconstruction (`torchaudio.transforms.GriffinLim`).
pub fn griffin_lim(
    magnitude: &[f32],
    n_frames: usize,
    n_fft: usize,
    hop_length: usize,
    n_iter: usize,
    momentum: f32,
    seed: u64,
) -> ComputeResult<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    if magnitude.len() != n_frames * n_bins {
        return Err(ComputeError::InvalidArgument("griffin_lim: magnitude length mismatch"));
    }
    let mut sampler = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DIFFUSION_INIT));
    let mut cur: Vec<crate::special_domain_ops::C64> = magnitude
        .iter()
        .map(|&m| {
            let ang = sampler.next_unit_f64() * 2.0 * PI;
            crate::special_domain_ops::C64::new(m as f64 * ang.cos(), m as f64 * ang.sin())
        })
        .collect();
    let mut prev = cur.clone();
    let mom = (momentum as f64).clamp(0.0, 0.99);
    let mut wav = istft(&cur, n_frames, n_fft, hop_length, WindowKind::Hann)?;

    for _ in 0..n_iter.max(1) {
        let (rf, rb, rebuilt) = stft(&wav, n_fft, hop_length, WindowKind::Hann)?;
        let use_frames = rf.min(n_frames);
        let mut next = vec![crate::special_domain_ops::C64::default(); n_frames * n_bins];
        for t in 0..use_frames {
            for k in 0..n_bins.min(rb) {
                let idx = t * n_bins + k;
                let r = rebuilt[t * rb + k];
                let extrapolated = crate::special_domain_ops::C64::new(
                    r.re - mom * prev[idx].re / (1.0 + mom),
                    r.im - mom * prev[idx].im / (1.0 + mom),
                );
                let norm = (extrapolated.re * extrapolated.re + extrapolated.im * extrapolated.im)
                    .sqrt()
                    .max(1e-12);
                let mag = magnitude[idx] as f64;
                next[idx] = crate::special_domain_ops::C64::new(
                    mag * extrapolated.re / norm,
                    mag * extrapolated.im / norm,
                );
                prev[idx] = r;
            }
        }
        cur = next;
        wav = istft(&cur, n_frames, n_fft, hop_length, WindowKind::Hann)?;
    }
    Ok(wav)
}

#[inline]
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = 0.5 * x;
    for k in 1..25 {
        let kf = k as f64;
        term *= (half_x * half_x) / (kf * kf);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

/// Windowed Kaiser-Bessel sinc resampler (`torchaudio.transforms.Resample`) with anti-aliasing cutoff.
pub fn resample_sinc(
    signal: &[f32],
    orig_freq: u32,
    new_freq: u32,
    lowpass_filter_width: usize,
    rolloff: f32,
    kaiser_beta: f32,
) -> ComputeResult<Vec<f32>> {
    if orig_freq == 0 || new_freq == 0 {
        return Err(ComputeError::InvalidArgument("resample_sinc: frequencies must be > 0"));
    }
    if signal.is_empty() || orig_freq == new_freq {
        return Ok(signal.to_vec());
    }
    let ratio = (new_freq as f64) / (orig_freq as f64);
    let out_len = ((signal.len() as f64) * ratio).ceil() as usize;
    let cutoff = (rolloff as f64).clamp(0.1, 1.0) * ratio.min(1.0);
    let half_width = (lowpass_filter_width.max(2) as f64) / cutoff.max(1e-3);
    let inv_i0_beta = 1.0 / bessel_i0(kaiser_beta as f64);

    let mut out = vec![0.0f32; out_len];
    for (o, dst) in out.iter_mut().enumerate() {
        let center = (o as f64) / ratio;
        let left = (center - half_width).floor() as isize;
        let right = (center + half_width).ceil() as isize;
        let mut acc = 0.0f64;
        let mut w_sum = 0.0f64;
        for idx in left..=right {
            if idx < 0 || (idx as usize) >= signal.len() {
                continue;
            }
            let d = center - (idx as f64);
            let norm_pos = d / half_width;
            if norm_pos.abs() >= 1.0 {
                continue;
            }
            let win = bessel_i0((kaiser_beta as f64) * (1.0 - norm_pos * norm_pos).max(0.0).sqrt()) * inv_i0_beta;
            let x = PI * cutoff * d;
            let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
            let w = cutoff * sinc * win;
            acc += (signal[idx as usize] as f64) * w;
            w_sum += w;
        }
        *dst = if w_sum.abs() > 1e-12 { (acc / w_sum) as f32 } else { 0.0 };
    }
    Ok(out)
}

/// First-order high-pass preemphasis filter `y[n] = x[n] - coeff * x[n-1]`.
pub fn preemphasis(signal: &[f32], coeff: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(signal.len());
    let mut prev = 0.0f32;
    for &x in signal {
        out.push(x - coeff * prev);
        prev = x;
    }
    out
}

/// ITU-T G.711 Mu-Law companding encoder (`torchaudio.transforms.MuLawEncoding`).
pub fn mu_law_encode(signal: &[f32], quantization_channels: usize) -> Vec<u32> {
    let mu = (quantization_channels.max(2) - 1) as f32;
    let inv_ln = 1.0 / (1.0 + mu).ln();
    signal
        .iter()
        .map(|&x| {
            let xc = x.clamp(-1.0, 1.0);
            let comp = xc.signum() * (1.0 + mu * xc.abs()).ln() * inv_ln;
            (((comp + 1.0) * 0.5 * mu).round()).clamp(0.0, mu) as u32
        })
        .collect()
}

/// ITU-T G.711 Mu-Law decoder (`torchaudio.transforms.MuLawDecoding`).
pub fn mu_law_decode(codes: &[u32], quantization_channels: usize) -> Vec<f32> {
    let mu = (quantization_channels.max(2) - 1) as f32;
    codes
        .iter()
        .map(|&q| {
            let y = (q as f32) / mu * 2.0 - 1.0;
            y.signum() * ((1.0 + mu).powf(y.abs()) - 1.0) / mu
        })
        .collect()
}

/// Deterministic Philox-seeded SpecAugment (`FrequencyMasking` + `TimeMasking`) on `[n_frames, n_bins]`.
#[allow(clippy::too_many_arguments)]
pub fn spec_augment(
    spec: &[f32],
    n_frames: usize,
    n_bins: usize,
    freq_mask_param: usize,
    num_freq_masks: usize,
    time_mask_param: usize,
    num_time_masks: usize,
    mask_value: f32,
    seed: u64,
) -> Vec<f32> {
    let mut out = spec.to_vec();
    let mut sampler = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
    let fmax = freq_mask_param.min(n_bins);
    for _ in 0..num_freq_masks {
        if fmax == 0 {
            break;
        }
        let f = sampler.next_bounded_u64((fmax + 1) as u64) as usize;
        let f0 = sampler.next_bounded_u64((n_bins - f).max(1) as u64) as usize;
        for t in 0..n_frames {
            for k in f0..(f0 + f).min(n_bins) {
                out[t * n_bins + k] = mask_value;
            }
        }
    }
    let tmax = time_mask_param.min(n_frames);
    for _ in 0..num_time_masks {
        if tmax == 0 {
            break;
        }
        let tw = sampler.next_bounded_u64((tmax + 1) as u64) as usize;
        let t0 = sampler.next_bounded_u64((n_frames - tw).max(1) as u64) as usize;
        for t in t0..(t0 + tw).min(n_frames) {
            for k in 0..n_bins {
                out[t * n_bins + k] = mask_value;
            }
        }
    }
    out
}

/// Exact RNN-Transducer (Warp-RNNT / `torchaudio.functional.rnnt_loss`) forward-backward DP & gradients.
/// Runs natively via NVRTC CUDA kernel on CUDA devices and CPU reference path.
pub fn rnnt_loss_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &[i32],
    logit_lens: &[i32],
    target_lens: &[i32],
    blank_id: i32,
) -> ComputeResult<(f32, DenseTensor)> {
    if logits.rank() != 4 {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: logits must be 4D [B, T, U, V]"));
    }
    let d = logits.dims();
    let (batch, t_max, u_max, vocab) = (d[0], d[1], d[2], d[3]);
    if u_max < 1 || batch == 0 || logit_lens.len() != batch || target_lens.len() != batch {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: batch/len mismatch"));
    }
    if targets.len() != batch * (u_max - 1) {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: targets length mismatch"));
    }
    if blank_id < 0 || (blank_id as usize) >= vocab {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: invalid blank_id"));
    }

    let i64_d = [batch as i64, t_max as i64, u_max as i64, vocab as i64];

    if is_cuda_ctx(ctx) {
        let grad = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let losses_dev = DenseTensor::zeros_f32(ctx, &[batch as i64])?;
        let targets_safe: &[i32] = if targets.is_empty() { &[0i32] } else { targets };
        let d_targets = DenseTensor::from_slice::<i32>(ctx, &[targets_safe.len() as i64], targets_safe)?;
        let d_tlens = DenseTensor::from_slice::<i32>(ctx, &[batch as i64], logit_lens)?;
        let d_ulens = DenseTensor::from_slice::<i32>(ctx, &[batch as i64], target_lens)?;
        let d_alpha = DenseTensor::allocate(ctx, &[(batch * t_max * u_max) as i64], ScalarDType::F64)?;
        let d_beta = DenseTensor::allocate(ctx, &[(batch * t_max * u_max) as i64], ScalarDType::F64)?;

        let kern = ctx.get_or_compile_source(
            "synop_rnnt_fwd_bwd_f32",
            "synop_rnnt_fwd_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 8] = [
            logits.buffer(),
            d_targets.buffer(),
            d_tlens.buffer(),
            d_ulens.buffer(),
            grad.buffer(),
            losses_dev.buffer(),
            d_alpha.buffer(),
            d_beta.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(batch.div_ceil(32).max(1) as u32, 32),
                &bufs,
                &[
                    batch as u64,
                    t_max as u64,
                    u_max as u64,
                    vocab as u64,
                    blank_id as u64,
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        let losses = losses_dev.to_vec::<f32>(ctx)?;
        let mean_loss = losses.iter().copied().sum::<f32>() / (batch as f32);
        return Ok((mean_loss, grad));
    }

    let lh = logits.to_vec::<f32>(ctx)?;
    let mut grad = vec![0.0f32; lh.len()];
    let mut total_loss = 0.0f64;
    let inv_b = 1.0 / (batch as f64);

    for b in 0..batch {
        let t_len = logit_lens[b] as usize;
        let u_len = target_lens[b] as usize;
        let u_states = u_len + 1;
        let tgt = &targets[b * (u_max - 1)..(b + 1) * (u_max - 1)];

        let mut log_probs = vec![0.0f64; t_len * u_states * vocab];
        for t in 0..t_len {
            for u in 0..u_states {
                let off = ((b * t_max + t) * u_max + u) * vocab;
                let max_v = lh[off..off + vocab].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_e: f64 = lh[off..off + vocab]
                    .iter()
                    .map(|&x| ((x - max_v) as f64).exp())
                    .sum();
                let lse = (max_v as f64) + sum_e.ln();
                let dst_off = (t * u_states + u) * vocab;
                for v in 0..vocab {
                    log_probs[dst_off + v] = (lh[off + v] as f64) - lse;
                }
            }
        }

        let neg_inf = -1e30f64;
        let mut alpha = vec![neg_inf; t_len * u_states];
        alpha[0] = 0.0;
        for t in 0..t_len {
            for u in 0..u_states {
                if t == 0 && u == 0 {
                    continue;
                }
                let mut acc = neg_inf;
                if t > 0 {
                    let lp_b = log_probs[((t - 1) * u_states + u) * vocab + (blank_id as usize)];
                    acc = log_add_exp_f64(acc, alpha[(t - 1) * u_states + u] + lp_b);
                }
                if u > 0 {
                    let y_tok = tgt[u - 1] as usize;
                    let lp_y = log_probs[(t * u_states + (u - 1)) * vocab + y_tok];
                    acc = log_add_exp_f64(acc, alpha[t * u_states + (u - 1)] + lp_y);
                }
                alpha[t * u_states + u] = acc;
            }
        }

        let term_blank_lp = log_probs[((t_len - 1) * u_states + u_len) * vocab + (blank_id as usize)];
        let log_p_total = alpha[(t_len - 1) * u_states + u_len] + term_blank_lp;
        total_loss += -log_p_total;

        let mut beta = vec![neg_inf; t_len * u_states];
        beta[(t_len - 1) * u_states + u_len] = term_blank_lp;
        for t in (0..t_len).rev() {
            for u in (0..u_states).rev() {
                if t == t_len - 1 && u == u_len {
                    continue;
                }
                let mut acc = neg_inf;
                if t + 1 < t_len {
                    let lp_b = log_probs[(t * u_states + u) * vocab + (blank_id as usize)];
                    acc = log_add_exp_f64(acc, beta[(t + 1) * u_states + u] + lp_b);
                }
                if u + 1 < u_states {
                    let y_tok = tgt[u] as usize;
                    let lp_y = log_probs[(t * u_states + u) * vocab + y_tok];
                    acc = log_add_exp_f64(acc, beta[t * u_states + (u + 1)] + lp_y);
                }
                beta[t * u_states + u] = acc;
            }
        }

        for t in 0..t_len {
            for u in 0..u_states {
                let off = ((b * t_max + t) * u_max + u) * vocab;
                let lp_off = (t * u_states + u) * vocab;
                let a_tu = alpha[t * u_states + u];
                let b_tu = beta[t * u_states + u];
                let node_occ = (a_tu + b_tu - log_p_total).exp();

                let blank_occ = if t + 1 < t_len {
                    (a_tu + log_probs[lp_off + (blank_id as usize)] + beta[(t + 1) * u_states + u] - log_p_total).exp()
                } else if t == t_len - 1 && u == u_len {
                    (a_tu + log_probs[lp_off + (blank_id as usize)] - log_p_total).exp()
                } else {
                    0.0
                };

                let (y_tok, y_occ) = if u + 1 < u_states {
                    let yt = tgt[u] as usize;
                    let occ = (a_tu + log_probs[lp_off + yt] + beta[t * u_states + (u + 1)] - log_p_total).exp();
                    (Some(yt), occ)
                } else {
                    (None, 0.0)
                };

                for v in 0..vocab {
                    let p_v = log_probs[lp_off + v].exp();
                    let mut g = node_occ * p_v;
                    if v == (blank_id as usize) {
                        g -= blank_occ;
                    }
                    if y_tok == Some(v) {
                        g -= y_occ;
                    }
                    grad[off + v] = (g * inv_b) as f32;
                }
            }
        }
    }

    Ok((
        (total_loss * inv_b) as f32,
        DenseTensor::from_f32_slice(ctx, &i64_d, &grad)?,
    ))
}

// ============================================================================
// 3. torchvision / timm Vision Ops (RoIAlign, GridSample, NMS, GIoU, Swin Windows)
// ============================================================================

/// Exact `torchvision.ops.roi_align` forward (`feat: [N, C, H, W]`, `rois: [R, 5]`).
#[allow(clippy::too_many_arguments)]
pub fn roi_align_2d(
    ctx: &ComputeContext,
    feat: &DenseTensor,
    rois: &DenseTensor,
    pooled_h: usize,
    pooled_w: usize,
    spatial_scale: f32,
    sampling_ratio: i32,
    aligned: bool,
) -> ComputeResult<DenseTensor> {
    if feat.rank() != 4 || rois.rank() != 2 || rois.dims()[1] != 5 {
        return Err(ComputeError::InvalidArgument("roi_align_2d: expect feat [N,C,H,W] & rois [R,5]"));
    }
    let fd = feat.dims();
    let (_n, c, h, w) = (fd[0], fd[1], fd[2], fd[3]);
    let num_rois = rois.dims()[0];
    let out_shape = [num_rois as i64, c as i64, pooled_h as i64, pooled_w as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_roi_align_2d_f32",
            "synop_roi_align_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 3] = [feat.buffer(), rois.buffer(), out.buffer()];
        let total = (num_rois * c * pooled_h * pooled_w).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    num_rois as u64,
                    c as u64,
                    h as u64,
                    w as u64,
                    pooled_h as u64,
                    pooled_w as u64,
                    spatial_scale.to_bits() as u64,
                    (sampling_ratio as i64) as u64,
                    u64::from(aligned),
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let fh = feat.to_vec::<f32>(ctx)?;
    let rh = rois.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; num_rois * c * pooled_h * pooled_w];
    let offset = if aligned { 0.5f32 } else { 0.0f32 };

    for r in 0..num_rois {
        let b = rh[r * 5] as usize;
        let x1 = rh[r * 5 + 1] * spatial_scale - offset;
        let y1 = rh[r * 5 + 2] * spatial_scale - offset;
        let x2 = rh[r * 5 + 3] * spatial_scale - offset;
        let y2 = rh[r * 5 + 4] * spatial_scale - offset;
        let rw = if aligned { x2 - x1 } else { (x2 - x1).max(1.0) };
        let rh_sz = if aligned { y2 - y1 } else { (y2 - y1).max(1.0) };
        let bin_h = rh_sz / (pooled_h as f32);
        let bin_w = rw / (pooled_w as f32);
        let gh = if sampling_ratio > 0 {
            sampling_ratio as usize
        } else {
            (rh_sz / (pooled_h as f32)).ceil().max(1.0) as usize
        };
        let gw = if sampling_ratio > 0 {
            sampling_ratio as usize
        } else {
            (rw / (pooled_w as f32)).ceil().max(1.0) as usize
        };
        let count = (gh * gw) as f32;

        for ch in 0..c {
            let plane = &fh[(b * c + ch) * h * w..(b * c + ch + 1) * h * w];
            for ph in 0..pooled_h {
                for pw in 0..pooled_w {
                    let mut acc = 0.0f32;
                    for iy in 0..gh {
                        let y = y1 + (ph as f32) * bin_h + ((iy as f32) + 0.5) * bin_h / (gh as f32);
                        for ix in 0..gw {
                            let x = x1 + (pw as f32) * bin_w + ((ix as f32) + 0.5) * bin_w / (gw as f32);
                            if y < -1.0 || y > h as f32 || x < -1.0 || x > w as f32 {
                                continue;
                            }
                            let mut yc = y.max(0.0);
                            let mut xc = x.max(0.0);
                            let mut yl = yc.floor() as usize;
                            let mut xl = xc.floor() as usize;
                            let yh = if yl >= h - 1 {
                                yl = h - 1;
                                yc = yl as f32;
                                yl
                            } else {
                                yl + 1
                            };
                            let xh = if xl >= w - 1 {
                                xl = w - 1;
                                xc = xl as f32;
                                xl
                            } else {
                                xl + 1
                            };
                            let ly = yc - (yl as f32);
                            let lx = xc - (xl as f32);
                            let hy = 1.0 - ly;
                            let hx = 1.0 - lx;
                            acc += hy * hx * plane[yl * w + xl]
                                + hy * lx * plane[yl * w + xh]
                                + ly * hx * plane[yh * w + xl]
                                + ly * lx * plane[yh * w + xh];
                        }
                    }
                    out[((r * c + ch) * pooled_h + ph) * pooled_w + pw] = acc / count;
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// Padding mode for `grid_sample_2d` (`torch.nn.functional.grid_sample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridPaddingMode {
    Zeros = 0,
    Border = 1,
    Reflection = 2,
}

#[inline]
fn reflect_coord(v: f32, low: f32, high: f32) -> f32 {
    let span = high - low;
    if span <= 0.0 {
        return low;
    }
    let two_span = 2.0 * span;
    let mut t = (v - low) % two_span;
    if t < 0.0 {
        t += two_span;
    }
    if t > span {
        t = two_span - t;
    }
    low + t
}

#[inline]
fn sample_plane_cpu(plane: &[f32], h: usize, w: usize, y: isize, x: isize, mode: GridPaddingMode) -> f32 {
    match mode {
        GridPaddingMode::Zeros => {
            if y < 0 || y >= h as isize || x < 0 || x >= w as isize {
                0.0
            } else {
                plane[(y as usize) * w + (x as usize)]
            }
        }
        GridPaddingMode::Border => {
            let yc = y.clamp(0, (h - 1) as isize) as usize;
            let xc = x.clamp(0, (w - 1) as isize) as usize;
            plane[yc * w + xc]
        }
        GridPaddingMode::Reflection => {
            let yc = (reflect_coord(y as f32, 0.0, (h - 1) as f32).round() as isize)
                .clamp(0, (h - 1) as isize) as usize;
            let xc = (reflect_coord(x as f32, 0.0, (w - 1) as f32).round() as isize)
                .clamp(0, (w - 1) as isize) as usize;
            plane[yc * w + xc]
        }
    }
}

/// Differentiable 2D spatial grid sampling (`F.grid_sample`, `input: [N,C,H,W]`, `grid: [N,Ho,Wo,2]`).
pub fn grid_sample_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    grid: &DenseTensor,
    nearest: bool,
    pad_mode: GridPaddingMode,
    align_corners: bool,
) -> ComputeResult<DenseTensor> {
    if input.rank() != 4 || grid.rank() != 4 || grid.dims()[3] != 2 {
        return Err(ComputeError::InvalidArgument("grid_sample_2d: expect input [N,C,H,W] & grid [N,Ho,Wo,2]"));
    }
    let id = input.dims();
    let gd = grid.dims();
    if id[0] != gd[0] {
        return Err(ComputeError::InvalidArgument("grid_sample_2d: batch size mismatch"));
    }
    let (n, c, in_h, in_w) = (id[0], id[1], id[2], id[3]);
    let (out_h, out_w) = (gd[1], gd[2]);
    let out_shape = [n as i64, c as i64, out_h as i64, out_w as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_grid_sample_2d_f32",
            "synop_grid_sample_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 3] = [input.buffer(), grid.buffer(), out.buffer()];
        let total = (n * c * out_h * out_w).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    n as u64,
                    c as u64,
                    in_h as u64,
                    in_w as u64,
                    out_h as u64,
                    out_w as u64,
                    u64::from(nearest),
                    pad_mode as u64,
                    u64::from(align_corners),
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let ih = input.to_vec::<f32>(ctx)?;
    let gh = grid.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; n * c * out_h * out_w];

    for b in 0..n {
        for ch in 0..c {
            let plane = &ih[(b * c + ch) * in_h * in_w..(b * c + ch + 1) * in_h * in_w];
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let g_off = ((b * out_h + oh) * out_w + ow) * 2;
                    let gx = gh[g_off];
                    let gy = gh[g_off + 1];
                    let (ix, iy) = if align_corners {
                        (
                            (gx + 1.0) * 0.5 * ((in_w - 1) as f32),
                            (gy + 1.0) * 0.5 * ((in_h - 1) as f32),
                        )
                    } else {
                        (
                            ((gx + 1.0) * (in_w as f32) - 1.0) * 0.5,
                            ((gy + 1.0) * (in_h as f32) - 1.0) * 0.5,
                        )
                    };
                    let dst_idx = ((b * c + ch) * out_h + oh) * out_w + ow;
                    if nearest {
                        let x0 = (ix + 0.5).floor() as isize;
                        let y0 = (iy + 0.5).floor() as isize;
                        out[dst_idx] = sample_plane_cpu(plane, in_h, in_w, y0, x0, pad_mode);
                    } else {
                        let x0 = ix.floor() as isize;
                        let y0 = iy.floor() as isize;
                        let wx1 = ix - (x0 as f32);
                        let wy1 = iy - (y0 as f32);
                        let wx0 = 1.0 - wx1;
                        let wy0 = 1.0 - wy1;
                        let v00 = sample_plane_cpu(plane, in_h, in_w, y0, x0, pad_mode);
                        let v01 = sample_plane_cpu(plane, in_h, in_w, y0, x0 + 1, pad_mode);
                        let v10 = sample_plane_cpu(plane, in_h, in_w, y0 + 1, x0, pad_mode);
                        let v11 = sample_plane_cpu(plane, in_h, in_w, y0 + 1, x0 + 1, pad_mode);
                        out[dst_idx] = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
                    }
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// Pairwise Intersection-over-Union (`torchvision.ops.box_iou`) for `[N, 4]` and `[M, 4]` xyxy boxes.
pub fn box_iou_matrix(boxes1: &[[f32; 4]], boxes2: &[[f32; 4]]) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0.0f32; boxes2.len()]; boxes1.len()];
    for (i, a) in boxes1.iter().enumerate() {
        let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
        for (j, b) in boxes2.iter().enumerate() {
            let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = iw * ih;
            let union = (area_a + area_b - inter).max(1e-9);
            out[i][j] = inter / union;
        }
    }
    out
}

/// Greedy Non-Maximum Suppression (`torchvision.ops.nms`).
pub fn nms_2d(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap_or(core::cmp::Ordering::Equal));
    let mut suppressed = vec![false; boxes.len()];
    let mut keep = Vec::new();
    for idx_pos in 0..order.len() {
        let i = order[idx_pos];
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        let a = boxes[i];
        let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
        for &j in &order[idx_pos + 1..] {
            if suppressed[j] {
                continue;
            }
            let b = boxes[j];
            let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = iw * ih;
            let iou = inter / (area_a + area_b - inter).max(1e-9);
            if iou > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    keep
}

/// Generalized IoU loss (`torchvision.ops.generalized_box_iou_loss`) for paired xyxy boxes.
pub fn giou_loss_boxes(pred: &[[f32; 4]], target: &[[f32; 4]]) -> f32 {
    if pred.is_empty() || pred.len() != target.len() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (p, t) in pred.iter().zip(target.iter()) {
        let area_p = (p[2] - p[0]).max(0.0) * (p[3] - p[1]).max(0.0);
        let area_t = (t[2] - t[0]).max(0.0) * (t[3] - t[1]).max(0.0);
        let inter = (p[2].min(t[2]) - p[0].max(t[0])).max(0.0)
            * (p[3].min(t[3]) - p[1].max(t[1])).max(0.0);
        let union = (area_p + area_t - inter).max(1e-9);
        let iou = inter / union;
        let enc_w = (p[2].max(t[2]) - p[0].min(t[0])).max(0.0);
        let enc_h = (p[3].max(t[3]) - p[1].min(t[1])).max(0.0);
        let enc_area = (enc_w * enc_h).max(1e-9);
        let giou = iou - (enc_area - union) / enc_area;
        sum += 1.0 - giou;
    }
    sum / (pred.len() as f32)
}

/// Swin Transformer 2D window partition: `[B, H, W, C]` -> `[B * (H/Ws) * (W/Ws), Ws * Ws, C]`.
pub fn window_partition_2d(
    x: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<Vec<f32>> {
    if h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument("window_partition_2d: H and W must be divisible by window_size"));
    }
    let nh = h / ws;
    let nw = w / ws;
    let mut out = vec![0.0f32; x.len()];
    for bi in 0..b {
        for wh in 0..nh {
            for ww in 0..nw {
                let win_idx = (bi * nh + wh) * nw + ww;
                for dy in 0..ws {
                    for dx in 0..ws {
                        let y = wh * ws + dy;
                        let x_pos = ww * ws + dx;
                        let src = ((bi * h + y) * w + x_pos) * c;
                        let dst = ((win_idx * ws + dy) * ws + dx) * c;
                        out[dst..dst + c].copy_from_slice(&x[src..src + c]);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Inverse of [`window_partition_2d`]: `[B * (H/Ws) * (W/Ws), Ws * Ws, C]` -> `[B, H, W, C]`.
pub fn window_reverse_2d(
    windows: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<Vec<f32>> {
    if h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument("window_reverse_2d: H and W must be divisible by window_size"));
    }
    let nh = h / ws;
    let nw = w / ws;
    let mut out = vec![0.0f32; windows.len()];
    for bi in 0..b {
        for wh in 0..nh {
            for ww in 0..nw {
                let win_idx = (bi * nh + wh) * nw + ww;
                for dy in 0..ws {
                    for dx in 0..ws {
                        let y = wh * ws + dy;
                        let x_pos = ww * ws + dx;
                        let src = ((win_idx * ws + dy) * ws + dx) * c;
                        let dst = ((bi * h + y) * w + x_pos) * c;
                        out[dst..dst + c].copy_from_slice(&windows[src..src + c]);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// 2D cyclic shift along `(H, W)` for Swin Shifted-Window Multi-Head Self-Attention (SW-MSA).
pub fn cyclic_shift_2d(
    x: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    shift_h: isize,
    shift_w: isize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let hi = h as isize;
    let wi = w as isize;
    for bi in 0..b {
        for y in 0..h {
            let ny = (((y as isize + shift_h) % hi + hi) % hi) as usize;
            for xp in 0..w {
                let nx = (((xp as isize + shift_w) % wi + wi) % wi) as usize;
                let src = ((bi * h + y) * w + xp) * c;
                let dst = ((bi * h + ny) * w + nx) * c;
                out[dst..dst + c].copy_from_slice(&x[src..src + c]);
            }
        }
    }
    out
}

// ============================================================================
// 4. 3D Gaussian Splatting (3DGS) & Instant-NGP Multi-Resolution HashGrid
// ============================================================================

/// Pinhole camera model for 3DGS & NeRF rendering.
#[derive(Debug, Clone, Copy)]
pub struct CameraIntrinsics {
    pub width: usize,
    pub height: usize,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub view_r: [f32; 9],
    pub view_t: [f32; 3],
}

impl CameraIntrinsics {
    pub fn identity(width: usize, height: usize, focal: f32) -> Self {
        Self {
            width,
            height,
            fx: focal,
            fy: focal,
            cx: (width as f32) * 0.5,
            cy: (height as f32) * 0.5,
            view_r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            view_t: [0.0, 0.0, 0.0],
        }
    }
}

/// Depth-sorted 2D projected splat set ready for front-to-back rasterization.
#[derive(Debug, Clone)]
pub struct ProjectedSplatSet {
    pub indices: Vec<usize>,
    pub means2d: Vec<f32>,
    pub conics: Vec<f32>,
    pub colors: Vec<f32>,
    pub opacities: Vec<f32>,
    pub depths: Vec<f32>,
}

/// Projects 3D Gaussians `(means, log_scales, quats, sh_dc, opacity_logits)` to depth-sorted 2D splats
/// using EWA perspective covariance projection `Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I` and SH-0 RGB.
pub fn gaussian_3d_project_splats(
    means3d: &[f32],
    log_scales: &[f32],
    quats_wxyz: &[f32],
    sh_dc: &[f32],
    opacity_logits: &[f32],
    cam: &CameraIntrinsics,
) -> ProjectedSplatSet {
    let n = opacity_logits.len();
    const SH_C0: f32 = 0.282_094_8;
    let mut items: Vec<(f32, usize, [f32; 2], [f32; 3], [f32; 3], f32)> = Vec::with_capacity(n);

    for i in 0..n {
        let (px, py, pz) = (means3d[i * 3], means3d[i * 3 + 1], means3d[i * 3 + 2]);
        let r = &cam.view_r;
        let tx = r[0] * px + r[1] * py + r[2] * pz + cam.view_t[0];
        let ty = r[3] * px + r[4] * py + r[5] * pz + cam.view_t[1];
        let tz = r[6] * px + r[7] * py + r[8] * pz + cam.view_t[2];
        if tz <= 0.1 {
            continue;
        }

        let (qw, qx, qy, qz) = (
            quats_wxyz[i * 4],
            quats_wxyz[i * 4 + 1],
            quats_wxyz[i * 4 + 2],
            quats_wxyz[i * 4 + 3],
        );
        let qn = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt().max(1e-9);
        let (w, x, y, z) = (qw / qn, qx / qn, qy / qn, qz / qn);
        let rq = [
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
        ];

        let sx = log_scales[i * 3].clamp(-10.0, 5.0).exp();
        let sy = log_scales[i * 3 + 1].clamp(-10.0, 5.0).exp();
        let sz = log_scales[i * 3 + 2].clamp(-10.0, 5.0).exp();
        let m = [
            rq[0] * sx, rq[1] * sy, rq[2] * sz,
            rq[3] * sx, rq[4] * sy, rq[5] * sz,
            rq[6] * sx, rq[7] * sy, rq[8] * sz,
        ];
        let mut s3 = [0.0f32; 9];
        for row in 0..3 {
            for col in 0..3 {
                s3[row * 3 + col] = m[row * 3] * m[col * 3]
                    + m[row * 3 + 1] * m[col * 3 + 1]
                    + m[row * 3 + 2] * m[col * 3 + 2];
            }
        }

        let inv_z = 1.0 / tz;
        let inv_z2 = inv_z * inv_z;
        let j0 = [cam.fx * inv_z, 0.0, -cam.fx * tx * inv_z2];
        let j1 = [0.0, cam.fy * inv_z, -cam.fy * ty * inv_z2];
        let mut t23 = [[0.0f32; 3]; 2];
        for col in 0..3 {
            t23[0][col] = j0[0] * r[col] + j0[1] * r[3 + col] + j0[2] * r[6 + col];
            t23[1][col] = j1[0] * r[col] + j1[1] * r[3 + col] + j1[2] * r[6 + col];
        }

        let mut ts = [[0.0f32; 3]; 2];
        for row in 0..2 {
            for col in 0..3 {
                ts[row][col] = t23[row][0] * s3[col] + t23[row][1] * s3[3 + col] + t23[row][2] * s3[6 + col];
            }
        }
        let cov_a = ts[0][0] * t23[0][0] + ts[0][1] * t23[0][1] + ts[0][2] * t23[0][2] + 0.3;
        let cov_b = ts[0][0] * t23[1][0] + ts[0][1] * t23[1][1] + ts[0][2] * t23[1][2];
        let cov_c = ts[1][0] * t23[1][0] + ts[1][1] * t23[1][1] + ts[1][2] * t23[1][2] + 0.3;
        let det = cov_a * cov_c - cov_b * cov_b;
        if det <= 1e-8 {
            continue;
        }
        let inv_det = 1.0 / det;
        let conic = [cov_c * inv_det, -cov_b * inv_det, cov_a * inv_det];

        let u = cam.fx * tx * inv_z + cam.cx;
        let v = cam.fy * ty * inv_z + cam.cy;
        let rgb = [
            (sh_dc[i * 3] * SH_C0 + 0.5).clamp(0.0, 1.0),
            (sh_dc[i * 3 + 1] * SH_C0 + 0.5).clamp(0.0, 1.0),
            (sh_dc[i * 3 + 2] * SH_C0 + 0.5).clamp(0.0, 1.0),
        ];
        let op = 1.0 / (1.0 + (-opacity_logits[i]).exp());
        items.push((tz, i, [u, v], conic, rgb, op));
    }

    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));

    let k = items.len();
    let mut indices = Vec::with_capacity(k);
    let mut means2d = Vec::with_capacity(k * 2);
    let mut conics = Vec::with_capacity(k * 3);
    let mut colors = Vec::with_capacity(k * 3);
    let mut opacities = Vec::with_capacity(k);
    let mut depths = Vec::with_capacity(k);
    for (z, idx, m2, cn, rgb, op) in items {
        indices.push(idx);
        means2d.extend_from_slice(&m2);
        conics.extend_from_slice(&cn);
        colors.extend_from_slice(&rgb);
        opacities.push(op);
        depths.push(z);
    }
    ProjectedSplatSet {
        indices,
        means2d,
        conics,
        colors,
        opacities,
        depths,
    }
}

/// 3DGS front-to-back alpha-compositing rasterizer forward (`[H, W, 3]` image + `[H, W]` transmittance).
pub fn gaussian_splat_rasterize_fwd(
    ctx: &ComputeContext,
    means2d: &DenseTensor,
    conics: &DenseTensor,
    colors: &DenseTensor,
    opacities: &DenseTensor,
    bg_rgb: [f32; 3],
    height: usize,
    width: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let num_splats = opacities.numel();
    let img_shape = [height as i64, width as i64, 3];
    let tr_shape = [height as i64, width as i64];

    if is_cuda_ctx(ctx) {
        let out_img = DenseTensor::allocate(ctx, &img_shape, ScalarDType::F32)?;
        let out_tr = DenseTensor::allocate(ctx, &tr_shape, ScalarDType::F32)?;
        let d_bg = DenseTensor::from_f32_slice(ctx, &[3], &bg_rgb)?;
        let kern = ctx.get_or_compile_source(
            "synop_gaussian_splat_rasterize_fwd_f32",
            "synop_gaussian_splat_rasterize_fwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 7] = [
            means2d.buffer(),
            conics.buffer(),
            colors.buffer(),
            opacities.buffer(),
            d_bg.buffer(),
            out_img.buffer(),
            out_tr.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((height * width).div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[num_splats as u64, height as u64, width as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((out_img, out_tr));
    }

    let m2 = means2d.to_vec::<f32>(ctx)?;
    let cn = conics.to_vec::<f32>(ctx)?;
    let col = colors.to_vec::<f32>(ctx)?;
    let op = opacities.to_vec::<f32>(ctx)?;

    let mut img = vec![0.0f32; height * width * 3];
    let mut trans = vec![1.0f32; height * width];

    for py in 0..height {
        let fy = (py as f32) + 0.5;
        for px in 0..width {
            let fx = (px as f32) + 0.5;
            let mut t_rem = 1.0f32;
            let mut acc = [0.0f32; 3];
            for i in 0..num_splats {
                let dx = fx - m2[i * 2];
                let dy = fy - m2[i * 2 + 1];
                let a = cn[i * 3];
                let b = cn[i * 3 + 1];
                let c = cn[i * 3 + 2];
                let power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy);
                if power > 0.0 || power < -20.0 {
                    continue;
                }
                let alpha = (op[i] * power.exp()).min(0.99);
                if alpha < (1.0 / 255.0) {
                    continue;
                }
                let w = t_rem * alpha;
                acc[0] += w * col[i * 3];
                acc[1] += w * col[i * 3 + 1];
                acc[2] += w * col[i * 3 + 2];
                t_rem *= 1.0 - alpha;
                if t_rem < 1e-4 {
                    break;
                }
            }
            let pid = py * width + px;
            img[pid * 3] = acc[0] + t_rem * bg_rgb[0];
            img[pid * 3 + 1] = acc[1] + t_rem * bg_rgb[1];
            img[pid * 3 + 2] = acc[2] + t_rem * bg_rgb[2];
            trans[pid] = t_rem;
        }
    }
    Ok((
        DenseTensor::from_f32_slice(ctx, &img_shape, &img)?,
        DenseTensor::from_f32_slice(ctx, &tr_shape, &trans)?,
    ))
}

/// Analytical backward pass for 3DGS rasterizer: `(d_means2d, d_conics, d_colors, d_opacities)`.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_splat_rasterize_bwd(
    d_img: &[f32],
    means2d: &[f32],
    conics: &[f32],
    colors: &[f32],
    opacities: &[f32],
    bg_rgb: [f32; 3],
    height: usize,
    width: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = opacities.len();
    let mut d_m2 = vec![0.0f32; n * 2];
    let mut d_cn = vec![0.0f32; n * 3];
    let mut d_col = vec![0.0f32; n * 3];
    let mut d_op = vec![0.0f32; n];

    for py in 0..height {
        let fy = (py as f32) + 0.5;
        for px in 0..width {
            let fx = (px as f32) + 0.5;
            let pid = py * width + px;
            let dl = [d_img[pid * 3], d_img[pid * 3 + 1], d_img[pid * 3 + 2]];

            let mut contrib: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new();
            let mut t_rem = 1.0f32;
            for i in 0..n {
                let dx = fx - means2d[i * 2];
                let dy = fy - means2d[i * 2 + 1];
                let a = conics[i * 3];
                let b = conics[i * 3 + 1];
                let c = conics[i * 3 + 2];
                let power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy);
                if power > 0.0 || power < -20.0 {
                    continue;
                }
                let g_val = power.exp();
                let raw_alpha = opacities[i] * g_val;
                if raw_alpha < (1.0 / 255.0) {
                    continue;
                }
                let alpha = raw_alpha.min(0.99);
                contrib.push((i, t_rem, alpha, g_val, dx, dy));
                t_rem *= 1.0 - alpha;
                if t_rem < 1e-4 {
                    break;
                }
            }

            let mut accum_rec = bg_rgb;
            for &(i, t_i, alpha, g_val, dx, dy) in contrib.iter().rev() {
                let w = t_i * alpha;
                d_col[i * 3] += dl[0] * w;
                d_col[i * 3 + 1] += dl[1] * w;
                d_col[i * 3 + 2] += dl[2] * w;

                let d_alpha = t_i
                    * (dl[0] * (colors[i * 3] - accum_rec[0])
                        + dl[1] * (colors[i * 3 + 1] - accum_rec[1])
                        + dl[2] * (colors[i * 3 + 2] - accum_rec[2]));
                if opacities[i] * g_val < 0.99 {
                    d_op[i] += d_alpha * g_val;
                    let d_power = d_alpha * alpha;
                    let a = conics[i * 3];
                    let b = conics[i * 3 + 1];
                    let c = conics[i * 3 + 2];
                    d_m2[i * 2] += d_power * (a * dx + b * dy);
                    d_m2[i * 2 + 1] += d_power * (b * dx + c * dy);
                    d_cn[i * 3] += -0.5 * d_power * dx * dx;
                    d_cn[i * 3 + 1] += -d_power * dx * dy;
                    d_cn[i * 3 + 2] += -0.5 * d_power * dy * dy;
                }
                accum_rec[0] = alpha * colors[i * 3] + (1.0 - alpha) * accum_rec[0];
                accum_rec[1] = alpha * colors[i * 3 + 1] + (1.0 - alpha) * accum_rec[1];
                accum_rec[2] = alpha * colors[i * 3 + 2] + (1.0 - alpha) * accum_rec[2];
            }
        }
    }
    (d_m2, d_cn, d_col, d_op)
}

/// Instant-NGP Multi-Resolution HashGrid configuration (Müller et al. 2022).
#[derive(Debug, Clone, Copy)]
pub struct HashGridConfig {
    pub num_levels: usize,
    pub table_size: usize,
    pub feat_dim: usize,
    pub base_resolution: u32,
    pub per_level_scale: f32,
}

impl Default for HashGridConfig {
    fn default() -> Self {
        Self {
            num_levels: 8,
            table_size: 4096,
            feat_dim: 2,
            base_resolution: 8,
            per_level_scale: 1.5,
        }
    }
}

impl HashGridConfig {
    pub fn level_resolutions(&self) -> Vec<u32> {
        (0..self.num_levels)
            .map(|l| {
                ((self.base_resolution as f64) * (self.per_level_scale as f64).powi(l as i32))
                    .floor()
                    .max(1.0) as u32
            })
            .collect()
    }

    pub fn out_dim(&self) -> usize {
        self.num_levels * self.feat_dim
    }
}

#[inline]
fn ngp_spatial_hash(x: u32, y: u32, z: u32, table_size: usize) -> usize {
    let h = x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861);
    (h as usize) % table_size
}

/// Instant-NGP Multi-Resolution HashGrid trilinear encoding forward (`coords: [N, 3] in [0,1]^3`).
pub fn hash_grid_encode_fwd(
    ctx: &ComputeContext,
    coords: &DenseTensor,
    table: &DenseTensor,
    cfg: HashGridConfig,
) -> ComputeResult<DenseTensor> {
    if coords.rank() != 2 || coords.dims()[1] != 3 {
        return Err(ComputeError::InvalidArgument("hash_grid_encode_fwd: coords must be [N, 3]"));
    }
    let n_pts = coords.dims()[0];
    let expected_table = cfg.num_levels * cfg.table_size * cfg.feat_dim;
    if table.numel() != expected_table {
        return Err(ComputeError::InvalidArgument("hash_grid_encode_fwd: table size mismatch"));
    }
    let ress = cfg.level_resolutions();
    let out_shape = [n_pts as i64, cfg.out_dim() as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let d_ress = DenseTensor::from_slice::<u32>(ctx, &[ress.len() as i64], &ress)?;
        let kern = ctx.get_or_compile_source(
            "synop_hash_grid_encode_fwd_f32",
            "synop_hash_grid_encode_fwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 4] = [
            coords.buffer(),
            table.buffer(),
            d_ress.buffer(),
            out.buffer(),
        ];
        let total = (n_pts * cfg.num_levels).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    n_pts as u64,
                    cfg.num_levels as u64,
                    cfg.table_size as u64,
                    cfg.feat_dim as u64,
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let ch = coords.to_vec::<f32>(ctx)?;
    let th = table.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; n_pts * cfg.out_dim()];

    for pt in 0..n_pts {
        let cx = ch[pt * 3].clamp(0.0, 1.0);
        let cy = ch[pt * 3 + 1].clamp(0.0, 1.0);
        let cz = ch[pt * 3 + 2].clamp(0.0, 1.0);
        for (lvl, &res_u) in ress.iter().enumerate() {
            let res = res_u as f32;
            let (sx, sy, sz) = (cx * res, cy * res, cz * res);
            let (x0, y0, z0) = (sx.floor() as u32, sy.floor() as u32, sz.floor() as u32);
            let (tx, ty, tz) = (sx - x0 as f32, sy - y0 as f32, sz - z0 as f32);
            let lvl_base = lvl * cfg.table_size * cfg.feat_dim;
            let out_base = (pt * cfg.num_levels + lvl) * cfg.feat_dim;
            for dz in 0..2u32 {
                let wz = if dz == 1 { tz } else { 1.0 - tz };
                for dy in 0..2u32 {
                    let wy = if dy == 1 { ty } else { 1.0 - ty };
                    for dx in 0..2u32 {
                        let wx = if dx == 1 { tx } else { 1.0 - tx };
                        let w = wx * wy * wz;
                        let slot = ngp_spatial_hash(x0 + dx, y0 + dy, z0 + dz, cfg.table_size);
                        for f in 0..cfg.feat_dim {
                            out[out_base + f] += w * th[lvl_base + slot * cfg.feat_dim + f];
                        }
                    }
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// Exact scatter-add backward pass for Instant-NGP HashGrid, returning `d_table`.
pub fn hash_grid_encode_bwd(
    ctx: &ComputeContext,
    coords: &DenseTensor,
    d_out: &DenseTensor,
    cfg: HashGridConfig,
) -> ComputeResult<DenseTensor> {
    let n_pts = coords.dims()[0];
    let ch = coords.to_vec::<f32>(ctx)?;
    let doh = d_out.to_vec::<f32>(ctx)?;
    let ress = cfg.level_resolutions();
    let mut d_table = vec![0.0f32; cfg.num_levels * cfg.table_size * cfg.feat_dim];

    for pt in 0..n_pts {
        let cx = ch[pt * 3].clamp(0.0, 1.0);
        let cy = ch[pt * 3 + 1].clamp(0.0, 1.0);
        let cz = ch[pt * 3 + 2].clamp(0.0, 1.0);
        for (lvl, &res_u) in ress.iter().enumerate() {
            let res = res_u as f32;
            let (sx, sy, sz) = (cx * res, cy * res, cz * res);
            let (x0, y0, z0) = (sx.floor() as u32, sy.floor() as u32, sz.floor() as u32);
            let (tx, ty, tz) = (sx - x0 as f32, sy - y0 as f32, sz - z0 as f32);
            let lvl_base = lvl * cfg.table_size * cfg.feat_dim;
            let out_base = (pt * cfg.num_levels + lvl) * cfg.feat_dim;
            for dz in 0..2u32 {
                let wz = if dz == 1 { tz } else { 1.0 - tz };
                for dy in 0..2u32 {
                    let wy = if dy == 1 { ty } else { 1.0 - ty };
                    for dx in 0..2u32 {
                        let wx = if dx == 1 { tx } else { 1.0 - tx };
                        let w = wx * wy * wz;
                        let slot = ngp_spatial_hash(x0 + dx, y0 + dy, z0 + dz, cfg.table_size);
                        for f in 0..cfg.feat_dim {
                            d_table[lvl_base + slot * cfg.feat_dim + f] += w * doh[out_base + f];
                        }
                    }
                }
            }
        }
    }
    DenseTensor::from_f32_slice(
        ctx,
        &[cfg.num_levels as i64, cfg.table_size as i64, cfg.feat_dim as i64],
        &d_table,
    )
}

/// NeRF volumetric emission-absorption quadrature forward.
pub fn nerf_volume_render_fwd(
    sigmas: &[f32],
    rgbs: &[f32],
    deltas: &[f32],
    z_vals: &[f32],
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rgb_out = vec![0.0f32; n_rays * 3];
    let mut depth_out = vec![0.0f32; n_rays];
    let mut acc_out = vec![0.0f32; n_rays];
    let mut weights = vec![0.0f32; n_rays * n_samples];

    for r in 0..n_rays {
        let mut t_rem = 1.0f32;
        let mut c_acc = [0.0f32; 3];
        let mut d_acc = 0.0f32;
        let mut w_acc = 0.0f32;
        for s in 0..n_samples {
            let idx = r * n_samples + s;
            let alpha = 1.0 - (-sigmas[idx].max(0.0) * deltas[idx].max(0.0)).exp();
            let w = t_rem * alpha;
            weights[idx] = w;
            c_acc[0] += w * rgbs[idx * 3];
            c_acc[1] += w * rgbs[idx * 3 + 1];
            c_acc[2] += w * rgbs[idx * 3 + 2];
            d_acc += w * z_vals[idx];
            w_acc += w;
            t_rem *= 1.0 - alpha;
        }
        rgb_out[r * 3] = c_acc[0] + t_rem * bg_rgb[0];
        rgb_out[r * 3 + 1] = c_acc[1] + t_rem * bg_rgb[1];
        rgb_out[r * 3 + 2] = c_acc[2] + t_rem * bg_rgb[2];
        depth_out[r] = d_acc;
        acc_out[r] = w_acc;
    }
    (rgb_out, depth_out, acc_out, weights)
}

/// Analytical backward pass for [`nerf_volume_render_fwd`] given `d_rgb [N_rays*3]`.
#[allow(clippy::too_many_arguments)]
pub fn nerf_volume_render_bwd(
    d_rgb: &[f32],
    sigmas: &[f32],
    rgbs: &[f32],
    deltas: &[f32],
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> (Vec<f32>, Vec<f32>) {
    let mut d_sig = vec![0.0f32; n_rays * n_samples];
    let mut d_col = vec![0.0f32; n_rays * n_samples * 3];

    for r in 0..n_rays {
        let dl = [d_rgb[r * 3], d_rgb[r * 3 + 1], d_rgb[r * 3 + 2]];
        let mut t_arr = vec![0.0f32; n_samples];
        let mut a_arr = vec![0.0f32; n_samples];
        let mut t_rem = 1.0f32;
        for s in 0..n_samples {
            let idx = r * n_samples + s;
            let alpha = 1.0 - (-sigmas[idx].max(0.0) * deltas[idx].max(0.0)).exp();
            t_arr[s] = t_rem;
            a_arr[s] = alpha;
            t_rem *= 1.0 - alpha;
        }
        let mut c_suffix = bg_rgb;
        for s in (0..n_samples).rev() {
            let idx = r * n_samples + s;
            let alpha = a_arr[s];
            let t_i = t_arr[s];
            let w = t_i * alpha;
            d_col[idx * 3] = dl[0] * w;
            d_col[idx * 3 + 1] = dl[1] * w;
            d_col[idx * 3 + 2] = dl[2] * w;

            let d_alpha = t_i
                * (dl[0] * (rgbs[idx * 3] - c_suffix[0])
                    + dl[1] * (rgbs[idx * 3 + 1] - c_suffix[1])
                    + dl[2] * (rgbs[idx * 3 + 2] - c_suffix[2]));
            if sigmas[idx] > 0.0 {
                d_sig[idx] = d_alpha * (1.0 - alpha) * deltas[idx].max(0.0);
            }
            c_suffix[0] = alpha * rgbs[idx * 3] + (1.0 - alpha) * c_suffix[0];
            c_suffix[1] = alpha * rgbs[idx * 3 + 1] + (1.0 - alpha) * c_suffix[1];
            c_suffix[2] = alpha * rgbs[idx * 3 + 2] + (1.0 - alpha) * c_suffix[2];
        }
    }
    (d_sig, d_col)
}
