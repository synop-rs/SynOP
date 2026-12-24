//! Shared CUDA NVRTC kernel source for L1 extended domain ops (SNN AELIF, Audio RNN-T, Vision RoIAlign/GridSample, 3DGS, Instant-NGP HashGrid).

use crate::{ComputeContext, DenseTensor};
use synop_hal::DeviceKind;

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
        int x0 = (int)nearbyintf(ix);
        int y0 = (int)nearbyintf(iy);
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

__device__ __forceinline__ int synop_map_coord(int c, int size, int pad_mode) {
    if (pad_mode == 0) {
        return (c >= 0 && c < size) ? c : -1;
    } else if (pad_mode == 1) {
        return (c < 0) ? 0 : ((c >= size) ? (size - 1) : c);
    } else {
        int r = (int)floorf(synop_reflect_coord((float)c, 0.0f, (float)(size - 1)) + 0.5f);
        if (r < 0) r = 0; if (r >= size) r = size - 1;
        return r;
    }
}

// 3b. GridSample 2D Backward (channel-parallel warp-cooperative: 1 warp per spatial pos (b, oh, ow)
//     when channels >= 8 -> 32x channel parallelism + __shfl_down_sync for d_grid, ZERO d_grid atomics!)
__global__ void synop_grid_sample_2d_bwd_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ input,
    const float* __restrict__ grid,
    float* __restrict__ d_input,
    float* __restrict__ d_grid,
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
    // 1 warp (32 lanes) collaborates on 1 spatial pixel sp_idx across channels c = lane, lane+32, ...
    unsigned long long warp_global = ((unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x) >> 5;
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long total_sp = n_batch * out_h * out_w;
    if (warp_global >= total_sp) return;
    unsigned long long sp_idx = warp_global;

    int nearest = (int)nearest_u64;
    int pad_mode = (int)pad_mode_u64;
    int align_corners = (int)align_corners_u64;
    int ih = (int)in_h;
    int iw = (int)in_w;

    unsigned long long ow = sp_idx % out_w;
    unsigned long long tmp = sp_idx / out_w;
    unsigned long long oh = tmp % out_h;
    unsigned long long b = tmp / out_h;

    unsigned long long g_off = sp_idx * 2ULL;
    float gx = grid[g_off];
    float gy = grid[g_off + 1ULL];

    float ix, iy, gix_mult, giy_mult;
    if (align_corners) {
        gix_mult = 0.5f * (float)(in_w - 1ULL);
        giy_mult = 0.5f * (float)(in_h - 1ULL);
        ix = (gx + 1.0f) * gix_mult;
        iy = (gy + 1.0f) * giy_mult;
    } else {
        gix_mult = 0.5f * (float)in_w;
        giy_mult = 0.5f * (float)in_h;
        ix = ((gx + 1.0f) * (float)in_w - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * (float)in_h - 1.0f) * 0.5f;
    }

    if (nearest) {
        int x0 = synop_map_coord((int)nearbyintf(ix), iw, pad_mode);
        int y0 = synop_map_coord((int)nearbyintf(iy), ih, pad_mode);
        if (x0 >= 0 && y0 >= 0) {
            unsigned long long in_off = (unsigned long long)y0 * in_w + (unsigned long long)x0;
            unsigned long long out_off = oh * out_w + ow;
            for (unsigned long long c = lane; c < channels; c += 32ULL) {
                float go = grad_out[((b * channels + c) * out_h * out_w) + out_off];
                atomicAdd(d_input + ((b * channels + c) * in_h * in_w) + in_off, go);
            }
        }
        if (lane == 0U) {
            d_grid[g_off] = 0.0f;
            d_grid[g_off + 1ULL] = 0.0f;
        }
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

    int mx0 = synop_map_coord(x0, iw, pad_mode);
    int mx1 = synop_map_coord(x1, iw, pad_mode);
    int my0 = synop_map_coord(y0, ih, pad_mode);
    int my1 = synop_map_coord(y1, ih, pad_mode);

    float w00 = wy0 * wx0;
    float w01 = wy0 * wx1;
    float w10 = wy1 * wx0;
    float w11 = wy1 * wx1;

    float gix = 0.0f;
    float giy = 0.0f;
    unsigned long long out_off = oh * out_w + ow;
    unsigned long long plane_in_sz = in_h * in_w;
    unsigned long long plane_out_sz = out_h * out_w;

    for (unsigned long long c = lane; c < channels; c += 32ULL) {
        unsigned long long bc = b * channels + c;
        float go = grad_out[bc * plane_out_sz + out_off];
        const float* in_p = input + bc * plane_in_sz;
        float* din_p = d_input + bc * plane_in_sz;

        float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
        if (my0 >= 0 && mx0 >= 0) {
            unsigned long long o = (unsigned long long)my0 * in_w + (unsigned long long)mx0;
            v00 = in_p[o];
            atomicAdd(din_p + o, go * w00);
        }
        if (my0 >= 0 && mx1 >= 0) {
            unsigned long long o = (unsigned long long)my0 * in_w + (unsigned long long)mx1;
            v01 = in_p[o];
            atomicAdd(din_p + o, go * w01);
        }
        if (my1 >= 0 && mx0 >= 0) {
            unsigned long long o = (unsigned long long)my1 * in_w + (unsigned long long)mx0;
            v10 = in_p[o];
            atomicAdd(din_p + o, go * w10);
        }
        if (my1 >= 0 && mx1 >= 0) {
            unsigned long long o = (unsigned long long)my1 * in_w + (unsigned long long)mx1;
            v11 = in_p[o];
            atomicAdd(din_p + o, go * w11);
        }
        gix += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10));
        giy += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gix += __shfl_down_sync(0xFFFFFFFFU, gix, off);
        giy += __shfl_down_sync(0xFFFFFFFFU, giy, off);
    }
    if (lane == 0U) {
        d_grid[g_off] = gix * gix_mult;
        d_grid[g_off + 1ULL] = giy * giy_mult;
    }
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

// 7. AELIF (AdEx) Analytical Surrogate-Gradient Backward on GPU VRAM
// surrogate_kind: 0=FastSigmoid, 1=Atan, 2=SuperSpike, 3=Triangular
__global__ void synop_aelif_step_bwd_f32(
    const float* __restrict__ d_spikes,
    const float* __restrict__ d_v_next,
    const float* __restrict__ d_w_next,
    const float* __restrict__ v_prev,
    const float* __restrict__ v_pre,
    const float* __restrict__ params,
    float* __restrict__ d_curr,
    float* __restrict__ d_vp,
    float* __restrict__ d_wp,
    unsigned long long n,
    unsigned long long surrogate_kind,
    unsigned long long alpha_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float c_mem = params[0];
    float g_leak = params[1];
    float v_thresh = params[3];
    float delta_t = params[4];
    float v_peak = params[5];
    float v_reset = params[6];
    float tau_w = params[7];
    float a_subthresh = params[8];
    float b_spike_adapt = params[9];
    float dt = params[10];
    float exp_clamp = params[11];

    float alpha = __uint_as_float((unsigned int)alpha_bits);
    if (alpha < 1e-4f) alpha = 1e-4f;

    float v = v_prev[i];
    float vp = v_pre[i];
    float spk = (vp >= v_peak) ? 1.0f : 0.0f;
    float u = vp - v_peak;

    float ds_dvpre = 0.0f;
    if (surrogate_kind == 0ULL) {
        float d = 1.0f + alpha * fabsf(u);
        ds_dvpre = 0.5f * alpha / (d * d);
    } else if (surrogate_kind == 1ULL) {
        float z = 1.5707963267948966f * alpha * u;
        ds_dvpre = 0.5f * alpha / (1.0f + z * z);
    } else if (surrogate_kind == 2ULL) {
        float d = 1.0f + alpha * fabsf(u);
        ds_dvpre = 1.0f / (d * d);
    } else {
        float tv = 1.0f - alpha * fabsf(u);
        ds_dvpre = (tv > 0.0f) ? (tv * alpha) : 0.0f;
    }

    float ds = d_spikes[i];
    float dvn = d_v_next[i];
    float dwn = d_w_next[i];

    float d_s_total = ds + dvn * (v_reset - vp) + dwn * b_spike_adapt;
    float d_vpre = d_s_total * ds_dvpre + dvn * (1.0f - spk);
    float d_wpre = dwn;

    float dt_over_c = dt / c_mem;
    float dt_over_tau = dt / tau_w;
    float raw_arg = (v - v_thresh) / delta_t;
    float d_exp_dv = (raw_arg >= -20.0f && raw_arg <= exp_clamp) ? (g_leak * expf(raw_arg)) : 0.0f;

    float dvpre_dv = 1.0f + dt_over_c * (-g_leak + d_exp_dv);
    float dvpre_dw = -dt_over_c;
    float dwpre_dv = dt_over_tau * a_subthresh;
    float dwpre_dw = 1.0f - dt_over_tau;

    d_curr[i] = d_vpre * dt_over_c;
    d_vp[i] = d_vpre * dvpre_dv + d_wpre * dwpre_dv;
    d_wp[i] = d_vpre * dvpre_dw + d_wpre * dwpre_dw;
}

// 8. Instant-NGP Multi-Resolution HashGrid Backward (atomicAdd scatter-add on GPU VRAM)
__global__ void synop_hash_grid_encode_bwd_f32(
    const float* __restrict__ coords,
    const float* __restrict__ d_out,
    const unsigned int* __restrict__ resolutions,
    float* __restrict__ d_table,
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
    float res = (float)resolutions[lvl];

    float cx = fminf(fmaxf(coords[pt * 3ULL], 0.0f), 1.0f) * res;
    float cy = fminf(fmaxf(coords[pt * 3ULL + 1ULL], 0.0f), 1.0f) * res;
    float cz = fminf(fmaxf(coords[pt * 3ULL + 2ULL], 0.0f), 1.0f) * res;

    unsigned int x0 = (unsigned int)floorf(cx);
    unsigned int y0 = (unsigned int)floorf(cy);
    unsigned int z0 = (unsigned int)floorf(cz);
    float tx = cx - (float)x0;
    float ty = cy - (float)y0;
    float tz = cz - (float)z0;

    unsigned long long lvl_base = lvl * table_size * feat_dim;
    unsigned long long out_base = (pt * num_levels + lvl) * feat_dim;

    for (unsigned int dz = 0; dz < 2; ++dz) {
        float wz = dz ? tz : (1.0f - tz);
        for (unsigned int dy = 0; dy < 2; ++dy) {
            float wy = dy ? ty : (1.0f - ty);
            for (unsigned int dx = 0; dx < 2; ++dx) {
                float wx = dx ? tx : (1.0f - tx);
                float w = wx * wy * wz;
                unsigned int h = (x0 + dx) ^ ((y0 + dy) * 2654435761u) ^ ((z0 + dz) * 805459861u);
                unsigned long long slot = (unsigned long long)h % table_size;
                unsigned long long tbl_off = lvl_base + slot * feat_dim;
                for (unsigned long long f = 0; f < feat_dim; ++f) {
                    atomicAdd(&d_table[tbl_off + f], w * d_out[out_base + f]);
                }
            }
        }
    }
}

// 9. 3DGS Analytical Rasterizer Backward (pixel-parallel with atomicAdd on GPU VRAM)
__global__ void synop_gaussian_splat_rasterize_bwd_f32(
    const float* __restrict__ d_img,
    const float* __restrict__ means2d,
    const float* __restrict__ conics,
    const float* __restrict__ colors,
    const float* __restrict__ opacities,
    const float* __restrict__ bg_rgb,
    float* __restrict__ d_m2,
    float* __restrict__ d_cn,
    float* __restrict__ d_col,
    float* __restrict__ d_op,
    unsigned long long num_splats,
    unsigned long long height,
    unsigned long long width
) {
    unsigned long long pid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= height * width) return;

    unsigned long long py = pid / width;
    unsigned long long px = pid % width;
    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;

    float dl0 = d_img[pid * 3ULL];
    float dl1 = d_img[pid * 3ULL + 1ULL];
    float dl2 = d_img[pid * 3ULL + 2ULL];

    // Pass 1: forward transmittance to find last active splat index and final T_rem
    float t_rem = 1.0f;
    unsigned long long last_active = 0ULL;
    int any_active = 0;
    for (unsigned long long i = 0; i < num_splats; ++i) {
        float dx = fx - means2d[i * 2ULL];
        float dy = fy - means2d[i * 2ULL + 1ULL];
        float a = conics[i * 3ULL];
        float b = conics[i * 3ULL + 1ULL];
        float c = conics[i * 3ULL + 2ULL];
        float power = -0.5f * (a * dx * dx + 2.0f * b * dx * dy + c * dy * dy);
        if (power > 0.0f || power < -20.0f) continue;
        float g_val = expf(power);
        float raw_alpha = opacities[i] * g_val;
        if (raw_alpha < (1.0f / 255.0f)) continue;
        float alpha = fminf(raw_alpha, 0.99f);
        last_active = i;
        any_active = 1;
        t_rem *= (1.0f - alpha);
        if (t_rem < 1e-4f) break;
    }
    if (!any_active) return;

    // Pass 2: reverse-order exact gradient accumulation
    float accum_rec0 = bg_rgb[0];
    float accum_rec1 = bg_rgb[1];
    float accum_rec2 = bg_rgb[2];
    float t_cur = t_rem;

    for (long long ii = (long long)last_active; ii >= 0; --ii) {
        unsigned long long i = (unsigned long long)ii;
        float dx = fx - means2d[i * 2ULL];
        float dy = fy - means2d[i * 2ULL + 1ULL];
        float a = conics[i * 3ULL];
        float b = conics[i * 3ULL + 1ULL];
        float c = conics[i * 3ULL + 2ULL];
        float power = -0.5f * (a * dx * dx + 2.0f * b * dx * dy + c * dy * dy);
        if (power > 0.0f || power < -20.0f) continue;
        float g_val = expf(power);
        float raw_alpha = opacities[i] * g_val;
        if (raw_alpha < (1.0f / 255.0f)) continue;
        float alpha = fminf(raw_alpha, 0.99f);

        float t_i = t_cur / fmaxf(1.0f - alpha, 1e-7f);
        t_cur = t_i;
        float w = t_i * alpha;

        atomicAdd(&d_col[i * 3ULL], dl0 * w);
        atomicAdd(&d_col[i * 3ULL + 1ULL], dl1 * w);
        atomicAdd(&d_col[i * 3ULL + 2ULL], dl2 * w);

        float cr = colors[i * 3ULL];
        float cg = colors[i * 3ULL + 1ULL];
        float cb = colors[i * 3ULL + 2ULL];
        float d_alpha = t_i * (dl0 * (cr - accum_rec0) + dl1 * (cg - accum_rec1) + dl2 * (cb - accum_rec2));

        if (raw_alpha < 0.99f) {
            atomicAdd(&d_op[i], d_alpha * g_val);
            float d_power = d_alpha * alpha;
            atomicAdd(&d_m2[i * 2ULL], d_power * (a * dx + b * dy));
            atomicAdd(&d_m2[i * 2ULL + 1ULL], d_power * (b * dx + c * dy));
            atomicAdd(&d_cn[i * 3ULL], -0.5f * d_power * dx * dx);
            atomicAdd(&d_cn[i * 3ULL + 1ULL], -d_power * dx * dy);
            atomicAdd(&d_cn[i * 3ULL + 2ULL], -0.5f * d_power * dy * dy);
        }
        accum_rec0 = alpha * cr + (1.0f - alpha) * accum_rec0;
        accum_rec1 = alpha * cg + (1.0f - alpha) * accum_rec1;
        accum_rec2 = alpha * cb + (1.0f - alpha) * accum_rec2;
    }
}

// 10. NeRF Volumetric Emission-Absorption Forward (ray-parallel on GPU VRAM)
__global__ void synop_nerf_volume_render_fwd_f32(
    const float* __restrict__ sigmas,
    const float* __restrict__ rgbs,
    const float* __restrict__ deltas,
    const float* __restrict__ z_vals,
    const float* __restrict__ bg_rgb,
    float* __restrict__ rgb_out,
    float* __restrict__ depth_out,
    float* __restrict__ acc_out,
    float* __restrict__ weights,
    unsigned long long n_rays,
    unsigned long long n_samples
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rays) return;

    float t_rem = 1.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    float d_acc = 0.0f;
    float w_acc = 0.0f;
    for (unsigned long long s = 0; s < n_samples; ++s) {
        unsigned long long idx = r * n_samples + s;
        float sig = fmaxf(sigmas[idx], 0.0f);
        float del = fmaxf(deltas[idx], 0.0f);
        float alpha = 1.0f - expf(-sig * del);
        float w = t_rem * alpha;
        weights[idx] = w;
        c0 += w * rgbs[idx * 3ULL];
        c1 += w * rgbs[idx * 3ULL + 1ULL];
        c2 += w * rgbs[idx * 3ULL + 2ULL];
        d_acc += w * z_vals[idx];
        w_acc += w;
        t_rem *= (1.0f - alpha);
    }
    rgb_out[r * 3ULL] = c0 + t_rem * bg_rgb[0];
    rgb_out[r * 3ULL + 1ULL] = c1 + t_rem * bg_rgb[1];
    rgb_out[r * 3ULL + 2ULL] = c2 + t_rem * bg_rgb[2];
    depth_out[r] = d_acc;
    acc_out[r] = w_acc;
}

// 11. NeRF Volumetric Emission-Absorption Backward (ray-parallel 2-pass exact reverse on GPU VRAM)
__global__ void synop_nerf_volume_render_bwd_f32(
    const float* __restrict__ d_rgb,
    const float* __restrict__ sigmas,
    const float* __restrict__ rgbs,
    const float* __restrict__ deltas,
    const float* __restrict__ bg_rgb,
    float* __restrict__ d_sig,
    float* __restrict__ d_col,
    unsigned long long n_rays,
    unsigned long long n_samples
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rays) return;

    float dl0 = d_rgb[r * 3ULL];
    float dl1 = d_rgb[r * 3ULL + 1ULL];
    float dl2 = d_rgb[r * 3ULL + 2ULL];

    // Forward pass to compute total transmittance and accumulated RGB
    float t_rem = 1.0f;
    float c_total0 = 0.0f, c_total1 = 0.0f, c_total2 = 0.0f;
    for (unsigned long long s = 0; s < n_samples; ++s) {
        unsigned long long idx = r * n_samples + s;
        float sig = fmaxf(sigmas[idx], 0.0f);
        float del = fmaxf(deltas[idx], 0.0f);
        float alpha = 1.0f - expf(-sig * del);
        float w = t_rem * alpha;
        c_total0 += w * rgbs[idx * 3ULL];
        c_total1 += w * rgbs[idx * 3ULL + 1ULL];
        c_total2 += w * rgbs[idx * 3ULL + 2ULL];
        t_rem *= (1.0f - alpha);
    }
    c_total0 += t_rem * bg_rgb[0];
    c_total1 += t_rem * bg_rgb[1];
    c_total2 += t_rem * bg_rgb[2];

    // Forward pass 2: compute exact gradients using suffix_color = (c_total - c_prefix) / t_next
    // Note: t_i * (rgb_i - c_suffix_i) = t_i * rgb_i - (c_total - c_prefix_after_i) / (1 - alpha_i)
    float t_i = 1.0f;
    float c_pref0 = 0.0f, c_pref1 = 0.0f, c_pref2 = 0.0f;
    for (unsigned long long s = 0; s < n_samples; ++s) {
        unsigned long long idx = r * n_samples + s;
        float sig_raw = sigmas[idx];
        float sig = fmaxf(sig_raw, 0.0f);
        float del = fmaxf(deltas[idx], 0.0f);
        float om_alpha = expf(-sig * del);
        float alpha = 1.0f - om_alpha;
        float w = t_i * alpha;

        float cr = rgbs[idx * 3ULL];
        float cg = rgbs[idx * 3ULL + 1ULL];
        float cb = rgbs[idx * 3ULL + 2ULL];
        d_col[idx * 3ULL] = dl0 * w;
        d_col[idx * 3ULL + 1ULL] = dl1 * w;
        d_col[idx * 3ULL + 2ULL] = dl2 * w;

        c_pref0 += w * cr;
        c_pref1 += w * cg;
        c_pref2 += w * cb;

        // c_after = c_total - c_pref = t_i * (1 - alpha) * c_suffix
        // Therefore d_alpha * (1 - alpha) = t_i * (1 - alpha) * dot(dl, rgb) - dot(dl, c_after)
        float rem0 = c_total0 - c_pref0;
        float rem1 = c_total1 - c_pref1;
        float rem2 = c_total2 - c_pref2;
        float d_alpha_om = t_i * om_alpha * (dl0 * cr + dl1 * cg + dl2 * cb)
                         - (dl0 * rem0 + dl1 * rem1 + dl2 * rem2);
        d_sig[idx] = (sig_raw > 0.0f) ? (d_alpha_om * del) : 0.0f;
        t_i *= om_alpha;
    }
}

// 12. Swin Transformer 2D Window Partition / Reverse on GPU VRAM (direction: 0=partition, 1=reverse)
__global__ void synop_window_partition_2d_f32(
    const float* __restrict__ inp,
    float* __restrict__ out,
    unsigned long long b,
    unsigned long long h,
    unsigned long long w,
    unsigned long long c,
    unsigned long long ws,
    unsigned long long reverse_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b * h * w * c;
    if (idx >= total) return;

    unsigned long long ch = idx % c;
    unsigned long long tmp = idx / c;
    unsigned long long x_pos = tmp % w;
    tmp /= w;
    unsigned long long y = tmp % h;
    unsigned long long bi = tmp / h;

    unsigned long long nh = h / ws;
    unsigned long long nw = w / ws;
    unsigned long long wh = y / ws;
    unsigned long long dy = y % ws;
    unsigned long long ww = x_pos / ws;
    unsigned long long dx = x_pos % ws;

    unsigned long long win_idx = (bi * nh + wh) * nw + ww;
    unsigned long long win_off = (((win_idx * ws + dy) * ws + dx) * c) + ch;

    if (reverse_u64 == 0ULL) {
        out[win_off] = inp[idx];
    } else {
        out[idx] = inp[win_off];
    }
}

// 13. Swin Transformer 2D Cyclic Shift on GPU VRAM
__global__ void synop_cyclic_shift_2d_f32(
    const float* __restrict__ inp,
    float* __restrict__ out,
    unsigned long long b,
    unsigned long long h,
    unsigned long long w,
    unsigned long long c,
    unsigned long long shift_y_u64,
    unsigned long long shift_x_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b * h * w * c;
    if (idx >= total) return;

    long long sy = (long long)shift_y_u64;
    long long sx = (long long)shift_x_u64;

    unsigned long long ch = idx % c;
    unsigned long long tmp = idx / c;
    unsigned long long x = tmp % w;
    tmp /= w;
    unsigned long long y = tmp % h;
    unsigned long long bi = tmp / h;

    long long hh = (long long)h;
    long long ww = (long long)w;
    unsigned long long dy = (unsigned long long)((((long long)y + sy) % hh + hh) % hh);
    unsigned long long dx = (unsigned long long)((((long long)x + sx) % ww + ww) % ww);
    unsigned long long dst = (((bi * h + dy) * w + dx) * c) + ch;
    out[dst] = inp[idx];
}

// 14. Pairwise Box IoU Matrix [N, M] on GPU VRAM
__global__ void synop_box_iou_matrix_f32(
    const float* __restrict__ boxes1,
    const float* __restrict__ boxes2,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long m
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * m) return;
    unsigned long long i = idx / m;
    unsigned long long j = idx % m;

    float ax0 = boxes1[i * 4ULL], ay0 = boxes1[i * 4ULL + 1ULL], ax1 = boxes1[i * 4ULL + 2ULL], ay1 = boxes1[i * 4ULL + 3ULL];
    float bx0 = boxes2[j * 4ULL], by0 = boxes2[j * 4ULL + 1ULL], bx1 = boxes2[j * 4ULL + 2ULL], by1 = boxes2[j * 4ULL + 3ULL];
    float area_a = fmaxf(ax1 - ax0, 0.0f) * fmaxf(ay1 - ay0, 0.0f);
    float area_b = fmaxf(bx1 - bx0, 0.0f) * fmaxf(by1 - by0, 0.0f);
    float iw = fmaxf(fminf(ax1, bx1) - fmaxf(ax0, bx0), 0.0f);
    float ih = fmaxf(fminf(ay1, by1) - fmaxf(ay0, by0), 0.0f);
    float inter = iw * ih;
    float uni = fmaxf(area_a + area_b - inter, 1e-9f);
    out[idx] = inter / uni;
}

// 15. PointNet++ L2 Ball Query on GPU VRAM ([B, N, D] points, [B, M, D] queries -> [B, M, K] i32)
__global__ void synop_ball_query_f32(
    const float* __restrict__ points,
    const float* __restrict__ queries,
    int* __restrict__ out_idx,
    unsigned long long b,
    unsigned long long n,
    unsigned long long m,
    unsigned long long d,
    unsigned long long k,
    unsigned long long r2_bits
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= b * m) return;

    float r2 = __uint_as_float((unsigned int)r2_bits);
    unsigned long long bi = tid / m;
    unsigned long long qi = tid % m;

    const float* q_ptr = queries + (bi * m + qi) * d;
    const float* p_base = points + bi * n * d;
    int* dst = out_idx + (bi * m + qi) * k;

    unsigned long long found = 0ULL;
    int first_idx = 0;
    for (unsigned long long pi = 0; pi < n && found < k; ++pi) {
        const float* p_ptr = p_base + pi * d;
        float dist2 = 0.0f;
        for (unsigned long long dim = 0; dim < d; ++dim) {
            float diff = p_ptr[dim] - q_ptr[dim];
            dist2 += diff * diff;
        }
        if (dist2 <= r2) {
            if (found == 0ULL) first_idx = (int)pi;
            dst[found++] = (int)pi;
        }
    }
    for (unsigned long long j = found; j < k; ++j) {
        dst[j] = first_idx;
    }
}

// 16. GNN Scatter-Sum on GPU VRAM ([E, F] src, [E] i32 index -> [N, F] dst)
__global__ void synop_scatter_sum_f32(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ dst,
    unsigned long long edges,
    unsigned long long num_nodes,
    unsigned long long feat_dim
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= edges * feat_dim) return;
    unsigned long long e = tid / feat_dim;
    unsigned long long f = tid % feat_dim;
    int target = index[e];
    if (target >= 0 && (unsigned long long)target < num_nodes) {
        atomicAdd(&dst[(unsigned long long)target * feat_dim + f], src[tid]);
    }
}

// 17. Vision NCHW Flip on GPU VRAM (flip_vertical=0: horizontal W flip, flip_vertical=1: vertical H flip)
__global__ void synop_flip_nchw_f32(
    const float* __restrict__ inp,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long c,
    unsigned long long h,
    unsigned long long w,
    unsigned long long flip_vertical
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * c * h * w;
    if (tid >= total) return;
    unsigned long long x = tid % w;
    unsigned long long tmp = tid / w;
    unsigned long long y = tmp % h;
    unsigned long long bc = tmp / h;
    unsigned long long sx = (flip_vertical == 0ULL) ? (w - 1ULL - x) : x;
    unsigned long long sy = (flip_vertical != 0ULL) ? (h - 1ULL - y) : y;
    out[tid] = inp[((bc * h + sy) * w) + sx];
}

// 18. Vision NCHW Channel-wise Normalize on GPU VRAM
__global__ void synop_normalize_nchw_f32(
    const float* __restrict__ inp,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long c,
    unsigned long long hw
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * c * hw;
    if (tid >= total) return;
    unsigned long long ch = (tid / hw) % c;
    out[tid] = (inp[tid] - mean[ch]) * inv_std[ch];
}

} // extern "C"
"#;

/// Executes `f(start, end)` in parallel across available CPU cores for disjoint sub-ranges of `0..total`.
/// Uses zero thread-spawn overhead when `total <= min_chunk`.
pub fn parallel_for_range(total: usize, min_chunk: usize, f: impl Fn(usize, usize) + Sync) {
    if total == 0 {
        return;
    }
    let chunk_floor = min_chunk.max(1);
    if total <= chunk_floor {
        f(0, total);
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(total.div_ceil(chunk_floor));
    if threads <= 1 {
        f(0, total);
        return;
    }
    let stride = total.div_ceil(threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for t in 0..threads {
            let start = t * stride;
            if start >= total {
                break;
            }
            let end = (start + stride).min(total);
            s.spawn(move || f_ref(start, end));
        }
    });
}

/// Executes `f(start, end)` in parallel using `ComputeContext`'s CPU thread pool when available,
/// or scoped OS threads otherwise.
pub fn parallel_for_ctx(
    ctx: &ComputeContext,
    total: usize,
    min_chunk: usize,
    f: impl Fn(usize, usize) + Sync,
) {
    if total == 0 {
        return;
    }
    let chunk_floor = min_chunk.max(1);
    if total <= chunk_floor {
        f(0, total);
        return;
    }
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool().parallel_for(total, chunk_floor, f);
    } else {
        parallel_for_range(total, chunk_floor, f);
    }
}

#[inline]
pub(super) fn is_cuda_ctx(ctx: &ComputeContext) -> bool {
    ctx.device().handle().kind == DeviceKind::CUDA
}

#[inline]
pub(super) fn tensor_dims(t: &DenseTensor) -> Vec<usize> {
    t.dims()[..t.rank()].to_vec()
}

#[inline]
pub(super) fn to_i64_dims(dims: &[usize]) -> Vec<i64> {
    dims.iter().map(|&d| d as i64).collect()
}

#[inline]
pub(super) fn log_add_exp_f64(a: f64, b: f64) -> f64 {
    if a <= -1e29 {
        return b;
    }
    if b <= -1e29 {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

