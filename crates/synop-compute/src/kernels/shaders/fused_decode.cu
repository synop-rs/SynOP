// Phase 2 Fast FP8 Scaled Linear + Fused Decode Micro-Op CUDA Kernels.
// Requires `common_ptx.cuh` to be prepended (warp_reduce_sum, warp_reduce_max,
// synop_fp8_e4m3_to_f32, synop_f32_to_fp8_e4m3_rn, synop_load_typed, synop_store_typed).

extern "C" {

// Local IEEE/OCP FP8 E5M2 -> F32 converter (1 sign, 5 exp bias=15, 2 mant).
__device__ __forceinline__ float synop_fd_fp8_e5m2_to_f32(unsigned char v) {
    unsigned int sign = ((unsigned int)(v & 0x80u)) << 24;
    unsigned int exp = (v >> 2) & 0x1Fu;
    unsigned int mant = v & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float f = (float)mant * (1.0f / 65536.0f);
        return sign ? -f : f;
    }
    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (mant << 21));
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 21));
}

// ============================================================================
// 1. Warp-Cooperative FP8 GEMV / Small-Batch GEMM (zero dequant buffer)
//    4 warps (128 threads) per block, 2D grid = (ceil(N / 4), M, 1).
//    Loads 4 FP8 bytes (uint32_t) per lane -> 128B coalesced warp loads when K % 4 == 0.
// ============================================================================
__global__ void synop_fp8_warp_gemv(
    const void* __restrict__ x,
    const unsigned char* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long n_cols,
    unsigned long long k_dim,
    unsigned long long x_dc,
    unsigned long long is_e5m2,
    unsigned long long per_row_scale,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= n_cols || tok_row >= m_rows) return;

    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long x_base = tok_row * k_dim;
    const unsigned char* w_row = w_fp8 + out_col * k_dim;
    float acc = 0.0f;

    if ((k_dim & 3ULL) == 0ULL) {
        unsigned long long k4 = k_dim >> 2;
        const unsigned int* w_row_u32 = (const unsigned int*)w_row;
        if (x_code == 0u) {
            const float4* x_row_f4 = ((const float4*)x) + (x_base >> 2);
            if (is_e5m2) {
                for (unsigned long long i = (unsigned long long)lane; i < k4; i += 32ULL) {
                    unsigned int w4 = w_row_u32[i];
                    float4 xv = x_row_f4[i];
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)(w4 & 0xFFu)), xv.x, acc);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)((w4 >> 8) & 0xFFu)), xv.y, acc);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)((w4 >> 16) & 0xFFu)), xv.z, acc);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)(w4 >> 24)), xv.w, acc);
                }
            } else {
                for (unsigned long long i = (unsigned long long)lane; i < k4; i += 32ULL) {
                    unsigned int w4 = w_row_u32[i];
                    float4 xv = x_row_f4[i];
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)(w4 & 0xFFu)), xv.x, acc);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)((w4 >> 8) & 0xFFu)), xv.y, acc);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)((w4 >> 16) & 0xFFu)), xv.z, acc);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)(w4 >> 24)), xv.w, acc);
                }
            }
        } else {
            if (is_e5m2) {
                for (unsigned long long i = (unsigned long long)lane; i < k4; i += 32ULL) {
                    unsigned int w4 = w_row_u32[i];
                    unsigned long long xi = x_base + (i << 2);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)(w4 & 0xFFu)), synop_load_typed(x, xi, x_code), acc);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)((w4 >> 8) & 0xFFu)), synop_load_typed(x, xi + 1ULL, x_code), acc);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)((w4 >> 16) & 0xFFu)), synop_load_typed(x, xi + 2ULL, x_code), acc);
                    acc = fmaf(synop_fd_fp8_e5m2_to_f32((unsigned char)(w4 >> 24)), synop_load_typed(x, xi + 3ULL, x_code), acc);
                }
            } else {
                for (unsigned long long i = (unsigned long long)lane; i < k4; i += 32ULL) {
                    unsigned int w4 = w_row_u32[i];
                    unsigned long long xi = x_base + (i << 2);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)(w4 & 0xFFu)), synop_load_typed(x, xi, x_code), acc);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)((w4 >> 8) & 0xFFu)), synop_load_typed(x, xi + 1ULL, x_code), acc);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)((w4 >> 16) & 0xFFu)), synop_load_typed(x, xi + 2ULL, x_code), acc);
                    acc = fmaf(synop_fp8_e4m3_to_f32((unsigned char)(w4 >> 24)), synop_load_typed(x, xi + 3ULL, x_code), acc);
                }
            }
        }
    } else {
        for (unsigned long long k = (unsigned long long)lane; k < k_dim; k += 32ULL) {
            unsigned char wb = w_row[k];
            float wf = is_e5m2 ? synop_fd_fp8_e5m2_to_f32(wb) : synop_fp8_e4m3_to_f32(wb);
            acc = fmaf(wf, synop_load_typed(x, x_base + k, x_code), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        float sc = per_row_scale ? w_scale[out_col] : w_scale[0];
        float val = acc * sc;
        if (has_bias) {
            val += synop_load_typed(bias, out_col, (unsigned int)bias_dc);
        }
        synop_store_typed(y, tok_row * n_cols + out_col, val, x_code);
    }
}

// ============================================================================
// 2. Zero-Host-Sync GPU Activation Absmax + FP8 E4M3FN Quantizer + Epilogue
//    (100% CUDA Graph capturable; feeds cuBLASLt FP8 Tensor Core GEMM)
// ============================================================================
__global__ void synop_fp8_zero_u32_one(unsigned int* __restrict__ dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst[0] = 0u;
    }
}

__global__ void synop_fp8_reduce_absmax_typed(
    const void* __restrict__ x,
    unsigned int* __restrict__ amax_u32,
    unsigned long long total_n,
    unsigned long long x_dc
) {
    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long tid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    float local_max = 0.0f;
    for (unsigned long long i = tid; i < total_n; i += stride) {
        float av = fabsf(synop_load_typed(x, i, x_code));
        if (av > local_max) local_max = av;
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float smem[8];
    unsigned int lane = threadIdx.x & 31u;
    unsigned int wid = threadIdx.x >> 5;
    if (lane == 0u) smem[wid] = local_max;
    __syncthreads();

    if (wid == 0u) {
        unsigned int n_warps = blockDim.x >> 5;
        float bm = (lane < n_warps) ? smem[lane] : 0.0f;
        bm = warp_reduce_max(bm);
        if (lane == 0u && bm > 0.0f && bm == bm) {
            atomicMax(amax_u32, __float_as_uint(bm));
        }
    }
}

__global__ void synop_fp8_quantize_x_padded(
    const void* __restrict__ x,
    const unsigned int* __restrict__ amax_u32,
    unsigned char* __restrict__ x_fp8,
    float* __restrict__ x_scale_out,
    float* __restrict__ one_out,
    unsigned long long m_rows,
    unsigned long long m_pad,
    unsigned long long k_dim,
    unsigned long long x_dc
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long total_pad = m_pad * k_dim;
    if (idx >= total_pad) return;

    float amax = __uint_as_float(amax_u32[0]);
    float x_scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    if (idx == 0ULL) {
        x_scale_out[0] = x_scale;
        one_out[0] = 1.0f;
    }

    unsigned long long valid_n = m_rows * k_dim;
    if (idx < valid_n) {
        float v = synop_load_typed(x, idx, (unsigned int)x_dc);
        x_fp8[idx] = synop_f32_to_fp8_e4m3_rn(v / x_scale);
    } else {
        x_fp8[idx] = 0u;
    }
}

__global__ void synop_fp8_epilogue_typed(
    const float* __restrict__ gemm_in,
    const float* __restrict__ w_scale,
    const void* __restrict__ bias,
    void* __restrict__ out,
    unsigned long long m_rows,
    unsigned long long n_cols,
    unsigned long long apply_per_row_scale,
    unsigned long long has_bias,
    unsigned long long bias_dc,
    unsigned long long out_dc
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long total = m_rows * n_cols;
    if (idx >= total) return;

    unsigned long long col = idx % n_cols;
    float v = gemm_in[idx];
    if (apply_per_row_scale) {
        v *= w_scale[col];
    }
    if (has_bias) {
        v += synop_load_typed(bias, col, (unsigned int)bias_dc);
    }
    synop_store_typed(out, idx, v, (unsigned int)out_dc);
}

// ============================================================================
// 3. Fused Residual Add + RMSNorm (Single Kernel Launch)
//    new_residual = residual + delta
//    normed       = rmsnorm(new_residual, weight, eps)
//    1 block (256 threads) per row; register-cached 1-pass for hidden <= 2048.
// ============================================================================
__global__ void synop_fused_residual_rmsnorm_typed(
    const void* __restrict__ residual,
    const void* __restrict__ delta,
    const void* __restrict__ weight,
    void* __restrict__ new_residual,
    void* __restrict__ normed,
    unsigned long long rows,
    unsigned long long hidden,
    unsigned long long eps_bits,
    unsigned long long x_dc,
    unsigned long long w_dc
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;

    float eps = __uint_as_float((unsigned int)eps_bits);
    unsigned int x_code = (unsigned int)x_dc;
    unsigned int w_code = (unsigned int)w_dc;
    unsigned long long base = r * hidden;

    __shared__ float smem[8];
    unsigned int lane = threadIdx.x & 31u;
    unsigned int wid = threadIdx.x >> 5;

    if (hidden <= 2048ULL) {
        float regs[8];
        int count = 0;
        float local_ss = 0.0f;
        for (unsigned long long j = (unsigned long long)threadIdx.x; j < hidden; j += (unsigned long long)blockDim.x) {
            float v = synop_load_typed(residual, base + j, x_code) + synop_load_typed(delta, base + j, x_code);
            synop_store_typed(new_residual, base + j, v, x_code);
            regs[count++] = v;
            local_ss = fmaf(v, v, local_ss);
        }
        local_ss = warp_reduce_sum(local_ss);
        if (lane == 0u) smem[wid] = local_ss;
        __syncthreads();
        if (wid == 0u) {
            unsigned int n_warps = blockDim.x >> 5;
            float tot = (lane < n_warps) ? smem[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0u) {
                smem[0] = rsqrtf(tot / (float)hidden + eps);
            }
        }
        __syncthreads();
        float inv = smem[0];
        int c = 0;
        for (unsigned long long j = (unsigned long long)threadIdx.x; j < hidden; j += (unsigned long long)blockDim.x) {
            float w = synop_load_typed(weight, j, w_code);
            synop_store_typed(normed, base + j, regs[c++] * inv * w, x_code);
        }
    } else {
        float local_ss = 0.0f;
        for (unsigned long long j = (unsigned long long)threadIdx.x; j < hidden; j += (unsigned long long)blockDim.x) {
            float v = synop_load_typed(residual, base + j, x_code) + synop_load_typed(delta, base + j, x_code);
            synop_store_typed(new_residual, base + j, v, x_code);
            local_ss = fmaf(v, v, local_ss);
        }
        local_ss = warp_reduce_sum(local_ss);
        if (lane == 0u) smem[wid] = local_ss;
        __syncthreads();
        if (wid == 0u) {
            unsigned int n_warps = blockDim.x >> 5;
            float tot = (lane < n_warps) ? smem[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0u) {
                smem[0] = rsqrtf(tot / (float)hidden + eps);
            }
        }
        __syncthreads();
        float inv = smem[0];
        for (unsigned long long j = (unsigned long long)threadIdx.x; j < hidden; j += (unsigned long long)blockDim.x) {
            float v = synop_load_typed(new_residual, base + j, x_code);
            float w = synop_load_typed(weight, j, w_code);
            synop_store_typed(normed, base + j, v * inv * w, x_code);
        }
    }
}

// ============================================================================
// 4. Fused Typed SiLU-Mul: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
//    Supports F32 (0), BF16 (1), and F16 (2) natively in 1 launch, zero copies.
// ============================================================================
__global__ void synop_fused_silu_mul_typed(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ out,
    unsigned long long n,
    unsigned long long x_dc
) {
    unsigned long long i = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (i >= n) return;
    unsigned int x_code = (unsigned int)x_dc;
    float g = synop_load_typed(gate, i, x_code);
    float u = synop_load_typed(up, i, x_code);
    float silu = g / (1.0f + expf(-g));
    synop_store_typed(out, i, silu * u, x_code);
}

} // extern "C"
