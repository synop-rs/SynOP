//! Layer 1 Fused CUDA NVRTC Kernels for Production Serving Attention Optimizations:
//! - `synop_paged_kv_scatter_f32` / `synop_paged_kv_scatter_i8` / `synop_paged_kv_scatter_fp8`
//! - `synop_paged_attn_splitk_stage1` + `synop_paged_attn_splitk_reduce` (PagedAttention + FlashDecoding
//!   Split-K with exact LSE reduction, GQA, sliding window, Gemma softcap, on-the-fly INT8/FP8 KV dequant!)
//! - `synop_flash_attn_varlen_fwd` (Zero-Padding Ragged `cu_seqlens_q`/`cu_seqlens_k` FlashAttention)
//! - `synop_cascade_merge_lse` (Exact 2-Stage Shared-Prefix Cascade LSE Merge)
//! - `synop_absorbed_mla_paged_fwd` (DeepSeek Absorbed MLA directly over compressed `c_KV` pages)

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::serving_attn::{KvCacheStorageMode, PagedAttentionParams, VarlenFlashAttnParams};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

pub const SERVING_ATTN_CUDA_SRC: &str = r#"
extern "C" {

// Exact IEEE-like FP8 E4M3FN decode (bias 7, subnormals, matching synop_dtype::F8E4M3FN)
__device__ __forceinline__ float synop_f8e4m3fn_to_f32(unsigned char b) {
    unsigned int sign = (b >> 7) & 1U;
    unsigned int exp  = (b >> 3) & 0xFU;
    unsigned int mant = b & 0x7U;
    float val;
    if (exp == 0U) {
        val = ldexpf((float)mant, -9);
    } else if (exp == 15U && mant == 7U) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + ((float)mant) * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

// Fast RNE FP8 E4M3FN encode for on-the-fly KV page compression
__device__ __forceinline__ unsigned char synop_f32_to_f8e4m3fn(float x) {
    unsigned char sign = (x < 0.0f) ? 0x80U : 0x00U;
    float ax = fabsf(x);
    if (ax >= 448.0f) return sign | 0x7EU;
    if (ax < 1.953125e-3f) return sign;
    int e;
    float m = frexpf(ax, &e); // ax = m * 2^e, m in [0.5, 1.0)
    int exp_unbiased = e - 1;
    int exp_biased = exp_unbiased + 7;
    if (exp_biased <= 0) {
        int sub = (int)rintf(ldexpf(ax, 9));
        if (sub > 7) return sign | 0x08U;
        return sign | (unsigned char)(sub & 7);
    }
    int mant = (int)rintf((m * 2.0f - 1.0f) * 8.0f);
    if (mant >= 8) {
        mant = 0;
        exp_biased += 1;
    }
    if (exp_biased >= 15 && mant >= 7) return sign | 0x7EU;
    return sign | (unsigned char)((exp_biased << 3) | (mant & 7));
}

// 1. Paged KV Scatter (F32)
__global__ void synop_paged_kv_scatter_f32(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    const int* __restrict__ slot_mapping,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    unsigned long long num_tokens,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long max_slots
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = h_kv * head_dim;
    if (idx >= num_tokens * stride) return;
    unsigned long long tok = idx / stride;
    unsigned long long rem = idx % stride;
    int slot = slot_mapping[tok];
    if (slot < 0 || (unsigned long long)slot >= max_slots) return;
    unsigned long long dst = (unsigned long long)slot * stride + rem;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
}

// 2. Paged KV Scatter with On-The-Fly Quantization (quant_mode: 1 = INT8, 2 = FP8_E4M3FN)
__global__ void synop_paged_kv_scatter_quant(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    const int* __restrict__ slot_mapping,
    unsigned char* __restrict__ k_cache,
    unsigned char* __restrict__ v_cache,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    unsigned long long num_tokens,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long max_slots,
    unsigned long long quant_mode
) {
    unsigned long long th = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (th >= num_tokens * h_kv) return;
    unsigned long long tok = th / h_kv;
    unsigned long long hi  = th % h_kv;
    int slot = slot_mapping[tok];
    if (slot < 0 || (unsigned long long)slot >= max_slots) return;

    unsigned long long src_off = th * head_dim;
    unsigned long long sc_idx  = (unsigned long long)slot * h_kv + hi;
    unsigned long long dst_off = sc_idx * head_dim;

    float amax_k = 0.0f, amax_v = 0.0f;
    for (unsigned long long d = 0; d < head_dim; ++d) {
        amax_k = fmaxf(amax_k, fabsf(k_new[src_off + d]));
        amax_v = fmaxf(amax_v, fabsf(v_new[src_off + d]));
    }
    float max_code = (quant_mode == 1ULL) ? 127.0f : 448.0f;
    float sc_k = fmaxf(amax_k / max_code, 1e-8f);
    float sc_v = fmaxf(amax_v / max_code, 1e-8f);
    k_scales[sc_idx] = sc_k;
    v_scales[sc_idx] = sc_v;
    float inv_k = 1.0f / sc_k;
    float inv_v = 1.0f / sc_v;

    for (unsigned long long d = 0; d < head_dim; ++d) {
        float kv = k_new[src_off + d] * inv_k;
        float vv = v_new[src_off + d] * inv_v;
        if (quant_mode == 1ULL) {
            int qk = (int)rintf(fminf(fmaxf(kv, -127.0f), 127.0f));
            int qv = (int)rintf(fminf(fmaxf(vv, -127.0f), 127.0f));
            k_cache[dst_off + d] = (unsigned char)((signed char)qk);
            v_cache[dst_off + d] = (unsigned char)((signed char)qv);
        } else {
            k_cache[dst_off + d] = synop_f32_to_f8e4m3fn(kv);
            v_cache[dst_off + d] = synop_f32_to_f8e4m3fn(vv);
        }
    }
}

// 3. PagedAttention + FlashDecoding Split-K Stage 1 (supports F32=0 / INT8=1 / FP8_E4M3FN=2 KV)
__global__ void synop_paged_attn_splitk_stage1(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_cache_raw,
    const unsigned char* __restrict__ v_cache_raw,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    float* __restrict__ partial_o,
    float* __restrict__ partial_lse,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long max_blocks,
    unsigned long long num_splits,
    unsigned long long kv_mode,
    unsigned long long sliding_window,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b * h_q * num_splits;
    if (tid >= total) return;

    unsigned long long sp = tid % num_splits;
    unsigned long long bh = tid / num_splits;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    const float* k_f32 = (const float*)k_cache_raw;
    const float* v_f32 = (const float*)v_cache_raw;

    int clen_i = context_lens[bi];
    unsigned long long ctx_len = (clen_i > 0) ? (unsigned long long)clen_i : 0ULL;
    unsigned long long po_base = tid * head_dim;
    if (ctx_len == 0ULL) {
        for (unsigned long long d = 0; d < head_dim; ++d) partial_o[po_base + d] = 0.0f;
        partial_lse[tid] = -1.0e38f;
        return;
    }

    unsigned long long win_start = (sliding_window > 0ULL && ctx_len > sliding_window) ? (ctx_len - sliding_window) : 0ULL;
    unsigned long long active_len = ctx_len - win_start;
    unsigned long long chunk = (active_len + num_splits - 1ULL) / num_splits;
    unsigned long long t_start = win_start + sp * chunk;
    unsigned long long t_end   = t_start + chunk;
    if (t_end > ctx_len) t_end = ctx_len;
    if (t_start >= t_end) {
        for (unsigned long long d = 0; d < head_dim; ++d) partial_o[po_base + d] = 0.0f;
        partial_lse[tid] = -1.0e38f;
        return;
    }

    float q_reg[256];
    unsigned long long q_off = bh * head_dim;
    for (unsigned long long d = 0; d < head_dim; ++d) q_reg[d] = q[q_off + d];

    float acc[256];
    for (unsigned long long d = 0; d < head_dim; ++d) acc[d] = 0.0f;
    float m_val = -1.0e38f;
    float l_val = 0.0f;

    for (unsigned long long pos = t_start; pos < t_end; ++pos) {
        unsigned long long l_blk = pos / block_size;
        unsigned long long b_off = pos % block_size;
        unsigned long long p_blk = (unsigned long long)block_tables[bi * max_blocks + l_blk];
        unsigned long long sc_idx = (p_blk * block_size + b_off) * h_kv + kv_hi;
        unsigned long long kv_base = sc_idx * head_dim;

        float dot = 0.0f;
        if (kv_mode == 0ULL) {
            for (unsigned long long d = 0; d < head_dim; ++d) {
                dot = fmaf(q_reg[d], k_f32[kv_base + d], dot);
            }
        } else if (kv_mode == 1ULL) {
            float sc = k_scales[sc_idx];
            for (unsigned long long d = 0; d < head_dim; ++d) {
                float kv = ((float)((signed char)k_cache_raw[kv_base + d])) * sc;
                dot = fmaf(q_reg[d], kv, dot);
            }
        } else {
            float sc = k_scales[sc_idx];
            for (unsigned long long d = 0; d < head_dim; ++d) {
                float kv = synop_f8e4m3fn_to_f32(k_cache_raw[kv_base + d]) * sc;
                dot = fmaf(q_reg[d], kv, dot);
            }
        }

        float score = dot * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_val = l_val * alpha + p;

        if (kv_mode == 0ULL) {
            for (unsigned long long d = 0; d < head_dim; ++d) {
                acc[d] = fmaf(p, v_f32[kv_base + d], acc[d] * alpha);
            }
        } else if (kv_mode == 1ULL) {
            float sc = v_scales[sc_idx];
            for (unsigned long long d = 0; d < head_dim; ++d) {
                float vv = ((float)((signed char)v_cache_raw[kv_base + d])) * sc;
                acc[d] = fmaf(p, vv, acc[d] * alpha);
            }
        } else {
            float sc = v_scales[sc_idx];
            for (unsigned long long d = 0; d < head_dim; ++d) {
                float vv = synop_f8e4m3fn_to_f32(v_cache_raw[kv_base + d]) * sc;
                acc[d] = fmaf(p, vv, acc[d] * alpha);
            }
        }
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (unsigned long long d = 0; d < head_dim; ++d) partial_o[po_base + d] = acc[d] * inv_l;
    partial_lse[tid] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
}

// 4. FlashDecoding Split-K Stage 2 Exact LSE Reduction
__global__ void synop_paged_attn_splitk_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    unsigned long long bh_total,
    unsigned long long num_splits,
    unsigned long long head_dim
) {
    unsigned long long bh = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= bh_total) return;

    float max_lse = -1.0e38f;
    for (unsigned long long sp = 0; sp < num_splits; ++sp) {
        float l = partial_lse[bh * num_splits + sp];
        if (l > max_lse) max_lse = l;
    }
    unsigned long long o_base = bh * head_dim;
    if (max_lse <= -1.0e37f) {
        for (unsigned long long d = 0; d < head_dim; ++d) out[o_base + d] = 0.0f;
        lse_out[bh] = -1.0e38f;
        return;
    }

    float sum_w = 0.0f;
    for (unsigned long long d = 0; d < head_dim; ++d) out[o_base + d] = 0.0f;
    for (unsigned long long sp = 0; sp < num_splits; ++sp) {
        float l = partial_lse[bh * num_splits + sp];
        if (l <= -1.0e37f) continue;
        float w = expf(l - max_lse);
        sum_w += w;
        unsigned long long po_base = (bh * num_splits + sp) * head_dim;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            out[o_base + d] = fmaf(w, partial_o[po_base + d], out[o_base + d]);
        }
    }
    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    for (unsigned long long d = 0; d < head_dim; ++d) out[o_base + d] *= inv_w;
    lse_out[bh] = (sum_w > 0.0f) ? (max_lse + logf(sum_w)) : -1.0e38f;
}

// 5. Zero-Padding Ragged / Varlen FlashAttention (Continuous Batching & H-Net Dynamic Chunks)
__global__ void synop_flash_attn_varlen_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    unsigned long long batch,
    unsigned long long total_q,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long is_causal,
    unsigned long long sliding_window,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    unsigned long long th = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (th >= total_q * h_q) return;

    unsigned long long tok = th / h_q;
    unsigned long long hi  = th % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    // Binary search batch index from cu_seqlens_q[0..=batch]
    unsigned long long lo = 0ULL, hi_b = batch;
    while (lo + 1ULL < hi_b) {
        unsigned long long mid = (lo + hi_b) >> 1;
        if ((unsigned long long)cu_seqlens_q[mid] <= tok) lo = mid;
        else hi_b = mid;
    }
    unsigned long long bi = lo;
    unsigned long long q0 = (unsigned long long)cu_seqlens_q[bi];
    unsigned long long q_len = (unsigned long long)(cu_seqlens_q[bi + 1] - cu_seqlens_q[bi]);
    unsigned long long local_q = tok - q0;
    unsigned long long k_start = (unsigned long long)cu_seqlens_k[bi];
    unsigned long long k_len   = (unsigned long long)(cu_seqlens_k[bi + 1] - cu_seqlens_k[bi]);

    unsigned long long max_k = k_len;
    if (is_causal != 0ULL) {
        unsigned long long shift = (k_len > q_len) ? (k_len - q_len) : 0ULL;
        unsigned long long lim = local_q + shift + 1ULL;
        if (lim < max_k) max_k = lim;
    }
    unsigned long long min_k = (sliding_window > 0ULL && max_k > sliding_window) ? (max_k - sliding_window) : 0ULL;

    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    unsigned long long q_off = th * head_dim;
    float q_reg[256], acc[256];
    for (unsigned long long d = 0; d < head_dim; ++d) {
        q_reg[d] = q[q_off + d];
        acc[d] = 0.0f;
    }
    float m_val = -1.0e38f;
    float l_val = 0.0f;

    for (unsigned long long lk = min_k; lk < max_k; ++lk) {
        unsigned long long k_off = ((k_start + lk) * h_kv + kv_hi) * head_dim;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) dot = fmaf(q_reg[d], k[k_off + d], dot);
        float score = dot * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_val = l_val * alpha + p;
        for (unsigned long long d = 0; d < head_dim; ++d) acc[d] = fmaf(p, v[k_off + d], acc[d] * alpha);
        m_val = m_new;
    }
    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (unsigned long long d = 0; d < head_dim; ++d) out[q_off + d] = acc[d] * inv_l;
    lse_out[th] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
}

// 6. Cascade / Shared-Prefix Exact 2-Stage LSE Merge
__global__ void synop_cascade_merge_lse(
    const float* __restrict__ o1,
    const float* __restrict__ lse1,
    const float* __restrict__ o2,
    const float* __restrict__ lse2,
    float* __restrict__ o_out,
    float* __restrict__ lse_out,
    unsigned long long n,
    unsigned long long d
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float a = lse1[r];
    float b = lse2[r];
    unsigned long long base = r * d;
    if (a <= -1.0e37f && b <= -1.0e37f) {
        for (unsigned long long di = 0; di < d; ++di) o_out[base + di] = 0.0f;
        lse_out[r] = -1.0e38f;
        return;
    }
    float m = fmaxf(a, b);
    float wa = (a > -1.0e37f) ? expf(a - m) : 0.0f;
    float wb = (b > -1.0e37f) ? expf(b - m) : 0.0f;
    float denom = wa + wb;
    float fa = wa / denom;
    float fb = wb / denom;
    for (unsigned long long di = 0; di < d; ++di) {
        o_out[base + di] = fa * o1[base + di] + fb * o2[base + di];
    }
    lse_out[r] = m + logf(denom);
}

// 7. DeepSeek Absorbed MLA PagedAttention over compressed c_KV pages
__global__ void synop_absorbed_mla_paged_fwd(
    const float* __restrict__ q_absorbed,
    const float* __restrict__ c_kv_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    float* __restrict__ out_latent,
    float* __restrict__ lse_out,
    unsigned long long b,
    unsigned long long h,
    unsigned long long kv_lora_rank,
    unsigned long long block_size,
    unsigned long long max_blocks,
    unsigned long long scale_bits
) {
    unsigned long long bh = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= b * h) return;
    unsigned long long bi = bh / h;
    int clen_i = context_lens[bi];
    unsigned long long ctx_len = (clen_i > 0) ? (unsigned long long)clen_i : 0ULL;
    unsigned long long q_off = bh * kv_lora_rank;
    float scale = __uint_as_float((unsigned int)scale_bits);

    float q_reg[512], acc[512];
    for (unsigned long long d = 0; d < kv_lora_rank; ++d) {
        q_reg[d] = q_absorbed[q_off + d];
        acc[d] = 0.0f;
    }
    float m_val = -1.0e38f;
    float l_val = 0.0f;
    for (unsigned long long pos = 0; pos < ctx_len; ++pos) {
        unsigned long long l_blk = pos / block_size;
        unsigned long long b_off = pos % block_size;
        unsigned long long p_blk = (unsigned long long)block_tables[bi * max_blocks + l_blk];
        unsigned long long c_off = (p_blk * block_size + b_off) * kv_lora_rank;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < kv_lora_rank; ++d) dot = fmaf(q_reg[d], c_kv_cache[c_off + d], dot);
        float score = dot * scale;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_val = l_val * alpha + p;
        for (unsigned long long d = 0; d < kv_lora_rank; ++d) acc[d] = fmaf(p, c_kv_cache[c_off + d], acc[d] * alpha);
        m_val = m_new;
    }
    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (unsigned long long d = 0; d < kv_lora_rank; ++d) out_latent[q_off + d] = acc[d] * inv_l;
    lse_out[bh] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
}

} // extern "C"
"#;

fn compile_srv_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        SERVING_ATTN_CUDA_SRC.as_bytes(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_paged_kv_scatter(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_cache: &mut DenseTensor,
    v_cache: &mut DenseTensor,
    k_scales: Option<&mut DenseTensor>,
    v_scales: Option<&mut DenseTensor>,
    mode: KvCacheStorageMode,
) -> ComputeResult<()> {
    let nd = k_new.dims();
    let (num_tokens, h_kv, head_dim) = (nd[0], nd[1], nd[2]);
    let cd = k_cache.dims();
    let max_slots = cd[0] * cd[1];
    match mode {
        KvCacheStorageMode::F32 => {
            let kern = compile_srv_fn(ctx, "synop_paged_kv_scatter_f32")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                k_new.buffer(),
                v_new.buffer(),
                slot_mapping.buffer(),
                k_cache.buffer(),
                v_cache.buffer(),
            ];
            let scalars = [num_tokens as u64, h_kv as u64, head_dim as u64, max_slots as u64];
            let total = num_tokens * h_kv * head_dim;
            let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars);
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
        }
        KvCacheStorageMode::Int8PerToken | KvCacheStorageMode::Fp8E4M3PerToken => {
            let ks = k_scales.ok_or(ComputeError::InvalidArgument(
                "quantized paged_kv_scatter requires k_scales tensor",
            ))?;
            let vs = v_scales.ok_or(ComputeError::InvalidArgument(
                "quantized paged_kv_scatter requires v_scales tensor",
            ))?;
            let qmode = if mode == KvCacheStorageMode::Int8PerToken { 1u64 } else { 2u64 };
            let kern = compile_srv_fn(ctx, "synop_paged_kv_scatter_quant")?;
            let bufs: [&dyn DeviceBuffer; 7] = [
                k_new.buffer(),
                v_new.buffer(),
                slot_mapping.buffer(),
                k_cache.buffer(),
                v_cache.buffer(),
                ks.buffer(),
                vs.buffer(),
            ];
            let scalars = [num_tokens as u64, h_kv as u64, head_dim as u64, max_slots as u64, qmode];
            let total = num_tokens * h_kv;
            let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(128) as u32, 128), &bufs, &scalars);
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_paged_attn_splitk(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    k_scales: Option<&DenseTensor>,
    v_scales: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let cd = k_cache.dims();
    let (block_size, h_kv) = (cd[1], cd[2]);
    let max_blocks = block_tables.dims()[1];
    let num_splits = params.num_splits.max(1);
    let kv_mode_u64 = match params.kv_mode {
        KvCacheStorageMode::F32 => 0u64,
        KvCacheStorageMode::Int8PerToken => 1u64,
        KvCacheStorageMode::Fp8E4M3PerToken => 2u64,
    };

    let part_o = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, num_splits as i64, head_dim as i64],
        synop_dtype::ScalarDType::F32,
    )?;
    let part_lse = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, num_splits as i64],
        synop_dtype::ScalarDType::F32,
    )?;

    let ks_buf: &dyn DeviceBuffer = k_scales.map_or(q.buffer(), |t| t.buffer());
    let vs_buf: &dyn DeviceBuffer = v_scales.map_or(q.buffer(), |t| t.buffer());
    let k1 = compile_srv_fn(ctx, "synop_paged_attn_splitk_stage1")?;
    let b1: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k_cache.buffer(),
        v_cache.buffer(),
        ks_buf,
        vs_buf,
        block_tables.buffer(),
        context_lens.buffer(),
        part_o.buffer(),
        part_lse.buffer(),
    ];
    let s1 = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        head_dim as u64,
        block_size as u64,
        max_blocks as u64,
        num_splits as u64,
        kv_mode_u64,
        params.sliding_window.unwrap_or(0) as u64,
        params.scale.to_bits() as u64,
        params.logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let total1 = b * h_q * num_splits;
    let a1 = KernelArgs::new(LaunchGrid::new_1d(total1.div_ceil(128) as u32, 128), &b1, &s1);
    ctx.device().launch(ctx.stream().as_ref(), k1.as_ref(), &a1, &ctx.exec_ctx())?;

    let k2 = compile_srv_fn(ctx, "synop_paged_attn_splitk_reduce")?;
    let b2: [&dyn DeviceBuffer; 4] = [part_o.buffer(), part_lse.buffer(), out.buffer(), lse_out.buffer()];
    let s2 = [(b * h_q) as u64, num_splits as u64, head_dim as u64];
    let a2 = KernelArgs::new(LaunchGrid::new_1d((b * h_q).div_ceil(128) as u32, 128), &b2, &s2);
    ctx.device().launch(ctx.stream().as_ref(), k2.as_ref(), &a2, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_attn_varlen(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    cu_seqlens_q: &DenseTensor,
    cu_seqlens_k: &DenseTensor,
    params: &VarlenFlashAttnParams,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (total_q, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k.dims()[1];
    let batch = cu_seqlens_q.dims()[0] - 1;
    let kern = compile_srv_fn(ctx, "synop_flash_attn_varlen_fwd")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        cu_seqlens_q.buffer(),
        cu_seqlens_k.buffer(),
        out.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [
        batch as u64,
        total_q as u64,
        h_q as u64,
        h_kv as u64,
        head_dim as u64,
        if params.is_causal { 1u64 } else { 0u64 },
        params.sliding_window.unwrap_or(0) as u64,
        params.scale.to_bits() as u64,
        params.logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let total = total_q * h_q;
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_cascade_merge_lse(
    ctx: &ComputeContext,
    o1: &DenseTensor,
    lse1: &DenseTensor,
    o2: &DenseTensor,
    lse2: &DenseTensor,
    o_out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = lse1.numel();
    let d = o1.numel() / n.max(1);
    let kern = compile_srv_fn(ctx, "synop_cascade_merge_lse")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        o1.buffer(),
        lse1.buffer(),
        o2.buffer(),
        lse2.buffer(),
        o_out.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [n as u64, d as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_absorbed_mla_paged(
    ctx: &ComputeContext,
    q_absorbed: &DenseTensor,
    c_kv_cache: &DenseTensor,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    scale: f32,
    out_latent: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_absorbed.dims();
    let (b, h, r) = (qd[0], qd[1], qd[2]);
    let block_size = c_kv_cache.dims()[1];
    let max_blocks = block_tables.dims()[1];
    let kern = compile_srv_fn(ctx, "synop_absorbed_mla_paged_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        q_absorbed.buffer(),
        c_kv_cache.buffer(),
        block_tables.buffer(),
        context_lens.buffer(),
        out_latent.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [
        b as u64,
        h as u64,
        r as u64,
        block_size as u64,
        max_blocks as u64,
        scale.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d((b * h).div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
