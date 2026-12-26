//! Layer 1 Device-Resident Frontier & DLM CUDA NVRTC Kernels (`synop-compute::dlm_and_device_ops`)
//!
//! Eliminates host CPU readbacks (`to_f32_vec`) across L1.5 / L3 / L5 hot paths and provides
//! first-class GPU kernels for Discrete Diffusion Language Models (`LLaDA`, `TiDAR`, `DiffusionGemma`)
//! and unified frontier blocks:
//! - [`partial_rope_fwd`] (`synop_partial_rope_fwd`)
//! - [`engram_context_gate_fwd`] (`synop_engram_context_gate_fwd`)
//! - [`multi_branch_init_fwd`] / [`multi_branch_reduce_fwd`] / [`gated_residual_mix_fwd`] / [`attn_res_depth_mix_fwd`]
//! - [`block_diffusion_attn_fwd`] (`synop_block_diffusion_attn_fwd` — Causal / Bidirectional / SWA / BlockDiffusion / TiDAR Hybrid + GQA + Softcap)
//! - [`dlm_token_confidence_fwd`] (`synop_dlm_token_confidence_fwd` — GPU argmax + max-prob confidence + top2 margin + entropy)
//! - [`magisparse_fragment_attn_fwd`] (`synop_magisparse_fragment_attn_fwd` — Eq. 27 fragmented Shared-KV GPU kernel)
//! - [`avg_pool_keys_fwd`], [`concat_last_dim_2d_fwd`], [`row_sigmoid_scale_fwd`]

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::serving_attn::i32_tensor_from_slice;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Attention mask mode tag shared across L1 CUDA `synop_block_diffusion_attn_fwd` and L3 `AttentionMaskMode`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockDiffMaskTag {
    Causal = 0,
    Bidirectional = 1,
    SlidingWindow = 2,
    /// Block-causal across blocks of `param0 = block_size`, bidirectional inside each block
    /// (`DiffusionGemma` / `BD3-LM` / `DFlash`).
    BlockDiffusion = 3,
    /// `TiDAR` hybrid mask: causal over `[0..param0)` (`prefix_len`), bidirectional inside each
    /// suffix block of size `param1` (`block_len`) with full causal visibility to the clean prefix!
    HybridPrefixBidirectional = 4,
}

const DLM_AND_DEVICE_CUDA_SRC: &str = r#"
extern "C" {

// 1. Partial RoPE on first `d_r` dims of `[outer, S, D]` (works for both `[B, S, D]` and `[B, H, S, D]`).
__global__ void synop_partial_rope_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long s_len,
    unsigned long long d_dim,
    unsigned long long d_r,
    float theta
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * s_len * d_dim;
    if (idx >= total) return;
    unsigned long long d = idx % d_dim;
    unsigned long long tmp = idx / d_dim;
    unsigned long long t = tmp % s_len;
    unsigned long long half = d_r >> 1;
    if (d >= (half << 1)) {
        out[idx] = x[idx];
        return;
    }
    unsigned long long p = d >> 1;
    unsigned long long base = idx - d;
    float exp_arg = (float)(2ULL * p) / (float)(2ULL * half);
    float freq = 1.0f / powf(theta, exp_arg);
    float ang = (float)t * freq;
    float ca = cosf(ang);
    float sa = sinf(ang);
    float x0 = x[base + 2ULL * p];
    float x1 = x[base + 2ULL * p + 1ULL];
    if ((d & 1ULL) == 0ULL) {
        out[idx] = x0 * ca - x1 * sa;
    } else {
        out[idx] = x0 * sa + x1 * ca;
    }
}

// 2. Engram Context-Aware Gate: alpha_t = sigmoid(<h_norm[t], k_norm[t]> / sqrt(D)), out = hidden + alpha * v_proj.
__global__ void synop_engram_context_gate_fwd(
    const float* __restrict__ hidden,
    const float* __restrict__ h_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v_proj,
    float* __restrict__ out,
    float* __restrict__ gates_out,
    unsigned long long n_tok,
    unsigned long long d_dim
) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    unsigned long long off = t * d_dim;
    float dot = 0.0f;
    for (unsigned long long d = 0; d < d_dim; ++d) {
        dot += h_norm[off + d] * k_norm[off + d];
    }
    float alpha = 1.0f / (1.0f + expf(-(dot * rsqrtf((float)d_dim))));
    gates_out[t] = alpha;
    for (unsigned long long d = 0; d < d_dim; ++d) {
        out[off + d] = hidden[off + d] + alpha * v_proj[off + d];
    }
}

// 3. Multi-branch broadcast init: x[N, D] -> streams[N, n_branches, D].
__global__ void synop_multi_branch_init_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n_tok,
    unsigned long long n_branches,
    unsigned long long d_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_tok * n_branches * d_dim;
    if (idx >= total) return;
    unsigned long long d = idx % d_dim;
    unsigned long long t = idx / (n_branches * d_dim);
    out[idx] = x[t * d_dim + d];
}

// 4. Multi-branch weighted reduction: streams[N, n_branches, D], weights[n_branches] -> out[N, D].
__global__ void synop_multi_branch_reduce_fwd(
    const float* __restrict__ streams,
    const float* __restrict__ weights,
    float* __restrict__ out,
    unsigned long long n_tok,
    unsigned long long n_branches,
    unsigned long long d_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_tok * d_dim;
    if (idx >= total) return;
    unsigned long long d = idx % d_dim;
    unsigned long long t = idx / d_dim;
    float acc = 0.0f;
    for (unsigned long long b = 0; b < n_branches; ++b) {
        acc += weights[b] * streams[(t * n_branches + b) * d_dim + d];
    }
    out[idx] = acc;
}

// 5. Qwen4 GatedResidual dynamic per-token sigmoid multi-branch mix.
__global__ void synop_gated_residual_mix_fwd(
    const float* __restrict__ streams,
    const float* __restrict__ sublayer,
    const float* __restrict__ gate_logits,
    const float* __restrict__ base_h,
    float* __restrict__ out,
    unsigned long long n_tok,
    unsigned long long n_branches,
    unsigned long long d_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_tok * n_branches * d_dim;
    if (idx >= total) return;
    unsigned long long d = idx % d_dim;
    unsigned long long tmp = idx / d_dim;
    unsigned long long b_out = tmp % n_branches;
    unsigned long long t = tmp / n_branches;
    float g = 1.0f / (1.0f + expf(-gate_logits[t * n_branches + b_out]));
    float acc = g * sublayer[t * d_dim + d];
    for (unsigned long long b_in = 0; b_in < n_branches; ++b_in) {
        acc += base_h[b_out * n_branches + b_in] * streams[(t * n_branches + b_in) * d_dim + d];
    }
    out[idx] = acc;
}

// 6. Kimi K3 AttentionResidual depth softmax mix over M stacked candidates [M, N, D] with query w[D].
__global__ void synop_attn_res_depth_mix_fwd(
    const float* __restrict__ cands,
    const float* __restrict__ query_w,
    float* __restrict__ out,
    unsigned long long m_cands,
    unsigned long long n_tok,
    unsigned long long d_dim,
    float eps
) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    float inv_sqrt_d = rsqrtf((float)d_dim);
    float scores[64];
    unsigned long long m_eff = m_cands < 64ULL ? m_cands : 64ULL;
    float mx = -1.0e38f;
    for (unsigned long long m = 0; m < m_eff; ++m) {
        unsigned long long off = (m * n_tok + t) * d_dim;
        float sq = 0.0f;
        for (unsigned long long d = 0; d < d_dim; ++d) {
            float v = cands[off + d];
            sq += v * v;
        }
        float rstd = rsqrtf(sq / (float)d_dim + eps);
        float dot = 0.0f;
        for (unsigned long long d = 0; d < d_dim; ++d) {
            dot += query_w[d] * (cands[off + d] * rstd);
        }
        scores[m] = dot * inv_sqrt_d;
        if (scores[m] > mx) mx = scores[m];
    }
    float sum_e = 0.0f;
    for (unsigned long long m = 0; m < m_eff; ++m) {
        scores[m] = expf(scores[m] - mx);
        sum_e += scores[m];
    }
    unsigned long long out_off = t * d_dim;
    for (unsigned long long d = 0; d < d_dim; ++d) {
        float acc = 0.0f;
        for (unsigned long long m = 0; m < m_eff; ++m) {
            acc += (scores[m] / sum_e) * cands[(m * n_tok + t) * d_dim + d];
        }
        out[out_off + d] = acc;
    }
}

// 7. Unified Block-Diffusion / Hybrid Prefix-Causal+Block-Bidirectional / Causal / Bidirectional / SWA GQA Kernel
//    q[B, H_q, S_q, D_k], k[B, H_kv, S_k, D_k], v[B, H_kv, S_k, D_v] -> out[B, H_q, S_q, D_v], lse[B, H_q, S_q]
__global__ void synop_block_diffusion_attn_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long b_sz,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_k,
    unsigned long long d_k,
    unsigned long long d_v,
    unsigned long long mask_tag,
    unsigned long long param0,
    unsigned long long param1,
    float softcap
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b_sz * h_q * s_q;
    if (row >= total) return;
    unsigned long long qi = row % s_q;
    unsigned long long tmp = row / s_q;
    unsigned long long hq = tmp % h_q;
    unsigned long long bi = tmp / h_q;
    unsigned long long hkv = hq / (h_q / h_kv);

    const float* q_ptr = q + (((bi * h_q + hq) * s_q) + qi) * d_k;
    float inv_sqrt_dk = rsqrtf((float)d_k);

    float m = -1.0e38f;
    float l = 0.0f;
    unsigned long long out_off = (((bi * h_q + hq) * s_q) + qi) * d_v;
    for (unsigned long long dv = 0; dv < d_v; ++dv) out[out_off + dv] = 0.0f;

    for (unsigned long long kj = 0; kj < s_k; ++kj) {
        bool visible = true;
        if (mask_tag == 0ULL) {
            visible = (kj <= qi);
        } else if (mask_tag == 1ULL) {
            visible = true;
        } else if (mask_tag == 2ULL) {
            unsigned long long win = param0 > 0ULL ? param0 : 1ULL;
            visible = (kj <= qi) && (qi < kj + win);
        } else if (mask_tag == 3ULL) {
            unsigned long long blk = param0 > 0ULL ? param0 : 1ULL;
            visible = (kj / blk) <= (qi / blk);
        } else if (mask_tag == 4ULL) {
            // TiDAR Hybrid: prefix [0..prefix_len) is causal; suffix >= prefix_len attends to
            // entire prefix + all tokens in same or earlier suffix block of size `block_len`!
            unsigned long long pref = param0;
            unsigned long long blk = param1 > 0ULL ? param1 : 1ULL;
            if (qi < pref) {
                visible = (kj <= qi);
            } else if (kj < pref) {
                visible = true;
            } else {
                visible = ((kj - pref) / blk) <= ((qi - pref) / blk);
            }
        }
        if (!visible) continue;

        const float* k_ptr = k + (((bi * h_kv + hkv) * s_k) + kj) * d_k;
        const float* v_ptr = v + (((bi * h_kv + hkv) * s_k) + kj) * d_v;
        float dot = 0.0f;
        for (unsigned long long dk = 0; dk < d_k; ++dk) dot += q_ptr[dk] * k_ptr[dk];
        float sc = dot * inv_sqrt_dk;
        if (softcap > 0.0f) {
            sc = softcap * tanhf(sc / softcap);
        }
        float new_m = sc > m ? sc : m;
        float alpha = (m > -1.0e37f) ? expf(m - new_m) : 0.0f;
        float p = expf(sc - new_m);
        l = l * alpha + p;
        for (unsigned long long dv = 0; dv < d_v; ++dv) {
            out[out_off + dv] = out[out_off + dv] * alpha + p * v_ptr[dv];
        }
        m = new_m;
    }
    float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (unsigned long long dv = 0; dv < d_v; ++dv) out[out_off + dv] *= inv_l;
    lse[row] = l > 0.0f ? (m + logf(l)) : -1.0e38f;
}

// 8. DLM GPU Token Prediction + Confidence + Top-2 Margin + Entropy Kernel (`logits[N, V]`).
__global__ void synop_dlm_token_confidence_fwd(
    const float* __restrict__ logits,
    int* __restrict__ pred_ids,
    float* __restrict__ conf_out,
    float* __restrict__ margin_out,
    float* __restrict__ entropy_out,
    unsigned long long n_pos,
    unsigned long long vocab,
    float inv_temp
) {
    unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pos) return;
    const float* row = logits + p * vocab;
    float mx1 = -1.0e38f;
    float mx2 = -1.0e38f;
    int best_id = 0;
    for (unsigned long long v = 0; v < vocab; ++v) {
        float x = row[v] * inv_temp;
        if (x > mx1) {
            mx2 = mx1;
            mx1 = x;
            best_id = (int)v;
        } else if (x > mx2) {
            mx2 = x;
        }
    }
    float sum_e = 0.0f;
    float sum_e_log = 0.0f;
    for (unsigned long long v = 0; v < vocab; ++v) {
        float diff = row[v] * inv_temp - mx1;
        float e = expf(diff);
        sum_e += e;
        sum_e_log += e * diff;
    }
    float inv_sum = 1.0f / fmaxf(sum_e, 1e-12f);
    float p1 = inv_sum;
    float p2 = expf(mx2 - mx1) * inv_sum;
    float ent = logf(fmaxf(sum_e, 1e-12f)) - sum_e_log * inv_sum;
    pred_ids[p] = best_id;
    conf_out[p] = p1;
    margin_out[p] = p1 - p2;
    entropy_out[p] = ent > 0.0f ? ent : 0.0f;
}

// 9. MagiSparse Eq. 27 Fragmented Shared-KV Rotary-Free-Value Causal Attention GPU Kernel.
//    frags[num_frags * 5]: (q_local_start, q_len, k_global_start, max_k_len, causal_offset)
__global__ void synop_magisparse_fragment_attn_fwd(
    const float* __restrict__ q_local,
    const float* __restrict__ kv_all,
    const int* __restrict__ frags,
    float* __restrict__ out,
    unsigned long long h_q,
    unsigned long long s_slot,
    unsigned long long valid_q,
    unsigned long long d_h,
    unsigned long long d_r,
    unsigned long long num_frags
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = h_q * valid_q;
    if (row >= total) return;
    unsigned long long qi = row % valid_q;
    unsigned long long h = row / valid_q;
    unsigned long long d_v = d_h - d_r;
    float inv_sqrt_d = rsqrtf((float)d_h);

    const float* q_ptr = q_local + (h * s_slot + qi) * d_h;
    unsigned long long o_off = (h * valid_q + qi) * d_v;
    for (unsigned long long d = 0; d < d_v; ++d) out[o_off + d] = 0.0f;

    float m = -1.0e38f;
    float l = 0.0f;
    for (unsigned long long fi = 0; fi < num_frags; ++fi) {
        int q_start = frags[fi * 5 + 0];
        int q_len = frags[fi * 5 + 1];
        if ((int)qi < q_start || (int)qi >= q_start + q_len) continue;
        int qi_rel = (int)qi - q_start;
        int k_gstart = frags[fi * 5 + 2];
        int max_k = frags[fi * 5 + 3];
        int c_off = frags[fi * 5 + 4];
        for (int kj_rel = 0; kj_rel < max_k; ++kj_rel) {
            if (qi_rel + c_off < kj_rel) continue;
            const float* k_ptr = kv_all + (unsigned long long)(k_gstart + kj_rel) * d_h;
            float dot = 0.0f;
            for (unsigned long long d = 0; d < d_h; ++d) dot += q_ptr[d] * k_ptr[d];
            float sc = dot * inv_sqrt_d;
            float new_m = sc > m ? sc : m;
            float alpha = (m > -1.0e37f) ? expf(m - new_m) : 0.0f;
            float p = expf(sc - new_m);
            l = l * alpha + p;
            for (unsigned long long d = 0; d < d_v; ++d) {
                out[o_off + d] = out[o_off + d] * alpha + p * k_ptr[d_r + d];
            }
            m = new_m;
        }
    }
    float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (unsigned long long d = 0; d < d_v; ++d) out[o_off + d] *= inv_l;
}

// 10. Window Average Pool for QSA index keys: k[B, S, D] -> out[B, ceil(S/W), D].
__global__ void synop_avg_pool_keys_fwd(
    const float* __restrict__ keys,
    float* __restrict__ out,
    unsigned long long b_sz,
    unsigned long long s_len,
    unsigned long long s_comp,
    unsigned long long d_dim,
    unsigned long long win
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b_sz * s_comp * d_dim;
    if (idx >= total) return;
    unsigned long long d = idx % d_dim;
    unsigned long long tmp = idx / d_dim;
    unsigned long long g = tmp % s_comp;
    unsigned long long bi = tmp / s_comp;
    unsigned long long start = g * win;
    unsigned long long end = start + win;
    if (end > s_len) end = s_len;
    float acc = 0.0f;
    for (unsigned long long t = start; t < end; ++t) {
        acc += keys[(bi * s_len + t) * d_dim + d];
    }
    out[idx] = acc / (float)(end - start);
}

// 11. 2D last-dim concat on GPU: a[N, Da], b[N, Db] -> out[N, Da + Db].
__global__ void synop_concat_last_dim_2d_fwd(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n_rows,
    unsigned long long da,
    unsigned long long db
) {
    unsigned long long d_tot = da + db;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * d_tot) return;
    unsigned long long col = idx % d_tot;
    unsigned long long row = idx / d_tot;
    out[idx] = (col < da) ? a[row * da + col] : b[row * db + (col - da)];
}

// 12. Row-wise sigmoid gate scaling on GPU: y[N, D] *= sigmoid(g_logits[N]).
__global__ void synop_row_sigmoid_scale_fwd(
    const float* __restrict__ x,
    const float* __restrict__ g_logits,
    float* __restrict__ out,
    unsigned long long n_rows,
    unsigned long long d_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * d_dim) return;
    unsigned long long row = idx / d_dim;
    float g = 1.0f / (1.0f + expf(-g_logits[row]));
    out[idx] = x[idx] * g;
}

}
"#;

/// Device-resident partial RoPE on the first `d_r` dimensions of `[B, S, D]` or `[B, H, S, D]`.
pub fn partial_rope_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    d_r: usize,
    theta: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if d_r < 2 {
        return Ok(x.clone());
    }
    let rank = x.rank();
    let dims = &x.dims()[..rank];
    let (outer, s_len, d_dim) = match rank {
        3 => (dims[0], dims[1], dims[2]),
        4 => (dims[0] * dims[1], dims[2], dims[3]),
        _ => {
            return Err(ComputeError::InvalidArgument(
                "partial_rope_fwd expects rank 3 or 4",
            ))
        }
    };
    let d_r_eff = (d_r.min(d_dim)) & !1;
    let shape_i64: Vec<i64> = dims.iter().map(|&u| u as i64).collect();

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &shape_i64, ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_partial_rope_fwd",
                "synop_partial_rope_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = outer * s_len * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            let scalars = [
                outer as u64,
                s_len as u64,
                d_dim as u64,
                d_r_eff as u64,
                theta.to_bits() as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let mut v = x.to_f32_vec(ctx)?;
            let half = d_r_eff / 2;
            for o in 0..outer {
                for t in 0..s_len {
                    let off = (o * s_len + t) * d_dim;
                    for p in 0..half {
                        let freq = 1.0f32 / theta.powf((2 * p) as f32 / (2 * half) as f32);
                        let (sa, ca) = ((t as f32) * freq).sin_cos();
                        let x0 = v[off + 2 * p];
                        let x1 = v[off + 2 * p + 1];
                        v[off + 2 * p] = x0 * ca - x1 * sa;
                        v[off + 2 * p + 1] = x0 * sa + x1 * ca;
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &shape_i64, &v)
        }
    }
}

/// Device-resident Engram Context-Aware Gate: returns `(updated_hidden[N, D], gates[N])`.
pub fn engram_context_gate_fwd(
    ctx: &ComputeContext,
    hidden_2d: &DenseTensor,
    h_norm: &DenseTensor,
    k_norm: &DenseTensor,
    v_proj: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, hidden_2d, h_norm, k_norm, v_proj);
    let (n_tok, d_dim) = (hidden_2d.dims()[0], hidden_2d.dims()[1]);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[n_tok as i64, d_dim as i64], ScalarDType::F32)?;
            let gates = DenseTensor::allocate(ctx, &[n_tok as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_engram_context_gate_fwd",
                "synop_engram_context_gate_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(n_tok.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 6] = [
                hidden_2d.buffer(),
                h_norm.buffer(),
                k_norm.buffer(),
                v_proj.buffer(),
                out.buffer(),
                gates.buffer(),
            ];
            let scalars = [n_tok as u64, d_dim as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok((out, gates))
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let hv = hidden_2d.to_f32_vec(ctx)?;
            let hn = h_norm.to_f32_vec(ctx)?;
            let kn = k_norm.to_f32_vec(ctx)?;
            let vv = v_proj.to_f32_vec(ctx)?;
            let inv_sqrt_d = 1.0f32 / (d_dim as f32).sqrt();
            let mut out = vec![0.0f32; n_tok * d_dim];
            let mut gates = vec![0.0f32; n_tok];
            for (t, gate_slot) in gates.iter_mut().enumerate() {
                let off = t * d_dim;
                let mut dot = 0.0f32;
                for d in 0..d_dim {
                    dot += hn[off + d] * kn[off + d];
                }
                let alpha = 1.0f32 / (1.0f32 + (-(dot * inv_sqrt_d)).exp());
                *gate_slot = alpha;
                for d in 0..d_dim {
                    out[off + d] = hv[off + d] + alpha * vv[off + d];
                }
            }
            Ok((
                DenseTensor::from_f32_slice(ctx, &[n_tok as i64, d_dim as i64], &out)?,
                DenseTensor::from_f32_slice(ctx, &[n_tok as i64], &gates)?,
            ))
        }
    }
}

/// Device-resident broadcast `x[N, D] -> [N, n_branches, D]`.
pub fn multi_branch_init_fwd(
    ctx: &ComputeContext,
    x_2d: &DenseTensor,
    n_branches: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x_2d);
    let (n_tok, d_dim) = (x_2d.dims()[0], x_2d.dims()[1]);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[n_tok as i64, n_branches as i64, d_dim as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_multi_branch_init_fwd",
                "synop_multi_branch_init_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = n_tok * n_branches * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 2] = [x_2d.buffer(), out.buffer()];
            let scalars = [n_tok as u64, n_branches as u64, d_dim as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let xv = x_2d.to_f32_vec(ctx)?;
            let mut out = vec![0.0f32; n_tok * n_branches * d_dim];
            for t in 0..n_tok {
                let src = &xv[t * d_dim..(t + 1) * d_dim];
                for b in 0..n_branches {
                    let dst = (t * n_branches + b) * d_dim;
                    out[dst..dst + d_dim].copy_from_slice(src);
                }
            }
            DenseTensor::from_f32_slice(
                ctx,
                &[n_tok as i64, n_branches as i64, d_dim as i64],
                &out,
            )
        }
    }
}

/// Device-resident weighted reduction `streams[N, n_branches, D], weights[n_branches] -> [N, D]`.
pub fn multi_branch_reduce_fwd(
    ctx: &ComputeContext,
    streams: &DenseTensor,
    weights: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, streams, weights);
    let (n_tok, n_branches, d_dim) = (streams.dims()[0], streams.dims()[1], streams.dims()[2]);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[n_tok as i64, d_dim as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_multi_branch_reduce_fwd",
                "synop_multi_branch_reduce_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = n_tok * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [streams.buffer(), weights.buffer(), out.buffer()];
            let scalars = [n_tok as u64, n_branches as u64, d_dim as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let sv = streams.to_f32_vec(ctx)?;
            let wv = weights.to_f32_vec(ctx)?;
            let mut out = vec![0.0f32; n_tok * d_dim];
            for t in 0..n_tok {
                for (b, &w) in wv[..n_branches].iter().enumerate() {
                    let src = (t * n_branches + b) * d_dim;
                    for d in 0..d_dim {
                        out[t * d_dim + d] += w * sv[src + d];
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[n_tok as i64, d_dim as i64], &out)
        }
    }
}

/// Device-resident Qwen4 GatedResidual multi-branch mixing.
pub fn gated_residual_mix_fwd(
    ctx: &ComputeContext,
    streams: &DenseTensor,
    sublayer_2d: &DenseTensor,
    gate_logits: &DenseTensor,
    base_h: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, streams, sublayer_2d, gate_logits, base_h);
    let (n_tok, n_branches, d_dim) = (streams.dims()[0], streams.dims()[1], streams.dims()[2]);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[n_tok as i64, n_branches as i64, d_dim as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_gated_residual_mix_fwd",
                "synop_gated_residual_mix_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = n_tok * n_branches * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 5] = [
                streams.buffer(),
                sublayer_2d.buffer(),
                gate_logits.buffer(),
                base_h.buffer(),
                out.buffer(),
            ];
            let scalars = [n_tok as u64, n_branches as u64, d_dim as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let sv = streams.to_f32_vec(ctx)?;
            let sub = sublayer_2d.to_f32_vec(ctx)?;
            let gl = gate_logits.to_f32_vec(ctx)?;
            let bh = base_h.to_f32_vec(ctx)?;
            let mut out = vec![0.0f32; n_tok * n_branches * d_dim];
            for t in 0..n_tok {
                for b_out in 0..n_branches {
                    let g = 1.0f32 / (1.0f32 + (-gl[t * n_branches + b_out]).exp());
                    let dst = (t * n_branches + b_out) * d_dim;
                    for d in 0..d_dim {
                        let mut acc = g * sub[t * d_dim + d];
                        for b_in in 0..n_branches {
                            acc += bh[b_out * n_branches + b_in]
                                * sv[(t * n_branches + b_in) * d_dim + d];
                        }
                        out[dst + d] = acc;
                    }
                }
            }
            DenseTensor::from_f32_slice(
                ctx,
                &[n_tok as i64, n_branches as i64, d_dim as i64],
                &out,
            )
        }
    }
}

/// Device-resident Kimi K3 AttentionResidual depth softmax mix over `cands[M, N, D]` + `query_w[D]`.
pub fn attn_res_depth_mix_fwd(
    ctx: &ComputeContext,
    cands: &DenseTensor,
    query_w: &DenseTensor,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, cands, query_w);
    let (m_cands, n_tok, d_dim) = (cands.dims()[0], cands.dims()[1], cands.dims()[2]);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[n_tok as i64, d_dim as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_attn_res_depth_mix_fwd",
                "synop_attn_res_depth_mix_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(n_tok.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [cands.buffer(), query_w.buffer(), out.buffer()];
            let scalars = [
                m_cands as u64,
                n_tok as u64,
                d_dim as u64,
                eps.to_bits() as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let cv = cands.to_f32_vec(ctx)?;
            let qw = query_w.to_f32_vec(ctx)?;
            let inv_sqrt_d = 1.0f32 / (d_dim as f32).sqrt();
            let mut out = vec![0.0f32; n_tok * d_dim];
            let mut sc = vec![0.0f32; m_cands];
            for t in 0..n_tok {
                let mut mx = f32::NEG_INFINITY;
                for (m, sc_slot) in sc.iter_mut().enumerate() {
                    let off = (m * n_tok + t) * d_dim;
                    let sq: f32 = cv[off..off + d_dim].iter().map(|x| x * x).sum();
                    let rstd = 1.0f32 / (sq / (d_dim as f32) + eps).sqrt();
                    let mut dot = 0.0f32;
                    for d in 0..d_dim {
                        dot += qw[d] * cv[off + d] * rstd;
                    }
                    let val = dot * inv_sqrt_d;
                    *sc_slot = val;
                    mx = mx.max(val);
                }
                let mut sum_e = 0.0f32;
                for s in &mut sc {
                    *s = (*s - mx).exp();
                    sum_e += *s;
                }
                for (m, &sc_val) in sc.iter().enumerate() {
                    let w = sc_val / sum_e;
                    let off = (m * n_tok + t) * d_dim;
                    for d in 0..d_dim {
                        out[t * d_dim + d] += w * cv[off + d];
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[n_tok as i64, d_dim as i64], &out)
        }
    }
}

/// Device-resident Unified Block-Diffusion / Hybrid TiDAR / SWA / Bidirectional / Causal GQA Attention:
/// `q[B, H_q, S_q, D_k]`, `k[B, H_kv, S_k, D_k]`, `v[B, H_kv, S_k, D_v]` -> `(out[B, H_q, S_q, D_v], lse[B, H_q, S_q])`.
#[allow(clippy::too_many_arguments)]
pub fn block_diffusion_attn_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    mask: BlockDiffMaskTag,
    param0: usize,
    param1: usize,
    softcap: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v);
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "block_diffusion_attn_fwd expects 4D [B, H, S, D] tensors",
        ));
    }
    let (b_sz, h_q, s_q, d_k) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (h_kv, s_k, d_v) = (k.dims()[1], k.dims()[2], v.dims()[3]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "block_diffusion_attn_fwd requires h_q divisible by h_kv",
        ));
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[b_sz as i64, h_q as i64, s_q as i64, d_v as i64],
                ScalarDType::F32,
            )?;
            let lse = DenseTensor::allocate(
                ctx,
                &[b_sz as i64, h_q as i64, s_q as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_block_diffusion_attn_fwd",
                "synop_block_diffusion_attn_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = b_sz * h_q * s_q;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 5] = [
                q.buffer(),
                k.buffer(),
                v.buffer(),
                out.buffer(),
                lse.buffer(),
            ];
            let scalars = [
                b_sz as u64,
                h_q as u64,
                h_kv as u64,
                s_q as u64,
                s_k as u64,
                d_k as u64,
                d_v as u64,
                mask as u64,
                param0 as u64,
                param1 as u64,
                softcap.to_bits() as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok((out, lse))
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let qv = q.to_f32_vec(ctx)?;
            let kv = k.to_f32_vec(ctx)?;
            let vv = v.to_f32_vec(ctx)?;
            let inv_sqrt_dk = 1.0f32 / (d_k as f32).sqrt();
            let group = h_q / h_kv;
            let mut out = vec![0.0f32; b_sz * h_q * s_q * d_v];
            let mut lse = vec![-1.0e38f32; b_sz * h_q * s_q];
            for bi in 0..b_sz {
                for hq in 0..h_q {
                    let hkv = hq / group;
                    for qi in 0..s_q {
                        let q_off = ((bi * h_q + hq) * s_q + qi) * d_k;
                        let o_off = ((bi * h_q + hq) * s_q + qi) * d_v;
                        let mut m = f32::NEG_INFINITY;
                        let mut l = 0.0f32;
                        for kj in 0..s_k {
                            let visible = match mask {
                                BlockDiffMaskTag::Causal => kj <= qi,
                                BlockDiffMaskTag::Bidirectional => true,
                                BlockDiffMaskTag::SlidingWindow => {
                                    let win = param0.max(1);
                                    kj <= qi && qi < kj + win
                                }
                                BlockDiffMaskTag::BlockDiffusion => {
                                    let blk = param0.max(1);
                                    (kj / blk) <= (qi / blk)
                                }
                                BlockDiffMaskTag::HybridPrefixBidirectional => {
                                    let pref = param0;
                                    let blk = param1.max(1);
                                    if qi < pref {
                                        kj <= qi
                                    } else if kj < pref {
                                        true
                                    } else {
                                        ((kj - pref) / blk) <= ((qi - pref) / blk)
                                    }
                                }
                            };
                            if !visible {
                                continue;
                            }
                            let k_off = ((bi * h_kv + hkv) * s_k + kj) * d_k;
                            let v_off = ((bi * h_kv + hkv) * s_k + kj) * d_v;
                            let mut dot = 0.0f32;
                            for d in 0..d_k {
                                dot += qv[q_off + d] * kv[k_off + d];
                            }
                            let mut sc = dot * inv_sqrt_dk;
                            if softcap > 0.0 {
                                sc = softcap * (sc / softcap).tanh();
                            }
                            let new_m = m.max(sc);
                            let alpha = if m.is_finite() { (m - new_m).exp() } else { 0.0 };
                            let p = (sc - new_m).exp();
                            l = l * alpha + p;
                            for d in 0..d_v {
                                out[o_off + d] = out[o_off + d] * alpha + p * vv[v_off + d];
                            }
                            m = new_m;
                        }
                        if l > 0.0 {
                            let inv_l = 1.0 / l;
                            for d in 0..d_v {
                                out[o_off + d] *= inv_l;
                            }
                            lse[(bi * h_q + hq) * s_q + qi] = m + l.ln();
                        }
                    }
                }
            }
            Ok((
                DenseTensor::from_f32_slice(
                    ctx,
                    &[b_sz as i64, h_q as i64, s_q as i64, d_v as i64],
                    &out,
                )?,
                DenseTensor::from_f32_slice(ctx, &[b_sz as i64, h_q as i64, s_q as i64], &lse)?,
            ))
        }
    }
}

/// Device-resident DLM prediction + confidence + top-2 margin + entropy over `logits[B, S, V]` (or `[N, V]`).
/// Returns `(pred_ids I32, conf F32, margin F32, entropy F32)`.
pub fn dlm_token_confidence_fwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    temperature: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, logits);
    let rank = logits.rank();
    if rank != 2 && rank != 3 {
        return Err(ComputeError::InvalidArgument(
            "dlm_token_confidence_fwd expects [N, V] or [B, S, V]",
        ));
    }
    let (n_pos, vocab, out_shape): (usize, usize, Vec<i64>) = if rank == 2 {
        (logits.dims()[0], logits.dims()[1], vec![logits.dims()[0] as i64])
    } else {
        (
            logits.dims()[0] * logits.dims()[1],
            logits.dims()[2],
            vec![logits.dims()[0] as i64, logits.dims()[1] as i64],
        )
    };
    let inv_temp = 1.0f32 / temperature.max(1e-4);

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let pred_ids = DenseTensor::allocate(ctx, &out_shape, ScalarDType::I32)?;
            let conf = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
            let margin = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
            let entropy = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_dlm_token_confidence_fwd",
                "synop_dlm_token_confidence_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(n_pos.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 5] = [
                logits.buffer(),
                pred_ids.buffer(),
                conf.buffer(),
                margin.buffer(),
                entropy.buffer(),
            ];
            let scalars = [n_pos as u64, vocab as u64, inv_temp.to_bits() as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok((pred_ids, conf, margin, entropy))
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let lv = logits.to_f32_vec(ctx)?;
            let mut pred = vec![0i32; n_pos];
            let mut conf = vec![0.0f32; n_pos];
            let mut margin = vec![0.0f32; n_pos];
            let mut ent = vec![0.0f32; n_pos];
            for p in 0..n_pos {
                let row = &lv[p * vocab..(p + 1) * vocab];
                let mut mx1 = f32::NEG_INFINITY;
                let mut mx2 = f32::NEG_INFINITY;
                let mut best = 0i32;
                for (vi, &x_raw) in row.iter().enumerate() {
                    let x = x_raw * inv_temp;
                    if x > mx1 {
                        mx2 = mx1;
                        mx1 = x;
                        best = vi as i32;
                    } else if x > mx2 {
                        mx2 = x;
                    }
                }
                let mut sum_e = 0.0f32;
                let mut sum_el = 0.0f32;
                for &x_raw in row {
                    let diff = x_raw * inv_temp - mx1;
                    let e = diff.exp();
                    sum_e += e;
                    sum_el += e * diff;
                }
                let inv_s = 1.0 / sum_e.max(1e-12);
                let p1 = inv_s;
                let p2 = (mx2 - mx1).exp() * inv_s;
                pred[p] = best;
                conf[p] = p1;
                margin[p] = p1 - p2;
                ent[p] = (sum_e.max(1e-12).ln() - sum_el * inv_s).max(0.0);
            }
            Ok((
                i32_tensor_from_slice(ctx, &out_shape, &pred)?,
                DenseTensor::from_f32_slice(ctx, &out_shape, &conf)?,
                DenseTensor::from_f32_slice(ctx, &out_shape, &margin)?,
                DenseTensor::from_f32_slice(ctx, &out_shape, &ent)?,
            ))
        }
    }
}

/// Device-resident MagiSparse Eq. 27 Fragmented Shared-KV Causal Attention:
/// `q_local[H_q, S_slot, d_h]`, `kv_all[S_all, d_h]`, `frag_table[num_frags * 5]` -> `out[H_q, valid_q, d_h - d_r]`.
#[allow(clippy::too_many_arguments)]
pub fn magisparse_fragment_attn_fwd(
    ctx: &ComputeContext,
    q_local: &DenseTensor,
    kv_all: &DenseTensor,
    frag_table_i32: &[i32],
    valid_q: usize,
    d_r: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q_local, kv_all);
    let (h_q, s_slot, d_h) = (q_local.dims()[0], q_local.dims()[1], q_local.dims()[2]);
    let d_v = d_h - d_r;
    let num_frags = frag_table_i32.len() / 5;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let frags_dev = if frag_table_i32.is_empty() {
                i32_tensor_from_slice(ctx, &[1], &[0])?
            } else {
                i32_tensor_from_slice(ctx, &[frag_table_i32.len() as i64], frag_table_i32)?
            };
            let out = DenseTensor::allocate(
                ctx,
                &[h_q as i64, valid_q as i64, d_v as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_magisparse_fragment_attn_fwd",
                "synop_magisparse_fragment_attn_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = h_q * valid_q;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 4] = [
                q_local.buffer(),
                kv_all.buffer(),
                frags_dev.buffer(),
                out.buffer(),
            ];
            let scalars = [
                h_q as u64,
                s_slot as u64,
                valid_q as u64,
                d_h as u64,
                d_r as u64,
                num_frags as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let qv = q_local.to_f32_vec(ctx)?;
            let kv = kv_all.to_f32_vec(ctx)?;
            let inv_sqrt_d = 1.0f32 / (d_h as f32).sqrt();
            let mut out = vec![0.0f32; h_q * valid_q * d_v];
            for h in 0..h_q {
                for qi in 0..valid_q {
                    let q_off = (h * s_slot + qi) * d_h;
                    let o_off = (h * valid_q + qi) * d_v;
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    for fi in 0..num_frags {
                        let qs = frag_table_i32[fi * 5] as usize;
                        let ql = frag_table_i32[fi * 5 + 1] as usize;
                        if qi < qs || qi >= qs + ql {
                            continue;
                        }
                        let qi_rel = (qi - qs) as isize;
                        let kg = frag_table_i32[fi * 5 + 2] as usize;
                        let mk = frag_table_i32[fi * 5 + 3] as usize;
                        let co = frag_table_i32[fi * 5 + 4] as isize;
                        for kj_rel in 0..mk {
                            if qi_rel + co < (kj_rel as isize) {
                                continue;
                            }
                            let k_off = (kg + kj_rel) * d_h;
                            let mut dot = 0.0f32;
                            for d in 0..d_h {
                                dot += qv[q_off + d] * kv[k_off + d];
                            }
                            let sc = dot * inv_sqrt_d;
                            let new_m = m.max(sc);
                            let alpha = if m.is_finite() { (m - new_m).exp() } else { 0.0 };
                            let p = (sc - new_m).exp();
                            l = l * alpha + p;
                            for d in 0..d_v {
                                out[o_off + d] = out[o_off + d] * alpha + p * kv[k_off + d_r + d];
                            }
                            m = new_m;
                        }
                    }
                    if l > 0.0 {
                        let inv_l = 1.0 / l;
                        for d in 0..d_v {
                            out[o_off + d] *= inv_l;
                        }
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[h_q as i64, valid_q as i64, d_v as i64], &out)
        }
    }
}

/// Device-resident window average pooling: `keys[B, S, D] -> [B, ceil(S/win), D]`.
pub fn avg_pool_keys_fwd(
    ctx: &ComputeContext,
    keys: &DenseTensor,
    win: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, keys);
    let (b_sz, s_len, d_dim) = (keys.dims()[0], keys.dims()[1], keys.dims()[2]);
    let s_comp = s_len.div_ceil(win.max(1));
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[b_sz as i64, s_comp as i64, d_dim as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_avg_pool_keys_fwd",
                "synop_avg_pool_keys_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = b_sz * s_comp * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 2] = [keys.buffer(), out.buffer()];
            let scalars = [
                b_sz as u64,
                s_len as u64,
                s_comp as u64,
                d_dim as u64,
                win.max(1) as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let data = keys.to_f32_vec(ctx)?;
            let mut out = vec![0.0f32; b_sz * s_comp * d_dim];
            for bi in 0..b_sz {
                for g in 0..s_comp {
                    let start = g * win;
                    let end = (start + win).min(s_len);
                    let inv = 1.0 / ((end - start) as f32);
                    let dst = (bi * s_comp + g) * d_dim;
                    for t in start..end {
                        let src = (bi * s_len + t) * d_dim;
                        for d in 0..d_dim {
                            out[dst + d] += data[src + d] * inv;
                        }
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[b_sz as i64, s_comp as i64, d_dim as i64], &out)
        }
    }
}

/// Device-resident 2D last-dim concat: `a[N, Da], b[N, Db] -> [N, Da + Db]`.
pub fn concat_last_dim_2d_fwd(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, a, b);
    let (n_rows, da, db) = (a.dims()[0], a.dims()[1], b.dims()[1]);
    let d_tot = da + db;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[n_rows as i64, d_tot as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_concat_last_dim_2d_fwd",
                "synop_concat_last_dim_2d_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = n_rows * d_tot;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            let scalars = [n_rows as u64, da as u64, db as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let av = a.to_f32_vec(ctx)?;
            let bv = b.to_f32_vec(ctx)?;
            let mut out = vec![0.0f32; n_rows * d_tot];
            for r in 0..n_rows {
                out[r * d_tot..r * d_tot + da].copy_from_slice(&av[r * da..(r + 1) * da]);
                out[r * d_tot + da..(r + 1) * d_tot].copy_from_slice(&bv[r * db..(r + 1) * db]);
            }
            DenseTensor::from_f32_slice(ctx, &[n_rows as i64, d_tot as i64], &out)
        }
    }
}

/// Device-resident row-wise sigmoid scaling: `out[r, d] = x[r, d] * sigmoid(g_logits[r])`.
pub fn row_sigmoid_scale_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    g_logits: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, g_logits);
    let (n_rows, d_dim) = (x.dims()[0], x.dims()[1]);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[n_rows as i64, d_dim as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_row_sigmoid_scale_fwd",
                "synop_row_sigmoid_scale_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                DLM_AND_DEVICE_CUDA_SRC.as_bytes(),
            )?;
            let total = n_rows * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), g_logits.buffer(), out.buffer()];
            let scalars = [n_rows as u64, d_dim as u64];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let xv = x.to_f32_vec(ctx)?;
            let gv = g_logits.to_f32_vec(ctx)?;
            let mut out = vec![0.0f32; n_rows * d_dim];
            for r in 0..n_rows {
                let g = 1.0f32 / (1.0f32 + (-gv[r]).exp());
                for d in 0..d_dim {
                    out[r * d_dim + d] = xv[r * d_dim + d] * g;
                }
            }
            DenseTensor::from_f32_slice(ctx, &[n_rows as i64, d_dim as i64], &out)
        }
    }
}
