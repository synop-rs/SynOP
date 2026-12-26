//! Frontier L1 Compute Operations (CPU + Fused CUDA NVRTC Kernels):
//! - Stage 1:
//!   - [`mhc_branch_mix_fwd`]: Fused multi-branch residual highway mixing (`[N, n_branches, D]`,
//!     used by Hyper-Connections, DeepSeek mHC-Sinkhorn, and KRAFTON Raon Helmert-Radial mHC).
//!   - [`engram_multihead_lookup_fwd`]: $O(1)$ deterministic multi-head N-gram conditional memory
//!     table lookup & aggregation (DeepSeek Engram / Qwen N-Gram Offload).
//! - Stage 2 (MoE):
//!   - [`moe_topk_permute_fwd`] & [`moe_unpermute_combine_fwd`]: GPU-resident sparse token
//!     permutation into expert-contiguous buckets and weighted unpermute-combine.
//! - Stage 3 (MSA2 / Sparse Attention):
//!   - [`msa2_softmax_pool_keys_fwd`]: 4× learnable-probe Softmax Pool index-key compression.
//!   - [`msa2_exp_free_block_score_topk`]: Exp-free raw-logit Max-Max multi-head block scoring
//!     with order-preserving packed `u32` (16-bit FP16 score + 16-bit block ID) Top-K selection.
//!   - [`msa2_shared_kv_sparse_attn_fwd`] & [`msa2_shared_kv_sparse_attn_bwd`]: Shared-KV MQA
//!     with Rotary-Free Value (`k=[R c^R; c^N]`, `v=c^N`), Q-outer/KV-inner block-sparse forward,
//!     and on-chip merged `dKVAccm` backward.
//!   - [`msa2_shared_lse_window_kl_loss`]: Unified cross-head shared-LSE (`L_bar`) window-level
//!     sparse KL distillation objective (`L_distill + L_head`).

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const FRONTIER_STAGE1_CUDA_SRC: &str = r#"
extern "C" __global__ void synop_mhc_branch_mix_fwd(
    const float* __restrict__ streams,     // [N, B, D]
    const float* __restrict__ sub_out,     // [N, D]
    const float* __restrict__ h_mat,       // [B, B]
    const float* __restrict__ beta_post,   // [B]
    float* __restrict__ out_streams,       // [N, B, D]
    unsigned long long n_tok,
    unsigned long long n_branches,
    unsigned long long d_model
) {
    unsigned long long total = n_tok * n_branches * d_model;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned long long d = idx % d_model;
    unsigned long long tmp = idx / d_model;
    unsigned long long b_out = tmp % n_branches;
    unsigned long long t = tmp / n_branches;

    float acc = beta_post[b_out] * sub_out[t * d_model + d];
    unsigned long long row_off = b_out * n_branches;
    unsigned long long tok_off = t * n_branches * d_model + d;
    for (unsigned long long b_in = 0; b_in < n_branches; ++b_in) {
        acc = fmaf(h_mat[row_off + b_in], streams[tok_off + b_in * d_model], acc);
    }
    out_streams[idx] = acc;
}

extern "C" __global__ void synop_engram_multihead_lookup_fwd(
    const float* __restrict__ table,       // [total_entries, d_mem]
    const int* __restrict__ indices,       // [T, K]
    float* __restrict__ out,               // [T, d_mem]
    unsigned long long n_tok,
    unsigned long long n_heads,
    unsigned long long total_entries,
    unsigned long long d_mem
) {
    unsigned long long total = n_tok * d_mem;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned long long t = idx / d_mem;
    unsigned long long d = idx % d_mem;
    float acc = 0.0f;
    unsigned long long idx_base = t * n_heads;
    for (unsigned long long h = 0; h < n_heads; ++h) {
        int raw_id = indices[idx_base + h];
        if (raw_id >= 0 && (unsigned long long)raw_id < total_entries) {
            acc += table[(unsigned long long)raw_id * d_mem + d];
        }
    }
    out[idx] = acc / (float)n_heads;
}

extern "C" __global__ void synop_moe_topk_permute_fwd(
    const float* __restrict__ x,          // [T, D]
    const int* __restrict__ src_tokens,   // [M]
    float* __restrict__ permuted_x,       // [M, D]
    unsigned long long m_slots,
    unsigned long long d_dim
) {
    unsigned long long total = m_slots * d_dim;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long slot = idx / d_dim;
    unsigned long long d = idx % d_dim;
    int tok = src_tokens[slot];
    permuted_x[idx] = (tok >= 0) ? x[(unsigned long long)tok * d_dim + d] : 0.0f;
}

extern "C" __global__ void synop_moe_unpermute_combine_fwd(
    const float* __restrict__ expert_out, // [M, D]
    const int* __restrict__ src_tokens,   // [M]
    const float* __restrict__ weights,    // [M]
    float* __restrict__ out,              // [T, D] (must be zero-initialized)
    unsigned long long m_slots,
    unsigned long long d_dim
) {
    unsigned long long total = m_slots * d_dim;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long slot = idx / d_dim;
    unsigned long long d = idx % d_dim;
    int tok = src_tokens[slot];
    if (tok >= 0) {
        float val = expert_out[idx] * weights[slot];
        atomicAdd(&out[(unsigned long long)tok * d_dim + d], val);
    }
}

// ============================================================================
// Stage 3: MiniMax Sparse Attention 2 (MSA2) Fused CUDA NVRTC Kernels
// ============================================================================

extern "C" __global__ void synop_msa2_softmax_pool_keys_fwd(
    const float* __restrict__ k_idx,      // [B, S, d_I]
    const float* __restrict__ probe_q,    // [d_I]
    float* __restrict__ k_comp,           // [B, S_c, d_I]
    unsigned long long b_sz,
    unsigned long long s_len,
    unsigned long long s_comp,
    unsigned long long d_idx,
    unsigned long long win_c
) {
    unsigned long long total_win = b_sz * s_comp;
    unsigned long long g_flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g_flat >= total_win) return;

    unsigned long long bi = g_flat / s_comp;
    unsigned long long g = g_flat % s_comp;
    unsigned long long start = g * win_c;
    unsigned long long end = start + win_c;
    if (end > s_len) end = s_len;
    unsigned long long len = end - start;
    float inv_sqrt_d = rsqrtf((float)d_idx);

    // Up to C=16 tokens per window in registers
    float scores[16];
    float max_s = -1.0e38f;
    for (unsigned long long j = 0; j < len && j < 16; ++j) {
        unsigned long long k_off = (bi * s_len + start + j) * d_idx;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < d_idx; ++d) {
            dot = fmaf(probe_q[d], k_idx[k_off + d], dot);
        }
        float sv = dot * inv_sqrt_d;
        scores[j] = sv;
        if (sv > max_s) max_s = sv;
    }
    float sum_e = 0.0f;
    for (unsigned long long j = 0; j < len && j < 16; ++j) {
        float w = expf(scores[j] - max_s);
        scores[j] = w;
        sum_e += w;
    }
    float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    unsigned long long out_off = (bi * s_comp + g) * d_idx;
    for (unsigned long long d = 0; d < d_idx; ++d) {
        float acc = 0.0f;
        for (unsigned long long j = 0; j < len && j < 16; ++j) {
            unsigned long long k_off = (bi * s_len + start + j) * d_idx;
            acc = fmaf(scores[j] * inv_sum, k_idx[k_off + d], acc);
        }
        k_comp[out_off + d] = acc;
    }
}

// Exp-Free Multi-Head Raw-Logit Max-Max Block Scoring (Eq. 5 & Eq. 8 — ZERO SFU exp() calls!)
extern "C" __global__ void synop_msa2_exp_free_block_score_fwd(
    const float* __restrict__ q_idx,      // [B, H_I, S_q, d_I]
    const float* __restrict__ k_comp,     // [B, S_c, d_I]
    float* __restrict__ block_scores,     // [B, S_q, num_blocks]
    unsigned long long b_sz,
    unsigned long long h_idx,
    unsigned long long s_q,
    unsigned long long s_comp,
    unsigned long long d_idx,
    unsigned long long num_blocks,
    unsigned long long wins_per_block,
    unsigned long long block_tokens
) {
    unsigned long long total = b_sz * s_q * num_blocks;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned long long blk = idx % num_blocks;
    unsigned long long tmp = idx / num_blocks;
    unsigned long long qi = tmp % s_q;
    unsigned long long bi = tmp / s_q;

    // Causal visibility check: block `blk` starts at token `blk * block_tokens`
    if (blk * block_tokens > qi) {
        block_scores[idx] = -1.0e38f;
        return;
    }

    unsigned long long w_start = blk * wins_per_block;
    unsigned long long w_end = w_start + wins_per_block;
    if (w_end > s_comp) w_end = s_comp;
    float inv_sqrt_d = rsqrtf((float)d_idx);

    float best = -1.0e38f;
    for (unsigned long long hi = 0; hi < h_idx; ++hi) {
        unsigned long long q_off = ((bi * h_idx + hi) * s_q + qi) * d_idx;
        for (unsigned long long w = w_start; w < w_end; ++w) {
            unsigned long long k_off = (bi * s_comp + w) * d_idx;
            float dot = 0.0f;
            for (unsigned long long d = 0; d < d_idx; ++d) {
                dot = fmaf(q_idx[q_off + d], k_comp[k_off + d], dot);
            }
            float sc = dot * inv_sqrt_d;
            if (sc > best) best = sc;
        }
    }
    block_scores[idx] = best;
}

// MSA2 Main Branch: Shared-KV MQA with Rotary-Free Value (Eq. 2 & 3, Q-outer / KV-inner!)
// Key uses full `c_j[0..d_h]`; Value uses rotary-free slice `c_j[d_R..d_h]` (`d_v = d_h - d_R`)!
extern "C" __global__ void synop_msa2_shared_kv_sparse_attn_fwd(
    const float* __restrict__ q,          // [B, H_q, S_q, d_h]
    const float* __restrict__ kv_shared,  // [B, S_k, d_h] (single shared KV head!)
    const int* __restrict__ topk_blocks,  // [B, S_q, K]
    float* __restrict__ out,              // [B, H_q, S_q, d_v]
    float* __restrict__ lse,              // [B, H_q, S_q]
    unsigned long long b_sz,
    unsigned long long h_q,
    unsigned long long s_q,
    unsigned long long s_k,
    unsigned long long d_h,
    unsigned long long d_r,
    unsigned long long d_v,
    unsigned long long k_sel,
    unsigned long long block_tokens
) {
    unsigned long long total_rows = b_sz * h_q * s_q;
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_rows) return;

    unsigned long long qi = row % s_q;
    unsigned long long tmp = row / s_q;
    unsigned long long hi = tmp % h_q;
    unsigned long long bi = tmp / h_q;
    float scale = rsqrtf((float)d_h);

    unsigned long long q_off = row * d_h;
    unsigned long long out_off = row * d_v;
    unsigned long long blk_base = (bi * s_q + qi) * k_sel;

    // Pass 1: find max score over all selected causally visible tokens
    float m_val = -1.0e38f;
    for (unsigned long long ki = 0; ki < k_sel; ++ki) {
        int b_id = topk_blocks[blk_base + ki];
        if (b_id < 0) continue;
        unsigned long long t_start = (unsigned long long)b_id * block_tokens;
        unsigned long long t_end = t_start + block_tokens;
        if (t_end > s_k) t_end = s_k;
        for (unsigned long long tj = t_start; tj < t_end; ++tj) {
            if (tj > qi) continue;
            unsigned long long kv_off = (bi * s_k + tj) * d_h;
            float dot = 0.0f;
            for (unsigned long long d = 0; d < d_h; ++d) {
                dot = fmaf(q[q_off + d], kv_shared[kv_off + d], dot);
            }
            float sc = dot * scale;
            if (sc > m_val) m_val = sc;
        }
    }

    // Pass 2: accumulate softmax weights & rotary-free Value `kv_shared[d_R .. d_h]`
    for (unsigned long long dv = 0; dv < d_v; ++dv) {
        out[out_off + dv] = 0.0f;
    }
    float l_val = 0.0f;
    for (unsigned long long ki = 0; ki < k_sel; ++ki) {
        int b_id = topk_blocks[blk_base + ki];
        if (b_id < 0) continue;
        unsigned long long t_start = (unsigned long long)b_id * block_tokens;
        unsigned long long t_end = t_start + block_tokens;
        if (t_end > s_k) t_end = s_k;
        for (unsigned long long tj = t_start; tj < t_end; ++tj) {
            if (tj > qi) continue;
            unsigned long long kv_off = (bi * s_k + tj) * d_h;
            float dot = 0.0f;
            for (unsigned long long d = 0; d < d_h; ++d) {
                dot = fmaf(q[q_off + d], kv_shared[kv_off + d], dot);
            }
            float p = expf(dot * scale - m_val);
            l_val += p;
            for (unsigned long long dv = 0; dv < d_v; ++dv) {
                out[out_off + dv] = fmaf(p, kv_shared[kv_off + d_r + dv], out[out_off + dv]);
            }
        }
    }
    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (unsigned long long dv = 0; dv < d_v; ++dv) {
        out[out_off + dv] *= inv_l;
    }
    lse[row] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
}

// MSA2 Main Branch Backward (Eq. 23 & 26): Q-outer / KV-inner with ON-CHIP MERGED `dKVAccm`!
// Combines key gradient `dK[0..d_h]` and rotary-free value gradient `dV[0..d_v]` into ONE `dKVAccm[0..d_h]`!
extern "C" __global__ void synop_msa2_shared_kv_sparse_attn_bwd(
    const float* __restrict__ q,          // [B, H_q, S_q, d_h]
    const float* __restrict__ kv_shared,  // [B, S_k, d_h]
    const float* __restrict__ out,        // [B, H_q, S_q, d_v]
    const float* __restrict__ lse,        // [B, H_q, S_q]
    const float* __restrict__ d_out,      // [B, H_q, S_q, d_v]
    const int* __restrict__ topk_blocks,  // [B, S_q, K]
    float* __restrict__ dq,               // [B, H_q, S_q, d_h]
    float* __restrict__ dkv_accm,         // [B, S_k, d_h] (zero-initialized, merged K+V atomic!)
    unsigned long long b_sz,
    unsigned long long h_q,
    unsigned long long s_q,
    unsigned long long s_k,
    unsigned long long d_h,
    unsigned long long d_r,
    unsigned long long d_v,
    unsigned long long k_sel,
    unsigned long long block_tokens
) {
    unsigned long long total_rows = b_sz * h_q * s_q;
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_rows) return;

    unsigned long long qi = row % s_q;
    unsigned long long tmp = row / s_q;
    unsigned long long bi = tmp / h_q;
    float scale = rsqrtf((float)d_h);

    unsigned long long q_off = row * d_h;
    unsigned long long o_off = row * d_v;
    unsigned long long blk_base = (bi * s_q + qi) * k_sel;
    float row_lse = lse[row];

    // delta = sum_dv out[dv] * d_out[dv]
    float delta = 0.0f;
    for (unsigned long long dv = 0; dv < d_v; ++dv) {
        delta = fmaf(out[o_off + dv], d_out[o_off + dv], delta);
    }
    for (unsigned long long d = 0; d < d_h; ++d) {
        dq[q_off + d] = 0.0f;
    }

    for (unsigned long long ki = 0; ki < k_sel; ++ki) {
        int b_id = topk_blocks[blk_base + ki];
        if (b_id < 0) continue;
        unsigned long long t_start = (unsigned long long)b_id * block_tokens;
        unsigned long long t_end = t_start + block_tokens;
        if (t_end > s_k) t_end = s_k;
        for (unsigned long long tj = t_start; tj < t_end; ++tj) {
            if (tj > qi) continue;
            unsigned long long kv_off = (bi * s_k + tj) * d_h;
            float dot = 0.0f;
            for (unsigned long long d = 0; d < d_h; ++d) {
                dot = fmaf(q[q_off + d], kv_shared[kv_off + d], dot);
            }
            float p = expf(dot * scale - row_lse);
            float dp = 0.0f;
            for (unsigned long long dv = 0; dv < d_v; ++dv) {
                dp = fmaf(d_out[o_off + dv], kv_shared[kv_off + d_r + dv], dp);
            }
            float ds = p * (dp - delta) * scale;
            // Accumulate dQ on chip & merge dK + dV into ONE single `dkv_accm` atomic!
            for (unsigned long long d = 0; d < d_h; ++d) {
                dq[q_off + d] = fmaf(ds, kv_shared[kv_off + d], dq[q_off + d]);
                float contrib = ds * q[q_off + d];
                if (d >= d_r) {
                    contrib = fmaf(p, d_out[o_off + (d - d_r)], contrib);
                }
                atomicAdd(&dkv_accm[kv_off + d], contrib);
            }
        }
    }
}
"#;

/// Fused multi-branch residual highway update:
/// `out[t, i, d] = sum_j H[i, j] * streams[t, j, d] + beta_post[i] * sub_out[t, d]`.
///
/// Works natively on CPU and CUDA GPU (zero host roundtrip).
pub fn mhc_branch_mix_fwd(
    ctx: &ComputeContext,
    streams: &DenseTensor,
    sub_out: &DenseTensor,
    h_mat: &DenseTensor,
    beta_post: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, streams, sub_out, h_mat, beta_post);
    if streams.rank() != 3 || sub_out.rank() != 2 || h_mat.rank() != 2 || beta_post.rank() != 1 {
        return Err(ComputeError::InvalidArgument(
            "mhc_branch_mix_fwd expects streams[N,B,D], sub_out[N,D], h_mat[B,B], beta_post[B]",
        ));
    }
    let n_tok = streams.dims()[0];
    let n_branches = streams.dims()[1];
    let d_model = streams.dims()[2];
    if sub_out.dims()[0] != n_tok
        || sub_out.dims()[1] != d_model
        || h_mat.dims()[0] != n_branches
        || h_mat.dims()[1] != n_branches
        || beta_post.dims()[0] != n_branches
    {
        return Err(ComputeError::InvalidArgument(
            "mhc_branch_mix_fwd dimension mismatch",
        ));
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[n_tok as i64, n_branches as i64, d_model as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_mhc_branch_mix_fwd",
                "synop_mhc_branch_mix_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total = n_tok * n_branches * d_model;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 5] = [
                streams.buffer(),
                sub_out.buffer(),
                h_mat.buffer(),
                beta_post.buffer(),
                out.buffer(),
            ];
            let scalars = [n_tok as u64, n_branches as u64, d_model as u64];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let s_v = streams.to_f32_vec(ctx)?;
            let so_v = sub_out.to_f32_vec(ctx)?;
            let h_v = h_mat.to_f32_vec(ctx)?;
            let bp_v = beta_post.to_f32_vec(ctx)?;
            let mut out_v = vec![0.0f32; n_tok * n_branches * d_model];
            for t in 0..n_tok {
                for b_out in 0..n_branches {
                    let dst_base = (t * n_branches + b_out) * d_model;
                    let bp = bp_v[b_out];
                    for d in 0..d_model {
                        let mut acc = bp * so_v[t * d_model + d];
                        for b_in in 0..n_branches {
                            acc += h_v[b_out * n_branches + b_in]
                                * s_v[(t * n_branches + b_in) * d_model + d];
                        }
                        out_v[dst_base + d] = acc;
                    }
                }
            }
            DenseTensor::from_f32_slice(
                ctx,
                &[n_tok as i64, n_branches as i64, d_model as i64],
                &out_v,
            )
        }
    }
}

/// $O(1)$ deterministic multi-head N-gram conditional memory lookup (`Engram` / offloaded N-gram):
/// `out[t, d] = (1 / K) * sum_{h=0..K} table[indices[t, h], d]`.
///
/// `indices` has dtype `I32` and shape `[T, K]`; `table` has dtype `F32` and shape `[total_entries, d_mem]`.
pub fn engram_multihead_lookup_fwd(
    ctx: &ComputeContext,
    table: &DenseTensor,
    indices: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, table, indices);
    if table.rank() != 2 || indices.rank() != 2 || indices.dtype() != ScalarDType::I32 {
        return Err(ComputeError::InvalidArgument(
            "engram_multihead_lookup_fwd expects table[E,D] (F32) and indices[T,K] (I32)",
        ));
    }
    let total_entries = table.dims()[0];
    let d_mem = table.dims()[1];
    let n_tok = indices.dims()[0];
    let n_heads = indices.dims()[1];
    if n_heads == 0 {
        return Err(ComputeError::InvalidArgument(
            "engram_multihead_lookup_fwd requires n_heads >= 1",
        ));
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[n_tok as i64, d_mem as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_engram_multihead_lookup_fwd",
                "synop_engram_multihead_lookup_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total = n_tok * d_mem;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [table.buffer(), indices.buffer(), out.buffer()];
            let scalars = [
                n_tok as u64,
                n_heads as u64,
                total_entries as u64,
                d_mem as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let t_v = table.to_f32_vec(ctx)?;
            let raw_idx = indices.to_raw_bytes(ctx)?;
            let mut idx_v = Vec::with_capacity(n_tok * n_heads);
            for chunk in raw_idx.chunks_exact(4) {
                idx_v.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let mut out_v = vec![0.0f32; n_tok * d_mem];
            let inv_h = 1.0f32 / n_heads as f32;
            for t in 0..n_tok {
                for h in 0..n_heads {
                    let id = idx_v[t * n_heads + h];
                    if id >= 0 && (id as usize) < total_entries {
                        let src = (id as usize) * d_mem;
                        let dst = t * d_mem;
                        for d in 0..d_mem {
                            out_v[dst + d] += t_v[src + d] * inv_h;
                        }
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[n_tok as i64, d_mem as i64], &out_v)
        }
    }
}

/// GPU/CPU sparse token permutation for Dropless / Capacity-Factor MoE:
/// `permuted_x[slot, d] = x[src_tokens[slot], d]`.
pub fn moe_topk_permute_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    src_tokens: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, src_tokens);
    if x.rank() != 2 || src_tokens.rank() != 1 || src_tokens.dtype() != ScalarDType::I32 {
        return Err(ComputeError::InvalidArgument(
            "moe_topk_permute_fwd expects x[T,D] (F32) and src_tokens[M] (I32)",
        ));
    }
    let m_slots = src_tokens.dims()[0];
    let d_dim = x.dims()[1];
    if m_slots == 0 {
        return DenseTensor::zeros_f32(ctx, &[0, d_dim as i64]);
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(ctx, &[m_slots as i64, d_dim as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_moe_topk_permute_fwd",
                "synop_moe_topk_permute_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total = m_slots * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), src_tokens.buffer(), out.buffer()];
            let scalars = [m_slots as u64, d_dim as u64];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let xv = x.to_f32_vec(ctx)?;
            let raw = src_tokens.to_raw_bytes(ctx)?;
            let toks: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut out = vec![0.0f32; m_slots * d_dim];
            for (s, &tok) in toks.iter().enumerate() {
                if tok >= 0 {
                    let src = (tok as usize) * d_dim;
                    out[s * d_dim..(s + 1) * d_dim].copy_from_slice(&xv[src..src + d_dim]);
                }
            }
            DenseTensor::from_f32_slice(ctx, &[m_slots as i64, d_dim as i64], &out)
        }
    }
}

/// GPU/CPU weighted unpermute-combine for MoE:
/// `out[src_tokens[slot], d] += weights[slot] * expert_out[slot, d]`.
pub fn moe_unpermute_combine_fwd(
    ctx: &ComputeContext,
    expert_out: &DenseTensor,
    src_tokens: &DenseTensor,
    weights: &DenseTensor,
    num_tokens: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, expert_out, src_tokens, weights);
    if expert_out.rank() != 2
        || src_tokens.rank() != 1
        || weights.rank() != 1
        || src_tokens.dtype() != ScalarDType::I32
    {
        return Err(ComputeError::InvalidArgument(
            "moe_unpermute_combine_fwd expects expert_out[M,D], src_tokens[M](I32), weights[M](F32)",
        ));
    }
    let m_slots = expert_out.dims()[0];
    let d_dim = expert_out.dims()[1];
    if m_slots == 0 {
        return DenseTensor::zeros_f32(ctx, &[num_tokens as i64, d_dim as i64]);
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::zeros_f32(ctx, &[num_tokens as i64, d_dim as i64])?;
            let kern = ctx.get_or_compile_source(
                "synop_moe_unpermute_combine_fwd",
                "synop_moe_unpermute_combine_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total = m_slots * d_dim;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 4] = [
                expert_out.buffer(),
                src_tokens.buffer(),
                weights.buffer(),
                out.buffer(),
            ];
            let scalars = [m_slots as u64, d_dim as u64];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let ev = expert_out.to_f32_vec(ctx)?;
            let wv = weights.to_f32_vec(ctx)?;
            let raw = src_tokens.to_raw_bytes(ctx)?;
            let toks: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut out = vec![0.0f32; num_tokens * d_dim];
            for s in 0..m_slots {
                let tok = toks[s];
                if tok >= 0 && (tok as usize) < num_tokens {
                    let dst = (tok as usize) * d_dim;
                    let src = s * d_dim;
                    let w = wv[s];
                    for d in 0..d_dim {
                        out[dst + d] += ev[src + d] * w;
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[num_tokens as i64, d_dim as i64], &out)
        }
    }
}

// ============================================================================
// Stage 3: MSA2 Host+CUDA Dispatch Functions
// ============================================================================

/// MSA2 Eq. 17: Learned-probe Softmax Pool compressing every `win_c` consecutive post-RoPE index
/// keys `k_idx[B, S, d_I]` into `k_comp[B, ceil(S / win_c), d_I]` (`4x` compression when `win_c = 4`).
pub fn msa2_softmax_pool_keys_fwd(
    ctx: &ComputeContext,
    k_idx: &DenseTensor,
    probe_q: &DenseTensor,
    win_c: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, k_idx, probe_q);
    if k_idx.rank() != 3 || probe_q.rank() != 1 || win_c == 0 || win_c > 16 {
        return Err(ComputeError::InvalidArgument(
            "msa2_softmax_pool_keys_fwd expects k_idx[B,S,d_I], probe_q[d_I], 1 <= win_c <= 16",
        ));
    }
    let (b_sz, s_len, d_idx) = (k_idx.dims()[0], k_idx.dims()[1], k_idx.dims()[2]);
    if probe_q.dims()[0] != d_idx {
        return Err(ComputeError::InvalidArgument(
            "msa2_softmax_pool_keys_fwd probe_q d_idx mismatch",
        ));
    }
    let s_comp = s_len.div_ceil(win_c);

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[b_sz as i64, s_comp as i64, d_idx as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_msa2_softmax_pool_keys_fwd",
                "synop_msa2_softmax_pool_keys_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total = b_sz * s_comp;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [k_idx.buffer(), probe_q.buffer(), out.buffer()];
            let scalars = [
                b_sz as u64,
                s_len as u64,
                s_comp as u64,
                d_idx as u64,
                win_c as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let kv = k_idx.to_f32_vec(ctx)?;
            let pq = probe_q.to_f32_vec(ctx)?;
            let inv_sqrt_d = 1.0f32 / (d_idx as f32).sqrt();
            let mut out = vec![0.0f32; b_sz * s_comp * d_idx];
            for bi in 0..b_sz {
                for g in 0..s_comp {
                    let start = g * win_c;
                    let end = (start + win_c).min(s_len);
                    let len = end - start;
                    let mut sc = vec![0.0f32; len];
                    let mut mx = f32::NEG_INFINITY;
                    for (j, sc_slot) in sc.iter_mut().enumerate() {
                        let off = (bi * s_len + start + j) * d_idx;
                        let mut dot = 0.0f32;
                        for d in 0..d_idx {
                            dot += pq[d] * kv[off + d];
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
                    let out_off = (bi * s_comp + g) * d_idx;
                    for (j, &sc_val) in sc.iter().enumerate() {
                        let w = sc_val / sum_e;
                        let off = (bi * s_len + start + j) * d_idx;
                        for d in 0..d_idx {
                            out[out_off + d] += w * kv[off + d];
                        }
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[b_sz as i64, s_comp as i64, d_idx as i64], &out)
        }
    }
}

/// Converts a finite `f32` score into an order-preserving 16-bit unsigned sortable code (MSA2 Sec 4.2.2)
/// so `(code << 16) | block_id` packs score + 16-bit block ID (up to 65,536 blocks = 1M tokens) into `u32`!
pub fn pack_msa2_score_block_u32(score: f32, block_id: u16) -> u32 {
    let f16_bits = synop_dtype::F16::from_f32_const(score).to_bits();
    let ordered_u16 = if (f16_bits & 0x8000) != 0 {
        !f16_bits
    } else {
        f16_bits ^ 0x8000
    };
    ((ordered_u16 as u32) << 16) | (block_id as u32)
}

/// Unpacks `(block_id)` from an order-preserving 32-bit MSA2 candidate key.
pub fn unpack_msa2_block_id(packed: u32) -> u16 {
    (packed & 0xFFFF) as u16
}

/// MSA2 Exp-Free Raw-Logit Max-Max Multi-Head Block Scoring (Eq. 5 & 8 — ZERO SFU `exp()`!)
/// + Order-Preserving `u32` Packed Top-K Selection (always forcing the local block containing query `i`!).
///
/// Returns `(block_scores[B, S_q, num_blocks], topk_blocks[B, S_q, top_k] I32)`.
pub fn msa2_exp_free_block_score_topk(
    ctx: &ComputeContext,
    q_idx: &DenseTensor,
    k_comp: &DenseTensor,
    block_tokens: usize,
    compress_ratio: usize,
    top_k: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q_idx, k_comp);
    if q_idx.rank() != 4 || k_comp.rank() != 3 || block_tokens == 0 || compress_ratio == 0 {
        return Err(ComputeError::InvalidArgument(
            "msa2_exp_free_block_score_topk expects q_idx[B,H_I,S_q,d_I], k_comp[B,S_c,d_I]",
        ));
    }
    let (b_sz, h_idx, s_q, d_idx) = (
        q_idx.dims()[0],
        q_idx.dims()[1],
        q_idx.dims()[2],
        q_idx.dims()[3],
    );
    let s_comp = k_comp.dims()[1];
    let wins_per_block = block_tokens.div_ceil(compress_ratio).max(1);
    let num_blocks = s_comp.div_ceil(wins_per_block).max(1);
    let k_eff = top_k.min(num_blocks);

    let scores_t = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let out = DenseTensor::allocate(
                ctx,
                &[b_sz as i64, s_q as i64, num_blocks as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                "synop_msa2_exp_free_block_score_fwd",
                "synop_msa2_exp_free_block_score_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total = b_sz * s_q * num_blocks;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 3] = [q_idx.buffer(), k_comp.buffer(), out.buffer()];
            let scalars = [
                b_sz as u64,
                h_idx as u64,
                s_q as u64,
                s_comp as u64,
                d_idx as u64,
                num_blocks as u64,
                wins_per_block as u64,
                block_tokens as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            out
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let qv = q_idx.to_f32_vec(ctx)?;
            let kv = k_comp.to_f32_vec(ctx)?;
            let inv_sqrt_d = 1.0f32 / (d_idx as f32).sqrt();
            let mut out = vec![-1.0e38f32; b_sz * s_q * num_blocks];
            for bi in 0..b_sz {
                for qi in 0..s_q {
                    for blk in 0..num_blocks {
                        if blk * block_tokens > qi {
                            continue;
                        }
                        let w_start = blk * wins_per_block;
                        let w_end = (w_start + wins_per_block).min(s_comp);
                        let mut best = -1.0e38f32;
                        for hi in 0..h_idx {
                            let q_off = ((bi * h_idx + hi) * s_q + qi) * d_idx;
                            for w in w_start..w_end {
                                let k_off = (bi * s_comp + w) * d_idx;
                                let mut dot = 0.0f32;
                                for d in 0..d_idx {
                                    dot += qv[q_off + d] * kv[k_off + d];
                                }
                                best = best.max(dot * inv_sqrt_d);
                            }
                        }
                        out[(bi * s_q + qi) * num_blocks + blk] = best;
                    }
                }
            }
            DenseTensor::from_f32_slice(ctx, &[b_sz as i64, s_q as i64, num_blocks as i64], &out)?
        }
    };

    // Order-preserving packed `u32` Top-K selection per `(bi, qi)` (local block ALWAYS forced!).
    let scores_v = scores_t.to_f32_vec(ctx)?;
    let mut topk_ids = vec![-1i32; b_sz * s_q * k_eff];
    for bi in 0..b_sz {
        for qi in 0..s_q {
            let local_blk = (qi / block_tokens).min(num_blocks - 1);
            let row_off = (bi * s_q + qi) * num_blocks;
            let mut keys = Vec::with_capacity(num_blocks);
            for blk in 0..num_blocks {
                if blk == local_blk || blk * block_tokens > qi {
                    continue;
                }
                keys.push(pack_msa2_score_block_u32(scores_v[row_off + blk], blk as u16));
            }
            keys.sort_unstable_by(|a, b| b.cmp(a));
            let dst = (bi * s_q + qi) * k_eff;
            topk_ids[dst] = local_blk as i32;
            for (slot, &packed) in keys.iter().take(k_eff.saturating_sub(1)).enumerate() {
                topk_ids[dst + 1 + slot] = unpack_msa2_block_id(packed) as i32;
            }
        }
    }
    let topk_t = crate::serving_attn::i32_tensor_from_slice(
        ctx,
        &[b_sz as i64, s_q as i64, k_eff as i64],
        &topk_ids,
    )?;
    Ok((scores_t, topk_t))
}

/// MSA2 Main Branch Forward (Eq. 2–3): Shared-KV MQA with Rotary-Free Value (`d_v = d_h - d_r`).
/// - `q`: `[B, H_q, S_q, d_h]`
/// - `kv_shared`: `[B, S_k, d_h]` (single shared KV vector `c_j = [R_j c_j^R; c_j^N]`)
/// - `topk_blocks`: `[B, S_q, K]` (`I32`)
///
/// Returns `(out[B, H_q, S_q, d_v], lse[B, H_q, S_q])`.
pub fn msa2_shared_kv_sparse_attn_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    kv_shared: &DenseTensor,
    topk_blocks: &DenseTensor,
    d_r: usize,
    block_tokens: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, kv_shared, topk_blocks);
    if q.rank() != 4 || kv_shared.rank() != 3 || topk_blocks.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "msa2_shared_kv_sparse_attn_fwd expects q[B,Hq,Sq,dh], kv[B,Sk,dh], topk[B,Sq,K]",
        ));
    }
    let (b_sz, h_q, s_q, d_h) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let s_k = kv_shared.dims()[1];
    let k_sel = topk_blocks.dims()[2];
    if d_r >= d_h || kv_shared.dims()[2] != d_h {
        return Err(ComputeError::InvalidArgument(
            "msa2_shared_kv_sparse_attn_fwd requires d_r < d_h and matching kv head_dim",
        ));
    }
    let d_v = d_h - d_r;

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
                "synop_msa2_shared_kv_sparse_attn_fwd",
                "synop_msa2_shared_kv_sparse_attn_fwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total_rows = b_sz * h_q * s_q;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(total_rows.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 5] = [
                q.buffer(),
                kv_shared.buffer(),
                topk_blocks.buffer(),
                out.buffer(),
                lse.buffer(),
            ];
            let scalars = [
                b_sz as u64,
                h_q as u64,
                s_q as u64,
                s_k as u64,
                d_h as u64,
                d_r as u64,
                d_v as u64,
                k_sel as u64,
                block_tokens as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok((out, lse))
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let qv = q.to_f32_vec(ctx)?;
            let kvv = kv_shared.to_f32_vec(ctx)?;
            let raw_b = topk_blocks.to_raw_bytes(ctx)?;
            let blks: Vec<i32> = raw_b
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let scale = 1.0f32 / (d_h as f32).sqrt();
            let mut out = vec![0.0f32; b_sz * h_q * s_q * d_v];
            let mut lse = vec![-1.0e38f32; b_sz * h_q * s_q];
            for bi in 0..b_sz {
                for hi in 0..h_q {
                    for qi in 0..s_q {
                        let row = (bi * h_q + hi) * s_q + qi;
                        let q_off = row * d_h;
                        let o_off = row * d_v;
                        let blk_base = (bi * s_q + qi) * k_sel;
                        let mut m_val = -1.0e38f32;
                        for ki in 0..k_sel {
                            let bid = blks[blk_base + ki];
                            if bid < 0 {
                                continue;
                            }
                            let ts = (bid as usize) * block_tokens;
                            let te = (ts + block_tokens).min(s_k);
                            for tj in ts..te {
                                if tj > qi {
                                    continue;
                                }
                                let kv_off = (bi * s_k + tj) * d_h;
                                let mut dot = 0.0f32;
                                for d in 0..d_h {
                                    dot += qv[q_off + d] * kvv[kv_off + d];
                                }
                                m_val = m_val.max(dot * scale);
                            }
                        }
                        let mut l_val = 0.0f32;
                        for ki in 0..k_sel {
                            let bid = blks[blk_base + ki];
                            if bid < 0 {
                                continue;
                            }
                            let ts = (bid as usize) * block_tokens;
                            let te = (ts + block_tokens).min(s_k);
                            for tj in ts..te {
                                if tj > qi {
                                    continue;
                                }
                                let kv_off = (bi * s_k + tj) * d_h;
                                let mut dot = 0.0f32;
                                for d in 0..d_h {
                                    dot += qv[q_off + d] * kvv[kv_off + d];
                                }
                                let p = (dot * scale - m_val).exp();
                                l_val += p;
                                for dv in 0..d_v {
                                    out[o_off + dv] += p * kvv[kv_off + d_r + dv];
                                }
                            }
                        }
                        if l_val > 0.0 {
                            let inv = 1.0 / l_val;
                            for dv in 0..d_v {
                                out[o_off + dv] *= inv;
                            }
                            lse[row] = m_val + l_val.ln();
                        }
                    }
                }
            }
            let out_t = DenseTensor::from_f32_slice(
                ctx,
                &[b_sz as i64, h_q as i64, s_q as i64, d_v as i64],
                &out,
            )?;
            let lse_t =
                DenseTensor::from_f32_slice(ctx, &[b_sz as i64, h_q as i64, s_q as i64], &lse)?;
            Ok((out_t, lse_t))
        }
    }
}

/// MSA2 Main Branch Backward (Eq. 23 & 26): Q-outer / KV-inner with ON-CHIP MERGED `dKVAccm`!
/// Returns `(dq[B, H_q, S_q, d_h], dkv_accm[B, S_k, d_h])`.
#[allow(clippy::too_many_arguments)]
pub fn msa2_shared_kv_sparse_attn_bwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    kv_shared: &DenseTensor,
    out: &DenseTensor,
    lse: &DenseTensor,
    d_out: &DenseTensor,
    topk_blocks: &DenseTensor,
    d_r: usize,
    block_tokens: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, kv_shared, out, lse, d_out, topk_blocks);
    let (b_sz, h_q, s_q, d_h) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let s_k = kv_shared.dims()[1];
    let k_sel = topk_blocks.dims()[2];
    let d_v = d_h - d_r;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let dq = DenseTensor::allocate(
                ctx,
                &[b_sz as i64, h_q as i64, s_q as i64, d_h as i64],
                ScalarDType::F32,
            )?;
            let dkv_accm = DenseTensor::zeros_f32(ctx, &[b_sz as i64, s_k as i64, d_h as i64])?;
            let kern = ctx.get_or_compile_source(
                "synop_msa2_shared_kv_sparse_attn_bwd",
                "synop_msa2_shared_kv_sparse_attn_bwd",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FRONTIER_STAGE1_CUDA_SRC.as_bytes(),
            )?;
            let total_rows = b_sz * h_q * s_q;
            let block = 128u32;
            let grid = LaunchGrid::new_1d(total_rows.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 8] = [
                q.buffer(),
                kv_shared.buffer(),
                out.buffer(),
                lse.buffer(),
                d_out.buffer(),
                topk_blocks.buffer(),
                dq.buffer(),
                dkv_accm.buffer(),
            ];
            let scalars = [
                b_sz as u64,
                h_q as u64,
                s_q as u64,
                s_k as u64,
                d_h as u64,
                d_r as u64,
                d_v as u64,
                k_sel as u64,
                block_tokens as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok((dq, dkv_accm))
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let qv = q.to_f32_vec(ctx)?;
            let kvv = kv_shared.to_f32_vec(ctx)?;
            let ov = out.to_f32_vec(ctx)?;
            let lsev = lse.to_f32_vec(ctx)?;
            let dov = d_out.to_f32_vec(ctx)?;
            let raw_b = topk_blocks.to_raw_bytes(ctx)?;
            let blks: Vec<i32> = raw_b
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let scale = 1.0f32 / (d_h as f32).sqrt();
            let mut dq = vec![0.0f32; b_sz * h_q * s_q * d_h];
            let mut dkv = vec![0.0f32; b_sz * s_k * d_h];

            for bi in 0..b_sz {
                for hi in 0..h_q {
                    for qi in 0..s_q {
                        let row = (bi * h_q + hi) * s_q + qi;
                        let q_off = row * d_h;
                        let o_off = row * d_v;
                        let blk_base = (bi * s_q + qi) * k_sel;
                        let row_lse = lsev[row];
                        let mut delta = 0.0f32;
                        for dv in 0..d_v {
                            delta += ov[o_off + dv] * dov[o_off + dv];
                        }
                        for ki in 0..k_sel {
                            let bid = blks[blk_base + ki];
                            if bid < 0 {
                                continue;
                            }
                            let ts = (bid as usize) * block_tokens;
                            let te = (ts + block_tokens).min(s_k);
                            for tj in ts..te {
                                if tj > qi {
                                    continue;
                                }
                                let kv_off = (bi * s_k + tj) * d_h;
                                let mut dot = 0.0f32;
                                for d in 0..d_h {
                                    dot += qv[q_off + d] * kvv[kv_off + d];
                                }
                                let p = (dot * scale - row_lse).exp();
                                let mut dp = 0.0f32;
                                for dv in 0..d_v {
                                    dp += dov[o_off + dv] * kvv[kv_off + d_r + dv];
                                }
                                let ds = p * (dp - delta) * scale;
                                for d in 0..d_h {
                                    dq[q_off + d] += ds * kvv[kv_off + d];
                                    dkv[kv_off + d] += ds * qv[q_off + d];
                                    if d >= d_r {
                                        dkv[kv_off + d] += p * dov[o_off + (d - d_r)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let dq_t = DenseTensor::from_f32_slice(
                ctx,
                &[b_sz as i64, h_q as i64, s_q as i64, d_h as i64],
                &dq,
            )?;
            let dkv_t =
                DenseTensor::from_f32_slice(ctx, &[b_sz as i64, s_k as i64, d_h as i64], &dkv)?;
            Ok((dq_t, dkv_t))
        }
    }
}

/// MSA2 Eq. 9–12 & 18: Unified Shared-LSE Window-Level Sparse KL Loss (`L_distill + L_head`).
///
/// Excludes the local block containing query `i` to prevent causal leakage inside compressed windows,
/// computes group-averaged Main Branch teacher probabilities `P_{h,g} = sum_{j in W_g} p_{h,j}`
/// (detached), and aligns compressed Index Branch logits `s_bar_{h,g}` using a SINGLE cross-head
/// shared log-normalizer `L_bar = log((1/H_I) * sum_r exp(L_r))`.
#[allow(clippy::too_many_arguments)]
pub fn msa2_shared_lse_window_kl_loss(
    ctx: &ComputeContext,
    q_main: &DenseTensor,
    kv_shared: &DenseTensor,
    q_idx: &DenseTensor,
    k_comp: &DenseTensor,
    topk_blocks: &DenseTensor,
    block_tokens: usize,
    compress_ratio: usize,
) -> ComputeResult<(f32, f32)> {
    ensure_contiguous!(ctx, q_main, kv_shared, q_idx, k_comp, topk_blocks);
    let (b_sz, h_q, s_q, d_h) = (
        q_main.dims()[0],
        q_main.dims()[1],
        q_main.dims()[2],
        q_main.dims()[3],
    );
    let h_idx = q_idx.dims()[1];
    let d_idx = q_idx.dims()[3];
    let s_k = kv_shared.dims()[1];
    let s_comp = k_comp.dims()[1];
    let k_sel = topk_blocks.dims()[2];
    if h_idx == 0 || h_q % h_idx != 0 {
        return Err(ComputeError::InvalidArgument(
            "msa2_shared_lse_window_kl_loss requires h_q divisible by h_idx",
        ));
    }
    let grp = h_q / h_idx;
    let wins_per_block = block_tokens.div_ceil(compress_ratio).max(1);

    let qm = q_main.to_f32_vec(ctx)?;
    let kv = kv_shared.to_f32_vec(ctx)?;
    let qi_v = q_idx.to_f32_vec(ctx)?;
    let kc = k_comp.to_f32_vec(ctx)?;
    let raw_b = topk_blocks.to_raw_bytes(ctx)?;
    let blks: Vec<i32> = raw_b
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let scale_m = 1.0f32 / (d_h as f32).sqrt();
    let scale_i = 1.0f32 / (d_idx as f32).sqrt();

    let mut total_kl = 0.0f64;
    let mut total_l_head = 0.0f64;
    let mut active_queries = 0usize;

    for bi in 0..b_sz {
        for qi in 0..s_q {
            let local_blk = qi / block_tokens;
            let blk_base = (bi * s_q + qi) * k_sel;
            // Collect non-local selected blocks (excluding local block prevents future-token leakage!).
            let mut valid_blocks = Vec::new();
            for ki in 0..k_sel {
                let bid = blks[blk_base + ki];
                if bid >= 0 && (bid as usize) != local_blk && (bid as usize) * block_tokens <= qi {
                    valid_blocks.push(bid as usize);
                }
            }
            if valid_blocks.is_empty() {
                continue;
            }
            active_queries += 1;

            // Enumerate compressed windows W_g inside non-local selected blocks.
            let mut win_ids = Vec::new();
            for &blk in &valid_blocks {
                let ws = blk * wins_per_block;
                let we = (ws + wins_per_block).min(s_comp);
                for w in ws..we {
                    win_ids.push(w);
                }
            }
            if win_ids.is_empty() {
                continue;
            }
            let n_win = win_ids.len();

            // 1. Main Branch teacher window probabilities `P_{h, g}` (pooled AFTER softmax!)
            let mut teacher_p = vec![vec![0.0f64; n_win]; h_idx];
            for (hi, teacher_row) in teacher_p.iter_mut().enumerate() {
                for l in 0..grp {
                    let h_main = hi * grp + l;
                    let q_off = ((bi * h_q + h_main) * s_q + qi) * d_h;
                    // Gather all causally visible tokens in `win_ids`
                    let mut tok_scores = Vec::new();
                    let mut tok_win = Vec::new();
                    let mut max_s = f64::NEG_INFINITY;
                    for (wi_pos, &w) in win_ids.iter().enumerate() {
                        let ts = w * compress_ratio;
                        let te = (ts + compress_ratio).min(s_k).min(qi + 1);
                        for tj in ts..te {
                            let kv_off = (bi * s_k + tj) * d_h;
                            let mut dot = 0.0f64;
                            for d in 0..d_h {
                                dot += qm[q_off + d] as f64 * kv[kv_off + d] as f64;
                            }
                            let sv = dot * scale_m as f64;
                            max_s = max_s.max(sv);
                            tok_scores.push(sv);
                            tok_win.push(wi_pos);
                        }
                    }
                    let sum_e: f64 = tok_scores.iter().map(|&s| (s - max_s).exp()).sum();
                    if sum_e > 0.0 {
                        for (&sv, &wi_pos) in tok_scores.iter().zip(tok_win.iter()) {
                            teacher_row[wi_pos] += ((sv - max_s).exp() / sum_e) / grp as f64;
                        }
                    }
                }
            }

            // 2. Index Branch compressed logits `s_bar_{h, g}` & per-head normalizers `L_h`
            let mut s_bar = vec![vec![0.0f64; n_win]; h_idx];
            let mut l_heads = vec![0.0f64; h_idx];
            for hi in 0..h_idx {
                let q_off = ((bi * h_idx + hi) * s_q + qi) * d_idx;
                let mut max_s = f64::NEG_INFINITY;
                for (wi_pos, &w) in win_ids.iter().enumerate() {
                    let k_off = (bi * s_comp + w) * d_idx;
                    let mut dot = 0.0f64;
                    for d in 0..d_idx {
                        dot += qi_v[q_off + d] as f64 * kc[k_off + d] as f64;
                    }
                    let sv = dot * scale_i as f64;
                    s_bar[hi][wi_pos] = sv;
                    max_s = max_s.max(sv);
                }
                let sum_e: f64 = s_bar[hi].iter().map(|&s| (s - max_s).exp()).sum();
                l_heads[hi] = max_s + sum_e.ln();
            }

            // 3. Shared cross-head log-normalizer `L_bar = log((1/H_I) * sum_r exp(L_r))` (Eq. 12!)
            let max_lh = l_heads.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean_exp_l =
                l_heads.iter().map(|&l| (l - max_lh).exp()).sum::<f64>() / h_idx as f64;
            let l_bar = max_lh + mean_exp_l.ln();

            // `L_head = D_KL(u || pi) = (1/H_I) sum_h (L_bar - L_h)` (vanishes iff L_1 == ... == L_{H_I}!)
            let l_head: f64 = l_heads.iter().map(|&lh| l_bar - lh).sum::<f64>() / h_idx as f64;
            total_l_head += l_head;

            // `L_KL = (1/H_I) sum_h sum_g P_{h,g} * (log P_{h,g} - (s_bar_{h,g} - L_bar))`
            let mut q_kl = 0.0f64;
            for hi in 0..h_idx {
                for wi_pos in 0..n_win {
                    let p = teacher_p[hi][wi_pos];
                    if p > 1e-12 {
                        let log_p_tilde = s_bar[hi][wi_pos] - l_bar;
                        q_kl += p * (p.ln() - log_p_tilde);
                    }
                }
            }
            total_kl += q_kl / h_idx as f64;
        }
    }

    let denom = active_queries.max(1) as f64;
    Ok(((total_kl / denom) as f32, (total_l_head / denom) as f32))
}
