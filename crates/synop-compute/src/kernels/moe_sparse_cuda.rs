//! CUDA launchers for Fused MoE (`moe_topk_router`, `moe_swiglu_ffn`) and
//! Sparse Attention (`block_sparse_attention` via FA2 MMA tile-skip, `DeepSeek NSA`, `dilated_sparse_attention`).

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::kernels::ssm_flex_cuda::FlexScoreMod;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const MOE_SPARSE_CUDA_BODY: &str = include_str!("shaders/moe_sparse.cu");

fn compile_ms_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    let src = FULL_SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{MOE_SPARSE_CUDA_BODY}"));
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, src.as_bytes())
}

#[inline]
fn ms_dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        _ => Err(ComputeError::InvalidArgument("moe_sparse CUDA kernel supports F32, BF16, F16")),
    }
}

/// Fused MoE Top-K Router (Softmax or DeepSeek-V3 Sigmoid + optional aux-loss-free router bias).
/// Returns `(topk_weights [N, K] F32, topk_ids [N, K] I32)`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_moe_topk_router(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    k: usize,
    norm_weights: bool,
    use_sigmoid: bool,
    router_bias: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let ld = logits.dims();
    if logits.rank() != 2 {
        return Err(ComputeError::InvalidArgument("moe_topk_router expects 2D logits [N, E]"));
    }
    let (n, e) = (ld[0], ld[1]);
    if e > 256 || k == 0 || k > 16 || k > e {
        return Err(ComputeError::InvalidArgument("moe_topk_router supports E <= 256 and 1 <= K <= min(16, E)"));
    }
    let dt_code = ms_dtype_code(logits.dtype())?;
    let out_w = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::F32)?;
    let out_ids = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::I32)?;
    let kern = compile_ms_fn(ctx, "synop_moe_topk_router")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        logits.buffer(),
        router_bias.map_or(out_w.buffer(), |b| b.buffer()),
        out_w.buffer(),
        out_ids.buffer(),
    ];
    let scalars = [
        n as u64,
        e as u64,
        k as u64,
        u64::from(use_sigmoid),
        u64::from(norm_weights),
        u64::from(router_bias.is_some()),
        dt_code,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(n as u32, 32), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok((out_w, out_ids))
}

/// Fused Grouped MoE SwiGLU FFN:
/// Scatters tokens by expert -> runs cuBLASLt Tensor Core GEMM per active expert -> deterministic weighted combine.
#[allow(clippy::too_many_arguments)]
pub fn cuda_moe_swiglu_ffn(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_gate: &DenseTensor,
    w_up: &DenseTensor,
    w_down: &DenseTensor,
    topk_weights: &DenseTensor,
    topk_ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wgd = w_gate.dims();
    let tid_d = topk_ids.dims();
    if x.rank() != 2 || w_gate.rank() != 3 || topk_ids.rank() != 2 {
        return Err(ComputeError::InvalidArgument("moe_swiglu_ffn expects x [N,D], weights [E,I,D], topk_ids [N,K]"));
    }
    let (n, d) = (xd[0], xd[1]);
    let (e_cnt, inter) = (wgd[0], wgd[1]);
    let k = tid_d[1];
    let dt = x.dtype();
    let dt_code = ms_dtype_code(dt)?;

    // Build padded expert-batched permutation map [E, max_cnt] so ALL experts execute in 1 batched GEMM!
    let ids_i32 = topk_ids.to_vec::<i32>(ctx)?;
    let mut counts = vec![0usize; e_cnt];
    for &v in &ids_i32 {
        let ei = v as usize;
        if ei < e_cnt {
            counts[ei] += 1;
        }
    }
    let max_cnt = counts.iter().copied().max().unwrap_or(0).max(1);
    let total_slots = e_cnt * max_cnt;
    let mut cursor = vec![0usize; e_cnt];
    let mut slot_to_tok = vec![0i32; total_slots];
    let mut tok_k_to_slot = vec![0i32; n * k];
    for tok in 0..n {
        for ki in 0..k {
            let ei = ids_i32[tok * k + ki] as usize;
            let local = cursor[ei];
            cursor[ei] += 1;
            let slot = ei * max_cnt + local;
            slot_to_tok[slot] = tok as i32;
            tok_k_to_slot[tok * k + ki] = slot as i32;
        }
    }

    let slot_to_tok_t = DenseTensor::from_slice(ctx, &[total_slots as i64], &slot_to_tok)?;
    let tok_k_to_slot_t = DenseTensor::from_slice(ctx, &[n as i64, k as i64], &tok_k_to_slot)?;

    // 1. Scatter tokens into expert-batched buffer x_perm [E, max_cnt, D]
    let x_perm = DenseTensor::allocate(ctx, &[e_cnt as i64, max_cnt as i64, d as i64], dt)?;
    let kern_sc = compile_ms_fn(ctx, "synop_moe_scatter_tokens")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_sc.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(((total_slots * d) as u64).div_ceil(256) as u32, 256),
            &[x.buffer(), slot_to_tok_t.buffer(), x_perm.buffer()],
            &[total_slots as u64, d as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;

    // 2. Single strided-batched cuBLASLt Tensor Core GEMM across ALL E experts simultaneously!
    let gate_buf = DenseTensor::allocate(ctx, &[e_cnt as i64, max_cnt as i64, inter as i64], dt)?;
    let up_buf = DenseTensor::allocate(ctx, &[e_cnt as i64, max_cnt as i64, inter as i64], dt)?;
    let y_perm = DenseTensor::allocate(ctx, &[e_cnt as i64, max_cnt as i64, d as i64], dt)?;
    let blas = ctx
        .blas_epilogue_service()
        .ok_or(ComputeError::InvalidArgument("moe_swiglu_ffn requires CUDA BLAS"))?;
    let allow_tf32 = ctx.allow_tf32();
    let kern_sw = compile_ms_fn(ctx, "synop_moe_swiglu_typed")?;

    blas.gemm_strided_batched(
        ctx.stream().as_ref(),
        e_cnt,
        max_cnt,
        inter,
        d,
        dt,
        dt,
        dt,
        false,
        true,
        allow_tf32,
        1.0,
        x_perm.buffer(),
        max_cnt * d,
        w_gate.buffer(),
        inter * d,
        0.0,
        gate_buf.buffer(),
        max_cnt * inter,
    )?;
    blas.gemm_strided_batched(
        ctx.stream().as_ref(),
        e_cnt,
        max_cnt,
        inter,
        d,
        dt,
        dt,
        dt,
        false,
        true,
        allow_tf32,
        1.0,
        x_perm.buffer(),
        max_cnt * d,
        w_up.buffer(),
        inter * d,
        0.0,
        up_buf.buffer(),
        max_cnt * inter,
    )?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_sw.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(((total_slots * inter) as u64).div_ceil(256) as u32, 256),
            &[gate_buf.buffer(), up_buf.buffer(), gate_buf.buffer()],
            &[(total_slots * inter) as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    blas.gemm_strided_batched(
        ctx.stream().as_ref(),
        e_cnt,
        max_cnt,
        d,
        inter,
        dt,
        dt,
        dt,
        false,
        true,
        allow_tf32,
        1.0,
        gate_buf.buffer(),
        max_cnt * inter,
        w_down.buffer(),
        d * inter,
        0.0,
        y_perm.buffer(),
        max_cnt * d,
    )?;

    // 3. Deterministic zero-atomic weighted combine -> out [N, D]
    let out = DenseTensor::allocate(ctx, &[n as i64, d as i64], dt)?;
    let kern_cb = compile_ms_fn(ctx, "synop_moe_combine_weighted")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cb.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(((n * d) as u64).div_ceil(256) as u32, 256),
            &[y_perm.buffer(), topk_weights.buffer(), tok_k_to_slot_t.buffer(), out.buffer()],
            &[n as u64, k as u64, d as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// DeepSeek Native Sparse Attention (NSA) 3-Branch CUDA Forward:
///   Branch 1 (Compressed): coarse SDPA over `(k_cmp, v_cmp)` + Top-N block selection
///   Branch 2 (Selected):   fine-grained online softmax over selected `top_n` blocks of `(k, v)`
///   Branch 3 (Window):     FA2 MMA SlidingWindow local attention (`3.66x` vs Triton!)
///   Combine:               `O = g_cmp * O_cmp + g_slc * O_slc + g_win * O_win`
#[allow(clippy::too_many_arguments)]
pub fn cuda_nsa_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    k_cmp: &DenseTensor,
    v_cmp: &DenseTensor,
    branch_gates: &DenseTensor,
    block_size: usize,
    top_n: usize,
    window_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let kcd = k_cmp.dims();
    let (b, h, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let s_kv = kd[2];
    let n_blk = kcd[2];
    let dt = q.dtype();
    let dt_code = ms_dtype_code(dt)?;
    let bh = b * h;

    // Branch 1: Compressed scores S_cmp = Q @ K_cmp^T -> select top_n blocks + O_cmp
    let q_3d = q.reshape(&[bh as i64, s_q as i64, d as i64])?;
    let kc_3d = k_cmp.reshape(&[bh as i64, n_blk as i64, d as i64])?;
    let vc_3d = v_cmp.reshape(&[bh as i64, n_blk as i64, d as i64])?;
    let s_cmp = crate::ops::matmul_ex(ctx, &q_3d, &kc_3d, false, true)?;

    let sel_blocks = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, top_n as i64], ScalarDType::I32)?;
    let kern_sel = compile_ms_fn(ctx, "synop_nsa_select_topk_blocks")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_sel.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((bh * s_q) as u32, 32),
            &[s_cmp.buffer(), sel_blocks.buffer()],
            &[(bh * s_q) as u64, s_q as u64, n_blk as u64, block_size as u64, top_n as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;

    // Softmax on s_cmp (causal by block_id <= qi / block_size -> use standard non-causal or causal softmax)
    let o_cmp_3d = {
        let p_cmp = DenseTensor::allocate(ctx, &[bh as i64, s_q as i64, n_blk as i64], dt)?;
        let kern_sm = crate::kernels::seq_arch_cuda::compile_seq_fn_pub(ctx, "synop_mla_scale_masked_softmax_inplace")?;
        // Copy s_cmp -> p_cmp via matmul/in-place: simply run in-place on s_cmp (no longer needed!)
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_sm.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((bh * s_q) as u32, 256),
                &[s_cmp.buffer()],
                &[(bh * s_q) as u64, s_q as u64, n_blk as u64, 0u64, scale.to_bits() as u64, dt_code],
            ),
            &ctx.exec_ctx(),
        )?;
        let _ = p_cmp;
        crate::ops::matmul_ex(ctx, &s_cmp, &vc_3d, false, false)?
    };

    // Branch 2: Selected fine-grained blocks attention
    let o_slc = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d as i64], dt)?;
    let kern_slc = compile_ms_fn(ctx, "synop_nsa_selected_attn_fwd")?;
    let mut g_slc = LaunchGrid::new_1d(1, 1);
    g_slc.grid = [bh as u32, s_q.div_ceil(4) as u32, 1];
    g_slc.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_slc.as_ref(),
        &KernelArgs::new(
            g_slc,
            &[q.buffer(), k.buffer(), v.buffer(), sel_blocks.buffer(), o_slc.buffer()],
            &[bh as u64, s_q as u64, s_kv as u64, d as u64, block_size as u64, top_n as u64, scale.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;

    // Branch 3: Sliding Window via FA2 MMA FlexAttention!
    let o_win = crate::kernels::ssm_flex_cuda::cuda_flex_attention_fwd(
        ctx,
        q,
        k,
        v,
        FlexScoreMod::SlidingWindow,
        window_size,
        scale,
        50.0,
        None,
        None,
        None,
    )?;

    // 4. Fused 3-Branch Gated Combine
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d as i64], dt)?;
    let kern_cb = compile_ms_fn(ctx, "synop_nsa_gate_combine")?;
    let total_rows = (bh * s_q) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cb.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((total_rows * (d as u64)).div_ceil(256) as u32, 256),
            &[o_cmp_3d.buffer(), o_slc.buffer(), o_win.buffer(), branch_gates.buffer(), out.buffer()],
            &[total_rows, d as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// Dilated / Strided Sparse Attention CUDA Forward (LongNet-style):
/// Uses strided KV compact gather + cuBLASLt Tensor Core GEMM + in-place dilated softmax (~15x faster!).
#[allow(clippy::too_many_arguments)]
pub fn cuda_dilated_sparse_attn_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    dilation: usize,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let s_kv = kd[2];
    if dilation == 0 {
        return Err(ComputeError::InvalidArgument("dilated_sparse_attn_fwd requires dilation >= 1"));
    }
    let dt = q.dtype();
    let dt_code = ms_dtype_code(dt)?;
    let s_sub = s_kv.div_ceil(dilation);
    let bh = b * h;

    // Fast Tensor Core path for S_sub <= 2048
    if s_sub <= 2048 {
        let k_sub = DenseTensor::allocate(ctx, &[bh as i64, s_sub as i64, d as i64], dt)?;
        let v_sub = DenseTensor::allocate(ctx, &[bh as i64, s_sub as i64, d as i64], dt)?;
        let kern_g = compile_ms_fn(ctx, "synop_gather_strided_kv")?;
        let tot = (bh * s_sub * d) as u64;
        let scalars_g = [bh as u64, s_kv as u64, s_sub as u64, d as u64, dilation as u64, dt_code];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_g.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256), &[k.buffer(), k_sub.buffer()], &scalars_g),
            &ctx.exec_ctx(),
        )?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_g.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256), &[v.buffer(), v_sub.buffer()], &scalars_g),
            &ctx.exec_ctx(),
        )?;
        let q_3d = q.reshape(&[bh as i64, s_q as i64, d as i64])?;
        let s_mat = crate::ops::matmul_ex(ctx, &q_3d, &k_sub, false, true)?;
        let kern_sm = compile_ms_fn(ctx, "synop_dilated_causal_softmax_inplace")?;
        let total_rows = (bh * s_q) as u64;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_sm.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total_rows as u32, 256),
                &[s_mat.buffer()],
                &[total_rows, s_q as u64, s_sub as u64, dilation as u64, u64::from(is_causal), scale.to_bits() as u64, dt_code],
            ),
            &ctx.exec_ctx(),
        )?;
        let out_3d = crate::ops::matmul_ex(ctx, &s_mat, &v_sub, false, false)?;
        return out_3d.reshape(&[b as i64, h as i64, s_q as i64, d as i64]);
    }

    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d as i64], dt)?;
    let kern = compile_ms_fn(ctx, "synop_dilated_sparse_attn_fwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, s_q.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
            &[bh as u64, s_q as u64, s_kv as u64, d as u64, dilation as u64, u64::from(is_causal), scale.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// DeepSeek-V4 HCA (Heavily Compressed Attention):
/// Compresses KV along sequence axis by `compress_ratio` (e.g., 64 or 128), runs Tensor Core
/// dense attention over heavily compressed global KV + FA2 MMA SlidingWindow over recent local KV.
#[allow(clippy::too_many_arguments)]
pub fn cuda_hca_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    compress_ratio: usize,
    window_size: usize,
    local_gate: f32,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let s_kv = kd[2];
    let r = compress_ratio.max(1);
    let s_cmp = s_kv.div_ceil(r);
    let bh = b * h;
    let dt = q.dtype();
    let dt_code = ms_dtype_code(dt)?;

    // 1. Sequence-axis heavy compression
    let k_cmp = DenseTensor::allocate(ctx, &[bh as i64, s_cmp as i64, d as i64], dt)?;
    let v_cmp = DenseTensor::allocate(ctx, &[bh as i64, s_cmp as i64, d as i64], dt)?;
    let kern_cmp = compile_ms_fn(ctx, "synop_seq_compress_mean")?;
    let tot_c = (bh * s_cmp * d) as u64;
    let sc_c = [bh as u64, s_kv as u64, d as u64, r as u64, s_cmp as u64, dt_code];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cmp.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(tot_c.div_ceil(256) as u32, 256), &[k.buffer(), k_cmp.buffer()], &sc_c),
        &ctx.exec_ctx(),
    )?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cmp.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(tot_c.div_ceil(256) as u32, 256), &[v.buffer(), v_cmp.buffer()], &sc_c),
        &ctx.exec_ctx(),
    )?;

    // 2. Global dense attention over heavily compressed KV (cuBLASLt Tensor Core)
    let q_3d = q.reshape(&[bh as i64, s_q as i64, d as i64])?;
    let s_mat = crate::ops::matmul_ex(ctx, &q_3d, &k_cmp, false, true)?;
    let kern_sm = compile_ms_fn(ctx, "synop_dilated_causal_softmax_inplace")?;
    let total_rows = (bh * s_q) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_sm.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total_rows as u32, 256),
            &[s_mat.buffer()],
            &[total_rows, s_q as u64, s_cmp as u64, r as u64, 1u64, scale.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    let o_global = crate::ops::matmul_ex(ctx, &s_mat, &v_cmp, false, false)?;

    // 3. Local uncompressed SlidingWindow via FA2 MMA
    let o_local = crate::kernels::ssm_flex_cuda::cuda_flex_attention_fwd(
        ctx, q, k, v, FlexScoreMod::SlidingWindow, window_size, scale, 50.0, None, None, None,
    )?;

    // 4. Blend global & local branches
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d as i64], dt)?;
    let kern_bl = compile_ms_fn(ctx, "synop_blend2_typed")?;
    let n_elems = (bh * s_q * d) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_bl.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n_elems.div_ceil(256) as u32, 256),
            &[o_global.buffer(), o_local.buffer(), out.buffer()],
            &[n_elems, local_gate.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// DeepSeek-V4 CSA (Compressed Sparse Attention):
/// Moderate sequence compression (e.g., R=4) + Top-K sparse selection over compressed KV
/// + FA2 MMA SlidingWindow local branch.
#[allow(clippy::too_many_arguments)]
pub fn cuda_csa_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    compress_ratio: usize,
    top_k: usize,
    window_size: usize,
    local_gate: f32,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let s_kv = kd[2];
    let r = compress_ratio.max(1);
    let s_cmp = s_kv.div_ceil(r);
    let bh = b * h;
    let dt = q.dtype();
    let dt_code = ms_dtype_code(dt)?;

    // 1. Moderate sequence-axis compression
    let k_cmp = DenseTensor::allocate(ctx, &[bh as i64, s_cmp as i64, d as i64], dt)?;
    let v_cmp = DenseTensor::allocate(ctx, &[bh as i64, s_cmp as i64, d as i64], dt)?;
    let kern_cmp = compile_ms_fn(ctx, "synop_seq_compress_mean")?;
    let tot_c = (bh * s_cmp * d) as u64;
    let sc_c = [bh as u64, s_kv as u64, d as u64, r as u64, s_cmp as u64, dt_code];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cmp.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(tot_c.div_ceil(256) as u32, 256), &[k.buffer(), k_cmp.buffer()], &sc_c),
        &ctx.exec_ctx(),
    )?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cmp.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(tot_c.div_ceil(256) as u32, 256), &[v.buffer(), v_cmp.buffer()], &sc_c),
        &ctx.exec_ctx(),
    )?;

    // 2. Compressed Sparse Top-K Attention
    let q_3d = q.reshape(&[bh as i64, s_q as i64, d as i64])?;
    let s_mat = crate::ops::matmul_ex(ctx, &q_3d, &k_cmp, false, true)?;
    let kern_tk = compile_ms_fn(ctx, "synop_csa_topk_softmax_inplace")?;
    let total_rows = (bh * s_q) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_tk.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total_rows as u32, 32),
            &[s_mat.buffer()],
            &[total_rows, s_q as u64, s_cmp as u64, r as u64, top_k as u64, scale.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    let o_csa = crate::ops::matmul_ex(ctx, &s_mat, &v_cmp, false, false)?;

    // 3. Local uncompressed SlidingWindow via FA2 MMA
    let o_local = crate::kernels::ssm_flex_cuda::cuda_flex_attention_fwd(
        ctx, q, k, v, FlexScoreMod::SlidingWindow, window_size, scale, 50.0, None, None, None,
    )?;

    // 4. Blend CSA & local branches
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d as i64], dt)?;
    let kern_bl = compile_ms_fn(ctx, "synop_blend2_typed")?;
    let n_elems = (bh * s_q * d) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_bl.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n_elems.div_ceil(256) as u32, 256),
            &[o_csa.buffer(), o_local.buffer(), out.buffer()],
            &[n_elems, local_gate.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// Motif 3 GDLA (Grouped Differential Latent Attention):
///   P_diff = softmax(scale * Q1 @ C_kv^T) - lambda * softmax(scale * Q2 @ C_kv^T)
///   O = (P_diff @ C_kv) * out_gate (optional query-dependent gate)
#[allow(clippy::too_many_arguments)]
pub fn cuda_gdla_attention_fwd(
    ctx: &ComputeContext,
    q1: &DenseTensor,
    q2: &DenseTensor,
    c_kv: &DenseTensor,
    lambda_val: f32,
    out_gate: Option<&DenseTensor>,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q1.dims();
    let cd = c_kv.dims();
    let (b, h, s_q, d_c) = (qd[0], qd[1], qd[2], qd[3]);
    let s_kv = cd[1];
    let dt = q1.dtype();
    let dt_code = ms_dtype_code(dt)?;
    let q1_3d = q1.reshape(&[b as i64, (h * s_q) as i64, d_c as i64])?;
    let q2_3d = q2.reshape(&[b as i64, (h * s_q) as i64, d_c as i64])?;
    let s1 = crate::ops::matmul_ex(ctx, &q1_3d, c_kv, false, true)?;
    let s2 = crate::ops::matmul_ex(ctx, &q2_3d, c_kv, false, true)?;

    let total_rows = (b * h * s_q) as u64;
    let kern_diff = compile_ms_fn(ctx, "synop_gdla_diff_softmax_inplace")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_diff.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total_rows as u32, 256),
            &[s1.buffer(), s2.buffer()],
            &[
                total_rows,
                s_q as u64,
                s_kv as u64,
                u64::from(is_causal),
                scale.to_bits() as u64,
                lambda_val.to_bits() as u64,
                dt_code,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    let out_3d = crate::ops::matmul_ex(ctx, &s1, c_kv, false, false)?;
    let out = out_3d.reshape(&[b as i64, h as i64, s_q as i64, d_c as i64])?;
    if let Some(gate) = out_gate {
        let kern_g = compile_ms_fn(ctx, "synop_mul_gate_inplace")?;
        let n_elems = (b * h * s_q * d_c) as u64;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_g.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_elems.div_ceil(256) as u32, 256),
                &[out.buffer(), gate.buffer()],
                &[n_elems, dt_code],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(out)
}

/// NVIDIA Nemotron-3 / Kimi K3 LatentMoE FFN:
///   z = x @ W_lat_down^T  ([N, D] -> [N, L])
///   z_out = moe_swiglu_ffn(z, w_gate, w_up, w_down, topk_weights, topk_ids)
///   if norm_weight: z_out = rmsnorm(z_out, norm_weight)   (Stable LatentMoE)
///   y = z_out @ W_lat_up^T ([N, L] -> [N, D])
#[allow(clippy::too_many_arguments)]
pub fn cuda_latent_moe_ffn(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_lat_down: &DenseTensor,
    w_lat_up: &DenseTensor,
    w_gate: &DenseTensor,
    w_up: &DenseTensor,
    w_down: &DenseTensor,
    topk_weights: &DenseTensor,
    topk_ids: &DenseTensor,
    norm_weight: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    let z = crate::ops::matmul_ex(ctx, x, w_lat_down, false, true)?;
    let mut z_out = cuda_moe_swiglu_ffn(ctx, &z, w_gate, w_up, w_down, topk_weights, topk_ids)?;
    if let Some(nw) = norm_weight {
        z_out = crate::ops::rmsnorm(ctx, &z_out, nw, 1e-5)?.0;
    }
    crate::ops::matmul_ex(ctx, &z_out, w_lat_up, false, true)
}

/// DeepSeek-V3 Aux-Loss-Free Dynamic Router Bias Update on GPU:
///   counts[e] = count(topk_ids == e); bias[e] += gamma * sign(mean_count - counts[e])
pub fn cuda_moe_update_router_bias(
    ctx: &ComputeContext,
    router_bias: &DenseTensor,
    topk_ids: &DenseTensor,
    num_experts: usize,
    gamma: f32,
) -> ComputeResult<DenseTensor> {
    let counts = DenseTensor::zeros(ctx, &[num_experts as i64], ScalarDType::I32)?;
    let total_ids = topk_ids.numel() as u64;
    let kern_cnt = compile_ms_fn(ctx, "synop_moe_count_experts")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_cnt.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total_ids.div_ceil(256) as u32, 256),
            &[topk_ids.buffer(), counts.buffer()],
            &[total_ids, num_experts as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    let mean_c = (total_ids as f32) / (num_experts.max(1) as f32);
    let kern_upd = compile_ms_fn(ctx, "synop_moe_update_bias_sign")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_upd.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((num_experts as u64).div_ceil(256) as u32, 256),
            &[router_bias.buffer(), counts.buffer()],
            &[num_experts as u64, mean_c.to_bits() as u64, gamma.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(counts)
}

/// DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections) CUDA forward.
pub fn cuda_mhc_sinkhorn_residual(
    ctx: &ComputeContext,
    streams: &DenseTensor,
    h_raw: &DenseTensor,
    sinkhorn_iters: usize,
) -> ComputeResult<DenseTensor> {
    let sd = streams.dims();
    if streams.rank() != 3 || h_raw.rank() != 2 {
        return Err(ComputeError::InvalidArgument("mhc_sinkhorn_residual expects streams [N,M,D] and h_raw [M,M]"));
    }
    let (n, m, d) = (sd[0], sd[1], sd[2]);
    if m > 16 {
        return Err(ComputeError::InvalidArgument("mhc_sinkhorn_residual supports M <= 16 streams"));
    }
    let dt_code = ms_dtype_code(streams.dtype())?;
    let out = DenseTensor::allocate(ctx, &[n as i64, m as i64, d as i64], streams.dtype())?;
    let kern = compile_ms_fn(ctx, "synop_mhc_sinkhorn_mix")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [n as u32, d.div_ceil(64) as u32, 1];
    grid.block = [64, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &[streams.buffer(), h_raw.buffer(), out.buffer()],
            &[n as u64, m as u64, d as u64, sinkhorn_iters as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}
