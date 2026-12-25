use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    BlockDiffMaskTag, LinearAttnRecurrenceMode, PagedAttentionParams, VarlenFlashAttnParams,
    absorbed_mla_paged_attention, attn_res_depth_mix_fwd, avg_pool_keys_fwd,
    block_diffusion_attn_fwd, cascade_merge_lse, concat_last_dim_2d_fwd,
    dlm_token_confidence_fwd, engram_context_gate_fwd, engram_multihead_lookup_fwd,
    flash_attn_varlen, gated_residual_mix_fwd, kv_cache_slice, kv_cache_update,
    linear_attention_recurrence, magisparse_fragment_attn_fwd, mhc_branch_mix_fwd,
    moe_topk_permute_fwd, moe_unpermute_combine_fwd, msa2_exp_free_block_score_topk,
    msa2_shared_kv_sparse_attn_bwd, msa2_shared_kv_sparse_attn_fwd,
    msa2_shared_lse_window_kl_loss, msa2_softmax_pool_keys_fwd, multi_branch_init_fwd,
    multi_branch_reduce_fwd, pack_msa2_score_block_u32, paged_attention_splitk, paged_kv_scatter,
    partial_rope_fwd, row_sigmoid_scale_fwd, sdpa_cached, unpack_msa2_block_id,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::parse_kv_cache_mode;
use super::result_types_and_nn::Msa2WindowKlLossResult;

// ============================================================================
// Attention, KV Cache, DLM, Engram, Frontier, MSA2 & Multi-Branch Ops
// ============================================================================

#[napi]
pub fn compute_partial_rope_fwd(
    x: &NativeTensor,
    d_r: u32,
    theta: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        partial_rope_fwd(&ctx, x.tensor_ref()?, d_r as usize, theta.unwrap_or(10000.0) as f32)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_kv_cache_update(
    cache: &mut NativeTensor,
    new_kv: &NativeTensor,
    pos_offset: u32,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    kv_cache_update(&ctx, cache.tensor_mut()?, new_kv.tensor_ref()?, pos_offset as usize)
        .map_err(compute_err)
}

#[napi]
pub fn compute_kv_cache_slice(cache: &NativeTensor, valid_len: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        kv_cache_slice(&ctx, cache.tensor_ref()?, valid_len as usize).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sdpa_cached(
    q: &NativeTensor,
    k_cache: &NativeTensor,
    v_cache: &NativeTensor,
    valid_kv_len: u32,
    is_causal: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = sdpa_cached(
        &ctx,
        q.tensor_ref()?,
        k_cache.tensor_ref()?,
        v_cache.tensor_ref()?,
        valid_kv_len as usize,
        is_causal.unwrap_or(true),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_flash_attn_varlen(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    cu_seqlens_q: &NativeTensor,
    cu_seqlens_k: &NativeTensor,
    scale: f64,
    is_causal: Option<bool>,
    sliding_window: Option<u32>,
    logit_softcap: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let params = VarlenFlashAttnParams {
        scale: scale as f32,
        is_causal: is_causal.unwrap_or(true),
        sliding_window: sliding_window.map(|w| w as usize),
        logit_softcap: logit_softcap.map(|s| s as f32),
    };
    let (o, lse) = flash_attn_varlen(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        cu_seqlens_q.tensor_ref()?,
        cu_seqlens_k.tensor_ref()?,
        &params,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_linear_attention_recurrence(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    alpha: &NativeTensor,
    beta: &NativeTensor,
    mode: Option<String>,
    k_erase: Option<&NativeTensor>,
    init_state: Option<&NativeTensor>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let m = match mode.as_deref().unwrap_or("additive").to_ascii_lowercase().as_str() {
        "additive" => LinearAttnRecurrenceMode::Additive,
        "gated_delta" | "delta" => LinearAttnRecurrenceMode::GatedDelta,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown LinearAttnRecurrenceMode '{other}'"),
            ));
        }
    };
    let k_erase_ref = match k_erase {
        Some(t) => Some(t.tensor_ref()?),
        None => None,
    };
    let init_state_ref = match init_state {
        Some(t) => Some(t.tensor_ref()?),
        None => None,
    };
    let (o, st) = linear_attention_recurrence(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        k_erase_ref,
        v.tensor_ref()?,
        alpha.tensor_ref()?,
        beta.tensor_ref()?,
        init_state_ref,
        m,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(st),
    ])
}

#[napi]
pub fn compute_paged_kv_scatter(
    k_new: &NativeTensor,
    v_new: &NativeTensor,
    slot_mapping: &NativeTensor,
    k_cache: &mut NativeTensor,
    v_cache: &mut NativeTensor,
    mode: Option<String>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    let km = parse_kv_cache_mode(mode.as_deref().unwrap_or("f32"))?;
    paged_kv_scatter(
        &ctx,
        k_new.tensor_ref()?,
        v_new.tensor_ref()?,
        slot_mapping.tensor_ref()?,
        k_cache.tensor_mut()?,
        v_cache.tensor_mut()?,
        None,
        None,
        km,
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_paged_attention_splitk(
    q: &NativeTensor,
    k_cache: &NativeTensor,
    v_cache: &NativeTensor,
    block_tables: &NativeTensor,
    context_lens: &NativeTensor,
    scale: f64,
    num_splits: Option<u32>,
    mode: Option<String>,
    sliding_window: Option<u32>,
    logit_softcap: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let kv_mode = parse_kv_cache_mode(mode.as_deref().unwrap_or("f32"))?;
    let params = PagedAttentionParams {
        scale: scale as f32,
        num_splits: num_splits.unwrap_or(1).max(1) as usize,
        kv_mode,
        sliding_window: sliding_window.map(|w| w as usize),
        num_sink_tokens: 0,
        logit_softcap: logit_softcap.map(|s| s as f32),
    };
    let (o, lse) = paged_attention_splitk(
        &ctx,
        q.tensor_ref()?,
        k_cache.tensor_ref()?,
        v_cache.tensor_ref()?,
        None,
        None,
        block_tables.tensor_ref()?,
        context_lens.tensor_ref()?,
        &params,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub fn compute_absorbed_mla_paged_attention(
    q_absorbed: &NativeTensor,
    c_kv_cache: &NativeTensor,
    block_tables: &NativeTensor,
    context_lens: &NativeTensor,
    scale: f64,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = absorbed_mla_paged_attention(
        &ctx,
        q_absorbed.tensor_ref()?,
        c_kv_cache.tensor_ref()?,
        block_tables.tensor_ref()?,
        context_lens.tensor_ref()?,
        scale as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub fn compute_cascade_merge_lse(
    o1: &NativeTensor,
    lse1: &NativeTensor,
    o2: &NativeTensor,
    lse2: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = cascade_merge_lse(
        &ctx,
        o1.tensor_ref()?,
        lse1.tensor_ref()?,
        o2.tensor_ref()?,
        lse2.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_block_diffusion_attn_fwd(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    mask: Option<String>,
    param0: Option<u32>,
    param1: Option<u32>,
    softcap: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let mtag = match mask.as_deref().unwrap_or("causal").to_ascii_lowercase().as_str() {
        "causal" => BlockDiffMaskTag::Causal,
        "bidirectional" => BlockDiffMaskTag::Bidirectional,
        "sliding_window" | "swa" => BlockDiffMaskTag::SlidingWindow,
        "block_diffusion" => BlockDiffMaskTag::BlockDiffusion,
        "hybrid_prefix_bidirectional" | "tidar" => BlockDiffMaskTag::HybridPrefixBidirectional,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown BlockDiffMaskTag '{other}'"),
            ));
        }
    };
    let (o, lse) = block_diffusion_attn_fwd(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        mtag,
        param0.unwrap_or(0) as usize,
        param1.unwrap_or(0) as usize,
        softcap.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub fn compute_dlm_token_confidence_fwd(
    logits: &NativeTensor,
    temperature: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (pred, top1, margin, ent) =
        dlm_token_confidence_fwd(&ctx, logits.tensor_ref()?, temperature.unwrap_or(1.0) as f32)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(pred),
        NativeTensor::from_inner(top1),
        NativeTensor::from_inner(margin),
        NativeTensor::from_inner(ent),
    ])
}

#[napi]
pub fn compute_engram_multihead_lookup_fwd(
    table: &NativeTensor,
    indices: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        engram_multihead_lookup_fwd(&ctx, table.tensor_ref()?, indices.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_engram_context_gate_fwd(
    hidden_2d: &NativeTensor,
    h_norm: &NativeTensor,
    k_norm: &NativeTensor,
    v_proj: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (y, g) = engram_context_gate_fwd(
        &ctx,
        hidden_2d.tensor_ref()?,
        h_norm.tensor_ref()?,
        k_norm.tensor_ref()?,
        v_proj.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(g),
    ])
}

#[napi]
pub fn compute_attn_res_depth_mix_fwd(
    cands: &NativeTensor,
    query_w: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        attn_res_depth_mix_fwd(
            &ctx,
            cands.tensor_ref()?,
            query_w.tensor_ref()?,
            eps.unwrap_or(1e-6) as f32,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_avg_pool_keys_fwd(keys: &NativeTensor, win: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        avg_pool_keys_fwd(&ctx, keys.tensor_ref()?, win as usize).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_concat_last_dim_2d_fwd(
    a: &NativeTensor,
    b: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        concat_last_dim_2d_fwd(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_row_sigmoid_scale_fwd(
    x: &NativeTensor,
    g_logits: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        row_sigmoid_scale_fwd(&ctx, x.tensor_ref()?, g_logits.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_multi_branch_init_fwd(
    x_2d: &NativeTensor,
    n_branches: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        multi_branch_init_fwd(&ctx, x_2d.tensor_ref()?, n_branches as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_multi_branch_reduce_fwd(
    streams: &NativeTensor,
    weights: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        multi_branch_reduce_fwd(&ctx, streams.tensor_ref()?, weights.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_gated_residual_mix_fwd(
    streams: &NativeTensor,
    sublayer_2d: &NativeTensor,
    gate_logits: &NativeTensor,
    base_h: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        gated_residual_mix_fwd(
            &ctx,
            streams.tensor_ref()?,
            sublayer_2d.tensor_ref()?,
            gate_logits.tensor_ref()?,
            base_h.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_mhc_branch_mix_fwd(
    streams: &NativeTensor,
    sub_out: &NativeTensor,
    h_mat: &NativeTensor,
    beta_post: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        mhc_branch_mix_fwd(
            &ctx,
            streams.tensor_ref()?,
            sub_out.tensor_ref()?,
            h_mat.tensor_ref()?,
            beta_post.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_moe_topk_permute(
    x: &NativeTensor,
    src_tokens: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        moe_topk_permute_fwd(&ctx, x.tensor_ref()?, src_tokens.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_moe_unpermute_combine(
    expert_out: &NativeTensor,
    src_tokens: &NativeTensor,
    weights: &NativeTensor,
    num_tokens: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        moe_unpermute_combine_fwd(
            &ctx,
            expert_out.tensor_ref()?,
            src_tokens.tensor_ref()?,
            weights.tensor_ref()?,
            num_tokens as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_msa2_softmax_pool_keys_fwd(
    k_idx: &NativeTensor,
    probe_q: &NativeTensor,
    win_c: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        msa2_softmax_pool_keys_fwd(&ctx, k_idx.tensor_ref()?, probe_q.tensor_ref()?, win_c as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_msa2_exp_free_block_score_topk(
    q_idx: &NativeTensor,
    k_comp: &NativeTensor,
    block_tokens: u32,
    compress_ratio: u32,
    top_k: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (scores, ids) = msa2_exp_free_block_score_topk(
        &ctx,
        q_idx.tensor_ref()?,
        k_comp.tensor_ref()?,
        block_tokens as usize,
        compress_ratio as usize,
        top_k as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(scores),
        NativeTensor::from_inner(ids),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_msa2_shared_lse_window_kl_loss(
    q_main: &NativeTensor,
    kv_shared: &NativeTensor,
    q_idx: &NativeTensor,
    k_comp: &NativeTensor,
    topk_blocks: &NativeTensor,
    block_tokens: u32,
    compress_ratio: u32,
) -> Result<Msa2WindowKlLossResult> {
    let ctx = cpu_ctx()?;
    let (kl_loss, mean_shared_lse) = msa2_shared_lse_window_kl_loss(
        &ctx,
        q_main.tensor_ref()?,
        kv_shared.tensor_ref()?,
        q_idx.tensor_ref()?,
        k_comp.tensor_ref()?,
        topk_blocks.tensor_ref()?,
        block_tokens as usize,
        compress_ratio as usize,
    )
    .map_err(compute_err)?;
    Ok(Msa2WindowKlLossResult {
        kl_loss: kl_loss as f64,
        mean_shared_lse: mean_shared_lse as f64,
    })
}

#[napi]
pub fn compute_msa2_shared_kv_sparse_attn_fwd(
    q: &NativeTensor,
    kv_shared: &NativeTensor,
    topk_blocks: &NativeTensor,
    d_r: u32,
    block_tokens: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = msa2_shared_kv_sparse_attn_fwd(
        &ctx,
        q.tensor_ref()?,
        kv_shared.tensor_ref()?,
        topk_blocks.tensor_ref()?,
        d_r as usize,
        block_tokens as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_msa2_shared_kv_sparse_attn_bwd(
    q: &NativeTensor,
    kv_shared: &NativeTensor,
    out: &NativeTensor,
    lse: &NativeTensor,
    d_out: &NativeTensor,
    topk_blocks: &NativeTensor,
    d_r: u32,
    block_tokens: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dq, dkv) = msa2_shared_kv_sparse_attn_bwd(
        &ctx,
        q.tensor_ref()?,
        kv_shared.tensor_ref()?,
        out.tensor_ref()?,
        lse.tensor_ref()?,
        d_out.tensor_ref()?,
        topk_blocks.tensor_ref()?,
        d_r as usize,
        block_tokens as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dq),
        NativeTensor::from_inner(dkv),
    ])
}

#[napi]
pub fn compute_magisparse_fragment_attn_fwd(
    q_local: &NativeTensor,
    kv_all: &NativeTensor,
    frag_table_i32: Vec<i32>,
    valid_q: u32,
    d_r: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        magisparse_fragment_attn_fwd(
            &ctx,
            q_local.tensor_ref()?,
            kv_all.tensor_ref()?,
            &frag_table_i32,
            valid_q as usize,
            d_r as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_pack_msa2_score_block_u32(score: f64, block_id: u32) -> u32 {
    pack_msa2_score_block_u32(score as f32, block_id as u16)
}

#[napi]
pub fn compute_unpack_msa2_block_id(packed: u32) -> u32 {
    unpack_msa2_block_id(packed) as u32
}
