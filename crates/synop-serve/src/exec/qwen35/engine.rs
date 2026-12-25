//! Production Qwen3.5-4B Serving Engine (`Qwen35ServingEngine`) on `TurboQuant × PagedAttention`.
//!
//! Supports:
//! - Full 32-layer 3:1 hybrid execution (24 Gated DeltaNet + 8 Gated Full Attention w/ Partial MRoPE)
//! - Multimodal Vision Encoding (`Qwen35VisionModel`) + 3D MRoPE embedding splice
//! - Continuous-Batching Decode (`decode_step_batch`) with Fused Zero-Inverse-Rotation Split-K TurboQuant
//! - Lossless 1-step MTP Speculative Decoding (`decode_step_mtp`) with dual KV-page + DeltaNet rollback

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use synop_compute::{
    cat_dim, flash_attn_varlen, i32_tensor_from_slice, permute_nd, qwen35_rmsnorm_zero_centered,
    slice_dim, ComputeContext, DenseTensor, VarlenFlashAttnParams,
};
use synop_dtype::ScalarDType;
use synop_nn::qwen35::{Qwen35Config, Qwen35DecoderLayer, Qwen35Model, Qwen35TokenMixer};

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::qwen35::cache::{
    DeltaNetLayerState, HybridKvMode, HybridMemoryStats, HybridTurboPagedCache,
};

/// Configuration for [`Qwen35ServingEngine`].
#[derive(Clone, Debug)]
pub struct Qwen35EngineConfig {
    pub kv_mode: HybridKvMode,
    /// Number of physical KV blocks pre-allocated per Full-Attention layer.
    pub num_blocks: usize,
    /// Tokens per physical KV page (default `16`).
    pub block_size: usize,
    /// Number of Split-K FlashDecoding partitions (`0` = auto-heuristic based on context length).
    pub num_splits: usize,
    /// Enables 1-step MTP speculative decoding when the model has `mtp` weights loaded.
    pub enable_mtp: bool,
}

impl Default for Qwen35EngineConfig {
    fn default() -> Self {
        Self {
            kv_mode: HybridKvMode::TurboQuant3BitQjl,
            num_blocks: 256,
            block_size: 16,
            num_splits: 0,
            enable_mtp: false,
        }
    }
}

/// Token sampling parameters for `Qwen35ServingEngine::generate`.
#[derive(Clone, Debug)]
pub struct Qwen35SamplingConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub eos_token_ids: Vec<u32>,
    pub seed: u64,
    pub use_mtp: bool,
}

impl Default for Qwen35SamplingConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            temperature: 0.0, // Greedy deterministic default
            top_p: 1.0,
            eos_token_ids: vec![248044, 248046],
            seed: 42,
            use_mtp: false,
        }
    }
}

/// Generation timing, throughput, memory compression, and MTP acceptance telemetry.
#[derive(Clone, Debug)]
pub struct Qwen35GenTelemetry {
    pub kv_mode: HybridKvMode,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub weight_bytes: usize,
    pub kv_pool_allocated_bytes: usize,
    pub kv_active_used_bytes: usize,
    pub kv_bf16_equiv_used_bytes: usize,
    pub kv_compression_ratio: f64,
    pub deltanet_state_bytes: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
    pub mtp_acceptance_rate: f64,
}

/// Production Qwen3.5 Serving Engine combining `Qwen35Model` + `HybridTurboPagedCache`.
pub struct Qwen35ServingEngine {
    pub ctx: Arc<ComputeContext>,
    pub model: Qwen35Model,
    pub cache: HybridTurboPagedCache,
    pub engine_cfg: Qwen35EngineConfig,
}

impl Qwen35ServingEngine {
    /// Builds a serving engine around an already-loaded [`Qwen35Model`].
    pub fn from_model(
        ctx: Arc<ComputeContext>,
        model: Qwen35Model,
        engine_cfg: Qwen35EngineConfig,
    ) -> ServeResult<Self> {
        let enable_mtp_pool = engine_cfg.enable_mtp && model.mtp.is_some();
        let cache = HybridTurboPagedCache::new(
            &ctx,
            &model.config.text_config,
            engine_cfg.kv_mode,
            engine_cfg.num_blocks,
            engine_cfg.block_size,
            enable_mtp_pool,
        )?;
        Ok(Self {
            ctx,
            model,
            cache,
            engine_cfg,
        })
    }

    /// Loads an official HuggingFace `Qwen/Qwen3.5-4B` sharded Safetensors directory directly
    /// into a ready-to-serve TurboQuant × PagedAttention engine!
    pub fn from_hf_dir(
        ctx: Arc<ComputeContext>,
        dir: impl AsRef<Path>,
        weight_dtype: ScalarDType,
        load_vision: bool,
        load_mtp: bool,
        mut engine_cfg: Qwen35EngineConfig,
    ) -> ServeResult<Self> {
        let model = Qwen35Model::from_hf_dir(&ctx, dir, weight_dtype, load_vision, load_mtp)?;
        if model.mtp.is_some() && load_mtp {
            engine_cfg.enable_mtp = true;
        }
        Self::from_model(ctx, model, engine_cfg)
    }

    /// Builds a randomly initialized Qwen3.5 serving engine (for fast tests & benchmarks).
    pub fn new_random(
        ctx: Arc<ComputeContext>,
        config: Qwen35Config,
        weight_dtype: ScalarDType,
        seed: u64,
        engine_cfg: Qwen35EngineConfig,
    ) -> ServeResult<Self> {
        let model = Qwen35Model::new_random(&ctx, config, weight_dtype, seed)?;
        Self::from_model(ctx, model, engine_cfg)
    }

    /// Resolves automatic Split-K partition count for a given maximum KV context length.
    #[inline]
    fn resolve_splits(&self, max_ctx_len: usize) -> usize {
        if self.engine_cfg.num_splits > 0 {
            return self.engine_cfg.num_splits;
        }
        if max_ctx_len >= 1024 {
            8
        } else if max_ctx_len >= 256 {
            4
        } else if max_ctx_len >= 64 {
            2
        } else {
            1
        }
    }

    /// Encodes image/video patches through the 24-layer `Qwen35VisionModel` + `PatchMerger`.
    pub fn encode_vision(
        &self,
        pixel_values: &DenseTensor,
        grid_thw: &[[usize; 3]],
    ) -> ServeResult<DenseTensor> {
        let vision = self
            .model
            .vision
            .as_ref()
            .ok_or(ServeError::InvalidConfig { reason: "vision encoder is not loaded on this engine" })?;
        Ok(vision.forward(&self.ctx, pixel_values, grid_thw)?)
    }

    /// Prefills a pure-text prompt (`input_ids: &[u32]`) for `seq_id`, updating all 24 DeltaNet
    /// states and scattering all 8 Full-Attention layers' KV pages (plus optional MTP KV pages).
    /// Returns the last-token logits `[vocab]` (`F32` `DenseTensor`).
    pub fn prefill(&mut self, seq_id: u64, input_ids: &[u32]) -> ServeResult<DenseTensor> {
        if input_ids.is_empty() {
            return Err(ServeError::InvalidConfig { reason: "prefill requires non-empty input_ids" });
        }
        let s = input_ids.len();
        let pos_vec: Vec<i32> = (0..s as i32).collect();
        let mut pos_3 = Vec::with_capacity(3 * s);
        pos_3.extend_from_slice(&pos_vec);
        pos_3.extend_from_slice(&pos_vec);
        pos_3.extend_from_slice(&pos_vec);
        let pos_thw = i32_tensor_from_slice(&self.ctx, &[3, 1, s as i64], &pos_3)?;
        let embeds = self.model.embed(&self.ctx, input_ids, 1, s)?;
        self.prefill_from_embeds(seq_id, input_ids, embeds, &pos_thw, s as i32)
    }

    /// Prefills a multimodal prompt by splicing `visual_embeds: [N_vis, H]` into positions where
    /// `input_ids[i] == image_token_id` with explicit 3D MRoPE positions `pos_thw: [3, 1, S]`.
    pub fn prefill_multimodal(
        &mut self,
        seq_id: u64,
        input_ids: &[u32],
        visual_embeds: &DenseTensor,
        image_token_id: u32,
        pos_thw: &DenseTensor,
        next_rope_pos: i32,
    ) -> ServeResult<DenseTensor> {
        let s = input_ids.len();
        let h = self.model.config.text_config.hidden_size;
        let text_embeds = self.model.embed(&self.ctx, input_ids, 1, s)?;
        let mut emb_host = text_embeds.to_f32_vec(&self.ctx)?;
        let vis_host = visual_embeds.to_f32_vec(&self.ctx)?;
        let n_vis = visual_embeds.dims()[0];
        let mut vis_idx = 0usize;
        for (i, &tid) in input_ids.iter().enumerate() {
            if tid == image_token_id {
                if vis_idx >= n_vis {
                    return Err(ServeError::InvalidConfig {
                        reason: "more image_token_id placeholders than visual_embeds rows",
                    });
                }
                emb_host[i * h..(i + 1) * h]
                    .copy_from_slice(&vis_host[vis_idx * h..(vis_idx + 1) * h]);
                vis_idx += 1;
            }
        }
        let merged = DenseTensor::from_f32_slice(&self.ctx, &[1, s as i64, h as i64], &emb_host)?;
        self.prefill_from_embeds(seq_id, input_ids, merged, pos_thw, next_rope_pos)
    }

    fn prefill_from_embeds(
        &mut self,
        seq_id: u64,
        input_ids: &[u32],
        embeds: DenseTensor,
        pos_thw: &DenseTensor,
        next_rope_pos: i32,
    ) -> ServeResult<DenseTensor> {
        let s = input_ids.len();
        let h_dim = self.model.config.text_config.hidden_size;
        self.cache.init_sequence(&self.ctx, seq_id)?;
        let slots = self.cache.allocate_slots(seq_id, s)?;
        let slot_t = i32_tensor_from_slice(&self.ctx, &[s as i64], &slots)?;
        let cu_seqlens = i32_tensor_from_slice(&self.ctx, &[2], &[0, s as i32])?;

        let mut hidden = embeds;
        for layer_idx in 0..self.model.layers.len() {
            let layer = &self.model.layers[layer_idx];
            let normed = qwen35_rmsnorm_zero_centered(
                &self.ctx,
                &hidden,
                &layer.input_layernorm,
                layer.eps,
            )?;
            let attn_delta = match &layer.mixer {
                Qwen35TokenMixer::Linear(gdn) => {
                    let lin_idx = self.cache.layer_to_linear_idx[layer_idx].unwrap();
                    let seq = self.cache.sequences.get_mut(&seq_id).unwrap();
                    let st = &mut seq.deltanet_states[lin_idx];
                    gdn.forward_with_state(&self.ctx, &normed, &mut st.conv_state, &mut st.rec_state)?
                }
                Qwen35TokenMixer::Full(attn) => {
                    let full_idx = self.cache.layer_to_full_idx[layer_idx].unwrap();
                    let proj = attn.project_qkv_gate(&self.ctx, &normed, pos_thw)?;
                    let q_shd = permute_nd(&self.ctx, &proj.q, &[0, 2, 1, 3])?
                        .reshape(&[s as i64, attn.num_heads as i64, attn.head_dim as i64])?;
                    let k_shd = permute_nd(&self.ctx, &proj.k, &[0, 2, 1, 3])?
                        .reshape(&[s as i64, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                    let v_shd = permute_nd(&self.ctx, &proj.v, &[0, 2, 1, 3])?
                        .reshape(&[s as i64, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                    self.cache.full_kv_pools[full_idx]
                        .scatter(&self.ctx, &k_shd, &v_shd, &slot_t)?;
                    let vparams = VarlenFlashAttnParams::causal(attn.head_dim);
                    let (attn_out, _) = flash_attn_varlen(
                        &self.ctx,
                        &q_shd,
                        &k_shd,
                        &v_shd,
                        &cu_seqlens,
                        &cu_seqlens,
                        &vparams,
                    )?;
                    let attn_bshd = attn_out
                        .reshape(&[1, s as i64, (attn.num_heads * attn.head_dim) as i64])?;
                    attn.finish_gated_output(&self.ctx, &attn_bshd, proj.gate.as_ref())?
                }
            };
            hidden = layer.forward_mlp_residual(&self.ctx, &hidden, &attn_delta)?;
        }

        // Prefill MTP KV cache for positions `0..s-1` (each position `t` pairs `hidden[t]` with `embed(ids[t+1])`)
        if self.cache.mtp_kv_pool.is_some() && self.model.mtp.is_some() && s >= 2 {
            let mtp_s = s - 1;
            let mtp_slots = self.cache.allocate_mtp_slots(seq_id, mtp_s)?;
            let mtp_slot_t = i32_tensor_from_slice(&self.ctx, &[mtp_s as i64], &mtp_slots)?;
            let next_embeds = self.model.embed(&self.ctx, &input_ids[1..], 1, mtp_s)?;
            let prev_h = slice_dim(&self.ctx, &hidden, 1, 0, mtp_s)?;
            let mtp_pos = slice_dim(&self.ctx, pos_thw, 2, 0, mtp_s)?;
            let mtp_head = self.model.mtp.as_ref().unwrap();
            let mtp_in = mtp_head.fuse_inputs(&self.ctx, &next_embeds, &prev_h)?;
            let mtp_norm = qwen35_rmsnorm_zero_centered(
                &self.ctx,
                &mtp_in,
                &mtp_head.layer.input_layernorm,
                mtp_head.layer.eps,
            )?;
            if let Qwen35TokenMixer::Full(attn) = &mtp_head.layer.mixer {
                let proj = attn.project_qkv_gate(&self.ctx, &mtp_norm, &mtp_pos)?;
                let k_shd = permute_nd(&self.ctx, &proj.k, &[0, 2, 1, 3])?
                    .reshape(&[mtp_s as i64, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                let v_shd = permute_nd(&self.ctx, &proj.v, &[0, 2, 1, 3])?
                    .reshape(&[mtp_s as i64, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                if let Some(pool) = self.cache.mtp_kv_pool.as_mut() {
                    pool.scatter(&self.ctx, &k_shd, &v_shd, &mtp_slot_t)?;
                }
            }
        }

        let last_h = slice_dim(&self.ctx, &hidden, 1, s - 1, s)?; // [1, 1, H]
        {
            let seq = self.cache.sequences.get_mut(&seq_id).unwrap();
            seq.next_rope_pos = next_rope_pos;
            seq.last_hidden = Some(last_h.clone());
        }
        let logits_3d = self.model.project_logits(&self.ctx, &last_h)?; // [1, 1, vocab]
        let vocab = logits_3d.dims()[2];
        let _ = h_dim;
        Ok(logits_3d.reshape(&[vocab as i64])?)
    }

    /// Executes ONE continuous-batching decode step across `seq_ids` (1 token per sequence) using
    /// fused Zero-Inverse-Rotation `turboquant_paged_attention_splitk` (or standard PagedAttention).
    /// Returns logits `[B, vocab]` (`F32`).
    pub fn decode_step_batch(
        &mut self,
        seq_ids: &[u64],
        token_ids: &[u32],
    ) -> ServeResult<DenseTensor> {
        let b = seq_ids.len();
        if b == 0 || token_ids.len() != b {
            return Err(ServeError::InvalidConfig {
                reason: "decode_step_batch requires non-empty seq_ids matching token_ids length",
            });
        }

        // Allocate 1 new physical KV slot per sequence and gather 3D MRoPE positions
        let mut slots = Vec::with_capacity(b);
        let mut pos_vals = Vec::with_capacity(b);
        for &sid in seq_ids {
            let s_vec = self.cache.allocate_slots(sid, 1)?;
            slots.push(s_vec[0]);
            let seq = self.cache.sequences.get_mut(&sid).unwrap();
            pos_vals.push(seq.next_rope_pos);
            seq.next_rope_pos += 1;
        }
        let slot_t = i32_tensor_from_slice(&self.ctx, &[b as i64], &slots)?;
        let mut pos_3 = Vec::with_capacity(3 * b);
        for _ in 0..3 {
            pos_3.extend_from_slice(&pos_vals);
        }
        let pos_thw = i32_tensor_from_slice(&self.ctx, &[3, b as i64, 1], &pos_3)?;
        let (block_tables, context_lens, max_ctx) =
            self.cache.build_batch_tables(&self.ctx, seq_ids)?;
        let num_splits = self.resolve_splits(max_ctx);

        let mut hidden = self.model.embed(&self.ctx, token_ids, b, 1)?; // [B, 1, H]

        for layer_idx in 0..self.model.layers.len() {
            let layer = &self.model.layers[layer_idx];
            let normed = qwen35_rmsnorm_zero_centered(
                &self.ctx,
                &hidden,
                &layer.input_layernorm,
                layer.eps,
            )?;
            let attn_delta = match &layer.mixer {
                Qwen35TokenMixer::Linear(gdn) => {
                    let lin_idx = self.cache.layer_to_linear_idx[layer_idx].unwrap();
                    if b == 1 {
                        let seq = self.cache.sequences.get_mut(&seq_ids[0]).unwrap();
                        let st = &mut seq.deltanet_states[lin_idx];
                        gdn.forward_with_state(&self.ctx, &normed, &mut st.conv_state, &mut st.rec_state)?
                    } else {
                        // Stack batch DeltaNet states -> single batched GEMM + GPU conv/recurrence -> scatter back
                        let conv_refs: Vec<&DenseTensor> = seq_ids
                            .iter()
                            .map(|sid| &self.cache.sequences[sid].deltanet_states[lin_idx].conv_state)
                            .collect();
                        let rec_refs: Vec<&DenseTensor> = seq_ids
                            .iter()
                            .map(|sid| &self.cache.sequences[sid].deltanet_states[lin_idx].rec_state)
                            .collect();
                        let mut b_conv = cat_dim(&self.ctx, &conv_refs, 0)?;
                        let mut b_rec = cat_dim(&self.ctx, &rec_refs, 0)?;
                        let out = gdn.forward_with_state(&self.ctx, &normed, &mut b_conv, &mut b_rec)?;
                        for (bi, &sid) in seq_ids.iter().enumerate() {
                            let c_i = slice_dim(&self.ctx, &b_conv, 0, bi, bi + 1)?;
                            let r_i = slice_dim(&self.ctx, &b_rec, 0, bi, bi + 1)?;
                            let seq = self.cache.sequences.get_mut(&sid).unwrap();
                            seq.deltanet_states[lin_idx].conv_state = c_i;
                            seq.deltanet_states[lin_idx].rec_state = r_i;
                        }
                        out
                    }
                }
                Qwen35TokenMixer::Full(attn) => {
                    let full_idx = self.cache.layer_to_full_idx[layer_idx].unwrap();
                    let proj = attn.project_qkv_gate(&self.ctx, &normed, &pos_thw)?;
                    // proj.q: [B, H_q, 1, D] -> [B, H_q, D]; k/v: [B, H_kv, 1, D] -> [B, H_kv, D]
                    let q_bhd = proj.q.reshape(&[b as i64, attn.num_heads as i64, attn.head_dim as i64])?;
                    let k_bhd = proj.k.reshape(&[b as i64, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                    let v_bhd = proj.v.reshape(&[b as i64, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                    self.cache.full_kv_pools[full_idx]
                        .scatter(&self.ctx, &k_bhd, &v_bhd, &slot_t)?;
                    let (attn_out, _) = self.cache.full_kv_pools[full_idx].paged_attention(
                        &self.ctx,
                        &q_bhd,
                        &block_tables,
                        &context_lens,
                        num_splits,
                    )?;
                    let attn_b1hd = attn_out
                        .reshape(&[b as i64, 1, (attn.num_heads * attn.head_dim) as i64])?;
                    attn.finish_gated_output(&self.ctx, &attn_b1hd, proj.gate.as_ref())?
                }
            };
            hidden = layer.forward_mlp_residual(&self.ctx, &hidden, &attn_delta)?;
        }

        // Record each sequence's latest pre-final-norm hidden state
        if b == 1 {
            if let Some(seq) = self.cache.sequences.get_mut(&seq_ids[0]) {
                seq.last_hidden = Some(hidden.clone());
            }
        } else {
            for (bi, &sid) in seq_ids.iter().enumerate() {
                let hi = slice_dim(&self.ctx, &hidden, 0, bi, bi + 1)?;
                if let Some(seq) = self.cache.sequences.get_mut(&sid) {
                    seq.last_hidden = Some(hi);
                }
            }
        }

        let logits = self.model.project_logits(&self.ctx, &hidden)?; // [B, 1, vocab]
        let vocab = logits.dims()[2];
        Ok(logits.reshape(&[b as i64, vocab as i64])?)
    }

    /// Runs the 1-step MTP drafter (`mtp.*`) to propose `draft_token` given `current_token` and
    /// `seq_id`'s cached `last_hidden`, updating MTP's own TurboQuant Paged KV cache.
    fn draft_mtp_token(&mut self, seq_id: u64, current_token: u32) -> ServeResult<u32> {
        let mtp = self
            .model
            .mtp
            .as_ref()
            .ok_or(ServeError::InvalidConfig { reason: "MTP weights not loaded" })?;
        let (prev_hidden, mtp_pos) = {
            let seq = self
                .cache
                .sequences
                .get(&seq_id)
                .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in draft_mtp_token" })?;
            let lh = seq
                .last_hidden
                .as_ref()
                .ok_or(ServeError::InvalidConfig { reason: "missing last_hidden for MTP draft" })?
                .clone();
            (lh, seq.next_rope_pos.saturating_sub(1))
        };
        let next_embed = self.model.embed(&self.ctx, &[current_token], 1, 1)?;
        let mtp_in = mtp.fuse_inputs(&self.ctx, &next_embed, &prev_hidden)?; // [1, 1, H]
        let mtp_slots = self.cache.allocate_mtp_slots(seq_id, 1)?;
        let mtp_slot_t = i32_tensor_from_slice(&self.ctx, &[1], &mtp_slots)?;
        let pos_thw = i32_tensor_from_slice(&self.ctx, &[3, 1, 1], &[mtp_pos, mtp_pos, mtp_pos])?;
        let (bt, cl, max_ctx) = self.cache.build_mtp_table(&self.ctx, seq_id)?;
        let num_splits = self.resolve_splits(max_ctx);

        let normed = qwen35_rmsnorm_zero_centered(
            &self.ctx,
            &mtp_in,
            &mtp.layer.input_layernorm,
            mtp.layer.eps,
        )?;
        let attn_delta = match &mtp.layer.mixer {
            Qwen35TokenMixer::Full(attn) => {
                let proj = attn.project_qkv_gate(&self.ctx, &normed, &pos_thw)?;
                let q_bhd = proj.q.reshape(&[1, attn.num_heads as i64, attn.head_dim as i64])?;
                let k_bhd = proj.k.reshape(&[1, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                let v_bhd = proj.v.reshape(&[1, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                let pool = self
                    .cache
                    .mtp_kv_pool
                    .as_mut()
                    .ok_or(ServeError::InvalidConfig { reason: "MTP KV pool not allocated" })?;
                pool.scatter(&self.ctx, &k_bhd, &v_bhd, &mtp_slot_t)?;
                let (attn_out, _) = pool.paged_attention(&self.ctx, &q_bhd, &bt, &cl, num_splits)?;
                let attn_b1hd = attn_out.reshape(&[1, 1, (attn.num_heads * attn.head_dim) as i64])?;
                attn.finish_gated_output(&self.ctx, &attn_b1hd, proj.gate.as_ref())?
            }
            Qwen35TokenMixer::Linear(_) => {
                return Err(ServeError::InvalidConfig { reason: "MTP layer must be FullAttention" });
            }
        };
        let mtp_h = mtp.layer.forward_mlp_residual(&self.ctx, &mtp_in, &attn_delta)?;
        let mtp_normed = mtp.final_norm(&self.ctx, &mtp_h)?;
        let logits = self.model.project_lm_head_raw(&self.ctx, &mtp_normed)?;
        let logits_vec = logits.to_f32_vec(&self.ctx)?;
        Ok(argmax_f32(&logits_vec))
    }

    /// Executes 1-step lossless greedy MTP speculative decoding for `seq_id`:
    /// 1. Drafts `draft_tok` via `mtp.*`.
    /// 2. Verifies `[current_token, draft_tok]` in ONE batched 2-token forward pass through all 32
    ///    layers (batched GEMMs + causal `B=2` TurboQuant PagedAttention, capturing exact post-`current_token`
    ///    DeltaNet states for zero-recompute rollback!).
    /// 3. If `argmax(verify_logits[0]) == draft_tok`: accepts BOTH `[draft_tok, bonus_tok]`!
    ///    Else: rewinds Full-Attn KV pages by 1, restores post-`current_token` DeltaNet states,
    ///    and emits exact target `[target_tok]`.
    /// Returns `(emitted_tokens, accepted_draft)`.
    pub fn decode_step_mtp(
        &mut self,
        seq_id: u64,
        current_token: u32,
    ) -> ServeResult<(Vec<u32>, bool)> {
        let draft_tok = self.draft_mtp_token(seq_id, current_token)?;

        let (start_kv_len, start_rope_pos) = {
            let seq = self
                .cache
                .sequences
                .get(&seq_id)
                .ok_or(ServeError::InvalidConfig { reason: "unknown seq_id in decode_step_mtp" })?;
            (seq.kv_seq_len, seq.next_rope_pos)
        };

        // Allocate 2 KV slots for [current_token, draft_tok]
        let slots = self.cache.allocate_slots(seq_id, 2)?;
        let slot_t = i32_tensor_from_slice(&self.ctx, &[2], &slots)?;
        let p0 = start_rope_pos;
        let p1 = start_rope_pos + 1;
        let pos_thw = i32_tensor_from_slice(&self.ctx, &[3, 1, 2], &[p0, p1, p0, p1, p0, p1])?;
        let (bt, cl, max_ctx) =
            self.cache.build_single_seq_causal_tables(&self.ctx, seq_id, start_kv_len, 2)?;
        let num_splits = self.resolve_splits(max_ctx);

        let mut hidden = self.model.embed(&self.ctx, &[current_token, draft_tok], 1, 2)?; // [1, 2, H]
        let n_lin = self.cache.num_linear_layers();
        let mut post_tok0_deltanet: Vec<Option<DeltaNetLayerState>> = (0..n_lin).map(|_| None).collect();

        for layer_idx in 0..self.model.layers.len() {
            let layer: &Qwen35DecoderLayer = &self.model.layers[layer_idx];
            let normed = qwen35_rmsnorm_zero_centered(
                &self.ctx,
                &hidden,
                &layer.input_layernorm,
                layer.eps,
            )?;
            let attn_delta = match &layer.mixer {
                Qwen35TokenMixer::Linear(gdn) => {
                    // Advance token 0 -> capture exact post-token-0 DeltaNet snapshot -> advance token 1
                    let lin_idx = self.cache.layer_to_linear_idx[layer_idx].unwrap();
                    let n_t0 = slice_dim(&self.ctx, &normed, 1, 0, 1)?;
                    let n_t1 = slice_dim(&self.ctx, &normed, 1, 1, 2)?;
                    let out0 = {
                        let seq = self.cache.sequences.get_mut(&seq_id).unwrap();
                        let st = &mut seq.deltanet_states[lin_idx];
                        let o0 = gdn.forward_with_state(&self.ctx, &n_t0, &mut st.conv_state, &mut st.rec_state)?;
                        post_tok0_deltanet[lin_idx] = Some(st.deep_clone(&self.ctx)?);
                        o0
                    };
                    let out1 = {
                        let seq = self.cache.sequences.get_mut(&seq_id).unwrap();
                        let st = &mut seq.deltanet_states[lin_idx];
                        gdn.forward_with_state(&self.ctx, &n_t1, &mut st.conv_state, &mut st.rec_state)?
                    };
                    cat_dim(&self.ctx, &[&out0, &out1], 1)?
                }
                Qwen35TokenMixer::Full(attn) => {
                    let full_idx = self.cache.layer_to_full_idx[layer_idx].unwrap();
                    let proj = attn.project_qkv_gate(&self.ctx, &normed, &pos_thw)?;
                    // [1, H, 2, D] -> permute [0, 2, 1, 3] -> [2, H, D]
                    let q_2hd = permute_nd(&self.ctx, &proj.q, &[0, 2, 1, 3])?
                        .reshape(&[2, attn.num_heads as i64, attn.head_dim as i64])?;
                    let k_2hd = permute_nd(&self.ctx, &proj.k, &[0, 2, 1, 3])?
                        .reshape(&[2, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                    let v_2hd = permute_nd(&self.ctx, &proj.v, &[0, 2, 1, 3])?
                        .reshape(&[2, attn.num_kv_heads as i64, attn.head_dim as i64])?;
                    self.cache.full_kv_pools[full_idx]
                        .scatter(&self.ctx, &k_2hd, &v_2hd, &slot_t)?;
                    // Exact causal B=2 paged attention: query 0 sees start_kv_len+1, query 1 sees start_kv_len+2!
                    let (attn_out, _) = self.cache.full_kv_pools[full_idx].paged_attention(
                        &self.ctx,
                        &q_2hd,
                        &bt,
                        &cl,
                        num_splits,
                    )?;
                    let attn_12hd = attn_out
                        .reshape(&[1, 2, (attn.num_heads * attn.head_dim) as i64])?;
                    attn.finish_gated_output(&self.ctx, &attn_12hd, proj.gate.as_ref())?
                }
            };
            hidden = layer.forward_mlp_residual(&self.ctx, &hidden, &attn_delta)?;
        }

        let logits = self.model.project_logits(&self.ctx, &hidden)?; // [1, 2, vocab]
        let vocab = logits.dims()[2];
        let logits_vec = logits.to_f32_vec(&self.ctx)?;
        let tok0_target = argmax_f32(&logits_vec[0..vocab]);
        let tok1_bonus = argmax_f32(&logits_vec[vocab..2 * vocab]);

        if tok0_target == draft_tok {
            // ACCEPTED! Both `draft_tok` and `tok1_bonus` are exact target-distribution tokens!
            // Keep MTP's own KV cache gap-free by scattering `(hidden[0], draft_tok)` at `start_rope_pos`.
            let h0 = slice_dim(&self.ctx, &hidden, 1, 0, 1)?;
            let h1 = slice_dim(&self.ctx, &hidden, 1, 1, 2)?;
            self.append_mtp_kv_only(seq_id, &h0, draft_tok, start_rope_pos)?;
            let seq = self.cache.sequences.get_mut(&seq_id).unwrap();
            seq.next_rope_pos = start_rope_pos + 2;
            seq.last_hidden = Some(h1);
            Ok((vec![draft_tok, tok1_bonus], true))
        } else {
            // REJECTED! Roll back KV pages from start+2 -> start+1 AND restore exact post-token-0 DeltaNet states!
            self.cache.rewind_kv_len(seq_id, start_kv_len + 1)?;
            let h0 = slice_dim(&self.ctx, &hidden, 1, 0, 1)?;
            let seq = self.cache.sequences.get_mut(&seq_id).unwrap();
            seq.deltanet_states = post_tok0_deltanet
                .into_iter()
                .map(|o| o.unwrap())
                .collect();
            seq.next_rope_pos = start_rope_pos + 1;
            seq.last_hidden = Some(h0);
            Ok((vec![tok0_target], false))
        }
    }

    /// Appends one `(prev_hidden, next_token)` entry into MTP's paged KV cache without running lm_head
    /// (keeps MTP KV cache causally gap-free when a 1-step draft is accepted).
    fn append_mtp_kv_only(
        &mut self,
        seq_id: u64,
        prev_hidden: &DenseTensor,
        next_token: u32,
        mtp_pos: i32,
    ) -> ServeResult<()> {
        let Some(mtp) = self.model.mtp.as_ref() else {
            return Ok(());
        };
        if self.cache.mtp_kv_pool.is_none() {
            return Ok(());
        }
        let next_embed = self.model.embed(&self.ctx, &[next_token], 1, 1)?;
        let mtp_in = mtp.fuse_inputs(&self.ctx, &next_embed, prev_hidden)?;
        let mtp_slots = self.cache.allocate_mtp_slots(seq_id, 1)?;
        let mtp_slot_t = i32_tensor_from_slice(&self.ctx, &[1], &mtp_slots)?;
        let pos_thw = i32_tensor_from_slice(&self.ctx, &[3, 1, 1], &[mtp_pos, mtp_pos, mtp_pos])?;
        let normed = qwen35_rmsnorm_zero_centered(
            &self.ctx,
            &mtp_in,
            &mtp.layer.input_layernorm,
            mtp.layer.eps,
        )?;
        if let Qwen35TokenMixer::Full(attn) = &mtp.layer.mixer {
            let proj = attn.project_qkv_gate(&self.ctx, &normed, &pos_thw)?;
            let k_bhd = proj.k.reshape(&[1, attn.num_kv_heads as i64, attn.head_dim as i64])?;
            let v_bhd = proj.v.reshape(&[1, attn.num_kv_heads as i64, attn.head_dim as i64])?;
            if let Some(pool) = self.cache.mtp_kv_pool.as_mut() {
                pool.scatter(&self.ctx, &k_bhd, &v_bhd, &mtp_slot_t)?;
            }
        }
        Ok(())
    }

    /// End-to-end single-sequence generation with full prefill/decode/compression/MTP telemetry.
    pub fn generate(
        &mut self,
        seq_id: u64,
        prompt_ids: &[u32],
        sampling: &Qwen35SamplingConfig,
    ) -> ServeResult<(Vec<u32>, Qwen35GenTelemetry)> {
        let t_pre = Instant::now();
        let first_logits = self.prefill(seq_id, prompt_ids)?;
        let first_vec = first_logits.to_f32_vec(&self.ctx)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let mut rng_state = sampling.seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_tok = sample_token(&first_vec, sampling.temperature, sampling.top_p, &mut rng_state);
        let mut generated = Vec::with_capacity(sampling.max_new_tokens);
        if sampling.max_new_tokens > 0 {
            generated.push(next_tok);
        }

        let use_mtp = sampling.use_mtp
            && sampling.temperature <= 0.0
            && self.model.mtp.is_some()
            && self.cache.mtp_kv_pool.is_some();
        let mut mtp_drafted = 0usize;
        let mut mtp_accepted = 0usize;

        let t_dec = Instant::now();
        while generated.len() < sampling.max_new_tokens {
            if sampling.eos_token_ids.contains(&next_tok) {
                break;
            }
            if use_mtp && generated.len() + 1 < sampling.max_new_tokens {
                mtp_drafted += 1;
                let (emitted, accepted) = self.decode_step_mtp(seq_id, next_tok)?;
                if accepted {
                    mtp_accepted += 1;
                }
                for tok in emitted {
                    next_tok = tok;
                    if generated.len() < sampling.max_new_tokens {
                        generated.push(tok);
                    }
                    if sampling.eos_token_ids.contains(&tok) {
                        break;
                    }
                }
            } else {
                let logits = self.decode_step_batch(&[seq_id], &[next_tok])?;
                let lvec = logits.to_f32_vec(&self.ctx)?;
                next_tok = sample_token(&lvec, sampling.temperature, sampling.top_p, &mut rng_state);
                generated.push(next_tok);
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tokens = generated.len().saturating_sub(1);
        let mem = self.cache.memory_stats();

        let telemetry = Qwen35GenTelemetry {
            kv_mode: mem.kv_mode,
            prefill_tokens: prompt_ids.len(),
            decode_tokens,
            prefill_ms,
            decode_ms,
            prefill_tok_s: if prefill_ms > 0.0 {
                (prompt_ids.len() as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            },
            decode_tok_s: if decode_ms > 0.0 {
                (decode_tokens as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            },
            weight_bytes: self.model.weight_bytes(),
            kv_pool_allocated_bytes: mem.kv_pool_allocated_bytes,
            kv_active_used_bytes: mem.kv_active_used_bytes,
            kv_bf16_equiv_used_bytes: mem.kv_bf16_equiv_used_bytes,
            kv_compression_ratio: mem.kv_compression_ratio,
            deltanet_state_bytes: mem.deltanet_state_bytes,
            mtp_drafted,
            mtp_accepted,
            mtp_acceptance_rate: if mtp_drafted > 0 {
                (mtp_accepted as f64) / (mtp_drafted as f64)
            } else {
                0.0
            },
        };
        Ok((generated, telemetry))
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        self.cache.free_sequence(seq_id);
    }

    pub fn memory_stats(&self) -> HybridMemoryStats {
        self.cache.memory_stats()
    }
}

#[inline]
fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[inline]
fn next_u64_sm(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn sample_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 1e-6 || logits.is_empty() {
        return argmax_f32(logits);
    }
    let inv_t = 1.0 / temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum_p: f32 = probs.iter().map(|&(_, p)| p).sum();
    if !sum_p.is_finite() || sum_p <= 0.0 {
        return argmax_f32(logits);
    }
    for (_, p) in &mut probs {
        *p /= sum_p;
    }
    if top_p < 1.0 {
        probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }
    let u = ((next_u64_sm(rng) >> 40) as f32) / ((1u32 << 24) as f32);
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            return idx as u32;
        }
    }
    probs.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
}
