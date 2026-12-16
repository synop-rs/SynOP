//! Track B2 — H-Net (Dynamic Chunking Hierarchical Network, Gu & Hwang 2025):
//! Tokenizer-free end-to-end byte-level architecture combining:
//! 1. Fine-grained byte encoder (`Arc<dyn SequenceMixer>`: LinearAttention KDA/GDN or SSM)
//! 2. Cosine-similarity [`DynamicChunkRouter`] (`p_t = 0.5 * (1 - cos(q_t, k_{t-1}))`)
//! 3. Zero-padding ragged chunk compression (`[B, S, D_byte] -> packed [total_chunks, D_main]` + `cu_seqlens`)
//! 4. Main hierarchical backbone executing **Track A1 Layer 1 `flash_attn_varlen`** directly on the
//!    packed ragged chunks with ZERO padding waste across heterogeneous batch chunk counts!
//! 5. Boundary-weighted EMA smoothing + straight-through confidence-weighted residual [`DeChunkLayer`]
//! 6. Fine-grained byte decoder (`Arc<dyn SequenceMixer>`) -> `[B, S, D_byte]` + `PORT_CHUNK_RATIOS`!

use std::sync::Arc;

use synop_compute::{
    add, flash_attn_varlen, i32_tensor_from_slice, swiglu, ComputeContext, ComputeError,
    ComputeResult, DenseTensor, VarlenFlashAttnParams,
};

use crate::layers::{Embedding, Linear, RmsNorm, SplitMix64};
use crate::linear_attn::{
    HybridSequenceBlock, LinearAttention, LinearAttentionConfig, LinearAttentionVariant,
    SequenceMixer,
};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// Configuration for an [`HNetBlock`] hierarchical dynamic-chunking stage.
#[derive(Clone, Copy, Debug)]
pub struct HNetConfig {
    pub d_byte: usize,
    pub d_main: usize,
    pub n_main_heads: usize,
    pub n_main_kv_heads: usize,
    pub d_ff_byte: usize,
    pub d_ff_main: usize,
    /// Cosine dissimilarity boundary threshold in `(0, 1)` (default `0.5`).
    pub boundary_threshold: f32,
    pub norm_eps: f32,
}

impl HNetConfig {
    pub fn byte_level_default(d_byte: usize, d_main: usize, n_main_heads: usize) -> Self {
        Self {
            d_byte,
            d_main,
            n_main_heads,
            n_main_kv_heads: n_main_heads,
            d_ff_byte: d_byte * 2,
            d_ff_main: d_main * 2,
            boundary_threshold: 0.5,
            norm_eps: 1e-6,
        }
    }
}

/// Dynamic cosine-similarity boundary router (`p_t = 0.5 * (1 - cos(q_t, k_{t-1}))`).
pub struct DynamicChunkRouter {
    pub wq: Linear,
    pub wk: Linear,
    pub threshold: f32,
}

impl DynamicChunkRouter {
    pub fn new(
        ctx: &ComputeContext,
        d_byte: usize,
        threshold: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            wq: Linear::new(ctx, d_byte, d_byte, rng)?,
            wk: Linear::new(ctx, d_byte, d_byte, rng)?,
            threshold: threshold.clamp(0.01, 0.99),
        })
    }

    /// Computes boundary probabilities `p[b][t]` and boolean chunk-start masks `b[b][t]`
    /// (with `b[b][0] = true` always guaranteed).
    pub fn route(
        &self,
        ctx: &ComputeContext,
        h: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(Vec<f32>, Vec<bool>)> {
        let hd = h.dims();
        let (b, s, d) = (hd[0], hd[1], hd[2]);
        let q = self.wq.forward_infer_with_overlay(
            ctx,
            h,
            &join_param_path(prefix, "router_q"),
            overlay,
        )?;
        let k = self.wk.forward_infer_with_overlay(
            ctx,
            h,
            &join_param_path(prefix, "router_k"),
            overlay,
        )?;
        let qv = q.to_f32_vec(ctx)?;
        let kv = k.to_f32_vec(ctx)?;

        let mut probs = vec![1.0f32; b * s];
        let mut mask = vec![false; b * s];
        for bi in 0..b {
            mask[bi * s] = true; // Position 0 always starts the first chunk
            probs[bi * s] = 1.0;
            for t in 1..s {
                let q_off = (bi * s + t) * d;
                let k_off = (bi * s + (t - 1)) * d;
                let mut dot = 0.0f32;
                let mut nq = 0.0f32;
                let mut nk = 0.0f32;
                for di in 0..d {
                    let qi = qv[q_off + di];
                    let ki = kv[k_off + di];
                    dot += qi * ki;
                    nq += qi * qi;
                    nk += ki * ki;
                }
                let cos = dot / ((nq.sqrt() * nk.sqrt()) + 1e-6);
                let p = (0.5 * (1.0 - cos)).clamp(0.0, 1.0);
                probs[bi * s + t] = p;
                mask[bi * s + t] = p >= self.threshold;
            }
        }
        Ok((probs, mask))
    }
}

impl Module for DynamicChunkRouter {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.wq.param_refs();
        v.extend(self.wk.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.wq.param_muts();
        v.extend(self.wk.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.wq.named_parameters(&join_param_path(prefix, "router_q"));
        v.extend(self.wk.named_parameters(&join_param_path(prefix, "router_k")));
        v
    }
}

/// Ragged Main Backbone Layer operating directly on packed variable-length chunks
/// `[total_chunks, d_main]` using Track A1's zero-padding Layer 1 **`flash_attn_varlen`**!
pub struct HNetRaggedBackbone {
    pub norm1: RmsNorm,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub norm2: RmsNorm,
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl HNetRaggedBackbone {
    pub fn new(
        ctx: &ComputeContext,
        d_main: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        norm_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_main == 0 || n_heads == 0 || n_kv_heads == 0 || d_main % n_heads != 0 || n_heads % n_kv_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "HNetRaggedBackbone invalid head dimensions",
            ));
        }
        let head_dim = d_main / n_heads;
        let kv_dim = n_kv_heads * head_dim;
        Ok(Self {
            norm1: RmsNorm::new(ctx, d_main, norm_eps)?,
            wq: Linear::new(ctx, d_main, d_main, rng)?,
            wk: Linear::new(ctx, d_main, kv_dim, rng)?,
            wv: Linear::new(ctx, d_main, kv_dim, rng)?,
            wo: Linear::new(ctx, d_main, d_main, rng)?,
            norm2: RmsNorm::new(ctx, d_main, norm_eps)?,
            w_gate: Linear::new(ctx, d_main, d_ff, rng)?,
            w_up: Linear::new(ctx, d_main, d_ff, rng)?,
            w_down: Linear::new(ctx, d_ff, d_main, rng)?,
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }

    /// Runs zero-padding causal `flash_attn_varlen` + SwiGLU FFN on packed `[total_chunks, d_main]`.
    pub fn forward_ragged(
        &self,
        ctx: &ComputeContext,
        packed: &DenseTensor,
        cu_seqlens: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let total_tok = packed.dims()[0];
        let d_main = packed.dims()[1];
        let h1 = self.norm1.forward_infer_with_overlay(
            ctx,
            packed,
            &join_param_path(prefix, "norm1"),
            overlay,
        )?;
        let q = self
            .wq
            .forward_infer_with_overlay(ctx, &h1, &join_param_path(prefix, "q_proj"), overlay)?
            .reshape(&[total_tok as i64, self.n_heads as i64, self.head_dim as i64])?;
        let k = self
            .wk
            .forward_infer_with_overlay(ctx, &h1, &join_param_path(prefix, "k_proj"), overlay)?
            .reshape(&[total_tok as i64, self.n_kv_heads as i64, self.head_dim as i64])?;
        let v = self
            .wv
            .forward_infer_with_overlay(ctx, &h1, &join_param_path(prefix, "v_proj"), overlay)?
            .reshape(&[total_tok as i64, self.n_kv_heads as i64, self.head_dim as i64])?;

        let params = VarlenFlashAttnParams::causal(self.head_dim);
        let (attn_out, _lse) =
            flash_attn_varlen(ctx, &q, &k, &v, cu_seqlens, cu_seqlens, &params)?;
        let flat = attn_out.reshape(&[total_tok as i64, d_main as i64])?;
        let o = self.wo.forward_infer_with_overlay(
            ctx,
            &flat,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;
        let res1 = add(ctx, packed, &o)?;

        let h2 = self.norm2.forward_infer_with_overlay(
            ctx,
            &res1,
            &join_param_path(prefix, "norm2"),
            overlay,
        )?;
        let g = self.w_gate.forward_infer_with_overlay(
            ctx,
            &h2,
            &join_param_path(prefix, "w_gate"),
            overlay,
        )?;
        let u = self.w_up.forward_infer_with_overlay(
            ctx,
            &h2,
            &join_param_path(prefix, "w_up"),
            overlay,
        )?;
        let act = swiglu(ctx, &g, &u)?;
        let down = self.w_down.forward_infer_with_overlay(
            ctx,
            &act,
            &join_param_path(prefix, "w_down"),
            overlay,
        )?;
        add(ctx, &res1, &down)
    }
}

impl Module for HNetRaggedBackbone {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.norm1.param_refs();
        v.extend(self.wq.param_refs());
        v.extend(self.wk.param_refs());
        v.extend(self.wv.param_refs());
        v.extend(self.wo.param_refs());
        v.extend(self.norm2.param_refs());
        v.extend(self.w_gate.param_refs());
        v.extend(self.w_up.param_refs());
        v.extend(self.w_down.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.norm1.param_muts();
        v.extend(self.wq.param_muts());
        v.extend(self.wk.param_muts());
        v.extend(self.wv.param_muts());
        v.extend(self.wo.param_muts());
        v.extend(self.norm2.param_muts());
        v.extend(self.w_gate.param_muts());
        v.extend(self.w_up.param_muts());
        v.extend(self.w_down.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.norm1.named_parameters(&join_param_path(prefix, "norm1"));
        v.extend(self.wq.named_parameters(&join_param_path(prefix, "q_proj")));
        v.extend(self.wk.named_parameters(&join_param_path(prefix, "k_proj")));
        v.extend(self.wv.named_parameters(&join_param_path(prefix, "v_proj")));
        v.extend(self.wo.named_parameters(&join_param_path(prefix, "o_proj")));
        v.extend(self.norm2.named_parameters(&join_param_path(prefix, "norm2")));
        v.extend(self.w_gate.named_parameters(&join_param_path(prefix, "w_gate")));
        v.extend(self.w_up.named_parameters(&join_param_path(prefix, "w_up")));
        v.extend(self.w_down.named_parameters(&join_param_path(prefix, "w_down")));
        v
    }
}

/// Complete Tokenizer-Free H-Net Dynamic Chunking Hierarchical Block (`PortModule` + `ParamOverlay`):
/// `UTF-8 Bytes / Hidden -> Byte Encoder (LinearAttn/SSM) -> DynamicChunkRouter -> Ragged Chunking ->
///  Main Backbone (Track A1 flash_attn_varlen) -> EMA-STE DeChunking + Residual -> Byte Decoder`!
pub struct HNetBlock {
    pub cfg: HNetConfig,
    /// Raw UTF-8 byte embedding (`[256, d_byte]`) used when input is raw byte IDs (`encode_utf8_bytes`).
    pub byte_embed: Embedding,
    pub byte_encoder: HybridSequenceBlock,
    pub router: DynamicChunkRouter,
    pub up_proj: Linear,
    pub main_backbone: HNetRaggedBackbone,
    pub down_proj: Linear,
    pub byte_decoder: HybridSequenceBlock,
    in_ports: [&'static str; 1],
    out_ports: [&'static str; 2],
}

impl HNetBlock {
    pub const PORT_CHUNK_RATIOS: &'static str = "chunk_ratios";

    pub fn new(
        ctx: &ComputeContext,
        cfg: HNetConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let byte_embed = Embedding::new(ctx, 256, cfg.d_byte, rng)?;
        // Fine-grained byte encoder & decoder default to O(S) GDN LinearAttention (SequenceMixer peer!)
        let enc_mixer: Arc<dyn SequenceMixer> = Arc::new(LinearAttention::new(
            ctx,
            &LinearAttentionConfig::for_variant(
                LinearAttentionVariant::Gdn,
                cfg.d_byte,
                (cfg.d_byte / 4).max(1),
            ),
            rng,
        )?);
        let dec_mixer: Arc<dyn SequenceMixer> = Arc::new(LinearAttention::new(
            ctx,
            &LinearAttentionConfig::for_variant(
                LinearAttentionVariant::Gdn,
                cfg.d_byte,
                (cfg.d_byte / 4).max(1),
            ),
            rng,
        )?);
        let byte_encoder = HybridSequenceBlock::new(ctx, enc_mixer, cfg.d_ff_byte, cfg.norm_eps, rng)?;
        let router = DynamicChunkRouter::new(ctx, cfg.d_byte, cfg.boundary_threshold, rng)?;
        let up_proj = Linear::new_with_bias(ctx, cfg.d_byte, cfg.d_main, rng)?;
        let main_backbone = HNetRaggedBackbone::new(
            ctx,
            cfg.d_main,
            cfg.n_main_heads,
            cfg.n_main_kv_heads,
            cfg.d_ff_main,
            cfg.norm_eps,
            rng,
        )?;
        let down_proj = Linear::new_with_bias(ctx, cfg.d_main, cfg.d_byte, rng)?;
        let byte_decoder = HybridSequenceBlock::new(ctx, dec_mixer, cfg.d_ff_byte, cfg.norm_eps, rng)?;

        Ok(Self {
            cfg,
            byte_embed,
            byte_encoder,
            router,
            up_proj,
            main_backbone,
            down_proj,
            byte_decoder,
            in_ports: [TensorPacket::PORT_HIDDEN],
            out_ports: [TensorPacket::PORT_OUTPUT, Self::PORT_CHUNK_RATIOS],
        })
    }

    /// Helper: embeds a batch of raw UTF-8 strings directly into `[B, max_len, d_byte]` with ZERO tokenizer!
    pub fn embed_utf8_batch(
        &self,
        ctx: &ComputeContext,
        texts: &[&str],
    ) -> ComputeResult<DenseTensor> {
        if texts.is_empty() {
            return Err(ComputeError::InvalidArgument("embed_utf8_batch requires >= 1 text"));
        }
        let max_len = texts.iter().map(|s| s.len()).max().unwrap_or(1).max(1);
        let mut ids_u32 = vec![0u32; texts.len() * max_len];
        for (bi, s) in texts.iter().enumerate() {
            for (ti, &b) in s.as_bytes().iter().enumerate() {
                ids_u32[bi * max_len + ti] = b as u32;
            }
        }
        let ids_t = DenseTensor::from_u32_slice(ctx, &[texts.len() as i64, max_len as i64], &ids_u32)?;
        self.byte_embed.forward_infer(ctx, &ids_t)
    }

    /// Forward pass returning `(output: [B, S, d_byte], chunk_ratios: Vec<f32>)`.
    pub fn forward_hnet_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, Vec<f32>)> {
        if hidden.rank() != 3 || hidden.dims()[2] != self.cfg.d_byte {
            return Err(ComputeError::InvalidArgument(
                "HNetBlock expects 3D [B, S, d_byte] input",
            ));
        }
        let (b, s, d_byte) = (hidden.dims()[0], hidden.dims()[1], hidden.dims()[2]);

        // 1. Fine-grained O(S) Byte Encoder
        let enc_pkt = self.byte_encoder.forward_ports_with_overlay(
            ctx,
            &TensorPacket::single(TensorPacket::PORT_HIDDEN, hidden.clone()),
            &join_param_path(prefix, "byte_encoder"),
            overlay,
        )?;
        let h_enc = enc_pkt.require(TensorPacket::PORT_OUTPUT)?;

        // 2. Dynamic Cosine-Similarity Boundary Routing
        let (probs, mask) = self.router.route(ctx, h_enc, &join_param_path(prefix, "router"), overlay)?;

        // 3. Zero-Padding Ragged Chunk Compression (`[B, S, d_byte] -> packed [total_chunks, d_byte]`)
        let enc_vals = h_enc.to_f32_vec(ctx)?;
        let mut cu_seqlens = Vec::with_capacity(b + 1);
        cu_seqlens.push(0i32);
        let mut packed_bytes: Vec<f32> = Vec::new();
        let mut chunk_probs: Vec<f32> = Vec::new();
        let mut chunk_ratios = Vec::with_capacity(b);
        for bi in 0..b {
            let mut cnt = 0i32;
            for t in 0..s {
                if mask[bi * s + t] {
                    let off = (bi * s + t) * d_byte;
                    packed_bytes.extend_from_slice(&enc_vals[off..off + d_byte]);
                    chunk_probs.push(probs[bi * s + t]);
                    cnt += 1;
                }
            }
            cu_seqlens.push(cu_seqlens[bi] + cnt);
            chunk_ratios.push((cnt as f32) / (s as f32));
        }
        let total_chunks = cu_seqlens.last().copied().unwrap_or(0) as usize;

        let packed_in = DenseTensor::from_f32_slice(
            ctx,
            &[total_chunks as i64, d_byte as i64],
            &packed_bytes,
        )?;
        let cu_t = i32_tensor_from_slice(ctx, &[cu_seqlens.len() as i64], &cu_seqlens)?;

        // 4. Up-project -> Ragged Main Backbone (Track A1 Layer 1 `flash_attn_varlen`!) -> Down-project
        let main_in = self.up_proj.forward_infer_with_overlay(
            ctx,
            &packed_in,
            &join_param_path(prefix, "up_proj"),
            overlay,
        )?;
        let main_out = self.main_backbone.forward_ragged(
            ctx,
            &main_in,
            &cu_t,
            &join_param_path(prefix, "main_backbone"),
            overlay,
        )?;
        let chunk_down = self.down_proj.forward_infer_with_overlay(
            ctx,
            &main_out,
            &join_param_path(prefix, "down_proj"),
            overlay,
        )?;
        let chunk_vals = chunk_down.to_f32_vec(ctx)?;

        // 5. Boundary-Weighted EMA Smoothing + Confidence-Weighted Residual DeChunking (M -> S)
        let mut dechunked = vec![0.0f32; b * s * d_byte];
        for bi in 0..b {
            let c0 = cu_seqlens[bi] as usize;
            let c1 = cu_seqlens[bi + 1] as usize;
            // EMA smooth chunks z_bar_m = p_m * z_m + (1 - p_m) * z_bar_{m-1}
            let mut smoothed = vec![0.0f32; (c1 - c0) * d_byte];
            for m in 0..(c1 - c0) {
                let pm = chunk_probs[c0 + m];
                let src_off = (c0 + m) * d_byte;
                let dst_off = m * d_byte;
                if m == 0 {
                    smoothed[dst_off..dst_off + d_byte]
                        .copy_from_slice(&chunk_vals[src_off..src_off + d_byte]);
                } else {
                    let prev_off = (m - 1) * d_byte;
                    for di in 0..d_byte {
                        smoothed[dst_off + di] =
                            pm * chunk_vals[src_off + di] + (1.0 - pm) * smoothed[prev_off + di];
                    }
                }
            }
            // Plug back into full byte stream with straight-through confidence weighting + residual
            let mut cur_chunk = 0usize;
            for t in 0..s {
                if t > 0 && mask[bi * s + t] {
                    cur_chunk += 1;
                }
                let p = probs[bi * s + t];
                let conf = if mask[bi * s + t] { p } else { 1.0 - p };
                let dst_off = (bi * s + t) * d_byte;
                let ch_off = cur_chunk * d_byte;
                for di in 0..d_byte {
                    dechunked[dst_off + di] = enc_vals[dst_off + di] + conf * smoothed[ch_off + di];
                }
            }
        }
        let dec_in = DenseTensor::from_f32_slice(ctx, &[b as i64, s as i64, d_byte as i64], &dechunked)?;

        // 6. Fine-grained O(S) Byte Decoder
        let dec_pkt = self.byte_decoder.forward_ports_with_overlay(
            ctx,
            &TensorPacket::single(TensorPacket::PORT_HIDDEN, dec_in),
            &join_param_path(prefix, "byte_decoder"),
            overlay,
        )?;
        let out = dec_pkt.require(TensorPacket::PORT_OUTPUT)?.clone();
        Ok((out, chunk_ratios))
    }
}

impl Module for HNetBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.byte_embed.weight];
        v.extend(self.byte_encoder.param_refs());
        v.extend(self.router.param_refs());
        v.extend(self.up_proj.param_refs());
        v.extend(self.main_backbone.param_refs());
        v.extend(self.down_proj.param_refs());
        v.extend(self.byte_decoder.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.byte_embed.weight];
        v.extend(self.byte_encoder.param_muts());
        v.extend(self.router.param_muts());
        v.extend(self.up_proj.param_muts());
        v.extend(self.main_backbone.param_muts());
        v.extend(self.down_proj.param_muts());
        v.extend(self.byte_decoder.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = vec![(join_param_path(prefix, "byte_embed.weight"), &self.byte_embed.weight)];
        v.extend(
            self.byte_encoder
                .named_parameters(&join_param_path(prefix, "byte_encoder")),
        );
        v.extend(self.router.named_parameters(&join_param_path(prefix, "router")));
        v.extend(self.up_proj.named_parameters(&join_param_path(prefix, "up_proj")));
        v.extend(
            self.main_backbone
                .named_parameters(&join_param_path(prefix, "main_backbone")),
        );
        v.extend(
            self.down_proj
                .named_parameters(&join_param_path(prefix, "down_proj")),
        );
        v.extend(
            self.byte_decoder
                .named_parameters(&join_param_path(prefix, "byte_decoder")),
        );
        v
    }
}

impl PortModule for HNetBlock {
    fn input_ports(&self) -> &[&'static str] {
        &self.in_ports
    }
    fn output_ports(&self) -> &[&'static str] {
        &self.out_ports
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let hidden = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "HNetBlock requires 'hidden' or 'input' port",
            ))?;
        let (out, ratios) = self.forward_hnet_with_overlay(ctx, hidden, prefix, overlay)?;
        let r_t = DenseTensor::from_f32_slice(ctx, &[ratios.len() as i64], &ratios)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, out)
            .with_port(Self::PORT_CHUNK_RATIOS, r_t))
    }
}
