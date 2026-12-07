//! Complete LLaMA Decoder Architecture (`LlamaConfig`, `LlamaBlock`, `LlamaForCausalLM`):
//! - Pre-RMSNorm, NeoX Half-Split RoPE, Grouped-Query Attention (GQA), SwiGLU FFN
//! - End-to-end FP32 & `PrecisionPolicy::MixedBf16` AMP training via `synop-autograd::Tape`
//! - HuggingFace-compatible `Safetensors` v1 `save_safetensors` / `load_safetensors`
//! - Incremental KV-Cache `prefill()` and `decode_step()` on CPU and CUDA GPU

use std::path::Path;
use std::sync::Arc;

use synop_autograd::{Tape, TrackedTensor};
use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, add, rope, sdpa, sdpa_cached,
    swiglu, transpose_12,
};
use synop_dtype::{GgufBlockCodec, GgufQ4_0Block, RoundingMode};
use synop_io::{
    GGML_TYPE_F32, GGML_TYPE_Q4_0, GgufWriter, IoError, IoResult, load_safetensors,
    save_safetensors,
};
use synop_opschema::PrecisionPolicy;

use crate::kv_cache::KvCache;
use crate::layers::{Embedding, Linear, RmsNorm, SplitMix64};

/// LLaMA model hyperparameters.
#[derive(Clone, Copy, Debug)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl LlamaConfig {
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn validate(&self) -> ComputeResult<()> {
        if self.vocab_size == 0 || self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 {
            return Err(ComputeError::InvalidArgument("LlamaConfig dimensions must be > 0"));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "LlamaConfig d_model must be divisible by n_heads",
            ));
        }
        if self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "LlamaConfig n_heads must be divisible by n_kv_heads",
            ));
        }
        if self.head_dim() % 2 != 0 {
            return Err(ComputeError::InvalidArgument(
                "LlamaConfig head_dim must be even for RoPE",
            ));
        }
        Ok(())
    }
}

/// Single LLaMA Transformer Decoder Layer (Pre-RMSNorm GQA + Pre-RMSNorm SwiGLU MLP).
pub struct LlamaBlock {
    pub norm1: RmsNorm,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub norm2: RmsNorm,
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
}

impl LlamaBlock {
    pub fn new(ctx: &ComputeContext, cfg: &LlamaConfig, rng: &mut SplitMix64) -> ComputeResult<Self> {
        let head_dim = cfg.head_dim();
        let kv_dim = cfg.n_kv_heads * head_dim;
        Ok(Self {
            norm1: RmsNorm::new(ctx, cfg.d_model, cfg.rms_eps)?,
            wq: Linear::new(ctx, cfg.d_model, cfg.d_model, rng)?,
            wk: Linear::new(ctx, cfg.d_model, kv_dim, rng)?,
            wv: Linear::new(ctx, cfg.d_model, kv_dim, rng)?,
            wo: Linear::new(ctx, cfg.d_model, cfg.d_model, rng)?,
            norm2: RmsNorm::new(ctx, cfg.d_model, cfg.rms_eps)?,
            w_gate: Linear::new(ctx, cfg.d_model, cfg.d_ff, rng)?,
            w_up: Linear::new(ctx, cfg.d_model, cfg.d_ff, rng)?,
            w_down: Linear::new(ctx, cfg.d_ff, cfg.d_model, rng)?,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim,
            rope_theta: cfg.rope_theta,
        })
    }

    pub fn append_named_params<'a>(
        &'a self,
        layer_idx: usize,
        out: &mut Vec<(String, &'a DenseTensor)>,
    ) {
        let p = format!("model.layers.{layer_idx}");
        out.push((format!("{p}.input_layernorm.weight"), &self.norm1.weight));
        out.push((format!("{p}.self_attn.q_proj.weight"), &self.wq.weight));
        out.push((format!("{p}.self_attn.k_proj.weight"), &self.wk.weight));
        out.push((format!("{p}.self_attn.v_proj.weight"), &self.wv.weight));
        out.push((format!("{p}.self_attn.o_proj.weight"), &self.wo.weight));
        out.push((format!("{p}.post_attention_layernorm.weight"), &self.norm2.weight));
        out.push((format!("{p}.mlp.gate_proj.weight"), &self.w_gate.weight));
        out.push((format!("{p}.mlp.up_proj.weight"), &self.w_up.weight));
        out.push((format!("{p}.mlp.down_proj.weight"), &self.w_down.weight));
    }

    pub fn append_param_refs<'a>(&'a self, out: &mut Vec<&'a DenseTensor>) {
        out.push(&self.norm1.weight);
        out.push(&self.wq.weight);
        out.push(&self.wk.weight);
        out.push(&self.wv.weight);
        out.push(&self.wo.weight);
        out.push(&self.norm2.weight);
        out.push(&self.w_gate.weight);
        out.push(&self.w_up.weight);
        out.push(&self.w_down.weight);
    }

    pub fn append_param_muts<'a>(&'a mut self, out: &mut Vec<&'a mut DenseTensor>) {
        out.push(&mut self.norm1.weight);
        out.push(&mut self.wq.weight);
        out.push(&mut self.wk.weight);
        out.push(&mut self.wv.weight);
        out.push(&mut self.wo.weight);
        out.push(&mut self.norm2.weight);
        out.push(&mut self.w_gate.weight);
        out.push(&mut self.w_up.weight);
        out.push(&mut self.w_down.weight);
    }

    /// Differentiable training forward pass (`x: [B, S, D]`).
    pub fn forward_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let xd = x.data().dims();
        let (b, s, d_model) = (xd[0], xd[1], xd[2]);

        let h1 = self.norm1.forward_train(tape, x, param_leaves)?;
        let q = self.wq.forward_train(tape, &h1, param_leaves)?;
        let k = self.wk.forward_train(tape, &h1, param_leaves)?;
        let v = self.wv.forward_train(tape, &h1, param_leaves)?;

        let q4 = tape.reshape(
            &q,
            &[b as i64, s as i64, self.n_heads as i64, self.head_dim as i64],
        )?;
        let k4 = tape.reshape(
            &k,
            &[b as i64, s as i64, self.n_kv_heads as i64, self.head_dim as i64],
        )?;
        let v4 = tape.reshape(
            &v,
            &[b as i64, s as i64, self.n_kv_heads as i64, self.head_dim as i64],
        )?;

        let qt = tape.transpose_12(&q4)?;
        let kt = tape.transpose_12(&k4)?;
        let vt = tape.transpose_12(&v4)?;

        let qr = tape.rope(&qt, self.rope_theta, 0)?;
        let kr = tape.rope(&kt, self.rope_theta, 0)?;

        let attn = tape.sdpa(&qr, &kr, &vt, true)?;
        let attn_t = tape.transpose_12(&attn)?;
        let attn_flat = tape.reshape(&attn_t, &[b as i64, s as i64, d_model as i64])?;
        let o_proj = self.wo.forward_train(tape, &attn_flat, param_leaves)?;
        let res1 = tape.add(x, &o_proj)?;

        let h2 = self.norm2.forward_train(tape, &res1, param_leaves)?;
        let gate = self.w_gate.forward_train(tape, &h2, param_leaves)?;
        let up = self.w_up.forward_train(tape, &h2, param_leaves)?;
        let act = tape.swiglu(&gate, &up)?;
        let mlp_out = self.w_down.forward_train(tape, &act, param_leaves)?;
        tape.add(&res1, &mlp_out)
    }

    /// Zero-tape inference forward pass with optional zero-copy KV-Cache.
    /// Supports full prefill (`pos_offset == 0`), arbitrary chunked prefill (`pos_offset > 0, s > 1`),
    /// and 1-token autoregressive decode (`s == 1`) via bottom-right aligned causal `sdpa_cached`.
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        pos_offset: usize,
        cache: Option<(&mut KvCache, usize)>,
    ) -> ComputeResult<DenseTensor> {
        let xd = x.dims();
        let (b, s, d_model) = (xd[0], xd[1], xd[2]);

        let h1 = self.norm1.forward_infer(ctx, x)?;
        let q = self.wq.forward_infer(ctx, &h1)?;
        let k = self.wk.forward_infer(ctx, &h1)?;
        let v = self.wv.forward_infer(ctx, &h1)?;

        let q4 = q.reshape(&[b as i64, s as i64, self.n_heads as i64, self.head_dim as i64])?;
        let k4 = k.reshape(&[b as i64, s as i64, self.n_kv_heads as i64, self.head_dim as i64])?;
        let v4 = v.reshape(&[b as i64, s as i64, self.n_kv_heads as i64, self.head_dim as i64])?;

        let qt = transpose_12(ctx, &q4)?;
        let kt = transpose_12(ctx, &k4)?;
        let vt = transpose_12(ctx, &v4)?;

        let qr = rope(ctx, &qt, self.rope_theta, pos_offset)?;
        let kr = rope(ctx, &kt, self.rope_theta, pos_offset)?;

        let (attn, _lse) = match cache {
            Some((kv_cache, layer_idx)) => {
                let (k_buf, v_buf, valid_len) =
                    kv_cache.append_zero_copy(ctx, layer_idx, &kr, &vt)?;
                sdpa_cached(ctx, &qr, k_buf, v_buf, valid_len, true)?
            }
            None => sdpa(ctx, &qr, &kr, &vt, true)?,
        };
        let attn_t = transpose_12(ctx, &attn)?;
        let attn_flat = attn_t.reshape(&[b as i64, s as i64, d_model as i64])?;
        let o_proj = self.wo.forward_infer(ctx, &attn_flat)?;
        let res1 = add(ctx, x, &o_proj)?;

        let h2 = self.norm2.forward_infer(ctx, &res1)?;
        let gate = self.w_gate.forward_infer(ctx, &h2)?;
        let up = self.w_up.forward_infer(ctx, &h2)?;
        let act = swiglu(ctx, &gate, &up)?;
        let mlp_out = self.w_down.forward_infer(ctx, &act)?;
        add(ctx, &res1, &mlp_out)
    }
}

/// Complete Causal Language Model (`Embedding -> N x LlamaBlock -> RmsNorm -> LM Head`).
pub struct LlamaForCausalLM {
    pub cfg: LlamaConfig,
    pub tok_emb: Embedding,
    pub layers: Vec<LlamaBlock>,
    pub norm_f: RmsNorm,
    pub lm_head: Linear,
}

impl LlamaForCausalLM {
    /// Initializes all weights deterministically on `ctx` (bit-identical across CPU and CUDA GPU).
    pub fn init_deterministic(
        ctx: &ComputeContext,
        cfg: LlamaConfig,
        seed: u64,
    ) -> ComputeResult<Self> {
        cfg.validate()?;
        let mut rng = SplitMix64::new(seed);
        let tok_emb = Embedding::new(ctx, cfg.vocab_size, cfg.d_model, &mut rng)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LlamaBlock::new(ctx, &cfg, &mut rng)?);
        }
        let norm_f = RmsNorm::new(ctx, cfg.d_model, cfg.rms_eps)?;
        let lm_head = Linear::new(ctx, cfg.d_model, cfg.vocab_size, &mut rng)?;
        Ok(Self {
            cfg,
            tok_emb,
            layers,
            norm_f,
            lm_head,
        })
    }

    pub fn named_parameters(&self) -> Vec<(String, &DenseTensor)> {
        let mut out = Vec::with_capacity(3 + self.layers.len() * 9);
        out.push(("model.embed_tokens.weight".to_string(), &self.tok_emb.weight));
        for (i, layer) in self.layers.iter().enumerate() {
            layer.append_named_params(i, &mut out);
        }
        out.push(("model.norm.weight".to_string(), &self.norm_f.weight));
        out.push(("lm_head.weight".to_string(), &self.lm_head.weight));
        out
    }

    pub fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut out = Vec::with_capacity(3 + self.layers.len() * 9);
        out.push(&self.tok_emb.weight);
        for layer in &self.layers {
            layer.append_param_refs(&mut out);
        }
        out.push(&self.norm_f.weight);
        out.push(&self.lm_head.weight);
        out
    }

    pub fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut out = Vec::with_capacity(3 + self.layers.len() * 9);
        out.push(&mut self.tok_emb.weight);
        for layer in &mut self.layers {
            layer.append_param_muts(&mut out);
        }
        out.push(&mut self.norm_f.weight);
        out.push(&mut self.lm_head.weight);
        out
    }

    /// Saves the complete HuggingFace-compatible `state_dict` to a standard `Safetensors` v1 file.
    pub fn save_safetensors(&self, path: impl AsRef<Path>, ctx: &ComputeContext) -> IoResult<()> {
        let named = self.named_parameters();
        let pairs: Vec<(&str, &DenseTensor)> =
            named.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        save_safetensors(path, &pairs, ctx)
    }

    /// Loads weights from a `Safetensors` v1 file directly onto `ctx` (CPU or GPU),
    /// validating every parameter key, shape, and dtype.
    pub fn load_safetensors(
        &mut self,
        path: impl AsRef<Path>,
        ctx: &ComputeContext,
    ) -> IoResult<()> {
        let mut loaded = load_safetensors(path, ctx)?;
        let expected_names: Vec<String> = self
            .named_parameters()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        let mut muts = self.param_muts();
        for (name, dst) in expected_names.iter().zip(muts.iter_mut()) {
            let src = loaded.remove(name).ok_or_else(|| {
                IoError::InvalidFormat(format!("missing tensor '{name}' in safetensors checkpoint"))
            })?;
            if src.rank() != dst.rank() || src.dims()[..src.rank()] != dst.dims()[..dst.rank()] {
                return Err(IoError::InvalidFormat(format!(
                    "shape mismatch for '{name}': expected {:?}, got {:?}",
                    &dst.dims()[..dst.rank()],
                    &src.dims()[..src.rank()]
                )));
            }
            if src.dtype() != dst.dtype() {
                return Err(IoError::InvalidFormat(format!(
                    "dtype mismatch for '{name}': expected {:?}, got {:?}",
                    dst.dtype(),
                    src.dtype()
                )));
            }
            **dst = src;
        }
        Ok(())
    }

    /// Full differentiable training forward + cross-entropy loss + reverse-mode backward pass.
    /// Supports both `PrecisionPolicy::Fp32Strict` and `PrecisionPolicy::MixedBf16` (AMP).
    /// Returns `(mean_loss, grads_in_param_order)`.
    pub fn forward_backward(
        &self,
        ctx: Arc<ComputeContext>,
        precision: PrecisionPolicy,
        token_ids: &DenseTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, Vec<DenseTensor>)> {
        let mut tape = Tape::with_precision(ctx, precision);
        let mut leaves = Vec::with_capacity(3 + self.layers.len() * 9);

        let mut x = self.tok_emb.forward_train(&mut tape, token_ids, &mut leaves)?;
        for layer in &self.layers {
            x = layer.forward_train(&mut tape, &x, &mut leaves)?;
        }
        let h = self.norm_f.forward_train(&mut tape, &x, &mut leaves)?;
        let logits3d = self.lm_head.forward_train(&mut tape, &h, &mut leaves)?;
        let ld = logits3d.data().dims();
        let (b, s, v) = (ld[0], ld[1], ld[2]);
        let logits2d = tape.reshape(&logits3d, &[(b * s) as i64, v as i64])?;

        let (loss, loss_id) = tape.cross_entropy_loss(&logits2d, targets)?;
        let grad_store = tape.backward_from_loss(loss_id)?;

        let mut grads = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            let g = grad_store
                .get(leaf)
                .ok_or(ComputeError::InvalidArgument(
                    "missing gradient for trainable parameter",
                ))?
                .clone();
            grads.push(g);
        }
        Ok((loss, grads))
    }

    /// Full differentiable training forward + backward with **Weight Tying** (`lm_head` shares
    /// the exact `tok_emb.weight` leaf node, verifying fan-out gradient accumulation `dW_emb + dW_lm_head`).
    /// Returns `(mean_loss, grads)` in `param_refs()[..len-1]` order (omitting separate `lm_head`).
    pub fn forward_backward_tied(
        &self,
        ctx: Arc<ComputeContext>,
        precision: PrecisionPolicy,
        token_ids: &DenseTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, Vec<DenseTensor>)> {
        let mut tape = Tape::with_precision(ctx, precision);
        let mut leaves = Vec::with_capacity(2 + self.layers.len() * 9);

        let mut x = self.tok_emb.forward_train(&mut tape, token_ids, &mut leaves)?;
        let shared_emb_leaf = leaves[0].clone();
        for layer in &self.layers {
            x = layer.forward_train(&mut tape, &x, &mut leaves)?;
        }
        let h = self.norm_f.forward_train(&mut tape, &x, &mut leaves)?;
        let hd = h.data().dims();
        let (b, s, d) = (hd[0], hd[1], hd[2]);
        let h2d = tape.reshape(&h, &[(b * s) as i64, d as i64])?;
        let logits2d = tape.matmul(&h2d, &shared_emb_leaf, true)?;

        let (loss, loss_id) = tape.cross_entropy_loss(&logits2d, targets)?;
        let grad_store = tape.backward_from_loss(loss_id)?;

        let mut grads = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            let g = grad_store
                .get(leaf)
                .ok_or(ComputeError::InvalidArgument(
                    "missing gradient for tied trainable parameter",
                ))?
                .clone();
            grads.push(g);
        }
        Ok((loss, grads))
    }

    /// Exports this `LlamaForCausalLM` to an official `llama.cpp`-compatible **GGUF v3** file
    /// with `F32` embeddings/norms and `Q4_0`-quantized Linear projections (encoded via `synop-dtype`).
    pub fn export_gguf_q4_0(&self, path: impl AsRef<Path>, ctx: &ComputeContext) -> IoResult<()> {
        fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }
        fn quantize_q4_0_bytes(v: &[f32]) -> IoResult<Vec<u8>> {
            if v.len() % 32 != 0 {
                return Err(IoError::InvalidFormat(
                    "Q4_0 weight element count must be divisible by 32".into(),
                ));
            }
            let mut out = Vec::with_capacity((v.len() / 32) * GgufQ4_0Block::BLOCK_BYTES);
            for (bi, chunk) in v.chunks_exact(32).enumerate() {
                let blk = GgufQ4_0Block::encode_block(chunk, RoundingMode::NearestEven, bi as u64)
                    .map_err(|_| IoError::InvalidFormat("Q4_0 encode failed".into()))?;
                out.extend_from_slice(blk.as_bytes());
            }
            Ok(out)
        }

        let mut w = GgufWriter::new();
        w.add_meta_str("general.architecture", "llama");
        w.add_meta_u32("llama.vocab_size", self.cfg.vocab_size as u32);
        w.add_meta_u32("llama.embedding_length", self.cfg.d_model as u32);
        w.add_meta_u32("llama.block_count", self.cfg.n_layers as u32);
        w.add_meta_u32("llama.attention.head_count", self.cfg.n_heads as u32);
        w.add_meta_u32("llama.attention.head_count_kv", self.cfg.n_kv_heads as u32);
        w.add_meta_u32("llama.feed_forward_length", self.cfg.d_ff as u32);
        w.add_meta_f32("llama.rope.freq_base", self.cfg.rope_theta);
        w.add_meta_f32("llama.attention.layer_norm_rms_epsilon", self.cfg.rms_eps);

        let emb = self.tok_emb.weight.to_f32_vec(ctx)?;
        w.add_tensor(
            "token_embd.weight",
            vec![self.cfg.d_model as u64, self.cfg.vocab_size as u64],
            GGML_TYPE_F32,
            f32_to_le_bytes(&emb),
        );

        for (i, blk) in self.layers.iter().enumerate() {
            let n1 = blk.norm1.weight.to_f32_vec(ctx)?;
            w.add_tensor(
                format!("blk.{i}.attn_norm.weight"),
                vec![self.cfg.d_model as u64],
                GGML_TYPE_F32,
                f32_to_le_bytes(&n1),
            );
            let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim();
            let linear_specs: [(&str, &Linear, usize, usize); 7] = [
                ("attn_q.weight", &blk.wq, self.cfg.d_model, self.cfg.d_model),
                ("attn_k.weight", &blk.wk, kv_dim, self.cfg.d_model),
                ("attn_v.weight", &blk.wv, kv_dim, self.cfg.d_model),
                ("attn_output.weight", &blk.wo, self.cfg.d_model, self.cfg.d_model),
                ("ffn_gate.weight", &blk.w_gate, self.cfg.d_ff, self.cfg.d_model),
                ("ffn_up.weight", &blk.w_up, self.cfg.d_ff, self.cfg.d_model),
                ("ffn_down.weight", &blk.w_down, self.cfg.d_model, self.cfg.d_ff),
            ];
            for (suffix, lin, out_f, in_f) in linear_specs {
                let vals = lin.weight.to_f32_vec(ctx)?;
                w.add_tensor(
                    format!("blk.{i}.{suffix}"),
                    vec![in_f as u64, out_f as u64],
                    GGML_TYPE_Q4_0,
                    quantize_q4_0_bytes(&vals)?,
                );
            }
            let n2 = blk.norm2.weight.to_f32_vec(ctx)?;
            w.add_tensor(
                format!("blk.{i}.ffn_norm.weight"),
                vec![self.cfg.d_model as u64],
                GGML_TYPE_F32,
                f32_to_le_bytes(&n2),
            );
        }

        let nf = self.norm_f.weight.to_f32_vec(ctx)?;
        w.add_tensor(
            "output_norm.weight",
            vec![self.cfg.d_model as u64],
            GGML_TYPE_F32,
            f32_to_le_bytes(&nf),
        );
        let lm = self.lm_head.weight.to_f32_vec(ctx)?;
        w.add_tensor(
            "output.weight",
            vec![self.cfg.d_model as u64, self.cfg.vocab_size as u64],
            GGML_TYPE_Q4_0,
            quantize_q4_0_bytes(&lm)?,
        );

        w.save(path)
    }

    /// Full-sequence inference without KV-Cache (`token_ids: [B, S] -> logits: [B, S, V]`).
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        token_ids: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let mut x = self.tok_emb.forward_infer(ctx, token_ids)?;
        for layer in &self.layers {
            x = layer.forward_infer(ctx, &x, 0, None)?;
        }
        let h = self.norm_f.forward_infer(ctx, &x)?;
        self.lm_head.forward_infer(ctx, &h)
    }

    /// Prefill prompt tokens `[B, S_prompt]` from position 0, populating `cache` for all layers.
    pub fn prefill(
        &self,
        ctx: &ComputeContext,
        token_ids: &DenseTensor,
        cache: &mut KvCache,
    ) -> ComputeResult<DenseTensor> {
        cache.reset();
        self.prefill_chunk(ctx, token_ids, cache)
    }

    /// Chunked prefill: appends `[B, S_chunk]` tokens starting at `pos_offset = cache.seq_len()`
    /// using zero-copy strided KV-Cache + bottom-right aligned causal FlashAttention-2!
    pub fn prefill_chunk(
        &self,
        ctx: &ComputeContext,
        chunk_token_ids: &DenseTensor,
        cache: &mut KvCache,
    ) -> ComputeResult<DenseTensor> {
        let pos_offset = cache.seq_len();
        let mut x = self.tok_emb.forward_infer(ctx, chunk_token_ids)?;
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward_infer(ctx, &x, pos_offset, Some((cache, i)))?;
        }
        let h = self.norm_f.forward_infer(ctx, &x)?;
        self.lm_head.forward_infer(ctx, &h)
    }

    /// Single-token autoregressive decode step (`next_token_ids: [B, 1] -> logits: [B, 1, V]`)
    /// reading & appending `cache` at `pos_offset = cache.seq_len()`.
    pub fn decode_step(
        &self,
        ctx: &ComputeContext,
        next_token_ids: &DenseTensor,
        cache: &mut KvCache,
    ) -> ComputeResult<DenseTensor> {
        if next_token_ids.rank() != 2 || next_token_ids.dims()[1] != 1 {
            return Err(ComputeError::InvalidArgument(
                "decode_step expects next_token_ids of shape [B, 1]",
            ));
        }
        self.prefill_chunk(ctx, next_token_ids, cache)
    }
}
