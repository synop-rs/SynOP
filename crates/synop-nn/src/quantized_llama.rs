//! End-to-End Weight-Only `GGUF Q4_0` Quantized LLaMA Inference Engine
//! (`QuantizedLinearQ4_0`, `QuantizedLlamaBlock`, `QuantizedLlamaForCausalLM`):
//! - Zero-copy `mmap` loading directly from `.gguf` v3 files onto CPU or CUDA GPU
//! - Multi-core AVX2+FMA `Q4_0` GEMV on CPU and warp-shuffle `Q4_0` GEMM/GEMV on CUDA GPU
//! - Zero-copy `KvCache` strided `sdpa_cached` supporting full prefill, chunked prefill, & 1-token decode

use std::path::Path;

use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, QuantizedTensorQ4_0, add,
    quantized_linear_q4_0, rope, sdpa, sdpa_cached, swiglu, transpose_12,
};
use synop_io::{GgufFile, GgufMetaValue, IoError, IoResult, MmapFile};

use crate::kv_cache::KvCache;
use crate::layers::{Embedding, RmsNorm};
use crate::llama::LlamaConfig;

/// Weight-only GGUF `Q4_0` quantized linear layer backed directly by `QuantizedTensorQ4_0`.
pub struct QuantizedLinearQ4_0 {
    pub weight: QuantizedTensorQ4_0,
}

impl QuantizedLinearQ4_0 {
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        quantized_linear_q4_0(ctx, x, &self.weight)
    }
}

/// Single GGUF `Q4_0` quantized LLaMA decoder block.
pub struct QuantizedLlamaBlock {
    pub norm1: RmsNorm,
    pub wq: QuantizedLinearQ4_0,
    pub wk: QuantizedLinearQ4_0,
    pub wv: QuantizedLinearQ4_0,
    pub wo: QuantizedLinearQ4_0,
    pub norm2: RmsNorm,
    pub w_gate: QuantizedLinearQ4_0,
    pub w_up: QuantizedLinearQ4_0,
    pub w_down: QuantizedLinearQ4_0,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
}

impl QuantizedLlamaBlock {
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

/// Complete Weight-Only `GGUF Q4_0` Quantized LLaMA Causal LM executing natively on CPU AVX2+FMA
/// and NVIDIA CUDA GPU without ever dequantizing weights into full FP32 matrices.
pub struct QuantizedLlamaForCausalLM {
    pub cfg: LlamaConfig,
    pub tok_emb: Embedding,
    pub layers: Vec<QuantizedLlamaBlock>,
    pub norm_f: RmsNorm,
    pub lm_head: QuantizedLinearQ4_0,
}

fn meta_u32(gguf: &GgufFile<'_>, key: &str) -> IoResult<usize> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::U32(v)) => Ok(*v as usize),
        _ => Err(IoError::InvalidFormat(format!("missing GGUF u32 meta '{key}'"))),
    }
}

fn meta_f32(gguf: &GgufFile<'_>, key: &str) -> IoResult<f32> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::F32(v)) => Ok(*v),
        _ => Err(IoError::InvalidFormat(format!("missing GGUF f32 meta '{key}'"))),
    }
}

fn load_f32_tensor(
    gguf: &GgufFile<'_>,
    name: &str,
    dims: &[i64],
    ctx: &ComputeContext,
) -> IoResult<DenseTensor> {
    let raw = gguf
        .tensor_bytes(name)
        .ok_or_else(|| IoError::InvalidFormat(format!("missing GGUF F32 tensor '{name}'")))?;
    if raw.len() % 4 != 0 {
        return Err(IoError::InvalidFormat(format!(
            "GGUF F32 tensor '{name}' byte len not multiple of 4"
        )));
    }
    let mut vals = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        if let Ok(arr) = c.try_into() {
            vals.push(f32::from_le_bytes(arr));
        }
    }
    Ok(DenseTensor::from_f32_slice(ctx, dims, &vals)?)
}

fn load_q4_linear(
    gguf: &GgufFile<'_>,
    name: &str,
    out_features: usize,
    in_features: usize,
    ctx: &ComputeContext,
) -> IoResult<QuantizedLinearQ4_0> {
    let raw = gguf
        .tensor_bytes(name)
        .ok_or_else(|| IoError::InvalidFormat(format!("missing GGUF Q4_0 tensor '{name}'")))?;
    let weight = QuantizedTensorQ4_0::from_q4_0_bytes(ctx, out_features, in_features, raw)?;
    Ok(QuantizedLinearQ4_0 { weight })
}

impl QuantizedLlamaForCausalLM {
    /// Opens a `.gguf` v3 file via zero-copy OS `mmap` and loads all `Q4_0` weights directly onto `ctx`.
    pub fn load_gguf_mmap(path: impl AsRef<Path>, ctx: &ComputeContext) -> IoResult<Self> {
        let mmap = MmapFile::open(path)?;
        let gguf = GgufFile::parse(mmap.as_bytes())?;

        let cfg = LlamaConfig {
            vocab_size: meta_u32(&gguf, "llama.vocab_size")?,
            d_model: meta_u32(&gguf, "llama.embedding_length")?,
            n_layers: meta_u32(&gguf, "llama.block_count")?,
            n_heads: meta_u32(&gguf, "llama.attention.head_count")?,
            n_kv_heads: meta_u32(&gguf, "llama.attention.head_count_kv")?,
            d_ff: meta_u32(&gguf, "llama.feed_forward_length")?,
            rope_theta: meta_f32(&gguf, "llama.rope.freq_base")?,
            rms_eps: meta_f32(&gguf, "llama.attention.layer_norm_rms_epsilon")?,
        };
        cfg.validate()?;

        let tok_emb = Embedding {
            weight: load_f32_tensor(
                &gguf,
                "token_embd.weight",
                &[cfg.vocab_size as i64, cfg.d_model as i64],
                ctx,
            )?,
        };
        let kv_dim = cfg.n_kv_heads * cfg.head_dim();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let norm1 = RmsNorm {
                weight: load_f32_tensor(
                    &gguf,
                    &format!("blk.{i}.attn_norm.weight"),
                    &[cfg.d_model as i64],
                    ctx,
                )?,
                eps: cfg.rms_eps,
            };
            let norm2 = RmsNorm {
                weight: load_f32_tensor(
                    &gguf,
                    &format!("blk.{i}.ffn_norm.weight"),
                    &[cfg.d_model as i64],
                    ctx,
                )?,
                eps: cfg.rms_eps,
            };
            layers.push(QuantizedLlamaBlock {
                norm1,
                wq: load_q4_linear(&gguf, &format!("blk.{i}.attn_q.weight"), cfg.d_model, cfg.d_model, ctx)?,
                wk: load_q4_linear(&gguf, &format!("blk.{i}.attn_k.weight"), kv_dim, cfg.d_model, ctx)?,
                wv: load_q4_linear(&gguf, &format!("blk.{i}.attn_v.weight"), kv_dim, cfg.d_model, ctx)?,
                wo: load_q4_linear(&gguf, &format!("blk.{i}.attn_output.weight"), cfg.d_model, cfg.d_model, ctx)?,
                norm2,
                w_gate: load_q4_linear(&gguf, &format!("blk.{i}.ffn_gate.weight"), cfg.d_ff, cfg.d_model, ctx)?,
                w_up: load_q4_linear(&gguf, &format!("blk.{i}.ffn_up.weight"), cfg.d_ff, cfg.d_model, ctx)?,
                w_down: load_q4_linear(&gguf, &format!("blk.{i}.ffn_down.weight"), cfg.d_model, cfg.d_ff, ctx)?,
                n_heads: cfg.n_heads,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim(),
                rope_theta: cfg.rope_theta,
            });
        }
        let norm_f = RmsNorm {
            weight: load_f32_tensor(&gguf, "output_norm.weight", &[cfg.d_model as i64], ctx)?,
            eps: cfg.rms_eps,
        };
        let lm_head = load_q4_linear(&gguf, "output.weight", cfg.vocab_size, cfg.d_model, ctx)?;
        Ok(Self {
            cfg,
            tok_emb,
            layers,
            norm_f,
            lm_head,
        })
    }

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

    pub fn prefill(
        &self,
        ctx: &ComputeContext,
        token_ids: &DenseTensor,
        cache: &mut KvCache,
    ) -> ComputeResult<DenseTensor> {
        cache.reset();
        self.prefill_chunk(ctx, token_ids, cache)
    }

    pub fn prefill_chunk(
        &self,
        ctx: &ComputeContext,
        chunk_ids: &DenseTensor,
        cache: &mut KvCache,
    ) -> ComputeResult<DenseTensor> {
        let pos_offset = cache.seq_len();
        let mut x = self.tok_emb.forward_infer(ctx, chunk_ids)?;
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward_infer(ctx, &x, pos_offset, Some((cache, i)))?;
        }
        let h = self.norm_f.forward_infer(ctx, &x)?;
        self.lm_head.forward_infer(ctx, &h)
    }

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
