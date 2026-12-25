//! Complete Qwen3.5-4B Multimodal + Text + MTP Model (`Qwen35Model`) & Sharded Safetensors Loader.
//!
//! Maps all 738 official HuggingFace `Qwen/Qwen3.5-4B` tensors directly into native Rust
//! `DenseTensor` weights (BF16 or F32) via zero-copy `synop_io::load_safetensors`.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use synop_compute::{
    qwen35_rmsnorm_zero_centered, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;
use synop_io::load_safetensors;

use crate::layers::SplitMix64;
use crate::qwen35::config::{Qwen35Config, Qwen35LayerType};
use crate::qwen35::layers::{
    qwen35_embed_lookup, qwen35_linear, rand_weight, Qwen35DecoderLayer, Qwen35TokenMixer,
};
use crate::qwen35::mtp::Qwen35MtpHead;
use crate::qwen35::vision::Qwen35VisionModel;

/// Complete native Rust Qwen3.5 model (32 hybrid decoder layers + optional Vision + optional MTP).
pub struct Qwen35Model {
    pub config: Qwen35Config,
    pub embed_tokens: DenseTensor,        // [vocab, H] (BF16 or F32)
    pub layers: Vec<Qwen35DecoderLayer>,  // 32 layers (24 Linear + 8 Full)
    pub norm: DenseTensor,                // [H] F32 Zero-Centered RMSNorm
    pub lm_head: Option<DenseTensor>,     // None when tie_word_embeddings=true
    pub vision: Option<Qwen35VisionModel>,
    pub mtp: Option<Qwen35MtpHead>,
}

impl Qwen35Model {
    /// Initializes a randomly weighted Qwen3.5 model matching `config` (for testing / benchmarking).
    pub fn new_random(
        ctx: &ComputeContext,
        config: Qwen35Config,
        weight_dtype: ScalarDType,
        seed: u64,
    ) -> ComputeResult<Self> {
        let mut rng = SplitMix64::new(seed);
        let tc = &config.text_config;
        let h = tc.hidden_size;
        let embed_tokens = rand_weight(ctx, &[tc.vocab_size as i64, h as i64], 0.02, weight_dtype, &mut rng)?;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let lt = tc.layer_types.get(i).copied().unwrap_or(Qwen35LayerType::LinearAttention);
            layers.push(Qwen35DecoderLayer::new_random(ctx, tc, i, lt, weight_dtype, &mut rng)?);
        }
        let norm = DenseTensor::zeros(ctx, &[h as i64], ScalarDType::F32)?;
        let lm_head = if tc.tie_word_embeddings {
            None
        } else {
            Some(rand_weight(ctx, &[tc.vocab_size as i64, h as i64], 0.02, weight_dtype, &mut rng)?)
        };
        let vision = match &config.vision_config {
            Some(vc) => Some(Qwen35VisionModel::new_random(ctx, vc, weight_dtype, &mut rng)?),
            None => None,
        };
        let mtp = if tc.mtp_num_hidden_layers > 0 {
            Some(Qwen35MtpHead::new_random(ctx, tc, weight_dtype, &mut rng)?)
        } else {
            None
        };
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            vision,
            mtp,
        })
    }

    /// Loads an official HuggingFace `Qwen/Qwen3.5-4B` checkpoint directory (`config.json` +
    /// `model.safetensors` or sharded `model.safetensors.index.json`) directly to `ctx` (CPU or CUDA).
    ///
    /// - `weight_dtype`: `ScalarDType::BF16` (~8.4 GiB VRAM for 4B) or `ScalarDType::F32`.
    /// - `load_vision`: whether to load the 24-layer `model.visual.*` encoder weights.
    /// - `load_mtp`: whether to load the 1-step `mtp.*` speculative drafting head weights.
    pub fn from_hf_dir(
        ctx: &ComputeContext,
        dir: impl AsRef<Path>,
        weight_dtype: ScalarDType,
        load_vision: bool,
        load_mtp: bool,
    ) -> ComputeResult<Self> {
        let dir = dir.as_ref();
        let mut config = Qwen35Config::from_hf_json_file(dir.join("config.json"))?;
        if !load_vision {
            config.vision_config = None;
        }
        if !load_mtp {
            config.text_config.mtp_num_hidden_layers = 0;
        }
        let shard_paths = discover_safetensors_shards(dir)?;
        let mut weights: HashMap<String, DenseTensor> = HashMap::new();
        for sp in &shard_paths {
            let shard_map = load_safetensors(sp, ctx)
                .map_err(|_| ComputeError::InvalidArgument("failed to load safetensors shard"))?;
            for (k, v) in shard_map {
                if !load_vision && k.starts_with("model.visual.") {
                    continue;
                }
                if !load_mtp && k.starts_with("mtp.") {
                    continue;
                }
                weights.insert(k, v);
            }
        }
        Self::from_weight_map(ctx, config, &mut weights, weight_dtype)
    }

    /// Constructs a `Qwen35Model` from an in-memory HuggingFace tensor name -> `DenseTensor` map
    /// (supports both `model.language_model.*` VLM prefix and `model.*` pure-text prefix).
    pub fn from_weight_map(
        ctx: &ComputeContext,
        config: Qwen35Config,
        weights: &mut HashMap<String, DenseTensor>,
        weight_dtype: ScalarDType,
    ) -> ComputeResult<Self> {
        let tc = &config.text_config;
        let pfx = if weights.contains_key("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let take_w = |w: &mut HashMap<String, DenseTensor>, key: &str, dt: ScalarDType| -> ComputeResult<DenseTensor> {
            let t = w.remove(key).ok_or(ComputeError::InvalidArgument("missing Qwen3.5 weight tensor"))?;
            if t.dtype() == dt { Ok(t) } else { t.cast(ctx, dt) }
        };

        let embed_tokens = take_w(weights, &format!("{pfx}.embed_tokens.weight"), weight_dtype)?;
        let norm = take_w(weights, &format!("{pfx}.norm.weight"), ScalarDType::F32)?;
        let lm_head = if weights.contains_key("lm_head.weight") {
            Some(take_w(weights, "lm_head.weight", weight_dtype)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let lp = format!("{pfx}.layers.{i}");
            let lt = tc.layer_types.get(i).copied().unwrap_or(Qwen35LayerType::LinearAttention);
            layers.push(load_decoder_layer(ctx, tc, i, lt, &lp, weights, weight_dtype)?);
        }

        let vision = if let Some(vc) = &config.vision_config {
            if weights.contains_key("model.visual.patch_embed.proj.weight") {
                Some(load_vision_model(ctx, vc, weights, weight_dtype)?)
            } else {
                None
            }
        } else {
            None
        };

        let mtp = if tc.mtp_num_hidden_layers > 0 && weights.contains_key("mtp.fc.weight") {
            let pre_e = take_w(weights, "mtp.pre_fc_norm_embedding.weight", ScalarDType::F32)?;
            let pre_h = take_w(weights, "mtp.pre_fc_norm_hidden.weight", ScalarDType::F32)?;
            let fc = take_w(weights, "mtp.fc.weight", weight_dtype)?;
            let mtp_norm = take_w(weights, "mtp.norm.weight", ScalarDType::F32)?;
            let mtp_layer = load_decoder_layer(
                ctx,
                tc,
                tc.num_hidden_layers,
                Qwen35LayerType::FullAttention,
                "mtp.layers.0",
                weights,
                weight_dtype,
            )?;
            Some(Qwen35MtpHead {
                pre_fc_norm_embedding: pre_e,
                pre_fc_norm_hidden: pre_h,
                fc,
                layer: mtp_layer,
                norm: mtp_norm,
                eps: tc.rms_norm_eps,
            })
        } else {
            None
        };

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            vision,
            mtp,
        })
    }

    /// Embeds token IDs `[B * S]` -> `[B, S, H]` F32.
    pub fn embed(&self, ctx: &ComputeContext, ids: &[u32], batch: usize, seq_len: usize) -> ComputeResult<DenseTensor> {
        qwen35_embed_lookup(ctx, &self.embed_tokens, ids, batch, seq_len)
    }

    /// Applies final `model.norm` and projects `[B, S, H]` -> `[B, S, vocab]` logits via tied `embed_tokens` or `lm_head`.
    pub fn project_logits(&self, ctx: &ComputeContext, hidden: &DenseTensor) -> ComputeResult<DenseTensor> {
        let normed = qwen35_rmsnorm_zero_centered(ctx, hidden, &self.norm, self.config.text_config.rms_norm_eps)?;
        let w = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        qwen35_linear(ctx, &normed, w)
    }

    /// Projects already-normed MTP hidden states through the tied `lm_head`.
    pub fn project_lm_head_raw(&self, ctx: &ComputeContext, normed_hidden: &DenseTensor) -> ComputeResult<DenseTensor> {
        let w = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        qwen35_linear(ctx, normed_hidden, w)
    }

    /// Approximate resident parameter bytes across all loaded weights.
    pub fn weight_bytes(&self) -> usize {
        let tb = |t: &DenseTensor| -> usize {
            t.numel() * t.dtype().byte_size()
        };
        let mut total = tb(&self.embed_tokens) + tb(&self.norm);
        if let Some(lm) = &self.lm_head {
            total += tb(lm);
        }
        for l in &self.layers {
            total += tb(&l.input_layernorm)
                + tb(&l.post_attention_layernorm)
                + tb(&l.mlp.gate_proj)
                + tb(&l.mlp.up_proj)
                + tb(&l.mlp.down_proj);
            match &l.mixer {
                Qwen35TokenMixer::Linear(g) => {
                    total += tb(&g.in_proj_qkv)
                        + tb(&g.in_proj_z)
                        + tb(&g.in_proj_a)
                        + tb(&g.in_proj_b)
                        + tb(&g.conv1d_weight)
                        + tb(&g.a_log)
                        + tb(&g.dt_bias)
                        + tb(&g.norm_weight)
                        + tb(&g.out_proj);
                }
                Qwen35TokenMixer::Full(a) => {
                    total += tb(&a.q_proj)
                        + tb(&a.k_proj)
                        + tb(&a.v_proj)
                        + tb(&a.o_proj)
                        + tb(&a.q_norm)
                        + tb(&a.k_norm);
                }
            }
        }
        if let Some(v) = &self.vision {
            total += tb(&v.patch_embed_w)
                + tb(&v.patch_embed_b)
                + tb(&v.pos_embed)
                + tb(&v.merger_norm_w)
                + tb(&v.merger_norm_b)
                + tb(&v.merger_fc1_w)
                + tb(&v.merger_fc1_b)
                + tb(&v.merger_fc2_w)
                + tb(&v.merger_fc2_b);
            for b in &v.blocks {
                total += tb(&b.norm1_w) + tb(&b.norm1_b) + tb(&b.norm2_w) + tb(&b.norm2_b)
                    + tb(&b.qkv_w) + tb(&b.qkv_b) + tb(&b.proj_w) + tb(&b.proj_b)
                    + tb(&b.fc1_w) + tb(&b.fc1_b) + tb(&b.fc2_w) + tb(&b.fc2_b);
            }
        }
        if let Some(m) = &self.mtp {
            total += tb(&m.pre_fc_norm_embedding)
                + tb(&m.pre_fc_norm_hidden)
                + tb(&m.fc)
                + tb(&m.norm)
                + tb(&m.layer.input_layernorm)
                + tb(&m.layer.post_attention_layernorm)
                + tb(&m.layer.mlp.gate_proj)
                + tb(&m.layer.mlp.up_proj)
                + tb(&m.layer.mlp.down_proj);
            if let Qwen35TokenMixer::Full(a) = &m.layer.mixer {
                total += tb(&a.q_proj) + tb(&a.k_proj) + tb(&a.v_proj) + tb(&a.o_proj)
                    + tb(&a.q_norm) + tb(&a.k_norm);
            }
        }
        total
    }
}

fn load_decoder_layer(
    ctx: &ComputeContext,
    tc: &crate::qwen35::config::Qwen35TextConfig,
    layer_idx: usize,
    lt: Qwen35LayerType,
    lp: &str,
    weights: &mut HashMap<String, DenseTensor>,
    weight_dtype: ScalarDType,
) -> ComputeResult<Qwen35DecoderLayer> {
    let take = |w: &mut HashMap<String, DenseTensor>, key: String, dt: ScalarDType| -> ComputeResult<DenseTensor> {
        let t = w.remove(&key).ok_or(ComputeError::InvalidArgument("missing Qwen3.5 layer weight"))?;
        if t.dtype() == dt { Ok(t) } else { t.cast(ctx, dt) }
    };
    let input_layernorm = take(weights, format!("{lp}.input_layernorm.weight"), ScalarDType::F32)?;
    let post_attention_layernorm = take(weights, format!("{lp}.post_attention_layernorm.weight"), ScalarDType::F32)?;
    let mlp = crate::qwen35::layers::Qwen35Mlp {
        gate_proj: take(weights, format!("{lp}.mlp.gate_proj.weight"), weight_dtype)?,
        up_proj: take(weights, format!("{lp}.mlp.up_proj.weight"), weight_dtype)?,
        down_proj: take(weights, format!("{lp}.mlp.down_proj.weight"), weight_dtype)?,
    };
    let mixer = match lt {
        Qwen35LayerType::LinearAttention => {
            let conv_raw = take(weights, format!("{lp}.linear_attn.conv1d.weight"), ScalarDType::F32)?;
            let conv1d_weight = if conv_raw.rank() == 3 {
                conv_raw.reshape(&[conv_raw.dims()[0] as i64, conv_raw.dims()[2] as i64])?
            } else {
                conv_raw
            };
            Qwen35TokenMixer::Linear(crate::qwen35::layers::Qwen35GatedDeltaNet {
                in_proj_qkv: take(weights, format!("{lp}.linear_attn.in_proj_qkv.weight"), weight_dtype)?,
                in_proj_z: take(weights, format!("{lp}.linear_attn.in_proj_z.weight"), weight_dtype)?,
                in_proj_a: take(weights, format!("{lp}.linear_attn.in_proj_a.weight"), weight_dtype)?,
                in_proj_b: take(weights, format!("{lp}.linear_attn.in_proj_b.weight"), weight_dtype)?,
                conv1d_weight,
                a_log: take(weights, format!("{lp}.linear_attn.A_log"), ScalarDType::F32)?,
                dt_bias: take(weights, format!("{lp}.linear_attn.dt_bias"), ScalarDType::F32)?,
                norm_weight: take(weights, format!("{lp}.linear_attn.norm.weight"), ScalarDType::F32)?,
                out_proj: take(weights, format!("{lp}.linear_attn.out_proj.weight"), weight_dtype)?,
                num_k_heads: tc.linear_num_key_heads,
                num_v_heads: tc.linear_num_value_heads,
                head_k_dim: tc.linear_key_head_dim,
                head_v_dim: tc.linear_value_head_dim,
                conv_kernel: tc.linear_conv_kernel_dim,
                eps: tc.rms_norm_eps,
            })
        }
        Qwen35LayerType::FullAttention => {
            Qwen35TokenMixer::Full(crate::qwen35::layers::Qwen35GatedAttention {
                q_proj: take(weights, format!("{lp}.self_attn.q_proj.weight"), weight_dtype)?,
                k_proj: take(weights, format!("{lp}.self_attn.k_proj.weight"), weight_dtype)?,
                v_proj: take(weights, format!("{lp}.self_attn.v_proj.weight"), weight_dtype)?,
                o_proj: take(weights, format!("{lp}.self_attn.o_proj.weight"), weight_dtype)?,
                q_norm: take(weights, format!("{lp}.self_attn.q_norm.weight"), ScalarDType::F32)?,
                k_norm: take(weights, format!("{lp}.self_attn.k_norm.weight"), ScalarDType::F32)?,
                num_heads: tc.num_attention_heads,
                num_kv_heads: tc.num_key_value_heads,
                head_dim: tc.head_dim,
                rotary_dim: tc.rotary_dim(),
                rope_theta: tc.rope_theta,
                mrope_section: tc.mrope_section,
                attn_output_gate: tc.attn_output_gate,
                eps: tc.rms_norm_eps,
            })
        }
    };
    Ok(Qwen35DecoderLayer {
        layer_idx,
        layer_type: lt,
        input_layernorm,
        post_attention_layernorm,
        mixer,
        mlp,
        eps: tc.rms_norm_eps,
    })
}

fn load_vision_model(
    ctx: &ComputeContext,
    vc: &crate::qwen35::config::Qwen35VisionConfig,
    weights: &mut HashMap<String, DenseTensor>,
    weight_dtype: ScalarDType,
) -> ComputeResult<Qwen35VisionModel> {
    let take = |w: &mut HashMap<String, DenseTensor>, key: String, dt: ScalarDType| -> ComputeResult<DenseTensor> {
        let t = w.remove(&key).ok_or(ComputeError::InvalidArgument("missing Qwen3.5 vision weight"))?;
        if t.dtype() == dt { Ok(t) } else { t.cast(ctx, dt) }
    };
    let pw_raw = take(weights, "model.visual.patch_embed.proj.weight".to_string(), weight_dtype)?;
    let patch_embed_w = pw_raw.reshape(&[vc.hidden_size as i64, vc.patch_input_dim() as i64])?;
    let patch_embed_b = take(weights, "model.visual.patch_embed.proj.bias".to_string(), ScalarDType::F32)?;
    let pos_embed = take(weights, "model.visual.pos_embed.weight".to_string(), ScalarDType::F32)?;
    let mut blocks = Vec::with_capacity(vc.depth);
    for i in 0..vc.depth {
        let bp = format!("model.visual.blocks.{i}");
        blocks.push(crate::qwen35::vision::Qwen35VisionBlock {
            norm1_w: take(weights, format!("{bp}.norm1.weight"), ScalarDType::F32)?,
            norm1_b: take(weights, format!("{bp}.norm1.bias"), ScalarDType::F32)?,
            norm2_w: take(weights, format!("{bp}.norm2.weight"), ScalarDType::F32)?,
            norm2_b: take(weights, format!("{bp}.norm2.bias"), ScalarDType::F32)?,
            qkv_w: take(weights, format!("{bp}.attn.qkv.weight"), weight_dtype)?,
            qkv_b: take(weights, format!("{bp}.attn.qkv.bias"), ScalarDType::F32)?,
            proj_w: take(weights, format!("{bp}.attn.proj.weight"), weight_dtype)?,
            proj_b: take(weights, format!("{bp}.attn.proj.bias"), ScalarDType::F32)?,
            fc1_w: take(weights, format!("{bp}.mlp.linear_fc1.weight"), weight_dtype)?,
            fc1_b: take(weights, format!("{bp}.mlp.linear_fc1.bias"), ScalarDType::F32)?,
            fc2_w: take(weights, format!("{bp}.mlp.linear_fc2.weight"), weight_dtype)?,
            fc2_b: take(weights, format!("{bp}.mlp.linear_fc2.bias"), ScalarDType::F32)?,
            num_heads: vc.num_heads,
            head_dim: vc.head_dim(),
        });
    }
    Ok(Qwen35VisionModel {
        cfg: vc.clone(),
        patch_embed_w,
        patch_embed_b,
        pos_embed,
        blocks,
        merger_norm_w: take(weights, "model.visual.merger.norm.weight".to_string(), ScalarDType::F32)?,
        merger_norm_b: take(weights, "model.visual.merger.norm.bias".to_string(), ScalarDType::F32)?,
        merger_fc1_w: take(weights, "model.visual.merger.linear_fc1.weight".to_string(), weight_dtype)?,
        merger_fc1_b: take(weights, "model.visual.merger.linear_fc1.bias".to_string(), ScalarDType::F32)?,
        merger_fc2_w: take(weights, "model.visual.merger.linear_fc2.weight".to_string(), weight_dtype)?,
        merger_fc2_b: take(weights, "model.visual.merger.linear_fc2.bias".to_string(), ScalarDType::F32)?,
    })
}

fn discover_safetensors_shards(dir: &Path) -> ComputeResult<Vec<PathBuf>> {
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.exists() {
        let raw = fs::read_to_string(&idx_path)
            .map_err(|_| ComputeError::InvalidArgument("failed to read model.safetensors.index.json"))?;
        let mut names = BTreeSet::new();
        for tok in raw.split('"') {
            if tok.ends_with(".safetensors") {
                names.insert(tok.to_string());
            }
        }
        if !names.is_empty() {
            return Ok(names.into_iter().map(|n| dir.join(n)).collect());
        }
    }
    let mut found = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                found.push(p);
            }
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(ComputeError::InvalidArgument("no .safetensors files found in checkpoint dir"));
    }
    Ok(found)
}
