//! Core Qwen3.5 hybrid decoder layers (Gated DeltaNet, Gated Full Attention, SwiGLU MLP).
//!
//! Weights stay in BF16 or F32 on CPU/CUDA (enabling full 4B weights in ~8.4 GiB BF16 on
//! 16 GiB GPUs via Tensor-Core BF16 `cuBLASLt` GEMM), while norms, partial MRoPE, DeltaNet
//! recurrent states, and TurboQuant rotations execute in F32 for exact parity.

use synop_compute::{
    activation, add, binary_broadcast, matmul, mul, permute_nd, qwen35_causal_conv1d_silu,
    qwen35_gated_deltanet_recurrence, qwen35_partial_mrope, qwen35_rmsnorm_gated,
    qwen35_rmsnorm_zero_centered, slice_dim, swiglu, ActivationOp, BinaryBroadcastOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;

use crate::layers::SplitMix64;
use crate::qwen35::config::{Qwen35LayerType, Qwen35TextConfig};

/// Executes `x [..., in_f] @ w^T [out_f, in_f]`, automatically matching BF16 Tensor-Core GEMM
/// when `w` is stored in BF16 while keeping activations in F32.
pub fn qwen35_linear(
    ctx: &ComputeContext,
    x_f32: &DenseTensor,
    w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let rank = x_f32.rank();
    let in_f = x_f32.dims()[rank - 1];
    let out_f = w.dims()[0];
    let lead = x_f32.numel() / in_f;
    let x2 = x_f32.reshape(&[lead as i64, in_f as i64])?;
    let y2 = if w.dtype() == ScalarDType::BF16 {
        let xb = x2.cast(ctx, ScalarDType::BF16)?;
        matmul(ctx, &xb, w, true)?.cast(ctx, ScalarDType::F32)?
    } else if w.dtype() == ScalarDType::F16 {
        let xh = x2.cast(ctx, ScalarDType::F16)?;
        matmul(ctx, &xh, w, true)?.cast(ctx, ScalarDType::F32)?
    } else {
        matmul(ctx, &x2, w, true)?
    };
    let mut out_shape: Vec<i64> = x_f32.dims()[..rank - 1].iter().map(|&d| d as i64).collect();
    out_shape.push(out_f as i64);
    y2.reshape(&out_shape)
}

/// Embedding table lookup `[vocab, H]` supporting both F32 and BF16 tables -> F32 `[B, S, H]`.
pub fn qwen35_embed_lookup(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &[u32],
    batch: usize,
    seq_len: usize,
) -> ComputeResult<DenseTensor> {
    let h = table.dims()[1];
    let n = ids.len();
    if n != batch * seq_len {
        return Err(ComputeError::InvalidArgument("embed_lookup id count != batch * seq_len"));
    }
    let idx_t = DenseTensor::from_u32_slice(ctx, &[n as i64], ids)?;
    let gathered = synop_compute::qwen35_embedding_f32(ctx, table, &idx_t)?;
    gathered.reshape(&[batch as i64, seq_len as i64, h as i64])
}

pub(crate) fn rand_weight(
    ctx: &ComputeContext,
    shape: &[i64],
    scale: f32,
    dtype: ScalarDType,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    let data: Vec<f32> = (0..n).map(|_| (rng.next_f32_open() * 2.0 - 1.0) * scale).collect();
    let t = DenseTensor::from_f32_slice(ctx, shape, &data)?;
    if dtype == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, dtype) }
}

/// Qwen3.5 Gated DeltaNet linear attention layer (24 of 32 layers in Qwen3.5-4B).
pub struct Qwen35GatedDeltaNet {
    pub in_proj_qkv: DenseTensor, // [2*key_dim + value_dim, hidden]
    pub in_proj_z: DenseTensor,   // [value_dim, hidden]
    pub in_proj_a: DenseTensor,   // [num_v_heads, hidden]
    pub in_proj_b: DenseTensor,   // [num_v_heads, hidden]
    pub conv1d_weight: DenseTensor, // [conv_dim, kernel_size] (F32)
    pub a_log: DenseTensor,       // [num_v_heads] (F32)
    pub dt_bias: DenseTensor,     // [num_v_heads] (F32)
    pub norm_weight: DenseTensor, // [head_v_dim] (F32)
    pub out_proj: DenseTensor,    // [hidden, value_dim]
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl Qwen35GatedDeltaNet {
    pub fn new_random(
        ctx: &ComputeContext,
        cfg: &Qwen35TextConfig,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let h = cfg.hidden_size as i64;
        let kd = cfg.linear_key_dim() as i64;
        let vd = cfg.linear_value_dim() as i64;
        let cd = (2 * kd + vd) as i64;
        let hv = cfg.linear_num_value_heads as i64;
        let k = cfg.linear_conv_kernel_dim as i64;
        let sc = (1.0f32 / (cfg.hidden_size as f32).sqrt()) * 0.5;
        let alog_data: Vec<f32> = (0..cfg.linear_num_value_heads).map(|_| -1.0f32).collect();
        let dtb_data: Vec<f32> = (0..cfg.linear_num_value_heads).map(|_| 0.1f32).collect();
        let nw_data: Vec<f32> = vec![1.0f32; cfg.linear_value_head_dim];
        Ok(Self {
            in_proj_qkv: rand_weight(ctx, &[cd, h], sc, weight_dtype, rng)?,
            in_proj_z: rand_weight(ctx, &[vd, h], sc, weight_dtype, rng)?,
            in_proj_a: rand_weight(ctx, &[hv, h], sc, weight_dtype, rng)?,
            in_proj_b: rand_weight(ctx, &[hv, h], sc, weight_dtype, rng)?,
            conv1d_weight: rand_weight(ctx, &[cd, k], 0.2, ScalarDType::F32, rng)?,
            a_log: DenseTensor::from_f32_slice(ctx, &[hv], &alog_data)?,
            dt_bias: DenseTensor::from_f32_slice(ctx, &[hv], &dtb_data)?,
            norm_weight: DenseTensor::from_f32_slice(ctx, &[cfg.linear_value_head_dim as i64], &nw_data)?,
            out_proj: rand_weight(ctx, &[h, vd], sc, weight_dtype, rng)?,
            num_k_heads: cfg.linear_num_key_heads,
            num_v_heads: cfg.linear_num_value_heads,
            head_k_dim: cfg.linear_key_head_dim,
            head_v_dim: cfg.linear_value_head_dim,
            conv_kernel: cfg.linear_conv_kernel_dim,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Runs Gated DeltaNet on `x: [B, S, H]`, updating `conv_state: [B, C, K-1]` and
    /// `rec_state: [B, H_v, D_k, D_v]` in-place (works identically for prefill `S > 1` & decode `S == 1`).
    pub fn forward_with_state(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        conv_state: &mut DenseTensor,
        rec_state: &mut DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let xd = x.dims();
        let (b, s) = (xd[0], xd[1]);
        let key_dim = self.num_k_heads * self.head_k_dim;
        let val_dim = self.num_v_heads * self.head_v_dim;
        let conv_dim = 2 * key_dim + val_dim;

        // 1. Linear projections
        let mixed_qkv = qwen35_linear(ctx, x, &self.in_proj_qkv)?; // [B, S, conv_dim]
        let z = qwen35_linear(ctx, x, &self.in_proj_z)?; // [B, S, val_dim]
        let a = qwen35_linear(ctx, x, &self.in_proj_a)?; // [B, S, H_v]
        let b_proj = qwen35_linear(ctx, x, &self.in_proj_b)?; // [B, S, H_v]

        // 2. Causal depthwise Conv1d + SiLU (updates conv_state [B, conv_dim, K-1] in-place)
        let qkv_bcs = permute_nd(ctx, &mixed_qkv, &[0, 2, 1])?; // [B, conv_dim, S]
        let conv_out_bcs = qwen35_causal_conv1d_silu(ctx, &qkv_bcs, &self.conv1d_weight, conv_state)?;
        let conv_out = permute_nd(ctx, &conv_out_bcs, &[0, 2, 1])?; // [B, S, conv_dim]

        // 3. Split Q, K, V
        let q_flat = slice_dim(ctx, &conv_out, 2, 0, key_dim)?;
        let k_flat = slice_dim(ctx, &conv_out, 2, key_dim, 2 * key_dim)?;
        let v_flat = slice_dim(ctx, &conv_out, 2, 2 * key_dim, conv_dim)?;

        let q = q_flat.reshape(&[b as i64, s as i64, self.num_k_heads as i64, self.head_k_dim as i64])?;
        let k = k_flat.reshape(&[b as i64, s as i64, self.num_k_heads as i64, self.head_k_dim as i64])?;
        let v = v_flat.reshape(&[b as i64, s as i64, self.num_v_heads as i64, self.head_v_dim as i64])?;

        // 4. Exact Gated DeltaNet recurrence (updates rec_state [B, H_v, D_k, D_v] in-place)
        let core_out = qwen35_gated_deltanet_recurrence(
            ctx,
            &q,
            &k,
            &v,
            &a,
            &b_proj,
            &self.a_log,
            &self.dt_bias,
            rec_state,
        )?; // [B, S, H_v, D_v]

        // 5. Gated RMSNorm (SiLU) + output projection
        let core_2d = core_out.reshape(&[(b * s * self.num_v_heads) as i64, self.head_v_dim as i64])?;
        let z_2d = z.reshape(&[(b * s * self.num_v_heads) as i64, self.head_v_dim as i64])?;
        let normed = qwen35_rmsnorm_gated(ctx, &core_2d, &z_2d, &self.norm_weight, self.eps)?;
        let normed_bsv = normed.reshape(&[b as i64, s as i64, val_dim as i64])?;
        qwen35_linear(ctx, &normed_bsv, &self.out_proj)
    }
}

/// Qwen3.5 Gated Full GQA Attention layer (8 of 32 layers in Qwen3.5-4B + 1 MTP layer).
pub struct Qwen35GatedAttention {
    pub q_proj: DenseTensor, // [H_q * head_dim * 2, hidden] (when attn_output_gate=true)
    pub k_proj: DenseTensor, // [H_kv * head_dim, hidden]
    pub v_proj: DenseTensor, // [H_kv * head_dim, hidden]
    pub o_proj: DenseTensor, // [hidden, H_q * head_dim]
    pub q_norm: DenseTensor, // [head_dim] (F32, Zero-Centered RMSNorm)
    pub k_norm: DenseTensor, // [head_dim] (F32, Zero-Centered RMSNorm)
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub mrope_section: [usize; 3],
    pub attn_output_gate: bool,
    pub eps: f32,
}

/// Projected Q/K/V/Gate tuple ready for either dense/varlen prefill or TurboQuant PagedAttention decode.
pub struct Qwen35ProjectedQkv {
    /// `[B, H_q, S, D]` after `q_norm` and Partial Interleaved MRoPE
    pub q: DenseTensor,
    /// `[B, H_kv, S, D]` after `k_norm` and Partial Interleaved MRoPE
    pub k: DenseTensor,
    /// `[B, H_kv, S, D]`
    pub v: DenseTensor,
    /// Optional `[B, S, H_q * D]` output gate (when `attn_output_gate = true`)
    pub gate: Option<DenseTensor>,
}

impl Qwen35GatedAttention {
    pub fn new_random(
        ctx: &ComputeContext,
        cfg: &Qwen35TextConfig,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let h = cfg.hidden_size as i64;
        let q_out = (cfg.num_attention_heads * cfg.head_dim * if cfg.attn_output_gate { 2 } else { 1 }) as i64;
        let kv_out = (cfg.num_key_value_heads * cfg.head_dim) as i64;
        let o_in = (cfg.num_attention_heads * cfg.head_dim) as i64;
        let sc = (1.0f32 / (cfg.hidden_size as f32).sqrt()) * 0.5;
        let zeros_d = vec![0.0f32; cfg.head_dim];
        Ok(Self {
            q_proj: rand_weight(ctx, &[q_out, h], sc, weight_dtype, rng)?,
            k_proj: rand_weight(ctx, &[kv_out, h], sc, weight_dtype, rng)?,
            v_proj: rand_weight(ctx, &[kv_out, h], sc, weight_dtype, rng)?,
            o_proj: rand_weight(ctx, &[h, o_in], sc, weight_dtype, rng)?,
            q_norm: DenseTensor::from_f32_slice(ctx, &[cfg.head_dim as i64], &zeros_d)?,
            k_norm: DenseTensor::from_f32_slice(ctx, &[cfg.head_dim as i64], &zeros_d)?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_theta,
            mrope_section: cfg.mrope_section,
            attn_output_gate: cfg.attn_output_gate,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Projects `x: [B, S, H]` -> `(q, k, v, gate)` with per-head Zero-Centered `q_norm`/`k_norm`
    /// and Partial Interleaved 3D MRoPE (`pos_thw: [3, B, S]` I32).
    pub fn project_qkv_gate(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        pos_thw: &DenseTensor,
    ) -> ComputeResult<Qwen35ProjectedQkv> {
        let xd = x.dims();
        let (b, s) = (xd[0], xd[1]);
        let q_raw = qwen35_linear(ctx, x, &self.q_proj)?;
        let k_raw = qwen35_linear(ctx, x, &self.k_proj)?;
        let v_raw = qwen35_linear(ctx, x, &self.v_proj)?;

        let (q_unnorm, gate) = if self.attn_output_gate {
            // Official Qwen3.5: q_proj -> view(B, S, H_q, 2*D) -> chunk(2, dim=-1)
            let qg = q_raw.reshape(&[b as i64, s as i64, self.num_heads as i64, (2 * self.head_dim) as i64])?;
            let q_part = slice_dim(ctx, &qg, 3, 0, self.head_dim)?;
            let g_part = slice_dim(ctx, &qg, 3, self.head_dim, 2 * self.head_dim)?
                .reshape(&[b as i64, s as i64, (self.num_heads * self.head_dim) as i64])?;
            (q_part, Some(g_part))
        } else {
            (
                q_raw.reshape(&[b as i64, s as i64, self.num_heads as i64, self.head_dim as i64])?,
                None,
            )
        };

        let k_unnorm = k_raw.reshape(&[b as i64, s as i64, self.num_kv_heads as i64, self.head_dim as i64])?;
        let v_bshd = v_raw.reshape(&[b as i64, s as i64, self.num_kv_heads as i64, self.head_dim as i64])?;

        // Per-head Zero-Centered RMSNorm on Q and K
        let q_normed = qwen35_rmsnorm_zero_centered(ctx, &q_unnorm, &self.q_norm, self.eps)?;
        let k_normed = qwen35_rmsnorm_zero_centered(ctx, &k_normed_compat(&k_unnorm), &self.k_norm, self.eps)?;

        // `[B, S, H, D]` -> `[B, H, S, D]`
        let q_bhsd = permute_nd(ctx, &q_normed, &[0, 2, 1, 3])?;
        let k_bhsd = permute_nd(ctx, &k_normed, &[0, 2, 1, 3])?;
        let v_bhsd = permute_nd(ctx, &v_bshd, &[0, 2, 1, 3])?;

        // Partial Interleaved 3D MRoPE
        let (q_rope, k_rope) = qwen35_partial_mrope(
            ctx,
            &q_bhsd,
            &k_bhsd,
            pos_thw,
            self.rotary_dim,
            self.rope_theta,
            self.mrope_section,
        )?;
        Ok(Qwen35ProjectedQkv {
            q: q_rope,
            k: k_rope,
            v: v_bhsd,
            gate,
        })
    }

    /// Applies sigmoid output gate (`attn_out * sigmoid(gate)`) and projects via `o_proj`.
    /// Expects `attn_out_bshd: [B, S, H_q * D]`.
    pub fn finish_gated_output(
        &self,
        ctx: &ComputeContext,
        attn_out_bshd: &DenseTensor,
        gate: Option<&DenseTensor>,
    ) -> ComputeResult<DenseTensor> {
        let gated = if let Some(g) = gate {
            let sg = activation(ctx, g, ActivationOp::Sigmoid)?;
            mul(ctx, attn_out_bshd, &sg)?
        } else {
            attn_out_bshd.clone()
        };
        qwen35_linear(ctx, &gated, &self.o_proj)
    }
}

#[inline]
fn k_normed_compat(t: &DenseTensor) -> &DenseTensor {
    t
}

/// Qwen3.5 SwiGLU MLP (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
pub struct Qwen35Mlp {
    pub gate_proj: DenseTensor, // [intermediate, hidden]
    pub up_proj: DenseTensor,   // [intermediate, hidden]
    pub down_proj: DenseTensor, // [hidden, intermediate]
}

impl Qwen35Mlp {
    pub fn new_random(
        ctx: &ComputeContext,
        hidden: usize,
        intermediate: usize,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let sc = (1.0f32 / (hidden as f32).sqrt()) * 0.5;
        let sc_d = (1.0f32 / (intermediate as f32).sqrt()) * 0.5;
        Ok(Self {
            gate_proj: rand_weight(ctx, &[intermediate as i64, hidden as i64], sc, weight_dtype, rng)?,
            up_proj: rand_weight(ctx, &[intermediate as i64, hidden as i64], sc, weight_dtype, rng)?,
            down_proj: rand_weight(ctx, &[hidden as i64, intermediate as i64], sc_d, weight_dtype, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let gate = qwen35_linear(ctx, x, &self.gate_proj)?;
        let up = qwen35_linear(ctx, x, &self.up_proj)?;
        let fused = swiglu(ctx, &gate, &up)?;
        qwen35_linear(ctx, &fused, &self.down_proj)
    }
}

/// Token mixer variant inside a [`Qwen35DecoderLayer`].
pub enum Qwen35TokenMixer {
    Linear(Qwen35GatedDeltaNet),
    Full(Qwen35GatedAttention),
}

/// Complete Qwen3.5 Hybrid Decoder Layer.
pub struct Qwen35DecoderLayer {
    pub layer_idx: usize,
    pub layer_type: Qwen35LayerType,
    pub input_layernorm: DenseTensor,          // [H] F32 Zero-Centered
    pub post_attention_layernorm: DenseTensor, // [H] F32 Zero-Centered
    pub mixer: Qwen35TokenMixer,
    pub mlp: Qwen35Mlp,
    pub eps: f32,
}

impl Qwen35DecoderLayer {
    pub fn new_random(
        ctx: &ComputeContext,
        cfg: &Qwen35TextConfig,
        layer_idx: usize,
        layer_type: Qwen35LayerType,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let zeros_h = vec![0.0f32; cfg.hidden_size];
        let mixer = match layer_type {
            Qwen35LayerType::LinearAttention => {
                Qwen35TokenMixer::Linear(Qwen35GatedDeltaNet::new_random(ctx, cfg, weight_dtype, rng)?)
            }
            Qwen35LayerType::FullAttention => {
                Qwen35TokenMixer::Full(Qwen35GatedAttention::new_random(ctx, cfg, weight_dtype, rng)?)
            }
        };
        Ok(Self {
            layer_idx,
            layer_type,
            input_layernorm: DenseTensor::from_f32_slice(ctx, &[cfg.hidden_size as i64], &zeros_h)?,
            post_attention_layernorm: DenseTensor::from_f32_slice(ctx, &[cfg.hidden_size as i64], &zeros_h)?,
            mixer,
            mlp: Qwen35Mlp::new_random(ctx, cfg.hidden_size, cfg.intermediate_size, weight_dtype, rng)?,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Runs the residual MLP tail: `h_out = h + mlp(post_attention_layernorm(h))`.
    pub fn forward_mlp_residual(
        &self,
        ctx: &ComputeContext,
        residual: &DenseTensor,
        attn_delta: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let h1 = add(ctx, residual, attn_delta)?;
        let n2 = qwen35_rmsnorm_zero_centered(ctx, &h1, &self.post_attention_layernorm, self.eps)?;
        let mlp_out = self.mlp.forward(ctx, &n2)?;
        binary_broadcast(ctx, &h1, &mlp_out, BinaryBroadcastOp::Add)
    }
}
