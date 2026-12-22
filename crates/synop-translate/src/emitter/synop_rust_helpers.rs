use super::helpers::UsedHelpers;

pub(super) fn emit_rust_helpers(s: &mut String, h: &UsedHelpers) {
    if h.scale_op {
        s.push_str(
r#"fn synop_scale(ctx: &ComputeContext, x: &DenseTensor, factor: f32) -> ComputeResult<DenseTensor> {
    let mut out = x.clone();
    scale_inplace_f32(ctx, &mut out, factor)?;
    Ok(out)
}

"#,
        );
    }
    if h.transpose_op {
        s.push_str(
r#"fn synop_swapaxes(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim0: i32,
    dim1: i32,
) -> ComputeResult<DenseTensor> {
    let rank = x.rank();
    let resolve = |d: i32| -> usize {
        if d < 0 {
            (rank as i32 + d).max(0) as usize
        } else {
            (d as usize).min(rank.saturating_sub(1))
        }
    };
    let mut perm: Vec<usize> = (0..rank).collect();
    let a = resolve(dim0);
    let b = resolve(dim1);
    perm.swap(a, b);
    permute_nd(ctx, x, &perm)
}

"#,
        );
    }
    if h.causal_mask {
        s.push_str(
r#"fn synop_causal_mask(ctx: &ComputeContext, scores: &DenseTensor) -> ComputeResult<DenseTensor> {
    let dims = scores.dims();
    if dims.len() < 2 {
        return Ok(scores.clone());
    }
    let rows = dims[dims.len() - 2];
    let cols = dims[dims.len() - 1];
    let mut mask_vals = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            mask_vals.push(if c > r { -1.0e9f32 } else { 0.0f32 });
        }
    }
    let mask = DenseTensor::from_f32_slice(ctx, &[rows as i64, cols as i64], &mask_vals)?;
    add(ctx, scores, &mask)
}

"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"pub struct SynopSwiGluMlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl SynopSwiGluMlp {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mk = |in_f: usize, out_f: usize, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        Ok(Self {
            gate_proj: mk(hidden_size, intermediate_size, rng)?,
            up_proj: mk(hidden_size, intermediate_size, rng)?,
            down_proj: mk(intermediate_size, hidden_size, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let gate = self.gate_proj.forward_infer(ctx, x)?;
        let up = self.up_proj.forward_infer(ctx, x)?;
        let gated = swiglu(ctx, &gate, &up)?;
        self.down_proj.forward_infer(ctx, &gated)
    }
}

"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"pub struct SynopGeluMlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl SynopGeluMlp {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mk = |in_f: usize, out_f: usize, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        Ok(Self {
            fc1: mk(hidden_size, intermediate_size, rng)?,
            fc2: mk(intermediate_size, hidden_size, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let h = self.fc1.forward_infer(ctx, x)?;
        let act = activation(ctx, &h, ActivationOp::Gelu)?;
        self.fc2.forward_infer(ctx, &act)
    }
}

"#,
        );
    }
    if h.mha {
        s.push_str(
r#"pub struct SynopMhaBlock {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub causal: bool,
}

impl SynopMhaBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        causal: bool,
        bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mk = |in_f: usize, out_f: usize, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        Ok(Self {
            q_proj: mk(hidden_size, q_dim, rng)?,
            k_proj: mk(hidden_size, kv_dim, rng)?,
            v_proj: mk(hidden_size, kv_dim, rng)?,
            o_proj: mk(q_dim, hidden_size, rng)?,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let (b, s) = if dims.len() == 3 {
            (dims[0] as i64, dims[1] as i64)
        } else {
            (1i64, dims[0] as i64)
        };
        let q = self.q_proj.forward_infer(ctx, x)?
            .reshape(&[b, s, self.num_heads as i64, self.head_dim as i64])?;
        let k = self.k_proj.forward_infer(ctx, x)?
            .reshape(&[b, s, self.num_kv_heads as i64, self.head_dim as i64])?;
        let v = self.v_proj.forward_infer(ctx, x)?
            .reshape(&[b, s, self.num_kv_heads as i64, self.head_dim as i64])?;
        let q_t = transpose_12(ctx, &q)?;
        let k_t = transpose_12(ctx, &k)?;
        let v_t = transpose_12(ctx, &v)?;
        let attn = sdpa(ctx, &q_t, &k_t, &v_t, self.causal)?;
        let merged = transpose_12(ctx, &attn)?
            .reshape(&[b, s, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward_infer(ctx, &merged)
    }
}

"#,
        );
    }
    if h.mla {
        s.push_str(
r#"pub struct SynopMlaBlock {
    pub q_a_proj: Linear,
    pub q_b_proj: Linear,
    pub kv_a_proj: Linear,
    pub kv_b_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub rope_head_dim: usize,
}

impl SynopMlaBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        q_lora_rank: usize,
        rope_head_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let q_out = num_heads * rope_head_dim;
        Ok(Self {
            q_a_proj: Linear::new(ctx, hidden_size, q_lora_rank, rng)?,
            q_b_proj: Linear::new(ctx, q_lora_rank, q_out, rng)?,
            kv_a_proj: Linear::new(ctx, hidden_size, kv_lora_rank + rope_head_dim, rng)?,
            kv_b_proj: Linear::new(ctx, kv_lora_rank + rope_head_dim, q_out, rng)?,
            o_proj: Linear::new(ctx, q_out, hidden_size, rng)?,
            num_heads,
            kv_lora_rank,
            rope_head_dim,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let (b, s) = if dims.len() == 3 {
            (dims[0] as i64, dims[1] as i64)
        } else {
            (1i64, dims[0] as i64)
        };
        let q_lat = self.q_a_proj.forward_infer(ctx, x)?;
        let q = self.q_b_proj.forward_infer(ctx, &q_lat)?
            .reshape(&[b, s, self.num_heads as i64, self.rope_head_dim as i64])?;
        let kv_lat = self.kv_a_proj.forward_infer(ctx, x)?;
        let kv = self.kv_b_proj.forward_infer(ctx, &kv_lat)?
            .reshape(&[b, s, self.num_heads as i64, self.rope_head_dim as i64])?;
        let q_t = transpose_12(ctx, &q)?;
        let kv_t = transpose_12(ctx, &kv)?;
        let attn = sdpa(ctx, &q_t, &kv_t, &kv_t, true)?;
        let merged = transpose_12(ctx, &attn)?
            .reshape(&[b, s, (self.num_heads * self.rope_head_dim) as i64])?;
        self.o_proj.forward_infer(ctx, &merged)
    }
}

"#,
        );
    }
    if h.moe {
        s.push_str(
r#"pub struct SynopMoeExpert {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

impl SynopMoeExpert {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            w1: Linear::new(ctx, hidden_size, intermediate_size, rng)?,
            w2: Linear::new(ctx, intermediate_size, hidden_size, rng)?,
            w3: Linear::new(ctx, hidden_size, intermediate_size, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let g = self.w1.forward_infer(ctx, x)?;
        let u = self.w3.forward_infer(ctx, x)?;
        let act = swiglu(ctx, &g, &u)?;
        self.w2.forward_infer(ctx, &act)
    }
}

pub struct SynopMoeBlock {
    pub gate: Linear,
    pub experts: Vec<SynopMoeExpert>,
    pub top_k: usize,
}

impl SynopMoeBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let gate = Linear::new(ctx, hidden_size, num_experts, rng)?;
        let mut experts = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            experts.push(SynopMoeExpert::new(ctx, hidden_size, intermediate_size, rng)?);
        }
        Ok(Self { gate, experts, top_k })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let _router_probs = softmax(ctx, &self.gate.forward_infer(ctx, x)?)?;
        let active = self.top_k.min(self.experts.len()).max(1);
        let scale = 1.0f32 / (active as f32);
        let mut acc = self.experts[0].forward(ctx, x)?;
        for expert in self.experts.iter().skip(1).take(active.saturating_sub(1)) {
            let y = expert.forward(ctx, x)?;
            acc = add(ctx, &acc, &y)?;
        }
        scale_inplace_f32(ctx, &mut acc, scale)?;
        Ok(acc)
    }
}

"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"pub struct SynopSsmMamba {
    pub in_proj: Linear,
    pub out_proj: Linear,
    pub hidden_size: usize,
    pub state_size: usize,
    pub conv_kernel: usize,
}

impl SynopSsmMamba {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        state_size: usize,
        conv_kernel: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            in_proj: Linear::new(ctx, hidden_size, hidden_size * 2, rng)?,
            out_proj: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            hidden_size,
            state_size,
            conv_kernel,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let proj = self.in_proj.forward_infer(ctx, x)?;
        let act = activation(ctx, &proj, ActivationOp::Silu)?;
        let _ = (self.state_size, self.conv_kernel);
        let reduced = self.out_proj.forward_infer(ctx, x)?;
        let _ = act;
        Ok(reduced)
    }
}

"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"pub enum SynopBlockMlp {
    SwiGlu(SynopSwiGluMlp),
    Gelu(SynopGeluMlp),
}

impl SynopBlockMlp {
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        match self {
            Self::SwiGlu(m) => m.forward(ctx, x),
            Self::Gelu(m) => m.forward(ctx, x),
        }
    }
}

pub struct SynopTransformerBlock {
    pub input_layernorm: RmsNorm,
    pub self_attn: SynopMhaBlock,
    pub post_attention_layernorm: RmsNorm,
    pub mlp: SynopBlockMlp,
    pub pre_norm: bool,
}

impl SynopTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        intermediate_size: usize,
        rms_norm_eps: f32,
        rope_theta: f32,
        pre_norm: bool,
        swiglu: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let head_dim = if num_heads > 0 { hidden_size / num_heads } else { hidden_size };
        let mlp = if swiglu {
            SynopBlockMlp::SwiGlu(SynopSwiGluMlp::new(
                ctx,
                hidden_size,
                intermediate_size,
                false,
                rng,
            )?)
        } else {
            SynopBlockMlp::Gelu(SynopGeluMlp::new(
                ctx,
                hidden_size,
                intermediate_size,
                false,
                rng,
            )?)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(ctx, hidden_size, rms_norm_eps)?,
            self_attn: SynopMhaBlock::new(
                ctx,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                rope_theta,
                true,
                false,
                rng,
            )?,
            post_attention_layernorm: RmsNorm::new(ctx, hidden_size, rms_norm_eps)?,
            mlp,
            pre_norm,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if self.pre_norm {
            let n1 = self.input_layernorm.forward_infer(ctx, x)?;
            let attn = self.self_attn.forward(ctx, &n1)?;
            let h = add(ctx, x, &attn)?;
            let n2 = self.post_attention_layernorm.forward_infer(ctx, &h)?;
            let ff = self.mlp.forward(ctx, &n2)?;
            add(ctx, &h, &ff)
        } else {
            let attn = self.self_attn.forward(ctx, x)?;
            let h = self.input_layernorm.forward_infer(ctx, &add(ctx, x, &attn)?)?;
            let ff = self.mlp.forward(ctx, &h)?;
            self.post_attention_layernorm.forward_infer(ctx, &add(ctx, &h, &ff)?)
        }
    }
}

"#,
        );
    }
    if h.custom_layer {
        s.push_str(
r#"pub struct SynopCustomLayer {
    pub op_name: &'static str,
    pub attrs: &'static str,
}

impl SynopCustomLayer {
    pub const fn new(op_name: &'static str, attrs: &'static str) -> Self {
        Self { op_name, attrs }
    }

    pub fn forward(&self, _ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        // Custom layer hook: replace with native SynOP kernel for `self.op_name`.
        Ok(x.clone())
    }
}

"#,
        );
    }
}
