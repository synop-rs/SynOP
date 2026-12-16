//! Part 6 (`114`–`118`): Non-LLM & General Deep Learning Architecture Modules:
//! - `MultiHeadAttention` (`114`): General Self-Attention & Cross-Attention (ViT / Encoder / Decoder)
//! - `MoeLayer` (`115`): Mixture-of-Experts Router + Multi-Expert FFN
//! - `GruCell` & `Gru` (`116`): Standard Gated Recurrent Unit for Time-Series & Sequence Modeling
//! - `LifNeuron` & `SpikingLinearLayer` (`117`): Pure-Functional Leaky Integrate-and-Fire SNN with BPTT Surrogates
//! - `GcnConv` (`118`): Graph Convolutional Network Message Passing Layer

use synop_autograd::{Tape, TrackedTensor};
use synop_compute::{
    ComputeContext, ComputeResult, DenseTensor, gcn_aggregate, lif_step, sdpa, transpose_12,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::Module;

// ============================================================================
// 114: General MultiHeadAttention (Self-Attention & Cross-Attention)
// ============================================================================

pub struct MultiHeadAttention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl MultiHeadAttention {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        n_heads: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            wq: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            wk: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            wv: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            wo: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            n_heads,
            head_dim: d_model / n_heads,
        })
    }

    pub fn forward_train(
        &self,
        tape: &mut Tape,
        q_in: &TrackedTensor,
        kv_in: &TrackedTensor,
        is_causal: bool,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let qd = q_in.data().dims();
        let kvd = kv_in.data().dims();
        let (b, s_q, d) = (qd[0], qd[1], qd[2]);
        let s_kv = kvd[1];

        let q = self.wq.forward_train(tape, q_in, param_leaves)?;
        let k = self.wk.forward_train(tape, kv_in, param_leaves)?;
        let v = self.wv.forward_train(tape, kv_in, param_leaves)?;

        let q4 = tape.reshape(&q, &[b as i64, s_q as i64, self.n_heads as i64, self.head_dim as i64])?;
        let k4 = tape.reshape(&k, &[b as i64, s_kv as i64, self.n_heads as i64, self.head_dim as i64])?;
        let v4 = tape.reshape(&v, &[b as i64, s_kv as i64, self.n_heads as i64, self.head_dim as i64])?;

        let qt = tape.transpose_12(&q4)?;
        let kt = tape.transpose_12(&k4)?;
        let vt = tape.transpose_12(&v4)?;

        let attn = tape.sdpa(&qt, &kt, &vt, is_causal)?;
        let attn_t = tape.transpose_12(&attn)?;
        let flat = tape.reshape(&attn_t, &[b as i64, s_q as i64, d as i64])?;
        self.wo.forward_train(tape, &flat, param_leaves)
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        q_in: &DenseTensor,
        kv_in: &DenseTensor,
        is_causal: bool,
    ) -> ComputeResult<DenseTensor> {
        let qd = q_in.dims();
        let kvd = kv_in.dims();
        let (b, s_q, d) = (qd[0], qd[1], qd[2]);
        let s_kv = kvd[1];

        let q = self.wq.forward_infer(ctx, q_in)?;
        let k = self.wk.forward_infer(ctx, kv_in)?;
        let v = self.wv.forward_infer(ctx, kv_in)?;

        let q4 = q.reshape(&[b as i64, s_q as i64, self.n_heads as i64, self.head_dim as i64])?;
        let k4 = k.reshape(&[b as i64, s_kv as i64, self.n_heads as i64, self.head_dim as i64])?;
        let v4 = v.reshape(&[b as i64, s_kv as i64, self.n_heads as i64, self.head_dim as i64])?;

        let qt = transpose_12(ctx, &q4)?;
        let kt = transpose_12(ctx, &k4)?;
        let vt = transpose_12(ctx, &v4)?;

        let (attn, _) = sdpa(ctx, &qt, &kt, &vt, is_causal)?;
        let attn_t = transpose_12(ctx, &attn)?;
        let flat = attn_t.reshape(&[b as i64, s_q as i64, d as i64])?;
        self.wo.forward_infer(ctx, &flat)
    }
}

impl Module for MultiHeadAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.wq.param_refs();
        v.extend(self.wk.param_refs());
        v.extend(self.wv.param_refs());
        v.extend(self.wo.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.wq.param_muts();
        v.extend(self.wk.param_muts());
        v.extend(self.wv.param_muts());
        v.extend(self.wo.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = self.wq.named_parameters(&format!("{p}q_proj"));
        v.extend(self.wk.named_parameters(&format!("{p}k_proj")));
        v.extend(self.wv.named_parameters(&format!("{p}v_proj")));
        v.extend(self.wo.named_parameters(&format!("{p}o_proj")));
        v
    }
}

// ============================================================================
// 115: Mixture-of-Experts (`MoeLayer`: Router + E Experts)
// ============================================================================

pub struct MoeExpert {
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct MoeLayer {
    pub router: Linear,
    pub experts: Vec<MoeExpert>,
    pub num_experts: usize,
    pub d_model: usize,
}

impl MoeLayer {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        d_ff: usize,
        num_experts: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let router = Linear::new(ctx, d_model, num_experts, rng)?;
        let mut experts = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            experts.push(MoeExpert {
                fc1: Linear::new_with_bias(ctx, d_model, d_ff, rng)?,
                fc2: Linear::new_with_bias(ctx, d_ff, d_model, rng)?,
            });
        }
        Ok(Self {
            router,
            experts,
            num_experts,
            d_model,
        })
    }

    /// Differentiable MoE forward on `[N, D]`: computes `sum_e softmax(router(x))[:, e] * expert_e(x)`.
    /// Returns `(output[N, D], router_probs[N, E])`.
    pub fn forward_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor)> {
        let n = x.data().dims()[0];
        let d = self.d_model;
        let router_logits = self.router.forward_train(tape, x, param_leaves)?;
        let probs = tape.softmax(&router_logits)?; // [N, E]

        let mut acc: Option<TrackedTensor> = None;
        for (e, exp) in self.experts.iter().enumerate() {
            let h = exp.fc1.forward_train(tape, x, param_leaves)?;
            let a = tape.gelu(&h)?;
            let ey = exp.fc2.forward_train(tape, &a, param_leaves)?; // [N, D]

            // Extract gate weight `probs[:, e]` via constant one-hot selector `[E, D]` broadcast!
            let mut sel = vec![0.0f32; self.num_experts * d];
            for j in 0..d {
                sel[e * d + j] = 1.0;
            }
            let sel_t = DenseTensor::from_f32_slice(
                tape.ctx(),
                &[self.num_experts as i64, d as i64],
                &sel,
            )?;
            let sel_leaf = tape.leaf(sel_t, false);
            let gate_nd = tape.matmul(&probs, &sel_leaf, false)?; // [N, D] where every col == probs[:, e]
            let weighted = tape.mul(&ey, &gate_nd)?;
            acc = Some(match acc {
                Some(prev) => tape.add(&prev, &weighted)?,
                None => weighted,
            });
        }
        let out = match acc {
            Some(a) => a,
            None => {
                let z = DenseTensor::zeros_f32(tape.ctx(), &[n as i64, d as i64])?;
                tape.leaf(z, false)
            }
        };
        Ok((out, probs))
    }
}

impl Module for MoeLayer {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.router.param_refs();
        for e in &self.experts {
            v.extend(e.fc1.param_refs());
            v.extend(e.fc2.param_refs());
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.router.param_muts();
        for e in &mut self.experts {
            v.extend(e.fc1.param_muts());
            v.extend(e.fc2.param_muts());
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = self.router.named_parameters(&format!("{p}router"));
        for (i, e) in self.experts.iter().enumerate() {
            v.extend(e.fc1.named_parameters(&format!("{p}experts.{i}.fc1")));
            v.extend(e.fc2.named_parameters(&format!("{p}experts.{i}.fc2")));
        }
        v
    }
}

// ============================================================================
// 116: Standard Gated Recurrent Unit (`GruCell` for Time-Series & Sequences)
// ============================================================================

pub struct GruCell {
    pub w_ir: Linear,
    pub w_hr: Linear,
    pub w_iz: Linear,
    pub w_hz: Linear,
    pub w_in: Linear,
    pub w_hn: Linear,
    pub hidden_size: usize,
}

impl GruCell {
    pub fn new(
        ctx: &ComputeContext,
        input_size: usize,
        hidden_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            w_ir: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_hr: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            w_iz: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_hz: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            w_in: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_hn: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            hidden_size,
        })
    }

    /// Unrolls `GruCell` over a sequence of `xs: &[TrackedTensor]` (each `[B, D_in]`),
    /// sharing the EXACT same 12 parameter leaves across all time steps (true BPTT)!
    /// Returns final hidden state `h_T [B, H]`.
    pub fn unroll_train(
        &self,
        tape: &mut Tape,
        xs: &[TrackedTensor],
        h0: &TrackedTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        // Register each weight & bias ONCE on the tape so gradients accumulate across all T steps!
        let register = |lin: &Linear, tape: &mut Tape, leaves: &mut Vec<TrackedTensor>| {
            let w = tape.leaf(lin.weight.clone(), true);
            leaves.push(w.clone());
            let b = lin.bias.as_ref().map(|bt| {
                let bl = tape.leaf(bt.clone(), true);
                leaves.push(bl.clone());
                bl
            });
            (w, b)
        };
        let (wir, bir) = register(&self.w_ir, tape, param_leaves);
        let (whr, bhr) = register(&self.w_hr, tape, param_leaves);
        let (wiz, biz) = register(&self.w_iz, tape, param_leaves);
        let (whz, bhz) = register(&self.w_hz, tape, param_leaves);
        let (win, bin) = register(&self.w_in, tape, param_leaves);
        let (whn, bhn) = register(&self.w_hn, tape, param_leaves);

        let apply_lin = |tape: &mut Tape,
                         inp: &TrackedTensor,
                         w: &TrackedTensor,
                         b: &Option<TrackedTensor>|
         -> ComputeResult<TrackedTensor> {
            let y = tape.matmul(inp, w, true)?;
            if let Some(bl) = b {
                tape.add_bias(&y, bl, 1)
            } else {
                Ok(y)
            }
        };

        let mut h = h0.clone();
        let b_size = h0.data().dims()[0];
        let ones_t = DenseTensor::from_f32_slice(
            tape.ctx(),
            &[b_size as i64, self.hidden_size as i64],
            &vec![1.0f32; b_size * self.hidden_size],
        )?;
        let ones = tape.leaf(ones_t, false);

        for x_t in xs {
            let r_pre = {
                let a = apply_lin(tape, x_t, &wir, &bir)?;
                let b = apply_lin(tape, &h, &whr, &bhr)?;
                tape.add(&a, &b)?
            };
            let r = tape.sigmoid(&r_pre)?;

            let z_pre = {
                let a = apply_lin(tape, x_t, &wiz, &biz)?;
                let b = apply_lin(tape, &h, &whz, &bhz)?;
                tape.add(&a, &b)?
            };
            let z = tape.sigmoid(&z_pre)?;

            let n_pre = {
                let a = apply_lin(tape, x_t, &win, &bin)?;
                let bh = apply_lin(tape, &h, &whn, &bhn)?;
                let r_bh = tape.mul(&r, &bh)?;
                tape.add(&a, &r_bh)?
            };
            let n_cand = tape.tanh(&n_pre)?;

            let one_minus_z = tape.sub(&ones, &z)?;
            let t1 = tape.mul(&one_minus_z, &n_cand)?;
            let t2 = tape.mul(&z, &h)?;
            h = tape.add(&t1, &t2)?;
        }
        Ok(h)
    }
}

impl Module for GruCell {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        for l in [&self.w_ir, &self.w_hr, &self.w_iz, &self.w_hz, &self.w_in, &self.w_hn] {
            v.extend(l.param_refs());
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        for l in [
            &mut self.w_ir,
            &mut self.w_hr,
            &mut self.w_iz,
            &mut self.w_hz,
            &mut self.w_in,
            &mut self.w_hn,
        ] {
            v.extend(l.param_muts());
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = Vec::new();
        for (name, l) in [
            ("w_ir", &self.w_ir),
            ("w_hr", &self.w_hr),
            ("w_iz", &self.w_iz),
            ("w_hz", &self.w_hz),
            ("w_in", &self.w_in),
            ("w_hn", &self.w_hn),
        ] {
            v.extend(l.named_parameters(&format!("{p}{name}")));
        }
        v
    }
}

// ============================================================================
// 117: Pure-Functional LIF Spiking Neuron (`LifNeuron`)
// ============================================================================

pub struct LifNeuron {
    pub beta: f32,
    pub threshold: f32,
    pub surrogate_alpha: f32,
}

impl LifNeuron {
    pub const fn new(beta: f32, threshold: f32, surrogate_alpha: f32) -> Self {
        Self {
            beta,
            threshold,
            surrogate_alpha,
        }
    }

    pub fn step_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        v_prev: &TrackedTensor,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor)> {
        tape.lif_step(x, v_prev, self.beta, self.threshold, self.surrogate_alpha)
    }

    pub fn step_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        v_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        let (s, vn, _) = lif_step(ctx, x, v_prev, self.beta, self.threshold)?;
        Ok((s, vn))
    }
}

// ============================================================================
// 118: Graph Convolutional Network Layer (`GcnConv`: A_norm @ X @ W + b)
// ============================================================================

pub struct GcnConv {
    pub lin: Linear,
}

impl GcnConv {
    pub fn new(
        ctx: &ComputeContext,
        in_features: usize,
        out_features: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            lin: Linear::new_with_bias(ctx, in_features, out_features, rng)?,
        })
    }

    pub fn forward_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        edge_src: &DenseTensor,
        edge_dst: &DenseTensor,
        edge_weight: &DenseTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let h = self.lin.forward_train(tape, x, param_leaves)?;
        tape.gcn_aggregate(&h, edge_src, edge_dst, edge_weight)
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        edge_src: &DenseTensor,
        edge_dst: &DenseTensor,
        edge_weight: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let h = self.lin.forward_infer(ctx, x)?;
        gcn_aggregate(ctx, &h, edge_src, edge_dst, edge_weight)
    }
}

impl Module for GcnConv {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.lin.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.lin.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.lin.named_parameters(prefix)
    }
}
