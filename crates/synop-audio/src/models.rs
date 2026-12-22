//! Speech & Audio Sequence Models (`synop-audio::models`: Conformer, RNN-T, RVQ, FSQ).

#![allow(unused_imports)]
use synop_compute::{
    activation, add, binary_broadcast, conv1d, mul, permute_nd, rnnt_loss_fwd_bwd,
    scale_inplace_f32, sdpa, slice_dim, transpose_12, ActivationOp, BinaryBroadcastOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_nn::layers::{Embedding, Linear, RmsNorm, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

// ============================================================================
// 2. RNN-Transducer ASR Model (`RnntTransducerModel` + Joint + Greedy Decode)
// ============================================================================

/// Complete RNN-Transducer (RNN-T) Speech Recognition Head:
/// Acoustic Encoder projection + Label Prediction Network + Additive-Tanh Joint Network +
/// live GPU/CPU `rnnt_loss_fwd_bwd` & greedy streaming decode.
pub struct RnntTransducerModel {
    pub d_model: usize,
    pub joint_dim: usize,
    pub vocab_size: usize,
    pub blank_id: usize,
    pub enc_proj: Linear,
    pub pred_embed: Embedding,
    pub pred_proj: Linear,
    pub joint_out: Linear,
}

impl RnntTransducerModel {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        joint_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            d_model,
            joint_dim,
            vocab_size,
            blank_id,
            enc_proj: Linear::new_with_bias(ctx, d_model, joint_dim, rng)?,
            pred_embed: Embedding::new(ctx, vocab_size, d_model, rng)?,
            pred_proj: Linear::new_with_bias(ctx, d_model, joint_dim, rng)?,
            joint_out: Linear::new_with_bias(ctx, joint_dim, vocab_size, rng)?,
        })
    }

    /// Computes `[B, T, U, V]` joint logits from encoder frames `[B, T, D]` and label prefix `[B, U]`.
    /// 100% device-resident via `binary_broadcast(Add)` + `activation(Tanh)` (zero D2H).
    pub fn forward_joint(
        &self,
        ctx: &ComputeContext,
        enc_frames: &DenseTensor,
        pred_tokens: &[u32],
        batch: usize,
        u_len: usize,
    ) -> ComputeResult<DenseTensor> {
        let ed = enc_frames.dims();
        let t_len = if enc_frames.rank() == 3 { ed[1] } else { ed[0] / batch };
        let jd = self.joint_dim;
        let enc_flat = enc_frames.reshape(&[(batch * t_len) as i64, self.d_model as i64])?;
        let eh_4d = self
            .enc_proj
            .forward_infer(ctx, &enc_flat)?
            .reshape(&[batch as i64, t_len as i64, 1, jd as i64])?;

        let p_ids = DenseTensor::from_slice::<u32>(ctx, &[pred_tokens.len() as i64], pred_tokens)?;
        let p_emb = self.pred_embed.forward_infer(ctx, &p_ids)?;
        let ph_4d = self
            .pred_proj
            .forward_infer(ctx, &p_emb)?
            .reshape(&[batch as i64, 1, u_len as i64, jd as i64])?;

        let sum_4d = binary_broadcast(ctx, &eh_4d, &ph_4d, BinaryBroadcastOp::Add)?;
        let jin_t = activation(ctx, &sum_4d, ActivationOp::Tanh)?
            .reshape(&[(batch * t_len * u_len) as i64, jd as i64])?;
        let logits2d = self.joint_out.forward_infer(ctx, &jin_t)?;
        logits2d.reshape(&[batch as i64, t_len as i64, u_len as i64, self.vocab_size as i64])
    }

    /// Computes exact RNN-T loss and joint logit gradients on CPU or GPU VRAM.
    pub fn compute_rnnt_loss(
        &self,
        ctx: &ComputeContext,
        enc_frames: &DenseTensor,
        targets: &[i32],
        logit_lens: &[i32],
        target_lens: &[i32],
        u_max: usize,
    ) -> ComputeResult<(f32, DenseTensor)> {
        let batch = logit_lens.len();
        let mut pred_tokens = vec![self.blank_id as u32; batch * u_max];
        for b in 0..batch {
            for u in 1..u_max {
                pred_tokens[b * u_max + u] = targets[b * (u_max - 1) + (u - 1)] as u32;
            }
        }
        let logits = self.forward_joint(ctx, enc_frames, &pred_tokens, batch, u_max)?;
        rnnt_loss_fwd_bwd(ctx, &logits, targets, logit_lens, target_lens, self.blank_id as i32)
    }

    /// Streaming greedy RNN-T decoder on single utterance `[T, D]`.
    pub fn greedy_decode(
        &self,
        ctx: &ComputeContext,
        enc_frames: &DenseTensor,
        max_symbols_per_step: usize,
    ) -> ComputeResult<Vec<u32>> {
        let t_len = enc_frames.dims()[0];
        let eh = self.enc_proj.forward_infer(ctx, enc_frames)?.to_vec::<f32>(ctx)?;
        let jd = self.joint_dim;
        let mut hyp: Vec<u32> = Vec::new();
        let mut last_tok = self.blank_id as u32;

        for t in 0..t_len {
            let e_off = t * jd;
            for _ in 0..max_symbols_per_step.max(1) {
                let p_id = DenseTensor::from_slice::<u32>(ctx, &[1], &[last_tok])?;
                let p_emb = self.pred_embed.forward_infer(ctx, &p_id)?;
                let ph = self.pred_proj.forward_infer(ctx, &p_emb)?.to_vec::<f32>(ctx)?;
                let mut jin = vec![0.0f32; jd];
                for j in 0..jd {
                    jin[j] = (eh[e_off + j] + ph[j]).tanh();
                }
                let jt = DenseTensor::from_f32_slice(ctx, &[1, jd as i64], &jin)?;
                let lv = self.joint_out.forward_infer(ctx, &jt)?.to_vec::<f32>(ctx)?;
                if lv.iter().any(|v| !v.is_finite()) {
                    return Err(ComputeError::InvalidArgument(
                        "RnntTransducerModel::greedy_decode: non-finite logits encountered",
                    ));
                }
                let best = lv
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(self.blank_id as u32);
                if best == self.blank_id as u32 {
                    break;
                }
                hyp.push(best);
                last_tok = best;
            }
        }
        Ok(hyp)
    }
}

impl Module for RnntTransducerModel {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.enc_proj.param_refs();
        p.extend(self.pred_embed.param_refs());
        p.extend(self.pred_proj.param_refs());
        p.extend(self.joint_out.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.enc_proj.param_muts();
        p.extend(self.pred_embed.param_muts());
        p.extend(self.pred_proj.param_muts());
        p.extend(self.joint_out.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.enc_proj.named_parameters(&join_param_path(prefix, "enc_proj"));
        p.extend(self.pred_embed.named_parameters(&join_param_path(prefix, "pred_embed")));
        p.extend(self.pred_proj.named_parameters(&join_param_path(prefix, "pred_proj")));
        p.extend(self.joint_out.named_parameters(&join_param_path(prefix, "joint_out")));
        p
    }
}

impl PortModule for RnntTransducerModel {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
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
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let rows = x.dims()[0];
        let eh = self
            .enc_proj
            .forward_infer_with_overlay(ctx, x, &join_param_path(prefix, "enc_proj"), overlay)?
            .to_vec::<f32>(ctx)?;
        let p_id = DenseTensor::from_slice::<u32>(ctx, &[1], &[self.blank_id as u32])?;
        let p_emb = self.pred_embed.forward_infer_with_overlay(
            ctx,
            &p_id,
            &join_param_path(prefix, "pred_embed"),
            overlay,
        )?;
        let ph = self
            .pred_proj
            .forward_infer_with_overlay(ctx, &p_emb, &join_param_path(prefix, "pred_proj"), overlay)?
            .to_vec::<f32>(ctx)?;
        let jd = self.joint_dim;
        let mut jin = vec![0.0f32; rows * jd];
        for r in 0..rows {
            for j in 0..jd {
                jin[r * jd + j] = (eh[r * jd + j] + ph[j]).tanh();
            }
        }
        let jt = DenseTensor::from_f32_slice(ctx, &[rows as i64, jd as i64], &jin)?;
        let logits = self.joint_out.forward_infer_with_overlay(
            ctx,
            &jt,
            &join_param_path(prefix, "joint_out"),
            overlay,
        )?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, logits))
    }
}


pub struct ConformerBlock {
    pub d_model: usize,
    pub num_heads: usize,
    pub conv_kernel: usize,
    pub ffn1_up: Linear,
    pub ffn1_down: Linear,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub conv_pw1: Linear,
    /// Depthwise 1D convolution kernel `[d_model, conv_kernel]`.
    pub conv_dw: DenseTensor,
    pub conv_pw2: Linear,
    pub ffn2_up: Linear,
    pub ffn2_down: Linear,
    pub norm_ffn1: RmsNorm,
    pub norm_attn: RmsNorm,
    pub norm_conv: RmsNorm,
    pub norm_ffn2: RmsNorm,
    pub norm_final: RmsNorm,
}

impl ConformerBlock {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        num_heads: usize,
        ffn_hidden: usize,
        conv_kernel: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || num_heads == 0 || d_model % num_heads != 0 || conv_kernel % 2 == 0 {
            return Err(ComputeError::InvalidArgument(
                "ConformerBlock: require d_model % num_heads == 0 and odd conv_kernel",
            ));
        }
        let dw_std = (1.0 / (conv_kernel as f32)).sqrt();
        let dw_v: Vec<f32> = (0..d_model * conv_kernel)
            .map(|_| rng.next_normal(dw_std))
            .collect();
        Ok(Self {
            d_model,
            num_heads,
            conv_kernel,
            ffn1_up: Linear::new_with_bias(ctx, d_model, ffn_hidden, rng)?,
            ffn1_down: Linear::new_with_bias(ctx, ffn_hidden, d_model, rng)?,
            q_proj: Linear::new(ctx, d_model, d_model, rng)?,
            k_proj: Linear::new(ctx, d_model, d_model, rng)?,
            v_proj: Linear::new(ctx, d_model, d_model, rng)?,
            o_proj: Linear::new(ctx, d_model, d_model, rng)?,
            conv_pw1: Linear::new_with_bias(ctx, d_model, 2 * d_model, rng)?,
            conv_dw: DenseTensor::from_f32_slice(
                ctx,
                &[d_model as i64, conv_kernel as i64],
                &dw_v,
            )?,
            conv_pw2: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            ffn2_up: Linear::new_with_bias(ctx, d_model, ffn_hidden, rng)?,
            ffn2_down: Linear::new_with_bias(ctx, ffn_hidden, d_model, rng)?,
            norm_ffn1: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_attn: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_conv: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_ffn2: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_final: RmsNorm::new(ctx, d_model, 1e-6)?,
        })
    }

    fn run_ffn_overlay(
        ctx: &ComputeContext,
        x: &DenseTensor,
        up: &Linear,
        up_prefix: &str,
        down: &Linear,
        down_prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let u = up.forward_infer_with_overlay(ctx, x, up_prefix, overlay)?;
        let act = activation(ctx, &u, ActivationOp::Silu)?;
        down.forward_infer_with_overlay(ctx, &act, down_prefix, overlay)
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_infer_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Device-resident Conformer forward pass (L1 `sdpa` + `activation(Silu)` + `add`) with live [`ParamOverlay`].
    pub fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let t_len = dims[0];
        let d = self.d_model;
        let hd = d / self.num_heads;

        // 1. Half-step Macaron FFN 1 (device-resident)
        let f1_in = self.norm_ffn1.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "norm_ffn1"),
            overlay,
        )?;
        let mut f1 = Self::run_ffn_overlay(
            ctx,
            &f1_in,
            &self.ffn1_up,
            &join_param_path(prefix, "ffn1_up"),
            &self.ffn1_down,
            &join_param_path(prefix, "ffn1_down"),
            overlay,
        )?;
        scale_inplace_f32(ctx, &mut f1, 0.5)?;
        let h_after_f1 = add(ctx, x, &f1)?;

        // 2. Multi-Head Self-Attention via L1 `sdpa` (device-resident)
        let a_in = self.norm_attn.forward_infer_with_overlay(
            ctx,
            &h_after_f1,
            &join_param_path(prefix, "norm_attn"),
            overlay,
        )?;
        let q = self.q_proj.forward_infer_with_overlay(
            ctx,
            &a_in,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k = self.k_proj.forward_infer_with_overlay(
            ctx,
            &a_in,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v = self.v_proj.forward_infer_with_overlay(
            ctx,
            &a_in,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;
        let qh = transpose_12(ctx, &q.reshape(&[1, t_len as i64, self.num_heads as i64, hd as i64])?)?;
        let kh = transpose_12(ctx, &k.reshape(&[1, t_len as i64, self.num_heads as i64, hd as i64])?)?;
        let vh = transpose_12(ctx, &v.reshape(&[1, t_len as i64, self.num_heads as i64, hd as i64])?)?;
        let (attn_h, _) = sdpa(ctx, &qh, &kh, &vh, false)?;
        let attn_t = transpose_12(ctx, &attn_h)?.reshape(&[t_len as i64, d as i64])?;
        let ao = self.o_proj.forward_infer_with_overlay(
            ctx,
            &attn_t,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;
        let h_after_attn = add(ctx, &h_after_f1, &ao)?;

        // 3. Conformer Convolution Module (100% device-resident: Pointwise GLU -> Depthwise Conv1d -> SiLU -> Pointwise, zero D2H)
        let c_in = self.norm_conv.forward_infer_with_overlay(
            ctx,
            &h_after_attn,
            &join_param_path(prefix, "norm_conv"),
            overlay,
        )?;
        let pw1 = self.conv_pw1.forward_infer_with_overlay(
            ctx,
            &c_in,
            &join_param_path(prefix, "conv_pw1"),
            overlay,
        )?;
        let glu_a = slice_dim(ctx, &pw1, 1, 0, d)?;
        let glu_b = activation(ctx, &slice_dim(ctx, &pw1, 1, d, 2 * d)?, ActivationOp::Sigmoid)?;
        let glu = mul(ctx, &glu_a, &glu_b)?;

        let dw_t_ov = overlay.resolve(ctx, &join_param_path(prefix, "conv_dw"), &self.conv_dw)?;
        let pad = self.conv_kernel / 2;
        // [T, D] -> [1, D, T]; depthwise conv1d weight [D, 1, K], groups=D -> [1, D, T_out] -> [T, D]
        let glu_1dt = permute_nd(ctx, &glu, &[1, 0])?.reshape(&[1, d as i64, t_len as i64])?;
        let dw_w = dw_t_ov.reshape(&[d as i64, 1, self.conv_kernel as i64])?;
        let dw_conv = conv1d(ctx, &glu_1dt, &dw_w, None, 1, pad, 1, d)?;
        let dw_act = activation(ctx, &dw_conv, ActivationOp::Silu)?;
        let dw_out_len = dw_act.dims()[2];
        let dw_cropped = if dw_out_len > t_len {
            slice_dim(ctx, &dw_act, 2, 0, t_len)?
        } else {
            dw_act
        };
        let dw_t = permute_nd(ctx, &dw_cropped.reshape(&[d as i64, t_len as i64])?, &[1, 0])?;
        let co = self.conv_pw2.forward_infer_with_overlay(
            ctx,
            &dw_t,
            &join_param_path(prefix, "conv_pw2"),
            overlay,
        )?;
        let h_after_conv = add(ctx, &h_after_attn, &co)?;

        // 4. Half-step Macaron FFN 2 + Final Norm (device-resident)
        let f2_in = self.norm_ffn2.forward_infer_with_overlay(
            ctx,
            &h_after_conv,
            &join_param_path(prefix, "norm_ffn2"),
            overlay,
        )?;
        let mut f2 = Self::run_ffn_overlay(
            ctx,
            &f2_in,
            &self.ffn2_up,
            &join_param_path(prefix, "ffn2_up"),
            &self.ffn2_down,
            &join_param_path(prefix, "ffn2_down"),
            overlay,
        )?;
        scale_inplace_f32(ctx, &mut f2, 0.5)?;
        let h_final = add(ctx, &h_after_conv, &f2)?;
        self.norm_final.forward_infer_with_overlay(
            ctx,
            &h_final,
            &join_param_path(prefix, "norm_final"),
            overlay,
        )
    }
}

impl Module for ConformerBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.ffn1_up.param_refs();
        p.extend(self.ffn1_down.param_refs());
        p.extend(self.q_proj.param_refs());
        p.extend(self.k_proj.param_refs());
        p.extend(self.v_proj.param_refs());
        p.extend(self.o_proj.param_refs());
        p.extend(self.conv_pw1.param_refs());
        p.push(&self.conv_dw);
        p.extend(self.conv_pw2.param_refs());
        p.extend(self.ffn2_up.param_refs());
        p.extend(self.ffn2_down.param_refs());
        p.extend(self.norm_ffn1.param_refs());
        p.extend(self.norm_attn.param_refs());
        p.extend(self.norm_conv.param_refs());
        p.extend(self.norm_ffn2.param_refs());
        p.extend(self.norm_final.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.ffn1_up.param_muts();
        p.extend(self.ffn1_down.param_muts());
        p.extend(self.q_proj.param_muts());
        p.extend(self.k_proj.param_muts());
        p.extend(self.v_proj.param_muts());
        p.extend(self.o_proj.param_muts());
        p.extend(self.conv_pw1.param_muts());
        p.push(&mut self.conv_dw);
        p.extend(self.conv_pw2.param_muts());
        p.extend(self.ffn2_up.param_muts());
        p.extend(self.ffn2_down.param_muts());
        p.extend(self.norm_ffn1.param_muts());
        p.extend(self.norm_attn.param_muts());
        p.extend(self.norm_conv.param_muts());
        p.extend(self.norm_ffn2.param_muts());
        p.extend(self.norm_final.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.ffn1_up.named_parameters(&join_param_path(prefix, "ffn1_up"));
        p.extend(self.ffn1_down.named_parameters(&join_param_path(prefix, "ffn1_down")));
        p.extend(self.q_proj.named_parameters(&join_param_path(prefix, "q_proj")));
        p.extend(self.k_proj.named_parameters(&join_param_path(prefix, "k_proj")));
        p.extend(self.v_proj.named_parameters(&join_param_path(prefix, "v_proj")));
        p.extend(self.o_proj.named_parameters(&join_param_path(prefix, "o_proj")));
        p.extend(self.conv_pw1.named_parameters(&join_param_path(prefix, "conv_pw1")));
        p.push((join_param_path(prefix, "conv_dw"), &self.conv_dw));
        p.extend(self.conv_pw2.named_parameters(&join_param_path(prefix, "conv_pw2")));
        p.extend(self.ffn2_up.named_parameters(&join_param_path(prefix, "ffn2_up")));
        p.extend(self.ffn2_down.named_parameters(&join_param_path(prefix, "ffn2_down")));
        p.extend(self.norm_ffn1.named_parameters(&join_param_path(prefix, "norm_ffn1")));
        p.extend(self.norm_attn.named_parameters(&join_param_path(prefix, "norm_attn")));
        p.extend(self.norm_conv.named_parameters(&join_param_path(prefix, "norm_conv")));
        p.extend(self.norm_ffn2.named_parameters(&join_param_path(prefix, "norm_ffn2")));
        p.extend(self.norm_final.named_parameters(&join_param_path(prefix, "norm_final")));
        p
    }
}

impl PortModule for ConformerBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let y = self.forward_infer(ctx, x)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let y = self.forward_infer_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}

/// Residual Vector Quantizer (EnCodec / SoundStream / AudioLM RVQ) with multi-stage codebooks,
/// commitment loss, and EMA codebook updates.
pub struct ResidualVectorQuantizer {
    pub num_quantizers: usize,
    pub codebook_size: usize,
    pub dim: usize,
    pub ema_decay: f32,
    /// Per-stage codebook `[num_quantizers][codebook_size * dim]`.
    pub codebooks: Vec<Vec<f32>>,
    pub ema_counts: Vec<Vec<f32>>,
}

impl ResidualVectorQuantizer {
    pub fn new(
        num_quantizers: usize,
        codebook_size: usize,
        dim: usize,
        ema_decay: f32,
        rng: &mut SplitMix64,
    ) -> Self {
        let mut codebooks = Vec::with_capacity(num_quantizers);
        let mut ema_counts = Vec::with_capacity(num_quantizers);
        let std = (1.0 / (dim as f32)).sqrt();
        for _ in 0..num_quantizers {
            codebooks.push((0..codebook_size * dim).map(|_| rng.next_normal(std)).collect());
            ema_counts.push(vec![1.0f32; codebook_size]);
        }
        Self {
            num_quantizers,
            codebook_size,
            dim,
            ema_decay,
            codebooks,
            ema_counts,
        }
    }

    /// Quantizes `x [N, dim]` across all RVQ stages.
    /// Returns `(quantized [N, dim], codes [num_quantizers][N], commitment_loss)`.
    pub fn quantize(
        &mut self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        update_ema: bool,
    ) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)> {
        let d_arr = x.dims();
        let n = d_arr[0];
        if x.rank() != 2 || d_arr[1] != self.dim {
            return Err(ComputeError::InvalidArgument(
                "ResidualVectorQuantizer: expected [N, dim]",
            ));
        }
        let mut residual = x.to_vec::<f32>(ctx)?;
        let mut quantized = vec![0.0f32; n * self.dim];
        let mut all_codes = Vec::with_capacity(self.num_quantizers);
        let mut commit_loss = 0.0f64;

        for q in 0..self.num_quantizers {
            let mut stage_codes = vec![0usize; n];
            let mut stage_d2 = vec![0.0f32; n];
            let cb = &self.codebooks[q];
            let dim = self.dim;
            let cb_size = self.codebook_size;
            let find_nearest = |i: usize, code_slot: &mut [usize], d2_slot: &mut [f32]| {
                let r_row = &residual[i * dim..(i + 1) * dim];
                let mut best_k = 0usize;
                let mut best_d2 = f32::INFINITY;
                for k in 0..cb_size {
                    let c_row = &cb[k * dim..(k + 1) * dim];
                    let mut d2 = 0.0f32;
                    for j in 0..dim {
                        let diff = r_row[j] - c_row[j];
                        d2 += diff * diff;
                    }
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_k = k;
                    }
                }
                code_slot[0] = best_k;
                d2_slot[0] = best_d2;
            };
            if let Some(cpu) = ctx.cpu_device() {
                cpu.pool().parallel_for_2_chunks_mut(
                    &mut stage_codes,
                    1,
                    &mut stage_d2,
                    1,
                    16,
                    find_nearest,
                );
            } else {
                for i in 0..n {
                    find_nearest(i, &mut stage_codes[i..i + 1], &mut stage_d2[i..i + 1]);
                }
            }

            let mut sum_vecs = vec![0.0f32; self.codebook_size * self.dim];
            let mut counts = vec![0.0f32; self.codebook_size];
            for i in 0..n {
                let best_k = stage_codes[i];
                counts[best_k] += 1.0;
                commit_loss += stage_d2[i] as f64;
                let c_row = &self.codebooks[q][best_k * self.dim..(best_k + 1) * self.dim];
                let r_row_mut = &mut residual[i * self.dim..(i + 1) * self.dim];
                for j in 0..self.dim {
                    sum_vecs[best_k * self.dim + j] += r_row_mut[j];
                    quantized[i * self.dim + j] += c_row[j];
                    r_row_mut[j] -= c_row[j];
                }
            }

            if update_ema {
                let dec = self.ema_decay;
                for k in 0..self.codebook_size {
                    self.ema_counts[q][k] = dec * self.ema_counts[q][k] + (1.0 - dec) * counts[k];
                    if counts[k] > 0.0 {
                        let c_new = self.ema_counts[q][k].max(1e-5);
                        for j in 0..self.dim {
                            let old_w = self.codebooks[q][k * self.dim + j] * (dec * c_new);
                            let upd = (1.0 - dec) * sum_vecs[k * self.dim + j];
                            self.codebooks[q][k * self.dim + j] = (old_w + upd) / c_new;
                        }
                    }
                }
            }
            all_codes.push(stage_codes);
        }

        let mean_commit = (commit_loss / ((n * self.dim * self.num_quantizers).max(1) as f64)) as f32;
        Ok((
            DenseTensor::from_f32_slice(ctx, &[n as i64, self.dim as i64], &quantized)?,
            all_codes,
            mean_commit,
        ))
    }

    pub fn decode_codes(&self, ctx: &ComputeContext, codes: &[Vec<usize>]) -> ComputeResult<DenseTensor> {
        if codes.len() != self.num_quantizers || codes.is_empty() {
            return Err(ComputeError::InvalidArgument("RVQ::decode_codes: stage count mismatch"));
        }
        let n = codes[0].len();
        let mut out = vec![0.0f32; n * self.dim];
        for (q, stage) in codes.iter().enumerate() {
            for (i, &k) in stage.iter().enumerate() {
                let c_row = &self.codebooks[q][k * self.dim..(k + 1) * self.dim];
                for j in 0..self.dim {
                    out[i * self.dim + j] += c_row[j];
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, self.dim as i64], &out)
    }
}

/// Finite Scalar Quantization (`FSQ`, Mentzer et al., ICLR 2024):
/// codebook-collapse-free implicit hypercube quantizer mapping each dimension `i` to `levels[i]`
/// uniformly spaced points in `[-1, 1]` with bijective integer code index.
#[derive(Debug, Clone)]
pub struct FsqQuantizer {
    pub levels: Vec<usize>,
    pub basis: Vec<usize>,
    pub codebook_size: usize,
}

impl FsqQuantizer {
    pub fn new(levels: Vec<usize>) -> ComputeResult<Self> {
        if levels.is_empty() || levels.iter().any(|&l| l < 2) {
            return Err(ComputeError::InvalidArgument(
                "FsqQuantizer: all levels must be >= 2",
            ));
        }
        let mut basis = Vec::with_capacity(levels.len());
        let mut prod = 1usize;
        for &l in &levels {
            basis.push(prod);
            prod = prod.saturating_mul(l);
        }
        Ok(Self {
            levels,
            basis,
            codebook_size: prod,
        })
    }

    /// Quantizes `z [N, D]` (`D == levels.len()`), returning `(quantized [N, D], flat_codes [N])`.
    pub fn quantize(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<(DenseTensor, Vec<usize>)> {
        let dims = z.dims();
        let (n, d) = (dims[0], dims[1]);
        if z.rank() != 2 || d != self.levels.len() {
            return Err(ComputeError::InvalidArgument("FsqQuantizer::quantize: dim mismatch"));
        }
        let zh = z.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; n * d];
        let mut codes = vec![0usize; n];
        let levels = &self.levels;
        let basis = &self.basis;
        let quant_row = |i: usize, out_row: &mut [f32], code_slot: &mut [usize]| {
            let mut code = 0usize;
            for j in 0..d {
                let l = levels[j] as f32;
                let half_l = (l - 1.0) * 0.5;
                let bounded = zh[i * d + j].tanh() * half_l;
                let rounded = bounded.round().clamp(-half_l, half_l);
                let idx = (rounded + half_l).round() as usize;
                code += idx * basis[j];
                out_row[j] = rounded / half_l;
            }
            code_slot[0] = code;
        };
        if let Some(cpu) = ctx.cpu_device() {
            cpu.pool()
                .parallel_for_2_chunks_mut(&mut out, d, &mut codes, 1, 16, quant_row);
        } else {
            for i in 0..n {
                quant_row(i, &mut out[i * d..(i + 1) * d], &mut codes[i..i + 1]);
            }
        }
        Ok((DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out)?, codes))
    }

    /// Decodes flat integer FSQ indices back to normalized hypercube vectors `[N, D]`.
    pub fn decode_codes(&self, ctx: &ComputeContext, codes: &[usize]) -> ComputeResult<DenseTensor> {
        let n = codes.len();
        let d = self.levels.len();
        let mut out = vec![0.0f32; n * d];
        for (i, &c) in codes.iter().enumerate() {
            for j in 0..d {
                let idx = (c / self.basis[j]) % self.levels[j];
                let half_l = (self.levels[j] as f32 - 1.0) * 0.5;
                out[i * d + j] = ((idx as f32) - half_l) / half_l;
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out)
    }
}

impl Module for FsqQuantizer {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

