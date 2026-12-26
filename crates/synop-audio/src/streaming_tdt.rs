//! L3 Streaming Speech & Full-Duplex Multimodal Audio Building Blocks:
//! - [`TdtTransducerHead`] (NVIDIA Parakeet-TDT): additive-tanh joint network with separate
//!   token and duration linear heads delegating directly to L1 `tdt_transducer_forward_loss`
//!   and `tdt_greedy_decode`.
//! - [`ErgodicSlidingWindowEncoder`] (Moonshine v2): bounded-memory streaming audio encoder with
//!   causal sliding-window attention, 1D RoPE, SwiGLU FFN, and strict `window_size`-frame KV ring
//!   buffer matching full causal offline encoding.
//! - [`DelayedStreamsCodecAdapter`] (Moshi / Kyutai STT): deterministic delayed-stream alignment
//!   between multi-codebook RVQ audio tokens and text tokens with exact round-trip extraction.

use synop_compute::{
    activation, add, binary_broadcast, rope, swiglu, tdt_greedy_decode,
    tdt_transducer_forward_loss, transpose_12, ActivationOp, BinaryBroadcastOp, ComputeContext,
    ComputeError, ComputeResult, DenseTensor,
};
use synop_nn::layers::{Linear, RmsNorm, SplitMix64};
use synop_nn::module::{join_param_path, Module};

// ============================================================================
// 1. TdtTransducerHead (NVIDIA Parakeet-TDT)
// ============================================================================

/// Token-and-Duration Transducer (TDT) Joint Head (NVIDIA Parakeet-TDT).
///
/// Combines acoustic encoder representations `[B, T, D_enc]` and prediction network states
/// `[B, U+1, D_pred]` via additive fusion + `tanh`, then projects to separate vocabulary logits
/// (`token_proj -> V`) and frame-duration logits (`duration_proj -> D_dur`).
/// Delegates exact NLL training loss to [`synop_compute::tdt_transducer_forward_loss`] and
/// frame-skipping decoding to [`synop_compute::tdt_greedy_decode`].
pub struct TdtTransducerHead {
    pub enc_dim: usize,
    pub pred_dim: usize,
    pub joint_dim: usize,
    pub vocab_size: usize,
    pub num_durations: usize,
    pub enc_proj: Linear,
    pub pred_proj: Linear,
    pub token_proj: Linear,
    pub duration_proj: Linear,
    /// Initial blank/BOS prediction network state `[1, 1, D_pred]` used for single-utterance decoding.
    pub init_pred_state: DenseTensor,
}

impl TdtTransducerHead {
    /// Creates a new [`TdtTransducerHead`] with deterministic initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        enc_dim: usize,
        pred_dim: usize,
        joint_dim: usize,
        vocab_size: usize,
        num_durations: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if enc_dim == 0
            || pred_dim == 0
            || joint_dim == 0
            || vocab_size == 0
            || num_durations == 0
        {
            return Err(ComputeError::InvalidArgument(
                "TdtTransducerHead: all dimensions must be > 0",
            ));
        }
        Ok(Self {
            enc_dim,
            pred_dim,
            joint_dim,
            vocab_size,
            num_durations,
            enc_proj: Linear::new_with_bias(ctx, enc_dim, joint_dim, rng)?,
            pred_proj: Linear::new_with_bias(ctx, pred_dim, joint_dim, rng)?,
            token_proj: Linear::new_with_bias(ctx, joint_dim, vocab_size, rng)?,
            duration_proj: Linear::new_with_bias(ctx, joint_dim, num_durations, rng)?,
            init_pred_state: DenseTensor::zeros_f32(ctx, &[1, 1, pred_dim as i64])?,
        })
    }

    /// Computes joint token logits `[B, T, U+1, V]` and duration logits `[B, T, U+1, D_dur]`
    /// from acoustic encoder output `enc_out: [B, T, D_enc]` and prediction network output
    /// `pred_out: [B, U+1, D_pred]`.
    pub fn forward_joint(
        &self,
        ctx: &ComputeContext,
        enc_out: &DenseTensor,
        pred_out: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if enc_out.rank() != 3 || pred_out.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "TdtTransducerHead::forward_joint expects 3D enc_out [B,T,D_enc] and pred_out [B,U+1,D_pred]",
            ));
        }
        let ed = enc_out.dims();
        let pd = pred_out.dims();
        let (batch, t_len, d_enc) = (ed[0], ed[1], ed[2]);
        let (p_batch, u_p1, d_pred) = (pd[0], pd[1], pd[2]);
        if batch == 0
            || t_len == 0
            || u_p1 == 0
            || p_batch != batch
            || d_enc != self.enc_dim
            || d_pred != self.pred_dim
        {
            return Err(ComputeError::InvalidArgument(
                "TdtTransducerHead::forward_joint shape mismatch",
            ));
        }

        let jd = self.joint_dim;
        let enc_flat = enc_out.reshape(&[(batch * t_len) as i64, d_enc as i64])?;
        let enc_h = self
            .enc_proj
            .forward_infer(ctx, &enc_flat)?
            .reshape(&[batch as i64, t_len as i64, 1, jd as i64])?;

        let pred_flat = pred_out.reshape(&[(batch * u_p1) as i64, d_pred as i64])?;
        let pred_h = self
            .pred_proj
            .forward_infer(ctx, &pred_flat)?
            .reshape(&[batch as i64, 1, u_p1 as i64, jd as i64])?;

        let fused = binary_broadcast(ctx, &enc_h, &pred_h, BinaryBroadcastOp::Add)?;
        let joint = activation(ctx, &fused, ActivationOp::Tanh)?
            .reshape(&[(batch * t_len * u_p1) as i64, jd as i64])?;

        let token_logits = self
            .token_proj
            .forward_infer(ctx, &joint)?
            .reshape(&[batch as i64, t_len as i64, u_p1 as i64, self.vocab_size as i64])?;
        let duration_logits = self
            .duration_proj
            .forward_infer(ctx, &joint)?
            .reshape(&[
                batch as i64,
                t_len as i64,
                u_p1 as i64,
                self.num_durations as i64,
            ])?;

        Ok((token_logits, duration_logits))
    }

    /// Computes exact log-space TDT forward negative log-likelihood by running [`Self::forward_joint`]
    /// and delegating directly to [`synop_compute::tdt_transducer_forward_loss`].
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loss(
        &self,
        ctx: &ComputeContext,
        enc_out: &DenseTensor,
        pred_out: &DenseTensor,
        targets: &[Vec<u32>],
        input_lengths: &[usize],
        durations: &[usize],
        blank_id: u32,
    ) -> ComputeResult<f32> {
        let (token_logits, duration_logits) = self.forward_joint(ctx, enc_out, pred_out)?;
        tdt_transducer_forward_loss(
            ctx,
            &token_logits,
            &duration_logits,
            targets,
            input_lengths,
            durations,
            blank_id,
        )
    }

    /// Single-utterance TDT greedy decode with multi-frame duration skipping.
    ///
    /// Accepts `enc_frame_out` of shape `[T, D_enc]` or `[1, T, D_enc]`, computes per-frame token
    /// and duration logits via [`Self::forward_joint`] with `self.init_pred_state`, and delegates
    /// directly to [`synop_compute::tdt_greedy_decode`].
    ///
    /// Returns `(emitted_tokens, frame_timestamps, frames_skipped)`.
    pub fn greedy_decode_utterance(
        &self,
        ctx: &ComputeContext,
        enc_frame_out: &DenseTensor,
        durations: &[usize],
        blank_id: u32,
        max_symbols_per_step: usize,
    ) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)> {
        self.greedy_decode_with_pred_state(
            ctx,
            enc_frame_out,
            &self.init_pred_state,
            durations,
            blank_id,
            max_symbols_per_step,
        )
    }

    /// Single-utterance TDT greedy decode using an explicit prediction state `[1, 1, D_pred]`.
    pub fn greedy_decode_with_pred_state(
        &self,
        ctx: &ComputeContext,
        enc_frame_out: &DenseTensor,
        pred_state: &DenseTensor,
        durations: &[usize],
        blank_id: u32,
        max_symbols_per_step: usize,
    ) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)> {
        let ed = enc_frame_out.dims();
        let (t_len, enc_3d) = match enc_frame_out.rank() {
            2 => {
                if ed[0] == 0 || ed[1] != self.enc_dim {
                    return Err(ComputeError::InvalidArgument(
                        "TdtTransducerHead::greedy_decode_utterance expects [T, D_enc] or [1, T, D_enc]",
                    ));
                }
                let t = ed[0];
                (t, enc_frame_out.reshape(&[1, t as i64, self.enc_dim as i64])?)
            }
            3 => {
                if ed[0] != 1 || ed[1] == 0 || ed[2] != self.enc_dim {
                    return Err(ComputeError::InvalidArgument(
                        "TdtTransducerHead::greedy_decode_utterance expects [T, D_enc] or [1, T, D_enc]",
                    ));
                }
                (ed[1], enc_frame_out.clone())
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "TdtTransducerHead::greedy_decode_utterance expects 2D or 3D enc_frame_out",
                ));
            }
        };

        let (tok_4d, dur_4d) = self.forward_joint(ctx, &enc_3d, pred_state)?;
        let tok_2d = tok_4d.reshape(&[t_len as i64, self.vocab_size as i64])?;
        let dur_2d = dur_4d.reshape(&[t_len as i64, self.num_durations as i64])?;
        tdt_greedy_decode(
            ctx,
            &tok_2d,
            &dur_2d,
            durations,
            blank_id,
            max_symbols_per_step,
        )
    }
}

impl Module for TdtTransducerHead {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.enc_proj.param_refs();
        p.extend(self.pred_proj.param_refs());
        p.extend(self.token_proj.param_refs());
        p.extend(self.duration_proj.param_refs());
        p.push(&self.init_pred_state);
        p
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.enc_proj.param_muts();
        p.extend(self.pred_proj.param_muts());
        p.extend(self.token_proj.param_muts());
        p.extend(self.duration_proj.param_muts());
        p.push(&mut self.init_pred_state);
        p
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self
            .enc_proj
            .named_parameters(&join_param_path(prefix, "enc_proj"));
        p.extend(
            self.pred_proj
                .named_parameters(&join_param_path(prefix, "pred_proj")),
        );
        p.extend(
            self.token_proj
                .named_parameters(&join_param_path(prefix, "token_proj")),
        );
        p.extend(
            self.duration_proj
                .named_parameters(&join_param_path(prefix, "duration_proj")),
        );
        p.push((
            join_param_path(prefix, "init_pred_state"),
            &self.init_pred_state,
        ));
        p
    }
}

// ============================================================================
// 2. ErgodicSlidingWindowEncoder (Moonshine v2)
// ============================================================================

/// Bounded-memory streaming KV state for [`ErgodicSlidingWindowEncoder`].
///
/// Stores strictly at most `window_size` chronological RoPE-rotated key/value frames
/// (`k_ring.len() <= window_size * d_model`, `v_ring.len() <= window_size * d_model`),
/// guaranteeing constant `O(window_size * d_model)` memory over unbounded audio streams.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ErgodicEncoderState {
    pub k_ring: Vec<f32>,
    pub v_ring: Vec<f32>,
    pub frames_seen: usize,
}

impl ErgodicEncoderState {
    /// Creates an empty initial streaming state.
    pub fn new() -> Self {
        Self {
            k_ring: Vec::new(),
            v_ring: Vec::new(),
            frames_seen: 0,
        }
    }

    /// Number of historical frames currently cached in the ring buffer.
    #[inline]
    pub fn cached_frames(&self, d_model: usize) -> usize {
        self.k_ring.len().checked_div(d_model).unwrap_or(0)
    }
}

/// Moonshine v2 Ergodic Sliding-Window Streaming Audio Encoder Block.
///
/// Combines Pre-RMSNorm, 1D RoPE (`synop_compute::rope`), causal sliding-window self-attention
/// (`window_size`), and SwiGLU FFN (`synop_compute::swiglu`). Chunk-by-chunk streaming via
/// [`Self::forward_streaming_chunk`] maintains strictly bounded `window_size`-frame KV memory and
/// matches full offline causal encoding via [`Self::forward_full_causal`].
pub struct ErgodicSlidingWindowEncoder {
    pub d_model: usize,
    pub num_heads: usize,
    pub d_ff: usize,
    pub window_size: usize,
    pub rope_theta: f32,
    pub norm1: RmsNorm,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub norm2: RmsNorm,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl ErgodicSlidingWindowEncoder {
    /// Constructs an [`ErgodicSlidingWindowEncoder`] with default `rope_theta = 10000.0`.
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        window_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Self::new_with_rope_theta(ctx, d_model, num_heads, d_ff, window_size, 10_000.0, rng)
    }

    /// Constructs an [`ErgodicSlidingWindowEncoder`] with explicit 1D RoPE base `rope_theta`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_rope_theta(
        ctx: &ComputeContext,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        window_size: usize,
        rope_theta: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || num_heads == 0 || d_ff == 0 || window_size == 0 {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder: d_model, num_heads, d_ff, window_size must be > 0",
            ));
        }
        if d_model % num_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder: d_model must be divisible by num_heads",
            ));
        }
        let head_dim = d_model / num_heads;
        if head_dim % 2 != 0 {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder: head_dim must be even for 1D RoPE",
            ));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder: rope_theta must be finite and > 0",
            ));
        }

        Ok(Self {
            d_model,
            num_heads,
            d_ff,
            window_size,
            rope_theta,
            norm1: RmsNorm::new(ctx, d_model, 1e-6)?,
            q_proj: Linear::new(ctx, d_model, d_model, rng)?,
            k_proj: Linear::new(ctx, d_model, d_model, rng)?,
            v_proj: Linear::new(ctx, d_model, d_model, rng)?,
            o_proj: Linear::new(ctx, d_model, d_model, rng)?,
            norm2: RmsNorm::new(ctx, d_model, 1e-6)?,
            gate_proj: Linear::new(ctx, d_model, d_ff, rng)?,
            up_proj: Linear::new(ctx, d_model, d_ff, rng)?,
            down_proj: Linear::new(ctx, d_ff, d_model, rng)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sliding_window_attn_frames(
        q_frames: &[f32],
        k_ctx: &[f32],
        v_ctx: &[f32],
        q_len: usize,
        start_pos: usize,
        hist_start: usize,
        num_heads: usize,
        head_dim: usize,
        window_size: usize,
    ) -> Vec<f32> {
        let d_model = num_heads * head_dim;
        let scale = 1.0f64 / (head_dim as f64).sqrt();
        let mut out = vec![0.0f32; q_len * d_model];
        let mut logits = Vec::with_capacity(window_size);
        let mut acc = vec![0.0f64; head_dim];

        for qi in 0..q_len {
            let p_q = start_pos + qi;
            let win_lo = (p_q + 1).saturating_sub(window_size);
            let j_lo = win_lo - hist_start;
            let j_hi = p_q - hist_start;

            for h in 0..num_heads {
                let q_off = qi * d_model + h * head_dim;
                logits.clear();
                let mut m_max = f64::NEG_INFINITY;

                for j in j_lo..=j_hi {
                    let k_off = j * d_model + h * head_dim;
                    let mut dot = 0.0f64;
                    for m in 0..head_dim {
                        dot += (q_frames[q_off + m] as f64) * (k_ctx[k_off + m] as f64);
                    }
                    let sc = dot * scale;
                    if sc > m_max {
                        m_max = sc;
                    }
                    logits.push(sc);
                }

                acc.fill(0.0);
                let mut l_sum = 0.0f64;
                for (rel, &sc) in logits.iter().enumerate() {
                    let p = (sc - m_max).exp();
                    l_sum += p;
                    let v_off = (j_lo + rel) * d_model + h * head_dim;
                    for m in 0..head_dim {
                        acc[m] += p * (v_ctx[v_off + m] as f64);
                    }
                }
                let inv_l = 1.0f64 / l_sum;
                let o_off = qi * d_model + h * head_dim;
                for m in 0..head_dim {
                    out[o_off + m] = (acc[m] * inv_l) as f32;
                }
            }
        }
        out
    }

    fn apply_post_attn_and_ffn(
        &self,
        ctx: &ComputeContext,
        x_2d: &DenseTensor,
        attn_2d: &DenseTensor,
        batch: usize,
        seq_len: usize,
    ) -> ComputeResult<DenseTensor> {
        let proj = self.o_proj.forward_infer(ctx, attn_2d)?;
        let h_mid = add(ctx, x_2d, &proj)?;
        let n2 = self.norm2.forward_infer(ctx, &h_mid)?;
        let gate = self.gate_proj.forward_infer(ctx, &n2)?;
        let up = self.up_proj.forward_infer(ctx, &n2)?;
        let swi = swiglu(ctx, &gate, &up)?;
        let ff_out = self.down_proj.forward_infer(ctx, &swi)?;
        let out_2d = add(ctx, &h_mid, &ff_out)?;
        out_2d.reshape(&[batch as i64, seq_len as i64, self.d_model as i64])
    }

    /// Streams a single chunk `[1, C, D]` while updating `state` with strictly bounded
    /// `window_size`-frame KV ring buffers (`k_ring.len() <= window_size * D`).
    pub fn forward_streaming_chunk(
        &self,
        ctx: &ComputeContext,
        chunk: &DenseTensor,
        state: &mut ErgodicEncoderState,
    ) -> ComputeResult<DenseTensor> {
        if chunk.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder::forward_streaming_chunk expects 3D [1, C, D]",
            ));
        }
        let dims = chunk.dims();
        let (batch, c_len, d) = (dims[0], dims[1], dims[2]);
        if batch != 1 || c_len == 0 || d != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder::forward_streaming_chunk expects [1, C>=1, d_model]",
            ));
        }

        let prev_seen = state.frames_seen;
        let prev_kept = prev_seen.min(self.window_size);
        let expected_ring_elems = prev_kept * d;
        if state.k_ring.len() != expected_ring_elems || state.v_ring.len() != expected_ring_elems {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder: state ring buffer length does not match frames_seen",
            ));
        }

        let head_dim = self.d_model / self.num_heads;
        let x_2d = chunk.reshape(&[c_len as i64, d as i64])?;
        let n1 = self.norm1.forward_infer(ctx, &x_2d)?;

        let q = self.q_proj.forward_infer(ctx, &n1)?;
        let k = self.k_proj.forward_infer(ctx, &n1)?;
        let v = self.v_proj.forward_infer(ctx, &n1)?;

        let qh = transpose_12(
            ctx,
            &q.reshape(&[1, c_len as i64, self.num_heads as i64, head_dim as i64])?,
        )?;
        let kh = transpose_12(
            ctx,
            &k.reshape(&[1, c_len as i64, self.num_heads as i64, head_dim as i64])?,
        )?;
        let q_rot = rope(ctx, &qh, self.rope_theta, prev_seen)?;
        let k_rot = rope(ctx, &kh, self.rope_theta, prev_seen)?;

        let q_frames = transpose_12(ctx, &q_rot)?.to_f32_vec(ctx)?;
        let k_frames = transpose_12(ctx, &k_rot)?.to_f32_vec(ctx)?;
        let v_frames = v.to_f32_vec(ctx)?;

        let ring_start = prev_seen - prev_kept;
        let hist_start = prev_seen.saturating_sub(self.window_size.saturating_sub(1));
        let hist_drop = hist_start - ring_start;
        let hist_kept = prev_kept - hist_drop;

        let mut k_ctx = Vec::with_capacity((hist_kept + c_len) * d);
        let mut v_ctx = Vec::with_capacity((hist_kept + c_len) * d);
        k_ctx.extend_from_slice(&state.k_ring[hist_drop * d..]);
        k_ctx.extend_from_slice(&k_frames);
        v_ctx.extend_from_slice(&state.v_ring[hist_drop * d..]);
        v_ctx.extend_from_slice(&v_frames);

        let attn_vec = Self::sliding_window_attn_frames(
            &q_frames,
            &k_ctx,
            &v_ctx,
            c_len,
            prev_seen,
            hist_start,
            self.num_heads,
            head_dim,
            self.window_size,
        );
        let attn_2d = DenseTensor::from_f32_slice(ctx, &[c_len as i64, d as i64], &attn_vec)?;

        // Update bounded ring state to strictly the newest min(prev_seen + c_len, window_size) frames.
        let new_seen = prev_seen + c_len;
        let new_kept = new_seen.min(self.window_size);
        let tail_start = (hist_kept + c_len - new_kept) * d;
        state.k_ring.clear();
        state.k_ring.extend_from_slice(&k_ctx[tail_start..]);
        state.k_ring.shrink_to(self.window_size * d);
        state.v_ring.clear();
        state.v_ring.extend_from_slice(&v_ctx[tail_start..]);
        state.v_ring.shrink_to(self.window_size * d);
        state.frames_seen = new_seen;

        self.apply_post_attn_and_ffn(ctx, &x_2d, &attn_2d, 1, c_len)
    }

    /// Full offline causal sliding-window forward pass on `[B, T, D]` with identical `window_size`.
    pub fn forward_full_causal(
        &self,
        ctx: &ComputeContext,
        full: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        if full.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder::forward_full_causal expects 3D [B, T, D]",
            ));
        }
        let dims = full.dims();
        let (batch, t_len, d) = (dims[0], dims[1], dims[2]);
        if batch == 0 || t_len == 0 || d != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "ErgodicSlidingWindowEncoder::forward_full_causal invalid [B, T, D] shape",
            ));
        }

        let head_dim = self.d_model / self.num_heads;
        let x_2d = full.reshape(&[(batch * t_len) as i64, d as i64])?;
        let n1 = self.norm1.forward_infer(ctx, &x_2d)?;

        let q = self.q_proj.forward_infer(ctx, &n1)?;
        let k = self.k_proj.forward_infer(ctx, &n1)?;
        let v = self.v_proj.forward_infer(ctx, &n1)?;

        let qh = transpose_12(
            ctx,
            &q.reshape(&[
                batch as i64,
                t_len as i64,
                self.num_heads as i64,
                head_dim as i64,
            ])?,
        )?;
        let kh = transpose_12(
            ctx,
            &k.reshape(&[
                batch as i64,
                t_len as i64,
                self.num_heads as i64,
                head_dim as i64,
            ])?,
        )?;
        let q_rot = rope(ctx, &qh, self.rope_theta, 0)?;
        let k_rot = rope(ctx, &kh, self.rope_theta, 0)?;

        let q_all = transpose_12(ctx, &q_rot)?.to_f32_vec(ctx)?;
        let k_all = transpose_12(ctx, &k_rot)?.to_f32_vec(ctx)?;
        let v_all = v.to_f32_vec(ctx)?;

        let mut attn_all = Vec::with_capacity(batch * t_len * d);
        let b_stride = t_len * d;
        for bi in 0..batch {
            let off = bi * b_stride;
            let b_attn = Self::sliding_window_attn_frames(
                &q_all[off..off + b_stride],
                &k_all[off..off + b_stride],
                &v_all[off..off + b_stride],
                t_len,
                0,
                0,
                self.num_heads,
                head_dim,
                self.window_size,
            );
            attn_all.extend_from_slice(&b_attn);
        }

        let attn_2d =
            DenseTensor::from_f32_slice(ctx, &[(batch * t_len) as i64, d as i64], &attn_all)?;
        self.apply_post_attn_and_ffn(ctx, &x_2d, &attn_2d, batch, t_len)
    }
}

impl Module for ErgodicSlidingWindowEncoder {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.norm1.param_refs();
        p.extend(self.q_proj.param_refs());
        p.extend(self.k_proj.param_refs());
        p.extend(self.v_proj.param_refs());
        p.extend(self.o_proj.param_refs());
        p.extend(self.norm2.param_refs());
        p.extend(self.gate_proj.param_refs());
        p.extend(self.up_proj.param_refs());
        p.extend(self.down_proj.param_refs());
        p
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.norm1.param_muts();
        p.extend(self.q_proj.param_muts());
        p.extend(self.k_proj.param_muts());
        p.extend(self.v_proj.param_muts());
        p.extend(self.o_proj.param_muts());
        p.extend(self.norm2.param_muts());
        p.extend(self.gate_proj.param_muts());
        p.extend(self.up_proj.param_muts());
        p.extend(self.down_proj.param_muts());
        p
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self
            .norm1
            .named_parameters(&join_param_path(prefix, "norm1"));
        p.extend(
            self.q_proj
                .named_parameters(&join_param_path(prefix, "q_proj")),
        );
        p.extend(
            self.k_proj
                .named_parameters(&join_param_path(prefix, "k_proj")),
        );
        p.extend(
            self.v_proj
                .named_parameters(&join_param_path(prefix, "v_proj")),
        );
        p.extend(
            self.o_proj
                .named_parameters(&join_param_path(prefix, "o_proj")),
        );
        p.extend(
            self.norm2
                .named_parameters(&join_param_path(prefix, "norm2")),
        );
        p.extend(
            self.gate_proj
                .named_parameters(&join_param_path(prefix, "gate_proj")),
        );
        p.extend(
            self.up_proj
                .named_parameters(&join_param_path(prefix, "up_proj")),
        );
        p.extend(
            self.down_proj
                .named_parameters(&join_param_path(prefix, "down_proj")),
        );
        p
    }
}

// ============================================================================
// 3. DelayedStreamsCodecAdapter (Moshi / Kyutai STT)
// ============================================================================

/// Aligned full-duplex RVQ audio + delayed text token streams produced by
/// [`DelayedStreamsCodecAdapter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedDuplexStreams {
    /// Aligned multi-codebook RVQ audio tokens in row-major `[aligned_frames, num_codebooks]`.
    pub audio_tokens: Vec<u32>,
    /// Aligned delayed text tokens of length `aligned_frames`.
    pub text_tokens: Vec<u32>,
    /// Original unpadded sequence length `T`.
    pub original_frames: usize,
    /// Total aligned length `T_aligned = T + max_delay`.
    pub aligned_frames: usize,
    /// Number of RVQ codebooks `K`.
    pub num_codebooks: usize,
    /// Fixed text delay relative to semantic audio stream.
    pub text_delay_frames: usize,
    /// Optional delay for acoustic codebooks (`k >= 1`) relative to semantic codebook (`k == 0`).
    pub acoustic_delay_frames: usize,
}

/// Moshi / Kyutai STT Delayed Streams Modeling (DSM) Codec Adapter.
///
/// Deterministically aligns multi-codebook RVQ audio streams `[T, num_codebooks]` with text
/// streams `[T]` under fixed `text_delay_frames` delay (padding leading text positions
/// `0..text_delay_frames` with `text_pad_id` and trailing audio flush positions with
/// `audio_pad_id`), plus optional Moshi semantic/acoustic split delay (`acoustic_delay_frames`),
/// with exact lossless round-trip inverse extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelayedStreamsCodecAdapter {
    pub num_codebooks: usize,
    pub text_delay_frames: usize,
    pub acoustic_delay_frames: usize,
    pub text_pad_id: u32,
    pub audio_pad_id: u32,
}

impl DelayedStreamsCodecAdapter {
    /// Creates a [`DelayedStreamsCodecAdapter`] with fixed `text_delay_frames` and zero acoustic
    /// sub-codebook skew (`acoustic_delay_frames = 0`).
    pub fn new(
        num_codebooks: usize,
        text_delay_frames: usize,
        text_pad_id: u32,
        audio_pad_id: u32,
    ) -> ComputeResult<Self> {
        Self::new_with_acoustic_delay(
            num_codebooks,
            text_delay_frames,
            0,
            text_pad_id,
            audio_pad_id,
        )
    }

    /// Creates a [`DelayedStreamsCodecAdapter`] with explicit semantic-to-acoustic codebook delay
    /// (`acoustic_delay_frames`, applied to codebooks `1..num_codebooks`).
    pub fn new_with_acoustic_delay(
        num_codebooks: usize,
        text_delay_frames: usize,
        acoustic_delay_frames: usize,
        text_pad_id: u32,
        audio_pad_id: u32,
    ) -> ComputeResult<Self> {
        if num_codebooks == 0 {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter: num_codebooks must be >= 1",
            ));
        }
        Ok(Self {
            num_codebooks,
            text_delay_frames,
            acoustic_delay_frames,
            text_pad_id,
            audio_pad_id,
        })
    }

    /// Maximum frame delay across text and acoustic codebook streams.
    #[inline]
    pub fn max_delay(&self) -> usize {
        if self.num_codebooks > 1 {
            self.text_delay_frames.max(self.acoustic_delay_frames)
        } else {
            self.text_delay_frames
        }
    }

    /// Aligns `[T, num_codebooks]` RVQ audio tokens and `[T]` text tokens under fixed delay.
    pub fn align_streams(
        &self,
        audio_tokens: &[u32],
        text_tokens: &[u32],
    ) -> ComputeResult<AlignedDuplexStreams> {
        let t_len = text_tokens.len();
        let expected_audio = t_len.checked_mul(self.num_codebooks).ok_or(
            ComputeError::InvalidArgument("DelayedStreamsCodecAdapter: audio size overflow"),
        )?;
        if audio_tokens.len() != expected_audio {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::align_streams: audio_tokens length must equal text_tokens.len() * num_codebooks",
            ));
        }

        let max_delay = self.max_delay();
        let aligned_frames = t_len + max_delay;
        let mut aligned_text = vec![self.text_pad_id; aligned_frames];
        let mut aligned_audio = vec![self.audio_pad_id; aligned_frames * self.num_codebooks];

        for (t, &tok) in text_tokens.iter().enumerate() {
            aligned_text[t + self.text_delay_frames] = tok;
            for k in 0..self.num_codebooks {
                let cb_delay = if k == 0 { 0 } else { self.acoustic_delay_frames };
                aligned_audio[(t + cb_delay) * self.num_codebooks + k] =
                    audio_tokens[t * self.num_codebooks + k];
            }
        }

        Ok(AlignedDuplexStreams {
            audio_tokens: aligned_audio,
            text_tokens: aligned_text,
            original_frames: t_len,
            aligned_frames,
            num_codebooks: self.num_codebooks,
            text_delay_frames: self.text_delay_frames,
            acoustic_delay_frames: self.acoustic_delay_frames,
        })
    }

    /// Lossless inverse extraction of original `([T, num_codebooks] audio_tokens, [T] text_tokens)`
    /// from an [`AlignedDuplexStreams`] bundle.
    pub fn extract_streams(
        &self,
        aligned: &AlignedDuplexStreams,
    ) -> ComputeResult<(Vec<u32>, Vec<u32>)> {
        if aligned.num_codebooks != self.num_codebooks
            || aligned.text_delay_frames != self.text_delay_frames
            || aligned.acoustic_delay_frames != self.acoustic_delay_frames
        {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::extract_streams: adapter configuration mismatch",
            ));
        }
        self.extract_from_slices(&aligned.audio_tokens, &aligned.text_tokens)
    }

    /// Lossless inverse extraction directly from raw aligned `[T_aligned, num_codebooks]` and
    /// `[T_aligned]` token slices.
    pub fn extract_from_slices(
        &self,
        aligned_audio: &[u32],
        aligned_text: &[u32],
    ) -> ComputeResult<(Vec<u32>, Vec<u32>)> {
        let max_delay = self.max_delay();
        if aligned_text.len() < max_delay {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::extract_from_slices: aligned_text shorter than max_delay",
            ));
        }
        let aligned_frames = aligned_text.len();
        let expected_audio = aligned_frames.checked_mul(self.num_codebooks).ok_or(
            ComputeError::InvalidArgument("DelayedStreamsCodecAdapter: aligned audio size overflow"),
        )?;
        if aligned_audio.len() != expected_audio {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::extract_from_slices: aligned_audio length mismatch",
            ));
        }

        let t_len = aligned_frames - max_delay;
        let mut orig_text = Vec::with_capacity(t_len);
        let mut orig_audio = vec![0u32; t_len * self.num_codebooks];
        for t in 0..t_len {
            orig_text.push(aligned_text[t + self.text_delay_frames]);
            for k in 0..self.num_codebooks {
                let cb_delay = if k == 0 { 0 } else { self.acoustic_delay_frames };
                orig_audio[t * self.num_codebooks + k] =
                    aligned_audio[(t + cb_delay) * self.num_codebooks + k];
            }
        }
        Ok((orig_audio, orig_text))
    }

    /// Tensor convenience wrapper aligning U32 `[T, num_codebooks]` audio and `[T]` text tensors
    /// into U32 `[T_aligned, num_codebooks]` and `[T_aligned]` tensors.
    pub fn align_tensors(
        &self,
        ctx: &ComputeContext,
        audio_tokens: &DenseTensor,
        text_tokens: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if audio_tokens.rank() != 2 || text_tokens.rank() != 1 {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::align_tensors expects [T, num_codebooks] and [T]",
            ));
        }
        let ad = audio_tokens.dims();
        let td = text_tokens.dims();
        if ad[0] != td[0] || ad[1] != self.num_codebooks {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::align_tensors shape mismatch",
            ));
        }
        let a_vec = audio_tokens.to_u32_vec(ctx)?;
        let t_vec = text_tokens.to_u32_vec(ctx)?;
        let aligned = self.align_streams(&a_vec, &t_vec)?;
        let a_out = DenseTensor::from_u32_slice(
            ctx,
            &[aligned.aligned_frames as i64, self.num_codebooks as i64],
            &aligned.audio_tokens,
        )?;
        let t_out = DenseTensor::from_u32_slice(
            ctx,
            &[aligned.aligned_frames as i64],
            &aligned.text_tokens,
        )?;
        Ok((a_out, t_out))
    }

    /// Tensor convenience inverse recovering original U32 `[T, num_codebooks]` and `[T]` tensors.
    pub fn extract_tensors(
        &self,
        ctx: &ComputeContext,
        aligned_audio: &DenseTensor,
        aligned_text: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if aligned_audio.rank() != 2 || aligned_text.rank() != 1 {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::extract_tensors expects [T_aligned, num_codebooks] and [T_aligned]",
            ));
        }
        let ad = aligned_audio.dims();
        let td = aligned_text.dims();
        if ad[0] != td[0] || ad[1] != self.num_codebooks {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::extract_tensors shape mismatch",
            ));
        }
        let a_vec = aligned_audio.to_u32_vec(ctx)?;
        let t_vec = aligned_text.to_u32_vec(ctx)?;
        let (orig_a, orig_t) = self.extract_from_slices(&a_vec, &t_vec)?;
        let t_len = orig_t.len();
        let a_out = DenseTensor::from_u32_slice(
            ctx,
            &[t_len as i64, self.num_codebooks as i64],
            &orig_a,
        )?;
        let t_out = DenseTensor::from_u32_slice(ctx, &[t_len as i64], &orig_t)?;
        Ok((a_out, t_out))
    }

    /// Packs aligned streams into a single row-major `[T_aligned, 1 + num_codebooks]` multi-stream
    /// token table (`[text_tok, cb_0, ..., cb_{K-1}]` per timestep) for single-pass Moshi decoding.
    pub fn pack_joint_frame_tokens(&self, aligned: &AlignedDuplexStreams) -> ComputeResult<Vec<u32>> {
        if aligned.num_codebooks != self.num_codebooks
            || aligned.text_tokens.len() != aligned.aligned_frames
            || aligned.audio_tokens.len() != aligned.aligned_frames * self.num_codebooks
        {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::pack_joint_frame_tokens invalid aligned stream",
            ));
        }
        let width = 1 + self.num_codebooks;
        let mut packed = Vec::with_capacity(aligned.aligned_frames * width);
        for t in 0..aligned.aligned_frames {
            packed.push(aligned.text_tokens[t]);
            let a_off = t * self.num_codebooks;
            packed.extend_from_slice(&aligned.audio_tokens[a_off..a_off + self.num_codebooks]);
        }
        Ok(packed)
    }

    /// Unpacks a `[T_aligned, 1 + num_codebooks]` joint multi-stream token table back into original
    /// unaligned `([T, num_codebooks] audio_tokens, [T] text_tokens)`.
    pub fn unpack_joint_frame_tokens(&self, packed: &[u32]) -> ComputeResult<(Vec<u32>, Vec<u32>)> {
        let width = 1 + self.num_codebooks;
        if packed.len() % width != 0 {
            return Err(ComputeError::InvalidArgument(
                "DelayedStreamsCodecAdapter::unpack_joint_frame_tokens: length not divisible by 1 + num_codebooks",
            ));
        }
        let aligned_frames = packed.len() / width;
        let mut aligned_text = Vec::with_capacity(aligned_frames);
        let mut aligned_audio = Vec::with_capacity(aligned_frames * self.num_codebooks);
        for frame in packed.chunks_exact(width) {
            aligned_text.push(frame[0]);
            aligned_audio.extend_from_slice(&frame[1..]);
        }
        self.extract_from_slices(&aligned_audio, &aligned_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tdt_transducer_head_joint_loss_and_frame_skipping_decode() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(202_611);

        let (b, t, u_p1, d_enc, d_pred, d_joint, vocab, d_dur) = (2usize, 6, 4, 16, 12, 20, 8, 4);
        let durations = [0usize, 1, 2, 3];
        let blank_id = 0u32;

        let head =
            TdtTransducerHead::new(&ctx, d_enc, d_pred, d_joint, vocab, d_dur, &mut rng).unwrap();
        let enc_v = rng.normal_vec(b * t * d_enc, 0.4);
        let pred_v = rng.normal_vec(b * u_p1 * d_pred, 0.4);
        let enc_out =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, t as i64, d_enc as i64], &enc_v).unwrap();
        let pred_out =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, u_p1 as i64, d_pred as i64], &pred_v)
                .unwrap();

        // 1. Forward joint shapes and finiteness.
        let (tok_logits, dur_logits) = head.forward_joint(&ctx, &enc_out, &pred_out).unwrap();
        assert_eq!(&tok_logits.dims()[..4], &[b, t, u_p1, vocab]);
        assert_eq!(&dur_logits.dims()[..4], &[b, t, u_p1, d_dur]);
        assert!(tok_logits.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
        assert!(dur_logits.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // 2. End-to-end TDT forward NLL loss via synop_compute::tdt_transducer_forward_loss.
        let targets = vec![vec![1u32, 3, 5], vec![2u32, 4]];
        let input_lengths = [6usize, 5usize];
        let loss = head
            .compute_loss(
                &ctx,
                &enc_out,
                &pred_out,
                &targets,
                &input_lengths,
                &durations,
                blank_id,
            )
            .unwrap();
        assert!(
            loss.is_finite() && loss >= 0.0,
            "expected finite non-negative TDT NLL loss, got {loss}"
        );

        // 3. Controlled single-utterance greedy decode verifying multi-frame skipping via
        //    synop_compute::tdt_greedy_decode.
        let mut skip_head = TdtTransducerHead::new(&ctx, 4, 4, 4, 4, 4, &mut rng).unwrap();
        // Zero out projection weights and set deterministic biases so token 2 is emitted with
        // duration index 3 (d = 3 frames), skipping 2 frames on every emission across T = 9!
        skip_head.token_proj.weight = DenseTensor::zeros_f32(&ctx, &[4, 4]).unwrap();
        skip_head.token_proj.bias =
            Some(DenseTensor::from_f32_slice(&ctx, &[4], &[-2.0, -2.0, 6.0, -2.0]).unwrap());
        skip_head.duration_proj.weight = DenseTensor::zeros_f32(&ctx, &[4, 4]).unwrap();
        skip_head.duration_proj.bias =
            Some(DenseTensor::from_f32_slice(&ctx, &[4], &[-2.0, -2.0, -2.0, 6.0]).unwrap());

        let utt_frames =
            DenseTensor::from_f32_slice(&ctx, &[9, 4], &rng.normal_vec(9 * 4, 0.3)).unwrap();
        let (emitted, stamps, skipped) = skip_head
            .greedy_decode_utterance(&ctx, &utt_frames, &durations, blank_id, 4)
            .unwrap();
        assert_eq!(emitted, vec![2u32, 2, 2]);
        assert_eq!(stamps, vec![0usize, 3, 6]);
        assert_eq!(skipped, 6usize);

        // Also accepts [1, T, D_enc] identically.
        let utt_3d = utt_frames.reshape(&[1, 9, 4]).unwrap();
        let (emitted3, stamps3, skipped3) = skip_head
            .greedy_decode_utterance(&ctx, &utt_3d, &durations, blank_id, 4)
            .unwrap();
        assert_eq!((emitted3, stamps3, skipped3), (emitted, stamps, skipped));
        assert!(!head.named_parameters("tdt").is_empty());
    }

    #[test]
    fn test_ergodic_sliding_window_encoder_streaming_parity_and_bounded_ring() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(202_612);

        let (d_model, num_heads, d_ff, window_size) = (32usize, 4usize, 64usize, 6usize);
        let enc =
            ErgodicSlidingWindowEncoder::new(&ctx, d_model, num_heads, d_ff, window_size, &mut rng)
                .unwrap();

        // 1. Exact streaming parity: C=4 over T=16 vs full causal pass with identical window_size.
        let t_total = 16usize;
        let chunk_len = 4usize;
        let full_v = rng.normal_vec(t_total * d_model, 0.5);
        let full_t =
            DenseTensor::from_f32_slice(&ctx, &[1, t_total as i64, d_model as i64], &full_v)
                .unwrap();
        let full_out = enc.forward_full_causal(&ctx, &full_t).unwrap();
        let full_out_v = full_out.to_f32_vec(&ctx).unwrap();
        assert!(full_out_v.iter().all(|v| v.is_finite()));

        let mut state = ErgodicEncoderState::new();
        let mut streamed_v = Vec::with_capacity(t_total * d_model);
        for c_idx in 0..(t_total / chunk_len) {
            let start = c_idx * chunk_len * d_model;
            let end = start + chunk_len * d_model;
            let chunk_t = DenseTensor::from_f32_slice(
                &ctx,
                &[1, chunk_len as i64, d_model as i64],
                &full_v[start..end],
            )
            .unwrap();
            let chunk_out = enc.forward_streaming_chunk(&ctx, &chunk_t, &mut state).unwrap();
            assert_eq!(&chunk_out.dims()[..3], &[1, chunk_len, d_model]);
            streamed_v.extend_from_slice(&chunk_out.to_f32_vec(&ctx).unwrap());

            // Strict bounded-memory ring invariant after every chunk!
            let expected_kept = ((c_idx + 1) * chunk_len).min(window_size);
            assert_eq!(state.frames_seen, (c_idx + 1) * chunk_len);
            assert_eq!(state.cached_frames(d_model), expected_kept);
            assert!(state.k_ring.len() <= window_size * d_model);
            assert!(state.v_ring.len() <= window_size * d_model);
        }

        let max_abs_diff = full_out_v
            .iter()
            .zip(streamed_v.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_abs_diff < 1e-4,
            "streaming C=4 over T=16 must match full causal pass (< 1e-4), got max_abs_diff={max_abs_diff}"
        );

        // 2. Non-divisible chunking (C=3 + C=5 + C=8 = 16) also matches full causal pass.
        let mut irreg_state = ErgodicEncoderState::new();
        let mut irreg_out = Vec::with_capacity(t_total * d_model);
        let mut cursor = 0usize;
        for c_len in [3usize, 5, 8] {
            let chunk_t = DenseTensor::from_f32_slice(
                &ctx,
                &[1, c_len as i64, d_model as i64],
                &full_v[cursor * d_model..(cursor + c_len) * d_model],
            )
            .unwrap();
            let y = enc
                .forward_streaming_chunk(&ctx, &chunk_t, &mut irreg_state)
                .unwrap();
            irreg_out.extend_from_slice(&y.to_f32_vec(&ctx).unwrap());
            cursor += c_len;
        }
        let irreg_diff = full_out_v
            .iter()
            .zip(irreg_out.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            irreg_diff < 1e-4,
            "irregular streaming chunks must match full causal pass, got diff={irreg_diff}"
        );

        // 3. Sliding-window locality check: perturbing frame 0 must NOT alter frame >= window_size.
        let mut pert_v = full_v.clone();
        for val in pert_v.iter_mut().take(d_model) {
            *val += 50.0;
        }
        let pert_t =
            DenseTensor::from_f32_slice(&ctx, &[1, t_total as i64, d_model as i64], &pert_v)
                .unwrap();
        let pert_out = enc.forward_full_causal(&ctx, &pert_t).unwrap().to_f32_vec(&ctx).unwrap();
        let tail_start = window_size * d_model;
        let tail_diff = full_out_v[tail_start..]
            .iter()
            .zip(pert_out[tail_start..].iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            tail_diff < 1e-5,
            "frame 0 must not leak past window_size={window_size}, got tail_diff={tail_diff}"
        );

        // 4. Long-stream bounded memory verification (16 chunks = 64 frames).
        for _ in 0..12 {
            let chunk_t = DenseTensor::from_f32_slice(
                &ctx,
                &[1, 4, d_model as i64],
                &rng.normal_vec(4 * d_model, 0.3),
            )
            .unwrap();
            let _ = enc.forward_streaming_chunk(&ctx, &chunk_t, &mut state).unwrap();
            assert_eq!(state.k_ring.len(), window_size * d_model);
            assert_eq!(state.v_ring.len(), window_size * d_model);
        }
        assert_eq!(state.frames_seen, 64);
        assert!(!enc.named_parameters("ergodic").is_empty());
    }

    #[test]
    fn test_delayed_streams_codec_adapter_alignment_and_roundtrip() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let (t_len, num_codebooks, text_delay) = (10usize, 8usize, 3usize);
        let text_pad_id = 0u32;
        let audio_pad_id = 2048u32;

        let adapter =
            DelayedStreamsCodecAdapter::new(num_codebooks, text_delay, text_pad_id, audio_pad_id)
                .unwrap();

        let mut audio_tokens = Vec::with_capacity(t_len * num_codebooks);
        for t in 0..t_len {
            for k in 0..num_codebooks {
                audio_tokens.push((t * 32 + k + 1) as u32);
            }
        }
        let text_tokens: Vec<u32> = (100u32..(100 + t_len as u32)).collect();

        // 1. Align streams and check exact padding & deterministic shift.
        let aligned = adapter.align_streams(&audio_tokens, &text_tokens).unwrap();
        assert_eq!(aligned.original_frames, t_len);
        assert_eq!(aligned.aligned_frames, t_len + text_delay);
        assert_eq!(aligned.text_tokens.len(), t_len + text_delay);
        assert_eq!(aligned.audio_tokens.len(), (t_len + text_delay) * num_codebooks);

        // Leading text frames 0..text_delay must be text_pad_id.
        for &tok in aligned.text_tokens.iter().take(text_delay) {
            assert_eq!(tok, text_pad_id);
        }
        // Shifted text tokens appear at f = t + text_delay.
        for t in 0..t_len {
            assert_eq!(aligned.text_tokens[t + text_delay], text_tokens[t]);
        }
        // Audio frames 0..t_len are exact, trailing flush frames t_len..t_len+text_delay are audio_pad_id.
        assert_eq!(&aligned.audio_tokens[..t_len * num_codebooks], &audio_tokens[..]);
        for &pad in &aligned.audio_tokens[t_len * num_codebooks..] {
            assert_eq!(pad, audio_pad_id);
        }

        // 2. Exact round-trip inverse extraction.
        let (rec_audio, rec_text) = adapter.extract_streams(&aligned).unwrap();
        assert_eq!(rec_audio, audio_tokens);
        assert_eq!(rec_text, text_tokens);

        // 3. Joint multi-stream frame packing & round-trip unpacking.
        let packed = adapter.pack_joint_frame_tokens(&aligned).unwrap();
        assert_eq!(packed.len(), aligned.aligned_frames * (1 + num_codebooks));
        let (unpack_audio, unpack_text) = adapter.unpack_joint_frame_tokens(&packed).unwrap();
        assert_eq!(unpack_audio, audio_tokens);
        assert_eq!(unpack_text, text_tokens);

        // 4. DenseTensor U32 round-trip.
        let a_t =
            DenseTensor::from_u32_slice(&ctx, &[t_len as i64, num_codebooks as i64], &audio_tokens)
                .unwrap();
        let t_t = DenseTensor::from_u32_slice(&ctx, &[t_len as i64], &text_tokens).unwrap();
        let (aa_t, at_t) = adapter.align_tensors(&ctx, &a_t, &t_t).unwrap();
        assert_eq!(&aa_t.dims()[..2], &[t_len + text_delay, num_codebooks]);
        assert_eq!(at_t.dims()[0], t_len + text_delay);
        let (ra_t, rt_t) = adapter.extract_tensors(&ctx, &aa_t, &at_t).unwrap();
        assert_eq!(ra_t.to_u32_vec(&ctx).unwrap(), audio_tokens);
        assert_eq!(rt_t.to_u32_vec(&ctx).unwrap(), text_tokens);

        // 5. Moshi semantic/acoustic split delay (text_delay=2, acoustic_delay=1) round-trip.
        let moshi = DelayedStreamsCodecAdapter::new_with_acoustic_delay(
            num_codebooks,
            2,
            1,
            text_pad_id,
            audio_pad_id,
        )
        .unwrap();
        let m_aligned = moshi.align_streams(&audio_tokens, &text_tokens).unwrap();
        assert_eq!(m_aligned.aligned_frames, t_len + 2);
        // Frame 0: semantic codebook k=0 is present, acoustic codebooks k>=1 are padded!
        assert_eq!(m_aligned.audio_tokens[0], audio_tokens[0]);
        for &tok in m_aligned.audio_tokens.iter().take(num_codebooks).skip(1) {
            assert_eq!(tok, audio_pad_id);
        }
        let (m_audio, m_text) = moshi.extract_streams(&m_aligned).unwrap();
        assert_eq!(m_audio, audio_tokens);
        assert_eq!(m_text, text_tokens);

        // Empty sequence T=0 round-trip
        let empty_aligned = adapter.align_streams(&[], &[]).unwrap();
        assert_eq!(empty_aligned.aligned_frames, text_delay);
        let (ea, et) = adapter.extract_streams(&empty_aligned).unwrap();
        assert!(ea.is_empty() && et.is_empty());

        // Validation rejections
        assert!(DelayedStreamsCodecAdapter::new(0, 2, 0, 2048).is_err());
        assert!(adapter.align_streams(&audio_tokens[..num_codebooks], &text_tokens).is_err());
    }
}
