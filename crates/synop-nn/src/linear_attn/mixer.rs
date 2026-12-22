use std::sync::Arc;

use synop_compute::{add, swiglu, ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use crate::specialized::SsmBlock;
use crate::universal_attn::UniversalAttention;
use super::layer::LinearAttention;

// ============================================================================
// Class-Equivalence SPI: Attention === LinearAttention === SSM (`SequenceMixer`)
// ============================================================================

/// Sub-family variant within the unified [`LinearAttention`] architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinearAttentionVariant {
    /// Vanilla feature-map Linear Attention (`elu(x) + 1`, additive state, no decay).
    StandardLinear,
    /// RetNet fixed per-head exponential retention decay (`gamma_h`, additive state).
    RetNet,
    /// Gated Linear Attention (GLA): data-dependent channel-wise decay `alpha_t in (0,1)^{D_k}`.
    Gla,
    /// Mamba-2 State Space Duality (SSD): scalar head decay `exp(-softplus(g))`, write `beta_t`, additive.
    Mamba2Ssd,
    /// DeltaNet: Householder delta-rule erasure `(I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T`.
    DeltaNet,
    /// Gated DeltaNet (GDN, ICLR 2025 / Qwen3-Next): scalar head decay `gamma_t` + Householder delta
    /// rule (`beta_t in (0, 2)`) + L2-normalized Q/K + gated RMSNorm output.
    Gdn,
    /// Gated DeltaNet-2 (GDN-2): fine-grained channel-wise decay `alpha_t in (0,1)^{D_k}` +
    /// decoupled erase/write Householder keys `(k_erase_t, k_t)` + `beta_t in (0, 2)` + gated RMSNorm.
    Gdn2,
    /// Kimi Delta Attention (KDA, Kimi Linear): low-rank fine-grained per-channel key decay
    /// `alpha_t = exp(-softplus(W_b W_a x_t))` + Householder delta rule (`beta_t in (0, 1)`) +
    /// L2-normalized Q/K + low-rank SiLU output gate + RMSNorm.
    Kda,
}

/// Architecture-class tag unifying Softmax Attention, Linear Attention, and SSM as peer mixers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SequenceMixerKind {
    SoftmaxAttention,
    LinearAttention(LinearAttentionVariant),
    StateSpaceModel,
    Custom(&'static str),
}

/// Dyn-compatible (`0 E0191`) Class-Equivalence SPI unifying:
/// - Softmax Attention (`UniversalAttention`: MHA/GQA/MLA/CrossAttn/M-RoPE/SWA/ALiBi)
/// - Linear Attention (`LinearAttention`: StandardLinear/RetNet/GLA/Mamba2Ssd/DeltaNet/GDN/GDN-2/KDA)
/// - State Space Models (`SsmBlock`: Mamba/Mamba-2)
///
/// Any layer, hybrid stack (e.g. Qwen3-Next 3:1 GDN:GQA, Kimi-Linear 3:1 KDA:MLA, Jamba), or
/// Layer 4 DAG can treat all three interchangeably through `Arc<dyn SequenceMixer>`.
pub trait SequenceMixer: PortModule {
    fn mixer_kind(&self) -> SequenceMixerKind;
    fn d_model(&self) -> usize;

    /// `true` for O(1)-state recurrent mixers (`LinearAttention`, `SsmBlock`), `false` for O(T) KV-cache.
    fn is_recurrent_o1(&self) -> bool;

    /// Per-batch recurrent state dimensions `[H, D_k, D_v]` (or `None` for KV-cache Softmax attention).
    fn recurrent_state_shape(&self) -> Option<[usize; 3]>;

    /// Executes the sequence mixer with optional incoming recurrent state and returns
    /// `(output_packet, optional_next_recurrent_state)`.
    fn forward_sequence_with_state(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prev_state: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(TensorPacket, Option<DenseTensor>)>;
}

const _: Option<&dyn SequenceMixer> = None;

// ============================================================================
// Class-Equivalence Impls for Existing UniversalAttention & SsmBlock
// ============================================================================

impl SequenceMixer for UniversalAttention {
    fn mixer_kind(&self) -> SequenceMixerKind {
        SequenceMixerKind::SoftmaxAttention
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn is_recurrent_o1(&self) -> bool {
        false
    }

    fn recurrent_state_shape(&self) -> Option<[usize; 3]> {
        None
    }

    fn forward_sequence_with_state(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        _prev_state: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(TensorPacket, Option<DenseTensor>)> {
        let pkt = self.forward_ports_with_overlay(ctx, inputs, prefix, overlay)?;
        Ok((pkt, None))
    }
}

impl PortModule for SsmBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_HIDDEN]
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
        let x = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "SsmBlock requires 'hidden' or 'input' port",
            ))?;
        let y = self.forward_infer_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}

impl SequenceMixer for SsmBlock {
    fn mixer_kind(&self) -> SequenceMixerKind {
        SequenceMixerKind::StateSpaceModel
    }

    fn d_model(&self) -> usize {
        self.w_out.out_features
    }

    fn is_recurrent_o1(&self) -> bool {
        true
    }

    fn recurrent_state_shape(&self) -> Option<[usize; 3]> {
        Some([self.w_a.out_features, self.w_b.out_features, 1])
    }

    fn forward_sequence_with_state(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        _prev_state: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(TensorPacket, Option<DenseTensor>)> {
        let pkt = self.forward_ports_with_overlay(ctx, inputs, prefix, overlay)?;
        Ok((pkt, None))
    }
}

// ============================================================================
// Polymorphic HybridSequenceBlock (Swaps Softmax / LinearAttention / SSM!)
// ============================================================================

/// Transformer / Hybrid Sequence Layer holding ANY class-equivalent `Arc<dyn SequenceMixer>`
/// (`UniversalAttention`, `LinearAttention` KDA/GDN/GDN-2/GLA/DeltaNet/SSD, or `SsmBlock`)
/// with Pre-RMSNorm and SwiGLU FFN. Enables Qwen3-Next, Kimi-Linear, Jamba, and Zamba stacks!
pub struct HybridSequenceBlock {
    pub norm1: RmsNorm,
    pub mixer: Arc<dyn SequenceMixer>,
    pub norm2: RmsNorm,
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
    in_ports: [&'static str; 1],
    out_ports: [&'static str; 1],
}

impl HybridSequenceBlock {
    pub fn new(
        ctx: &ComputeContext,
        mixer: Arc<dyn SequenceMixer>,
        d_ff: usize,
        norm_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let d_model = mixer.d_model();
        Ok(Self {
            norm1: RmsNorm::new(ctx, d_model, norm_eps)?,
            mixer,
            norm2: RmsNorm::new(ctx, d_model, norm_eps)?,
            w_gate: Linear::new(ctx, d_model, d_ff, rng)?,
            w_up: Linear::new(ctx, d_model, d_ff, rng)?,
            w_down: Linear::new(ctx, d_ff, d_model, rng)?,
            in_ports: [TensorPacket::PORT_HIDDEN],
            out_ports: [TensorPacket::PORT_OUTPUT],
        })
    }

    pub fn mixer_kind(&self) -> SequenceMixerKind {
        self.mixer.mixer_kind()
    }
}

impl Module for HybridSequenceBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.norm1.param_refs();
        v.extend(self.mixer.param_refs());
        v.extend(self.norm2.param_refs());
        v.extend(self.w_gate.param_refs());
        v.extend(self.w_up.param_refs());
        v.extend(self.w_down.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.norm1.param_muts();
        v.extend(self.norm2.param_muts());
        v.extend(self.w_gate.param_muts());
        v.extend(self.w_up.param_muts());
        v.extend(self.w_down.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .norm1
            .named_parameters(&join_param_path(prefix, "input_layernorm"));
        v.extend(
            self.mixer
                .named_parameters(&join_param_path(prefix, "mixer")),
        );
        v.extend(
            self.norm2
                .named_parameters(&join_param_path(prefix, "post_mixer_layernorm")),
        );
        v.extend(
            self.w_gate
                .named_parameters(&join_param_path(prefix, "mlp.gate_proj")),
        );
        v.extend(
            self.w_up
                .named_parameters(&join_param_path(prefix, "mlp.up_proj")),
        );
        v.extend(
            self.w_down
                .named_parameters(&join_param_path(prefix, "mlp.down_proj")),
        );
        v
    }
}

impl PortModule for HybridSequenceBlock {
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
        let x = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "HybridSequenceBlock requires 'hidden' or 'input' port",
            ))?;
        let h1 = self.norm1.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "input_layernorm"),
            overlay,
        )?;
        // Forward all extra ports (mask, position_ids, state_in, encoder_kv) to the SequenceMixer!
        let mut mixer_in = inputs.clone();
        mixer_in.insert(TensorPacket::PORT_HIDDEN, h1);
        let (mixer_pkt, next_state) = self.mixer.forward_sequence_with_state(
            ctx,
            &mixer_in,
            inputs.get(LinearAttention::PORT_STATE_IN),
            &join_param_path(prefix, "mixer"),
            overlay,
        )?;
        let m_out = mixer_pkt.require(TensorPacket::PORT_OUTPUT)?;
        let res1 = add(ctx, x, m_out)?;

        let h2 = self.norm2.forward_infer_with_overlay(
            ctx,
            &res1,
            &join_param_path(prefix, "post_mixer_layernorm"),
            overlay,
        )?;
        let gate = self.w_gate.forward_infer_with_overlay(
            ctx,
            &h2,
            &join_param_path(prefix, "mlp.gate_proj"),
            overlay,
        )?;
        let up = self.w_up.forward_infer_with_overlay(
            ctx,
            &h2,
            &join_param_path(prefix, "mlp.up_proj"),
            overlay,
        )?;
        let act = swiglu(ctx, &gate, &up)?;
        let down = self.w_down.forward_infer_with_overlay(
            ctx,
            &act,
            &join_param_path(prefix, "mlp.down_proj"),
            overlay,
        )?;
        let out = add(ctx, &res1, &down)?;

        let mut pkt = TensorPacket::single(TensorPacket::PORT_OUTPUT, out);
        if let Some(st) = next_state {
            pkt.insert(LinearAttention::PORT_STATE_OUT, st);
        }
        Ok(pkt)
    }
}
