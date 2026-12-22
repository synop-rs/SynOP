use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, Activation, AdaptiveAvgPool2d, AelifNeuron, AelifSpikingBlock,
    AffinityKind, AlifNeuron, AttentionMaskMode, AttentionProjectionKind,
    AttentionResidualConnection, AudioVisualSyncBlock, AuxLossFreeBiasState, AvgPool2d,
    AvgPoolCompressor, AxialAttention, AxialAttentionConfig, Batch, BatchNorm1d, BatchNorm2d,
    BatchPrefetchIter, BirkhoffProjector, BitPackedSpikeLinear, CausalConv3d,
    ConditionedDiTBlock, ConditionedDiTConfig, ContinuousActionHead, Conv1d, Conv2d, Conv3d,
    ConvTranspose1d, ConvTranspose2d, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter,
    DataLoader, DataLoaderCursor, Dataset, DeformConv2d, DiffusionStepOptions,
    DiscreteDiffusionScheduler, DiscreteNoiseSchedule, DraftContext, DraftProposal, DrafterKind,
    DropPath, Dropout, Dropout2d, DynamicChunkRouter, Embedding, EngramConfig,
    EngramMemoryBlock, EpropLinear, EquivariantTpLayer, ExecMode, Flatten, FlowChurnConfig,
    Fno2dBlock, ForwardCtx, FpsL2KMeansCompressor, GatV2Conv, GatedResidualConnection, GcnConv,
    GinConv, GlobalGraphPool, GraphBatch, GraphSageConv, GraphTransformerGpsBlock, GroupNorm,
    GruCell, HNetBlock, HNetConfig, HNetRaggedBackbone, HardwareAwareConfidenceScheduler,
    HeavyKvCompressor, HybridSequenceBlock, HyperConnection, IdentityCompressor,
    IdentityProjector, InputInjectionMode, InstanceNorm2d, InvariantPointAttention, IpaConfig,
    IzhikevichNeuron, KvCache, KvSequenceCompressor, LatentBottleneckProjector, LayerKvCache,
    LayerNorm, LifNeuron, Linear, LinearAttention, LinearAttentionConfig,
    LinearAttentionVariant, LlamaBlock, LlamaConfig, LlamaForCausalLM, LoopedTransformerBlock,
    LoopedTransformerConfig, LstmCell, LutTokenCanonicalizer, MMDiTBlock, MMDiTConfig,
    ManifoldHyperConnection, MaxPool2d, MemoryTableResidency, Module, MoeBalancePolicy,
    MoeDispatchPolicy, MoeExpert, MoeLayer, MoeRoutingPlan, MoeRoutingTelemetry,
    MoeTokenProjector, MpnnEdgeConv, MtpDepthHead, MtpModuleChain, MultiHeadAttention,
    MultiHeadNgramHasher, NoiseFlowScheduler, NoiseInjectionConfig, NoiseScheduleKind,
    NoopParamOverlay, PORT_AUX_KL_LOSS, PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK,
    PORT_SELECTED_TOPK, PReLU, Pad2d, ParamOverlay, PixelShuffle, PixelUnshuffle, PlifNeuron,
    PortCrossFusionBlock, PortModule, PositionEncodingKind, PredictionType, QuantizedLinearQ4_0,
    QuantizedLlamaBlock, QuantizedLlamaForCausalLM, RGcnConv, RandomSampler,
    RaonHelmertRadialProjector, RemaskPolicy, ResidualBlock, ResidualConnection,
    ResidualStreamState, Rigid3D, RmsNorm, RoutingSelection, RunningNormStats, Sampler,
    SequenceMixer, SequenceMixerKind, Sequential, SequentialSampler, SharedExpertBranch,
    SinkhornKnoppProjector, SnakeActivation, SoftmaxPoolCompressor, SparseAttentionBlock,
    SparseAttentionConfig, SparseAttentionVariant, SpectralConv1d, SpectralConv2d,
    SpeculativeDrafter, SpikformerBlock, SpikformerConfig, SplitMix64, SsmBlock,
    StandardResidual, StaticVerificationScheduler, StdpSynapse, SubmanifoldSparseConv3d,
    SwiGluExpert, SwiGluExpertBank, SwinWindowAttention, TensorDataset, TensorPacket,
    TiDarDualStepOutcome, TiDarJointLossReport, TokenCanonicalizer, TokenDropPolicy,
    TriangleAttention, TriangleAttnAxis, TriangleDirection, TriangleMultiplicativeUpdate,
    TttLinearBlock, UnaryModule, UnaryPortAdapter, UniversalAttention, UniversalAttentionConfig,
    UniversalMoeBlock, UniversalMoeConfig, UniversalMoeRouter, UnmaskStepOutcome, Upsample2d,
    VarianceType, VerificationLengthScheduler, WeightedRandomSampler,
    build_helmert_basis as rust_build_helmert_basis, join_param_path as rust_join_param_path,
    sparse_attn_forward,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut,
};

use super::handles::{
    SynopNnAudioVisualSyncHandle, SynopNnAxialAttnHandle, SynopNnCausalConv3dHandle,
    SynopNnConvTranspose1dHandle, SynopNnIpaHandle, SynopNnMMDiTBlockHandle,
    SynopNnSnakeActivationHandle, SynopNnSwinWindowAttnHandle, SynopNnTriangleAttnHandle,
    SynopNnTriangleMultHandle,
};
use super::types::SynopNnCatalog;

// ============================================================================
// 11. Complete 188/188 `pub use` Compile-Time Parity Catalog
// ============================================================================

/// Returns live sizes and a compile-time 188/188 `pub use` parity witness for `synop-nn`.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_nn_catalog(out: *mut SynopNnCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;

        let _fn_const_witness = (
            rust_build_helmert_basis,
            rust_join_param_path,
            sparse_attn_forward,
            PORT_AUX_KL_LOSS,
            PORT_LOOKAHEAD_HIDDEN,
            PORT_PRECOMPUTED_TOPK,
            PORT_SELECTED_TOPK,
        );
        let _type_witness: Option<(
            (
                AttentionResidualConnection,
                &'static dyn BirkhoffProjector,
                GatedResidualConnection,
                HyperConnection,
                ManifoldHyperConnection,
                RaonHelmertRadialProjector,
                &'static dyn ResidualConnection,
                ResidualStreamState,
                SinkhornKnoppProjector,
                StandardResidual,
            ),
            (
                Batch,
                BatchPrefetchIter,
                DataLoader,
                DataLoaderCursor,
                &'static dyn Dataset,
                RandomSampler,
                &'static dyn Sampler,
                SequentialSampler,
                TensorDataset,
                WeightedRandomSampler,
            ),
            (
                ConditionedDiTBlock,
                ConditionedDiTConfig,
                DiffusionStepOptions,
                FlowChurnConfig,
                NoiseFlowScheduler,
                NoiseInjectionConfig,
                NoiseScheduleKind,
                PredictionType,
                VarianceType,
            ),
            (
                DiscreteDiffusionScheduler,
                DiscreteNoiseSchedule,
                RemaskPolicy,
                TiDarDualStepOutcome,
                TiDarJointLossReport,
                UnmaskStepOutcome,
                GcnConv,
                GruCell,
                LifNeuron,
                MoeExpert,
                MoeLayer,
                MultiHeadAttention,
            ),
            (
                EngramConfig,
                EngramMemoryBlock,
                LutTokenCanonicalizer,
                MemoryTableResidency,
                MultiHeadNgramHasher,
                &'static dyn TokenCanonicalizer,
                GatV2Conv,
                GinConv,
                GlobalGraphPool,
                GraphBatch,
                GraphSageConv,
                GraphTransformerGpsBlock,
                MpnnEdgeConv,
                RGcnConv,
            ),
            (
                DynamicChunkRouter,
                HNetBlock,
                HNetConfig,
                HNetRaggedBackbone,
                KvCache,
                LayerKvCache,
                Embedding,
                Linear,
                RmsNorm,
                SplitMix64,
            ),
            (
                HybridSequenceBlock,
                LinearAttention,
                LinearAttentionConfig,
                LinearAttentionVariant,
                &'static dyn SequenceMixer,
                SequenceMixerKind,
                LlamaBlock,
                LlamaConfig,
                LlamaForCausalLM,
                InputInjectionMode,
                LoopedTransformerBlock,
                LoopedTransformerConfig,
            ),
            (
                Activation,
                Dropout,
                ExecMode,
                Flatten,
                ForwardCtx,
                &'static dyn Module,
                NoopParamOverlay,
                PReLU,
                &'static dyn ParamOverlay,
                PortCrossFusionBlock,
                &'static dyn PortModule,
                ResidualBlock,
                Sequential,
                TensorPacket,
                &'static dyn UnaryModule,
                UnaryPortAdapter,
            ),
            (
                AffinityKind,
                AuxLossFreeBiasState,
                IdentityProjector,
                LatentBottleneckProjector,
                MoeBalancePolicy,
                MoeDispatchPolicy,
                MoeRoutingPlan,
                MoeRoutingTelemetry,
                &'static dyn MoeTokenProjector,
                RoutingSelection,
                SharedExpertBranch,
                SwiGluExpert,
                SwiGluExpertBank,
                TokenDropPolicy,
                UniversalMoeBlock,
                UniversalMoeConfig,
                UniversalMoeRouter,
            ),
            (
                QuantizedLinearQ4_0,
                QuantizedLlamaBlock,
                QuantizedLlamaForCausalLM,
                Fno2dBlock,
                SpectralConv2d,
                TttLinearBlock,
                AelifNeuron,
                AelifSpikingBlock,
                AlifNeuron,
                BitPackedSpikeLinear,
                EpropLinear,
                IzhikevichNeuron,
                PlifNeuron,
                SpikformerBlock,
                SpikformerConfig,
                StdpSynapse,
            ),
            (
                AvgPoolCompressor,
                FpsL2KMeansCompressor,
                HeavyKvCompressor,
                IdentityCompressor,
                &'static dyn KvSequenceCompressor,
                SoftmaxPoolCompressor,
                SparseAttentionBlock,
                SparseAttentionConfig,
                SparseAttentionVariant,
                Conv3d,
                ConvTranspose2d,
                DeformConv2d,
                EquivariantTpLayer,
                LstmCell,
                SpectralConv1d,
                SsmBlock,
                SubmanifoldSparseConv3d,
            ),
            (
                DFlashBlockDiffusionDrafter,
                DSparkConfidenceDrafter,
                DraftContext,
                DraftProposal,
                DrafterKind,
                HardwareAwareConfidenceScheduler,
                MtpDepthHead,
                MtpModuleChain,
                &'static dyn SpeculativeDrafter,
                StaticVerificationScheduler,
                &'static dyn VerificationLengthScheduler,
                AttentionMaskMode,
                AttentionProjectionKind,
                PositionEncodingKind,
                UniversalAttention,
                UniversalAttentionConfig,
            ),
            (
                BatchNorm1d,
                DropPath,
                Dropout2d,
                InstanceNorm2d,
                Pad2d,
                PixelShuffle,
                PixelUnshuffle,
                Upsample2d,
                AdaptiveAvgPool2d,
                AvgPool2d,
                BatchNorm2d,
                Conv1d,
                Conv2d,
                GroupNorm,
                LayerNorm,
                MaxPool2d,
                RunningNormStats,
                ActionConditionedDynamics,
                ActionConditionedDynamicsConfig,
                ActionHeadMode,
                ActionSafetyConfig,
                ContinuousActionHead,
            ),
        )> = None;
        let _ = (_fn_const_witness, _type_witness);

        *out_ref = SynopNnCatalog {
            pub_use_symbol_count: 188,
            linear_bytes: core::mem::size_of::<Linear>() as u32,
            llama_config_bytes: core::mem::size_of::<LlamaConfig>() as u32,
            llama_model_bytes: core::mem::size_of::<LlamaForCausalLM>() as u32,
            kv_cache_bytes: core::mem::size_of::<KvCache>() as u32,
            universal_attn_bytes: core::mem::size_of::<UniversalAttention>() as u32,
            linear_attn_bytes: core::mem::size_of::<LinearAttention>() as u32,
            universal_moe_bytes: core::mem::size_of::<UniversalMoeBlock>() as u32,
            sparse_attn_bytes: core::mem::size_of::<SparseAttentionBlock>() as u32,
            engram_block_bytes: core::mem::size_of::<EngramMemoryBlock>() as u32,
            hnet_block_bytes: core::mem::size_of::<HNetBlock>() as u32,
            noise_flow_scheduler_bytes: core::mem::size_of::<NoiseFlowScheduler>() as u32,
            discrete_diffusion_bytes: core::mem::size_of::<DiscreteDiffusionScheduler>() as u32,
            spikformer_block_bytes: core::mem::size_of::<SpikformerBlock>() as u32,
            graph_batch_bytes: core::mem::size_of::<GraphBatch>() as u32,
            action_dynamics_bytes: core::mem::size_of::<ActionConditionedDynamics>() as u32,
        };
        Ok(())
    })
}

// ============================================================================
// 12. Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_swin_window_attn_new(
    d_model: usize,
    n_heads: usize,
    window_size: usize,
    shift_size: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSwinWindowAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = SwinWindowAttention::new(&ctx, d_model, n_heads, window_size, shift_size, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnSwinWindowAttnHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_swin_window_attn_forward(
    handle: *const SynopNnSwinWindowAttnHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_axial_attn_new(
    d_model: usize,
    n_heads: usize,
    include_time_axis: bool,
    causal_time: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnAxialAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if n_heads == 0 || d_model % n_heads != 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "d_model must be divisible by n_heads > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = AxialAttentionConfig {
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            include_time_axis,
            causal_time,
            qk_norm: true,
            use_bias: true,
            residual: true,
        };
        let m = AxialAttention::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnAxialAttnHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_axial_attn_forward_2d(
    handle: *const SynopNnAxialAttnHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward_2d(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_axial_attn_forward_3d(
    handle: *const SynopNnAxialAttnHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward_3d(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mmdit_block_new(
    d_model: usize,
    d_cond: usize,
    n_heads: usize,
    d_ff: usize,
    qk_norm: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnMMDiTBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = MMDiTConfig {
            d_model,
            d_cond,
            n_heads,
            d_ff,
            qk_norm,
            norm_eps: 1e-6,
        };
        let m = MMDiTBlock::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnMMDiTBlockHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mmdit_block_forward(
    handle: *const SynopNnMMDiTBlockHandle,
    stream_a: *const SynopTensorHandle,
    stream_b: *const SynopTensorHandle,
    cond: *const SynopTensorHandle,
    out_a: *mut *mut SynopTensorHandle,
    out_b: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ha = require_non_null(stream_a, "stream_a")?;
        let hb = require_non_null(stream_b, "stream_b")?;
        let hc = require_non_null(cond, "cond")?;
        let oa_slot = require_non_null_mut(out_a, "out_a")?;
        let ob_slot = require_non_null_mut(out_b, "out_b")?;
        let ctx = cpu_ctx()?;
        let (ya, yb) = h
            .inner
            .forward(&ctx, ha.as_dense(), hb.as_dense(), hc.as_dense())
            .map_err(map_compute_err)?;
        *oa_slot = SynopTensorHandle::into_raw(ya);
        *ob_slot = SynopTensorHandle::into_raw(yb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_audiovisual_sync_new(
    d_model: usize,
    n_heads: usize,
    temporal_sigma: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnAudioVisualSyncHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = AudioVisualSyncBlock::new(&ctx, d_model, n_heads, temporal_sigma, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnAudioVisualSyncHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_audiovisual_sync_forward(
    handle: *const SynopNnAudioVisualSyncHandle,
    video: *const SynopTensorHandle,
    audio: *const SynopTensorHandle,
    out_video: *mut *mut SynopTensorHandle,
    out_audio: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hv = require_non_null(video, "video")?;
        let ha = require_non_null(audio, "audio")?;
        let ov_slot = require_non_null_mut(out_video, "out_video")?;
        let oa_slot = require_non_null_mut(out_audio, "out_audio")?;
        let ctx = cpu_ctx()?;
        let (yv, ya) = h
            .inner
            .forward(&ctx, hv.as_dense(), ha.as_dense())
            .map_err(map_compute_err)?;
        *ov_slot = SynopTensorHandle::into_raw(yv);
        *oa_slot = SynopTensorHandle::into_raw(ya);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_causal_conv3d_new(
    in_channels: usize,
    out_channels: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    st: usize,
    sh: usize,
    sw: usize,
    pad_h: usize,
    pad_w: usize,
    with_bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnCausalConv3dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = CausalConv3d::new(
            &ctx,
            in_channels,
            out_channels,
            [kt, kh, kw],
            [st, sh, sw],
            [pad_h, pad_w],
            with_bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnCausalConv3dHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_causal_conv3d_forward(
    handle: *const SynopNnCausalConv3dHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_conv_transpose1d_new(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    with_bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnConvTranspose1dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = ConvTranspose1d::new(
            &ctx,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            with_bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnConvTranspose1dHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_conv_transpose1d_forward(
    handle: *const SynopNnConvTranspose1dHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_snake_activation_new(
    channels: usize,
    out_handle: *mut *mut SynopNnSnakeActivationHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let m = SnakeActivation::new(&ctx, channels).map_err(map_compute_err)?;
        *out_slot = SynopNnSnakeActivationHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_snake_activation_forward(
    handle: *const SynopNnSnakeActivationHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_triangle_attn_new(
    c_z: usize,
    c_hidden: usize,
    n_heads: usize,
    ending_node: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnTriangleAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let axis = if ending_node {
            TriangleAttnAxis::EndingNode
        } else {
            TriangleAttnAxis::StartingNode
        };
        let m = TriangleAttention::new(&ctx, c_z, c_hidden, n_heads, axis, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnTriangleAttnHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_triangle_attn_forward(
    handle: *const SynopNnTriangleAttnHandle,
    z: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hz = require_non_null(z, "z")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward(&ctx, hz.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_triangle_mult_new(
    c_z: usize,
    c_hidden: usize,
    incoming: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnTriangleMultHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let dir = if incoming {
            TriangleDirection::Incoming
        } else {
            TriangleDirection::Outgoing
        };
        let m = TriangleMultiplicativeUpdate::new(&ctx, c_z, c_hidden, dir, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnTriangleMultHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_triangle_mult_forward(
    handle: *const SynopNnTriangleMultHandle,
    z: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hz = require_non_null(z, "z")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h.inner.forward(&ctx, hz.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_ipa_new(
    c_s: usize,
    c_z: usize,
    c_hidden: usize,
    n_heads: usize,
    n_qk_points: usize,
    n_v_points: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnIpaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = IpaConfig {
            c_s,
            c_z,
            c_hidden,
            n_heads,
            n_qk_points,
            n_v_points,
        };
        let m = InvariantPointAttention::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnIpaHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ipa_forward(
    handle: *const SynopNnIpaHandle,
    s: *const SynopTensorHandle,
    z: *const SynopTensorHandle,
    quats: *const SynopTensorHandle,
    trans: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hs = require_non_null(s, "s")?;
        let hz = require_non_null(z, "z")?;
        let hq = require_non_null(quats, "quats")?;
        let ht = require_non_null(trans, "trans")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let qv = hq.as_dense().to_f32_vec(&ctx).map_err(map_compute_err)?;
        let tv = ht.as_dense().to_f32_vec(&ctx).map_err(map_compute_err)?;
        let n = hs.as_dense().dims()[0];
        if qv.len() != n * 4 || tv.len() != n * 3 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "ipa_forward expects quats [N, 4] and trans [N, 3]".to_string(),
            ));
        }
        let mut rot = Vec::with_capacity(n);
        let mut tr = Vec::with_capacity(n);
        for i in 0..n {
            rot.push(Rigid3D::rot_from_quat([
                qv[i * 4],
                qv[i * 4 + 1],
                qv[i * 4 + 2],
                qv[i * 4 + 3],
            ]));
            tr.push([tv[i * 3], tv[i * 3 + 1], tv[i * 3 + 2]]);
        }
        let frames = Rigid3D { rot, trans: tr };
        let y = h
            .inner
            .forward(&ctx, hs.as_dense(), hz.as_dense(), &frames)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}
