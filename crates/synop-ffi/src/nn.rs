//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 Neural Networks (`synop-nn`).
//!
//! Exports 100.0% of `synop-nn`'s Rust `pub use` surface (all 188 symbols across core layers,
//! norms, spatial convolutions, pooling, padding, dropout, composable `UnaryModule` / `Sequential`
//! / `PortModule`, Birkhoff / Raon-Helmert / Sinkhorn mHC highways, AttnRes, MHA, Universal
//! GQA/MLA Attention, Sparse Attention & KV compressors, Linear Attention, Hybrid & Looped
//! Transformer blocks, Universal MoE & routing, `LlamaForCausalLM` + `KvCache` + Q4_0 quantized
//! Llama, Engram memory, H-Net, FNO2D / Spectral / TTT / Equivariant / Sparse 3D, Diffusion /
//! Flow / Discrete Diffusion, Speculative Drafters, GNNs, Neuromorphic SNNs, Embodied World
//! Models, and DataLoader) behind `crate::firewall::ffi_guard`, strict `NonNull` / `CStr` /
//! slice validation, fixed-size POD structs, and 8-byte opaque RAII handles.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::Arc;

use synop_autograd::Tape;
use synop_compute::{
    i32_tensor_from_slice, AelifParams, DenseTensor, GeneratorArg, InterpolateMode,
    QuantizedTensorQ4_0, SpikeResetMode, SurrogateGradKind, VoxelRulebook,
};
use synop_nn::{
    build_helmert_basis as rust_build_helmert_basis, join_param_path as rust_join_param_path,
    sparse_attn_forward, ActionConditionedDynamics, ActionConditionedDynamicsConfig,
    ActionHeadMode, ActionSafetyConfig, Activation, AdaptiveAvgPool2d, AelifNeuron,
    AelifSpikingBlock, AffinityKind, AlifNeuron, AttentionMaskMode, AttentionProjectionKind,
    AttentionResidualConnection, AudioVisualSyncBlock, AuxLossFreeBiasState, AvgPool2d,
    AvgPoolCompressor, AxialAttention, AxialAttentionConfig, Batch,
    BatchNorm1d, BatchNorm2d, BatchPrefetchIter, BirkhoffProjector, BitPackedSpikeLinear,
    CausalConv3d, ConditionedDiTBlock, ConditionedDiTConfig, ContinuousActionHead, Conv1d, Conv2d,
    Conv3d, ConvTranspose1d, ConvTranspose2d, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter,
    DataLoader, DataLoaderCursor, Dataset, DeformConv2d, DiffusionStepOptions,
    DiscreteDiffusionScheduler, DiscreteNoiseSchedule, DraftContext, DraftProposal, DrafterKind,
    DropPath, Dropout, Dropout2d, DynamicChunkRouter, Embedding, EngramConfig, EngramMemoryBlock,
    EpropLinear, EquivariantTpLayer, ExecMode, Flatten, FlowChurnConfig, Fno2dBlock, ForwardCtx,
    FpsL2KMeansCompressor, GatV2Conv, GatedResidualConnection, GcnConv, GinConv, GlobalGraphPool,
    GraphBatch, GraphSageConv, GraphTransformerGpsBlock, GroupNorm, GruCell, HNetBlock, HNetConfig,
    HNetRaggedBackbone, HardwareAwareConfidenceScheduler, HeavyKvCompressor, HybridSequenceBlock,
    HyperConnection, IdentityCompressor, IdentityProjector, InputInjectionMode, InstanceNorm2d,
    InvariantPointAttention, IpaConfig, IzhikevichNeuron, KvCache, KvSequenceCompressor,
    LatentBottleneckProjector, LayerKvCache, LayerNorm, LifNeuron, Linear, LinearAttention,
    LinearAttentionConfig, LinearAttentionVariant, LlamaBlock, LlamaConfig, LlamaForCausalLM,
    LoopedTransformerBlock, LoopedTransformerConfig, LstmCell, LutTokenCanonicalizer, MMDiTBlock,
    MMDiTConfig, ManifoldHyperConnection, MaxPool2d, MemoryTableResidency, MoeBalancePolicy,
    MoeDispatchPolicy, MoeExpert, MoeLayer, MoeRoutingPlan, MoeRoutingTelemetry, MoeTokenProjector,
    Module, MpnnEdgeConv, MtpDepthHead, MtpModuleChain, MultiHeadAttention, MultiHeadNgramHasher,
    NoiseFlowScheduler, NoiseInjectionConfig, NoiseScheduleKind, NoopParamOverlay, PReLU, Pad2d,
    ParamOverlay, PixelShuffle, PixelUnshuffle, PlifNeuron, PortCrossFusionBlock, PortModule,
    PositionEncodingKind, PredictionType, QuantizedLinearQ4_0, QuantizedLlamaBlock,
    QuantizedLlamaForCausalLM, RGcnConv, RandomSampler, RaonHelmertRadialProjector, RemaskPolicy,
    ResidualBlock, ResidualConnection, ResidualStreamState, Rigid3D, RmsNorm, RoutingSelection,
    RunningNormStats, Sampler, SequenceMixer, SequenceMixerKind, Sequential, SequentialSampler,
    SharedExpertBranch, SinkhornKnoppProjector, SnakeActivation, SoftmaxPoolCompressor,
    SparseAttentionBlock, SparseAttentionConfig, SparseAttentionVariant, SpectralConv1d,
    SpectralConv2d, SpeculativeDrafter, SpikformerBlock, SpikformerConfig, SplitMix64, SsmBlock,
    StandardResidual, StaticVerificationScheduler, StdpSynapse, SubmanifoldSparseConv3d,
    SwiGluExpert, SwiGluExpertBank, SwinWindowAttention, TensorDataset, TensorPacket,
    TiDarDualStepOutcome, TiDarJointLossReport, TokenCanonicalizer, TokenDropPolicy,
    TriangleAttention, TriangleAttnAxis, TriangleDirection, TriangleMultiplicativeUpdate,
    TttLinearBlock, UnaryModule, UnaryPortAdapter, UniversalAttention, UniversalAttentionConfig,
    UniversalMoeBlock, UniversalMoeConfig, UniversalMoeRouter, UnmaskStepOutcome, Upsample2d,
    VarianceType, VerificationLengthScheduler, WeightedRandomSampler, PORT_AUX_KL_LOSS,
    PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK, PORT_SELECTED_TOPK,
};
use synop_opschema::PrecisionPolicy;
use synop_tensor::ScatterReduceOp;

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NULL_POINTER,
};
use crate::foundation::parse_quant_scheme;
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal FFI Helpers
// ============================================================================

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

#[inline]
fn write_slice_out<T: Copy>(
    src: &[T],
    out_buf: *mut T,
    cap: usize,
    out_len: *mut usize,
    name: &str,
) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if src.is_empty() {
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, name)?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("{name} capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

#[inline]
fn optional_tensor<'a>(ptr: *const SynopTensorHandle) -> Option<&'a DenseTensor> {
    NonNull::new(ptr as *mut SynopTensorHandle).map(|nn| {
        // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle` for this call.
        unsafe { nn.as_ref().as_dense() }
    })
}

#[inline]
fn write_optional_tensor(slot: *mut *mut SynopTensorHandle, tensor: DenseTensor) {
    if let Some(nn) = NonNull::new(slot) {
        // SAFETY: `nn` is non-null and writable per C API contract.
        unsafe {
            *nn.as_ptr() = SynopTensorHandle::into_raw(tensor);
        }
    }
}

#[inline]
fn decode_surrogate(tag: u32) -> FfiResult<SurrogateGradKind> {
    match tag {
        0 => Ok(SurrogateGradKind::FastSigmoid),
        1 => Ok(SurrogateGradKind::Atan),
        2 => Ok(SurrogateGradKind::SuperSpike),
        3 => Ok(SurrogateGradKind::Triangular),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown surrogate tag {tag}"))),
    }
}

#[inline]
fn decode_reset_mode(tag: u32) -> FfiResult<SpikeResetMode> {
    match tag {
        0 => Ok(SpikeResetMode::ZeroHard),
        1 => Ok(SpikeResetMode::SubtractSoft),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown reset_mode tag {tag}"))),
    }
}

#[inline]
fn decode_aelif_preset(tag: u32) -> FfiResult<AelifParams> {
    match tag {
        0 => Ok(AelifParams::adapting()),
        1 => Ok(AelifParams::bursting()),
        2 => Ok(AelifParams::tonic()),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown AELIF preset tag {tag}"))),
    }
}

#[inline]
fn decode_scatter_reduce(tag: u32) -> FfiResult<ScatterReduceOp> {
    match tag {
        0 => Ok(ScatterReduceOp::Sum),
        1 => Ok(ScatterReduceOp::Mean),
        2 => Ok(ScatterReduceOp::Max),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown scatter reduce tag {tag}"))),
    }
}

#[inline]
fn parse_linear_attn_variant(name: &str) -> FfiResult<LinearAttentionVariant> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "standard_linear" => Ok(LinearAttentionVariant::StandardLinear),
        "retnet" => Ok(LinearAttentionVariant::RetNet),
        "gla" => Ok(LinearAttentionVariant::Gla),
        "mamba2_ssd" | "ssd" => Ok(LinearAttentionVariant::Mamba2Ssd),
        "deltanet" => Ok(LinearAttentionVariant::DeltaNet),
        "gdn" => Ok(LinearAttentionVariant::Gdn),
        "gdn2" => Ok(LinearAttentionVariant::Gdn2),
        "kda" => Ok(LinearAttentionVariant::Kda),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown linear attention variant '{other}'"),
        )),
    }
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD Llama configuration (`32` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnLlamaConfig {
    pub vocab_size: u32,
    pub d_model: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub d_ff: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
}
const _: () = assert!(core::mem::size_of::<SynopNnLlamaConfig>() == 32);

impl SynopNnLlamaConfig {
    fn to_rust(self) -> FfiResult<LlamaConfig> {
        let cfg = LlamaConfig {
            vocab_size: self.vocab_size as usize,
            d_model: self.d_model as usize,
            n_layers: self.n_layers as usize,
            n_heads: self.n_heads as usize,
            n_kv_heads: if self.n_kv_heads == 0 {
                self.n_heads as usize
            } else {
                self.n_kv_heads as usize
            },
            d_ff: if self.d_ff == 0 {
                (self.d_model as usize).saturating_mul(4)
            } else {
                self.d_ff as usize
            },
            rope_theta: if self.rope_theta == 0.0 {
                10000.0
            } else {
                self.rope_theta
            },
            rms_eps: if self.rms_eps == 0.0 {
                1e-5
            } else {
                self.rms_eps
            },
        };
        cfg.validate().map_err(map_compute_err)?;
        Ok(cfg)
    }
}

/// C99 POD scalar outputs of `RaonHelmertRadialProjector::project_detailed` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnRaonProjectionMetrics {
    pub rho: f64,
    pub gamma: f64,
}
const _: () = assert!(core::mem::size_of::<SynopNnRaonProjectionMetrics>() == 16);

/// C99 POD MoE routing telemetry summary (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnMoeTelemetry {
    pub total_balance_loss: f64,
    pub load_cv: f64,
    pub num_tokens: u32,
    pub top_k: u32,
    pub total_routed_assignments: u32,
    pub dropped_assignments: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnMoeTelemetry>() == 32);

/// C99 POD masked discrete diffusion ELBO loss result (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnMaskedDiffusionElbo {
    pub loss: f64,
    pub masked_count: u32,
    pub _pad0: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnMaskedDiffusionElbo>() == 16);

/// C99 POD bit-packed spiking linear event density stats (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnBitPackedStats {
    pub density: f64,
    pub active_events: u32,
    pub _pad0: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnBitPackedStats>() == 16);

/// C99 POD reverse diffusion / flow step options (`32` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnDiffusionStepConfig {
    pub prediction_type: u32,
    pub variance_type: u32,
    pub num_inference_steps: u32,
    pub clip_sample: f32,
    pub dynamic_thresholding_ratio: f32,
    pub has_clip_sample: u8,
    pub has_dynamic_thresholding: u8,
    pub _pad0: [u8; 2],
    pub flow_s_churn: f32,
    pub flow_s_noise: f32,
}
const _: () = assert!(core::mem::size_of::<SynopNnDiffusionStepConfig>() == 32);

impl SynopNnDiffusionStepConfig {
    fn to_rust(self) -> FfiResult<DiffusionStepOptions> {
        let prediction_type = match self.prediction_type {
            0 => PredictionType::Epsilon,
            1 => PredictionType::Sample,
            2 => PredictionType::VPrediction,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown PredictionType tag {other}"),
                ))
            }
        };
        let variance_type = match self.variance_type {
            0 => VarianceType::FixedSmall,
            1 => VarianceType::FixedLarge,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown VarianceType tag {other}"),
                ))
            }
        };
        Ok(DiffusionStepOptions {
            prediction_type,
            variance_type,
            clip_sample: if self.has_clip_sample != 0 {
                Some(self.clip_sample)
            } else {
                None
            },
            dynamic_thresholding_ratio: if self.has_dynamic_thresholding != 0 {
                Some(self.dynamic_thresholding_ratio)
            } else {
                None
            },
            flow_churn: FlowChurnConfig {
                s_churn: self.flow_s_churn,
                s_tmin: 0.0,
                s_tmax: f32::INFINITY,
                s_noise: if self.flow_s_noise == 0.0 {
                    1.0
                } else {
                    self.flow_s_noise
                },
            },
            num_inference_steps: self.num_inference_steps.max(1) as usize,
        })
    }
}

/// C99 POD catalog of `synop-nn`'s 188 `pub use` symbols & live type sizes (`64` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNnCatalog {
    pub pub_use_symbol_count: u32,
    pub linear_bytes: u32,
    pub llama_config_bytes: u32,
    pub llama_model_bytes: u32,
    pub kv_cache_bytes: u32,
    pub universal_attn_bytes: u32,
    pub linear_attn_bytes: u32,
    pub universal_moe_bytes: u32,
    pub sparse_attn_bytes: u32,
    pub engram_block_bytes: u32,
    pub hnet_block_bytes: u32,
    pub noise_flow_scheduler_bytes: u32,
    pub discrete_diffusion_bytes: u32,
    pub spikformer_block_bytes: u32,
    pub graph_batch_bytes: u32,
    pub action_dynamics_bytes: u32,
}
const _: () = assert!(core::mem::size_of::<SynopNnCatalog>() == 64);

// ============================================================================
// Opaque 8-Byte C Handle Types
// ============================================================================

macro_rules! define_nn_handle {
    ($handle:ident, $inner:ty, $free_fn:ident) => {
        pub struct $handle {
            inner: $inner,
        }

        impl $handle {
            #[inline]
            fn into_raw(inner: $inner) -> *mut Self {
                Box::into_raw(Box::new(Self { inner }))
            }
        }

        #[no_mangle]
        pub extern "C" fn $free_fn(handle: *mut $handle) {
            if let Some(nn) = NonNull::new(handle) {
                // SAFETY: `nn` was allocated by `Box::into_raw` in `$handle::into_raw` and is freed at most once.
                unsafe {
                    drop(Box::from_raw(nn.as_ptr()));
                }
            }
        }
    };
}

define_nn_handle!(SynopNnLinearHandle, Linear, synop_nn_linear_free);
define_nn_handle!(SynopNnEmbeddingHandle, Embedding, synop_nn_embedding_free);
define_nn_handle!(SynopNnRmsNormHandle, RmsNorm, synop_nn_rmsnorm_free);
define_nn_handle!(SynopNnUnaryModuleHandle, Box<dyn UnaryModule>, synop_nn_unary_free);
define_nn_handle!(SynopNnSequentialHandle, Sequential, synop_nn_sequential_free);
define_nn_handle!(
    SynopNnRunningNormStatsHandle,
    RunningNormStats,
    synop_nn_running_norm_stats_free
);
define_nn_handle!(
    SynopNnPortFusionHandle,
    PortCrossFusionBlock,
    synop_nn_port_fusion_free
);
define_nn_handle!(
    SynopNnRaonProjectorHandle,
    RaonHelmertRadialProjector,
    synop_nn_raon_projector_free
);
define_nn_handle!(
    SynopNnSinkhornProjectorHandle,
    SinkhornKnoppProjector,
    synop_nn_sinkhorn_projector_free
);

enum ResidualConnInner {
    Standard(StandardResidual),
    Hyper(HyperConnection),
    Gated(GatedResidualConnection),
    Manifold(ManifoldHyperConnection),
}
define_nn_handle!(
    SynopNnResidualConnHandle,
    ResidualConnInner,
    synop_nn_residual_free
);
define_nn_handle!(
    SynopNnAttnResidualHandle,
    AttentionResidualConnection,
    synop_nn_attn_residual_free
);
define_nn_handle!(SynopNnMhaHandle, MultiHeadAttention, synop_nn_mha_free);
define_nn_handle!(
    SynopNnUniversalAttnHandle,
    UniversalAttention,
    synop_nn_universal_attn_free
);
define_nn_handle!(
    SynopNnSparseAttnHandle,
    SparseAttentionBlock,
    synop_nn_sparse_attn_free
);
define_nn_handle!(
    SynopNnKvCompressorHandle,
    Box<dyn KvSequenceCompressor>,
    synop_nn_kv_compressor_free
);
define_nn_handle!(
    SynopNnLinearAttnHandle,
    LinearAttention,
    synop_nn_linear_attn_free
);
define_nn_handle!(
    SynopNnHybridBlockHandle,
    HybridSequenceBlock,
    synop_nn_hybrid_block_free
);
define_nn_handle!(
    SynopNnLoopedBlockHandle,
    LoopedTransformerBlock,
    synop_nn_looped_block_free
);
define_nn_handle!(
    SynopNnUniversalMoeHandle,
    UniversalMoeBlock,
    synop_nn_universal_moe_free
);
define_nn_handle!(
    SynopNnMoeRouterHandle,
    UniversalMoeRouter,
    synop_nn_moe_router_free
);
define_nn_handle!(SynopNnMoeLayerHandle, MoeLayer, synop_nn_moe_layer_free);
define_nn_handle!(
    SynopNnAuxBiasHandle,
    AuxLossFreeBiasState,
    synop_nn_aux_bias_free
);
define_nn_handle!(
    SynopNnLatentProjectorHandle,
    LatentBottleneckProjector,
    synop_nn_latent_projector_free
);
define_nn_handle!(
    SynopNnSwiGluExpertHandle,
    SwiGluExpert,
    synop_nn_swiglu_expert_free
);
define_nn_handle!(
    SynopNnSharedExpertHandle,
    SharedExpertBranch,
    synop_nn_shared_expert_free
);
define_nn_handle!(SynopNnKvCacheHandle, KvCache, synop_nn_kv_cache_free);
define_nn_handle!(
    SynopNnLlamaBlockHandle,
    LlamaBlock,
    synop_nn_llama_block_free
);
define_nn_handle!(SynopNnLlamaHandle, LlamaForCausalLM, synop_nn_llama_free);
define_nn_handle!(
    SynopNnQuantizedLinearQ40Handle,
    QuantizedLinearQ4_0,
    synop_nn_quantized_linear_q4_0_free
);
define_nn_handle!(
    SynopNnQuantizedLlamaHandle,
    QuantizedLlamaForCausalLM,
    synop_nn_quantized_llama_free
);
define_nn_handle!(
    SynopNnEngramHandle,
    EngramMemoryBlock,
    synop_nn_engram_free
);
define_nn_handle!(
    SynopNnTokenCanonHandle,
    LutTokenCanonicalizer,
    synop_nn_token_canon_free
);
define_nn_handle!(
    SynopNnNgramHasherHandle,
    MultiHeadNgramHasher,
    synop_nn_ngram_hasher_free
);
define_nn_handle!(SynopNnHNetHandle, HNetBlock, synop_nn_hnet_free);
define_nn_handle!(
    SynopNnHNetRaggedHandle,
    HNetRaggedBackbone,
    synop_nn_hnet_ragged_free
);
define_nn_handle!(
    SynopNnDynamicChunkRouterHandle,
    DynamicChunkRouter,
    synop_nn_chunk_router_free
);
define_nn_handle!(SynopNnFno2dHandle, Fno2dBlock, synop_nn_fno2d_free);
define_nn_handle!(
    SynopNnSpectralConv2dHandle,
    SpectralConv2d,
    synop_nn_spectral_conv2d_free
);
define_nn_handle!(
    SynopNnTttLinearHandle,
    TttLinearBlock,
    synop_nn_ttt_linear_free
);
define_nn_handle!(
    SynopNnEquivariantTpHandle,
    EquivariantTpLayer,
    synop_nn_equivariant_tp_free
);
define_nn_handle!(
    SynopNnVoxelRulebookHandle,
    VoxelRulebook,
    synop_nn_voxel_rulebook_free
);
define_nn_handle!(
    SynopNnSparseConv3dHandle,
    SubmanifoldSparseConv3d,
    synop_nn_sparse_conv3d_free
);
define_nn_handle!(SynopNnGruCellHandle, GruCell, synop_nn_gru_cell_free);
define_nn_handle!(SynopNnLstmCellHandle, LstmCell, synop_nn_lstm_cell_free);
define_nn_handle!(
    SynopNnNoiseFlowHandle,
    NoiseFlowScheduler,
    synop_nn_noise_flow_free
);
define_nn_handle!(
    SynopNnDiTBlockHandle,
    ConditionedDiTBlock,
    synop_nn_dit_block_free
);
define_nn_handle!(
    SynopNnSwinWindowAttnHandle,
    SwinWindowAttention,
    synop_nn_swin_window_attn_free
);
define_nn_handle!(
    SynopNnAxialAttnHandle,
    AxialAttention,
    synop_nn_axial_attn_free
);
define_nn_handle!(
    SynopNnMMDiTBlockHandle,
    MMDiTBlock,
    synop_nn_mmdit_block_free
);
define_nn_handle!(
    SynopNnAudioVisualSyncHandle,
    AudioVisualSyncBlock,
    synop_nn_audiovisual_sync_free
);
define_nn_handle!(
    SynopNnCausalConv3dHandle,
    CausalConv3d,
    synop_nn_causal_conv3d_free
);
define_nn_handle!(
    SynopNnConvTranspose1dHandle,
    ConvTranspose1d,
    synop_nn_conv_transpose1d_free
);
define_nn_handle!(
    SynopNnSnakeActivationHandle,
    SnakeActivation,
    synop_nn_snake_activation_free
);
define_nn_handle!(
    SynopNnTriangleAttnHandle,
    TriangleAttention,
    synop_nn_triangle_attn_free
);
define_nn_handle!(
    SynopNnTriangleMultHandle,
    TriangleMultiplicativeUpdate,
    synop_nn_triangle_mult_free
);
define_nn_handle!(
    SynopNnIpaHandle,
    InvariantPointAttention,
    synop_nn_ipa_free
);
define_nn_handle!(
    SynopNnDiscreteDiffusionHandle,
    DiscreteDiffusionScheduler,
    synop_nn_discrete_diffusion_free
);

enum DrafterInner {
    Mtp(MtpModuleChain),
    DFlash(DFlashBlockDiffusionDrafter),
    DSpark(DSparkConfidenceDrafter),
}
define_nn_handle!(SynopNnDrafterHandle, DrafterInner, synop_nn_drafter_free);
define_nn_handle!(
    SynopNnMtpDepthHeadHandle,
    MtpDepthHead,
    synop_nn_mtp_depth_head_free
);
define_nn_handle!(
    SynopNnVerifySchedulerHandle,
    HardwareAwareConfidenceScheduler,
    synop_nn_verify_scheduler_free
);
define_nn_handle!(
    SynopNnGraphBatchHandle,
    GraphBatch,
    synop_nn_graph_batch_free
);
define_nn_handle!(SynopNnGcnConvHandle, GcnConv, synop_nn_gcn_conv_free);

enum GraphLayerInner {
    GatV2(GatV2Conv),
    GraphSage(GraphSageConv),
    Gin(GinConv),
    MpnnEdge(MpnnEdgeConv),
    RGcn(RGcnConv),
    GlobalPool(GlobalGraphPool),
    GpsBlock(GraphTransformerGpsBlock),
}
define_nn_handle!(
    SynopNnGraphLayerHandle,
    GraphLayerInner,
    synop_nn_graph_layer_free
);
define_nn_handle!(SynopNnLifHandle, LifNeuron, synop_nn_lif_free);
define_nn_handle!(SynopNnPlifHandle, PlifNeuron, synop_nn_plif_free);
define_nn_handle!(SynopNnAlifHandle, AlifNeuron, synop_nn_alif_free);
define_nn_handle!(SynopNnAelifHandle, AelifNeuron, synop_nn_aelif_free);
define_nn_handle!(
    SynopNnAelifBlockHandle,
    AelifSpikingBlock,
    synop_nn_aelif_block_free
);
define_nn_handle!(
    SynopNnIzhikevichHandle,
    IzhikevichNeuron,
    synop_nn_izhikevich_free
);
define_nn_handle!(
    SynopNnSpikformerHandle,
    SpikformerBlock,
    synop_nn_spikformer_free
);
define_nn_handle!(
    SynopNnBitPackedLinearHandle,
    BitPackedSpikeLinear,
    synop_nn_bitpacked_linear_free
);
define_nn_handle!(
    SynopNnEpropLinearHandle,
    EpropLinear,
    synop_nn_eprop_linear_free
);
define_nn_handle!(
    SynopNnStdpSynapseHandle,
    StdpSynapse,
    synop_nn_stdp_synapse_free
);
define_nn_handle!(
    SynopNnActionDynamicsHandle,
    ActionConditionedDynamics,
    synop_nn_action_dynamics_free
);
define_nn_handle!(
    SynopNnActionHeadHandle,
    ContinuousActionHead,
    synop_nn_action_head_free
);
define_nn_handle!(
    SynopNnTensorDatasetHandle,
    Arc<TensorDataset>,
    synop_nn_tensor_dataset_free
);
define_nn_handle!(
    SynopNnDataLoaderHandle,
    DataLoader,
    synop_nn_data_loader_free
);

// ============================================================================
// 1. Core Layers: Linear, Embedding, RmsNorm, UnaryModule & Sequential
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_linear_new(
    in_features: usize,
    out_features: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = if bias {
            Linear::new_with_bias(&ctx, in_features, out_features, &mut rng)
        } else {
            Linear::new(&ctx, in_features, out_features, &mut rng)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopNnLinearHandle::into_raw(lin);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_dims(
    handle: *const SynopNnLinearHandle,
    out_in_features: *mut usize,
    out_out_features: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(oi) = NonNull::new(out_in_features) {
            // SAFETY: `oi` is non-null and writable.
            unsafe {
                *oi.as_ptr() = h.inner.in_features;
            }
        }
        if let Some(oo) = NonNull::new(out_out_features) {
            // SAFETY: `oo` is non-null and writable.
            unsafe {
                *oo.as_ptr() = h.inner.out_features;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_weight(
    handle: *const SynopNnLinearHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.weight.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_bias(
    handle: *const SynopNnLinearHandle,
    out_tensor: *mut *mut SynopTensorHandle,
    out_has_bias: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let has = h.inner.bias.is_some();
        if let Some(hb) = NonNull::new(out_has_bias) {
            // SAFETY: `hb` is non-null and writable.
            unsafe {
                *hb.as_ptr() = has;
            }
        }
        if let Some(slot) = NonNull::new(out_tensor) {
            let ptr = match &h.inner.bias {
                Some(b) => SynopTensorHandle::into_raw(b.clone()),
                None => core::ptr::null_mut(),
            };
            // SAFETY: `slot` is non-null and writable.
            unsafe {
                *slot.as_ptr() = ptr;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_set_weight(
    handle: *mut SynopNnLinearHandle,
    weight: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let w = require_non_null(weight, "weight")?;
        h.inner.weight = w.as_dense().clone();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_set_bias(
    handle: *mut SynopNnLinearHandle,
    bias: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.bias = optional_tensor(bias).cloned();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_forward(
    handle: *const SynopNnLinearHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_quantize_block(
    handle: *const SynopNnLinearHandle,
    scheme_cstr: *const c_char,
    out_handle: *mut *mut SynopNnLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let scheme_str = require_cstr(scheme_cstr, "scheme_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let scheme = parse_quant_scheme(scheme_str)?;
        let ctx = cpu_ctx()?;
        let q = h
            .inner
            .quantize_block(&ctx, scheme)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnLinearHandle::into_raw(q);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_embedding_new(
    vocab_size: usize,
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnEmbeddingHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let emb = Embedding::new(&ctx, vocab_size, d_model, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnEmbeddingHandle::into_raw(emb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_embedding_weight(
    handle: *const SynopNnEmbeddingHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.weight.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_embedding_forward(
    handle: *const SynopNnEmbeddingHandle,
    token_ids: *const u32,
    len: usize,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ids = require_slice(token_ids, len, "token_ids")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[len as i64], ids)
            .map_err(map_compute_err)?;
        let y = h.inner.forward_infer(&ctx, &id_t).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_new(
    d_model: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnRmsNormHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let rn = RmsNorm::new(&ctx, d_model, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnRmsNormHandle::into_raw(rn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_weight(
    handle: *const SynopNnRmsNormHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.weight.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_eps(
    handle: *const SynopNnRmsNormHandle,
    out_eps: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_eps, "out_eps")?;
        *out = h.inner.eps;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_forward(
    handle: *const SynopNnRmsNormHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

// --- Dyn-compatible `UnaryModule` factories + `Sequential` ---

#[no_mangle]
pub extern "C" fn synop_nn_unary_forward(
    handle: *const SynopNnUnaryModuleHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_param_count(
    handle: *const SynopNnUnaryModuleHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.param_refs().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_linear(
    in_features: usize,
    out_features: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = if bias {
            Linear::new_with_bias(&ctx, in_features, out_features, &mut rng)
        } else {
            Linear::new(&ctx, in_features, out_features, &mut rng)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(lin));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_rmsnorm(
    d_model: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let rn = RmsNorm::new(&ctx, d_model, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(rn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_layernorm(
    normalized_shape: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ln = LayerNorm::new(&ctx, normalized_shape, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(ln));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_groupnorm(
    num_groups: usize,
    num_channels: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let gn =
            GroupNorm::new(&ctx, num_groups, num_channels, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(gn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_batchnorm1d(
    num_features: usize,
    momentum: f32,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let bn = BatchNorm1d::new(&ctx, num_features, momentum, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(bn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_batchnorm2d(
    num_features: usize,
    momentum: f32,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let bn = BatchNorm2d::new(&ctx, num_features, momentum, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(bn));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_instancenorm2d(
    num_features: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let inst = InstanceNorm2d::new(&ctx, num_features, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(inst));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = Conv1d::new(
            &ctx,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv2d(
    in_channels: usize,
    out_channels: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    d_h: usize,
    d_w: usize,
    groups: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = Conv2d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_h, k_w],
            [s_h, s_w],
            [p_h, p_w],
            [d_h, d_w],
            groups,
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv3d(
    in_channels: usize,
    out_channels: usize,
    k_d: usize,
    k_h: usize,
    k_w: usize,
    s_d: usize,
    s_h: usize,
    s_w: usize,
    p_d: usize,
    p_h: usize,
    p_w: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = Conv3d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_d, k_h, k_w],
            [s_d, s_h, s_w],
            [p_d, p_h, p_w],
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_conv_transpose2d(
    in_channels: usize,
    out_channels: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let c = ConvTranspose2d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_h, k_w],
            [s_h, s_w],
            [p_h, p_w],
            bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_max_pool2d(
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnUnaryModuleHandle::into_raw(Box::new(MaxPool2d::new([k_h, k_w], [s_h, s_w], [p_h, p_w])));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_avg_pool2d(
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnUnaryModuleHandle::into_raw(Box::new(AvgPool2d::new([k_h, k_w], [s_h, s_w], [p_h, p_w])));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_adaptive_avg_pool2d(
    out_h: usize,
    out_w: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(AdaptiveAvgPool2d::new([out_h, out_w])));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_upsample2d(
    out_h: usize,
    out_w: usize,
    mode_tag: u32,
    align_corners: bool,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mode = match mode_tag {
            0 => InterpolateMode::Nearest,
            1 => InterpolateMode::Bilinear,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Upsample2d mode tag {mode_tag}"),
                ))
            }
        };
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Upsample2d::new(
            [out_h, out_w],
            mode,
            align_corners,
        )));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_pixel_shuffle(
    upscale_factor: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(PixelShuffle::new(upscale_factor)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_pixel_unshuffle(
    downscale_factor: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnUnaryModuleHandle::into_raw(Box::new(PixelUnshuffle::new(downscale_factor)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_pad2d(
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
    mode_tag: u32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p = [left, right, top, bottom];
        let pad = match mode_tag {
            0 => Pad2d::zero(p),
            1 => Pad2d::reflection(p),
            2 => Pad2d::replication(p),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Pad2d mode tag {mode_tag}"),
                ))
            }
        };
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(pad));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_dropout(
    p: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Dropout::new(p)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_dropout2d(
    p: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Dropout2d::new(p)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_drop_path(
    drop_prob: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(DropPath::new(drop_prob)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_prelu(
    num_parameters: usize,
    init: f32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let pr = PReLU::new(&ctx, num_parameters, init).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(pr));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_flatten(
    start_dim: usize,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(Flatten::new(start_dim)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_activation(
    act_tag: u32,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let act = match act_tag {
            0 => Activation::relu(),
            1 => Activation::gelu(),
            2 => Activation::silu(),
            3 => Activation::sigmoid(),
            4 => Activation::tanh(),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Activation tag {act_tag}"),
                ))
            }
        };
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(act));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_residual_block(
    dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Linear::new(&ctx, dim, dim, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(ResidualBlock::new(lin)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_ssm_block(
    d_model: usize,
    d_state: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let ssm = SsmBlock::new(&ctx, d_model, d_state, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(ssm));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_unary_deform_conv2d(
    in_channels: usize,
    out_channels: usize,
    k_h: usize,
    k_w: usize,
    s_h: usize,
    s_w: usize,
    p_h: usize,
    p_w: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let dc = DeformConv2d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_h, k_w],
            [s_h, s_w],
            [p_h, p_w],
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(dc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_spectral_conv1d(
    in_channels: usize,
    out_channels: usize,
    modes: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let sc = SpectralConv1d::new(&ctx, in_channels, out_channels, modes, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnUnaryModuleHandle::into_raw(Box::new(sc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_new(
    out_handle: *mut *mut SynopNnSequentialHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnSequentialHandle::into_raw(Sequential::new(Vec::new()));
        Ok(())
    })
}

/// Transfers ownership of `*layer_inout` into `seq` and zeroes `*layer_inout` to prevent double-free.
#[no_mangle]
pub extern "C" fn synop_nn_sequential_push(
    seq: *mut SynopNnSequentialHandle,
    layer_inout: *mut *mut SynopNnUnaryModuleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null_mut(seq, "seq")?;
        let slot = require_non_null_mut(layer_inout, "layer_inout")?;
        let nn = NonNull::new(*slot)
            .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, "null layer handle".to_string()))?;
        *slot = core::ptr::null_mut();
        // SAFETY: `nn` was created by `SynopNnUnaryModuleHandle::into_raw` and caller transferred ownership.
        let boxed = unsafe { Box::from_raw(nn.as_ptr()) };
        s.inner.layers.push(boxed.inner);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_len(
    seq: *const SynopNnSequentialHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(seq, "seq")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = s.inner.layers.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_param_count(
    seq: *const SynopNnSequentialHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(seq, "seq")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = s.inner.param_refs().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sequential_forward(
    seq: *const SynopNnSequentialHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(seq, "seq")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = s
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_running_norm_stats_new(
    num_features: usize,
    out_handle: *mut *mut SynopNnRunningNormStatsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let stats = RunningNormStats::new(&ctx, num_features).map_err(map_compute_err)?;
        *out_slot = SynopNnRunningNormStatsHandle::into_raw(stats);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_running_norm_stats_tensors(
    handle: *const SynopNnRunningNormStatsHandle,
    out_mean: *mut *mut SynopTensorHandle,
    out_var: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_optional_tensor(out_mean, h.inner.running_mean.clone());
        write_optional_tensor(out_var, h.inner.running_var.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_port_fusion_new(
    d_hidden: usize,
    d_cond: usize,
    d_out: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnPortFusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let h_proj = Linear::new(&ctx, d_hidden, d_out, &mut rng).map_err(map_compute_err)?;
        let c_proj = Linear::new(&ctx, d_cond, d_out, &mut rng).map_err(map_compute_err)?;
        let o_proj = Linear::new(&ctx, d_out, d_out, &mut rng).map_err(map_compute_err)?;
        let blk = PortCrossFusionBlock::new(
            h_proj,
            c_proj,
            o_proj,
            TensorPacket::PORT_HIDDEN,
            TensorPacket::PORT_COND,
            TensorPacket::PORT_OUTPUT,
        );
        *out_slot = SynopNnPortFusionHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_port_fusion_forward(
    handle: *const SynopNnPortFusionHandle,
    hidden: *const SynopTensorHandle,
    cond: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let hc = require_non_null(cond, "cond")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hh.as_dense().clone());
        pkt.insert(TensorPacket::PORT_COND, hc.as_dense().clone());
        let out = h.inner.forward_ports(&ctx, &pkt).map_err(map_compute_err)?;
        let y = out.get(TensorPacket::PORT_OUTPUT).ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "PortCrossFusionBlock missing output port".to_string(),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(y.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unary_port_adapter_apply(
    in_features: usize,
    out_features: usize,
    seed: u64,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Arc::new(
            Linear::new(&ctx, in_features, out_features, &mut rng).map_err(map_compute_err)?,
        );
        let adapter = UnaryPortAdapter::new(lin);
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_INPUT, hx.as_dense().clone());
        let out = adapter.forward_ports(&ctx, &pkt).map_err(map_compute_err)?;
        let y = out.get(TensorPacket::PORT_OUTPUT).ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "UnaryPortAdapter missing output port".to_string(),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(y.clone());
        Ok(())
    })
}

// ============================================================================
// 2. Residual Highways & Birkhoff Polytope (Raon-Helmert / Sinkhorn / mHC / AttnRes)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_build_helmert_basis(
    n: usize,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let q = rust_build_helmert_basis(n).map_err(map_compute_err)?;
        write_slice_out(&q, out_buf, cap, out_len, "out_buf")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_join_param_path(
    prefix_cstr: *const c_char,
    name_cstr: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let prefix = require_cstr(prefix_cstr, "prefix_cstr")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let joined = rust_join_param_path(prefix, name);
        write_cstr_buf(&joined, out_buf, buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_raon_projector_new(
    num_branches: usize,
    eta: f32,
    out_handle: *mut *mut SynopNnRaonProjectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p = RaonHelmertRadialProjector::new(num_branches, eta).map_err(map_compute_err)?;
        *out_slot = SynopNnRaonProjectorHandle::into_raw(p);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_raon_projector_param_len(
    handle: *const SynopNnRaonProjectorHandle,
    out_param_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_param_len, "out_param_len")?;
        *out = h.inner.param_len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_raon_projector_project(
    handle: *const SynopNnRaonProjectorHandle,
    z_params: *const f32,
    z_len: usize,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let z = require_slice(z_params, z_len, "z_params")?;
        let mat = h.inner.project(z).map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_raon_projector_project_detailed(
    handle: *const SynopNnRaonProjectorHandle,
    z_params: *const f32,
    z_len: usize,
    eta_override: f32,
    has_eta_override: bool,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
    out_metrics: *mut SynopNnRaonProjectionMetrics,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let z = require_slice(z_params, z_len, "z_params")?;
        let eta_opt = if has_eta_override {
            Some(eta_override)
        } else {
            None
        };
        let (mat, _phi, _e, rho, gamma) = h
            .inner
            .project_detailed(z, eta_opt)
            .map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")?;
        if let Some(om) = NonNull::new(out_metrics) {
            // SAFETY: `om` is non-null and writable.
            unsafe {
                *om.as_ptr() = SynopNnRaonProjectionMetrics {
                    rho: rho as f64,
                    gamma: gamma as f64,
                };
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sinkhorn_projector_new(
    num_branches: usize,
    iters: usize,
    out_handle: *mut *mut SynopNnSinkhornProjectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p = SinkhornKnoppProjector::new(num_branches, iters).map_err(map_compute_err)?;
        *out_slot = SynopNnSinkhornProjectorHandle::into_raw(p);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sinkhorn_projector_project(
    handle: *const SynopNnSinkhornProjectorHandle,
    params: *const f32,
    len: usize,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let p = require_slice(params, len, "params")?;
        let mat = h.inner.project(p).map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_standard_new(
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopNnResidualConnHandle::into_raw(ResidualConnInner::Standard(StandardResidual));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_hyper_new(
    num_branches: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let hc = HyperConnection::new(num_branches, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Hyper(hc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_gated_new(
    d_model: usize,
    num_branches: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let gr = GatedResidualConnection::new(&ctx, d_model, num_branches, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Gated(gr));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_mhc_raon_new(
    num_branches: usize,
    eta: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mhc = ManifoldHyperConnection::new_raon_helmert(num_branches, eta, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Manifold(mhc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_mhc_sinkhorn_new(
    num_branches: usize,
    iters: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnResidualConnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mhc = ManifoldHyperConnection::new_sinkhorn(num_branches, iters, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnResidualConnHandle::into_raw(ResidualConnInner::Manifold(mhc));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_name(
    handle: *const SynopNnResidualConnHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = match &h.inner {
            ResidualConnInner::Standard(c) => c.connection_name(),
            ResidualConnInner::Hyper(c) => c.connection_name(),
            ResidualConnInner::Gated(c) => c.connection_name(),
            ResidualConnInner::Manifold(c) => c.connection_name(),
        };
        write_cstr_buf(name, out_buf, buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_num_branches(
    handle: *const SynopNnResidualConnHandle,
    out_num_branches: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_branches, "out_num_branches")?;
        *out = match &h.inner {
            ResidualConnInner::Standard(c) => c.num_branches(),
            ResidualConnInner::Hyper(c) => c.num_branches(),
            ResidualConnInner::Gated(c) => c.num_branches(),
            ResidualConnInner::Manifold(c) => c.num_branches(),
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_apply_step(
    handle: *const SynopNnResidualConnHandle,
    x: *const SynopTensorHandle,
    sublayer_out: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hs = require_non_null(sublayer_out, "sublayer_out")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = match &h.inner {
            ResidualConnInner::Standard(c) => {
                let st = ResidualStreamState::single(hx.as_dense().clone());
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
            ResidualConnInner::Hyper(c) => {
                let st = ResidualStreamState::init_multi_branch(
                    &ctx,
                    hx.as_dense(),
                    c.num_branches(),
                )
                .map_err(map_compute_err)?;
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
            ResidualConnInner::Gated(c) => {
                let st = ResidualStreamState::init_multi_branch(
                    &ctx,
                    hx.as_dense(),
                    c.num_branches(),
                )
                .map_err(map_compute_err)?;
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
            ResidualConnInner::Manifold(c) => {
                let st = ResidualStreamState::init_multi_branch(
                    &ctx,
                    hx.as_dense(),
                    c.num_branches(),
                )
                .map_err(map_compute_err)?;
                let merged = c
                    .merge_sublayer_output(&ctx, &st, hs.as_dense())
                    .map_err(map_compute_err)?;
                c.collapse_to_single(&ctx, &merged)
                    .map_err(map_compute_err)?
            }
        };
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_residual_mhc_mixing_matrix(
    handle: *const SynopNnResidualConnHandle,
    out_matrix: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mhc = match &h.inner {
            ResidualConnInner::Manifold(m) => m,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "mixing_matrix is only supported on ManifoldHyperConnection handles"
                        .to_string(),
                ))
            }
        };
        let mat = mhc.mixing_matrix().map_err(map_compute_err)?;
        write_slice_out(&mat, out_matrix, cap, out_len, "out_matrix")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_attn_residual_full_new(
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnAttnResidualHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnAttnResidualHandle::into_raw(
            AttentionResidualConnection::full_attn_res(d_model, seed),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_attn_residual_block_new(
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnAttnResidualHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnAttnResidualHandle::into_raw(
            AttentionResidualConnection::block_attn_res(d_model, seed),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_attn_residual_attend(
    handle: *const SynopNnAttnResidualHandle,
    candidates: *const *const SynopTensorHandle,
    count: usize,
    out_y: *mut *mut SynopTensorHandle,
    out_weights: *mut f32,
    weights_cap: usize,
    out_weights_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ptrs = require_slice(candidates, count, "candidates")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut refs: Vec<&DenseTensor> = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null candidate handle at index {i}"),
                )
            })?;
            // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle` for this call.
            refs.push(unsafe { nn.as_ref().as_dense() });
        }
        let (y, weights) = h
            .inner
            .attend_over_depth(&ctx, &refs)
            .map_err(map_compute_err)?;
        if !out_weights.is_null() || !out_weights_len.is_null() {
            write_slice_out(
                &weights,
                out_weights,
                weights_cap,
                out_weights_len,
                "out_weights",
            )?;
        }
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

// ============================================================================
// 3. Frontier Attention, Sparse Attention, KV Compressors, Linear/Hybrid/Looped
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_mha_new(
    d_model: usize,
    n_heads: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMhaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let mha = MultiHeadAttention::new(&ctx, d_model, n_heads, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnMhaHandle::into_raw(mha);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mha_forward(
    handle: *const SynopNnMhaHandle,
    q_in: *const SynopTensorHandle,
    kv_in: *const SynopTensorHandle,
    is_causal: bool,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hq = require_non_null(q_in, "q_in")?;
        let hkv = require_non_null(kv_in, "kv_in")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hq.as_dense(), hkv.as_dense(), is_causal)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_attn_causal_gqa(
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    rope_theta: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::causal_gqa(d_model, n_heads, n_kv_heads, rope_theta);
        let ua = UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalAttnHandle::into_raw(ua);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_attn_bidirectional(
    d_model: usize,
    n_heads: usize,
    qk_norm: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::bidirectional(d_model, n_heads, qk_norm);
        let ua = UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalAttnHandle::into_raw(ua);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_universal_attn_causal_mla(
    d_model: usize,
    n_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let ua = UniversalAttention::new_mla(
            &ctx,
            d_model,
            n_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_head_dim,
            v_head_dim,
            AttentionMaskMode::Causal,
            PositionEncodingKind::Rope {
                theta: 10000.0,
                pos_offset: 0,
            },
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalAttnHandle::into_raw(ua);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_attn_forward(
    handle: *const SynopNnUniversalAttnHandle,
    hidden: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(hidden, "hidden")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_attention_with_overlay(
                &ctx,
                hx.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_sparse_attn_gated_mla(
    d_model: usize,
    num_q_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    block_tokens: usize,
    top_k_blocks: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSparseAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let cfg = SparseAttentionConfig::gated_mla(
            d_model,
            num_q_heads,
            head_dim,
            rotary_dim,
            block_tokens,
            top_k_blocks,
        );
        let blk = SparseAttentionBlock::new(&ctx, cfg, None, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnSparseAttnHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sparse_attn_forward(
    handle: *const SynopNnSparseAttnHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = sparse_attn_forward(&ctx, &h.inner, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_avg_pool(
    window: usize,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = AvgPoolCompressor::new(window).map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_softmax_pool(
    window: usize,
    d_idx: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let c = SoftmaxPoolCompressor::new(&ctx, window, d_idx, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_fps_kmeans(
    block_tokens: usize,
    centroids_per_block: usize,
    iters: usize,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = FpsL2KMeansCompressor::new(block_tokens, centroids_per_block, iters)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_heavy(
    window: usize,
    residual_blend: f32,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = HeavyKvCompressor::new(window, residual_blend).map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_identity(
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(IdentityCompressor));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_ratio(
    handle: *const SynopNnKvCompressorHandle,
    out_ratio: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ratio, "out_ratio")?;
        *out = h.inner.compression_ratio();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_compress_keys(
    handle: *const SynopNnKvCompressorHandle,
    keys: *const SynopTensorHandle,
    out_compressed: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hk = require_non_null(keys, "keys")?;
        let out_slot = require_non_null_mut(out_compressed, "out_compressed")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .compress_keys(&ctx, hk.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_attn_new(
    variant_cstr: *const c_char,
    d_model: usize,
    n_heads: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnLinearAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let v_str = require_cstr(variant_cstr, "variant_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let var = parse_linear_attn_variant(v_str)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = LinearAttentionConfig::for_variant(var, d_model, n_heads);
        let la = LinearAttention::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLinearAttnHandle::into_raw(la);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_attn_forward(
    handle: *const SynopNnLinearAttnHandle,
    hidden: *const SynopTensorHandle,
    init_state: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_state: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(hidden, "hidden")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, st) = h
            .inner
            .forward_linear_attn_with_state(
                &ctx,
                hx.as_dense(),
                optional_tensor(init_state),
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_state, st);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hybrid_block_new(
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    variant_cstr: *const c_char,
    norm_eps: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnHybridBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let v_str = require_cstr(variant_cstr, "variant_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let var = parse_linear_attn_variant(v_str)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = LinearAttentionConfig::for_variant(var, d_model, n_heads);
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(LinearAttention::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?);
        let blk = HybridSequenceBlock::new(&ctx, mixer, d_ff, norm_eps, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnHybridBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hybrid_block_mixer_kind(
    handle: *const SynopNnHybridBlockHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let kind: SequenceMixerKind = h.inner.mixer_kind();
        let text = format!("{kind:?}");
        write_cstr_buf(&text, out_buf, buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hybrid_block_forward(
    handle: *const SynopNnHybridBlockHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hx.as_dense().clone());
        let out_pkt = h.inner.forward_ports(&ctx, &pkt).map_err(map_compute_err)?;
        let y = out_pkt.get(TensorPacket::PORT_OUTPUT).ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "HybridSequenceBlock missing output port".to_string(),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(y.clone());
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_looped_block_new(
    d_model: usize,
    d_ff: usize,
    num_heads: usize,
    min_loops: usize,
    max_loops: usize,
    halting_threshold: f32,
    has_halting: bool,
    injection_mode_tag: u32,
    seed: u64,
    out_handle: *mut *mut SynopNnLoopedBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inj = match injection_mode_tag {
            0 => InputInjectionMode::None,
            1 => InputInjectionMode::Additive,
            2 => InputInjectionMode::Gated,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown InputInjectionMode tag {injection_mode_tag}"),
                ))
            }
        };
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let min_l = min_loops.max(1);
        let max_l = max_loops.max(min_l);
        let cfg = LoopedTransformerConfig {
            d_model,
            d_ff,
            min_loops: min_l,
            max_loops: max_l,
            input_injection: inj,
            use_step_embedding: true,
            halting_threshold: if has_halting {
                Some(halting_threshold)
            } else {
                None
            },
            norm_eps: 1e-5,
        };
        let attn_cfg = UniversalAttentionConfig::causal_gqa(d_model, num_heads, num_heads, 10000.0);
        let mixer: Arc<dyn SequenceMixer> = Arc::new(
            UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).map_err(map_compute_err)?,
        );
        let blk =
            LoopedTransformerBlock::new(&ctx, cfg, vec![mixer], &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLoopedBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_looped_block_forward(
    handle: *const SynopNnLoopedBlockHandle,
    x: *const SynopTensorHandle,
    override_max_loops: usize,
    out_y: *mut *mut SynopTensorHandle,
    out_loops_executed: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hx.as_dense().clone());
        let ov = if override_max_loops == 0 {
            None
        } else {
            Some(override_max_loops)
        };
        let (y, loops) = h
            .inner
            .forward_looped_with_overlay(&ctx, &pkt, ov, "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        if let Some(ol) = NonNull::new(out_loops_executed) {
            // SAFETY: `ol` is non-null and writable.
            unsafe {
                *ol.as_ptr() = loops;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_universal_moe_new(
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    d_ffn_routed: usize,
    num_shared_experts: usize,
    d_ffn_shared: usize,
    latent_dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalMoeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let cfg = UniversalMoeConfig {
            d_model,
            latent_dim: if latent_dim == 0 {
                None
            } else {
                Some(latent_dim)
            },
            use_latent_norm: latent_dim > 0,
            num_routed_experts,
            top_k,
            d_ffn_routed,
            num_shared_experts,
            d_ffn_shared: if d_ffn_shared == 0 {
                d_ffn_routed
            } else {
                d_ffn_shared
            },
            gated_shared_expert: false,
            affinity: AffinityKind::Softmax,
            selection: RoutingSelection::StandardTopK,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            bias_update_gamma: 0.001,
            balance_policy: MoeBalancePolicy::default(),
            dispatch_policy: MoeDispatchPolicy::Dropless,
        };
        let blk = UniversalMoeBlock::new(&ctx, cfg, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalMoeHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_moe_forward(
    handle: *const SynopNnUniversalMoeHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_telemetry: *mut SynopNnMoeTelemetry,
    out_expert_loads: *mut u32,
    loads_cap: usize,
    out_loads_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, tel) = h
            .inner
            .forward_moe(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        if let Some(ot) = NonNull::new(out_telemetry) {
            // SAFETY: `ot` is non-null and writable.
            unsafe {
                *ot.as_ptr() = SynopNnMoeTelemetry {
                    total_balance_loss: tel.total_balance_loss as f64,
                    load_cv: tel.load_cv as f64,
                    num_tokens: hx.as_dense().dims()[0] as u32,
                    top_k: h.inner.router.top_k as u32,
                    total_routed_assignments: tel.total_routed_assignments as u32,
                    dropped_assignments: tel.dropped_assignments as u32,
                };
            }
        }
        if !out_expert_loads.is_null() || !out_loads_len.is_null() {
            let loads_u32: Vec<u32> = tel.expert_loads.iter().map(|&v| v as u32).collect();
            write_slice_out(
                &loads_u32,
                out_expert_loads,
                loads_cap,
                out_loads_len,
                "out_expert_loads",
            )?;
        }
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_moe_router_new(
    d_model: usize,
    num_experts: usize,
    top_k: usize,
    affinity_tag: u32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    bias_gamma: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnMoeRouterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let aff = match affinity_tag {
            0 => AffinityKind::Softmax,
            1 => AffinityKind::Sigmoid,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown AffinityKind tag {affinity_tag}"),
                ))
            }
        };
        let ctx = cpu_ctx()?;
        let router = UniversalMoeRouter::new(
            &ctx,
            d_model,
            num_experts,
            top_k,
            aff,
            RoutingSelection::StandardTopK,
            norm_topk_prob,
            routed_scaling_factor,
            MoeBalancePolicy::default(),
            MoeDispatchPolicy::Dropless,
            bias_gamma,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnMoeRouterHandle::into_raw(router);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_moe_router_route(
    handle: *const SynopNnMoeRouterHandle,
    x: *const SynopTensorHandle,
    batch_size: usize,
    out_telemetry: *mut SynopNnMoeTelemetry,
    out_expert_loads: *mut u32,
    loads_cap: usize,
    out_loads_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_tel = require_non_null_mut(out_telemetry, "out_telemetry")?;
        let ctx = cpu_ctx()?;
        let xt = hx.as_dense();
        let bs = batch_size.max(1);
        let n_tok = xt.dims()[0];
        let seq_len = (n_tok / bs).max(1);
        let plan: MoeRoutingPlan = h
            .inner
            .route(&ctx, xt, bs, seq_len)
            .map_err(map_compute_err)?;
        let telem: &MoeRoutingTelemetry = &plan.telemetry;
        *out_tel = SynopNnMoeTelemetry {
            total_balance_loss: telem.total_balance_loss as f64,
            load_cv: telem.load_cv as f64,
            num_tokens: plan.per_token_routes.len() as u32,
            top_k: h.inner.top_k as u32,
            total_routed_assignments: telem.total_routed_assignments as u32,
            dropped_assignments: telem.dropped_assignments as u32,
        };
        if !out_expert_loads.is_null() || !out_loads_len.is_null() {
            let loads_u32: Vec<u32> = telem.expert_loads.iter().map(|&v| v as u32).collect();
            write_slice_out(
                &loads_u32,
                out_expert_loads,
                loads_cap,
                out_loads_len,
                "out_expert_loads",
            )?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_moe_layer_new(
    d_model: usize,
    d_ff: usize,
    num_experts: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMoeLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let layer =
            MoeLayer::new(&ctx, d_model, d_ff, num_experts, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnMoeLayerHandle::into_raw(layer);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_moe_layer_forward(
    handle: *const SynopNnMoeLayerHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_probs: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut tape = Tape::new(ctx);
        let x_leaf = tape.leaf(hx.as_dense().clone(), false);
        let mut leaves = Vec::new();
        let (y, probs) = h
            .inner
            .forward_train(&mut tape, &x_leaf, &mut leaves)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y.data().clone());
        write_optional_tensor(out_probs, probs.data().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aux_bias_new(
    num_experts: usize,
    update_rate_gamma: f32,
    bias_clamp: f32,
    has_bias_clamp: bool,
    out_handle: *mut *mut SynopNnAuxBiasHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let clamp = if has_bias_clamp {
            Some(bias_clamp)
        } else {
            None
        };
        *out_slot = SynopNnAuxBiasHandle::into_raw(AuxLossFreeBiasState::new(
            num_experts,
            update_rate_gamma,
            clamp,
        ));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aux_bias_update(
    handle: *mut SynopNnAuxBiasHandle,
    expert_loads: *const u32,
    len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let loads = require_slice(expert_loads, len, "expert_loads")?;
        let loads_usize: Vec<usize> = loads.iter().map(|&v| v as usize).collect();
        h.inner.update_from_loads(&loads_usize);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aux_bias_copy(
    handle: *const SynopNnAuxBiasHandle,
    out_biases: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_slice_out(&h.inner.expert_bias, out_biases, cap, out_len, "out_biases")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_new(
    d_model: usize,
    d_latent: usize,
    use_latent_norm: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnLatentProjectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let proj = LatentBottleneckProjector::new(&ctx, d_model, d_latent, use_latent_norm, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnLatentProjectorHandle::into_raw(proj);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_ratio(
    handle: *const SynopNnLatentProjectorHandle,
    out_ratio: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ratio, "out_ratio")?;
        *out = h.inner.compression_ratio();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_compress(
    handle: *const SynopNnLatentProjectorHandle,
    x: *const SynopTensorHandle,
    out_z: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_z, "out_z")?;
        let ctx = cpu_ctx()?;
        let z = h
            .inner
            .compress(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(z);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_expand(
    handle: *const SynopNnLatentProjectorHandle,
    z: *const SynopTensorHandle,
    out_x: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hz = require_non_null(z, "z")?;
        let out_slot = require_non_null_mut(out_x, "out_x")?;
        let ctx = cpu_ctx()?;
        let x = h
            .inner
            .expand(&ctx, hz.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(x);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_swiglu_expert_new(
    d_io: usize,
    d_ffn: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSwiGluExpertHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let exp = SwiGluExpert::new(&ctx, d_io, d_ffn, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnSwiGluExpertHandle::into_raw(exp);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_swiglu_expert_forward(
    handle: *const SynopNnSwiGluExpertHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_shared_expert_new(
    num_shared: usize,
    d_model: usize,
    d_ffn_shared: usize,
    with_sigmoid_gate: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnSharedExpertHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let br = SharedExpertBranch::new(
            &ctx,
            num_shared,
            d_model,
            d_ffn_shared,
            with_sigmoid_gate,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnSharedExpertHandle::into_raw(br);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_shared_expert_forward(
    handle: *const SynopNnSharedExpertHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

// ============================================================================
// 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_kv_cache_new(
    n_layers: usize,
    batch_size: usize,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    out_handle: *mut *mut SynopNnKvCacheHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let cache = KvCache::new(&ctx, n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnKvCacheHandle::into_raw(cache);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_cache_info(
    handle: *const SynopNnKvCacheHandle,
    out_seq_len: *mut usize,
    out_max_seq_len: *mut usize,
    out_num_layers: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(os) = NonNull::new(out_seq_len) {
            // SAFETY: `os` is non-null and writable.
            unsafe {
                *os.as_ptr() = h.inner.seq_len();
            }
        }
        if let Some(om) = NonNull::new(out_max_seq_len) {
            // SAFETY: `om` is non-null and writable.
            unsafe {
                *om.as_ptr() = h.inner.max_seq_len();
            }
        }
        if let Some(on) = NonNull::new(out_num_layers) {
            // SAFETY: `on` is non-null and writable.
            unsafe {
                *on.as_ptr() = h.inner.num_layers();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_cache_reset(handle: *mut SynopNnKvCacheHandle) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.reset();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_block_new(
    cfg: *const SynopNnLlamaConfig,
    seed: u64,
    out_handle: *mut *mut SynopNnLlamaBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?.to_rust()?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = LlamaBlock::new(&ctx, &c, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLlamaBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_block_forward(
    handle: *const SynopNnLlamaBlockHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense(), 0, None)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_block_num_params(
    handle: *const SynopNnLlamaBlockHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let mut named = Vec::new();
        h.inner.append_named_params(0, &mut named);
        *out = named.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_new(
    cfg: *const SynopNnLlamaConfig,
    seed: u64,
    out_handle: *mut *mut SynopNnLlamaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?.to_rust()?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let model = LlamaForCausalLM::init_deterministic(&ctx, c, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnLlamaHandle::into_raw(model);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_forward(
    handle: *const SynopNnLlamaHandle,
    token_ids: *const u32,
    batch: usize,
    seq_len: usize,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let ids = require_slice(token_ids, total, "token_ids")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], ids)
            .map_err(map_compute_err)?;
        let logits = h.inner.forward_infer(&ctx, &id_t).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(logits);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_prefill(
    handle: *const SynopNnLlamaHandle,
    token_ids: *const u32,
    batch: usize,
    seq_len: usize,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let ids = require_slice(token_ids, total, "token_ids")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], ids)
            .map_err(map_compute_err)?;
        let logits = h
            .inner
            .prefill(&ctx, &id_t, &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(logits);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_decode_step(
    handle: *const SynopNnLlamaHandle,
    next_token_ids: *const u32,
    batch: usize,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let ids = require_slice(next_token_ids, batch, "next_token_ids")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, 1], ids)
            .map_err(map_compute_err)?;
        let logits = h
            .inner
            .decode_step(&ctx, &id_t, &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(logits);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_forward_backward_loss(
    handle: *const SynopNnLlamaHandle,
    token_ids: *const u32,
    targets: *const u32,
    batch: usize,
    seq_len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_loss, "out_loss")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let ids = require_slice(token_ids, total, "token_ids")?;
        let tgts = require_slice(targets, total, "targets")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], ids)
            .map_err(map_compute_err)?;
        // `LlamaModel::forward_backward` reshapes logits to 2D `[batch * seq_len, vocab]`
        // before calling `tape.cross_entropy_loss(&logits2d, targets)`, which expects 1D `[N]`.
        let tgt_t = DenseTensor::from_slice::<u32>(&ctx, &[total as i64], tgts)
            .map_err(map_compute_err)?;
        let (loss, _grads) = h
            .inner
            .forward_backward(ctx, PrecisionPolicy::Fp32Strict, &id_t, &tgt_t)
            .map_err(map_compute_err)?;
        *out = loss as f64;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_save_safetensors(
    handle: *const SynopNnLlamaHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let ctx = cpu_ctx()?;
        h.inner
            .save_safetensors(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("save_safetensors error: {e}")))
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_load_safetensors(
    handle: *mut SynopNnLlamaHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let ctx = cpu_ctx()?;
        h.inner
            .load_safetensors(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("load_safetensors error: {e}")))
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_export_gguf_q4_0(
    handle: *const SynopNnLlamaHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let ctx = cpu_ctx()?;
        h.inner
            .export_gguf_q4_0(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("export_gguf_q4_0 error: {e}")))
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_linear_q4_0_from_f32(
    weights: *const f32,
    len: usize,
    out_features: usize,
    in_features: usize,
    out_handle: *mut *mut SynopNnQuantizedLinearQ40Handle,
) -> SynopStatus {
    ffi_guard(|| {
        let w = require_slice(weights, len, "weights")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let qt = QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, w)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnQuantizedLinearQ40Handle::into_raw(QuantizedLinearQ4_0 { weight: qt });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_linear_q4_0_forward(
    handle: *const SynopNnQuantizedLinearQ40Handle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_load_gguf_mmap(
    path_cstr: *const c_char,
    out_handle: *mut *mut SynopNnQuantizedLlamaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let model = QuantizedLlamaForCausalLM::load_gguf_mmap(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("quantized llama gguf error: {e:?}")))?;
        *out_slot = SynopNnQuantizedLlamaHandle::into_raw(model);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_forward(
    handle: *const SynopNnQuantizedLlamaHandle,
    tokens: *const SynopTensorHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ht = require_non_null(tokens, "tokens")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_prefill(
    handle: *const SynopNnQuantizedLlamaHandle,
    prompt: *const SynopTensorHandle,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hp = require_non_null(prompt, "prompt")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .prefill(&ctx, hp.as_dense(), &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_decode_step(
    handle: *const SynopNnQuantizedLlamaHandle,
    next_tokens: *const SynopTensorHandle,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ht = require_non_null(next_tokens, "next_tokens")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .decode_step(&ctx, ht.as_dense(), &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

// ============================================================================
// 6. Engram Memory, H-Net, Scientific (FNO2D, Spectral2D, TTT), Equivariant, Sparse 3D, RNNs
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_engram_new(
    d_model: usize,
    d_mem: usize,
    vocab_size: usize,
    ngram_orders: *const u32,
    num_orders: usize,
    heads_per_order: usize,
    base_buckets_per_head: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnEngramHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let orders = if ngram_orders.is_null() || num_orders == 0 {
            vec![2usize, 3]
        } else {
            require_slice(ngram_orders, num_orders, "ngram_orders")?
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let ctx = cpu_ctx()?;
        let cfg = EngramConfig {
            d_model,
            d_mem,
            ngram_orders: orders,
            heads_per_order,
            base_buckets_per_head,
            residency: MemoryTableResidency::DeviceHbm,
        };
        let canon = Arc::new(LutTokenCanonicalizer::identity(vocab_size));
        let blk = EngramMemoryBlock::new(&ctx, cfg, canon, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnEngramHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_engram_forward(
    handle: *const SynopNnEngramHandle,
    hidden: *const SynopTensorHandle,
    token_ids: *const u32,
    num_tokens: usize,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let ids = require_slice(token_ids, num_tokens, "token_ids")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, _gate) = h
            .inner
            .forward_engram(&ctx, hh.as_dense(), ids)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_identity(
    vocab_size: usize,
    out_handle: *mut *mut SynopNnTokenCanonHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnTokenCanonHandle::into_raw(LutTokenCanonicalizer::identity(vocab_size));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_from_surfaces(
    surfaces: *const *const c_char,
    count: usize,
    out_handle: *mut *mut SynopNnTokenCanonHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ptrs = require_slice(surfaces, count, "surfaces")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut refs: Vec<&str> = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            refs.push(require_cstr(p, &format!("surfaces[{i}]"))?);
        }
        *out_slot = SynopNnTokenCanonHandle::into_raw(LutTokenCanonicalizer::from_vocab_surfaces(&refs));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_unique_count(
    handle: *const SynopNnTokenCanonHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.unique_canonical_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_canonicalize(
    handle: *const SynopNnTokenCanonHandle,
    raw_ids: *const u32,
    len: usize,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ids = require_slice(raw_ids, len, "raw_ids")?;
        let canon = TokenCanonicalizer::canonicalize_ids(&h.inner, ids);
        write_slice_out(&canon, out_ids, cap, out_len, "out_ids")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ngram_hasher_new(
    ngram_orders: *const u32,
    num_orders: usize,
    heads_per_order: usize,
    base_buckets: usize,
    out_handle: *mut *mut SynopNnNgramHasherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let orders = if ngram_orders.is_null() || num_orders == 0 {
            vec![2usize, 3]
        } else {
            require_slice(ngram_orders, num_orders, "ngram_orders")?
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let hasher = MultiHeadNgramHasher::new(orders, heads_per_order, base_buckets)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnNgramHasherHandle::into_raw(hasher);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ngram_hasher_info(
    handle: *const SynopNnNgramHasherHandle,
    out_total_heads: *mut usize,
    out_total_entries: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(oh) = NonNull::new(out_total_heads) {
            // SAFETY: `oh` is non-null and writable.
            unsafe {
                *oh.as_ptr() = h.inner.num_total_heads();
            }
        }
        if let Some(oe) = NonNull::new(out_total_entries) {
            // SAFETY: `oe` is non-null and writable.
            unsafe {
                *oe.as_ptr() = h.inner.total_entries();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ngram_hasher_hash_sequence(
    handle: *const SynopNnNgramHasherHandle,
    canonical_ids: *const u32,
    len: usize,
    out_hashes: *mut i32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ids = require_slice(canonical_ids, len, "canonical_ids")?;
        let hashes = h.inner.hash_sequence(ids);
        write_slice_out(&hashes, out_hashes, cap, out_len, "out_hashes")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_hnet_new(
    d_byte: usize,
    d_main: usize,
    n_main_heads: usize,
    n_main_kv_heads: usize,
    d_ff_byte: usize,
    d_ff_main: usize,
    boundary_threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnHNetHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = HNetConfig {
            d_byte,
            d_main,
            n_main_heads,
            n_main_kv_heads: if n_main_kv_heads == 0 {
                n_main_heads
            } else {
                n_main_kv_heads
            },
            d_ff_byte: if d_ff_byte == 0 { d_byte * 2 } else { d_ff_byte },
            d_ff_main: if d_ff_main == 0 { d_main * 2 } else { d_ff_main },
            boundary_threshold,
            norm_eps: 1e-5,
        };
        let blk = HNetBlock::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnHNetHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hnet_forward(
    handle: *const SynopNnHNetHandle,
    hidden: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_boundary_probs: *mut f32,
    probs_cap: usize,
    out_probs_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, probs) = h
            .inner
            .forward_hnet_with_overlay(&ctx, hh.as_dense(), "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        if !out_boundary_probs.is_null() || !out_probs_len.is_null() {
            write_slice_out(
                &probs,
                out_boundary_probs,
                probs_cap,
                out_probs_len,
                "out_boundary_probs",
            )?;
        }
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hnet_ragged_new(
    d_main: usize,
    n_heads: usize,
    n_kv_heads: usize,
    d_ff: usize,
    norm_eps: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnHNetRaggedHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let bb = HNetRaggedBackbone::new(
            &ctx,
            d_main,
            n_heads,
            if n_kv_heads == 0 { n_heads } else { n_kv_heads },
            if d_ff == 0 { d_main * 2 } else { d_ff },
            norm_eps,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnHNetRaggedHandle::into_raw(bb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hnet_ragged_forward(
    handle: *const SynopNnHNetRaggedHandle,
    packed: *const SynopTensorHandle,
    cu_seqlens: *const i32,
    num_cu: usize,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hp = require_non_null(packed, "packed")?;
        let cu_s = require_slice(cu_seqlens, num_cu, "cu_seqlens")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let cu = i32_tensor_from_slice(&ctx, &[num_cu as i64], cu_s).map_err(map_compute_err)?;
        let y = h
            .inner
            .forward_ragged(&ctx, hp.as_dense(), &cu, "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_chunk_router_new(
    d_byte: usize,
    threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnDynamicChunkRouterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let router = DynamicChunkRouter::new(&ctx, d_byte, threshold, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnDynamicChunkRouterHandle::into_raw(router);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_chunk_router_route(
    handle: *const SynopNnDynamicChunkRouterHandle,
    hidden: *const SynopTensorHandle,
    out_probs: *mut f32,
    out_boundaries: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let ctx = cpu_ctx()?;
        let (probs, bounds) = h
            .inner
            .route(&ctx, hh.as_dense(), "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        write_slice_out(&probs, out_probs, cap, out_len, "out_probs")?;
        if !out_boundaries.is_null() {
            let b_u8: Vec<u8> = bounds.into_iter().map(u8::from).collect();
            write_slice_out(&b_u8, out_boundaries, cap, core::ptr::null_mut(), "out_boundaries")?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_fno2d_new(
    channels: usize,
    grid_h: usize,
    grid_w: usize,
    modes_h: usize,
    modes_w: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnFno2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let fno = Fno2dBlock::new(&ctx, channels, grid_h, grid_w, modes_h, modes_w, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnFno2dHandle::into_raw(fno);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_fno2d_forward(
    handle: *const SynopNnFno2dHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_grid(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_spectral_conv2d_new(
    c_in: usize,
    c_out: usize,
    modes_h: usize,
    modes_w: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSpectralConv2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let sc = SpectralConv2d::new(&ctx, c_in, c_out, modes_h, modes_w, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnSpectralConv2dHandle::into_raw(sc);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_spectral_conv2d_forward(
    handle: *const SynopNnSpectralConv2dHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ttt_linear_new(
    hidden_size: usize,
    mini_batch_size: usize,
    base_lr: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnTttLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = TttLinearBlock::new(&ctx, hidden_size, mini_batch_size, base_lr, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnTttLinearHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ttt_linear_forward(
    handle: *const SynopNnTttLinearHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_w: *mut *mut SynopTensorHandle,
    out_b: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, w, b) = h
            .inner
            .forward_adapt(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_w, w);
        write_optional_tensor(out_b, b);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_equivariant_tp_new(
    in_channels: usize,
    out_channels: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnEquivariantTpHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let layer = EquivariantTpLayer::new(&ctx, in_channels, out_channels, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnEquivariantTpHandle::into_raw(layer);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_equivariant_tp_forward(
    handle: *const SynopNnEquivariantTpHandle,
    x: *const SynopTensorHandle,
    coords: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hc = require_non_null(coords, "coords")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense(), hc.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_voxel_rulebook_build(
    coords_flat_4: *const i32,
    num_voxels: usize,
    k_d: usize,
    k_h: usize,
    k_w: usize,
    out_handle: *mut *mut SynopNnVoxelRulebookHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let flat = require_slice(
            coords_flat_4,
            num_voxels.checked_mul(4).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "num_voxels * 4 overflow".to_string(),
                )
            })?,
            "coords_flat_4",
        )?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut coords = Vec::with_capacity(num_voxels);
        for chunk in flat.chunks_exact(4) {
            coords.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let rb = VoxelRulebook::build(&ctx, &coords, [k_d, k_h, k_w]).map_err(map_compute_err)?;
        *out_slot = SynopNnVoxelRulebookHandle::into_raw(rb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_voxel_rulebook_stats(
    handle: *const SynopNnVoxelRulebookHandle,
    out_n_active: *mut usize,
    out_total_rules: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(oa) = NonNull::new(out_n_active) {
            // SAFETY: `oa` is non-null and writable.
            unsafe {
                *oa.as_ptr() = h.inner.n_active;
            }
        }
        if let Some(ot) = NonNull::new(out_total_rules) {
            // SAFETY: `ot` is non-null and writable.
            unsafe {
                *ot.as_ptr() = h.inner.total_rules;
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_sparse_conv3d_new(
    in_channels: usize,
    out_channels: usize,
    k_d: usize,
    k_h: usize,
    k_w: usize,
    with_bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnSparseConv3dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let conv = SubmanifoldSparseConv3d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_d, k_h, k_w],
            with_bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnSparseConv3dHandle::into_raw(conv);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sparse_conv3d_forward(
    handle: *const SynopNnSparseConv3dHandle,
    feats: *const SynopTensorHandle,
    rulebook: *const SynopNnVoxelRulebookHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hf = require_non_null(feats, "feats")?;
        let hr = require_non_null(rulebook, "rulebook")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hf.as_dense(), &hr.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gru_cell_new(
    input_size: usize,
    hidden_size: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGruCellHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let gru = GruCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnGruCellHandle::into_raw(gru);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gru_cell_unroll(
    handle: *const SynopNnGruCellHandle,
    xs: *const *const SynopTensorHandle,
    steps: usize,
    h0: *const SynopTensorHandle,
    out_hn: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let x_ptrs = require_slice(xs, steps, "xs")?;
        let hh0 = require_non_null(h0, "h0")?;
        let out_slot = require_non_null_mut(out_hn, "out_hn")?;
        let ctx = cpu_ctx()?;
        let mut tape = Tape::new(ctx);
        let mut x_leaves = Vec::with_capacity(steps);
        for (i, &p) in x_ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null GRU step tensor at index {i}"),
                )
            })?;
            // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle`.
            let t = unsafe { nn.as_ref().as_dense().clone() };
            x_leaves.push(tape.leaf(t, false));
        }
        let h0_leaf = tape.leaf(hh0.as_dense().clone(), false);
        let mut param_leaves = Vec::new();
        let hn = h
            .inner
            .unroll_train(&mut tape, &x_leaves, &h0_leaf, &mut param_leaves)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(hn.data().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_lstm_cell_new(
    input_size: usize,
    hidden_size: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnLstmCellHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lstm =
            LstmCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLstmCellHandle::into_raw(lstm);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_lstm_cell_unroll(
    handle: *const SynopNnLstmCellHandle,
    xs: *const *const SynopTensorHandle,
    steps: usize,
    h0: *const SynopTensorHandle,
    c0: *const SynopTensorHandle,
    out_hn: *mut *mut SynopTensorHandle,
    out_cn: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let x_ptrs = require_slice(xs, steps, "xs")?;
        let hh0 = require_non_null(h0, "h0")?;
        let hc0 = require_non_null(c0, "c0")?;
        let out_hn_slot = require_non_null_mut(out_hn, "out_hn")?;
        let ctx = cpu_ctx()?;
        let mut tape = Tape::new(ctx);
        let mut x_leaves = Vec::with_capacity(steps);
        for (i, &p) in x_ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null LSTM step tensor at index {i}"),
                )
            })?;
            // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle`.
            let t = unsafe { nn.as_ref().as_dense().clone() };
            x_leaves.push(tape.leaf(t, false));
        }
        let h0_leaf = tape.leaf(hh0.as_dense().clone(), false);
        let c0_leaf = tape.leaf(hc0.as_dense().clone(), false);
        let mut param_leaves = Vec::new();
        let (hn, cn) = h
            .inner
            .unroll_train(&mut tape, &x_leaves, &h0_leaf, &c0_leaf, &mut param_leaves)
            .map_err(map_compute_err)?;
        *out_hn_slot = SynopTensorHandle::into_raw(hn.data().clone());
        write_optional_tensor(out_cn, cn.data().clone());
        Ok(())
    })
}

// ============================================================================
// 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_rectified_flow(
    shift: f32,
    out_handle: *mut *mut SynopNnNoiseFlowHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let sch = NoiseFlowScheduler::rectified_flow(shift).map_err(map_compute_err)?;
        *out_slot = SynopNnNoiseFlowHandle::into_raw(sch);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_ddim_default(
    num_train_steps: usize,
    eta: f32,
    out_handle: *mut *mut SynopNnNoiseFlowHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let sch =
            NoiseFlowScheduler::ddim_default(num_train_steps, eta).map_err(map_compute_err)?;
        *out_slot = SynopNnNoiseFlowHandle::into_raw(sch);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_timesteps(
    handle: *const SynopNnNoiseFlowHandle,
    num_inference_steps: usize,
    out_timesteps: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ts = h
            .inner
            .timesteps(num_inference_steps)
            .map_err(map_compute_err)?;
        write_slice_out(&ts, out_timesteps, cap, out_len, "out_timesteps")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_add_noise(
    handle: *const SynopNnNoiseFlowHandle,
    clean_x0: *const SynopTensorHandle,
    noise: *const SynopTensorHandle,
    t_norm: f32,
    out_xt: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx0 = require_non_null(clean_x0, "clean_x0")?;
        let hn = require_non_null(noise, "noise")?;
        let out_slot = require_non_null_mut(out_xt, "out_xt")?;
        let ctx = cpu_ctx()?;
        let xt = h
            .inner
            .add_noise(&ctx, hx0.as_dense(), hn.as_dense(), t_norm)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(xt);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_noise_flow_step(
    handle: *const SynopNnNoiseFlowHandle,
    model_output: *const SynopTensorHandle,
    t_curr: f32,
    t_next: f32,
    x_t: *const SynopTensorHandle,
    opt_cfg: *const SynopNnDiffusionStepConfig,
    seed: u64,
    out_prev: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hm = require_non_null(model_output, "model_output")?;
        let hxt = require_non_null(x_t, "x_t")?;
        let out_slot = require_non_null_mut(out_prev, "out_prev")?;
        let ctx = cpu_ctx()?;
        let out = if let Some(cfg_nn) = NonNull::new(opt_cfg as *mut SynopNnDiffusionStepConfig) {
            // SAFETY: `cfg_nn` is non-null and points to a valid `SynopNnDiffusionStepConfig`.
            let opts = unsafe { cfg_nn.as_ref().to_rust()? };
            h.inner
                .step_ex(
                    &ctx,
                    hm.as_dense(),
                    t_curr,
                    t_next,
                    hxt.as_dense(),
                    opts,
                    GeneratorArg::DefaultSeed(seed),
                )
                .map_err(map_compute_err)?
        } else {
            h.inner
                .step(&ctx, hm.as_dense(), t_curr, t_next, hxt.as_dense(), None)
                .map_err(map_compute_err)?
        };
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_sample_logit_normal(
    batch: usize,
    mean: f32,
    std: f32,
    seed: u64,
    step_idx: u64,
    out_timesteps: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let ts = NoiseFlowScheduler::sample_logit_normal_timesteps(batch, mean, std, seed, step_idx);
        write_slice_out(
            &ts,
            out_timesteps,
            cap,
            core::ptr::null_mut(),
            "out_timesteps",
        )
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_noise_flow_sinusoidal_embedding(
    timesteps: *const f32,
    len: usize,
    dim: usize,
    max_period: f32,
    out_emb: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ts = require_slice(timesteps, len, "timesteps")?;
        let out_slot = require_non_null_mut(out_emb, "out_emb")?;
        let ctx = cpu_ctx()?;
        let emb = NoiseFlowScheduler::sinusoidal_timestep_embedding(&ctx, ts, dim, max_period)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(emb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_dit_block_new(
    d_model: usize,
    d_cond: usize,
    n_heads: usize,
    d_ff: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnDiTBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ConditionedDiTConfig::standard(d_model, d_cond, n_heads, d_ff);
        let blk = ConditionedDiTBlock::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnDiTBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_dit_block_forward(
    handle: *const SynopNnDiTBlockHandle,
    hidden: *const SynopTensorHandle,
    cond: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let hc = require_non_null(cond, "cond")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_dit_with_overlay(
                &ctx,
                hh.as_dense(),
                hc.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_discrete_diffusion_llada(
    vocab_size: usize,
    mask_token_id: u32,
    out_handle: *mut *mut SynopNnDiscreteDiffusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnDiscreteDiffusionHandle::into_raw(
            DiscreteDiffusionScheduler::llada_default(vocab_size, mask_token_id),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_discrete_diffusion_gemma(
    vocab_size: usize,
    mask_token_id: u32,
    block_size: usize,
    out_handle: *mut *mut SynopNnDiscreteDiffusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnDiscreteDiffusionHandle::into_raw(
            DiscreteDiffusionScheduler::diffusion_gemma_default(
                vocab_size,
                mask_token_id,
                block_size,
            ),
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_discrete_diffusion_tidar(
    vocab_size: usize,
    mask_token_id: u32,
    out_handle: *mut *mut SynopNnDiscreteDiffusionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnDiscreteDiffusionHandle::into_raw(
            DiscreteDiffusionScheduler::tidar_default(vocab_size, mask_token_id),
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_discrete_diffusion_corrupt(
    handle: *const SynopNnDiscreteDiffusionHandle,
    clean_ids: *const u32,
    len: usize,
    prompt_len: usize,
    t: f32,
    seed: u64,
    out_corrupted: *mut u32,
    out_mask_flags: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let clean = require_slice(clean_ids, len, "clean_ids")?;
        let (corrupted, flags) = h.inner.forward_corrupt_tokens(clean, prompt_len, t, seed);
        write_slice_out(&corrupted, out_corrupted, len, core::ptr::null_mut(), "out_corrupted")?;
        if !out_mask_flags.is_null() {
            let f_u8: Vec<u8> = flags.into_iter().map(u8::from).collect();
            write_slice_out(&f_u8, out_mask_flags, len, core::ptr::null_mut(), "out_mask_flags")?;
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_discrete_diffusion_elbo_loss(
    handle: *const SynopNnDiscreteDiffusionHandle,
    logits: *const SynopTensorHandle,
    clean_ids_flat: *const u32,
    mask_flags_flat: *const u8,
    batch: usize,
    seq_len: usize,
    t: f32,
    out_elbo: *mut SynopNnMaskedDiffusionElbo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hl = require_non_null(logits, "logits")?;
        let out = require_non_null_mut(out_elbo, "out_elbo")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let clean_s = require_slice(clean_ids_flat, total, "clean_ids_flat")?;
        let flags_s = require_slice(mask_flags_flat, total, "mask_flags_flat")?;
        let mut clean_2d = Vec::with_capacity(batch);
        let mut flags_2d = Vec::with_capacity(batch);
        for b in 0..batch {
            let start = b * seq_len;
            clean_2d.push(clean_s[start..start + seq_len].to_vec());
            flags_2d.push(
                flags_s[start..start + seq_len]
                    .iter()
                    .map(|&v| v != 0)
                    .collect(),
            );
        }
        let ctx = cpu_ctx()?;
        let (loss, masked_count) = h
            .inner
            .compute_masked_diffusion_elbo_loss(&ctx, hl.as_dense(), &clean_2d, &flags_2d, t)
            .map_err(map_compute_err)?;
        *out = SynopNnMaskedDiffusionElbo {
            loss: loss as f64,
            masked_count: masked_count as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_drafter_mtp_chain_new(
    vocab_size: usize,
    d_model: usize,
    depth: usize,
    loss_weight: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnDrafterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let chain = MtpModuleChain::new(&ctx, vocab_size, d_model, depth, loss_weight, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnDrafterHandle::into_raw(DrafterInner::Mtp(chain));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_drafter_dflash_new(
    vocab_size: usize,
    d_model: usize,
    block_len: usize,
    num_injected_layers: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnDrafterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let dflash = DFlashBlockDiffusionDrafter::new(
            &ctx,
            vocab_size,
            d_model,
            block_len,
            num_injected_layers,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnDrafterHandle::into_raw(DrafterInner::DFlash(dflash));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_drafter_dspark_new(
    vocab_size: usize,
    d_model: usize,
    low_rank: usize,
    max_steps: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnDrafterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let dspark =
            DSparkConfidenceDrafter::new(&ctx, vocab_size, d_model, low_rank, max_steps, seed)
                .map_err(map_compute_err)?;
        *out_slot = SynopNnDrafterHandle::into_raw(DrafterInner::DSpark(dspark));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_drafter_propose(
    handle: *const SynopNnDrafterHandle,
    last_hidden: *const SynopTensorHandle,
    anchor_tokens: *const u32,
    batch: usize,
    draft_len: usize,
    out_tokens_flat: *mut u32,
    out_conf_flat: *mut f32,
    cap: usize,
    out_total_tokens: *mut usize,
    out_forward_passes: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(last_hidden, "last_hidden")?;
        let anchors = require_slice(anchor_tokens, batch, "anchor_tokens")?.to_vec();
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: hh.as_dense().clone(),
            anchor_tokens: anchors,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop: DraftProposal = match &h.inner {
            DrafterInner::Mtp(d) => d.propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay),
            DrafterInner::DFlash(d) => d.propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay),
            DrafterInner::DSpark(d) => d.propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay),
        }
        .map_err(map_compute_err)?;
        let flat_toks: Vec<u32> = prop.draft_tokens.into_iter().flatten().collect();
        let flat_conf: Vec<f32> = prop.step_confidences.into_iter().flatten().collect();
        write_slice_out(
            &flat_toks,
            out_tokens_flat,
            cap,
            out_total_tokens,
            "out_tokens_flat",
        )?;
        if !out_conf_flat.is_null() {
            write_slice_out(
                &flat_conf,
                out_conf_flat,
                cap,
                core::ptr::null_mut(),
                "out_conf_flat",
            )?;
        }
        if let Some(ofp) = NonNull::new(out_forward_passes) {
            // SAFETY: `ofp` is non-null and writable.
            unsafe {
                *ofp.as_ptr() = prop.drafter_forward_passes;
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_drafter_mtp_training_loss(
    handle: *const SynopNnDrafterHandle,
    h_seq: *const SynopTensorHandle,
    token_ids_flat: *const u32,
    batch: usize,
    seq_len: usize,
    out_total_loss: *mut f64,
    out_depth_losses: *mut f32,
    depth_cap: usize,
    out_depth_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(h_seq, "h_seq")?;
        let out_loss = require_non_null_mut(out_total_loss, "out_total_loss")?;
        let mtp = match &h.inner {
            DrafterInner::Mtp(m) => m,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "mtp_training_loss requires an MtpModuleChain drafter handle".to_string(),
                ))
            }
        };
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let flat = require_slice(token_ids_flat, total, "token_ids_flat")?;
        let mut ids_2d = Vec::with_capacity(batch);
        for b in 0..batch {
            let start = b * seq_len;
            ids_2d.push(flat[start..start + seq_len].to_vec());
        }
        let ctx = cpu_ctx()?;
        let (total_loss, depth_losses) = mtp
            .compute_mtp_training_loss(&ctx, hh.as_dense(), &ids_2d)
            .map_err(map_compute_err)?;
        *out_loss = total_loss as f64;
        if !out_depth_losses.is_null() || !out_depth_len.is_null() {
            write_slice_out(
                &depth_losses,
                out_depth_losses,
                depth_cap,
                out_depth_len,
                "out_depth_losses",
            )?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mtp_depth_head_new(
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMtpDepthHeadHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let head = MtpDepthHead::new(&ctx, d_model, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnMtpDepthHeadHandle::into_raw(head);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mtp_depth_head_step(
    handle: *const SynopNnMtpDepthHeadHandle,
    h_prev: *const SynopTensorHandle,
    tok_emb: *const SynopTensorHandle,
    out_h: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hp = require_non_null(h_prev, "h_prev")?;
        let te = require_non_null(tok_emb, "tok_emb")?;
        let out_slot = require_non_null_mut(out_h, "out_h")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .step(&ctx, hp.as_dense(), te.as_dense(), "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_verify_scheduler_new(
    min_len: usize,
    max_len: usize,
    survival_stop_threshold: f32,
    out_handle: *mut *mut SynopNnVerifySchedulerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnVerifySchedulerHandle::into_raw(HardwareAwareConfidenceScheduler {
            min_len,
            max_len,
            survival_stop_threshold,
            ..HardwareAwareConfidenceScheduler::default()
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_verify_scheduler_should_stop(
    handle: *const SynopNnVerifySchedulerHandle,
    step_confidences: *const f32,
    len: usize,
    out_stop: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let confs = require_slice(step_confidences, len, "step_confidences")?;
        let out = require_non_null_mut(out_stop, "out_stop")?;
        *out = h.inner.should_stop_drafting(confs);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_verify_scheduler_choose_len(
    handle: *const SynopNnVerifySchedulerHandle,
    step_confidences: *const f32,
    len: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let confs = require_slice(step_confidences, len, "step_confidences")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.choose_verify_length(confs);
        Ok(())
    })
}

// ============================================================================
// 8. Graph Neural Networks (GNN)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_new(
    num_nodes: usize,
    edge_src: *const u32,
    edge_dst: *const u32,
    num_edges: usize,
    node_graph_id: *const u32,
    num_graphs: usize,
    out_handle: *mut *mut SynopNnGraphBatchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let src = require_slice(edge_src, num_edges, "edge_src")?;
        let dst = require_slice(edge_dst, num_edges, "edge_dst")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ngid = if node_graph_id.is_null() {
            vec![0usize; num_nodes]
        } else {
            require_slice(node_graph_id, num_nodes, "node_graph_id")?
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let batch = GraphBatch {
            num_nodes,
            edge_src: src.iter().map(|&v| v as usize).collect(),
            edge_dst: dst.iter().map(|&v| v as usize).collect(),
            edge_attr: None,
            edge_type: None,
            node_graph_id: ngid,
            num_graphs: num_graphs.max(1),
        };
        *out_slot = SynopNnGraphBatchHandle::into_raw(batch);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_counts(
    handle: *const SynopNnGraphBatchHandle,
    out_num_nodes: *mut usize,
    out_num_edges: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(on) = NonNull::new(out_num_nodes) {
            // SAFETY: `on` is non-null and writable.
            unsafe {
                *on.as_ptr() = h.inner.num_nodes;
            }
        }
        if let Some(oe) = NonNull::new(out_num_edges) {
            // SAFETY: `oe` is non-null and writable.
            unsafe {
                *oe.as_ptr() = h.inner.edge_src.len();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_set_edge_attr(
    handle: *mut SynopNnGraphBatchHandle,
    edge_attr: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let ha = require_non_null(edge_attr, "edge_attr")?;
        h.inner.edge_attr = Some(ha.as_dense().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_set_edge_type(
    handle: *mut SynopNnGraphBatchHandle,
    edge_type: *const u32,
    num_edges: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let et = require_slice(edge_type, num_edges, "edge_type")?;
        h.inner.edge_type = Some(et.iter().map(|&v| v as usize).collect());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gcn_conv_new(
    in_features: usize,
    out_features: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGcnConvHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let gcn = GcnConv::new(&ctx, in_features, out_features, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnGcnConvHandle::into_raw(gcn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gcn_conv_forward(
    handle: *const SynopNnGcnConvHandle,
    x: *const SynopTensorHandle,
    edge_src: *const SynopTensorHandle,
    edge_dst: *const SynopTensorHandle,
    edge_weight: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hs = require_non_null(edge_src, "edge_src")?;
        let hd = require_non_null(edge_dst, "edge_dst")?;
        let hw = require_non_null(edge_weight, "edge_weight")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(
                &ctx,
                hx.as_dense(),
                hs.as_dense(),
                hd.as_dense(),
                hw.as_dense(),
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_gatv2_new(
    in_dim: usize,
    out_head_dim: usize,
    num_heads: usize,
    neg_slope: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GatV2Conv::new(&ctx, in_dim, out_head_dim, num_heads, neg_slope, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GatV2(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_sage_new(
    in_dim: usize,
    out_dim: usize,
    agg_tag: u32,
    l2_normalize: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let agg = decode_scatter_reduce(agg_tag)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GraphSageConv::new(&ctx, in_dim, out_dim, agg, l2_normalize, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GraphSage(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_gin_new(
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    init_eps: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GinConv::new(&ctx, in_dim, hidden_dim, out_dim, init_eps, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::Gin(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_mpnn_edge_new(
    node_dim: usize,
    edge_dim: usize,
    out_dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = MpnnEdgeConv::new(&ctx, node_dim, edge_dim, out_dim, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::MpnnEdge(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_rgcn_new(
    in_dim: usize,
    out_dim: usize,
    num_relations: usize,
    num_bases: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = RGcnConv::new(&ctx, in_dim, out_dim, num_relations, num_bases, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::RGcn(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_global_pool_new(
    op_tag: u32,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let op = decode_scatter_reduce(op_tag)?;
        *out_slot =
            SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GlobalPool(GlobalGraphPool::new(op)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_gps_block_new(
    hidden_size: usize,
    num_heads: usize,
    ffn_hidden: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GraphTransformerGpsBlock::new(&ctx, hidden_size, num_heads, ffn_hidden, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GpsBlock(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_layer_forward(
    handle: *const SynopNnGraphLayerHandle,
    x: *const SynopTensorHandle,
    graph: *const SynopNnGraphBatchHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = match &h.inner {
            GraphLayerInner::GatV2(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::GraphSage(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::Gin(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::MpnnEdge(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::RGcn(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::GlobalPool(l) => l.forward(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::GpsBlock(l) => l.forward_graph(&ctx, hx.as_dense(), &hg.inner),
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

// ============================================================================
// 9. Neuromorphic SNN (LIF, PLIF, ALIF, AELIF, Izhikevich, Spikformer, BitPacked, e-prop, STDP)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_lif_new(
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    out_handle: *mut *mut SynopNnLifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnLifHandle::into_raw(LifNeuron {
            beta,
            threshold,
            surrogate_alpha,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_lif_step(
    handle: *const SynopNnLifHandle,
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn) = h
            .inner
            .step_infer(&ctx, hx.as_dense(), hv.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_plif_new(
    num_neurons: usize,
    init_beta: f32,
    threshold: f32,
    surrogate_tag: u32,
    surrogate_alpha: f32,
    reset_mode_tag: u32,
    out_handle: *mut *mut SynopNnPlifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let p = PlifNeuron::new(
            &ctx,
            num_neurons,
            init_beta,
            threshold,
            decode_surrogate(surrogate_tag)?,
            surrogate_alpha,
            decode_reset_mode(reset_mode_tag)?,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnPlifHandle::into_raw(p);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_plif_step(
    handle: *const SynopNnPlifHandle,
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn, vp) = h
            .inner
            .step(&ctx, hx.as_dense(), hv.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        write_optional_tensor(out_v_pre, vp);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_plif_effective_betas(
    handle: *const SynopNnPlifHandle,
    out_betas: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let betas = h.inner.effective_betas(&ctx).map_err(map_compute_err)?;
        write_slice_out(&betas, out_betas, cap, out_len, "out_betas")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_alif_new(
    beta_mem: f32,
    rho_adapt: f32,
    base_threshold: f32,
    beta_adapt: f32,
    reset_mode_tag: u32,
    out_handle: *mut *mut SynopNnAlifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let n = AlifNeuron::new(
            beta_mem,
            rho_adapt,
            base_threshold,
            beta_adapt,
            decode_reset_mode(reset_mode_tag)?,
        );
        *out_slot = SynopNnAlifHandle::into_raw(n);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_alif_step(
    handle: *const SynopNnAlifHandle,
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    a_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_a_next: *mut *mut SynopTensorHandle,
    out_thresh: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let ha = require_non_null(a_prev, "a_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn, an, th) = h
            .inner
            .step(&ctx, hx.as_dense(), hv.as_dense(), ha.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        write_optional_tensor(out_a_next, an);
        write_optional_tensor(out_thresh, th);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aelif_new(
    num_neurons: usize,
    preset_tag: u32,
    surrogate_tag: u32,
    surrogate_alpha: f32,
    out_handle: *mut *mut SynopNnAelifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let n = AelifNeuron::new(
            &ctx,
            num_neurons,
            decode_aelif_preset(preset_tag)?,
            decode_surrogate(surrogate_tag)?,
            surrogate_alpha,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnAelifHandle::into_raw(n);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_aelif_step(
    handle: *const SynopNnAelifHandle,
    current: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    w_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_w_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(current, "current")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let hw = require_non_null(w_prev, "w_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn, wn, vp) = h
            .inner
            .step(&ctx, hc.as_dense(), hv.as_dense(), hw.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        write_optional_tensor(out_w_next, wn);
        write_optional_tensor(out_v_pre, vp);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aelif_block_new(
    hidden_dim: usize,
    time_steps: usize,
    preset_tag: u32,
    seed: u64,
    out_handle: *mut *mut SynopNnAelifBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = AelifSpikingBlock::new(
            &ctx,
            hidden_dim,
            time_steps,
            decode_aelif_preset(preset_tag)?,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnAelifBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aelif_block_forward(
    handle: *const SynopNnAelifBlockHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_izhikevich_new(
    preset_tag: u32,
    out_handle: *mut *mut SynopNnIzhikevichHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let n = match preset_tag {
            0 => IzhikevichNeuron::regular_spiking(),
            1 => IzhikevichNeuron::fast_spiking(),
            2 => IzhikevichNeuron::chattering(),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Izhikevich preset tag {preset_tag}"),
                ))
            }
        };
        *out_slot = SynopNnIzhikevichHandle::into_raw(n);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_izhikevich_init_state(
    handle: *const SynopNnIzhikevichHandle,
    n: usize,
    out_v: *mut f32,
    out_u: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (v, u) = h.inner.init_state(n);
        write_slice_out(&v, out_v, n, core::ptr::null_mut(), "out_v")?;
        write_slice_out(&u, out_u, n, core::ptr::null_mut(), "out_u")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_izhikevich_step(
    handle: *const SynopNnIzhikevichHandle,
    i_ext: *const f32,
    len: usize,
    v_inout: *mut f32,
    u_inout: *mut f32,
    out_spikes: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let i_s = require_slice(i_ext, len, "i_ext")?;
        let v_s = require_slice_mut(v_inout, len, "v_inout")?;
        let u_s = require_slice_mut(u_inout, len, "u_inout")?;
        let sp = h.inner.step(i_s, v_s, u_s).map_err(map_compute_err)?;
        write_slice_out(&sp, out_spikes, len, core::ptr::null_mut(), "out_spikes")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_spikformer_new(
    hidden_size: usize,
    num_heads: usize,
    ffn_hidden: usize,
    num_timesteps: usize,
    beta: f32,
    threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnSpikformerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = SpikformerConfig {
            hidden_size,
            num_heads,
            ffn_hidden,
            num_timesteps,
            beta,
            threshold,
        };
        let blk = SpikformerBlock::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnSpikformerHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_spikformer_forward(
    handle: *const SynopNnSpikformerHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_bitpacked_linear_new(
    in_features: usize,
    out_features: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnBitPackedLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = BitPackedSpikeLinear::new(&ctx, in_features, out_features, bias, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnBitPackedLinearHandle::into_raw(lin);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_bitpacked_linear_forward(
    handle: *const SynopNnBitPackedLinearHandle,
    spikes: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_stats: *mut SynopNnBitPackedStats,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hs = require_non_null(spikes, "spikes")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, active, density) = h
            .inner
            .forward_events(&ctx, hs.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        if let Some(os) = NonNull::new(out_stats) {
            // SAFETY: `os` is non-null and writable.
            unsafe {
                *os.as_ptr() = SynopNnBitPackedStats {
                    density: density as f64,
                    active_events: active as u32,
                    _pad0: 0,
                };
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_eprop_linear_new(
    in_features: usize,
    out_features: usize,
    beta_mem: f32,
    threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnEpropLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut rng = SplitMix64::new(seed);
        let lin = EpropLinear::new(in_features, out_features, beta_mem, threshold, &mut rng);
        *out_slot = SynopNnEpropLinearHandle::into_raw(lin);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_eprop_linear_step(
    handle: *mut SynopNnEpropLinearHandle,
    x_pre: *const f32,
    in_len: usize,
    learning_signal: *const f32,
    ls_len: usize,
    out_spikes: *mut f32,
    out_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let xp = require_slice(x_pre, in_len, "x_pre")?;
        let ls = if learning_signal.is_null() {
            None
        } else {
            Some(require_slice(learning_signal, ls_len, "learning_signal")?)
        };
        let sp = h
            .inner
            .step_and_accumulate(xp, ls)
            .map_err(map_compute_err)?;
        write_slice_out(&sp, out_spikes, out_cap, out_len, "out_spikes")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_stdp_synapse_new(
    in_features: usize,
    out_features: usize,
    init_weight: f32,
    decay_pre: f32,
    decay_post: f32,
    a_plus: f32,
    a_minus: f32,
    out_handle: *mut *mut SynopNnStdpSynapseHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let syn = StdpSynapse::new(
            in_features,
            out_features,
            init_weight,
            decay_pre,
            decay_post,
            a_plus,
            a_minus,
        );
        *out_slot = SynopNnStdpSynapseHandle::into_raw(syn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_stdp_synapse_update(
    handle: *mut SynopNnStdpSynapseHandle,
    s_pre: *const f32,
    pre_len: usize,
    s_post: *const f32,
    post_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let sp = require_slice(s_pre, pre_len, "s_pre")?;
        let sq = require_slice(s_post, post_len, "s_post")?;
        h.inner.update(sp, sq).map_err(map_compute_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_stdp_synapse_copy_weight(
    handle: *const SynopNnStdpSynapseHandle,
    out_weight: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_slice_out(&h.inner.weight, out_weight, cap, out_len, "out_weight")
    })
}

// ============================================================================
// 10. Embodied / World Models & TensorDataset / DataLoader
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_action_dynamics_new(
    d_latent: usize,
    d_action: usize,
    d_cond: usize,
    n_heads: usize,
    d_ff: usize,
    with_reward_head: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnActionDynamicsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ActionConditionedDynamicsConfig {
            d_latent,
            d_action,
            d_cond,
            n_heads,
            d_ff,
            with_reward_head,
            norm_eps: 1e-5,
        };
        let dyn_m =
            ActionConditionedDynamics::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnActionDynamicsHandle::into_raw(dyn_m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_action_dynamics_step(
    handle: *const SynopNnActionDynamicsHandle,
    latent: *const SynopTensorHandle,
    action: *const SynopTensorHandle,
    out_next_z: *mut *mut SynopTensorHandle,
    out_reward: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hl = require_non_null(latent, "latent")?;
        let ha = require_non_null(action, "action")?;
        let out_z_slot = require_non_null_mut(out_next_z, "out_next_z")?;
        let ctx = cpu_ctx()?;
        let (next_z, rew) = h
            .inner
            .step_dynamics_with_overlay(
                &ctx,
                hl.as_dense(),
                ha.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_z_slot = SynopTensorHandle::into_raw(next_z);
        if let Some(slot) = NonNull::new(out_reward) {
            let ptr = match rew {
                Some(r) => SynopTensorHandle::into_raw(r),
                None => core::ptr::null_mut(),
            };
            // SAFETY: `slot` is non-null and writable.
            unsafe {
                *slot.as_ptr() = ptr;
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_action_head_new(
    d_cond: usize,
    d_hidden: usize,
    horizon: usize,
    action_dim: usize,
    mode_tag: u32,
    limit: f32,
    max_delta: f32,
    has_max_delta: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnActionHeadHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mode = match mode_tag {
            0 => ActionHeadMode::DirectRegression,
            1 => ActionHeadMode::FlowVelocity,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown ActionHeadMode tag {mode_tag}"),
                ))
            }
        };
        let safety = ActionSafetyConfig::symmetric(
            action_dim,
            limit,
            if has_max_delta { Some(max_delta) } else { None },
        )
        .map_err(map_compute_err)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let head = ContinuousActionHead::new(
            &ctx, d_cond, d_hidden, horizon, action_dim, mode, safety, &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnActionHeadHandle::into_raw(head);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_action_head_forward(
    handle: *const SynopNnActionHeadHandle,
    cond: *const SynopTensorHandle,
    out_actions: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(cond, "cond")?;
        let out_slot = require_non_null_mut(out_actions, "out_actions")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_action_with_overlay(
                &ctx,
                hc.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_tensor_dataset_new(
    features: *const f32,
    feat_len: usize,
    targets: *const f32,
    tgt_len: usize,
    feat_dim: usize,
    tgt_dim: usize,
    out_handle: *mut *mut SynopNnTensorDatasetHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let f_s = require_slice(features, feat_len, "features")?;
        let t_s = require_slice(targets, tgt_len, "targets")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if feat_dim == 0 || tgt_dim == 0 || feat_len % feat_dim != 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "invalid TensorDataset dimensions".to_string(),
            ));
        }
        let n = feat_len / feat_dim;
        if tgt_len != n * tgt_dim {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "targets length mismatch".to_string(),
            ));
        }
        let ds = Arc::new(TensorDataset::new(
            f_s.to_vec(),
            t_s.to_vec(),
            feat_dim,
            tgt_dim,
        ));
        *out_slot = SynopNnTensorDatasetHandle::into_raw(ds);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_tensor_dataset_len(
    handle: *const SynopNnTensorDatasetHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_tensor_dataset_get(
    handle: *const SynopNnTensorDatasetHandle,
    index: usize,
    out_features: *mut f32,
    feat_cap: usize,
    out_feat_len: *mut usize,
    out_targets: *mut f32,
    tgt_cap: usize,
    out_tgt_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if index >= h.inner.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("dataset index {index} out of range (len={})", h.inner.len()),
            ));
        }
        let (f, t) = h.inner.get(index);
        write_slice_out(&f, out_features, feat_cap, out_feat_len, "out_features")?;
        write_slice_out(&t, out_targets, tgt_cap, out_tgt_len, "out_targets")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_data_loader_new(
    dataset: *const SynopNnTensorDatasetHandle,
    batch_size: usize,
    sampler_tag: u32,
    seed: u64,
    weights: *const f64,
    weights_len: usize,
    num_samples: usize,
    drop_last: bool,
    prefetch_factor: usize,
    out_handle: *mut *mut SynopNnDataLoaderHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hds = require_non_null(dataset, "dataset")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let samp: Arc<dyn Sampler> = match sampler_tag {
            0 => Arc::new(SequentialSampler),
            1 => Arc::new(RandomSampler { seed }),
            2 => {
                let w = require_slice(weights, weights_len, "weights")?.to_vec();
                let ns = if num_samples == 0 { w.len() } else { num_samples };
                Arc::new(WeightedRandomSampler {
                    weights: w,
                    num_samples: ns,
                    seed,
                })
            }
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown DataLoader sampler tag {sampler_tag}"),
                ))
            }
        };
        let ds: Arc<dyn Dataset> = Arc::clone(&hds.inner) as Arc<dyn Dataset>;
        let dl = DataLoader::new(ds, samp, batch_size, drop_last, prefetch_factor);
        *out_slot = SynopNnDataLoaderHandle::into_raw(dl);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_data_loader_count_batches(
    handle: *const SynopNnDataLoaderHandle,
    epoch: usize,
    start_batch_idx: usize,
    out_num_batches: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_batches, "out_num_batches")?;
        let iter: BatchPrefetchIter = h.inner.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: start_batch_idx,
        });
        *out = iter.count();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_data_loader_collect_batch(
    handle: *const SynopNnDataLoaderHandle,
    epoch: usize,
    batch_idx: usize,
    out_batch_size: *mut usize,
    out_features: *mut f32,
    feat_cap: usize,
    out_feat_len: *mut usize,
    out_targets: *mut f32,
    tgt_cap: usize,
    out_tgt_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mut iter: BatchPrefetchIter = h.inner.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: batch_idx,
        });
        let b: Batch = iter.next().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("batch_idx {batch_idx} out of range for epoch {epoch}"),
            )
        })?;
        if let Some(ob) = NonNull::new(out_batch_size) {
            // SAFETY: `ob` is non-null and writable.
            unsafe {
                *ob.as_ptr() = b.batch_size;
            }
        }
        write_slice_out(
            &b.features,
            out_features,
            feat_cap,
            out_feat_len,
            "out_features",
        )?;
        write_slice_out(&b.targets, out_targets, tgt_cap, out_tgt_len, "out_targets")
    })
}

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
