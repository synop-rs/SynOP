use core::ptr::NonNull;
use std::sync::Arc;
use synop_compute::VoxelRulebook;
use synop_nn::{
    ActionConditionedDynamics, AelifNeuron, AelifSpikingBlock, AlifNeuron,
    AttentionResidualConnection, AudioVisualSyncBlock, AuxLossFreeBiasState, AxialAttention,
    BitPackedSpikeLinear, CausalConv3d, ConditionedDiTBlock, ContinuousActionHead,
    ConvTranspose1d, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DataLoader,
    DiscreteDiffusionScheduler, DynamicChunkRouter, Embedding, EngramMemoryBlock, EpropLinear,
    EquivariantTpLayer, Fno2dBlock, GatV2Conv, GatedResidualConnection, GcnConv, GinConv,
    GlobalGraphPool, GraphBatch, GraphSageConv, GraphTransformerGpsBlock, GruCell, HNetBlock,
    HNetRaggedBackbone, HardwareAwareConfidenceScheduler, HybridSequenceBlock, HyperConnection,
    InvariantPointAttention, IzhikevichNeuron, KvCache, KvSequenceCompressor,
    LatentBottleneckProjector, LifNeuron, Linear, LinearAttention, LlamaBlock, LlamaForCausalLM,
    LoopedTransformerBlock, LstmCell, LutTokenCanonicalizer, MMDiTBlock,
    ManifoldHyperConnection, MoeLayer, MpnnEdgeConv, MtpDepthHead, MtpModuleChain,
    MultiHeadAttention, MultiHeadNgramHasher, NoiseFlowScheduler, PlifNeuron,
    PortCrossFusionBlock, QuantizedLinearQ4_0, QuantizedLlamaForCausalLM, RGcnConv,
    RaonHelmertRadialProjector, RmsNorm, RunningNormStats, Sequential, SharedExpertBranch,
    SinkhornKnoppProjector, SnakeActivation, SparseAttentionBlock, SpectralConv2d,
    SpikformerBlock, StandardResidual, StdpSynapse, SubmanifoldSparseConv3d, SwiGluExpert,
    SwinWindowAttention, TensorDataset, TriangleAttention, TriangleMultiplicativeUpdate,
    TttLinearBlock, UnaryModule, UniversalAttention, UniversalMoeBlock, UniversalMoeRouter,
};

// ============================================================================
// Opaque 8-Byte C Handle Types
// ============================================================================

macro_rules! define_nn_handle {
    ($handle:ident, $inner:ty, $free_fn:ident) => {
        pub struct $handle {
            pub(super) inner: $inner,
        }

        impl $handle {
            #[inline]
            pub(super) fn into_raw(inner: $inner) -> *mut Self {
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

pub(super) enum ResidualConnInner {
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

pub(super) enum DrafterInner {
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

pub(super) enum GraphLayerInner {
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

