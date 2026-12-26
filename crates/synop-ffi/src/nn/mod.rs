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


mod types;
mod handles;
mod core_layers;
mod unary_sequential;
mod residual_highways;
mod attention;
mod moe;
mod llama;
mod scientific_seq;
mod diffusion_draft;
mod gnn;
mod snn;
mod world_data;
mod catalog_spatial;
mod multimodal_deform;
mod looped_diffusion;

pub use types::{
    SynopNnBitPackedStats, SynopNnCatalog, SynopNnDiffusionStepConfig, SynopNnLlamaConfig,
    SynopNnMaskedDiffusionElbo, SynopNnMoeTelemetry, SynopNnRaonProjectionMetrics,
};

pub use handles::{
    SynopNnActionDynamicsHandle, SynopNnActionHeadHandle, SynopNnAelifBlockHandle,
    SynopNnAelifHandle, SynopNnAlifHandle, SynopNnAttnResidualHandle,
    SynopNnAudioVisualSyncHandle, SynopNnAuxBiasHandle, SynopNnAxialAttnHandle,
    SynopNnBitPackedLinearHandle, SynopNnCausalConv3dHandle, SynopNnConvTranspose1dHandle,
    SynopNnDataLoaderHandle, SynopNnDiTBlockHandle, SynopNnDiscreteDiffusionHandle,
    SynopNnDrafterHandle, SynopNnDynamicChunkRouterHandle, SynopNnEmbeddingHandle,
    SynopNnEngramHandle, SynopNnEpropLinearHandle, SynopNnEquivariantTpHandle,
    SynopNnFno2dHandle, SynopNnGcnConvHandle, SynopNnGraphBatchHandle, SynopNnGraphLayerHandle,
    SynopNnGruCellHandle, SynopNnHNetHandle, SynopNnHNetRaggedHandle, SynopNnHybridBlockHandle,
    SynopNnIpaHandle, SynopNnIzhikevichHandle, SynopNnKvCacheHandle, SynopNnKvCompressorHandle,
    SynopNnLatentProjectorHandle, SynopNnLifHandle, SynopNnLinearAttnHandle,
    SynopNnLinearHandle, SynopNnLlamaBlockHandle, SynopNnLlamaHandle, SynopNnLoopedBlockHandle,
    SynopNnLstmCellHandle, SynopNnMMDiTBlockHandle, SynopNnMhaHandle, SynopNnMoeLayerHandle,
    SynopNnMoeRouterHandle, SynopNnMtpDepthHeadHandle, SynopNnNgramHasherHandle,
    SynopNnNoiseFlowHandle, SynopNnPlifHandle, SynopNnPortFusionHandle,
    SynopNnQuantizedLinearQ40Handle, SynopNnQuantizedLlamaHandle, SynopNnRaonProjectorHandle,
    SynopNnResidualConnHandle, SynopNnRmsNormHandle, SynopNnRunningNormStatsHandle,
    SynopNnSequentialHandle, SynopNnSharedExpertHandle, SynopNnSinkhornProjectorHandle,
    SynopNnSnakeActivationHandle, SynopNnSparseAttnHandle, SynopNnSparseConv3dHandle,
    SynopNnSpectralConv2dHandle, SynopNnSpikformerHandle, SynopNnStdpSynapseHandle,
    SynopNnSwiGluExpertHandle, SynopNnSwinWindowAttnHandle, SynopNnTensorDatasetHandle,
    SynopNnTokenCanonHandle, SynopNnTriangleAttnHandle, SynopNnTriangleMultHandle,
    SynopNnTttLinearHandle, SynopNnUnaryModuleHandle, SynopNnUniversalAttnHandle,
    SynopNnUniversalMoeHandle, SynopNnVerifySchedulerHandle, SynopNnVoxelRulebookHandle,
    synop_nn_action_dynamics_free, synop_nn_action_head_free, synop_nn_aelif_block_free,
    synop_nn_aelif_free, synop_nn_alif_free, synop_nn_attn_residual_free,
    synop_nn_audiovisual_sync_free, synop_nn_aux_bias_free, synop_nn_axial_attn_free,
    synop_nn_bitpacked_linear_free, synop_nn_causal_conv3d_free, synop_nn_chunk_router_free,
    synop_nn_conv_transpose1d_free, synop_nn_data_loader_free, synop_nn_discrete_diffusion_free,
    synop_nn_dit_block_free, synop_nn_drafter_free, synop_nn_embedding_free,
    synop_nn_engram_free, synop_nn_eprop_linear_free, synop_nn_equivariant_tp_free,
    synop_nn_fno2d_free, synop_nn_gcn_conv_free, synop_nn_graph_batch_free,
    synop_nn_graph_layer_free, synop_nn_gru_cell_free, synop_nn_hnet_free,
    synop_nn_hnet_ragged_free, synop_nn_hybrid_block_free, synop_nn_ipa_free,
    synop_nn_izhikevich_free, synop_nn_kv_cache_free, synop_nn_kv_compressor_free,
    synop_nn_latent_projector_free, synop_nn_lif_free, synop_nn_linear_attn_free,
    synop_nn_linear_free, synop_nn_llama_block_free, synop_nn_llama_free,
    synop_nn_looped_block_free, synop_nn_lstm_cell_free, synop_nn_mha_free,
    synop_nn_mmdit_block_free, synop_nn_moe_layer_free, synop_nn_moe_router_free,
    synop_nn_mtp_depth_head_free, synop_nn_ngram_hasher_free, synop_nn_noise_flow_free,
    synop_nn_plif_free, synop_nn_port_fusion_free, synop_nn_quantized_linear_q4_0_free,
    synop_nn_quantized_llama_free, synop_nn_raon_projector_free, synop_nn_residual_free,
    synop_nn_rmsnorm_free, synop_nn_running_norm_stats_free, synop_nn_sequential_free,
    synop_nn_shared_expert_free, synop_nn_sinkhorn_projector_free,
    synop_nn_snake_activation_free, synop_nn_sparse_attn_free, synop_nn_sparse_conv3d_free,
    synop_nn_spectral_conv2d_free, synop_nn_spikformer_free, synop_nn_stdp_synapse_free,
    synop_nn_swiglu_expert_free, synop_nn_swin_window_attn_free, synop_nn_tensor_dataset_free,
    synop_nn_token_canon_free, synop_nn_triangle_attn_free, synop_nn_triangle_mult_free,
    synop_nn_ttt_linear_free, synop_nn_unary_free, synop_nn_universal_attn_free,
    synop_nn_universal_moe_free, synop_nn_verify_scheduler_free, synop_nn_voxel_rulebook_free,
};

pub use core_layers::{
    synop_nn_embedding_forward, synop_nn_embedding_new, synop_nn_embedding_weight,
    synop_nn_linear_bias, synop_nn_linear_dims, synop_nn_linear_forward, synop_nn_linear_new,
    synop_nn_linear_quantize_block, synop_nn_linear_set_bias, synop_nn_linear_set_weight,
    synop_nn_linear_weight, synop_nn_rmsnorm_eps, synop_nn_rmsnorm_forward,
    synop_nn_rmsnorm_new, synop_nn_rmsnorm_weight,
};

pub use unary_sequential::{
    synop_nn_port_fusion_forward, synop_nn_port_fusion_new, synop_nn_running_norm_stats_new,
    synop_nn_running_norm_stats_tensors, synop_nn_sequential_forward, synop_nn_sequential_len,
    synop_nn_sequential_new, synop_nn_sequential_param_count, synop_nn_sequential_push,
    synop_nn_unary_activation, synop_nn_unary_adaptive_avg_pool2d, synop_nn_unary_avg_pool2d,
    synop_nn_unary_batchnorm1d, synop_nn_unary_batchnorm2d, synop_nn_unary_conv1d,
    synop_nn_unary_conv2d, synop_nn_unary_conv3d, synop_nn_unary_conv_transpose2d,
    synop_nn_unary_deform_conv2d, synop_nn_unary_drop_path, synop_nn_unary_dropout,
    synop_nn_unary_dropout2d, synop_nn_unary_flatten, synop_nn_unary_forward,
    synop_nn_unary_groupnorm, synop_nn_unary_instancenorm2d, synop_nn_unary_layernorm,
    synop_nn_unary_linear, synop_nn_unary_max_pool2d, synop_nn_unary_pad2d,
    synop_nn_unary_param_count, synop_nn_unary_pixel_shuffle, synop_nn_unary_pixel_unshuffle,
    synop_nn_unary_port_adapter_apply, synop_nn_unary_prelu, synop_nn_unary_residual_block,
    synop_nn_unary_rmsnorm, synop_nn_unary_spectral_conv1d, synop_nn_unary_ssm_block,
    synop_nn_unary_upsample2d,
};

pub use residual_highways::{
    synop_nn_attn_residual_attend, synop_nn_attn_residual_block_new,
    synop_nn_attn_residual_full_new, synop_nn_build_helmert_basis, synop_nn_join_param_path,
    synop_nn_raon_projector_new, synop_nn_raon_projector_param_len,
    synop_nn_raon_projector_project, synop_nn_raon_projector_project_detailed,
    synop_nn_residual_apply_step, synop_nn_residual_gated_new, synop_nn_residual_hyper_new,
    synop_nn_residual_mhc_mixing_matrix, synop_nn_residual_mhc_raon_new,
    synop_nn_residual_mhc_sinkhorn_new, synop_nn_residual_name, synop_nn_residual_num_branches,
    synop_nn_residual_standard_new, synop_nn_sinkhorn_projector_new,
    synop_nn_sinkhorn_projector_project,
};

pub use attention::{
    synop_nn_hybrid_block_forward, synop_nn_hybrid_block_mixer_kind, synop_nn_hybrid_block_new,
    synop_nn_kv_compressor_avg_pool, synop_nn_kv_compressor_compress_keys,
    synop_nn_kv_compressor_fps_kmeans, synop_nn_kv_compressor_heavy,
    synop_nn_kv_compressor_identity, synop_nn_kv_compressor_ratio,
    synop_nn_kv_compressor_softmax_pool, synop_nn_linear_attn_forward, synop_nn_linear_attn_new,
    synop_nn_looped_block_forward, synop_nn_looped_block_new, synop_nn_mha_forward,
    synop_nn_mha_new, synop_nn_sparse_attn_forward, synop_nn_sparse_attn_gated_mla,
    synop_nn_universal_attn_bidirectional, synop_nn_universal_attn_causal_gqa,
    synop_nn_universal_attn_causal_mla, synop_nn_universal_attn_forward,
};

pub use moe::{
    synop_nn_aux_bias_copy, synop_nn_aux_bias_new, synop_nn_aux_bias_update,
    synop_nn_latent_projector_compress, synop_nn_latent_projector_expand,
    synop_nn_latent_projector_new, synop_nn_latent_projector_ratio, synop_nn_moe_layer_forward,
    synop_nn_moe_layer_new, synop_nn_moe_router_new, synop_nn_moe_router_route,
    synop_nn_shared_expert_forward, synop_nn_shared_expert_new, synop_nn_swiglu_expert_forward,
    synop_nn_swiglu_expert_new, synop_nn_universal_moe_forward, synop_nn_universal_moe_new,
};

pub use llama::{
    synop_nn_kv_cache_info, synop_nn_kv_cache_new, synop_nn_kv_cache_reset,
    synop_nn_llama_block_forward, synop_nn_llama_block_new, synop_nn_llama_block_num_params,
    synop_nn_llama_decode_step, synop_nn_llama_export_gguf_q4_0, synop_nn_llama_forward,
    synop_nn_llama_forward_backward_loss, synop_nn_llama_load_safetensors, synop_nn_llama_new,
    synop_nn_llama_prefill, synop_nn_llama_save_safetensors,
    synop_nn_quantized_linear_q4_0_forward, synop_nn_quantized_linear_q4_0_from_f32,
    synop_nn_quantized_llama_decode_step, synop_nn_quantized_llama_forward,
    synop_nn_quantized_llama_load_gguf_mmap, synop_nn_quantized_llama_prefill,
};

pub use scientific_seq::{
    synop_nn_chunk_router_new, synop_nn_chunk_router_route, synop_nn_engram_forward,
    synop_nn_engram_new, synop_nn_equivariant_tp_forward, synop_nn_equivariant_tp_new,
    synop_nn_fno2d_forward, synop_nn_fno2d_new, synop_nn_gru_cell_new, synop_nn_gru_cell_unroll,
    synop_nn_hnet_forward, synop_nn_hnet_new, synop_nn_hnet_ragged_forward,
    synop_nn_hnet_ragged_new, synop_nn_lstm_cell_new, synop_nn_lstm_cell_unroll,
    synop_nn_ngram_hasher_hash_sequence, synop_nn_ngram_hasher_info, synop_nn_ngram_hasher_new,
    synop_nn_sparse_conv3d_forward, synop_nn_sparse_conv3d_new,
    synop_nn_spectral_conv2d_forward, synop_nn_spectral_conv2d_new,
    synop_nn_token_canon_canonicalize, synop_nn_token_canon_from_surfaces,
    synop_nn_token_canon_identity, synop_nn_token_canon_unique_count,
    synop_nn_ttt_linear_forward, synop_nn_ttt_linear_new, synop_nn_voxel_rulebook_build,
    synop_nn_voxel_rulebook_stats,
};

pub use diffusion_draft::{
    SYNOP_NN_DLOOP_MEAN_LOG_PROB, SYNOP_NN_DLOOP_PRODUCT_PROB, SYNOP_NN_DLOOP_SUM_LOG_PROB,
    synop_nn_discrete_diffusion_corrupt, synop_nn_discrete_diffusion_elbo_loss,
    synop_nn_discrete_diffusion_gemma, synop_nn_discrete_diffusion_llada,
    synop_nn_discrete_diffusion_tidar, synop_nn_dit_block_forward, synop_nn_dit_block_new,
    synop_nn_dloop_stage_confidence, synop_nn_drafter_dflash_new, synop_nn_drafter_dspark_new,
    synop_nn_drafter_mtp_chain_new, synop_nn_drafter_mtp_training_loss, synop_nn_drafter_propose,
    synop_nn_mtp_depth_head_new, synop_nn_mtp_depth_head_step, synop_nn_noise_flow_add_noise,
    synop_nn_noise_flow_ddim_default, synop_nn_noise_flow_rectified_flow,
    synop_nn_noise_flow_sample_logit_normal, synop_nn_noise_flow_sinusoidal_embedding,
    synop_nn_noise_flow_step, synop_nn_noise_flow_timesteps, synop_nn_verify_scheduler_choose_len,
    synop_nn_verify_scheduler_new, synop_nn_verify_scheduler_should_stop,
};

pub use gnn::{
    synop_nn_gcn_conv_forward, synop_nn_gcn_conv_new, synop_nn_graph_batch_counts,
    synop_nn_graph_batch_new, synop_nn_graph_batch_set_edge_attr,
    synop_nn_graph_batch_set_edge_type, synop_nn_graph_gatv2_new, synop_nn_graph_gin_new,
    synop_nn_graph_global_pool_new, synop_nn_graph_gps_block_new, synop_nn_graph_layer_forward,
    synop_nn_graph_mpnn_edge_new, synop_nn_graph_rgcn_new, synop_nn_graph_sage_new,
};

pub use snn::{
    synop_nn_aelif_block_forward, synop_nn_aelif_block_new, synop_nn_aelif_new,
    synop_nn_aelif_step, synop_nn_alif_new, synop_nn_alif_step,
    synop_nn_bitpacked_linear_forward, synop_nn_bitpacked_linear_new, synop_nn_eprop_linear_new,
    synop_nn_eprop_linear_step, synop_nn_izhikevich_init_state, synop_nn_izhikevich_new,
    synop_nn_izhikevich_step, synop_nn_lif_new, synop_nn_lif_step,
    synop_nn_plif_effective_betas, synop_nn_plif_new, synop_nn_plif_step,
    synop_nn_spikformer_forward, synop_nn_spikformer_new, synop_nn_stdp_synapse_copy_weight,
    synop_nn_stdp_synapse_new, synop_nn_stdp_synapse_update,
};

pub use world_data::{
    synop_nn_action_dynamics_new, synop_nn_action_dynamics_step, synop_nn_action_head_forward,
    synop_nn_action_head_new, synop_nn_data_loader_collect_batch,
    synop_nn_data_loader_count_batches, synop_nn_data_loader_new, synop_nn_tensor_dataset_get,
    synop_nn_tensor_dataset_len, synop_nn_tensor_dataset_new,
};

pub use catalog_spatial::{
    synop_nn_audiovisual_sync_forward, synop_nn_audiovisual_sync_new,
    synop_nn_axial_attn_forward_2d, synop_nn_axial_attn_forward_3d, synop_nn_axial_attn_new,
    synop_nn_catalog, synop_nn_causal_conv3d_forward, synop_nn_causal_conv3d_new,
    synop_nn_conv_transpose1d_forward, synop_nn_conv_transpose1d_new, synop_nn_ipa_forward,
    synop_nn_ipa_new, synop_nn_mmdit_block_forward, synop_nn_mmdit_block_new,
    synop_nn_snake_activation_forward, synop_nn_snake_activation_new,
    synop_nn_swin_window_attn_forward, synop_nn_swin_window_attn_new,
    synop_nn_triangle_attn_forward, synop_nn_triangle_attn_new, synop_nn_triangle_mult_forward,
    synop_nn_triangle_mult_new,
};

pub use multimodal_deform::{
    SynopNnConvTranspose3dHandle, SynopNnMsDeformAttnHandle, SynopNnPatchEmbed3dHandle,
    SynopNnSinusoidalTimestepEmbedHandle, SynopNnUnpatchify3dHandle, synop_nn_cfg_combine,
    synop_nn_conv_transpose3d_forward, synop_nn_conv_transpose3d_free,
    synop_nn_conv_transpose3d_new, synop_nn_fape_loss, synop_nn_ms_deform_attn_forward,
    synop_nn_ms_deform_attn_free, synop_nn_ms_deform_attn_new, synop_nn_patch_embed3d_forward,
    synop_nn_patch_embed3d_free, synop_nn_patch_embed3d_new,
    synop_nn_sinusoidal_timestep_embed_forward, synop_nn_sinusoidal_timestep_embed_free,
    synop_nn_sinusoidal_timestep_embed_new, synop_nn_unpatchify3d_forward,
    synop_nn_unpatchify3d_free, synop_nn_unpatchify3d_new,
};

pub use looped_diffusion::{synop_latent_cycle_shift_frames, synop_rtc_blend_prefix_inpaint};
