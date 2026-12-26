//! Node-API v9 bindings for SynOP Layer 1 Compute Engine (`synop-compute`).

mod helpers;
mod core_ops;
mod attention_fused;
mod result_types_and_nn;
mod llm_sparse_attn;
mod scientific_losses;
mod rng_and_bwd;
mod bwd_spatial_snn;
mod optimizers_catalog;
mod quant_fp8_fused;
mod hybrid_loop_ops;
mod multimodal_frontier;
mod cutlass_evt_subcubic;

pub use core_ops::{
    NativeGenerator, compute_promote_dtypes, compute_resolve_flash_attn_version,
    ComputeDispatchInfo, compute_resolve_dispatch, compute_add, compute_sub, compute_mul,
    compute_matmul, compute_softmax, compute_log_softmax, compute_rmsnorm, compute_layernorm,
    compute_groupnorm, compute_swiglu, compute_geglu, compute_activation, compute_unary_math,
    compute_sum_dim, compute_mean_dim, compute_var_dim, compute_argmax_dim, compute_cat_dim,
    compute_stack_dim, compute_slice_dim, compute_permute_nd, compute_cumsum_dim,
    compute_logsumexp_dim, compute_where_select, compute_masked_fill, compute_tril_triu,
    compute_topk_dim, compute_sdpa,
};
pub use attention_fused::{
    NativeFlashAttnDispatchResult, compute_flash_attn_dispatch, compute_rope, compute_conv1d,
    compute_conv2d, compute_max_pool2d, compute_avg_pool2d, compute_adaptive_avg_pool2d,
    compute_ssm_scan, compute_parallel_associative_scan, compute_lif_step_ex, compute_aelif_step,
    compute_quantized_linear_q4_0, NativeLossGradResult, compute_cross_entropy_fwd_bwd,
    compute_mse_loss_fwd_bwd, compute_huber_loss_fwd_bwd, compute_kl_div_fwd_bwd,
    compute_activation_bwd, compute_softmax_bwd, compute_rmsnorm_bwd, compute_swiglu_bwd,
    compute_adamw_step, compute_sgd_fused_step, compute_lion_fused_step, compute_rand_rademacher,
    compute_parallel_sum_squares,
};
pub use result_types_and_nn::{
    NativePairLossGradResult, NativeTripletLossGradResult, NativeBitpackedSpikeMatmulResult,
    NativeConvBwdResult, NativeLifStepExBwdResult, FftComplexResult, LogSemiringDpScanResult,
    SampleGumbelMaxResult, Msa2WindowKlLossResult, EligibilityTraceUpdateResult,
    compute_resolve_flash_attention_version, compute_resolve_compute_dispatch,
    compute_rand_rademacher_philox, compute_conv3d, compute_conv_transpose2d,
    compute_deform_conv2d, compute_batchnorm2d, compute_prelu, compute_embedding,
    compute_add_bias, compute_dropout, compute_lif_step, compute_binary_broadcast,
    compute_cmp_broadcast, compute_index_select, compute_gather_dim, compute_scatter_add_dim,
    compute_max_min_dim, compute_transpose_12, compute_interpolate_2d, compute_pad_2d,
    compute_grouped_dropout, compute_cast_f32_to_bf16, compute_cast_bf16_to_f32,
    compute_matmul_ex, compute_matmul_typed, compute_quant_matmul, compute_l2_norm_sq_f32,
    compute_zero_f32, compute_scale_inplace_f32, compute_unscale_and_check_finite,
    compute_unbroadcast_grad, compute_copy_back_inplace, compute_i32_tensor_from_slice,
};
pub use llm_sparse_attn::{
    compute_partial_rope_fwd, compute_kv_cache_update, compute_kv_cache_slice,
    compute_sdpa_cached, compute_flash_attn_varlen, compute_linear_attention_recurrence,
    compute_paged_kv_scatter, compute_paged_attention_splitk,
    compute_absorbed_mla_paged_attention, compute_cascade_merge_lse,
    compute_block_diffusion_attn_fwd, compute_dlm_token_confidence_fwd,
    compute_engram_multihead_lookup_fwd, compute_engram_context_gate_fwd,
    compute_attn_res_depth_mix_fwd, compute_avg_pool_keys_fwd, compute_concat_last_dim_2d_fwd,
    compute_row_sigmoid_scale_fwd, compute_multi_branch_init_fwd,
    compute_multi_branch_reduce_fwd, compute_gated_residual_mix_fwd, compute_mhc_branch_mix_fwd,
    compute_moe_topk_permute, compute_moe_unpermute_combine, compute_msa2_softmax_pool_keys_fwd,
    compute_msa2_exp_free_block_score_topk, compute_msa2_shared_lse_window_kl_loss,
    compute_msa2_shared_kv_sparse_attn_fwd, compute_msa2_shared_kv_sparse_attn_bwd,
    compute_magisparse_fragment_attn_fwd, compute_pack_msa2_score_block_u32,
    compute_unpack_msa2_block_id,
};
pub use scientific_losses::{
    compute_fft_1d, compute_fft_2d, compute_make_window, compute_spectral_conv1d,
    compute_spectral_conv2d, compute_spherical_harmonics_l012, compute_e3_cg_tp,
    compute_gcn_aggregate, compute_ttt_linear_inner_step, compute_log_semiring_dp_scan,
    compute_pack_spikes_bitpacked1, compute_unpack_spikes_bitpacked1,
    compute_bitpacked_spike_matmul, compute_eligibility_trace_update,
    compute_sparse_conv3d_rulebook, compute_sparse_conv3d_rulebook_bwd,
    compute_nerf_volume_render_bwd_tensor, compute_ball_query_gpu, compute_scatter_sum_gpu,
    compute_ctc_loss_fwd_bwd, compute_triplet_margin_loss_fwd_bwd, compute_l1_loss_fwd_bwd,
    compute_bce_with_logits_fwd_bwd, compute_nll_loss_fwd_bwd, compute_cross_entropy_ex_fwd_bwd,
    compute_smooth_l1_loss_fwd_bwd, compute_cosine_embedding_loss_fwd_bwd,
    compute_margin_ranking_loss_fwd_bwd,
};
pub use rng_and_bwd::{
    compute_multinomial_rows, compute_add_gumbel_noise, compute_rand_uniform_philox,
    compute_randn_philox, compute_rand_like, compute_randn_like, compute_randint_vec,
    compute_sample_categorical_probs_f64, compute_sample_gumbel_max_logits,
    compute_sample_lossless_residual_f64, compute_sample_logit_normal_timesteps,
    compute_unary_math_bwd, compute_binary_broadcast_bwd, compute_log_softmax_bwd,
    compute_logsumexp_dim_bwd, compute_layernorm_bwd, compute_groupnorm_bwd,
    compute_batchnorm2d_bwd, compute_geglu_bwd, compute_prelu_bwd, compute_bias_bwd,
    compute_rope_bwd, compute_sum_mean_dim_bwd, compute_var_dim_bwd, compute_max_min_dim_bwd,
    compute_slice_dim_bwd, compute_index_select_bwd, compute_where_select_bwd,
    compute_ssm_scan_bwd, compute_sdpa_bwd, compute_embedding_bwd, compute_conv1d_bwd,
    compute_conv2d_bwd,
};
pub use bwd_spatial_snn::{
    compute_conv3d_bwd, compute_conv_transpose2d_bwd, compute_deform_conv2d_bwd,
    compute_max_pool2d_bwd, compute_avg_pool2d_bwd, compute_adaptive_avg_pool2d_bwd,
    compute_interpolate_2d_bwd, compute_pad_2d_bwd, compute_spectral_conv1d_bwd,
    compute_spectral_conv2d_bwd, compute_e3_cg_tp_bwd, compute_gcn_aggregate_bwd,
    compute_lif_step_bwd, compute_lif_step_ex_bwd, compute_aelif_step_bwd,
    compute_parallel_associative_scan_bwd,
};
pub use optimizers_catalog::{
    compute_adam_fused_step, compute_rmsprop_fused_step, compute_adagrad_fused_step,
    compute_adadelta_fused_step, compute_nadam_fused_step, compute_radam_fused_step,
    compute_adafactor_step, ComputeKernelCatalog, NumericStatusInfo,
    compute_numeric_status_snapshot, compute_numeric_status_clear, compute_causal_mask_f32,
    compute_softmax_mask_safe, compute_assert_finite, compute_kernel_catalog,
};
pub use quant_fp8_fused::{
    compute_quantize_fp8_e4m3, compute_quantize_fp8_e5m2, compute_fp8_scaled_linear,
    compute_fused_residual_rmsnorm, compute_fused_silu_mul, compute_gguf_pack_q4_0,
    compute_gguf_pack_q8_0, compute_gguf_pack_q4_k, compute_gguf_pack_q6_k, compute_gguf_linear,
    compute_group_int4_pack, compute_group_int4_linear,
};
pub use hybrid_loop_ops::{
    compute_gated_deltaproduct_recurrence, compute_adaln_rmsnorm,
    compute_adaptive_delta_state_update,
};
pub use multimodal_frontier::{
    TdtGreedyDecodeResult, compute_radial_spatiotemporal_attn,
    compute_svg2_semantic_block_sparse_attn, compute_sage_smooth_quant_attn,
    compute_tdt_transducer_forward_loss, compute_tdt_greedy_decode,
    compute_fast_dct_action_encode, compute_fast_dct_action_decode,
};
pub use cutlass_evt_subcubic::{
    SubCubicPlanInfo, compute_cute_swizzle_offset, compute_evt_matmul,
    compute_subcubic_select_plan, compute_subcubic_matmul, compute_subcubic_matmul_swiglu_fused,
};
