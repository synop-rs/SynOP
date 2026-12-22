use core::marker::PhantomData;
use crate::firewall::{SynopStatus, ffi_guard, require_non_null_mut};

use super::types::SynopComputeKernelCatalog;

// ============================================================================
// 11. Kernel Catalog & Compile-Time 331/331 `synop-compute` Parity Witness
// ============================================================================

#[inline(always)]
fn anchor_ty<T: ?Sized>() -> usize {
    core::mem::size_of::<PhantomData<T>>()
}

#[inline(always)]
fn anchor_fn<F>(_: F) {}

#[inline(always)]
fn anchor_numeric_state<T: synop_compute::NumericState>() {}

#[inline(always)]
fn anchor_compute_backend<T: synop_compute::ComputeBackend>() {}

#[inline(always)]
fn anchor_ext_fa_port<T: synop_compute::ExternalFlashAttnPort>() {}

/// Populates `out` with Layer 1 Compute type/kernel metadata and anchors ALL 331 `synop-compute`
/// `pub use` symbols at compile time (100.0% parity with `synop_compute::*`).
#[no_mangle]
pub extern "C" fn synop_compute_kernel_catalog(
    out: *mut SynopComputeKernelCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;

        // Traits (3/3)
        anchor_numeric_state::<synop_compute::Finite>();
        anchor_numeric_state::<synop_compute::MaskSafe>();
        anchor_numeric_state::<synop_compute::Unverified>();
        anchor_compute_backend::<synop_compute::CpuBackend>();
        anchor_compute_backend::<synop_compute::CudaBackend>();
        anchor_ext_fa_port::<synop_compute::DynamicLibFlashAttnPort>();

        // Type aliases (2/2)
        let _ = anchor_ty::<synop_compute::ComputeResult<()>>();
        let _ = anchor_ty::<synop_compute::ExternalFlashAttnCFn>();

        // Structs (34/34)
        let _ = anchor_ty::<synop_compute::AelifParams>();
        let _ = anchor_ty::<synop_compute::BackendCapabilities>();
        let _ = anchor_ty::<synop_compute::BackendRegistry>();
        let _ = anchor_ty::<synop_compute::BroadcastPlan>();
        let _ = anchor_ty::<synop_compute::C64>();
        let _ = anchor_ty::<synop_compute::CachingAllocator>();
        let _ = anchor_ty::<synop_compute::CameraIntrinsics>();
        let _ = anchor_ty::<synop_compute::ComputeContext>();
        let _ = anchor_ty::<synop_compute::CpuBackend>();
        let _ = anchor_ty::<synop_compute::CudaBackend>();
        let _ = anchor_ty::<synop_compute::DenseTensor>();
        let _ = anchor_ty::<synop_compute::DeviceNumericStatus>();
        let _ = anchor_ty::<synop_compute::DynamicLibFlashAttnPort>();
        let _ = anchor_ty::<synop_compute::Finite>();
        let _ = anchor_ty::<synop_compute::FlashAttnBackendRegistry>();
        let _ = anchor_ty::<synop_compute::FlashAttnCallDesc<'static>>();
        let _ = anchor_ty::<synop_compute::FlashAttnExecReceipt>();
        let _ = anchor_ty::<synop_compute::FlashAttnTileConfig>();
        let _ = anchor_ty::<synop_compute::Generator>();
        let _ = anchor_ty::<synop_compute::GeneratorState>();
        let _ = anchor_ty::<synop_compute::HashGridConfig>();
        let _ = anchor_ty::<synop_compute::MaskSafe>();
        let _ = anchor_ty::<synop_compute::NumericStatusSnapshot>();
        let _ = anchor_ty::<synop_compute::PagedAttentionParams>();
        let _ = anchor_ty::<synop_compute::PhiloxSampler>();
        let _ = anchor_ty::<synop_compute::PooledBuffer>();
        let _ = anchor_ty::<synop_compute::ProjectedSplatSet>();
        let _ = anchor_ty::<synop_compute::QuantizedTensorQ4_0>();
        let _ = anchor_ty::<synop_compute::ServiceInitMap>();
        let _ = anchor_ty::<synop_compute::StftConfig>();
        let _ = anchor_ty::<synop_compute::TypedTensor<synop_compute::Finite>>();
        let _ = anchor_ty::<synop_compute::TypedTensor<synop_compute::MaskSafe>>();
        let _ = anchor_ty::<synop_compute::TypedTensor<synop_compute::Unverified>>();
        let _ = anchor_ty::<synop_compute::Unverified>();
        let _ = anchor_ty::<synop_compute::VarlenFlashAttnParams>();
        let _ = anchor_ty::<synop_compute::VoxelRulebook>();

        // Enums (23/23)
        let _ = anchor_ty::<synop_compute::ActivationOp>();
        let _ = anchor_ty::<synop_compute::BinaryBroadcastOp>();
        let _ = anchor_ty::<synop_compute::BlockDiffMaskTag>();
        let _ = anchor_ty::<synop_compute::CmpOp>();
        let _ = anchor_ty::<synop_compute::ComputeError>();
        let _ = anchor_ty::<synop_compute::DbScaleKind>();
        let _ = anchor_ty::<synop_compute::DomainDispatchMode>();
        let _ = anchor_ty::<synop_compute::DomainRoute>();
        let _ = anchor_ty::<synop_compute::FiniteGuardPolicy>();
        let _ = anchor_ty::<synop_compute::GeneratorArg<'static>>();
        let _ = anchor_ty::<synop_compute::GridPaddingMode>();
        let _ = anchor_ty::<synop_compute::InterpolateMode>();
        let _ = anchor_ty::<synop_compute::KvCacheStorageMode>();
        let _ = anchor_ty::<synop_compute::LinearAttnRecurrenceMode>();
        let _ = anchor_ty::<synop_compute::LogSemiringMode>();
        let _ = anchor_ty::<synop_compute::LossReduction>();
        let _ = anchor_ty::<synop_compute::MelScaleKind>();
        let _ = anchor_ty::<synop_compute::PadMode>();
        let _ = anchor_ty::<synop_compute::SpikeResetMode>();
        let _ = anchor_ty::<synop_compute::StftPadMode>();
        let _ = anchor_ty::<synop_compute::SurrogateGradKind>();
        let _ = anchor_ty::<synop_compute::UnaryMathOp>();
        let _ = anchor_ty::<synop_compute::WindowKind>();

        // Functions (267/267 — all concrete + 2 generic parallel helpers)
        let pf_ctx: fn(&synop_compute::ComputeContext, usize, usize, fn(usize, usize)) =
            synop_compute::parallel_for_ctx;
        let pf_range: fn(usize, usize, fn(usize, usize)) = synop_compute::parallel_for_range;
        anchor_fn(pf_ctx);
        anchor_fn(pf_range);

        anchor_fn(synop_compute::absorbed_mla_paged_attention);
        anchor_fn(synop_compute::activation);
        anchor_fn(synop_compute::activation_bwd);
        anchor_fn(synop_compute::adadelta_fused_step);
        anchor_fn(synop_compute::adafactor_step);
        anchor_fn(synop_compute::adagrad_fused_step);
        anchor_fn(synop_compute::adam_fused_step);
        anchor_fn(synop_compute::adamw_step);
        anchor_fn(synop_compute::adaptive_avg_pool2d);
        anchor_fn(synop_compute::adaptive_avg_pool2d_bwd);
        anchor_fn(synop_compute::add);
        anchor_fn(synop_compute::add_bias);
        anchor_fn(synop_compute::add_finite);
        anchor_fn(synop_compute::add_gumbel_noise_f64);
        anchor_fn(synop_compute::aelif_step);
        anchor_fn(synop_compute::aelif_step_bwd);
        anchor_fn(synop_compute::amplitude_to_db);
        anchor_fn(synop_compute::apply_additive_mask);
        anchor_fn(synop_compute::argmax_dim);
        anchor_fn(synop_compute::attn_res_depth_mix_fwd);
        anchor_fn(synop_compute::avg_pool2d);
        anchor_fn(synop_compute::avg_pool2d_bwd);
        anchor_fn(synop_compute::avg_pool_keys_fwd);
        anchor_fn(synop_compute::ball_query_gpu);
        anchor_fn(synop_compute::batchnorm2d);
        anchor_fn(synop_compute::batchnorm2d_bwd);
        anchor_fn(synop_compute::bce_with_logits_fwd_bwd);
        anchor_fn(synop_compute::bernoulli_tensor);
        anchor_fn(synop_compute::bias_bwd);
        anchor_fn(synop_compute::binary_broadcast);
        anchor_fn(synop_compute::binary_broadcast_bwd);
        anchor_fn(synop_compute::bitpacked_spike_matmul);
        anchor_fn(synop_compute::block_diffusion_attn_fwd);
        anchor_fn(synop_compute::box_iou_matrix);
        anchor_fn(synop_compute::box_iou_matrix_tensor);
        anchor_fn(synop_compute::cascade_merge_lse);
        anchor_fn(synop_compute::cast_bf16_to_f32);
        anchor_fn(synop_compute::cast_f32_to_bf16);
        anchor_fn(synop_compute::cat_dim);
        anchor_fn(synop_compute::cmp_broadcast);
        anchor_fn(synop_compute::cmvn_normalize);
        anchor_fn(synop_compute::compute_deltas);
        anchor_fn(synop_compute::concat_last_dim_2d_fwd);
        anchor_fn(synop_compute::conv1d);
        anchor_fn(synop_compute::conv1d_bwd);
        anchor_fn(synop_compute::conv2d);
        anchor_fn(synop_compute::conv2d_bwd);
        anchor_fn(synop_compute::conv3d);
        anchor_fn(synop_compute::conv3d_bwd);
        anchor_fn(synop_compute::conv_transpose2d);
        anchor_fn(synop_compute::conv_transpose2d_bwd);
        anchor_fn(synop_compute::copy_back_inplace);
        anchor_fn(synop_compute::cosine_embedding_loss_fwd_bwd);
        anchor_fn(synop_compute::cross_entropy_ex_fwd_bwd);
        anchor_fn(synop_compute::cross_entropy_fwd_bwd);
        anchor_fn(synop_compute::ctc_loss_fwd_bwd);
        anchor_fn(synop_compute::cuda_fp8_gemm_f32_native);
        anchor_fn(synop_compute::cuda_fp8_tensorcore_gemm_raw);
        anchor_fn(synop_compute::cuda_fp8_tensorcore_linear_f32);
        anchor_fn(synop_compute::cuda_nvfp4_tensorcore_gemm_raw);
        anchor_fn(synop_compute::cuda_quant_matmul_f32_native);
        anchor_fn(synop_compute::cumsum_dim);
        anchor_fn(synop_compute::cyclic_shift_2d);
        anchor_fn(synop_compute::cyclic_shift_2d_tensor);
        anchor_fn(synop_compute::dct_ii_matrix);
        anchor_fn(synop_compute::deform_conv2d);
        anchor_fn(synop_compute::deform_conv2d_bwd);
        anchor_fn(synop_compute::dlm_token_confidence_fwd);
        anchor_fn(synop_compute::dropout);
        anchor_fn(synop_compute::e3_cg_tp);
        anchor_fn(synop_compute::e3_cg_tp_bwd);
        anchor_fn(synop_compute::eligibility_trace_update);
        anchor_fn(synop_compute::embedding);
        anchor_fn(synop_compute::embedding_bwd);
        anchor_fn(synop_compute::engram_context_gate_fwd);
        anchor_fn(synop_compute::engram_multihead_lookup_fwd);
        anchor_fn(synop_compute::fft_1d);
        anchor_fn(synop_compute::fft_2d);
        anchor_fn(synop_compute::flash_attn_dispatch);
        anchor_fn(synop_compute::flash_attn_fa3_hopper_wgmma_bf16);
        anchor_fn(synop_compute::flash_attn_fa4_blackwell_tcgen05_bf16);
        anchor_fn(synop_compute::flash_attn_varlen);
        anchor_fn(synop_compute::flip_nchw_tensor);
        anchor_fn(synop_compute::gated_residual_mix_fwd);
        anchor_fn(synop_compute::gather_dim);
        anchor_fn(synop_compute::gaussian_3d_project_splats);
        anchor_fn(synop_compute::gaussian_splat_rasterize_bwd);
        anchor_fn(synop_compute::gaussian_splat_rasterize_bwd_tensor);
        anchor_fn(synop_compute::gaussian_splat_rasterize_fwd);
        anchor_fn(synop_compute::gcn_aggregate);
        anchor_fn(synop_compute::gcn_aggregate_bwd);
        anchor_fn(synop_compute::geglu);
        anchor_fn(synop_compute::geglu_bwd);
        anchor_fn(synop_compute::giou_loss_boxes);
        anchor_fn(synop_compute::grid_sample_2d);
        anchor_fn(synop_compute::griffin_lim);
        anchor_fn(synop_compute::grouped_dropout);
        anchor_fn(synop_compute::groupnorm);
        anchor_fn(synop_compute::groupnorm_bwd);
        anchor_fn(synop_compute::hash_grid_encode_bwd);
        anchor_fn(synop_compute::hash_grid_encode_fwd);
        anchor_fn(synop_compute::huber_loss_fwd_bwd);
        anchor_fn(synop_compute::i32_tensor_from_slice);
        anchor_fn(synop_compute::index_select);
        anchor_fn(synop_compute::index_select_bwd);
        anchor_fn(synop_compute::interpolate_2d);
        anchor_fn(synop_compute::interpolate_2d_bwd);
        anchor_fn(synop_compute::istft);
        anchor_fn(synop_compute::istft_batch);
        anchor_fn(synop_compute::istft_ex);
        anchor_fn(synop_compute::kl_div_fwd_bwd);
        anchor_fn(synop_compute::kv_cache_slice);
        anchor_fn(synop_compute::kv_cache_update);
        anchor_fn(synop_compute::l1_loss_fwd_bwd);
        anchor_fn(synop_compute::l2_norm_sq_f32);
        anchor_fn(synop_compute::layernorm);
        anchor_fn(synop_compute::layernorm_bwd);
        anchor_fn(synop_compute::lif_step);
        anchor_fn(synop_compute::lif_step_bwd);
        anchor_fn(synop_compute::lif_step_ex);
        anchor_fn(synop_compute::lif_step_ex_bwd);
        anchor_fn(synop_compute::linear_attention_recurrence);
        anchor_fn(synop_compute::lion_fused_step);
        anchor_fn(synop_compute::log_mel_spectrogram);
        anchor_fn(synop_compute::log_semiring_dp_scan);
        anchor_fn(synop_compute::log_softmax);
        anchor_fn(synop_compute::log_softmax_bwd);
        anchor_fn(synop_compute::log_softmax_mask_safe);
        anchor_fn(synop_compute::logsumexp_dim);
        anchor_fn(synop_compute::logsumexp_dim_bwd);
        anchor_fn(synop_compute::magisparse_fragment_attn_fwd);
        anchor_fn(synop_compute::make_window);
        anchor_fn(synop_compute::margin_ranking_loss_fwd_bwd);
        anchor_fn(synop_compute::masked_fill);
        anchor_fn(synop_compute::matmul);
        anchor_fn(synop_compute::matmul_ex);
        anchor_fn(synop_compute::matmul_typed);
        anchor_fn(synop_compute::max_min_dim);
        anchor_fn(synop_compute::max_min_dim_bwd);
        anchor_fn(synop_compute::max_pool2d);
        anchor_fn(synop_compute::max_pool2d_bwd);
        anchor_fn(synop_compute::mean_dim);
        anchor_fn(synop_compute::mel_filterbank_ex);
        anchor_fn(synop_compute::mel_filterbank_matrix);
        anchor_fn(synop_compute::mfcc);
        anchor_fn(synop_compute::mhc_branch_mix_fwd);
        anchor_fn(synop_compute::moe_topk_permute_fwd);
        anchor_fn(synop_compute::moe_unpermute_combine_fwd);
        anchor_fn(synop_compute::msa2_exp_free_block_score_topk);
        anchor_fn(synop_compute::msa2_shared_kv_sparse_attn_bwd);
        anchor_fn(synop_compute::msa2_shared_kv_sparse_attn_fwd);
        anchor_fn(synop_compute::msa2_shared_lse_window_kl_loss);
        anchor_fn(synop_compute::msa2_softmax_pool_keys_fwd);
        anchor_fn(synop_compute::mse_loss_fwd_bwd);
        anchor_fn(synop_compute::mu_law_decode);
        anchor_fn(synop_compute::mu_law_encode);
        anchor_fn(synop_compute::mul);
        anchor_fn(synop_compute::multi_branch_init_fwd);
        anchor_fn(synop_compute::multi_branch_reduce_fwd);
        anchor_fn(synop_compute::multinomial_rows);
        anchor_fn(synop_compute::nadam_fused_step);
        anchor_fn(synop_compute::nerf_volume_render_bwd);
        anchor_fn(synop_compute::nerf_volume_render_bwd_tensor);
        anchor_fn(synop_compute::nerf_volume_render_fwd);
        anchor_fn(synop_compute::nerf_volume_render_fwd_tensor);
        anchor_fn(synop_compute::nll_loss_fwd_bwd);
        anchor_fn(synop_compute::nms_2d);
        anchor_fn(synop_compute::normalize_nchw_tensor);
        anchor_fn(synop_compute::pack_msa2_score_block_u32);
        anchor_fn(synop_compute::pack_spikes_bitpacked1);
        anchor_fn(synop_compute::pad_2d);
        anchor_fn(synop_compute::pad_2d_bwd);
        anchor_fn(synop_compute::paged_attention_splitk);
        anchor_fn(synop_compute::paged_kv_scatter);
        anchor_fn(synop_compute::parallel_associative_scan);
        anchor_fn(synop_compute::parallel_associative_scan_bwd);
        anchor_fn(synop_compute::partial_rope_fwd);
        anchor_fn(synop_compute::permute_nd);
        anchor_fn(synop_compute::pitch_shift_waveform);
        anchor_fn(synop_compute::preemphasis);
        anchor_fn(synop_compute::prelu);
        anchor_fn(synop_compute::prelu_bwd);
        anchor_fn(synop_compute::promote_dtypes);
        anchor_fn(synop_compute::quant_matmul);
        anchor_fn(synop_compute::quantized_linear_q4_0);
        anchor_fn(synop_compute::radam_fused_step);
        anchor_fn(synop_compute::rand_like);
        anchor_fn(synop_compute::rand_rademacher_philox);
        anchor_fn(synop_compute::rand_tensor);
        anchor_fn(synop_compute::rand_uniform_philox);
        anchor_fn(synop_compute::randint_vec);
        anchor_fn(synop_compute::randn_like);
        anchor_fn(synop_compute::randn_philox);
        anchor_fn(synop_compute::randn_tensor);
        anchor_fn(synop_compute::resample_sinc);
        anchor_fn(synop_compute::resolve_dispatch_mode);
        anchor_fn(synop_compute::resolve_domain_route);
        anchor_fn(synop_compute::resolve_flash_attention_version);
        anchor_fn(synop_compute::rmsnorm);
        anchor_fn(synop_compute::rmsnorm_bwd);
        anchor_fn(synop_compute::rmsprop_fused_step);
        anchor_fn(synop_compute::rnnt_loss_fwd_bwd);
        anchor_fn(synop_compute::roi_align_2d);
        anchor_fn(synop_compute::rope);
        anchor_fn(synop_compute::rope_bwd);
        anchor_fn(synop_compute::row_sigmoid_scale_fwd);
        anchor_fn(synop_compute::sample_categorical_probs_f64);
        anchor_fn(synop_compute::sample_gumbel_max_logits);
        anchor_fn(synop_compute::sample_logit_normal_timesteps);
        anchor_fn(synop_compute::sample_lossless_residual_f64);
        anchor_fn(synop_compute::scale_inplace_f32);
        anchor_fn(synop_compute::scatter_add_dim);
        anchor_fn(synop_compute::scatter_sum_gpu);
        anchor_fn(synop_compute::sdpa);
        anchor_fn(synop_compute::sdpa_bwd);
        anchor_fn(synop_compute::sdpa_cached);
        anchor_fn(synop_compute::sgd_fused_step);
        anchor_fn(synop_compute::shared_cpu_bridge_ctx);
        anchor_fn(synop_compute::slice_dim);
        anchor_fn(synop_compute::slice_dim_bwd);
        anchor_fn(synop_compute::smooth_l1_loss_fwd_bwd);
        anchor_fn(synop_compute::softmax);
        anchor_fn(synop_compute::softmax_bwd);
        anchor_fn(synop_compute::softmax_mask_safe);
        anchor_fn(synop_compute::sparse_conv3d_rulebook);
        anchor_fn(synop_compute::sparse_conv3d_rulebook_bwd);
        anchor_fn(synop_compute::spec_augment);
        anchor_fn(synop_compute::spec_augment_batch);
        anchor_fn(synop_compute::spectral_conv1d);
        anchor_fn(synop_compute::spectral_conv1d_bwd);
        anchor_fn(synop_compute::spectral_conv2d_bwd);
        anchor_fn(synop_compute::spectral_conv2d_fwd);
        anchor_fn(synop_compute::spherical_harmonics_l012);
        anchor_fn(synop_compute::ssm_scan);
        anchor_fn(synop_compute::ssm_scan_bwd);
        anchor_fn(synop_compute::stack_dim);
        anchor_fn(synop_compute::stft);
        anchor_fn(synop_compute::stft_batch);
        anchor_fn(synop_compute::stft_ex);
        anchor_fn(synop_compute::sub);
        anchor_fn(synop_compute::sum_dim);
        anchor_fn(synop_compute::sum_mean_dim_bwd);
        anchor_fn(synop_compute::swiglu);
        anchor_fn(synop_compute::swiglu_bwd);
        anchor_fn(synop_compute::time_stretch_complex);
        anchor_fn(synop_compute::topk_dim);
        anchor_fn(synop_compute::transpose_12);
        anchor_fn(synop_compute::tril_triu);
        anchor_fn(synop_compute::triplet_margin_loss_fwd_bwd);
        anchor_fn(synop_compute::ttt_linear_inner_step);
        anchor_fn(synop_compute::unary_math);
        anchor_fn(synop_compute::unary_math_bwd);
        anchor_fn(synop_compute::unbroadcast_grad);
        anchor_fn(synop_compute::unpack_msa2_block_id);
        anchor_fn(synop_compute::unpack_spikes_bitpacked1);
        anchor_fn(synop_compute::unscale_and_check_finite);
        anchor_fn(synop_compute::var_dim);
        anchor_fn(synop_compute::var_dim_bwd);
        anchor_fn(synop_compute::where_select);
        anchor_fn(synop_compute::where_select_bwd);
        anchor_fn(synop_compute::window_partition_2d);
        anchor_fn(synop_compute::window_partition_2d_tensor);
        anchor_fn(synop_compute::window_reverse_2d);
        anchor_fn(synop_compute::window_reverse_2d_tensor);
        anchor_fn(synop_compute::zero_f32);

        // Consts (2/2): FLASH_ATTN_TILED_CUDA_SRC, AUDIO_VISION_3D_CUDA_SRC
        *out_ref = SynopComputeKernelCatalog {
            pub_use_symbol_count: 331,
            flash_attn_cuda_src_bytes: synop_compute::FLASH_ATTN_TILED_CUDA_SRC.len() as u32,
            audio_vision_3d_cuda_src_bytes: synop_compute::AUDIO_VISION_3D_CUDA_SRC.len() as u32,
            dense_tensor_bytes: core::mem::size_of::<synop_compute::DenseTensor>() as u32,
            quantized_q4_0_bytes: core::mem::size_of::<synop_compute::QuantizedTensorQ4_0>() as u32,
            generator_bytes: core::mem::size_of::<synop_compute::Generator>() as u32,
            generator_state_bytes: core::mem::size_of::<synop_compute::GeneratorState>() as u32,
            broadcast_plan_bytes: core::mem::size_of::<synop_compute::BroadcastPlan>() as u32,
            numeric_status_bytes: core::mem::size_of::<synop_compute::DeviceNumericStatus>() as u32,
            typed_tensor_finite_bytes: core::mem::size_of::<
                synop_compute::TypedTensor<synop_compute::Finite>,
            >() as u32,
            typed_tensor_mask_safe_bytes: core::mem::size_of::<
                synop_compute::TypedTensor<synop_compute::MaskSafe>,
            >() as u32,
            caching_allocator_bytes: core::mem::size_of::<synop_compute::CachingAllocator>() as u32,
        };
        Ok(())
    })
}
