//! # `synop-compute`
//!
//! SynOP v1.3 L1 Compute Engine:
//! - [`allocator`]: Device-agnostic power-of-two `CachingAllocator` + RAII `PooledBuffer`
//! - [`tensor`]: `ComputeContext` (stream + caching allocator + cached `CudaBlasService` + NVRTC cache) & `DenseTensor`
//! - [`kernels`]: Multi-core AVX2+FMA CPU kernels & fused CUDA NVRTC / `cuBLASLt` GPU kernels
//! - [`ops`]: `synop-opschema`-validated `rmsnorm`, `rope`, `softmax`, `swiglu`, `add`, `matmul`, `sdpa`

/// Ensures one or more `&DenseTensor` arguments are contiguous with zero storage offset
/// (zero-allocation `Cow::Borrowed` when already contiguous) and shadows each as `&DenseTensor`.
#[allow(unused_macros)]
macro_rules! ensure_contiguous {
    ($ctx:expr, $($t:ident),+ $(,)?) => {
        $(
            let $t = $t.as_contiguous($ctx)?;
            let $t: &$crate::tensor::DenseTensor = $t.as_ref();
        )+
    };
}

/// Ensures one or more `Option<&DenseTensor>` arguments are contiguous with zero storage offset.
#[allow(unused_macros)]
macro_rules! ensure_contiguous_opt {
    ($ctx:expr, $($t:ident),+ $(,)?) => {
        $(
            let $t = match $t {
                Some(__v) => Some(__v.as_contiguous($ctx)?),
                None => None,
            };
            let $t: Option<&$crate::tensor::DenseTensor> = $t.as_deref();
        )+
    };
}

/// Ensures every element of a `&[&DenseTensor]` slice is contiguous with zero storage offset.
#[allow(unused_macros)]
macro_rules! ensure_contiguous_slice {
    ($ctx:expr, $xs:ident) => {
        let __contig_owned: Vec<std::borrow::Cow<'_, $crate::tensor::DenseTensor>> = $xs
            .iter()
            .map(|__t| __t.as_contiguous($ctx))
            .collect::<$crate::tensor::ComputeResult<Vec<_>>>()?;
        let __contig_refs: Vec<&$crate::tensor::DenseTensor> =
            __contig_owned.iter().map(|__c| __c.as_ref()).collect();
        let $xs: &[&$crate::tensor::DenseTensor] = __contig_refs.as_slice();
    };
}

/// Rejects non-contiguous / offset `&mut DenseTensor` targets in in-place kernels instead of
/// silently scribbling from offset 0.
#[allow(unused_macros)]
macro_rules! ensure_contiguous_mut {
    ($($t:ident),+ $(,)?) => {
        $(
            if !$t.is_contiguous() {
                return Err($crate::tensor::ComputeError::InvalidArgument(concat!(
                    "in-place op requires contiguous zero-offset mutable tensor: ",
                    stringify!($t),
                )));
            }
        )+
    };
}

/// Rejects non-contiguous / offset `Option<&mut DenseTensor>` targets in in-place kernels.
#[allow(unused_macros)]
macro_rules! ensure_contiguous_opt_mut {
    ($($t:ident),+ $(,)?) => {
        $(
            if let Some(ref __v) = $t {
                if !__v.is_contiguous() {
                    return Err($crate::tensor::ComputeError::InvalidArgument(concat!(
                        "in-place op requires contiguous zero-offset mutable tensor: ",
                        stringify!($t),
                    )));
                }
            }
        )+
    };
}

pub mod allocator;
pub mod backend;
pub mod cute;
pub mod dlm_and_device_ops;
pub mod domains;
pub mod dtype_ops;
pub mod evt;
pub mod fft_ops;
pub mod fp8_fused_ops;
pub mod sparse_ops;
pub mod flash_attn_port;
pub mod frontier_ops;
pub mod kernels;
pub mod megamoe;
pub mod ops;
pub mod quant_linear_ops;
pub mod sdpa_plugin;
pub use kernels::cpu_pool::{get_num_threads, set_num_threads};
pub mod hybrid_ops;
pub mod kv_compress_ops;
pub mod multimodal_frontier_ops;
pub mod optim_ops;
pub mod rng;
pub mod rope_scaling;
pub mod serving_attn;
pub mod special_domain_ops;
pub mod specialized_ops;
pub mod subcubic;
pub mod tensor;
pub mod tensor_core_ops;
pub mod turboquant;
pub mod typed_tensor;
pub mod universal_ops;
pub mod varlen_pack;
pub mod vision_ext_ops;

pub use allocator::{CachingAllocator, PooledBuffer};
pub use cute::{
    quadrant_views_2x2, CuteLayout, CuteQuadrantSlice, MainloopSchedule, QuadrantId, SwizzleAtom,
    TiledMmaAtom,
};
pub use evt::{evt_matmul, EpilogueNode, EvtPlan, PrologueVisitor, MAX_EVT_DEPTH};
pub use megamoe::{
    megamoe_fused_bwd, megamoe_fused_fwd, quantize_dequantize_block_scaled, MegaMoeBwdOutput,
    MegaMoeConfig, MegaMoeFwdOutput, MegaMoePersistentPlan, MegaMoeQuantMode,
    MegaMoeQuantizedWeights, MegaMoeTileWorkItem, MEGAMOE_CUDA_SRC, MXFP8_E4M3FN_MAX,
    NVFP4_E2M1_CODEBOOK, NVFP4_E2M1_MAX,
};
pub use subcubic::{
    pack_swiglu_interleaved_weights, subcubic_matmul, subcubic_matmul_swiglu_fused,
    subcubic_matmul_with_cached_weights, PrecomputedWeightInputSums, SubCubicConfig,
    SubCubicPermutationPlan, SubCubicPlan, SubCubicPrecisionMode, SubCubicRecursion,
};
pub use domains::{
    AelifParams, CameraIntrinsics, DbScaleKind, GridPaddingMode, HashGridConfig, MelScaleKind,
    ProjectedSplatSet, StftConfig, StftPadMode, AUDIO_VISION_3D_CUDA_SRC, aelif_step,
    aelif_step_bwd, amplitude_to_db, ball_query_gpu, box_iou_matrix, box_iou_matrix_tensor,
    cmvn_normalize, compute_deltas, cyclic_shift_2d, cyclic_shift_2d_tensor, dct_ii_matrix,
    flip_nchw_tensor, gaussian_3d_project_splats, gaussian_splat_rasterize_bwd,
    gaussian_splat_rasterize_bwd_tensor, gaussian_splat_rasterize_fwd, giou_loss_boxes,
    grid_sample_2d, grid_sample_2d_bwd, griffin_lim, hash_grid_encode_bwd, hash_grid_encode_fwd, istft_batch, istft_ex,
    mel_filterbank_ex, mfcc, mu_law_decode, mu_law_encode, nerf_volume_render_bwd,
    nerf_volume_render_bwd_tensor, nerf_volume_render_fwd, nerf_volume_render_fwd_tensor, nms_2d,
    normalize_nchw_tensor, parallel_for_ctx, parallel_for_range, pitch_shift_waveform, preemphasis,
    resample_sinc, rnnt_loss_fwd_bwd, roi_align_2d, scatter_sum_gpu, spec_augment,
    spec_augment_batch, stft_batch, stft_ex, time_stretch_complex, window_partition_2d,
    window_partition_2d_tensor, window_reverse_2d, window_reverse_2d_tensor,
};
pub use backend::{
    copy_back_inplace, matmul_typed, quant_matmul, resolve_dispatch_mode, resolve_domain_route,
    shared_cpu_bridge_ctx, BackendCapabilities, BackendRegistry, ComputeBackend, CpuBackend,
    MetalBackend, RocmBackend, TpuBackend, VulkanBackend,
    CudaBackend, DomainDispatchMode, DomainRoute,
};
pub use dlm_and_device_ops::{
    attn_res_depth_mix_fwd, avg_pool_keys_fwd, block_diffusion_attn_fwd, concat_last_dim_2d_fwd,
    dlm_token_confidence_fwd, engram_context_gate_fwd, gated_residual_mix_fwd,
    magisparse_fragment_attn_fwd, multi_branch_init_fwd, multi_branch_reduce_fwd,
    partial_rope_fwd, row_sigmoid_scale_fwd, BlockDiffMaskTag,
};
pub use dtype_ops::promote_dtypes;
pub use fft_ops::{
    fft_1d_bwd, fft_1d_tensor, fft_2d_tensor, irfft_1d_bwd, irfft_1d_tensor, irfft_2d_tensor,
    rfft_1d_bwd, rfft_1d_tensor, rfft_2d_tensor,
};
pub use fp8_fused_ops::{
    fp8_scaled_linear, fused_residual_rmsnorm, fused_silu_mul, quantize_weight_to_fp8_e4m3,
    quantize_weight_to_fp8_e5m2,
};
pub use quant_linear_ops::{
    dequantize_gguf_blocks, pack_gguf_q4_0, pack_gguf_q4_k, pack_gguf_q6_k, pack_gguf_q8_0,
    pack_group_int4_weights, pack_group_int4_weights_symmetric, quantized_linear_gguf,
    quantized_linear_group_int4, repack_awq_k_major_to_n_major, repack_gptq_col_packed_to_n_major,
    repack_group_int4_to_canonical, GgufQuantFormat, GroupInt4Layout,
};
pub use sdpa_plugin::{SdpaBackendPlugin, SdpaDispatchQuery, SdpaPluginRegistry};
pub use sparse_ops::{coo_spmm, csr_spmm};
pub use kernels::dtype_cuda::{
    cuda_fp8_gemm_f32_native, cuda_fp8_tensorcore_gemm_raw, cuda_fp8_tensorcore_linear_f32,
    cuda_nvfp4_tensorcore_gemm_raw, cuda_quant_matmul_f32_native,
};
pub use flash_attn_port::{
    flash_attn_dispatch, flash_attn_fa3_hopper_wgmma_bf16, flash_attn_fa4_blackwell_tcgen05_bf16,
    resolve_flash_attention_version, DynamicLibFlashAttnPort, ExternalFlashAttnCFn,
    ExternalFlashAttnPort, FlashAttnBackendRegistry, FlashAttnCallDesc, FlashAttnExecReceipt,
    FlashAttnTileConfig, FLASH_ATTN_TILED_CUDA_SRC,
};
pub use frontier_ops::{
    engram_multihead_lookup_fwd, mhc_branch_mix_fwd, moe_topk_permute_fwd,
    moe_unpermute_combine_fwd, msa2_exp_free_block_score_topk, msa2_shared_kv_sparse_attn_bwd,
    msa2_shared_kv_sparse_attn_fwd, msa2_shared_lse_window_kl_loss, msa2_softmax_pool_keys_fwd,
    pack_msa2_score_block_u32, unpack_msa2_block_id,
};
pub use kernels::optim_cpu::LossReduction;
pub use kernels::tensor_core_cpu::{BinaryBroadcastOp, BroadcastPlan, CmpOp, UnaryMathOp};
pub use kernels::universal_cpu::ActivationOp;
pub use kernels::vision_ext_cpu::{InterpolateMode, PadMode};
pub use optim_ops::{
    adadelta_fused_step, adafactor_step, adagrad_fused_step, adam_fused_step,
    cosine_embedding_loss_fwd_bwd, cross_entropy_ex_fwd_bwd, geglu, geglu_bwd, lion_fused_step,
    soft_target_cross_entropy_fwd_bwd,
    log_softmax, log_softmax_bwd, margin_ranking_loss_fwd_bwd, nadam_fused_step, nll_loss_fwd_bwd,
    prelu, prelu_bwd, radam_fused_step, rmsprop_fused_step, sgd_fused_step,
    smooth_l1_loss_fwd_bwd, unscale_and_check_finite,
};
pub use ops::{
    adamw_step, add, cast_bf16_to_f32, cast_f32_to_bf16, cross_entropy_fwd_bwd, embedding,
    embedding_bwd, kv_cache_slice, kv_cache_update, l2_norm_sq_f32, matmul, matmul_epilogue,
    matmul_ex, MatmulEpilogue,
    axpy_f32, l2_norm_sq, quantized_linear_q4_0, rk4_combine_inplace_f32, rmsnorm, rmsnorm_bwd,
    rope, rope_bwd, scale_f32,
    scale_inplace_f32,
    sdpa, TensorMutAssign,
    sdpa_bwd, sdpa_cached, softmax, softmax_bwd, swiglu, swiglu_bwd, transpose_12, zero_f32,
};
pub use hybrid_ops::{
    adaln_rmsnorm, adaptive_delta_state_update, causal_conv1d_silu, embedding_gather_f32,
    gated_deltanet_recurrence, gated_deltaproduct_recurrence, partial_mrope, rmsnorm_gated,
    rmsnorm_zero_centered,
};
pub use multimodal_frontier_ops::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss,
};
pub use kv_compress_ops::{
    compute_head_retrieval_scores, gather_kv_by_head_indices, obs_window_attn_scores,
    paged_kv_block_minmax_reset, paged_kv_block_minmax_update, pool1d_importance_scores,
    quest_block_sparse_scores, reorder_weight_cols_by_heads, reorder_weight_rows_by_heads,
    rope_with_pos_ids, select_obs_window_indices, KvPoolKind, ObsWindowSelectParams,
};
pub use serving_attn::{
    absorbed_mla_paged_attention, attention_sink_decode, attention_sink_decode_ex,
    cascade_merge_lse, flash_attn_varlen, flash_attn_varlen_bwd, i32_tensor_from_slice,
    paged_attention_splitk, paged_kv_scatter, KvCacheStorageMode, PagedAttentionParams,
    VarlenFlashAttnParams,
};
pub use turboquant::{
    turboquant_dequantize_kv, turboquant_dequantize_slots, turboquant_flash_attention,
    turboquant_flash_attention_ex, turboquant_paged_attention_splitk, turboquant_paged_kv_scatter,
    turboquant_quantize_kv, turboquant_sink_attention, turboquant_sink_attention_ex,
    TurboQuantBits, TurboQuantCompressedTensor, TurboQuantConfig, TurboQuantPagedKvBuffers,
};
pub use special_domain_ops::{
    C64, LogSemiringMode, SpikeResetMode, SurrogateGradKind, WindowKind, bitpacked_spike_matmul,
    eligibility_trace_update, fft_1d, fft_2d, istft, lif_step_ex, lif_step_ex_bwd,
    log_mel_spectrogram, log_semiring_dp_scan, make_window, mel_filterbank_matrix,
    pack_spikes_bitpacked1, parallel_associative_scan, parallel_associative_scan_bwd,
    spectral_conv2d_bwd, spectral_conv2d_fwd, stft, ttt_linear_inner_step,
    unpack_spikes_bitpacked1,
};
pub use specialized_ops::{
    LinearAttnRecurrenceMode, VoxelRulebook, conv3d, conv3d_bwd, conv_transpose2d,
    conv_transpose2d_bwd, conv_transpose2d_ex, ctc_loss_fwd_bwd, deform_conv2d, deform_conv2d_bwd, e3_cg_tp,
    e3_cg_tp_bwd, linear_attention_recurrence, sparse_conv3d_rulebook, sparse_conv3d_rulebook_bwd,
    spectral_conv1d, spectral_conv1d_bwd, spherical_harmonics_l012, ssm_scan, ssm_scan_bwd,
    triplet_margin_loss_fwd_bwd,
};
pub use synop_dtype::{Access, AccessMode, Immutable, MutKey, MutabilityError, Mutable};
pub use tensor::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, DeviceNumericStatus,
    FiniteGuardPolicy, NumericStatusSnapshot, QuantizedTensorQ4_0, ServiceInitMap,
    make_contiguous, strided_binary_op,
};
pub use typed_tensor::{
    add_finite, apply_additive_mask, log_softmax_mask_safe, softmax_mask_safe, Finite, MaskSafe,
    NumericState, TypedTensor, Unverified,
};
pub use rng::{
    Generator, GeneratorArg, GeneratorState, PhiloxSampler, add_gumbel_noise_f64, bernoulli_tensor,
    multinomial_rows, rand_like, rand_rademacher_philox, rand_tensor, rand_uniform_philox,
    randint_vec, randn_like, randn_philox, randn_tensor, sample_categorical_probs_f64,
    sample_gumbel_max_logits, sample_logit_normal_timesteps, sample_lossless_residual_f64,
};
pub use rope_scaling::{
    rope_scaled_varlen_bwd, rope_scaled_varlen_fwd, yarn_get_mscale, RopeFreqTable,
    RopeScalingConfig,
};
pub use tensor_core_ops::{
    argmax_dim, argmin_dim, binary_broadcast, binary_broadcast_bwd, cat_dim, cmp_broadcast, cumsum_dim,
    flip, gather_dim, index_select, index_select_bwd, logsumexp_dim, logsumexp_dim_bwd, masked_fill,
    max_min_dim, max_min_dim_bwd, mean_dim, pad_nd, permute_nd, prod_dim, repeat_nd, roll, scalar_op,
    scatter_add_dim, slice_dim, slice_dim_bwd, sort_dim,
    stack_dim, sum_dim, sum_mean_dim_bwd, topk_dim, tril_triu, unary_math, unary_math_bwd,
    unbroadcast_grad, var_dim, var_dim_bwd, where_select, where_select_bwd,
};
pub use universal_ops::{
    activation, activation_bwd, adaptive_avg_pool2d, adaptive_avg_pool2d_bwd, add_bias, avg_pool2d,
    avg_pool2d_bwd, batchnorm2d, batchnorm2d_bwd, bce_with_logits_fwd_bwd, bias_bwd, conv1d,
    conv1d_bwd, conv2d, conv2d_bwd, dropout, gcn_aggregate, gcn_aggregate_bwd, groupnorm,
    groupnorm_bwd, huber_loss_fwd_bwd, kl_div_fwd_bwd, l1_loss_fwd_bwd, layernorm, layernorm_bwd,
    lif_step, lif_step_bwd, max_pool2d, max_pool2d_bwd, mse_loss_fwd_bwd, mul, sub,
};
pub use varlen_pack::{
    gather_varlen_indices, gather_varlen_last_tokens, pack_varlen_f32, pack_varlen_slices,
    unpack_varlen_f32, VarlenCuSeqlensMeta,
};
pub use vision_ext_ops::{
    grouped_dropout, interpolate_2d, interpolate_2d_bwd, pad_2d, pad_2d_bwd,
};
