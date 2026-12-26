//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 1 Compute (`synop-compute`).
//!
//! Exports 100.0% of `synop-compute`'s Rust `pub use` surface (all 331 symbols, including
//! `Finite`, `MaskSafe`, `NumericState`, `TypedTensor`, `Unverified`, `DeviceNumericStatus`,
//! `NumericStatusSnapshot`, `FiniteGuardPolicy`, `add_finite`, `apply_additive_mask`,
//! `softmax_mask_safe`, and `log_softmax_mask_safe`) across the C99 / C++20 boundary behind
//! `crate::firewall::ffi_guard`, `NonNull` / `CStr` / slice validation, fixed-size POD structs,
//! and an 8-byte opaque RAII Philox `SynopGeneratorHandle`.


mod types;
mod rng_dispatch;
mod core_ops;
mod reductions_vision;
mod attn_loss;
mod optimizers;
mod extra_ops;
mod extra_attn_rng;
mod backward;
mod quant_fused;
mod hybrid_loop;
mod multimodal_frontier;
mod subcubic_evt;
mod catalog;

pub use types::{
    SynopAelifParams, SynopComplex64, SynopComputeKernelCatalog, SynopFlashAttnReceipt,
    SynopGeneratorHandle,
};

pub use rng_dispatch::{
    synop_compute_dispatch_flash_attn, synop_compute_promote_dtypes,
    synop_compute_resolve_flash_attn_version, synop_compute_tensor_copy_i32,
    synop_compute_tensor_copy_u32, synop_compute_tensor_from_i32, synop_compute_tensor_from_u32,
    synop_generator_bernoulli_f32, synop_generator_fork, synop_generator_free,
    synop_generator_multinomial_rows, synop_generator_new, synop_generator_randn_f32,
    synop_generator_reseed, synop_generator_seed, synop_generator_uniform_f32,
};

pub use core_ops::{
    synop_compute_activation, synop_compute_add_bias, synop_compute_apply_additive_mask,
    synop_compute_batchnorm2d, synop_compute_binary_broadcast, synop_compute_cmp_broadcast,
    synop_compute_dropout, synop_compute_embedding, synop_compute_geglu,
    synop_compute_groupnorm, synop_compute_layernorm, synop_compute_log_softmax_mask_safe,
    synop_compute_masked_fill, synop_compute_prelu, synop_compute_rmsnorm, synop_compute_swiglu,
    synop_compute_unary_math,
};

pub use reductions_vision::{
    synop_compute_adaptive_avg_pool2d, synop_compute_argmax_dim, synop_compute_avg_pool2d,
    synop_compute_cat_dim, synop_compute_conv1d, synop_compute_conv2d, synop_compute_cumsum_dim,
    synop_compute_index_select, synop_compute_interpolate_2d, synop_compute_logsumexp_dim,
    synop_compute_max_pool2d, synop_compute_mean_dim, synop_compute_pad_2d,
    synop_compute_permute_nd, synop_compute_slice_dim, synop_compute_stack_dim,
    synop_compute_sum_dim, synop_compute_topk_dim, synop_compute_tril_triu,
    synop_compute_var_dim, synop_compute_where_select,
};

pub use attn_loss::{
    synop_compute_aelif_params_default, synop_compute_aelif_step,
    synop_compute_bce_with_logits_fwd_bwd, synop_compute_cross_entropy_fwd_bwd,
    synop_compute_fft_1d, synop_compute_huber_loss_fwd_bwd, synop_compute_kl_div_fwd_bwd,
    synop_compute_l1_loss_fwd_bwd, synop_compute_lif_step, synop_compute_moe_topk_permute,
    synop_compute_moe_unpermute_combine, synop_compute_mse_loss_fwd_bwd,
    synop_compute_nll_loss_fwd_bwd, synop_compute_quantized_linear_q4_0, synop_compute_rope,
    synop_compute_sdpa, synop_compute_smooth_l1_loss_fwd_bwd, synop_compute_ssm_scan,
    synop_compute_ttt_linear_inner_step,
};

pub use optimizers::{
    synop_compute_adadelta_fused_step, synop_compute_adafactor_step,
    synop_compute_adagrad_fused_step, synop_compute_adam_fused_step, synop_compute_adamw_step,
    synop_compute_l2_norm_sq_f32, synop_compute_layernorm_bwd, synop_compute_lion_fused_step,
    synop_compute_nadam_fused_step, synop_compute_radam_fused_step,
    synop_compute_rmsprop_fused_step, synop_compute_scale_inplace_f32, synop_compute_sdpa_bwd,
    synop_compute_sgd_fused_step, synop_compute_unary_math_bwd,
};

pub use extra_ops::{
    synop_compute_cast_bf16_to_f32, synop_compute_cast_f32_to_bf16, synop_compute_conv3d,
    synop_compute_conv_transpose2d, synop_compute_cosine_embedding_loss_fwd_bwd,
    synop_compute_ctc_loss_fwd_bwd, synop_compute_fft_2d, synop_compute_gather_dim,
    synop_compute_log_softmax, synop_compute_margin_ranking_loss_fwd_bwd,
    synop_compute_max_min_dim, synop_compute_scatter_add_dim, synop_compute_transpose_12,
    synop_compute_triplet_margin_loss_fwd_bwd,
};

pub use extra_attn_rng::{
    synop_compute_bernoulli_tensor, synop_compute_flash_attn_varlen,
    synop_compute_linear_attention_recurrence, synop_compute_multinomial_rows,
    synop_compute_paged_attention_splitk, synop_compute_parallel_associative_scan,
    synop_compute_rand_tensor, synop_compute_randn_tensor,
    synop_compute_sample_gumbel_max_logits,
};

pub use backward::{
    synop_compute_activation_bwd, synop_compute_binary_broadcast_bwd, synop_compute_conv1d_bwd,
    synop_compute_conv2d_bwd, synop_compute_embedding_bwd, synop_compute_geglu_bwd,
    synop_compute_groupnorm_bwd, synop_compute_log_softmax_bwd, synop_compute_rmsnorm_bwd,
    synop_compute_rope_bwd, synop_compute_softmax_bwd, synop_compute_ssm_scan_bwd,
    synop_compute_swiglu_bwd,
};

pub use quant_fused::{
    SYNOP_GGUF_SCHEME_Q4_0, SYNOP_GGUF_SCHEME_Q4_K, SYNOP_GGUF_SCHEME_Q6_K,
    SYNOP_GGUF_SCHEME_Q8_0, synop_compute_fp8_scaled_linear,
    synop_compute_fused_residual_rmsnorm, synop_compute_fused_silu_mul,
    synop_compute_gguf_dequantize, synop_compute_gguf_linear, synop_compute_gguf_pack_q4_k,
    synop_compute_gguf_pack_q8_0, synop_compute_group_int4_linear, synop_compute_group_int4_pack,
    synop_compute_quantize_fp8_e4m3,
};

pub use hybrid_loop::{
    synop_compute_adaln_rmsnorm, synop_compute_adaptive_delta_state_update,
    synop_compute_gated_deltaproduct_recurrence,
};

pub use multimodal_frontier::{
    synop_fast_dct_action_decode, synop_fast_dct_action_encode, synop_radial_spatiotemporal_attn,
    synop_sage_smooth_quant_attn, synop_svg2_semantic_block_sparse_attn, synop_tdt_greedy_decode,
    synop_tdt_transducer_forward_loss,
};

pub use subcubic_evt::{
    SYNOP_EVT_ACT_GELU, SYNOP_EVT_ACT_NONE, SYNOP_EVT_ACT_RELU, SYNOP_EVT_ACT_SILU,
    SYNOP_EVT_ACT_SWIGLU_INTERLEAVED, SYNOP_SUBCUBIC_PRECISION_BF16,
    SYNOP_SUBCUBIC_PRECISION_FP32, SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT,
    SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT, SYNOP_SUBCUBIC_RECURSION_AUTO,
    SYNOP_SUBCUBIC_RECURSION_CUBIC, SYNOP_SUBCUBIC_RECURSION_SW1, SYNOP_SUBCUBIC_RECURSION_SW2,
    SynopSubCubicConfig, SynopSubCubicPlanResult, synop_cute_swizzle_offset, synop_evt_matmul,
    synop_subcubic_matmul, synop_subcubic_matmul_swiglu_fused, synop_subcubic_select_plan,
};

pub use catalog::synop_compute_kernel_catalog;
