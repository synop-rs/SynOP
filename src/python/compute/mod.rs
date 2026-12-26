//! PyO3 bindings for SynOP Layer 1 Compute Engine (`synop-compute` -> `synop._core.compute`).
//!
//! Exposes:
//! - `Generator` (counter-based Philox tensor RNG: `rand`, `randn`, `bernoulli`, `reseed`)
//! - `promote_dtypes(a, b)`
//! - Validated compute ops on `Tensor`: `add`, `sub`, `mul`, `matmul`, `softmax`, `log_softmax`,
//!   `rmsnorm`, `layernorm`, `swiglu`, `activation`, `unary_math`, `sum_dim`, `mean_dim`,
//!   `argmax_dim`, `cat_dim`, `permute_nd`
//! - `resolve_flash_attention_version(major, minor)`

mod attention_catalog;
mod backward_optim;
mod core_ops;
mod cutlass_evt_subcubic;
mod granular_ops;
mod losses_rng;
mod multimodal_frontier;
mod quant_fused;
mod special_math;
mod tensor_spectral;
mod turboquant_hybrid;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_compute::{ActivationOp, LossReduction, UnaryMathOp};

use attention_catalog::{
    py_absorbed_mla_paged_attention, py_assert_finite, py_ball_query_gpu, py_causal_mask_f32,
    py_compute_kernel_catalog, py_flash_attn_dispatch, py_flash_attn_varlen,
    py_linear_attention_recurrence, py_magisparse_fragment_attn_fwd,
    py_msa2_shared_kv_sparse_attn_bwd, py_msa2_shared_kv_sparse_attn_fwd,
    py_nerf_volume_render_bwd_tensor, py_paged_attention_splitk, py_paged_kv_scatter,
    py_parallel_sum_squares, py_quantized_linear_q4_0, py_scatter_sum_gpu, py_sdpa_cached,
    py_softmax_mask_safe, py_sparse_conv3d_rulebook, py_sparse_conv3d_rulebook_bwd,
};
use backward_optim::{
    py_adadelta_fused_step, py_adafactor_step, py_adagrad_fused_step, py_adam_fused_step,
    py_adaptive_avg_pool2d_bwd, py_aelif_step_bwd, py_avg_pool2d_bwd, py_batchnorm2d_bwd,
    py_conv1d_bwd, py_conv2d_bwd, py_conv3d_bwd, py_conv_transpose2d_bwd, py_deform_conv2d_bwd,
    py_e3_cg_tp_bwd, py_eligibility_trace_update, py_embedding_bwd, py_gcn_aggregate_bwd,
    py_groupnorm_bwd, py_interpolate_2d_bwd, py_lif_step_bwd, py_lif_step_ex_bwd,
    py_max_pool2d_bwd, py_nadam_fused_step, py_pad_2d_bwd, py_parallel_associative_scan_bwd,
    py_radam_fused_step, py_rmsprop_fused_step, py_sdpa_bwd, py_spectral_conv1d_bwd,
    py_spectral_conv2d_bwd,
};
use core_ops::{
    py_activation, py_adaptive_avg_pool2d, py_add, py_argmax_dim, py_avg_pool2d, py_batchnorm2d,
    py_cat_dim, py_conv1d, py_conv2d, py_conv3d, py_conv_transpose2d, py_geglu, py_groupnorm,
    py_layernorm, py_log_softmax, py_matmul, py_matmul_epilogue, py_matmul_fp4, py_matmul_fp8, py_max_pool2d, py_mean_dim, py_qkv_split_transpose,
    py_mul, py_permute_nd,
    py_prelu, py_promote_dtypes, py_resolve_flash_attention_version, py_rmsnorm, py_rope,
    py_sdpa, py_softmax, py_sub, py_sum_dim, py_swiglu, py_unary_math,
};
use granular_ops::{
    py_activation_bwd, py_adamw_step, py_avg_pool_keys_fwd, py_bias_bwd, py_binary_broadcast_bwd,
    py_concat_last_dim_2d_fwd, py_copy_back_inplace, py_gated_residual_mix_fwd, py_gcn_aggregate,
    py_geglu_bwd, py_i32_tensor_from_slice, py_index_select_bwd, py_layernorm_bwd,
    py_lif_step_ex, py_lion_fused_step, py_log_softmax_bwd, py_logsumexp_dim_bwd, py_make_window,
    py_matmul_typed, py_max_min_dim_bwd, py_mhc_branch_mix_fwd,
    py_msa2_exp_free_block_score_topk, py_msa2_shared_lse_window_kl_loss,
    py_multi_branch_init_fwd, py_multi_branch_reduce_fwd, py_pack_msa2_score_block_u32,
    py_pack_spikes_bitpacked1, py_prelu_bwd, py_rand_like, py_rand_rademacher_philox,
    py_randint_vec, py_randn_like, py_resolve_compute_dispatch, py_rmsnorm_bwd, py_rope_bwd,
    py_row_sigmoid_scale_fwd, py_sample_lossless_residual_f64, py_scale_inplace_f32,
    py_sgd_fused_step, py_slice_dim_bwd, py_softmax_bwd, py_ssm_scan_bwd, py_sum_mean_dim_bwd,
    py_swiglu_bwd, py_unary_math_bwd, py_unbroadcast_grad, py_unpack_msa2_block_id,
    py_unpack_spikes_bitpacked1, py_unscale_and_check_finite, py_var_dim_bwd,
    py_where_select_bwd, py_zero_f32,
};
use losses_rng::{
    py_add_gumbel_noise, py_attn_res_depth_mix_fwd, py_bce_with_logits_fwd_bwd,
    py_binary_broadcast, py_block_diffusion_attn_fwd, py_cascade_merge_lse, py_cast_bf16_to_f32,
    py_cast_f32_to_bf16, py_cmp_broadcast, py_cosine_embedding_loss_fwd_bwd,
    py_cross_entropy_ex_fwd_bwd, py_deform_conv2d, py_dlm_token_confidence_fwd,
    py_engram_context_gate_fwd, py_engram_multihead_lookup_fwd, py_gather_dim,
    py_grouped_dropout, py_index_select, py_interpolate_2d, py_kv_cache_slice,
    py_kv_cache_update, py_l1_loss_fwd_bwd, py_l2_norm_sq_f32, py_log_semiring_dp_scan,
    py_logsumexp_dim, py_margin_ranking_loss_fwd_bwd, py_masked_fill, py_matmul_ex,
    py_max_min_dim, py_msa2_softmax_pool_keys_fwd, py_multinomial_rows, py_nll_loss_fwd_bwd,
    py_pad_2d, py_partial_rope_fwd, py_rand_uniform_philox, py_randn_philox,
    py_sample_categorical_probs_f64, py_sample_gumbel_max_logits, py_scatter_add_dim,
    py_smooth_l1_loss_fwd_bwd, py_transpose_12,
};
use tensor_spectral::{
    py_aelif_step, py_bitpacked_spike_matmul, py_cross_entropy_fwd_bwd, py_ctc_loss_fwd_bwd,
    py_cumsum_dim, py_e3_cg_tp, py_fft_1d, py_fft_2d, py_huber_loss_fwd_bwd, py_kl_div_fwd_bwd,
    py_moe_topk_permute, py_moe_unpermute_combine, py_mse_loss_fwd_bwd,
    py_parallel_associative_scan, py_quant_matmul, py_slice_dim, py_spectral_conv1d,
    py_spectral_conv2d, py_spherical_harmonics_l012, py_ssm_scan, py_stack_dim, py_topk_dim,
    py_tril_triu, py_triplet_margin_loss_fwd_bwd, py_ttt_linear_inner_step, py_var_dim,
    py_where_select,
};

pub use core_ops::PyGenerator;

fn compute_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyRuntimeError::new_err(format!("synop-compute error: {e:?}"))
}

fn parse_activation(name: &str, alpha: f32) -> PyResult<ActivationOp> {
    match name.to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "gelu_exact" => Ok(ActivationOp::GeluExact),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        "leaky_relu" => Ok(ActivationOp::LeakyRelu(alpha)),
        "elu" => Ok(ActivationOp::Elu(alpha)),
        "selu" => Ok(ActivationOp::Selu),
        "celu" => Ok(ActivationOp::Celu(alpha)),
        other => Err(PyValueError::new_err(format!(
            "unknown activation '{other}'"
        ))),
    }
}

fn parse_unary_op(name: &str, p1: f32, p2: f32) -> PyResult<UnaryMathOp> {
    match name.to_ascii_lowercase().as_str() {
        "exp" => Ok(UnaryMathOp::Exp),
        "log" => Ok(UnaryMathOp::Log),
        "sqrt" => Ok(UnaryMathOp::Sqrt),
        "rsqrt" => Ok(UnaryMathOp::Rsqrt),
        "abs" => Ok(UnaryMathOp::Abs),
        "neg" => Ok(UnaryMathOp::Neg),
        "sin" => Ok(UnaryMathOp::Sin),
        "cos" => Ok(UnaryMathOp::Cos),
        "pow" => Ok(UnaryMathOp::PowScalar(p1)),
        "clamp" => Ok(UnaryMathOp::Clamp(p1, p2)),
        other => Err(PyValueError::new_err(format!(
            "unknown unary op '{other}'"
        ))),
    }
}

fn parse_loss_red(name: &str) -> PyResult<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(PyValueError::new_err(format!("unknown reduction '{other}'"))),
    }
}

pub fn register_compute_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "compute")?;
    m.add_class::<PyGenerator>()?;
    m.add_function(wrap_pyfunction!(py_promote_dtypes, &m)?)?;
    m.add_function(wrap_pyfunction!(py_add, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sub, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_epilogue, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_fp8, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_fp4, &m)?)?;
    m.add_function(wrap_pyfunction!(py_qkv_split_transpose, &m)?)?;
    m.add_function(wrap_pyfunction!(py_softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(py_log_softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsnorm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_layernorm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_swiglu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_activation, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unary_math, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mean_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_argmax_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cat_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_permute_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_flash_attention_version, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sdpa, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rope, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv1d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv3d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv_transpose2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_pool2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_avg_pool2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adaptive_avg_pool2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_groupnorm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_batchnorm2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_geglu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_prelu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_slice_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_stack_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_topk_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cumsum_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_var_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_where_select, &m)?)?;
    m.add_function(wrap_pyfunction!(py_tril_triu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fft_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fft_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ssm_scan, &m)?)?;
    m.add_function(wrap_pyfunction!(py_parallel_associative_scan, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv1d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spherical_harmonics_l012, &m)?)?;
    m.add_function(wrap_pyfunction!(py_e3_cg_tp, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ttt_linear_inner_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_aelif_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bitpacked_spike_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_moe_topk_permute, &m)?)?;
    m.add_function(wrap_pyfunction!(py_moe_unpermute_combine, &m)?)?;
    m.add_function(wrap_pyfunction!(py_quant_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_entropy_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mse_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_huber_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kl_div_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ctc_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_triplet_margin_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_multinomial_rows, &m)?)?;
    m.add_function(wrap_pyfunction!(py_add_gumbel_noise, &m)?)?;
    m.add_function(wrap_pyfunction!(py_binary_broadcast, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cmp_broadcast, &m)?)?;
    m.add_function(wrap_pyfunction!(py_masked_fill, &m)?)?;
    m.add_function(wrap_pyfunction!(py_logsumexp_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_index_select, &m)?)?;
    m.add_function(wrap_pyfunction!(py_interpolate_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pad_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_deform_conv2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_block_diffusion_attn_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dlm_token_confidence_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_engram_multihead_lookup_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_engram_context_gate_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_attn_res_depth_mix_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cascade_merge_lse, &m)?)?;
    m.add_function(wrap_pyfunction!(py_l1_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bce_with_logits_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nll_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_entropy_ex_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_smooth_l1_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cosine_embedding_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_margin_ranking_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gather_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scatter_add_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_min_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_transpose_12, &m)?)?;
    m.add_function(wrap_pyfunction!(py_partial_rope_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kv_cache_update, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kv_cache_slice, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cast_f32_to_bf16, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cast_bf16_to_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_ex, &m)?)?;
    m.add_function(wrap_pyfunction!(py_l2_norm_sq_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_grouped_dropout, &m)?)?;
    m.add_function(wrap_pyfunction!(py_log_semiring_dp_scan, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_softmax_pool_keys_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rand_uniform_philox, &m)?)?;
    m.add_function(wrap_pyfunction!(py_randn_philox, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_categorical_probs_f64, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_gumbel_max_logits, &m)?)?;
    m.add_function(wrap_pyfunction!(py_avg_pool_keys_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_concat_last_dim_2d_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_row_sigmoid_scale_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_branch_init_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_branch_reduce_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gated_residual_mix_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mhc_branch_mix_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_spikes_bitpacked1, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unpack_spikes_bitpacked1, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lif_step_ex, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gcn_aggregate, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_msa2_score_block_u32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unpack_msa2_block_id, &m)?)?;
    m.add_function(wrap_pyfunction!(py_make_window, &m)?)?;
    m.add_function(wrap_pyfunction!(py_zero_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scale_inplace_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unscale_and_check_finite, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unbroadcast_grad, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rand_like, &m)?)?;
    m.add_function(wrap_pyfunction!(py_randn_like, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rand_rademacher_philox, &m)?)?;
    m.add_function(wrap_pyfunction!(py_randint_vec, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_lossless_residual_f64, &m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_compute_dispatch, &m)?)?;
    m.add_function(wrap_pyfunction!(py_activation_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unary_math_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_binary_broadcast_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_softmax_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_log_softmax_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_logsumexp_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsnorm_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_layernorm_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_swiglu_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_geglu_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_prelu_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bias_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rope_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_mean_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_var_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_min_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_slice_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_index_select_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_where_select_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ssm_scan_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sgd_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lion_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_typed, &m)?)?;
    m.add_function(wrap_pyfunction!(py_copy_back_inplace, &m)?)?;
    m.add_function(wrap_pyfunction!(py_i32_tensor_from_slice, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_exp_free_block_score_topk, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_shared_lse_window_kl_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sdpa_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_embedding_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_groupnorm_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv1d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lif_step_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_eligibility_trace_update, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adam_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsprop_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adagrad_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adadelta_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nadam_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_radam_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv3d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv_transpose2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_deform_conv2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_batchnorm2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_pool2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_avg_pool2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adaptive_avg_pool2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_interpolate_2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pad_2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv1d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_e3_cg_tp_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gcn_aggregate_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lif_step_ex_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_aelif_step_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_parallel_associative_scan_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sdpa_cached, &m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_varlen, &m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_dispatch, &m)?)?;
    m.add_function(wrap_pyfunction!(py_linear_attention_recurrence, &m)?)?;
    m.add_function(wrap_pyfunction!(py_paged_kv_scatter, &m)?)?;
    m.add_function(wrap_pyfunction!(py_paged_attention_splitk, &m)?)?;
    m.add_function(wrap_pyfunction!(py_absorbed_mla_paged_attention, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_shared_kv_sparse_attn_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_shared_kv_sparse_attn_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_magisparse_fragment_attn_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_quantized_linear_q4_0, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sparse_conv3d_rulebook, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sparse_conv3d_rulebook_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nerf_volume_render_bwd_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ball_query_gpu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scatter_sum_gpu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_parallel_sum_squares, &m)?)?;
    m.add_function(wrap_pyfunction!(py_assert_finite, &m)?)?;
    m.add_function(wrap_pyfunction!(py_causal_mask_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_softmax_mask_safe, &m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_kernel_catalog, &m)?)?;

    for (alias, raw) in [
        ("promote_dtypes", "py_promote_dtypes"),
        ("add", "py_add"),
        ("sub", "py_sub"),
        ("mul", "py_mul"),
        ("matmul", "py_matmul"),
        ("matmul_epilogue", "py_matmul_epilogue"),
        ("matmul_fp8", "py_matmul_fp8"),
        ("matmul_fp4", "py_matmul_fp4"),
        ("qkv_split_transpose", "py_qkv_split_transpose"),
        ("softmax", "py_softmax"),
        ("log_softmax", "py_log_softmax"),
        ("rmsnorm", "py_rmsnorm"),
        ("layernorm", "py_layernorm"),
        ("swiglu", "py_swiglu"),
        ("activation", "py_activation"),
        ("unary_math", "py_unary_math"),
        ("sum_dim", "py_sum_dim"),
        ("mean_dim", "py_mean_dim"),
        ("argmax_dim", "py_argmax_dim"),
        ("cat_dim", "py_cat_dim"),
        ("permute_nd", "py_permute_nd"),
        ("resolve_flash_attention_version", "py_resolve_flash_attention_version"),
        ("sdpa", "py_sdpa"),
        ("rope", "py_rope"),
        ("conv1d", "py_conv1d"),
        ("conv2d", "py_conv2d"),
        ("conv3d", "py_conv3d"),
        ("conv_transpose2d", "py_conv_transpose2d"),
        ("max_pool2d", "py_max_pool2d"),
        ("avg_pool2d", "py_avg_pool2d"),
        ("adaptive_avg_pool2d", "py_adaptive_avg_pool2d"),
        ("groupnorm", "py_groupnorm"),
        ("batchnorm2d", "py_batchnorm2d"),
        ("geglu", "py_geglu"),
        ("prelu", "py_prelu"),
        ("slice_dim", "py_slice_dim"),
        ("stack_dim", "py_stack_dim"),
        ("topk_dim", "py_topk_dim"),
        ("cumsum_dim", "py_cumsum_dim"),
        ("var_dim", "py_var_dim"),
        ("where_select", "py_where_select"),
        ("tril_triu", "py_tril_triu"),
        ("fft_1d", "py_fft_1d"),
        ("fft_2d", "py_fft_2d"),
        ("ssm_scan", "py_ssm_scan"),
        ("parallel_associative_scan", "py_parallel_associative_scan"),
        ("spectral_conv1d", "py_spectral_conv1d"),
        ("spectral_conv2d", "py_spectral_conv2d"),
        ("spherical_harmonics_l012", "py_spherical_harmonics_l012"),
        ("e3_cg_tp", "py_e3_cg_tp"),
        ("ttt_linear_inner_step", "py_ttt_linear_inner_step"),
        ("aelif_step", "py_aelif_step"),
        ("bitpacked_spike_matmul", "py_bitpacked_spike_matmul"),
        ("moe_topk_permute", "py_moe_topk_permute"),
        ("moe_unpermute_combine", "py_moe_unpermute_combine"),
        ("quant_matmul", "py_quant_matmul"),
        ("cross_entropy_fwd_bwd", "py_cross_entropy_fwd_bwd"),
        ("mse_loss_fwd_bwd", "py_mse_loss_fwd_bwd"),
        ("huber_loss_fwd_bwd", "py_huber_loss_fwd_bwd"),
        ("kl_div_fwd_bwd", "py_kl_div_fwd_bwd"),
        ("ctc_loss_fwd_bwd", "py_ctc_loss_fwd_bwd"),
        ("triplet_margin_loss_fwd_bwd", "py_triplet_margin_loss_fwd_bwd"),
        ("multinomial_rows", "py_multinomial_rows"),
        ("add_gumbel_noise", "py_add_gumbel_noise"),
        ("binary_broadcast", "py_binary_broadcast"),
        ("cmp_broadcast", "py_cmp_broadcast"),
        ("masked_fill", "py_masked_fill"),
        ("logsumexp_dim", "py_logsumexp_dim"),
        ("index_select", "py_index_select"),
        ("interpolate_2d", "py_interpolate_2d"),
        ("pad_2d", "py_pad_2d"),
        ("deform_conv2d", "py_deform_conv2d"),
        ("block_diffusion_attn_fwd", "py_block_diffusion_attn_fwd"),
        ("dlm_token_confidence_fwd", "py_dlm_token_confidence_fwd"),
        ("engram_multihead_lookup_fwd", "py_engram_multihead_lookup_fwd"),
        ("engram_context_gate_fwd", "py_engram_context_gate_fwd"),
        ("attn_res_depth_mix_fwd", "py_attn_res_depth_mix_fwd"),
        ("cascade_merge_lse", "py_cascade_merge_lse"),
        ("l1_loss_fwd_bwd", "py_l1_loss_fwd_bwd"),
        ("bce_with_logits_fwd_bwd", "py_bce_with_logits_fwd_bwd"),
        ("nll_loss_fwd_bwd", "py_nll_loss_fwd_bwd"),
        ("cross_entropy_ex_fwd_bwd", "py_cross_entropy_ex_fwd_bwd"),
        ("smooth_l1_loss_fwd_bwd", "py_smooth_l1_loss_fwd_bwd"),
        ("cosine_embedding_loss_fwd_bwd", "py_cosine_embedding_loss_fwd_bwd"),
        ("margin_ranking_loss_fwd_bwd", "py_margin_ranking_loss_fwd_bwd"),
        ("gather_dim", "py_gather_dim"),
        ("scatter_add_dim", "py_scatter_add_dim"),
        ("max_min_dim", "py_max_min_dim"),
        ("transpose_12", "py_transpose_12"),
        ("partial_rope_fwd", "py_partial_rope_fwd"),
        ("kv_cache_update", "py_kv_cache_update"),
        ("kv_cache_slice", "py_kv_cache_slice"),
        ("cast_f32_to_bf16", "py_cast_f32_to_bf16"),
        ("cast_bf16_to_f32", "py_cast_bf16_to_f32"),
        ("matmul_ex", "py_matmul_ex"),
        ("l2_norm_sq_f32", "py_l2_norm_sq_f32"),
        ("grouped_dropout", "py_grouped_dropout"),
        ("log_semiring_dp_scan", "py_log_semiring_dp_scan"),
        ("msa2_softmax_pool_keys_fwd", "py_msa2_softmax_pool_keys_fwd"),
        ("rand_uniform_philox", "py_rand_uniform_philox"),
        ("randn_philox", "py_randn_philox"),
        ("sample_categorical_probs_f64", "py_sample_categorical_probs_f64"),
        ("sample_gumbel_max_logits", "py_sample_gumbel_max_logits"),
    ] {
        m.add(alias, m.getattr(raw)?)?;
    }
    m.add_function(wrap_pyfunction!(special_math::py_erf_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(special_math::py_erfc_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(special_math::py_lgamma_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(special_math::py_digamma_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(special_math::py_symlog, &m)?)?;
    m.add_function(wrap_pyfunction!(special_math::py_symexp, &m)?)?;
    m.add("erf_tensor", m.getattr("py_erf_tensor")?)?;
    m.add("erfc_tensor", m.getattr("py_erfc_tensor")?)?;
    m.add("lgamma_tensor", m.getattr("py_lgamma_tensor")?)?;
    m.add("digamma_tensor", m.getattr("py_digamma_tensor")?)?;
    m.add("symlog", m.getattr("py_symlog")?)?;
    m.add("symexp", m.getattr("py_symexp")?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_quantize_kv, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_dequantize_kv, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_flash_attention, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_sink_attention, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_attention_sink_decode, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_allocate_kv, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_paged_kv_scatter, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_paged_attention_splitk, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_turboquant_dequantize_slots, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_rmsnorm_zero_centered, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_rmsnorm_gated, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_partial_mrope, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_causal_conv1d_silu, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_gated_deltanet_recurrence, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_embedding_gather_f32, &m)?)?;
    for (alias, raw) in [
        ("turboquant_quantize_kv", "py_turboquant_quantize_kv"),
        ("turboquant_dequantize_kv", "py_turboquant_dequantize_kv"),
        ("turboquant_flash_attention", "py_turboquant_flash_attention"),
        ("turboquant_sink_attention", "py_turboquant_sink_attention"),
        ("attention_sink_decode", "py_attention_sink_decode"),
        ("turboquant_allocate_kv", "py_turboquant_allocate_kv"),
        ("turboquant_paged_kv_scatter", "py_turboquant_paged_kv_scatter"),
        ("turboquant_paged_attention_splitk", "py_turboquant_paged_attention_splitk"),
        ("turboquant_dequantize_slots", "py_turboquant_dequantize_slots"),
        ("rmsnorm_zero_centered", "py_rmsnorm_zero_centered"),
        ("rmsnorm_gated", "py_rmsnorm_gated"),
        ("partial_mrope", "py_partial_mrope"),
        ("causal_conv1d_silu", "py_causal_conv1d_silu"),
        ("gated_deltanet_recurrence", "py_gated_deltanet_recurrence"),
        ("embedding_gather_f32", "py_embedding_gather_f32"),
    ] {
        m.add(alias, m.getattr(raw)?)?;
    }
    m.add_function(wrap_pyfunction!(quant_fused::py_quantize_fp8_e4m3, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_quantize_fp8_e5m2, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_fp8_scaled_linear, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_fused_residual_rmsnorm, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_fused_silu_mul, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_pack_gguf_q4_0, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_pack_gguf_q8_0, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_pack_gguf_q4_k, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_pack_gguf_q6_k, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_quantized_linear_gguf, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_pack_group_int4_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(quant_fused::py_quantized_linear_group_int4, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_gated_deltaproduct_recurrence, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_adaln_rmsnorm, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_hybrid::py_adaptive_delta_state_update, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_radial_spatiotemporal_attn, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_svg2_semantic_block_sparse_attn, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_sage_smooth_quant_attn, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_tdt_transducer_forward_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_tdt_greedy_decode, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_fast_dct_action_encode, &m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_frontier::py_fast_dct_action_decode, &m)?)?;
    m.add_function(wrap_pyfunction!(cutlass_evt_subcubic::py_cute_swizzle_offset, &m)?)?;
    m.add_function(wrap_pyfunction!(cutlass_evt_subcubic::py_evt_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(cutlass_evt_subcubic::py_subcubic_select_plan, &m)?)?;
    m.add_function(wrap_pyfunction!(cutlass_evt_subcubic::py_subcubic_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(cutlass_evt_subcubic::py_subcubic_matmul_swiglu_fused, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
