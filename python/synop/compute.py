"""`synop.compute` — Layer 1 Compute Engine ops, domain kernels, losses & Philox Generator."""

from __future__ import annotations

from synop._core import compute as _c

Generator = _c.Generator
promote_dtypes = _c.promote_dtypes
add = _c.add
sub = _c.sub
mul = _c.mul
matmul = _c.matmul
quant_matmul = _c.quant_matmul
softmax = _c.softmax
log_softmax = _c.log_softmax
rmsnorm = _c.rmsnorm
layernorm = _c.layernorm
groupnorm = _c.groupnorm
batchnorm2d = _c.batchnorm2d
swiglu = _c.swiglu
geglu = _c.geglu
prelu = _c.prelu
activation = _c.activation
unary_math = _c.unary_math
sum_dim = _c.sum_dim
mean_dim = _c.mean_dim
var_dim = _c.var_dim
argmax_dim = _c.argmax_dim
topk_dim = _c.topk_dim
cumsum_dim = _c.cumsum_dim
cat_dim = _c.cat_dim
stack_dim = _c.stack_dim
slice_dim = _c.slice_dim
permute_nd = _c.permute_nd
where_select = _c.where_select
tril_triu = _c.tril_triu
sdpa = _c.sdpa
rope = _c.rope
conv1d = _c.conv1d
conv2d = _c.conv2d
conv3d = _c.conv3d
conv_transpose2d = _c.conv_transpose2d
max_pool2d = _c.max_pool2d
avg_pool2d = _c.avg_pool2d
adaptive_avg_pool2d = _c.adaptive_avg_pool2d
fft_1d = _c.fft_1d
fft_2d = _c.fft_2d
ssm_scan = _c.ssm_scan
parallel_associative_scan = _c.parallel_associative_scan
spectral_conv1d = _c.spectral_conv1d
spectral_conv2d = _c.spectral_conv2d
spherical_harmonics_l012 = _c.spherical_harmonics_l012
e3_cg_tp = _c.e3_cg_tp
ttt_linear_inner_step = _c.ttt_linear_inner_step
aelif_step = _c.aelif_step
bitpacked_spike_matmul = _c.bitpacked_spike_matmul
moe_topk_permute = _c.moe_topk_permute
moe_unpermute_combine = _c.moe_unpermute_combine
cross_entropy_fwd_bwd = _c.cross_entropy_fwd_bwd
mse_loss_fwd_bwd = _c.mse_loss_fwd_bwd
huber_loss_fwd_bwd = _c.huber_loss_fwd_bwd
kl_div_fwd_bwd = _c.kl_div_fwd_bwd
ctc_loss_fwd_bwd = _c.ctc_loss_fwd_bwd
triplet_margin_loss_fwd_bwd = _c.triplet_margin_loss_fwd_bwd
multinomial_rows = _c.multinomial_rows
add_gumbel_noise = _c.add_gumbel_noise
resolve_flash_attention_version = _c.resolve_flash_attention_version
binary_broadcast = _c.binary_broadcast
cmp_broadcast = _c.cmp_broadcast
masked_fill = _c.masked_fill
logsumexp_dim = _c.logsumexp_dim
index_select = _c.index_select
interpolate_2d = _c.interpolate_2d
pad_2d = _c.pad_2d
deform_conv2d = _c.deform_conv2d
block_diffusion_attn_fwd = _c.block_diffusion_attn_fwd
dlm_token_confidence_fwd = _c.dlm_token_confidence_fwd
engram_multihead_lookup_fwd = _c.engram_multihead_lookup_fwd
engram_context_gate_fwd = _c.engram_context_gate_fwd
attn_res_depth_mix_fwd = _c.attn_res_depth_mix_fwd
cascade_merge_lse = _c.cascade_merge_lse
l1_loss_fwd_bwd = _c.l1_loss_fwd_bwd
bce_with_logits_fwd_bwd = _c.bce_with_logits_fwd_bwd
nll_loss_fwd_bwd = _c.nll_loss_fwd_bwd
cross_entropy_ex_fwd_bwd = _c.cross_entropy_ex_fwd_bwd
smooth_l1_loss_fwd_bwd = _c.smooth_l1_loss_fwd_bwd
cosine_embedding_loss_fwd_bwd = _c.cosine_embedding_loss_fwd_bwd
margin_ranking_loss_fwd_bwd = _c.margin_ranking_loss_fwd_bwd
gather_dim = _c.gather_dim
scatter_add_dim = _c.scatter_add_dim
max_min_dim = _c.max_min_dim
transpose_12 = _c.transpose_12
partial_rope_fwd = _c.partial_rope_fwd
kv_cache_update = _c.kv_cache_update
kv_cache_slice = _c.kv_cache_slice
cast_f32_to_bf16 = _c.cast_f32_to_bf16
cast_bf16_to_f32 = _c.cast_bf16_to_f32
matmul_ex = _c.matmul_ex
l2_norm_sq_f32 = _c.l2_norm_sq_f32
grouped_dropout = _c.grouped_dropout
log_semiring_dp_scan = _c.log_semiring_dp_scan
msa2_softmax_pool_keys_fwd = _c.msa2_softmax_pool_keys_fwd
rand_uniform_philox = _c.rand_uniform_philox
randn_philox = _c.randn_philox
sample_categorical_probs_f64 = _c.sample_categorical_probs_f64
sample_gumbel_max_logits = _c.sample_gumbel_max_logits
avg_pool_keys_fwd = _c.avg_pool_keys_fwd
concat_last_dim_2d_fwd = _c.concat_last_dim_2d_fwd
row_sigmoid_scale_fwd = _c.row_sigmoid_scale_fwd
multi_branch_init_fwd = _c.multi_branch_init_fwd
multi_branch_reduce_fwd = _c.multi_branch_reduce_fwd
gated_residual_mix_fwd = _c.gated_residual_mix_fwd
mhc_branch_mix_fwd = _c.mhc_branch_mix_fwd
pack_spikes_bitpacked1 = _c.pack_spikes_bitpacked1
unpack_spikes_bitpacked1 = _c.unpack_spikes_bitpacked1
lif_step_ex = _c.lif_step_ex
gcn_aggregate = _c.gcn_aggregate
pack_msa2_score_block_u32 = _c.pack_msa2_score_block_u32
unpack_msa2_block_id = _c.unpack_msa2_block_id
make_window = _c.make_window
zero_f32 = _c.zero_f32
scale_inplace_f32 = _c.scale_inplace_f32
unscale_and_check_finite = _c.unscale_and_check_finite
unbroadcast_grad = _c.unbroadcast_grad
rand_like = _c.rand_like
randn_like = _c.randn_like
rand_rademacher_philox = _c.rand_rademacher_philox
randint_vec = _c.randint_vec
sample_lossless_residual_f64 = _c.sample_lossless_residual_f64
resolve_compute_dispatch = _c.resolve_compute_dispatch
activation_bwd = _c.activation_bwd
unary_math_bwd = _c.unary_math_bwd
binary_broadcast_bwd = _c.binary_broadcast_bwd
softmax_bwd = _c.softmax_bwd
log_softmax_bwd = _c.log_softmax_bwd
logsumexp_dim_bwd = _c.logsumexp_dim_bwd
rmsnorm_bwd = _c.rmsnorm_bwd
layernorm_bwd = _c.layernorm_bwd
swiglu_bwd = _c.swiglu_bwd
geglu_bwd = _c.geglu_bwd
prelu_bwd = _c.prelu_bwd
bias_bwd = _c.bias_bwd
rope_bwd = _c.rope_bwd
sum_mean_dim_bwd = _c.sum_mean_dim_bwd
var_dim_bwd = _c.var_dim_bwd
max_min_dim_bwd = _c.max_min_dim_bwd
slice_dim_bwd = _c.slice_dim_bwd
index_select_bwd = _c.index_select_bwd
where_select_bwd = _c.where_select_bwd
ssm_scan_bwd = _c.ssm_scan_bwd
sgd_fused_step = _c.sgd_fused_step
adamw_step = _c.adamw_step
lion_fused_step = _c.lion_fused_step
matmul_typed = _c.matmul_typed
copy_back_inplace = _c.copy_back_inplace
i32_tensor_from_slice = _c.i32_tensor_from_slice
msa2_exp_free_block_score_topk = _c.msa2_exp_free_block_score_topk
msa2_shared_lse_window_kl_loss = _c.msa2_shared_lse_window_kl_loss
sdpa_bwd = _c.sdpa_bwd
embedding_bwd = _c.embedding_bwd
groupnorm_bwd = _c.groupnorm_bwd
conv1d_bwd = _c.conv1d_bwd
conv2d_bwd = _c.conv2d_bwd
lif_step_bwd = _c.lif_step_bwd
eligibility_trace_update = _c.eligibility_trace_update
adam_fused_step = _c.adam_fused_step
rmsprop_fused_step = _c.rmsprop_fused_step
adagrad_fused_step = _c.adagrad_fused_step
adadelta_fused_step = _c.adadelta_fused_step
nadam_fused_step = _c.nadam_fused_step
radam_fused_step = _c.radam_fused_step
adafactor_step = _c.adafactor_step
conv3d_bwd = _c.conv3d_bwd
conv_transpose2d_bwd = _c.conv_transpose2d_bwd
deform_conv2d_bwd = _c.deform_conv2d_bwd
batchnorm2d_bwd = _c.batchnorm2d_bwd
max_pool2d_bwd = _c.max_pool2d_bwd
avg_pool2d_bwd = _c.avg_pool2d_bwd
adaptive_avg_pool2d_bwd = _c.adaptive_avg_pool2d_bwd
interpolate_2d_bwd = _c.interpolate_2d_bwd
pad_2d_bwd = _c.pad_2d_bwd
spectral_conv1d_bwd = _c.spectral_conv1d_bwd
spectral_conv2d_bwd = _c.spectral_conv2d_bwd
e3_cg_tp_bwd = _c.e3_cg_tp_bwd
gcn_aggregate_bwd = _c.gcn_aggregate_bwd
lif_step_ex_bwd = _c.lif_step_ex_bwd
aelif_step_bwd = _c.aelif_step_bwd
parallel_associative_scan_bwd = _c.parallel_associative_scan_bwd
sdpa_cached = _c.sdpa_cached
flash_attn_varlen = _c.flash_attn_varlen
flash_attn_dispatch = _c.flash_attn_dispatch
linear_attention_recurrence = _c.linear_attention_recurrence
paged_kv_scatter = _c.paged_kv_scatter
paged_attention_splitk = _c.paged_attention_splitk
absorbed_mla_paged_attention = _c.absorbed_mla_paged_attention
msa2_shared_kv_sparse_attn_fwd = _c.msa2_shared_kv_sparse_attn_fwd
msa2_shared_kv_sparse_attn_bwd = _c.msa2_shared_kv_sparse_attn_bwd
magisparse_fragment_attn_fwd = _c.magisparse_fragment_attn_fwd
quantized_linear_q4_0 = _c.quantized_linear_q4_0
sparse_conv3d_rulebook = _c.sparse_conv3d_rulebook
sparse_conv3d_rulebook_bwd = _c.sparse_conv3d_rulebook_bwd
nerf_volume_render_bwd_tensor = _c.nerf_volume_render_bwd_tensor
ball_query_gpu = _c.ball_query_gpu
scatter_sum_gpu = _c.scatter_sum_gpu
parallel_sum_squares = _c.parallel_sum_squares
compute_kernel_catalog = _c.compute_kernel_catalog

__all__ = [
    "Generator",
    "promote_dtypes",
    "add",
    "sub",
    "mul",
    "matmul",
    "quant_matmul",
    "softmax",
    "log_softmax",
    "rmsnorm",
    "layernorm",
    "groupnorm",
    "batchnorm2d",
    "swiglu",
    "geglu",
    "prelu",
    "activation",
    "unary_math",
    "sum_dim",
    "mean_dim",
    "var_dim",
    "argmax_dim",
    "topk_dim",
    "cumsum_dim",
    "cat_dim",
    "stack_dim",
    "slice_dim",
    "permute_nd",
    "where_select",
    "tril_triu",
    "sdpa",
    "rope",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose2d",
    "max_pool2d",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "fft_1d",
    "fft_2d",
    "ssm_scan",
    "parallel_associative_scan",
    "spectral_conv1d",
    "spectral_conv2d",
    "spherical_harmonics_l012",
    "e3_cg_tp",
    "ttt_linear_inner_step",
    "aelif_step",
    "bitpacked_spike_matmul",
    "moe_topk_permute",
    "moe_unpermute_combine",
    "cross_entropy_fwd_bwd",
    "mse_loss_fwd_bwd",
    "huber_loss_fwd_bwd",
    "kl_div_fwd_bwd",
    "ctc_loss_fwd_bwd",
    "triplet_margin_loss_fwd_bwd",
    "multinomial_rows",
    "add_gumbel_noise",
    "resolve_flash_attention_version",
    "binary_broadcast",
    "cmp_broadcast",
    "masked_fill",
    "logsumexp_dim",
    "index_select",
    "interpolate_2d",
    "pad_2d",
    "deform_conv2d",
    "block_diffusion_attn_fwd",
    "dlm_token_confidence_fwd",
    "engram_multihead_lookup_fwd",
    "engram_context_gate_fwd",
    "attn_res_depth_mix_fwd",
    "cascade_merge_lse",
    "l1_loss_fwd_bwd",
    "bce_with_logits_fwd_bwd",
    "nll_loss_fwd_bwd",
    "cross_entropy_ex_fwd_bwd",
    "smooth_l1_loss_fwd_bwd",
    "cosine_embedding_loss_fwd_bwd",
    "margin_ranking_loss_fwd_bwd",
    "gather_dim",
    "scatter_add_dim",
    "max_min_dim",
    "transpose_12",
    "partial_rope_fwd",
    "kv_cache_update",
    "kv_cache_slice",
    "cast_f32_to_bf16",
    "cast_bf16_to_f32",
    "matmul_ex",
    "l2_norm_sq_f32",
    "grouped_dropout",
    "log_semiring_dp_scan",
    "msa2_softmax_pool_keys_fwd",
    "rand_uniform_philox",
    "randn_philox",
    "sample_categorical_probs_f64",
    "sample_gumbel_max_logits",
    "avg_pool_keys_fwd",
    "concat_last_dim_2d_fwd",
    "row_sigmoid_scale_fwd",
    "multi_branch_init_fwd",
    "multi_branch_reduce_fwd",
    "gated_residual_mix_fwd",
    "mhc_branch_mix_fwd",
    "pack_spikes_bitpacked1",
    "unpack_spikes_bitpacked1",
    "lif_step_ex",
    "gcn_aggregate",
    "pack_msa2_score_block_u32",
    "unpack_msa2_block_id",
    "make_window",
    "zero_f32",
    "scale_inplace_f32",
    "unscale_and_check_finite",
    "unbroadcast_grad",
    "rand_like",
    "randn_like",
    "rand_rademacher_philox",
    "randint_vec",
    "sample_lossless_residual_f64",
    "resolve_compute_dispatch",
    "activation_bwd",
    "unary_math_bwd",
    "binary_broadcast_bwd",
    "softmax_bwd",
    "log_softmax_bwd",
    "logsumexp_dim_bwd",
    "rmsnorm_bwd",
    "layernorm_bwd",
    "swiglu_bwd",
    "geglu_bwd",
    "prelu_bwd",
    "bias_bwd",
    "rope_bwd",
    "sum_mean_dim_bwd",
    "var_dim_bwd",
    "max_min_dim_bwd",
    "slice_dim_bwd",
    "index_select_bwd",
    "where_select_bwd",
    "ssm_scan_bwd",
    "sgd_fused_step",
    "adamw_step",
    "lion_fused_step",
    "matmul_typed",
    "copy_back_inplace",
    "i32_tensor_from_slice",
    "msa2_exp_free_block_score_topk",
    "msa2_shared_lse_window_kl_loss",
    "sdpa_bwd",
    "embedding_bwd",
    "groupnorm_bwd",
    "conv1d_bwd",
    "conv2d_bwd",
    "lif_step_bwd",
    "eligibility_trace_update",
    "adam_fused_step",
    "rmsprop_fused_step",
    "adagrad_fused_step",
    "adadelta_fused_step",
    "nadam_fused_step",
    "radam_fused_step",
    "adafactor_step",
    "conv3d_bwd",
    "conv_transpose2d_bwd",
    "deform_conv2d_bwd",
    "batchnorm2d_bwd",
    "max_pool2d_bwd",
    "avg_pool2d_bwd",
    "adaptive_avg_pool2d_bwd",
    "interpolate_2d_bwd",
    "pad_2d_bwd",
    "spectral_conv1d_bwd",
    "spectral_conv2d_bwd",
    "e3_cg_tp_bwd",
    "gcn_aggregate_bwd",
    "lif_step_ex_bwd",
    "aelif_step_bwd",
    "parallel_associative_scan_bwd",
    "sdpa_cached",
    "flash_attn_varlen",
    "flash_attn_dispatch",
    "linear_attention_recurrence",
    "paged_kv_scatter",
    "paged_attention_splitk",
    "absorbed_mla_paged_attention",
    "msa2_shared_kv_sparse_attn_fwd",
    "msa2_shared_kv_sparse_attn_bwd",
    "magisparse_fragment_attn_fwd",
    "quantized_linear_q4_0",
    "sparse_conv3d_rulebook",
    "sparse_conv3d_rulebook_bwd",
    "nerf_volume_render_bwd_tensor",
    "ball_query_gpu",
    "scatter_sum_gpu",
    "parallel_sum_squares",
    "compute_kernel_catalog",
]
