"""`synop.compute` — Layer 1 Compute Engine ops, domain kernels, losses & Philox Generator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from synop._core import compute as _compute
from synop.amp import get_autocast_dtype as _get_autocast_dtype

if TYPE_CHECKING:
    from synop._core import Tensor


def _amp_cast(t):
    dt = _get_autocast_dtype()
    if dt is None or t is None:
        return t
    if str(t.dtype).lower() in ("f32", "float32") and not str(t.device).lower().startswith("cpu"):
        return t.cast(dt)
    return t


def matmul(a, b, transpose_b=False):
    if _get_autocast_dtype() is not None:
        a = _amp_cast(a)
        b = _amp_cast(b)
    return _compute.matmul(a, b, transpose_b)


def matmul_epilogue(a, b, transpose_b=False, bias=None, epilogue="none", device=None):
    if _get_autocast_dtype() is not None:
        a = _amp_cast(a)
        b = _amp_cast(b)
        if bias is not None:
            bias = _amp_cast(bias)
    return _compute.matmul_epilogue(a, b, transpose_b, bias, epilogue, device)


def sdpa(q, k, v, is_causal=False):
    if _get_autocast_dtype() is not None:
        q = _amp_cast(q)
        k = _amp_cast(k)
        v = _amp_cast(v)
    return _compute.sdpa(q, k, v, is_causal)

Generator = _compute.Generator
promote_dtypes = _compute.promote_dtypes
add = _compute.add
sub = _compute.sub
mul = _compute.mul
matmul_fp8 = _compute.matmul_fp8
matmul_fp4 = _compute.matmul_fp4
qkv_split_transpose = _compute.qkv_split_transpose
quant_matmul = _compute.quant_matmul
softmax = _compute.softmax
log_softmax = _compute.log_softmax
rmsnorm = _compute.rmsnorm
layernorm = _compute.layernorm
groupnorm = _compute.groupnorm
batchnorm2d = _compute.batchnorm2d
swiglu = _compute.swiglu
geglu = _compute.geglu
prelu = _compute.prelu
activation = _compute.activation
unary_math = _compute.unary_math
sum_dim = _compute.sum_dim
mean_dim = _compute.mean_dim
var_dim = _compute.var_dim
argmax_dim = _compute.argmax_dim
topk_dim = _compute.topk_dim
cumsum_dim = _compute.cumsum_dim
cat_dim = _compute.cat_dim
stack_dim = _compute.stack_dim
slice_dim = _compute.slice_dim
permute_nd = _compute.permute_nd
where_select = _compute.where_select
tril_triu = _compute.tril_triu
rope = _compute.rope
conv1d = _compute.conv1d
conv2d = _compute.conv2d
conv3d = _compute.conv3d
conv_transpose2d = _compute.conv_transpose2d
max_pool2d = _compute.max_pool2d
avg_pool2d = _compute.avg_pool2d
adaptive_avg_pool2d = _compute.adaptive_avg_pool2d
fft_1d = _compute.fft_1d
fft_2d = _compute.fft_2d
ssm_scan = _compute.ssm_scan
parallel_associative_scan = _compute.parallel_associative_scan
spectral_conv1d = _compute.spectral_conv1d
spectral_conv2d = _compute.spectral_conv2d
spherical_harmonics_l012 = _compute.spherical_harmonics_l012
e3_cg_tp = _compute.e3_cg_tp
ttt_linear_inner_step = _compute.ttt_linear_inner_step
aelif_step = _compute.aelif_step
bitpacked_spike_matmul = _compute.bitpacked_spike_matmul
moe_topk_permute = _compute.moe_topk_permute
moe_unpermute_combine = _compute.moe_unpermute_combine
cross_entropy_fwd_bwd = _compute.cross_entropy_fwd_bwd
mse_loss_fwd_bwd = _compute.mse_loss_fwd_bwd
huber_loss_fwd_bwd = _compute.huber_loss_fwd_bwd
kl_div_fwd_bwd = _compute.kl_div_fwd_bwd
ctc_loss_fwd_bwd = _compute.ctc_loss_fwd_bwd
triplet_margin_loss_fwd_bwd = _compute.triplet_margin_loss_fwd_bwd
multinomial_rows = _compute.multinomial_rows
assert_finite = _compute.assert_finite
erf_tensor = _compute.erf_tensor
erfc_tensor = _compute.erfc_tensor
lgamma_tensor = _compute.lgamma_tensor
digamma_tensor = _compute.digamma_tensor
symlog = _compute.symlog
symexp = _compute.symexp
add_gumbel_noise = _compute.add_gumbel_noise
resolve_flash_attention_version = _compute.resolve_flash_attention_version
binary_broadcast = _compute.binary_broadcast
cmp_broadcast = _compute.cmp_broadcast
masked_fill = _compute.masked_fill
logsumexp_dim = _compute.logsumexp_dim
index_select = _compute.index_select
interpolate_2d = _compute.interpolate_2d
pad_2d = _compute.pad_2d
deform_conv2d = _compute.deform_conv2d
block_diffusion_attn_fwd = _compute.block_diffusion_attn_fwd
dlm_token_confidence_fwd = _compute.dlm_token_confidence_fwd
engram_multihead_lookup_fwd = _compute.engram_multihead_lookup_fwd
engram_context_gate_fwd = _compute.engram_context_gate_fwd
attn_res_depth_mix_fwd = _compute.attn_res_depth_mix_fwd
cascade_merge_lse = _compute.cascade_merge_lse
l1_loss_fwd_bwd = _compute.l1_loss_fwd_bwd
bce_with_logits_fwd_bwd = _compute.bce_with_logits_fwd_bwd
nll_loss_fwd_bwd = _compute.nll_loss_fwd_bwd
cross_entropy_ex_fwd_bwd = _compute.cross_entropy_ex_fwd_bwd
smooth_l1_loss_fwd_bwd = _compute.smooth_l1_loss_fwd_bwd
cosine_embedding_loss_fwd_bwd = _compute.cosine_embedding_loss_fwd_bwd
margin_ranking_loss_fwd_bwd = _compute.margin_ranking_loss_fwd_bwd
gather_dim = _compute.gather_dim
scatter_add_dim = _compute.scatter_add_dim
max_min_dim = _compute.max_min_dim
transpose_12 = _compute.transpose_12
partial_rope_fwd = _compute.partial_rope_fwd
kv_cache_update = _compute.kv_cache_update
kv_cache_slice = _compute.kv_cache_slice
cast_f32_to_bf16 = _compute.cast_f32_to_bf16
cast_bf16_to_f32 = _compute.cast_bf16_to_f32
matmul_ex = _compute.matmul_ex
l2_norm_sq_f32 = _compute.l2_norm_sq_f32
grouped_dropout = _compute.grouped_dropout
log_semiring_dp_scan = _compute.log_semiring_dp_scan
msa2_softmax_pool_keys_fwd = _compute.msa2_softmax_pool_keys_fwd
rand_uniform_philox = _compute.rand_uniform_philox
randn_philox = _compute.randn_philox
sample_categorical_probs_f64 = _compute.sample_categorical_probs_f64
sample_gumbel_max_logits = _compute.sample_gumbel_max_logits
avg_pool_keys_fwd = _compute.avg_pool_keys_fwd
concat_last_dim_2d_fwd = _compute.concat_last_dim_2d_fwd
row_sigmoid_scale_fwd = _compute.row_sigmoid_scale_fwd
multi_branch_init_fwd = _compute.multi_branch_init_fwd
multi_branch_reduce_fwd = _compute.multi_branch_reduce_fwd
gated_residual_mix_fwd = _compute.gated_residual_mix_fwd
mhc_branch_mix_fwd = _compute.mhc_branch_mix_fwd
pack_spikes_bitpacked1 = _compute.pack_spikes_bitpacked1
unpack_spikes_bitpacked1 = _compute.unpack_spikes_bitpacked1
lif_step_ex = _compute.lif_step_ex
gcn_aggregate = _compute.gcn_aggregate
pack_msa2_score_block_u32 = _compute.pack_msa2_score_block_u32
unpack_msa2_block_id = _compute.unpack_msa2_block_id
make_window = _compute.make_window
zero_f32 = _compute.zero_f32
scale_inplace_f32 = _compute.scale_inplace_f32
unscale_and_check_finite = _compute.unscale_and_check_finite
unbroadcast_grad = _compute.unbroadcast_grad
rand_like = _compute.rand_like
randn_like = _compute.randn_like
rand_rademacher_philox = _compute.rand_rademacher_philox
randint_vec = _compute.randint_vec
sample_lossless_residual_f64 = _compute.sample_lossless_residual_f64
resolve_compute_dispatch = _compute.resolve_compute_dispatch
activation_bwd = _compute.activation_bwd
unary_math_bwd = _compute.unary_math_bwd
binary_broadcast_bwd = _compute.binary_broadcast_bwd
softmax_bwd = _compute.softmax_bwd
log_softmax_bwd = _compute.log_softmax_bwd
logsumexp_dim_bwd = _compute.logsumexp_dim_bwd
rmsnorm_bwd = _compute.rmsnorm_bwd
layernorm_bwd = _compute.layernorm_bwd
swiglu_bwd = _compute.swiglu_bwd
geglu_bwd = _compute.geglu_bwd
prelu_bwd = _compute.prelu_bwd
bias_bwd = _compute.bias_bwd
rope_bwd = _compute.rope_bwd
sum_mean_dim_bwd = _compute.sum_mean_dim_bwd
var_dim_bwd = _compute.var_dim_bwd
max_min_dim_bwd = _compute.max_min_dim_bwd
slice_dim_bwd = _compute.slice_dim_bwd
index_select_bwd = _compute.index_select_bwd
where_select_bwd = _compute.where_select_bwd
ssm_scan_bwd = _compute.ssm_scan_bwd
sgd_fused_step = _compute.sgd_fused_step
adamw_step = _compute.adamw_step
lion_fused_step = _compute.lion_fused_step
matmul_typed = _compute.matmul_typed
copy_back_inplace = _compute.copy_back_inplace
i32_tensor_from_slice = _compute.i32_tensor_from_slice
msa2_exp_free_block_score_topk = _compute.msa2_exp_free_block_score_topk
msa2_shared_lse_window_kl_loss = _compute.msa2_shared_lse_window_kl_loss
sdpa_bwd = _compute.sdpa_bwd
embedding_bwd = _compute.embedding_bwd
groupnorm_bwd = _compute.groupnorm_bwd
conv1d_bwd = _compute.conv1d_bwd
conv2d_bwd = _compute.conv2d_bwd
lif_step_bwd = _compute.lif_step_bwd
eligibility_trace_update = _compute.eligibility_trace_update
adam_fused_step = _compute.adam_fused_step
rmsprop_fused_step = _compute.rmsprop_fused_step
adagrad_fused_step = _compute.adagrad_fused_step
adadelta_fused_step = _compute.adadelta_fused_step
nadam_fused_step = _compute.nadam_fused_step
radam_fused_step = _compute.radam_fused_step
adafactor_step = _compute.adafactor_step
conv3d_bwd = _compute.conv3d_bwd
conv_transpose2d_bwd = _compute.conv_transpose2d_bwd
deform_conv2d_bwd = _compute.deform_conv2d_bwd
batchnorm2d_bwd = _compute.batchnorm2d_bwd
max_pool2d_bwd = _compute.max_pool2d_bwd
avg_pool2d_bwd = _compute.avg_pool2d_bwd
adaptive_avg_pool2d_bwd = _compute.adaptive_avg_pool2d_bwd
interpolate_2d_bwd = _compute.interpolate_2d_bwd
pad_2d_bwd = _compute.pad_2d_bwd
spectral_conv1d_bwd = _compute.spectral_conv1d_bwd
spectral_conv2d_bwd = _compute.spectral_conv2d_bwd
e3_cg_tp_bwd = _compute.e3_cg_tp_bwd
gcn_aggregate_bwd = _compute.gcn_aggregate_bwd
lif_step_ex_bwd = _compute.lif_step_ex_bwd
aelif_step_bwd = _compute.aelif_step_bwd
parallel_associative_scan_bwd = _compute.parallel_associative_scan_bwd
sdpa_cached = _compute.sdpa_cached
flash_attn_varlen = _compute.flash_attn_varlen
flash_attn_dispatch = _compute.flash_attn_dispatch
linear_attention_recurrence = _compute.linear_attention_recurrence
paged_kv_scatter = _compute.paged_kv_scatter
paged_attention_splitk = _compute.paged_attention_splitk
absorbed_mla_paged_attention = _compute.absorbed_mla_paged_attention
msa2_shared_kv_sparse_attn_fwd = _compute.msa2_shared_kv_sparse_attn_fwd
msa2_shared_kv_sparse_attn_bwd = _compute.msa2_shared_kv_sparse_attn_bwd
magisparse_fragment_attn_fwd = _compute.magisparse_fragment_attn_fwd
quantized_linear_q4_0 = _compute.quantized_linear_q4_0
sparse_conv3d_rulebook = _compute.sparse_conv3d_rulebook
sparse_conv3d_rulebook_bwd = _compute.sparse_conv3d_rulebook_bwd
nerf_volume_render_bwd_tensor = _compute.nerf_volume_render_bwd_tensor
ball_query_gpu = _compute.ball_query_gpu
scatter_sum_gpu = _compute.scatter_sum_gpu
parallel_sum_squares = _compute.parallel_sum_squares
compute_kernel_catalog = _compute.compute_kernel_catalog


def quantize_fp8_e4m3(w: Tensor, per_channel: bool = True) -> tuple[Tensor, Tensor]:
    """Quantizes a 2D weight matrix `[N, K]` to FP8 E4M3FN plus per-channel or per-tensor F32 scales."""
    return _compute.quantize_fp8_e4m3(w, per_channel=per_channel)


def quantize_fp8_e5m2(w: Tensor, per_channel: bool = True) -> tuple[Tensor, Tensor]:
    """Quantizes a 2D weight matrix `[N, K]` to FP8 E5M2 plus per-channel or per-tensor F32 scales."""
    return _compute.quantize_fp8_e5m2(w, per_channel=per_channel)


def fp8_scaled_linear(
    x: Tensor,
    w_fp8: Tensor,
    w_scale: Tensor,
    is_e5m2: bool = False,
    bias: Tensor | None = None,
) -> Tensor:
    """Computes FP8 scaled linear `x @ (w_scale * dequant_fp8(w_fp8))^T (+ bias)`."""
    return _compute.fp8_scaled_linear(x, w_fp8, w_scale, is_e5m2=is_e5m2, bias=bias)


def fused_residual_rmsnorm(
    residual: Tensor,
    delta: Tensor,
    weight: Tensor,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Single-launch fused residual addition and RMSNorm returning `(new_residual, normed)`."""
    return _compute.fused_residual_rmsnorm(residual, delta, weight, eps=eps)


def fused_silu_mul(gate: Tensor, up: Tensor) -> Tensor:
    """Single-launch fused elementwise `silu(gate) * up`."""
    return _compute.fused_silu_mul(gate, up)


def pack_gguf_q4_0(w: Tensor) -> Tensor:
    """Packs a 2D weight matrix `[N, K]` into GGUF `Q4_0` wire blocks (`18B / 32e`) as `U8`."""
    return _compute.pack_gguf_q4_0(w)


def pack_gguf_q8_0(w: Tensor) -> Tensor:
    """Packs a 2D weight matrix `[N, K]` into GGUF `Q8_0` wire blocks (`34B / 32e`) as `U8`."""
    return _compute.pack_gguf_q8_0(w)


def pack_gguf_q4_k(w: Tensor) -> Tensor:
    """Packs a 2D weight matrix `[N, K]` into GGUF `Q4_K` super-blocks (`144B / 256e`) as `U8`."""
    return _compute.pack_gguf_q4_k(w)


def pack_gguf_q6_k(w: Tensor) -> Tensor:
    """Packs a 2D weight matrix `[N, K]` into GGUF `Q6_K` super-blocks (`210B / 256e`) as `U8`."""
    return _compute.pack_gguf_q6_k(w)


def quantized_linear_gguf(
    x: Tensor,
    raw_blocks: Tensor,
    out_features: int,
    in_features: int,
    scheme: str = "q4_k",
    bias: Tensor | None = None,
) -> Tensor:
    """Fused GGUF block-quantized linear projection supporting `q4_0`, `q8_0`, `q4_k`, and `q6_k`."""
    return _compute.quantized_linear_gguf(
        x,
        raw_blocks,
        out_features,
        in_features,
        scheme=scheme,
        bias=bias,
    )


def pack_group_int4_weights(
    w: Tensor,
    group_size: int = 128,
    symmetric: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Packs 2D weights `[N, K]` into canonical N-major Group-INT4 `(qweight, scales, qzeros)`."""
    return _compute.pack_group_int4_weights(w, group_size=group_size, symmetric=symmetric)


def quantized_linear_group_int4(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    group_size: int = 128,
    qzeros: Tensor | None = None,
    bias: Tensor | None = None,
) -> Tensor:
    """Fused Group-INT4 dequant-linear projection supporting asymmetric `qzeros` or symmetric zero-point `8`."""
    return _compute.quantized_linear_group_int4(
        x,
        qweight,
        scales,
        group_size=group_size,
        qzeros=qzeros,
        bias=bias,
    )


def gated_deltaproduct_recurrence(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    state: Tensor,
    allow_neg_eigval: bool = True,
) -> Tensor:
    """Householder Gated DeltaProduct (GDP) linear RNN recurrence updating `state` in-place and returning output `[B, S, H_v, D_v]`."""
    return _compute.gated_deltaproduct_recurrence(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        allow_neg_eigval=bool(allow_neg_eigval),
    )


def adaln_rmsnorm(
    x: Tensor,
    weight: Tensor,
    scale: Tensor,
    shift: Tensor,
    eps: float = 1e-5,
) -> Tensor:
    """AdaLN-modulated RMSNorm: `(x * rsqrt(mean(x^2, -1) + eps) * weight) * (1.0 + scale) + shift`."""
    return _compute.adaln_rmsnorm(x, weight, scale, shift, eps=float(eps))


def adaptive_delta_state_update(
    state: Tensor,
    proposal: Tensor,
    gate_logits: Tensor,
    base_alpha_raw: Tensor,
) -> Tensor:
    """Gated adaptive-delta state update: `state + sigmoid(gate_logits) * softplus(base_alpha_raw) * (proposal - state)`."""
    return _compute.adaptive_delta_state_update(state, proposal, gate_logits, base_alpha_raw)


def radial_spatiotemporal_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    frames: int,
    spatial_tokens: int,
    base_band_width: int,
    causal_temporal: bool = False,
) -> tuple[Tensor, float]:
    """Hierarchical O(N log N) radial spatiotemporal sparse attention over 3D `(T, S)` sequences."""
    out, density = _compute.radial_spatiotemporal_attn(
        q,
        k,
        v,
        int(frames),
        int(spatial_tokens),
        int(base_band_width),
        causal_temporal=bool(causal_temporal),
    )
    return out, float(density)


def svg2_semantic_block_sparse_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    num_clusters: int,
    top_k_clusters: int,
    kmeans_iters: int = 4,
    causal: bool = False,
) -> tuple[Tensor, float]:
    """Deterministic semantic k-means permutation + centroid-routed block-sparse attention (SVG2)."""
    out, density = _compute.svg2_semantic_block_sparse_attn(
        q,
        k,
        v,
        int(num_clusters),
        int(top_k_clusters),
        kmeans_iters=int(kmeans_iters),
        causal=bool(causal),
    )
    return out, float(density)


def sage_smooth_quant_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_size: int = 16,
    causal: bool = False,
) -> Tensor:
    """Outlier-smoothed per-block symmetric INT8 quantized attention (SageAttention)."""
    return _compute.sage_smooth_quant_attn(
        q,
        k,
        v,
        block_size=int(block_size),
        causal=bool(causal),
    )


def tdt_transducer_forward_loss(
    token_logits: Tensor,
    duration_logits: Tensor,
    targets: Sequence[Sequence[int]],
    input_lengths: Sequence[int],
    durations: Sequence[int],
    blank_id: int = 0,
) -> float:
    """Exact log-space Token-and-Duration Transducer (TDT) forward negative log-likelihood loss."""
    return float(
        _compute.tdt_transducer_forward_loss(
            token_logits,
            duration_logits,
            [[int(tok) for tok in seq] for seq in targets],
            [int(length) for length in input_lengths],
            [int(dur) for dur in durations],
            blank_id=int(blank_id),
        )
    )


def tdt_greedy_decode(
    token_logits: Tensor,
    duration_logits: Tensor,
    durations: Sequence[int],
    blank_id: int = 0,
    max_symbols_per_step: int = 10,
) -> tuple[list[int], list[int], int]:
    """Single-utterance Token-and-Duration Transducer greedy decoding with multi-frame skipping."""
    tokens, timestamps, skipped = _compute.tdt_greedy_decode(
        token_logits,
        duration_logits,
        [int(dur) for dur in durations],
        blank_id=int(blank_id),
        max_symbols_per_step=int(max_symbols_per_step),
    )
    return list(tokens), list(timestamps), int(skipped)


def fast_dct_action_encode(
    actions: Tensor,
    scale: float = 10.0,
) -> tuple[Tensor, Tensor]:
    """Orthonormal Type-II DCT action-chunk encoder along horizon axis `H` of `[B, H, A]`."""
    return _compute.fast_dct_action_encode(actions, scale=float(scale))


def fast_dct_action_decode(
    tokens: Tensor,
    scale: float = 10.0,
) -> Tensor:
    """Dequantization + orthonormal Type-III IDCT action-chunk decoder along horizon axis `H`."""
    return _compute.fast_dct_action_decode(tokens, scale=float(scale))


def cute_swizzle_offset(
    b_bits: int,
    m_base: int,
    s_shift: int,
    offset: int,
) -> int:
    """Applies exact involutive CuTe XOR SMEM swizzle `Swizzle<B, M, S>` to `offset`."""
    return int(_compute.cute_swizzle_offset(int(b_bits), int(m_base), int(s_shift), int(offset)))


def evt_matmul(
    a: Tensor,
    b: Tensor,
    transpose_b: bool = False,
    bias: Tensor | None = None,
    residual: Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    activation: str = "none",
    round_bf16: bool = False,
) -> Tensor:
    """Fused CUTLASS 3.x EVT GEMM supporting `'none'`, `'relu'`, `'gelu'`, `'silu'`, and `'swiglu_interleaved'`."""
    return _compute.evt_matmul(
        a,
        b,
        transpose_b=bool(transpose_b),
        bias=bias,
        residual=residual,
        alpha=float(alpha),
        beta=float(beta),
        activation=str(activation),
        round_bf16=bool(round_bf16),
    )


def subcubic_select_plan(
    m: int,
    n: int,
    k: int,
    recursion: str | int | None = None,
    precision: str = "fp32",
    enable_permutation: bool = True,
    cubic_cutoff_min_dim: int = 2048,
    sw2_min_dim: int = 8192,
) -> dict[str, Any]:
    """Selects a SubCubic-LLM (`arXiv:2612.40290`) Strassen-Winograd recursion plan for `(m, n, k)`."""
    return dict(
        _compute.subcubic_select_plan(
            int(m),
            int(n),
            int(k),
            recursion=recursion,
            precision=str(precision),
            enable_permutation=bool(enable_permutation),
            cubic_cutoff_min_dim=int(cubic_cutoff_min_dim),
            sw2_min_dim=int(sw2_min_dim),
        )
    )


def subcubic_matmul(
    a: Tensor,
    b: Tensor,
    recursion: str | int | None = None,
    precision: str = "fp32",
    enable_permutation: bool = True,
    cubic_cutoff_min_dim: int = 2048,
    sw2_min_dim: int = 8192,
    seed: int = 0x5B0C_0B1C_CAFE_BABE,
) -> Tensor:
    """Executes SubCubic-LLM (`arXiv:2612.40290`) Strassen-Winograd GEMM `a @ b`."""
    return _compute.subcubic_matmul(
        a,
        b,
        recursion=recursion,
        precision=str(precision),
        enable_permutation=bool(enable_permutation),
        cubic_cutoff_min_dim=int(cubic_cutoff_min_dim),
        sw2_min_dim=int(sw2_min_dim),
        seed=int(seed),
    )


def subcubic_matmul_swiglu_fused(
    x: Tensor,
    w_up: Tensor,
    w_gate: Tensor,
    recursion: str | int | None = None,
    precision: str = "fp32",
    enable_permutation: bool = True,
    cubic_cutoff_min_dim: int = 2048,
    sw2_min_dim: int = 8192,
    seed: int = 0x5B0C_0B1C_CAFE_BABE,
) -> Tensor:
    """Executes SubCubic-LLM (`arXiv:2612.40290`) GEMM with column-interleaved SwiGLU epilogue fusion."""
    return _compute.subcubic_matmul_swiglu_fused(
        x,
        w_up,
        w_gate,
        recursion=recursion,
        precision=str(precision),
        enable_permutation=bool(enable_permutation),
        cubic_cutoff_min_dim=int(cubic_cutoff_min_dim),
        sw2_min_dim=int(sw2_min_dim),
        seed=int(seed),
    )


__all__ = [
    "Generator",
    "promote_dtypes",
    "add",
    "sub",
    "mul",
    "matmul",
    "matmul_epilogue",
    "matmul_fp8",
    "matmul_fp4",
    "qkv_split_transpose",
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
    "assert_finite",
    "erf_tensor",
    "erfc_tensor",
    "lgamma_tensor",
    "digamma_tensor",
    "symlog",
    "symexp",
    "quantize_fp8_e4m3",
    "quantize_fp8_e5m2",
    "fp8_scaled_linear",
    "fused_residual_rmsnorm",
    "fused_silu_mul",
    "pack_gguf_q4_0",
    "pack_gguf_q8_0",
    "pack_gguf_q4_k",
    "pack_gguf_q6_k",
    "quantized_linear_gguf",
    "pack_group_int4_weights",
    "quantized_linear_group_int4",
    "gated_deltaproduct_recurrence",
    "adaln_rmsnorm",
    "adaptive_delta_state_update",
    "radial_spatiotemporal_attn",
    "svg2_semantic_block_sparse_attn",
    "sage_smooth_quant_attn",
    "tdt_transducer_forward_loss",
    "tdt_greedy_decode",
    "fast_dct_action_encode",
    "fast_dct_action_decode",
    "cute_swizzle_offset",
    "evt_matmul",
    "subcubic_select_plan",
    "subcubic_matmul",
    "subcubic_matmul_swiglu_fused",
]
