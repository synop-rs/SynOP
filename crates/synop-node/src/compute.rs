//! Node-API v9 bindings for SynOP Layer 1 Compute Engine (`synop-compute`).

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    absorbed_mla_paged_attention, activation, activation_bwd, adadelta_fused_step, adafactor_step,
    adagrad_fused_step, adam_fused_step, adamw_step, adaptive_avg_pool2d, adaptive_avg_pool2d_bwd,
    add, add_bias, add_gumbel_noise_f64, aelif_step, aelif_step_bwd, argmax_dim,
    attn_res_depth_mix_fwd, avg_pool2d, avg_pool2d_bwd, avg_pool_keys_fwd, ball_query_gpu,
    batchnorm2d, batchnorm2d_bwd, bce_with_logits_fwd_bwd, bernoulli_tensor, bias_bwd,
    binary_broadcast, binary_broadcast_bwd, bitpacked_spike_matmul, block_diffusion_attn_fwd,
    cascade_merge_lse, cast_bf16_to_f32, cast_f32_to_bf16, cat_dim, cmp_broadcast,
    concat_last_dim_2d_fwd, conv1d, conv1d_bwd, conv2d, conv2d_bwd, conv3d, conv3d_bwd,
    conv_transpose2d, conv_transpose2d_bwd, copy_back_inplace, cosine_embedding_loss_fwd_bwd,
    cross_entropy_ex_fwd_bwd, cross_entropy_fwd_bwd, ctc_loss_fwd_bwd, cumsum_dim, deform_conv2d,
    deform_conv2d_bwd, dlm_token_confidence_fwd, dropout, e3_cg_tp, e3_cg_tp_bwd,
    eligibility_trace_update, embedding, embedding_bwd, engram_context_gate_fwd,
    engram_multihead_lookup_fwd, fft_1d, fft_2d, flash_attn_dispatch, flash_attn_varlen,
    gated_residual_mix_fwd, gather_dim, gcn_aggregate, gcn_aggregate_bwd, geglu, geglu_bwd,
    grouped_dropout, groupnorm, groupnorm_bwd, huber_loss_fwd_bwd, i32_tensor_from_slice,
    index_select, index_select_bwd, interpolate_2d, interpolate_2d_bwd, kl_div_fwd_bwd,
    kv_cache_slice, kv_cache_update, l1_loss_fwd_bwd, l2_norm_sq_f32, layernorm, layernorm_bwd,
    lif_step, lif_step_bwd, lif_step_ex, lif_step_ex_bwd, linear_attention_recurrence,
    lion_fused_step, log_semiring_dp_scan, log_softmax, log_softmax_bwd, logsumexp_dim,
    logsumexp_dim_bwd, magisparse_fragment_attn_fwd, make_window, margin_ranking_loss_fwd_bwd,
    masked_fill, matmul, matmul_ex, matmul_typed, max_min_dim, max_min_dim_bwd, max_pool2d,
    max_pool2d_bwd, mean_dim, mhc_branch_mix_fwd, moe_topk_permute_fwd, moe_unpermute_combine_fwd,
    msa2_exp_free_block_score_topk, msa2_shared_kv_sparse_attn_bwd, msa2_shared_kv_sparse_attn_fwd,
    msa2_shared_lse_window_kl_loss, msa2_softmax_pool_keys_fwd, mse_loss_fwd_bwd, mul,
    multi_branch_init_fwd, multi_branch_reduce_fwd, multinomial_rows, nadam_fused_step,
    nerf_volume_render_bwd_tensor, nll_loss_fwd_bwd, pack_msa2_score_block_u32,
    pack_spikes_bitpacked1, pad_2d, pad_2d_bwd, paged_attention_splitk, paged_kv_scatter,
    parallel_associative_scan, parallel_associative_scan_bwd, parallel_for_ctx, parallel_for_range,
    partial_rope_fwd, permute_nd, prelu, prelu_bwd, promote_dtypes, quant_matmul,
    quantized_linear_q4_0, radam_fused_step, rand_like, rand_rademacher_philox, rand_tensor,
    rand_uniform_philox, randint_vec, randn_like, randn_philox, randn_tensor,
    resolve_dispatch_mode, resolve_domain_route, resolve_flash_attention_version, rmsnorm,
    rmsnorm_bwd, rmsprop_fused_step, rope, rope_bwd, row_sigmoid_scale_fwd,
    sample_categorical_probs_f64, sample_gumbel_max_logits, sample_logit_normal_timesteps,
    sample_lossless_residual_f64, scale_inplace_f32, scatter_add_dim, scatter_sum_gpu, sdpa,
    sdpa_bwd, sdpa_cached, sgd_fused_step, shared_cpu_bridge_ctx, slice_dim, slice_dim_bwd,
    smooth_l1_loss_fwd_bwd, softmax, softmax_bwd, sparse_conv3d_rulebook,
    sparse_conv3d_rulebook_bwd, spectral_conv1d, spectral_conv1d_bwd, spectral_conv2d_bwd,
    spectral_conv2d_fwd, spherical_harmonics_l012, ssm_scan, ssm_scan_bwd, stack_dim, sub, sum_dim,
    sum_mean_dim_bwd, swiglu, swiglu_bwd, topk_dim, transpose_12, tril_triu,
    triplet_margin_loss_fwd_bwd, ttt_linear_inner_step, unary_math, unary_math_bwd,
    unbroadcast_grad, unpack_msa2_block_id, unpack_spikes_bitpacked1, unscale_and_check_finite,
    var_dim, var_dim_bwd, where_select, where_select_bwd, zero_f32, ActivationOp, AelifParams,
    BackendRegistry, BinaryBroadcastOp, BlockDiffMaskTag, CmpOp, FlashAttnBackendRegistry,
    FlashAttnCallDesc, Generator, GeneratorArg, InterpolateMode, KvCacheStorageMode,
    LinearAttnRecurrenceMode, LogSemiringMode, LossReduction, PadMode, PagedAttentionParams,
    QuantizedTensorQ4_0, SpikeResetMode, SurrogateGradKind, UnaryMathOp, VarlenFlashAttnParams,
    VoxelRulebook, WindowKind, AUDIO_VISION_3D_CUDA_SRC, C64, FLASH_ATTN_TILED_CUDA_SRC,
};
use synop_dtype::{PhiloxKey, PhiloxRng, RngDomain, ScalarDType, StorageFormat};
use synop_hal::GpuArchProfile;
use synop_opschema::OpDomainTag;

use crate::foundation::parse_dtype;
use crate::{compute_err, cpu_ctx, NativeTensor};

fn resolve_dim(rank: usize, dim: i32) -> Result<usize> {
    let r = rank as i32;
    let d = if dim < 0 { r + dim } else { dim };
    if d < 0 || d >= r {
        return Err(Error::new(
            Status::InvalidArg,
            format!("dimension {dim} out of range for rank {rank}"),
        ));
    }
    Ok(d as usize)
}

fn parse_activation(name: &str, alpha: f32) -> Result<ActivationOp> {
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
        other => Err(Error::from_reason(format!("unknown activation '{other}'"))),
    }
}

fn parse_unary(name: &str, p1: f32, p2: f32) -> Result<UnaryMathOp> {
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
        other => Err(Error::from_reason(format!("unknown unary op '{other}'"))),
    }
}

fn parse_binary_broadcast(op: &str) -> Result<BinaryBroadcastOp> {
    match op.to_ascii_lowercase().as_str() {
        "add" => Ok(BinaryBroadcastOp::Add),
        "sub" => Ok(BinaryBroadcastOp::Sub),
        "mul" => Ok(BinaryBroadcastOp::Mul),
        "div" => Ok(BinaryBroadcastOp::Div),
        "max" => Ok(BinaryBroadcastOp::Max),
        "min" => Ok(BinaryBroadcastOp::Min),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown binary op '{other}'"),
        )),
    }
}

fn parse_cmp_op(op: &str) -> Result<CmpOp> {
    match op.to_ascii_lowercase().as_str() {
        "eq" => Ok(CmpOp::Eq),
        "ne" => Ok(CmpOp::Ne),
        "lt" => Ok(CmpOp::Lt),
        "le" => Ok(CmpOp::Le),
        "gt" => Ok(CmpOp::Gt),
        "ge" => Ok(CmpOp::Ge),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown cmp op '{other}'"),
        )),
    }
}

fn parse_interpolate_mode(mode: &str) -> Result<InterpolateMode> {
    match mode.to_ascii_lowercase().as_str() {
        "nearest" => Ok(InterpolateMode::Nearest),
        "bilinear" => Ok(InterpolateMode::Bilinear),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown InterpolateMode '{other}'"),
        )),
    }
}

fn parse_pad_mode(mode: &str) -> Result<PadMode> {
    match mode.to_ascii_lowercase().as_str() {
        "zero" | "constant" => Ok(PadMode::Zero),
        "reflect" | "reflection" => Ok(PadMode::Reflection),
        "replicate" | "replication" => Ok(PadMode::Replication),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown PadMode '{other}'"),
        )),
    }
}

fn parse_loss_reduction(name: &str) -> Result<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown LossReduction '{other}'"),
        )),
    }
}

fn parse_surrogate_grad(name: &str) -> Result<SurrogateGradKind> {
    match name.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => Ok(SurrogateGradKind::FastSigmoid),
        "atan" => Ok(SurrogateGradKind::Atan),
        "superspike" | "super_spike" => Ok(SurrogateGradKind::SuperSpike),
        "triangular" => Ok(SurrogateGradKind::Triangular),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown SurrogateGradKind '{other}'"),
        )),
    }
}

fn parse_reset_mode(name: &str) -> Result<SpikeResetMode> {
    match name.to_ascii_lowercase().as_str() {
        "soft" | "subtract" | "subtract_soft" => Ok(SpikeResetMode::SubtractSoft),
        "hard" | "zero" | "zero_hard" => Ok(SpikeResetMode::ZeroHard),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown SpikeResetMode '{other}'"),
        )),
    }
}

fn parse_kv_cache_mode(name: &str) -> Result<KvCacheStorageMode> {
    match name.to_ascii_lowercase().as_str() {
        "f32" => Ok(KvCacheStorageMode::F32),
        "int8" | "int8_per_token" => Ok(KvCacheStorageMode::Int8PerToken),
        "fp8" | "fp8_e4m3_per_token" => Ok(KvCacheStorageMode::Fp8E4M3PerToken),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown KvCacheStorageMode '{other}'"),
        )),
    }
}

fn parse_aelif_preset(name: &str) -> Result<AelifParams> {
    match name.to_ascii_lowercase().as_str() {
        "adapting" | "rs" | "default" => Ok(AelifParams::adapting()),
        "bursting" => Ok(AelifParams::bursting()),
        "tonic" => Ok(AelifParams::tonic()),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown AELIF preset '{other}'"),
        )),
    }
}

fn parse_usize2(v: &[u32], name: &str) -> Result<[usize; 2]> {
    if v.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must be a length-2 array"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize])
}

fn parse_usize3(v: &[u32], name: &str) -> Result<[usize; 3]> {
    if v.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must be a length-3 array"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize])
}

fn parse_usize4(v: &[u32], name: &str) -> Result<[usize; 4]> {
    if v.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must be a length-4 array"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
}

fn parse_coords4(coords: Vec<Vec<i32>>) -> Result<Vec<[i32; 4]>> {
    let mut out = Vec::with_capacity(coords.len());
    for (i, c) in coords.into_iter().enumerate() {
        if c.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("coords[{i}] must have length 4, got {}", c.len()),
            ));
        }
        out.push([c[0], c[1], c[2], c[3]]);
    }
    Ok(out)
}

/// Counter-based Philox tensor RNG (`synop_compute::Generator`).
#[napi]
pub struct NativeGenerator {
    inner: Generator,
}

#[napi]
impl NativeGenerator {
    #[napi(constructor)]
    pub fn new(seed: Option<BigInt>, domain: Option<BigInt>) -> Self {
        let s = seed.map_or(42, |b| b.get_u64().1);
        let inner = match domain {
            Some(d) => Generator::with_domain(s, d.get_u64().1),
            None => Generator::manual_seed(s),
        };
        Self { inner }
    }

    #[napi]
    pub fn manual_seed(&mut self, seed: BigInt) {
        self.inner.reseed(seed.get_u64().1);
    }

    #[napi]
    pub fn rand(&mut self, shape: Vec<i64>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let t = rand_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(t))
    }

    #[napi]
    pub fn randn(&mut self, shape: Vec<i64>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let t = randn_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(t))
    }

    #[napi]
    pub fn bernoulli(&mut self, probs: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let t = bernoulli_tensor(&ctx, probs.tensor_ref()?, &mut self.inner).map_err(compute_err)?;
        Ok(NativeTensor::from_inner(t))
    }

    #[napi]
    pub fn multinomial_rows(
        &mut self,
        probs_2d: Float32Array,
        rows: u32,
        cols: u32,
        num_samples: u32,
        replacement: Option<bool>,
    ) -> Result<Vec<Vec<u32>>> {
        multinomial_rows(
            probs_2d.as_ref(),
            rows as usize,
            cols as usize,
            num_samples as usize,
            replacement.unwrap_or(true),
            &mut self.inner,
        )
        .map_err(compute_err)
    }
}

#[napi]
pub fn compute_promote_dtypes(a: String, b: String) -> Result<String> {
    let da = parse_dtype(&a)?;
    let db = parse_dtype(&b)?;
    let out = promote_dtypes(da, db).map_err(compute_err)?;
    Ok(out.canonical_name().to_string())
}

#[napi]
pub fn compute_resolve_flash_attn_version(major: u32, minor: u32) -> Result<String> {
    let profile = GpuArchProfile::from_cuda_sm(major as u16, minor as u16);
    let ver = resolve_flash_attention_version(&profile, None).map_err(compute_err)?;
    Ok(ver.as_str().to_string())
}

#[napi(object)]
pub struct ComputeDispatchInfo {
    pub mode: String,
    pub route: String,
}

#[napi]
pub fn compute_resolve_dispatch() -> Result<ComputeDispatchInfo> {
    let ctx = cpu_ctx()?;
    let m = resolve_dispatch_mode(&ctx).map_err(compute_err)?;
    let r = resolve_domain_route(&ctx, OpDomainTag::LINALG, StorageFormat::Dense(ScalarDType::F32))
        .map_err(compute_err)?;
    Ok(ComputeDispatchInfo {
        mode: format!("{m:?}"),
        route: format!("{r:?}"),
    })
}

#[napi]
pub fn compute_add(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        add(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sub(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        sub(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_mul(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        mul(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_matmul(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_b: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        matmul(&ctx, a.tensor_ref()?, b.tensor_ref()?, transpose_b.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_softmax(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        softmax(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_log_softmax(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        log_softmax(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rmsnorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let (y, _rstd) = rmsnorm(&ctx, x.tensor_ref()?, weight.tensor_ref()?, eps.unwrap_or(1e-5) as f32)
        .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(y))
}

#[napi]
pub fn compute_layernorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    bias: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let (y, _, _) = layernorm(
        &ctx,
        x.tensor_ref()?,
        weight.tensor_ref()?,
        bias.tensor_ref()?,
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(y))
}

#[napi]
pub fn compute_groupnorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    bias: &NativeTensor,
    num_groups: u32,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let (y, _, _) = groupnorm(
        &ctx,
        x.tensor_ref()?,
        weight.tensor_ref()?,
        bias.tensor_ref()?,
        num_groups as usize,
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(y))
}

#[napi]
pub fn compute_swiglu(gate: &NativeTensor, up: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        swiglu(&ctx, gate.tensor_ref()?, up.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_geglu(gate: &NativeTensor, up: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        geglu(&ctx, gate.tensor_ref()?, up.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_activation(
    x: &NativeTensor,
    kind: String,
    alpha: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let op = parse_activation(&kind, alpha.unwrap_or(0.01) as f32)?;
    Ok(NativeTensor::from_inner(
        activation(&ctx, x.tensor_ref()?, op).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_unary_math(
    x: &NativeTensor,
    op: String,
    p1: Option<f64>,
    p2: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let uop = parse_unary(&op, p1.unwrap_or(0.0) as f32, p2.unwrap_or(1.0) as f32)?;
    Ok(NativeTensor::from_inner(
        unary_math(&ctx, x.tensor_ref()?, uop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sum_dim(
    x: &NativeTensor,
    dim: i32,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        sum_dim(&ctx, xr, d, keepdim.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_mean_dim(
    x: &NativeTensor,
    dim: i32,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        mean_dim(&ctx, xr, d, keepdim.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_var_dim(
    x: &NativeTensor,
    dim: i32,
    unbiased: Option<bool>,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        var_dim(&ctx, xr, d, unbiased.unwrap_or(true), keepdim.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_argmax_dim(x: &NativeTensor, dim: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        argmax_dim(&ctx, xr, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cat_dim(tensors: Vec<&NativeTensor>, dim: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    if tensors.is_empty() {
        return Err(Error::new(Status::InvalidArg, "cat_dim requires non-empty tensor list"));
    }
    let mut refs = Vec::with_capacity(tensors.len());
    for t in tensors {
        refs.push(t.tensor_ref()?);
    }
    let d = resolve_dim(refs[0].rank(), dim)?;
    Ok(NativeTensor::from_inner(
        cat_dim(&ctx, &refs, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_stack_dim(tensors: Vec<&NativeTensor>, dim: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    if tensors.is_empty() {
        return Err(Error::new(Status::InvalidArg, "stack_dim requires non-empty tensor list"));
    }
    let mut refs = Vec::with_capacity(tensors.len());
    for t in tensors {
        refs.push(t.tensor_ref()?);
    }
    let d = resolve_dim(refs[0].rank() + 1, dim)?;
    Ok(NativeTensor::from_inner(
        stack_dim(&ctx, &refs, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_slice_dim(
    x: &NativeTensor,
    dim: i32,
    start: u32,
    end: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        slice_dim(&ctx, xr, d, start as usize, end as usize).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_permute_nd(x: &NativeTensor, order: Vec<u32>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let perm: Vec<usize> = order.into_iter().map(|d| d as usize).collect();
    Ok(NativeTensor::from_inner(
        permute_nd(&ctx, x.tensor_ref()?, &perm).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cumsum_dim(
    x: &NativeTensor,
    dim: i32,
    reverse: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        cumsum_dim(&ctx, xr, d, reverse.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_logsumexp_dim(
    x: &NativeTensor,
    dim: i32,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        logsumexp_dim(&ctx, xr, d, keepdim.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_where_select(
    cond: &NativeTensor,
    a: &NativeTensor,
    b: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        where_select(&ctx, cond.tensor_ref()?, a.tensor_ref()?, b.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_masked_fill(
    x: &NativeTensor,
    mask: &NativeTensor,
    fill_val: f64,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        masked_fill(&ctx, x.tensor_ref()?, mask.tensor_ref()?, fill_val as f32)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_tril_triu(
    x: &NativeTensor,
    diagonal: Option<i32>,
    upper: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        tril_triu(&ctx, x.tensor_ref()?, diagonal.unwrap_or(0), upper.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_topk_dim(
    x: &NativeTensor,
    k: u32,
    dim: i32,
    largest: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    let (vals, idx) = topk_dim(&ctx, xr, k as usize, d, largest.unwrap_or(true))
        .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(vals),
        NativeTensor::from_inner(idx),
    ])
}

#[napi]
pub fn compute_sdpa(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    is_causal: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (out, lse) = sdpa(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        is_causal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(out),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub struct NativeFlashAttnDispatchResult {
    output: synop_compute::DenseTensor,
    lse: synop_compute::DenseTensor,
    selected_version: String,
    provider_name: String,
}

#[napi]
impl NativeFlashAttnDispatchResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }
    #[napi]
    pub fn lse(&self) -> NativeTensor {
        NativeTensor::from_inner(self.lse.clone())
    }
    #[napi(getter)]
    pub fn selected_version(&self) -> String {
        self.selected_version.clone()
    }
    #[napi(getter)]
    pub fn provider_name(&self) -> String {
        self.provider_name.clone()
    }
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_flash_attn_dispatch(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    scale: f64,
    is_causal: Option<bool>,
    sliding_window: Option<u32>,
    logit_softcap: Option<f64>,
) -> Result<NativeFlashAttnDispatchResult> {
    let ctx = cpu_ctx()?;
    let desc = FlashAttnCallDesc {
        q: q.tensor_ref()?,
        k: k.tensor_ref()?,
        v: v.tensor_ref()?,
        is_causal: is_causal.unwrap_or(false),
        scale: scale as f32,
        sliding_window: sliding_window.map(|w| w as usize),
        logit_softcap: logit_softcap.map(|s| s as f32),
        requested_version: None,
    };
    let (o, lse, rec) = flash_attn_dispatch(&ctx, &desc).map_err(compute_err)?;
    Ok(NativeFlashAttnDispatchResult {
        output: o,
        lse,
        selected_version: format!("{:?}", rec.version),
        provider_name: rec.backend_name.to_string(),
    })
}

#[napi]
pub fn compute_rope(
    x: &NativeTensor,
    pos_offset: Option<u32>,
    theta: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rope(
            &ctx,
            x.tensor_ref()?,
            theta.unwrap_or(10000.0) as f32,
            pos_offset.unwrap_or(0) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv1d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<u32>,
    padding: Option<u32>,
    dilation: Option<u32>,
    groups: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    Ok(NativeTensor::from_inner(
        conv1d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            stride.unwrap_or(1) as usize,
            padding.unwrap_or(0) as usize,
            dilation.unwrap_or(1) as usize,
            groups.unwrap_or(1) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv2d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
    dilation: Option<Vec<u32>>,
    groups: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let d = dilation.unwrap_or_else(|| vec![1, 1]);
    if s.len() != 2 || p.len() != 2 || d.len() != 2 {
        return Err(Error::from_reason("stride/padding/dilation must be length-2 arrays"));
    }
    Ok(NativeTensor::from_inner(
        conv2d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            [s[0] as usize, s[1] as usize],
            [p[0] as usize, p[1] as usize],
            [d[0] as usize, d[1] as usize],
            groups.unwrap_or(1) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_max_pool2d(
    x: &NativeTensor,
    kernel: Vec<u32>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let st = stride.unwrap_or_else(|| kernel.clone());
    let pd = padding.unwrap_or_else(|| vec![0, 0]);
    if kernel.len() != 2 || st.len() != 2 || pd.len() != 2 {
        return Err(Error::from_reason("kernel/stride/padding must be length-2 arrays"));
    }
    let (y, argmax) = max_pool2d(
        &ctx,
        x.tensor_ref()?,
        [kernel[0] as usize, kernel[1] as usize],
        [st[0] as usize, st[1] as usize],
        [pd[0] as usize, pd[1] as usize],
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(argmax),
    ])
}

#[napi]
pub fn compute_avg_pool2d(
    x: &NativeTensor,
    kernel: Vec<u32>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let st = stride.unwrap_or_else(|| kernel.clone());
    let pd = padding.unwrap_or_else(|| vec![0, 0]);
    if kernel.len() != 2 || st.len() != 2 || pd.len() != 2 {
        return Err(Error::from_reason("kernel/stride/padding must be length-2 arrays"));
    }
    Ok(NativeTensor::from_inner(
        avg_pool2d(
            &ctx,
            x.tensor_ref()?,
            [kernel[0] as usize, kernel[1] as usize],
            [st[0] as usize, st[1] as usize],
            [pd[0] as usize, pd[1] as usize],
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_adaptive_avg_pool2d(
    x: &NativeTensor,
    out_h: u32,
    out_w: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        adaptive_avg_pool2d(&ctx, x.tensor_ref()?, [out_h as usize, out_w as usize])
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_ssm_scan(
    x: &NativeTensor,
    a: &NativeTensor,
    b_in: &NativeTensor,
    c_out: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (y, h) = ssm_scan(
        &ctx,
        x.tensor_ref()?,
        a.tensor_ref()?,
        b_in.tensor_ref()?,
        c_out.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(h),
    ])
}

#[napi]
pub fn compute_parallel_associative_scan(
    a: &NativeTensor,
    b: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        parallel_associative_scan(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_lif_step_ex(
    x: &NativeTensor,
    v_prev: &NativeTensor,
    beta_per_neuron: Float32Array,
    threshold_per_neuron: Float32Array,
    reset_mode: Option<String>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let rm = match reset_mode.as_deref().unwrap_or("soft").to_ascii_lowercase().as_str() {
        "soft" | "subtract" | "subtract_soft" => SpikeResetMode::SubtractSoft,
        "hard" | "zero" | "zero_hard" => SpikeResetMode::ZeroHard,
        other => return Err(Error::from_reason(format!("unknown SpikeResetMode '{other}'"))),
    };
    let (s, vn, vp) = lif_step_ex(
        &ctx,
        x.tensor_ref()?,
        v_prev.tensor_ref()?,
        beta_per_neuron.as_ref(),
        threshold_per_neuron.as_ref(),
        rm,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(s),
        NativeTensor::from_inner(vn),
        NativeTensor::from_inner(vp),
    ])
}

#[napi]
pub fn compute_aelif_step(
    current: &NativeTensor,
    v_prev: &NativeTensor,
    w_prev: &NativeTensor,
    preset: Option<String>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let p = match preset.as_deref().unwrap_or("adapting").to_ascii_lowercase().as_str() {
        "adapting" | "rs" => AelifParams::adapting(),
        "bursting" => AelifParams::bursting(),
        "tonic" => AelifParams::tonic(),
        other => return Err(Error::from_reason(format!("unknown AELIF preset '{other}'"))),
    };
    let (s, vn, wn, vp) =
        aelif_step(&ctx, current.tensor_ref()?, v_prev.tensor_ref()?, w_prev.tensor_ref()?, p)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(s),
        NativeTensor::from_inner(vn),
        NativeTensor::from_inner(wn),
        NativeTensor::from_inner(vp),
    ])
}

#[napi]
pub fn compute_quantized_linear_q4_0(
    x: &NativeTensor,
    weight_f32: Float32Array,
    out_features: u32,
    in_features: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let qw = QuantizedTensorQ4_0::quantize_from_f32(
        &ctx,
        out_features as usize,
        in_features as usize,
        weight_f32.as_ref(),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(
        quantized_linear_q4_0(&ctx, x.tensor_ref()?, &qw).map_err(compute_err)?,
    ))
}

#[napi]
pub struct NativeLossGradResult {
    loss: f64,
    grad: synop_compute::DenseTensor,
}

#[napi]
impl NativeLossGradResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }
    #[napi]
    pub fn grad(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad.clone())
    }
}

#[napi]
pub fn compute_cross_entropy_fwd_bwd(
    logits: &NativeTensor,
    targets: Vec<i32>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let t_ids =
        synop_compute::i32_tensor_from_slice(&ctx, &[targets.len() as i64], &targets)
            .map_err(compute_err)?;
    let (loss, grad) =
        cross_entropy_fwd_bwd(&ctx, logits.tensor_ref()?, &t_ids).map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_mse_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        mse_loss_fwd_bwd(&ctx, pred.tensor_ref()?, target.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_huber_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
    delta: Option<f64>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) = huber_loss_fwd_bwd(
        &ctx,
        pred.tensor_ref()?,
        target.tensor_ref()?,
        delta.unwrap_or(1.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_kl_div_fwd_bwd(
    log_probs: &NativeTensor,
    target_probs: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        kl_div_fwd_bwd(&ctx, log_probs.tensor_ref()?, target_probs.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_activation_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    kind: String,
    alpha: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let op = parse_activation(&kind, alpha.unwrap_or(0.01) as f32)?;
    Ok(NativeTensor::from_inner(
        activation_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, op).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_softmax_bwd(dy: &NativeTensor, y: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        softmax_bwd(&ctx, dy.tensor_ref()?, y.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rmsnorm_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    rstd: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dw) =
        rmsnorm_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, w.tensor_ref()?, rstd.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dw),
    ])
}

#[napi]
pub fn compute_swiglu_bwd(
    dy: &NativeTensor,
    gate: &NativeTensor,
    up: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dg, du) =
        swiglu_bwd(&ctx, dy.tensor_ref()?, gate.tensor_ref()?, up.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(du),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adamw_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adamw_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.01) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_sgd_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    velocity: &mut NativeTensor,
    lr: f64,
    momentum: Option<f64>,
    dampening: Option<f64>,
    weight_decay: Option<f64>,
    nesterov: Option<bool>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    sgd_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        velocity.tensor_mut()?,
        lr as f32,
        momentum.unwrap_or(0.0) as f32,
        dampening.unwrap_or(0.0) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        nesterov.unwrap_or(false),
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_lion_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    weight_decay: Option<f64>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    lion_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.99) as f32,
        weight_decay.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)
}

#[napi]
pub fn compute_rand_rademacher(shape: Vec<i64>, seed: Option<BigInt>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(seed.map_or(42, |b| b.get_u64().1), RngDomain::SKETCH_LINALG);
    Ok(NativeTensor::from_inner(
        rand_rademacher_philox(&ctx, &shape, key).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_parallel_sum_squares(values: Float32Array, min_chunk: Option<u32>) -> Result<f64> {
    let ctx = shared_cpu_bridge_ctx().map_err(compute_err)?;
    let slice = values.as_ref();
    let chunk = min_chunk.unwrap_or(64).max(1) as usize;
    let p1 = std::sync::Mutex::new(0.0f64);
    parallel_for_range(slice.len(), chunk, |s, e| {
        let loc: f64 = slice[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *p1.lock().unwrap() += loc;
    });
    let p2 = std::sync::Mutex::new(0.0f64);
    parallel_for_ctx(&ctx, slice.len(), chunk, |s, e| {
        let loc: f64 = slice[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *p2.lock().unwrap() += loc;
    });
    let v1 = *p1.lock().unwrap();
    let v2 = *p2.lock().unwrap();
    Ok(0.5 * (v1 + v2))
}

// ============================================================================
// Multi-tensor / Structured Result Types
// ============================================================================

#[napi]
pub struct NativePairLossGradResult {
    loss: f64,
    grad1: synop_compute::DenseTensor,
    grad2: synop_compute::DenseTensor,
}

#[napi]
impl NativePairLossGradResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[napi]
    pub fn grad1(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad1.clone())
    }

    #[napi]
    pub fn grad2(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad2.clone())
    }
}

#[napi]
pub struct NativeTripletLossGradResult {
    loss: f64,
    grad_anchor: synop_compute::DenseTensor,
    grad_positive: synop_compute::DenseTensor,
    grad_negative: synop_compute::DenseTensor,
}

#[napi]
impl NativeTripletLossGradResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[napi]
    pub fn grad_anchor(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_anchor.clone())
    }

    #[napi]
    pub fn grad_positive(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_positive.clone())
    }

    #[napi]
    pub fn grad_negative(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_negative.clone())
    }
}

#[napi]
pub struct NativeBitpackedSpikeMatmulResult {
    output: synop_compute::DenseTensor,
    active_spikes: u32,
}

#[napi]
impl NativeBitpackedSpikeMatmulResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn active_spikes(&self) -> u32 {
        self.active_spikes
    }
}

#[napi]
pub struct NativeConvBwdResult {
    dx: synop_compute::DenseTensor,
    dw: synop_compute::DenseTensor,
    db: Option<synop_compute::DenseTensor>,
}

#[napi]
impl NativeConvBwdResult {
    #[napi]
    pub fn dx(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dx.clone())
    }

    #[napi]
    pub fn dw(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dw.clone())
    }

    #[napi]
    pub fn db(&self) -> Option<NativeTensor> {
        self.db.clone().map(NativeTensor::from_inner)
    }
}

#[napi]
pub struct NativeLifStepExBwdResult {
    dx: synop_compute::DenseTensor,
    dv_prev: synop_compute::DenseTensor,
    dbeta: Vec<f32>,
}

#[napi]
impl NativeLifStepExBwdResult {
    #[napi]
    pub fn dx(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dx.clone())
    }

    #[napi]
    pub fn dv_prev(&self) -> NativeTensor {
        NativeTensor::from_inner(self.dv_prev.clone())
    }

    #[napi]
    pub fn dbeta(&self) -> Float32Array {
        Float32Array::new(self.dbeta.clone())
    }
}

#[napi(object)]
pub struct FftComplexResult {
    pub real: Float64Array,
    pub imag: Float64Array,
}

#[napi(object)]
pub struct LogSemiringDpScanResult {
    pub scores: Float32Array,
    pub backpointers: Vec<u32>,
}

#[napi(object)]
pub struct SampleGumbelMaxResult {
    pub token: u32,
    pub score: f64,
}

#[napi(object)]
pub struct Msa2WindowKlLossResult {
    pub kl_loss: f64,
    pub mean_shared_lse: f64,
}

#[napi(object)]
pub struct EligibilityTraceUpdateResult {
    pub e_pre: Float32Array,
    pub elig: Float32Array,
    pub dw_accum: Float32Array,
}

// ============================================================================
// Dispatch & Naming Parity Helpers
// ============================================================================

#[napi]
pub fn compute_resolve_flash_attention_version(major: u32, minor: u32) -> Result<String> {
    compute_resolve_flash_attn_version(major, minor)
}

#[napi]
pub fn compute_resolve_compute_dispatch() -> Result<ComputeDispatchInfo> {
    let _ = (BackendRegistry::global(), FlashAttnBackendRegistry::global());
    compute_resolve_dispatch()
}

#[napi]
pub fn compute_rand_rademacher_philox(
    shape: Vec<i64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    compute_rand_rademacher(shape, seed)
}

// ============================================================================
// Convolution, Normalization, Activation & Core Forward Ops
// ============================================================================

#[napi]
pub fn compute_conv3d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let s = stride.unwrap_or_else(|| vec![1, 1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0, 0]);
    Ok(NativeTensor::from_inner(
        conv3d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            parse_usize3(&s, "stride")?,
            parse_usize3(&p, "padding")?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_conv_transpose2d(
    x: &NativeTensor,
    w: &NativeTensor,
    bias: Option<&NativeTensor>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    Ok(NativeTensor::from_inner(
        conv_transpose2d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            b_ref,
            parse_usize2(&s, "stride")?,
            parse_usize2(&p, "padding")?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_deform_conv2d(
    x: &NativeTensor,
    w: &NativeTensor,
    offset: &NativeTensor,
    mask: &NativeTensor,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    Ok(NativeTensor::from_inner(
        deform_conv2d(
            &ctx,
            x.tensor_ref()?,
            w.tensor_ref()?,
            offset.tensor_ref()?,
            mask.tensor_ref()?,
            parse_usize2(&s, "stride")?,
            parse_usize2(&p, "padding")?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_batchnorm2d(
    x: &NativeTensor,
    gamma: &NativeTensor,
    beta: &NativeTensor,
    running_mean: &NativeTensor,
    running_var: &NativeTensor,
    is_train: Option<bool>,
    momentum: Option<f64>,
    eps: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (y, _, _, nrm, nrv) = batchnorm2d(
        &ctx,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        beta.tensor_ref()?,
        running_mean.tensor_ref()?,
        running_var.tensor_ref()?,
        is_train.unwrap_or(false),
        momentum.unwrap_or(0.1) as f32,
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(nrm),
        NativeTensor::from_inner(nrv),
    ])
}

#[napi]
pub fn compute_prelu(x: &NativeTensor, weight: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        prelu(&ctx, x.tensor_ref()?, weight.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_embedding(table: &NativeTensor, ids: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        embedding(&ctx, table.tensor_ref()?, ids.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_add_bias(x: &NativeTensor, bias: &NativeTensor, axis: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), axis)?;
    Ok(NativeTensor::from_inner(
        add_bias(&ctx, xr, bias.tensor_ref()?, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_dropout(
    x: &NativeTensor,
    p: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        dropout(
            &ctx,
            x.tensor_ref()?,
            p.unwrap_or(0.1) as f32,
            seed.map_or(42, |b| b.get_u64().1),
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_lif_step(
    x: &NativeTensor,
    v_prev: &NativeTensor,
    beta: Option<f64>,
    threshold: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (s, vn, vp) = lif_step(
        &ctx,
        x.tensor_ref()?,
        v_prev.tensor_ref()?,
        beta.unwrap_or(0.9) as f32,
        threshold.unwrap_or(1.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(s),
        NativeTensor::from_inner(vn),
        NativeTensor::from_inner(vp),
    ])
}

// ============================================================================
// Tensor Core, Broadcast, Comparison, Indexing, Vision Ext & Utility Ops
// ============================================================================

#[napi]
pub fn compute_binary_broadcast(
    a: &NativeTensor,
    b: &NativeTensor,
    op: String,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let bop = parse_binary_broadcast(&op)?;
    Ok(NativeTensor::from_inner(
        binary_broadcast(&ctx, a.tensor_ref()?, b.tensor_ref()?, bop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cmp_broadcast(
    a: &NativeTensor,
    b: &NativeTensor,
    op: String,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let cop = parse_cmp_op(&op)?;
    Ok(NativeTensor::from_inner(
        cmp_broadcast(&ctx, a.tensor_ref()?, b.tensor_ref()?, cop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_index_select(
    x: &NativeTensor,
    dim: i32,
    indices: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        index_select(&ctx, xr, d, indices.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_gather_dim(
    x: &NativeTensor,
    dim: i32,
    indices: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        gather_dim(&ctx, xr, d, indices.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_scatter_add_dim(
    out_dims: Vec<i64>,
    dim: i32,
    indices: &NativeTensor,
    src: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(out_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        scatter_add_dim(&ctx, &out_dims, d, indices.tensor_ref()?, src.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_max_min_dim(
    x: &NativeTensor,
    dim: i32,
    is_max: Option<bool>,
    keepdim: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    let (vals, idx) = max_min_dim(
        &ctx,
        xr,
        d,
        is_max.unwrap_or(true),
        keepdim.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(vals),
        NativeTensor::from_inner(idx),
    ])
}

#[napi]
pub fn compute_transpose_12(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        transpose_12(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_interpolate_2d(
    x: &NativeTensor,
    out_hw: Vec<u32>,
    mode: Option<String>,
    align_corners: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let hw = parse_usize2(&out_hw, "out_hw")?;
    let m = parse_interpolate_mode(mode.as_deref().unwrap_or("bilinear"))?;
    Ok(NativeTensor::from_inner(
        interpolate_2d(&ctx, x.tensor_ref()?, hw, m, align_corners.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_pad_2d(
    x: &NativeTensor,
    pad: Vec<u32>,
    mode: Option<String>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let pd = parse_usize4(&pad, "pad")?;
    let pm = parse_pad_mode(mode.as_deref().unwrap_or("zero"))?;
    Ok(NativeTensor::from_inner(
        pad_2d(&ctx, x.tensor_ref()?, pd, pm).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_grouped_dropout(
    x: &NativeTensor,
    group_size: u32,
    p: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        grouped_dropout(
            &ctx,
            x.tensor_ref()?,
            group_size as usize,
            p.unwrap_or(0.1) as f32,
            seed.map_or(42, |b| b.get_u64().1),
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cast_f32_to_bf16(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        cast_f32_to_bf16(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cast_bf16_to_f32(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        cast_bf16_to_f32(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_matmul_ex(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_a: Option<bool>,
    transpose_b: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        matmul_ex(
            &ctx,
            a.tensor_ref()?,
            b.tensor_ref()?,
            transpose_a.unwrap_or(false),
            transpose_b.unwrap_or(false),
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_matmul_typed(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_b: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        matmul_typed(&ctx, a.tensor_ref()?, b.tensor_ref()?, transpose_b.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_quant_matmul(x: &NativeTensor, w_quant: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        quant_matmul(&ctx, x.tensor_ref()?, w_quant.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_l2_norm_sq_f32(x: &NativeTensor) -> Result<f64> {
    let ctx = cpu_ctx()?;
    l2_norm_sq_f32(&ctx, x.tensor_ref()?).map_err(compute_err)
}

#[napi]
pub fn compute_zero_f32(dst: &mut NativeTensor) -> Result<()> {
    let ctx = cpu_ctx()?;
    zero_f32(&ctx, dst.tensor_mut()?).map_err(compute_err)
}

#[napi]
pub fn compute_scale_inplace_f32(dst: &mut NativeTensor, scale: f64) -> Result<()> {
    let ctx = cpu_ctx()?;
    scale_inplace_f32(&ctx, dst.tensor_mut()?, scale as f32).map_err(compute_err)
}

#[napi]
pub fn compute_unscale_and_check_finite(grad: &mut NativeTensor, inv_scale: f64) -> Result<bool> {
    let ctx = cpu_ctx()?;
    unscale_and_check_finite(&ctx, grad.tensor_mut()?, inv_scale as f32).map_err(compute_err)
}

#[napi]
pub fn compute_unbroadcast_grad(
    grad: &NativeTensor,
    target_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        unbroadcast_grad(&ctx, grad.tensor_ref()?, &target_dims).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_copy_back_inplace(src: &NativeTensor, dst: &mut NativeTensor) -> Result<()> {
    let ctx = cpu_ctx()?;
    copy_back_inplace(&ctx, src.tensor_ref()?, &ctx, dst.tensor_mut()?).map_err(compute_err)
}

#[napi]
pub fn compute_i32_tensor_from_slice(shape: Vec<i64>, data: Vec<i32>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        i32_tensor_from_slice(&ctx, &shape, &data).map_err(compute_err)?,
    ))
}

// ============================================================================
// Attention, KV Cache, DLM, Engram, Frontier, MSA2 & Multi-Branch Ops
// ============================================================================

#[napi]
pub fn compute_partial_rope_fwd(
    x: &NativeTensor,
    d_r: u32,
    theta: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        partial_rope_fwd(&ctx, x.tensor_ref()?, d_r as usize, theta.unwrap_or(10000.0) as f32)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_kv_cache_update(
    cache: &mut NativeTensor,
    new_kv: &NativeTensor,
    pos_offset: u32,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    kv_cache_update(&ctx, cache.tensor_mut()?, new_kv.tensor_ref()?, pos_offset as usize)
        .map_err(compute_err)
}

#[napi]
pub fn compute_kv_cache_slice(cache: &NativeTensor, valid_len: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        kv_cache_slice(&ctx, cache.tensor_ref()?, valid_len as usize).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sdpa_cached(
    q: &NativeTensor,
    k_cache: &NativeTensor,
    v_cache: &NativeTensor,
    valid_kv_len: u32,
    is_causal: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = sdpa_cached(
        &ctx,
        q.tensor_ref()?,
        k_cache.tensor_ref()?,
        v_cache.tensor_ref()?,
        valid_kv_len as usize,
        is_causal.unwrap_or(true),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_flash_attn_varlen(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    cu_seqlens_q: &NativeTensor,
    cu_seqlens_k: &NativeTensor,
    scale: f64,
    is_causal: Option<bool>,
    sliding_window: Option<u32>,
    logit_softcap: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let params = VarlenFlashAttnParams {
        scale: scale as f32,
        is_causal: is_causal.unwrap_or(true),
        sliding_window: sliding_window.map(|w| w as usize),
        logit_softcap: logit_softcap.map(|s| s as f32),
    };
    let (o, lse) = flash_attn_varlen(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        cu_seqlens_q.tensor_ref()?,
        cu_seqlens_k.tensor_ref()?,
        &params,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_linear_attention_recurrence(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    alpha: &NativeTensor,
    beta: &NativeTensor,
    mode: Option<String>,
    k_erase: Option<&NativeTensor>,
    init_state: Option<&NativeTensor>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let m = match mode.as_deref().unwrap_or("additive").to_ascii_lowercase().as_str() {
        "additive" => LinearAttnRecurrenceMode::Additive,
        "gated_delta" | "delta" => LinearAttnRecurrenceMode::GatedDelta,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown LinearAttnRecurrenceMode '{other}'"),
            ));
        }
    };
    let k_erase_ref = match k_erase {
        Some(t) => Some(t.tensor_ref()?),
        None => None,
    };
    let init_state_ref = match init_state {
        Some(t) => Some(t.tensor_ref()?),
        None => None,
    };
    let (o, st) = linear_attention_recurrence(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        k_erase_ref,
        v.tensor_ref()?,
        alpha.tensor_ref()?,
        beta.tensor_ref()?,
        init_state_ref,
        m,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(st),
    ])
}

#[napi]
pub fn compute_paged_kv_scatter(
    k_new: &NativeTensor,
    v_new: &NativeTensor,
    slot_mapping: &NativeTensor,
    k_cache: &mut NativeTensor,
    v_cache: &mut NativeTensor,
    mode: Option<String>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    let km = parse_kv_cache_mode(mode.as_deref().unwrap_or("f32"))?;
    paged_kv_scatter(
        &ctx,
        k_new.tensor_ref()?,
        v_new.tensor_ref()?,
        slot_mapping.tensor_ref()?,
        k_cache.tensor_mut()?,
        v_cache.tensor_mut()?,
        None,
        None,
        km,
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_paged_attention_splitk(
    q: &NativeTensor,
    k_cache: &NativeTensor,
    v_cache: &NativeTensor,
    block_tables: &NativeTensor,
    context_lens: &NativeTensor,
    scale: f64,
    num_splits: Option<u32>,
    mode: Option<String>,
    sliding_window: Option<u32>,
    logit_softcap: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let kv_mode = parse_kv_cache_mode(mode.as_deref().unwrap_or("f32"))?;
    let params = PagedAttentionParams {
        scale: scale as f32,
        num_splits: num_splits.unwrap_or(1).max(1) as usize,
        kv_mode,
        sliding_window: sliding_window.map(|w| w as usize),
        logit_softcap: logit_softcap.map(|s| s as f32),
    };
    let (o, lse) = paged_attention_splitk(
        &ctx,
        q.tensor_ref()?,
        k_cache.tensor_ref()?,
        v_cache.tensor_ref()?,
        None,
        None,
        block_tables.tensor_ref()?,
        context_lens.tensor_ref()?,
        &params,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub fn compute_absorbed_mla_paged_attention(
    q_absorbed: &NativeTensor,
    c_kv_cache: &NativeTensor,
    block_tables: &NativeTensor,
    context_lens: &NativeTensor,
    scale: f64,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = absorbed_mla_paged_attention(
        &ctx,
        q_absorbed.tensor_ref()?,
        c_kv_cache.tensor_ref()?,
        block_tables.tensor_ref()?,
        context_lens.tensor_ref()?,
        scale as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub fn compute_cascade_merge_lse(
    o1: &NativeTensor,
    lse1: &NativeTensor,
    o2: &NativeTensor,
    lse2: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = cascade_merge_lse(
        &ctx,
        o1.tensor_ref()?,
        lse1.tensor_ref()?,
        o2.tensor_ref()?,
        lse2.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_block_diffusion_attn_fwd(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    mask: Option<String>,
    param0: Option<u32>,
    param1: Option<u32>,
    softcap: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let mtag = match mask.as_deref().unwrap_or("causal").to_ascii_lowercase().as_str() {
        "causal" => BlockDiffMaskTag::Causal,
        "bidirectional" => BlockDiffMaskTag::Bidirectional,
        "sliding_window" | "swa" => BlockDiffMaskTag::SlidingWindow,
        "block_diffusion" => BlockDiffMaskTag::BlockDiffusion,
        "hybrid_prefix_bidirectional" | "tidar" => BlockDiffMaskTag::HybridPrefixBidirectional,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown BlockDiffMaskTag '{other}'"),
            ));
        }
    };
    let (o, lse) = block_diffusion_attn_fwd(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        mtag,
        param0.unwrap_or(0) as usize,
        param1.unwrap_or(0) as usize,
        softcap.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
pub fn compute_dlm_token_confidence_fwd(
    logits: &NativeTensor,
    temperature: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (pred, top1, margin, ent) =
        dlm_token_confidence_fwd(&ctx, logits.tensor_ref()?, temperature.unwrap_or(1.0) as f32)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(pred),
        NativeTensor::from_inner(top1),
        NativeTensor::from_inner(margin),
        NativeTensor::from_inner(ent),
    ])
}

#[napi]
pub fn compute_engram_multihead_lookup_fwd(
    table: &NativeTensor,
    indices: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        engram_multihead_lookup_fwd(&ctx, table.tensor_ref()?, indices.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_engram_context_gate_fwd(
    hidden_2d: &NativeTensor,
    h_norm: &NativeTensor,
    k_norm: &NativeTensor,
    v_proj: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (y, g) = engram_context_gate_fwd(
        &ctx,
        hidden_2d.tensor_ref()?,
        h_norm.tensor_ref()?,
        k_norm.tensor_ref()?,
        v_proj.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(y),
        NativeTensor::from_inner(g),
    ])
}

#[napi]
pub fn compute_attn_res_depth_mix_fwd(
    cands: &NativeTensor,
    query_w: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        attn_res_depth_mix_fwd(
            &ctx,
            cands.tensor_ref()?,
            query_w.tensor_ref()?,
            eps.unwrap_or(1e-6) as f32,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_avg_pool_keys_fwd(keys: &NativeTensor, win: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        avg_pool_keys_fwd(&ctx, keys.tensor_ref()?, win as usize).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_concat_last_dim_2d_fwd(
    a: &NativeTensor,
    b: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        concat_last_dim_2d_fwd(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_row_sigmoid_scale_fwd(
    x: &NativeTensor,
    g_logits: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        row_sigmoid_scale_fwd(&ctx, x.tensor_ref()?, g_logits.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_multi_branch_init_fwd(
    x_2d: &NativeTensor,
    n_branches: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        multi_branch_init_fwd(&ctx, x_2d.tensor_ref()?, n_branches as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_multi_branch_reduce_fwd(
    streams: &NativeTensor,
    weights: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        multi_branch_reduce_fwd(&ctx, streams.tensor_ref()?, weights.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_gated_residual_mix_fwd(
    streams: &NativeTensor,
    sublayer_2d: &NativeTensor,
    gate_logits: &NativeTensor,
    base_h: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        gated_residual_mix_fwd(
            &ctx,
            streams.tensor_ref()?,
            sublayer_2d.tensor_ref()?,
            gate_logits.tensor_ref()?,
            base_h.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_mhc_branch_mix_fwd(
    streams: &NativeTensor,
    sub_out: &NativeTensor,
    h_mat: &NativeTensor,
    beta_post: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        mhc_branch_mix_fwd(
            &ctx,
            streams.tensor_ref()?,
            sub_out.tensor_ref()?,
            h_mat.tensor_ref()?,
            beta_post.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_moe_topk_permute(
    x: &NativeTensor,
    src_tokens: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        moe_topk_permute_fwd(&ctx, x.tensor_ref()?, src_tokens.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_moe_unpermute_combine(
    expert_out: &NativeTensor,
    src_tokens: &NativeTensor,
    weights: &NativeTensor,
    num_tokens: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        moe_unpermute_combine_fwd(
            &ctx,
            expert_out.tensor_ref()?,
            src_tokens.tensor_ref()?,
            weights.tensor_ref()?,
            num_tokens as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_msa2_softmax_pool_keys_fwd(
    k_idx: &NativeTensor,
    probe_q: &NativeTensor,
    win_c: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        msa2_softmax_pool_keys_fwd(&ctx, k_idx.tensor_ref()?, probe_q.tensor_ref()?, win_c as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_msa2_exp_free_block_score_topk(
    q_idx: &NativeTensor,
    k_comp: &NativeTensor,
    block_tokens: u32,
    compress_ratio: u32,
    top_k: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (scores, ids) = msa2_exp_free_block_score_topk(
        &ctx,
        q_idx.tensor_ref()?,
        k_comp.tensor_ref()?,
        block_tokens as usize,
        compress_ratio as usize,
        top_k as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(scores),
        NativeTensor::from_inner(ids),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_msa2_shared_lse_window_kl_loss(
    q_main: &NativeTensor,
    kv_shared: &NativeTensor,
    q_idx: &NativeTensor,
    k_comp: &NativeTensor,
    topk_blocks: &NativeTensor,
    block_tokens: u32,
    compress_ratio: u32,
) -> Result<Msa2WindowKlLossResult> {
    let ctx = cpu_ctx()?;
    let (kl_loss, mean_shared_lse) = msa2_shared_lse_window_kl_loss(
        &ctx,
        q_main.tensor_ref()?,
        kv_shared.tensor_ref()?,
        q_idx.tensor_ref()?,
        k_comp.tensor_ref()?,
        topk_blocks.tensor_ref()?,
        block_tokens as usize,
        compress_ratio as usize,
    )
    .map_err(compute_err)?;
    Ok(Msa2WindowKlLossResult {
        kl_loss: kl_loss as f64,
        mean_shared_lse: mean_shared_lse as f64,
    })
}

#[napi]
pub fn compute_msa2_shared_kv_sparse_attn_fwd(
    q: &NativeTensor,
    kv_shared: &NativeTensor,
    topk_blocks: &NativeTensor,
    d_r: u32,
    block_tokens: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (o, lse) = msa2_shared_kv_sparse_attn_fwd(
        &ctx,
        q.tensor_ref()?,
        kv_shared.tensor_ref()?,
        topk_blocks.tensor_ref()?,
        d_r as usize,
        block_tokens as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(o),
        NativeTensor::from_inner(lse),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_msa2_shared_kv_sparse_attn_bwd(
    q: &NativeTensor,
    kv_shared: &NativeTensor,
    out: &NativeTensor,
    lse: &NativeTensor,
    d_out: &NativeTensor,
    topk_blocks: &NativeTensor,
    d_r: u32,
    block_tokens: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dq, dkv) = msa2_shared_kv_sparse_attn_bwd(
        &ctx,
        q.tensor_ref()?,
        kv_shared.tensor_ref()?,
        out.tensor_ref()?,
        lse.tensor_ref()?,
        d_out.tensor_ref()?,
        topk_blocks.tensor_ref()?,
        d_r as usize,
        block_tokens as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dq),
        NativeTensor::from_inner(dkv),
    ])
}

#[napi]
pub fn compute_magisparse_fragment_attn_fwd(
    q_local: &NativeTensor,
    kv_all: &NativeTensor,
    frag_table_i32: Vec<i32>,
    valid_q: u32,
    d_r: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        magisparse_fragment_attn_fwd(
            &ctx,
            q_local.tensor_ref()?,
            kv_all.tensor_ref()?,
            &frag_table_i32,
            valid_q as usize,
            d_r as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_pack_msa2_score_block_u32(score: f64, block_id: u32) -> u32 {
    pack_msa2_score_block_u32(score as f32, block_id as u16)
}

#[napi]
pub fn compute_unpack_msa2_block_id(packed: u32) -> u32 {
    unpack_msa2_block_id(packed) as u32
}

// ============================================================================
// Spectral, Equivariant, Graph, SNN, TTT, Sparse 3D, NeRF & Specialized Ops
// ============================================================================

#[napi]
pub fn compute_fft_1d(
    real: Float64Array,
    imag: Float64Array,
    inverse: Option<bool>,
) -> Result<FftComplexResult> {
    let r = real.as_ref();
    let im = imag.as_ref();
    if r.len() != im.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "real and imag length mismatch",
        ));
    }
    let inp: Vec<C64> = r.iter().zip(im.iter()).map(|(&re, &i)| C64::new(re, i)).collect();
    let out = fft_1d(&inp, inverse.unwrap_or(false));
    Ok(FftComplexResult {
        real: Float64Array::new(out.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(out.iter().map(|c| c.im).collect()),
    })
}

#[napi]
pub fn compute_fft_2d(
    real: Float64Array,
    imag: Float64Array,
    rows: u32,
    cols: u32,
    inverse: Option<bool>,
) -> Result<FftComplexResult> {
    let r = real.as_ref();
    let im = imag.as_ref();
    let expected = (rows as usize) * (cols as usize);
    if r.len() != im.len() || r.len() != expected {
        return Err(Error::new(Status::InvalidArg, "fft_2d shape mismatch"));
    }
    let inp: Vec<C64> = r.iter().zip(im.iter()).map(|(&re, &i)| C64::new(re, i)).collect();
    let out = fft_2d(&inp, rows as usize, cols as usize, inverse.unwrap_or(false))
        .map_err(compute_err)?;
    Ok(FftComplexResult {
        real: Float64Array::new(out.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(out.iter().map(|c| c.im).collect()),
    })
}

#[napi]
pub fn compute_make_window(kind: String, win_length: u32) -> Result<Float64Array> {
    let wk = match kind.to_ascii_lowercase().as_str() {
        "hann" => WindowKind::Hann,
        "hamming" => WindowKind::Hamming,
        "blackman" => WindowKind::Blackman,
        "rectangular" | "rect" => WindowKind::Rectangular,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown WindowKind '{other}'"),
            ));
        }
    };
    Ok(Float64Array::new(make_window(wk, win_length as usize)))
}

#[napi]
pub fn compute_spectral_conv1d(
    x: &NativeTensor,
    w_real: &NativeTensor,
    w_imag: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        spectral_conv1d(&ctx, x.tensor_ref()?, w_real.tensor_ref()?, w_imag.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_spectral_conv2d(
    x: &NativeTensor,
    w_re: &NativeTensor,
    w_im: &NativeTensor,
    modes_h: u32,
    modes_w: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        spectral_conv2d_fwd(
            &ctx,
            x.tensor_ref()?,
            w_re.tensor_ref()?,
            w_im.tensor_ref()?,
            modes_h as usize,
            modes_w as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_spherical_harmonics_l012(coords: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        spherical_harmonics_l012(&ctx, coords.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_e3_cg_tp(
    x: &NativeTensor,
    y_sh: &NativeTensor,
    w: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        e3_cg_tp(&ctx, x.tensor_ref()?, y_sh.tensor_ref()?, w.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_gcn_aggregate(
    x: &NativeTensor,
    edge_src: &NativeTensor,
    edge_dst: &NativeTensor,
    edge_weight: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        gcn_aggregate(
            &ctx,
            x.tensor_ref()?,
            edge_src.tensor_ref()?,
            edge_dst.tensor_ref()?,
            edge_weight.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_ttt_linear_inner_step(
    xk: &NativeTensor,
    xv: &NativeTensor,
    xq: &NativeTensor,
    w_fast: &NativeTensor,
    b_fast: &NativeTensor,
    eta: Float32Array,
    eps: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (out, wn, bn) = ttt_linear_inner_step(
        &ctx,
        xk.tensor_ref()?,
        xv.tensor_ref()?,
        xq.tensor_ref()?,
        w_fast.tensor_ref()?,
        b_fast.tensor_ref()?,
        eta.as_ref(),
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(out),
        NativeTensor::from_inner(wn),
        NativeTensor::from_inner(bn),
    ])
}

#[napi]
pub fn compute_log_semiring_dp_scan(
    emissions: Float32Array,
    transitions: Float32Array,
    init_scores: Float32Array,
    t_len: u32,
    num_states: u32,
    mode: Option<String>,
) -> Result<LogSemiringDpScanResult> {
    let m = match mode.as_deref().unwrap_or("logsumexp").to_ascii_lowercase().as_str() {
        "logsumexp" | "forward" => LogSemiringMode::LogSumExp,
        "maxplus" | "viterbi" => LogSemiringMode::MaxPlus,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown LogSemiringMode '{other}'"),
            ));
        }
    };
    let (scores, backptrs) = log_semiring_dp_scan(
        emissions.as_ref(),
        transitions.as_ref(),
        init_scores.as_ref(),
        t_len as usize,
        num_states as usize,
        m,
    )
    .map_err(compute_err)?;
    Ok(LogSemiringDpScanResult {
        scores: Float32Array::new(scores),
        backpointers: backptrs.into_iter().map(|i| i as u32).collect(),
    })
}

#[napi]
pub fn compute_pack_spikes_bitpacked1(
    spikes: Float32Array,
    rows: u32,
    cols: u32,
) -> Result<Vec<BigInt>> {
    let words = pack_spikes_bitpacked1(spikes.as_ref(), rows as usize, cols as usize)
        .map_err(compute_err)?;
    Ok(words.into_iter().map(BigInt::from).collect())
}

#[napi]
pub fn compute_unpack_spikes_bitpacked1(
    packed: Vec<BigInt>,
    rows: u32,
    cols: u32,
) -> Result<Float32Array> {
    let words: Vec<u64> = packed.into_iter().map(|b| b.get_u64().1).collect();
    let out = unpack_spikes_bitpacked1(&words, rows as usize, cols as usize).map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn compute_bitpacked_spike_matmul(
    packed_spikes: Vec<BigInt>,
    m: u32,
    k: u32,
    weight: &NativeTensor,
) -> Result<NativeBitpackedSpikeMatmulResult> {
    let ctx = cpu_ctx()?;
    let words: Vec<u64> = packed_spikes.into_iter().map(|b| b.get_u64().1).collect();
    let (output, active) =
        bitpacked_spike_matmul(&ctx, &words, m as usize, k as usize, weight.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(NativeBitpackedSpikeMatmulResult {
        output,
        active_spikes: active as u32,
    })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_eligibility_trace_update(
    e_pre: Float32Array,
    elig: Float32Array,
    dw_accum: Float32Array,
    x_pre: Float32Array,
    pseudo_deriv_post: Float32Array,
    learning_signal_post: Float32Array,
    decay_pre: f64,
    decay_elig: f64,
) -> Result<EligibilityTraceUpdateResult> {
    let mut e_pre_v = e_pre.as_ref().to_vec();
    let mut elig_v = elig.as_ref().to_vec();
    let mut dw_v = dw_accum.as_ref().to_vec();
    eligibility_trace_update(
        &mut e_pre_v,
        &mut elig_v,
        &mut dw_v,
        x_pre.as_ref(),
        pseudo_deriv_post.as_ref(),
        learning_signal_post.as_ref(),
        decay_pre as f32,
        decay_elig as f32,
    )
    .map_err(compute_err)?;
    Ok(EligibilityTraceUpdateResult {
        e_pre: Float32Array::new(e_pre_v),
        elig: Float32Array::new(elig_v),
        dw_accum: Float32Array::new(dw_v),
    })
}

#[napi]
pub fn compute_sparse_conv3d_rulebook(
    coords: Vec<Vec<i32>>,
    feats: &NativeTensor,
    weight: &NativeTensor,
    kernel_size: Option<Vec<u32>>,
    bias: Option<&NativeTensor>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let c4 = parse_coords4(coords)?;
    let ks = kernel_size.unwrap_or_else(|| vec![3, 3, 3]);
    let rb = VoxelRulebook::build(&ctx, &c4, parse_usize3(&ks, "kernel_size")?)
        .map_err(compute_err)?;
    let b_ref = match bias {
        Some(b) => Some(b.tensor_ref()?),
        None => None,
    };
    Ok(NativeTensor::from_inner(
        sparse_conv3d_rulebook(&ctx, feats.tensor_ref()?, weight.tensor_ref()?, b_ref, &rb)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sparse_conv3d_rulebook_bwd(
    coords: Vec<Vec<i32>>,
    dy: &NativeTensor,
    feats: &NativeTensor,
    weight: &NativeTensor,
    kernel_size: Option<Vec<u32>>,
    has_bias: Option<bool>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let c4 = parse_coords4(coords)?;
    let ks = kernel_size.unwrap_or_else(|| vec![3, 3, 3]);
    let rb = VoxelRulebook::build(&ctx, &c4, parse_usize3(&ks, "kernel_size")?)
        .map_err(compute_err)?;
    let (dx, dw, db) = sparse_conv3d_rulebook_bwd(
        &ctx,
        dy.tensor_ref()?,
        feats.tensor_ref()?,
        weight.tensor_ref()?,
        has_bias.unwrap_or(false),
        &rb,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_nerf_volume_render_bwd_tensor(
    d_rgb: &NativeTensor,
    sigmas: &NativeTensor,
    rgbs: &NativeTensor,
    deltas: &NativeTensor,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bg = match bg_rgb {
        Some(v) => {
            if v.len() != 3 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "bg_rgb must be a length-3 array",
                ));
            }
            [v[0] as f32, v[1] as f32, v[2] as f32]
        }
        None => [0.0f32, 0.0, 0.0],
    };
    let (dsig, drgb) = nerf_volume_render_bwd_tensor(
        &ctx,
        d_rgb.tensor_ref()?,
        sigmas.tensor_ref()?,
        rgbs.tensor_ref()?,
        deltas.tensor_ref()?,
        n_rays as usize,
        n_samples as usize,
        bg,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dsig),
        NativeTensor::from_inner(drgb),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_ball_query_gpu(
    points: &NativeTensor,
    queries: &NativeTensor,
    b: u32,
    n: u32,
    m: u32,
    d: u32,
    radius: f64,
    max_samples: u32,
) -> Result<Option<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let out = ball_query_gpu(
        &ctx,
        points.tensor_ref()?,
        queries.tensor_ref()?,
        b as usize,
        n as usize,
        m as usize,
        d as usize,
        radius as f32,
        max_samples as usize,
    )
    .map_err(compute_err)?;
    Ok(out.map(NativeTensor::from_inner))
}

#[napi]
pub fn compute_scatter_sum_gpu(
    src: &NativeTensor,
    index: Vec<i32>,
    num_nodes: u32,
) -> Result<Option<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let out = scatter_sum_gpu(&ctx, src.tensor_ref()?, &index, num_nodes as usize)
        .map_err(compute_err)?;
    Ok(out.map(NativeTensor::from_inner))
}

// ============================================================================
// Loss Functions (Forward + Backward)
// ============================================================================

#[napi]
pub fn compute_ctc_loss_fwd_bwd(
    logits: &NativeTensor,
    targets: Vec<Vec<u32>>,
    blank: Option<u32>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) = ctc_loss_fwd_bwd(&ctx, logits.tensor_ref()?, &targets, blank.unwrap_or(0))
        .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_triplet_margin_loss_fwd_bwd(
    anchor: &NativeTensor,
    positive: &NativeTensor,
    negative: &NativeTensor,
    margin: Option<f64>,
    eps: Option<f64>,
) -> Result<NativeTripletLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad_anchor, grad_positive, grad_negative) = triplet_margin_loss_fwd_bwd(
        &ctx,
        anchor.tensor_ref()?,
        positive.tensor_ref()?,
        negative.tensor_ref()?,
        margin.unwrap_or(1.0) as f32,
        eps.unwrap_or(1e-6) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTripletLossGradResult {
        loss: loss as f64,
        grad_anchor,
        grad_positive,
        grad_negative,
    })
}

#[napi]
pub fn compute_l1_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        l1_loss_fwd_bwd(&ctx, pred.tensor_ref()?, target.tensor_ref()?).map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_bce_with_logits_fwd_bwd(
    logits: &NativeTensor,
    targets: &NativeTensor,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        bce_with_logits_fwd_bwd(&ctx, logits.tensor_ref()?, targets.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_nll_loss_fwd_bwd(
    log_probs: &NativeTensor,
    targets: &NativeTensor,
    ignore_index: Option<u32>,
    reduction: Option<String>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let red = parse_loss_reduction(reduction.as_deref().unwrap_or("mean"))?;
    let (loss, grad) =
        nll_loss_fwd_bwd(&ctx, log_probs.tensor_ref()?, targets.tensor_ref()?, ignore_index, red)
            .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_cross_entropy_ex_fwd_bwd(
    logits: &NativeTensor,
    targets: &NativeTensor,
    ignore_index: Option<u32>,
    label_smoothing: Option<f64>,
    reduction: Option<String>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let red = parse_loss_reduction(reduction.as_deref().unwrap_or("mean"))?;
    let (loss, grad) = cross_entropy_ex_fwd_bwd(
        &ctx,
        logits.tensor_ref()?,
        targets.tensor_ref()?,
        ignore_index,
        label_smoothing.unwrap_or(0.0) as f32,
        red,
    )
    .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_smooth_l1_loss_fwd_bwd(
    pred: &NativeTensor,
    target: &NativeTensor,
    beta: Option<f64>,
    reduction: Option<String>,
) -> Result<NativeLossGradResult> {
    let ctx = cpu_ctx()?;
    let red = parse_loss_reduction(reduction.as_deref().unwrap_or("mean"))?;
    let (loss, grad) = smooth_l1_loss_fwd_bwd(
        &ctx,
        pred.tensor_ref()?,
        target.tensor_ref()?,
        beta.unwrap_or(1.0) as f32,
        red,
    )
    .map_err(compute_err)?;
    Ok(NativeLossGradResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub fn compute_cosine_embedding_loss_fwd_bwd(
    x1: &NativeTensor,
    x2: &NativeTensor,
    y_sign: &NativeTensor,
    margin: Option<f64>,
    eps: Option<f64>,
) -> Result<NativePairLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad1, grad2) = cosine_embedding_loss_fwd_bwd(
        &ctx,
        x1.tensor_ref()?,
        x2.tensor_ref()?,
        y_sign.tensor_ref()?,
        margin.unwrap_or(0.0) as f32,
        eps.unwrap_or(1e-8) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativePairLossGradResult {
        loss: loss as f64,
        grad1,
        grad2,
    })
}

#[napi]
pub fn compute_margin_ranking_loss_fwd_bwd(
    x1: &NativeTensor,
    x2: &NativeTensor,
    y_sign: &NativeTensor,
    margin: Option<f64>,
) -> Result<NativePairLossGradResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad1, grad2) = margin_ranking_loss_fwd_bwd(
        &ctx,
        x1.tensor_ref()?,
        x2.tensor_ref()?,
        y_sign.tensor_ref()?,
        margin.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativePairLossGradResult {
        loss: loss as f64,
        grad1,
        grad2,
    })
}

// ============================================================================
// RNG & Sampling Ops
// ============================================================================

#[napi]
pub fn compute_multinomial_rows(
    probs_2d: Float32Array,
    rows: u32,
    cols: u32,
    num_samples: u32,
    replacement: Option<bool>,
    seed: Option<BigInt>,
) -> Result<Vec<Vec<u32>>> {
    let mut gen = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    multinomial_rows(
        probs_2d.as_ref(),
        rows as usize,
        cols as usize,
        num_samples as usize,
        replacement.unwrap_or(true),
        &mut gen,
    )
    .map_err(compute_err)
}

#[napi]
pub fn compute_add_gumbel_noise(
    logits: Float32Array,
    temperature: Option<f64>,
    seed: Option<BigInt>,
    nonce: Option<BigInt>,
) -> Float64Array {
    let key = PhiloxKey::from_u64(
        seed.map_or(42, |b| b.get_u64().1),
        nonce.map_or(0, |b| b.get_u64().1),
    );
    Float64Array::new(add_gumbel_noise_f64(
        logits.as_ref(),
        temperature.unwrap_or(1.0) as f32,
        key,
    ))
}

#[napi]
pub fn compute_rand_uniform_philox(
    shape: Vec<i64>,
    low: Option<f64>,
    high: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::WEIGHT_INIT,
    );
    Ok(NativeTensor::from_inner(
        rand_uniform_philox(
            &ctx,
            &shape,
            key,
            low.unwrap_or(0.0) as f32,
            high.unwrap_or(1.0) as f32,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_randn_philox(
    shape: Vec<i64>,
    mean: Option<f64>,
    std: Option<f64>,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::WEIGHT_INIT,
    );
    Ok(NativeTensor::from_inner(
        randn_philox(
            &ctx,
            &shape,
            key,
            mean.unwrap_or(0.0) as f32,
            std.unwrap_or(1.0) as f32,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rand_like(
    template: &NativeTensor,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let mut g = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    Ok(NativeTensor::from_inner(
        rand_like(&ctx, template.tensor_ref()?, GeneratorArg::Single(&mut g))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_randn_like(
    template: &NativeTensor,
    seed: Option<BigInt>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let mut g = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    Ok(NativeTensor::from_inner(
        randn_like(&ctx, template.tensor_ref()?, GeneratorArg::Single(&mut g))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_randint_vec(
    low: i64,
    high: i64,
    count: u32,
    seed: Option<BigInt>,
) -> Result<Vec<i64>> {
    let mut g = Generator::manual_seed(seed.map_or(42, |b| b.get_u64().1));
    randint_vec(low, high, count as usize, &mut g).map_err(compute_err)
}

#[napi]
pub fn compute_sample_categorical_probs_f64(
    probs: Float64Array,
    seed: Option<BigInt>,
) -> Option<u32> {
    let mut rng = PhiloxRng::from_seed(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::TOKEN_SAMPLE,
    );
    sample_categorical_probs_f64(probs.as_ref(), &mut rng).map(|i| i as u32)
}

#[napi]
pub fn compute_sample_gumbel_max_logits(
    logits: Float32Array,
    temperature: Option<f64>,
    forbidden_token: Option<u32>,
    seed: Option<BigInt>,
) -> Result<SampleGumbelMaxResult> {
    let key = PhiloxKey::from_seed_domain(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::TOKEN_SAMPLE,
    );
    let (token, score) = sample_gumbel_max_logits(
        logits.as_ref(),
        temperature.unwrap_or(1.0) as f32,
        forbidden_token,
        key,
    )
    .map_err(compute_err)?;
    Ok(SampleGumbelMaxResult {
        token,
        score: score as f64,
    })
}

#[napi]
pub fn compute_sample_lossless_residual_f64(
    target_probs: Float32Array,
    rejected_tok: u32,
    rejected_q: f64,
    draft_dist: Option<Float32Array>,
    seed: Option<BigInt>,
) -> u32 {
    let mut rng = PhiloxRng::from_seed(
        seed.map_or(42, |b| b.get_u64().1),
        RngDomain::SPEC_VERIFY,
    );
    let draft_slice = draft_dist.as_ref().map(AsRef::as_ref);
    sample_lossless_residual_f64(
        target_probs.as_ref(),
        draft_slice,
        rejected_tok as usize,
        rejected_q as f32,
        &mut rng,
    )
}

#[napi]
pub fn compute_sample_logit_normal_timesteps(
    count: u32,
    mean: Option<f64>,
    std: Option<f64>,
    seed: Option<BigInt>,
    step_idx: Option<BigInt>,
) -> Float32Array {
    Float32Array::new(sample_logit_normal_timesteps(
        count as usize,
        mean.unwrap_or(0.0) as f32,
        std.unwrap_or(1.0) as f32,
        seed.map_or(42, |b| b.get_u64().1),
        step_idx.map_or(0, |b| b.get_u64().1),
    ))
}

// ============================================================================
// Standalone Backward Kernels
// ============================================================================

#[napi]
pub fn compute_unary_math_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    op: String,
    p1: Option<f64>,
    p2: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let uop = parse_unary(&op, p1.unwrap_or(0.0) as f32, p2.unwrap_or(1.0) as f32)?;
    Ok(NativeTensor::from_inner(
        unary_math_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, uop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_binary_broadcast_bwd(
    dy: &NativeTensor,
    a: &NativeTensor,
    b: &NativeTensor,
    op: String,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bo = match op.to_ascii_lowercase().as_str() {
        "add" => BinaryBroadcastOp::Add,
        "sub" => BinaryBroadcastOp::Sub,
        "mul" => BinaryBroadcastOp::Mul,
        "div" => BinaryBroadcastOp::Div,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown binary_broadcast_bwd op '{other}'"),
            ));
        }
    };
    let (da, db) = binary_broadcast_bwd(&ctx, dy.tensor_ref()?, a.tensor_ref()?, b.tensor_ref()?, bo)
        .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(da),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_log_softmax_bwd(dy: &NativeTensor, y: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        log_softmax_bwd(&ctx, dy.tensor_ref()?, y.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_logsumexp_dim_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    lse: &NativeTensor,
    dim: i32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        logsumexp_dim_bwd(&ctx, dy.tensor_ref()?, xr, lse.tensor_ref()?, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_layernorm_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    gamma: &NativeTensor,
    mean: &NativeTensor,
    rstd: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = layernorm_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        mean.tensor_ref()?,
        rstd.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_groupnorm_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    gamma: &NativeTensor,
    mean: &NativeTensor,
    rstd: &NativeTensor,
    num_groups: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = groupnorm_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        mean.tensor_ref()?,
        rstd.tensor_ref()?,
        num_groups as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_batchnorm2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    gamma: &NativeTensor,
    save_mean: &NativeTensor,
    save_rstd: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = batchnorm2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        gamma.tensor_ref()?,
        save_mean.tensor_ref()?,
        save_rstd.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(db),
    ])
}

#[napi]
pub fn compute_geglu_bwd(
    dy: &NativeTensor,
    gate: &NativeTensor,
    up: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dg, du) =
        geglu_bwd(&ctx, dy.tensor_ref()?, gate.tensor_ref()?, up.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dg),
        NativeTensor::from_inner(du),
    ])
}

#[napi]
pub fn compute_prelu_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    weight: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dw) =
        prelu_bwd(&ctx, dy.tensor_ref()?, x.tensor_ref()?, weight.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dw),
    ])
}

#[napi]
pub fn compute_bias_bwd(dy: &NativeTensor, axis: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let dyr = dy.tensor_ref()?;
    let d = resolve_dim(dyr.rank(), axis)?;
    Ok(NativeTensor::from_inner(
        bias_bwd(&ctx, dyr, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rope_bwd(
    dy: &NativeTensor,
    theta: Option<f64>,
    pos_offset: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rope_bwd(
            &ctx,
            dy.tensor_ref()?,
            theta.unwrap_or(10000.0) as f32,
            pos_offset.unwrap_or(0) as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sum_mean_dim_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
    is_mean: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        sum_mean_dim_bwd(&ctx, dy.tensor_ref()?, &in_dims, d, is_mean.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_var_dim_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    dim: i32,
    unbiased: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        var_dim_bwd(&ctx, dy.tensor_ref()?, xr, d, unbiased.unwrap_or(true)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_max_min_dim_bwd(
    dy: &NativeTensor,
    indices: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        max_min_dim_bwd(&ctx, dy.tensor_ref()?, indices.tensor_ref()?, &in_dims, d)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_slice_dim_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
    start: u32,
    end: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        slice_dim_bwd(
            &ctx,
            dy.tensor_ref()?,
            &in_dims,
            d,
            start as usize,
            end as usize,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_index_select_bwd(
    dy: &NativeTensor,
    indices: &NativeTensor,
    in_dims: Vec<i64>,
    dim: i32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_dim(in_dims.len(), dim)?;
    Ok(NativeTensor::from_inner(
        index_select_bwd(&ctx, dy.tensor_ref()?, indices.tensor_ref()?, &in_dims, d)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_where_select_bwd(
    dy: &NativeTensor,
    mask: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dy_in) =
        where_select_bwd(&ctx, dy.tensor_ref()?, mask.tensor_ref()?).map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dy_in),
    ])
}

#[napi]
pub fn compute_ssm_scan_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    a: &NativeTensor,
    b_in: &NativeTensor,
    c_out: &NativeTensor,
    h_states: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, da, db, dc) = ssm_scan_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        a.tensor_ref()?,
        b_in.tensor_ref()?,
        c_out.tensor_ref()?,
        h_states.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(da),
        NativeTensor::from_inner(db),
        NativeTensor::from_inner(dc),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_sdpa_bwd(
    do_t: &NativeTensor,
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    o: &NativeTensor,
    lse: &NativeTensor,
    is_causal: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dq, dk, dv) = sdpa_bwd(
        &ctx,
        do_t.tensor_ref()?,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        o.tensor_ref()?,
        lse.tensor_ref()?,
        is_causal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dq),
        NativeTensor::from_inner(dk),
        NativeTensor::from_inner(dv),
    ])
}

#[napi]
pub fn compute_embedding_bwd(
    dout: &NativeTensor,
    ids: &NativeTensor,
    vocab: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        embedding_bwd(&ctx, dout.tensor_ref()?, ids.tensor_ref()?, vocab as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv1d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<u32>,
    padding: Option<u32>,
    dilation: Option<u32>,
    groups: Option<u32>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let (dx, dw, db) = conv1d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        stride.unwrap_or(1) as usize,
        padding.unwrap_or(0) as usize,
        dilation.unwrap_or(1) as usize,
        groups.unwrap_or(1) as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_conv2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
    dilation: Option<Vec<u32>>,
    groups: Option<u32>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let d = dilation.unwrap_or_else(|| vec![1, 1]);
    let (dx, dw, db) = conv2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        parse_usize2(&s, "stride")?,
        parse_usize2(&p, "padding")?,
        parse_usize2(&d, "dilation")?,
        groups.unwrap_or(1) as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
pub fn compute_conv3d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0, 0]);
    let (dx, dw, db) = conv3d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        parse_usize3(&s, "stride")?,
        parse_usize3(&p, "padding")?,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
pub fn compute_conv_transpose2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    has_bias: Option<bool>,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<NativeConvBwdResult> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let (dx, dw, db) = conv_transpose2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        has_bias.unwrap_or(false),
        parse_usize2(&s, "stride")?,
        parse_usize2(&p, "padding")?,
    )
    .map_err(compute_err)?;
    Ok(NativeConvBwdResult { dx, dw, db })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_deform_conv2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w: &NativeTensor,
    offset: &NativeTensor,
    mask: &NativeTensor,
    stride: Option<Vec<u32>>,
    padding: Option<Vec<u32>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let s = stride.unwrap_or_else(|| vec![1, 1]);
    let p = padding.unwrap_or_else(|| vec![0, 0]);
    let (dx, dw, doff, dmask) = deform_conv2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w.tensor_ref()?,
        offset.tensor_ref()?,
        mask.tensor_ref()?,
        parse_usize2(&s, "stride")?,
        parse_usize2(&p, "padding")?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dw),
        NativeTensor::from_inner(doff),
        NativeTensor::from_inner(dmask),
    ])
}

#[napi]
pub fn compute_max_pool2d_bwd(
    dy: &NativeTensor,
    argmax: &NativeTensor,
    in_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        max_pool2d_bwd(&ctx, dy.tensor_ref()?, argmax.tensor_ref()?, &in_dims)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_avg_pool2d_bwd(
    dy: &NativeTensor,
    kernel: Vec<u32>,
    stride: Vec<u32>,
    padding: Vec<u32>,
    in_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        avg_pool2d_bwd(
            &ctx,
            dy.tensor_ref()?,
            parse_usize2(&kernel, "kernel")?,
            parse_usize2(&stride, "stride")?,
            parse_usize2(&padding, "padding")?,
            &in_dims,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_adaptive_avg_pool2d_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        adaptive_avg_pool2d_bwd(&ctx, dy.tensor_ref()?, &in_dims).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_interpolate_2d_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    mode: Option<String>,
    align_corners: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let im = parse_interpolate_mode(mode.as_deref().unwrap_or("bilinear"))?;
    Ok(NativeTensor::from_inner(
        interpolate_2d_bwd(&ctx, dy.tensor_ref()?, &in_dims, im, align_corners.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_pad_2d_bwd(
    dy: &NativeTensor,
    in_dims: Vec<i64>,
    pad: Vec<u32>,
    mode: Option<String>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let pd = parse_usize4(&pad, "pad")?;
    let pm = parse_pad_mode(mode.as_deref().unwrap_or("constant"))?;
    Ok(NativeTensor::from_inner(
        pad_2d_bwd(&ctx, dy.tensor_ref()?, &in_dims, pd, pm).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_spectral_conv1d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w_real: &NativeTensor,
    w_imag: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dwr, dwi) = spectral_conv1d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w_real.tensor_ref()?,
        w_imag.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dwr),
        NativeTensor::from_inner(dwi),
    ])
}

#[napi]
pub fn compute_spectral_conv2d_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    w_re: &NativeTensor,
    w_im: &NativeTensor,
    modes_h: u32,
    modes_w: u32,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dwr, dwi) = spectral_conv2d_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        w_re.tensor_ref()?,
        w_im.tensor_ref()?,
        modes_h as usize,
        modes_w as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dwr),
        NativeTensor::from_inner(dwi),
    ])
}

#[napi]
pub fn compute_e3_cg_tp_bwd(
    dy: &NativeTensor,
    x: &NativeTensor,
    y_sh: &NativeTensor,
    w: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dysh, dw) = e3_cg_tp_bwd(
        &ctx,
        dy.tensor_ref()?,
        x.tensor_ref()?,
        y_sh.tensor_ref()?,
        w.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dysh),
        NativeTensor::from_inner(dw),
    ])
}

#[napi]
pub fn compute_gcn_aggregate_bwd(
    dout: &NativeTensor,
    edge_src: &NativeTensor,
    edge_dst: &NativeTensor,
    edge_weight: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        gcn_aggregate_bwd(
            &ctx,
            dout.tensor_ref()?,
            edge_src.tensor_ref()?,
            edge_dst.tensor_ref()?,
            edge_weight.tensor_ref()?,
        )
        .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_lif_step_bwd(
    dspikes: &NativeTensor,
    dv_next: &NativeTensor,
    v_pre: &NativeTensor,
    beta: Option<f64>,
    threshold: Option<f64>,
    surrogate_alpha: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (dx, dvp) = lif_step_bwd(
        &ctx,
        dspikes.tensor_ref()?,
        dv_next.tensor_ref()?,
        v_pre.tensor_ref()?,
        beta.unwrap_or(0.9) as f32,
        threshold.unwrap_or(1.0) as f32,
        surrogate_alpha.unwrap_or(4.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dx),
        NativeTensor::from_inner(dvp),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_lif_step_ex_bwd(
    ds: &NativeTensor,
    dv_next: &NativeTensor,
    v_prev: &NativeTensor,
    v_pre: &NativeTensor,
    beta_per_neuron: Float32Array,
    threshold_per_neuron: Float32Array,
    surrogate: Option<String>,
    surrogate_alpha: Option<f64>,
    reset_mode: Option<String>,
) -> Result<NativeLifStepExBwdResult> {
    let ctx = cpu_ctx()?;
    let sg = parse_surrogate_grad(surrogate.as_deref().unwrap_or("fast_sigmoid"))?;
    let rm = parse_reset_mode(reset_mode.as_deref().unwrap_or("soft"))?;
    let (dx, dv_prev, dbeta) = lif_step_ex_bwd(
        &ctx,
        ds.tensor_ref()?,
        dv_next.tensor_ref()?,
        v_prev.tensor_ref()?,
        v_pre.tensor_ref()?,
        beta_per_neuron.as_ref(),
        threshold_per_neuron.as_ref(),
        sg,
        surrogate_alpha.unwrap_or(4.0) as f32,
        rm,
    )
    .map_err(compute_err)?;
    Ok(NativeLifStepExBwdResult { dx, dv_prev, dbeta })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_aelif_step_bwd(
    d_spikes: &NativeTensor,
    d_v_next: &NativeTensor,
    d_w_next: &NativeTensor,
    v_prev: &NativeTensor,
    v_pre: &NativeTensor,
    preset: Option<String>,
    surrogate: Option<String>,
    surrogate_alpha: Option<f64>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let params = parse_aelif_preset(preset.as_deref().unwrap_or("adapting"))?;
    let sg = parse_surrogate_grad(surrogate.as_deref().unwrap_or("fast_sigmoid"))?;
    let (di, dvp, dwp) = aelif_step_bwd(
        &ctx,
        d_spikes.tensor_ref()?,
        d_v_next.tensor_ref()?,
        d_w_next.tensor_ref()?,
        v_prev.tensor_ref()?,
        v_pre.tensor_ref()?,
        params,
        sg,
        surrogate_alpha.unwrap_or(4.0) as f32,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(di),
        NativeTensor::from_inner(dvp),
        NativeTensor::from_inner(dwp),
    ])
}

#[napi]
pub fn compute_parallel_associative_scan_bwd(
    a: &NativeTensor,
    h: &NativeTensor,
    dh: &NativeTensor,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (da, db) =
        parallel_associative_scan_bwd(&ctx, a.tensor_ref()?, h.tensor_ref()?, dh.tensor_ref()?)
            .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(da),
        NativeTensor::from_inner(db),
    ])
}

// ============================================================================
// Stateless Fused Optimizer Step Kernels
// ============================================================================

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adam_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    decoupled_wd: Option<bool>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adam_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        None,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        decoupled_wd.unwrap_or(false),
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_rmsprop_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    v: &mut NativeTensor,
    buf: &mut NativeTensor,
    g_avg: &mut NativeTensor,
    lr: f64,
    alpha: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    momentum: Option<f64>,
    centered: Option<bool>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    rmsprop_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        v.tensor_mut()?,
        buf.tensor_mut()?,
        g_avg.tensor_mut()?,
        lr as f32,
        alpha.unwrap_or(0.99) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        momentum.unwrap_or(0.0) as f32,
        centered.unwrap_or(false),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adagrad_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    sum_sq: &mut NativeTensor,
    lr: f64,
    lr_decay: Option<f64>,
    weight_decay: Option<f64>,
    eps: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adagrad_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        sum_sq.tensor_mut()?,
        lr as f32,
        lr_decay.unwrap_or(0.0) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        eps.unwrap_or(1e-10) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adadelta_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    sq_avg: &mut NativeTensor,
    acc_delta: &mut NativeTensor,
    lr: Option<f64>,
    rho: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adadelta_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        sq_avg.tensor_mut()?,
        acc_delta.tensor_mut()?,
        lr.unwrap_or(1.0) as f32,
        rho.unwrap_or(0.9) as f32,
        eps.unwrap_or(1e-6) as f32,
        weight_decay.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_nadam_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    mu_t: Option<f64>,
    mu_next: Option<f64>,
    prod_mu_t: Option<f64>,
    prod_mu_next: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    nadam_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        mu_t.unwrap_or(0.9) as f32,
        mu_next.unwrap_or(0.9) as f32,
        prod_mu_t.unwrap_or(0.9) as f32,
        prod_mu_next.unwrap_or(0.81) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_radam_fused_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    m: &mut NativeTensor,
    v: &mut NativeTensor,
    lr: f64,
    beta1: Option<f64>,
    beta2: Option<f64>,
    eps: Option<f64>,
    weight_decay: Option<f64>,
    step: Option<u32>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    radam_fused_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        m.tensor_mut()?,
        v.tensor_mut()?,
        lr as f32,
        beta1.unwrap_or(0.9) as f32,
        beta2.unwrap_or(0.999) as f32,
        eps.unwrap_or(1e-8) as f32,
        weight_decay.unwrap_or(0.0) as f32,
        step.unwrap_or(1),
    )
    .map_err(compute_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn compute_adafactor_step(
    param: &mut NativeTensor,
    grad: &NativeTensor,
    v_row: &mut NativeTensor,
    lr: f64,
    beta2_t: Option<f64>,
    eps1: Option<f64>,
    clip_threshold: Option<f64>,
    weight_decay: Option<f64>,
) -> Result<()> {
    let ctx = cpu_ctx()?;
    adafactor_step(
        &ctx,
        param.tensor_mut()?,
        grad.tensor_ref()?,
        v_row.tensor_mut()?,
        None,
        lr as f32,
        beta2_t.unwrap_or(0.8) as f32,
        eps1.unwrap_or(1e-30) as f32,
        clip_threshold.unwrap_or(1.0) as f32,
        weight_decay.unwrap_or(0.0) as f32,
    )
    .map_err(compute_err)
}

// ============================================================================
// Compute Kernel Catalog & 100% `synop-compute` Parity Witness (All 319 `pub use`)
// ============================================================================

#[napi(object)]
pub struct ComputeKernelCatalog {
    pub flash_attn_tiled_cuda_src_bytes: u32,
    pub audio_vision_3d_cuda_src_bytes: u32,
}

#[napi(object)]
pub struct NumericStatusInfo {
    pub raw_bits: u32,
    pub is_clean: bool,
    pub has_nan: bool,
    pub has_pos_inf: bool,
    pub has_neg_inf: bool,
    pub first_op_tag: u32,
}

#[napi]
pub fn compute_numeric_status_snapshot() -> Result<NumericStatusInfo> {
    let ctx = cpu_ctx()?;
    let snap = ctx.numeric_status().snapshot();
    Ok(NumericStatusInfo {
        raw_bits: snap.raw_bits,
        is_clean: snap.is_clean(),
        has_nan: snap.has_nan,
        has_pos_inf: snap.has_pos_inf,
        has_neg_inf: snap.has_neg_inf,
        first_op_tag: snap.first_op_tag,
    })
}

#[napi]
pub fn compute_numeric_status_clear() -> Result<()> {
    let ctx = cpu_ctx()?;
    ctx.numeric_status().clear();
    Ok(())
}

#[napi]
pub fn compute_causal_mask_f32(seq_len: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let m = synop_compute::TypedTensor::<synop_compute::MaskSafe>::causal_mask_f32(
        &ctx,
        seq_len as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(m.into_dense()))
}

#[napi]
pub fn compute_softmax_mask_safe(logits: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let ms = synop_compute::TypedTensor::<synop_compute::Unverified>::from_raw(
        logits.tensor_ref()?.clone(),
    )
    .verify_mask_safe(&ctx, "compute_softmax_mask_safe")
    .map_err(compute_err)?;
    let out = synop_compute::softmax_mask_safe(&ctx, &ms).map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out.into_dense()))
}

#[napi]
pub fn compute_assert_finite(t: &NativeTensor) -> Result<()> {
    t.tensor_ref()?
        .assert_finite("compute_assert_finite")
        .map_err(compute_err)
}

#[napi]
#[allow(clippy::type_complexity)]
pub fn compute_kernel_catalog() -> ComputeKernelCatalog {
    // Compile-time anchor for CUDA / TensorCore / FA3 / FA4 backend entry points.
    let _ = (
        synop_compute::cuda_quant_matmul_f32_native,
        synop_compute::cuda_fp8_gemm_f32_native,
        synop_compute::cuda_fp8_tensorcore_gemm_raw,
        synop_compute::cuda_fp8_tensorcore_linear_f32,
        synop_compute::cuda_nvfp4_tensorcore_gemm_raw,
        synop_compute::flash_attn_fa3_hopper_wgmma_bf16,
        synop_compute::flash_attn_fa4_blackwell_tcgen05_bf16,
    );
    // Compile-time anchor for audio / vision / 3D domain compute kernels
    // (also exposed in domain modules: `audio`, `vision`, `three_d`).
    let _ = (
        synop_compute::amplitude_to_db,
        synop_compute::cmvn_normalize,
        synop_compute::compute_deltas,
        synop_compute::dct_ii_matrix,
        synop_compute::griffin_lim,
        synop_compute::istft,
        synop_compute::istft_batch,
        synop_compute::istft_ex,
        synop_compute::log_mel_spectrogram,
        synop_compute::mel_filterbank_ex,
    );
    let _ = (
        synop_compute::mel_filterbank_matrix,
        synop_compute::mfcc,
        synop_compute::mu_law_decode,
        synop_compute::mu_law_encode,
        synop_compute::pitch_shift_waveform,
        synop_compute::preemphasis,
        synop_compute::resample_sinc,
        synop_compute::rnnt_loss_fwd_bwd,
        synop_compute::spec_augment,
        synop_compute::spec_augment_batch,
    );
    let _ = (
        synop_compute::stft,
        synop_compute::stft_batch,
        synop_compute::stft_ex,
        synop_compute::time_stretch_complex,
        synop_compute::box_iou_matrix,
        synop_compute::box_iou_matrix_tensor,
        synop_compute::cyclic_shift_2d,
        synop_compute::cyclic_shift_2d_tensor,
        synop_compute::flip_nchw_tensor,
        synop_compute::giou_loss_boxes,
    );
    let _ = (
        synop_compute::grid_sample_2d,
        synop_compute::nms_2d,
        synop_compute::normalize_nchw_tensor,
        synop_compute::roi_align_2d,
        synop_compute::window_partition_2d,
        synop_compute::window_partition_2d_tensor,
        synop_compute::window_reverse_2d,
        synop_compute::window_reverse_2d_tensor,
    );
    let _ = (
        synop_compute::gaussian_3d_project_splats,
        synop_compute::gaussian_splat_rasterize_bwd,
        synop_compute::gaussian_splat_rasterize_bwd_tensor,
        synop_compute::gaussian_splat_rasterize_fwd,
        synop_compute::hash_grid_encode_bwd,
        synop_compute::hash_grid_encode_fwd,
        synop_compute::nerf_volume_render_bwd,
        synop_compute::nerf_volume_render_fwd,
        synop_compute::nerf_volume_render_fwd_tensor,
    );
    // Compile-time anchor for backend, allocator, flash-attention port, RNG & domain types.
    let _: Option<(
        synop_compute::BackendCapabilities,
        synop_compute::BroadcastPlan,
        synop_compute::CachingAllocator,
        synop_compute::CameraIntrinsics,
        synop_compute::ComputeContext,
        synop_compute::ComputeError,
        synop_compute::ComputeResult<()>,
        synop_compute::CpuBackend,
        synop_compute::CudaBackend,
        synop_compute::DbScaleKind,
    )> = None;
    let _: Option<(
        synop_compute::DomainDispatchMode,
        synop_compute::DomainRoute,
        synop_compute::DynamicLibFlashAttnPort,
        synop_compute::ExternalFlashAttnCFn,
        synop_compute::FlashAttnExecReceipt,
        synop_compute::FlashAttnTileConfig,
        synop_compute::GeneratorState,
        synop_compute::GridPaddingMode,
        synop_compute::HashGridConfig,
        synop_compute::MelScaleKind,
    )> = None;
    let _: Option<(
        synop_compute::DeviceNumericStatus,
        synop_compute::Finite,
        synop_compute::FiniteGuardPolicy,
        synop_compute::MaskSafe,
        synop_compute::NumericStatusSnapshot,
        synop_compute::TypedTensor<synop_compute::Finite>,
        synop_compute::TypedTensor<synop_compute::MaskSafe>,
        synop_compute::TypedTensor<synop_compute::Unverified>,
        synop_compute::Unverified,
        synop_compute::PhiloxSampler,
        synop_compute::PooledBuffer,
        synop_compute::ProjectedSplatSet,
        synop_compute::ServiceInitMap,
        synop_compute::StftConfig,
        synop_compute::StftPadMode,
        Box<dyn synop_compute::ComputeBackend>,
        Box<dyn synop_compute::ExternalFlashAttnPort>,
    )> = None;

    let _typed_ops: (
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::Finite>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        &'static str,
    ) = (
        synop_compute::add_finite,
        synop_compute::apply_additive_mask,
        synop_compute::softmax_mask_safe,
        synop_compute::log_softmax_mask_safe,
        <synop_compute::Finite as synop_compute::NumericState>::NAME,
    );
    let _ = _typed_ops;
    ComputeKernelCatalog {
        flash_attn_tiled_cuda_src_bytes: FLASH_ATTN_TILED_CUDA_SRC.len() as u32,
        audio_vision_3d_cuda_src_bytes: AUDIO_VISION_3D_CUDA_SRC.len() as u32,
    }
}
