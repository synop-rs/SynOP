//! Unified `synop-opschema`-validated high-level L1 compute operators (`rmsnorm`, `rope`,
//! `softmax`, `swiglu`, `add`, `matmul`, `sdpa`) dispatching transparently to CPU or CUDA GPU.

use synop_dtype::ScalarDType;
use synop_hal::DeviceKind;
use synop_opschema::ops::{eltwise, linalg, reduce};
use synop_opschema::{
    AttrValueSpec, ConcreteSymDimResolver, MetaInferenceContext, OpCode, TensorMetaSpec,
    infer_core_op_meta,
};

use crate::kernels::{cpu, cuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor, QuantizedTensorQ4_0};

fn infer_and_validate<'a>(
    ctx: &ComputeContext,
    opcode: OpCode,
    inputs: &[TensorMetaSpec],
    attrs: &[(&'static str, AttrValueSpec<'a>)],
) -> ComputeResult<Vec<TensorMetaSpec>> {
    let mut resolver = ConcreteSymDimResolver::new();
    let mut out_buf = [TensorMetaSpec::scalar(ScalarDType::F32); 4];
    let mut mctx = MetaInferenceContext {
        opcode,
        inputs,
        attrs,
        resolver: &mut resolver,
        exec: ctx.exec_ctx(),
        outputs: &mut out_buf,
        output_count: 0,
    };
    infer_core_op_meta(&mut mctx)?;
    Ok(mctx.inferred_outputs().to_vec())
}

fn shape_to_i64_vec(meta: &TensorMetaSpec) -> Vec<i64> {
    meta.shape
        .as_slice()
        .iter()
        .map(|d| d.as_concrete().unwrap_or(0))
        .collect()
}

/// RMSNorm validated against `core::rms_norm` (`0x0108`). Returns `(normalized, rstd[F32])`.
pub fn rmsnorm(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let outs = infer_and_validate(
        ctx,
        reduce::opcodes::RMS_NORM,
        &[x.meta(), weight.meta()],
        &[("emit_rstd", AttrValueSpec::Bool(true))],
    )?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
    let mut rstd = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_rmsnorm_f32(ctx.cpu_device().unwrap(), x, weight, eps, &mut y, Some(&mut rstd))?
        }
        DeviceKind::CUDA => cuda::cuda_rmsnorm_f32(ctx, x, weight, eps, &mut y, Some(&mut rstd))?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for rmsnorm")),
    }
    Ok((y, rstd))
}

/// NeoX half-split Rotary Positional Embedding on `[B, H, S, D]`.
pub fn rope(
    ctx: &ComputeContext,
    x: &DenseTensor,
    theta: f32,
    pos_offset: usize,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("RoPE expects 4D [B, H, S, D]"));
    }
    let dims = shape_to_i64_vec(&x.meta());
    let mut y = DenseTensor::allocate(ctx, &dims, x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_rope_f32(ctx.cpu_device().unwrap(), x, theta, pos_offset, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_rope_f32(ctx, x, theta, pos_offset, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for rope")),
    }
    Ok(y)
}

/// Numerically stable Softmax over the last dimension validated against `core::softmax` (`0x0106`).
pub fn softmax(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(
        ctx,
        reduce::opcodes::SOFTMAX,
        &[x.meta()],
        &[("axis", AttrValueSpec::I64(-1))],
    )?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_softmax_f32(ctx.cpu_device().unwrap(), x, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_softmax_f32(ctx, x, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for softmax")),
    }
    Ok(y)
}

/// Fused SwiGLU (`silu(gate) * up`) validated against `core::binary` (`0x0002`).
pub fn swiglu(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(ctx, eltwise::opcodes::BINARY, &[gate.meta(), up.meta()], &[])?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), gate.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_swiglu_f32(ctx.cpu_device().unwrap(), gate, up, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_swiglu_f32(ctx, gate, up, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for swiglu")),
    }
    Ok(y)
}

/// Elementwise Residual Add (`a + b`) validated against `core::binary` (`0x0002`).
pub fn add(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(ctx, eltwise::opcodes::BINARY, &[a.meta(), b.meta()], &[])?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_add_f32(ctx.cpu_device().unwrap(), a, b, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_add_f32(ctx, a, b, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for add")),
    }
    Ok(y)
}

/// Matrix Multiplication validated against `core::matmul` (`0x0200`).
pub fn matmul(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::MATMUL,
        &[a.meta(), b.meta()],
        &[("transpose_b", AttrValueSpec::Bool(transpose_b))],
    )?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_matmul_f32(ctx.cpu_device().unwrap(), a, b, transpose_b, &mut y)?
        }
        DeviceKind::CUDA => cuda::cuda_matmul_f32(ctx, a, b, transpose_b, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for matmul")),
    }
    Ok(y)
}

/// Zero-copy GQA Causal Flash SDPA validated against `core::sdpa` (`0x0203`).
/// Returns `(O[B, H_q, S_q, D], LSE[B, H_q, S_q])`.
pub fn sdpa(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    is_causal: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    sdpa_cached(ctx, q, k, v, k.dims()[2], is_causal)
}

/// Zero-copy KV-Cache Strided Flash SDPA: reads `k_cache[B, H_kv, MaxSeq, D]` & `v_cache`
/// directly up to `valid_kv_len` (NO `kv_cache_slice` copy!) with bottom-right aligned causal
/// masking (`j <= i + (valid_kv_len - s_q)`) supporting full prefill, chunked prefill, and 1-token decode!
pub fn sdpa_cached(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    valid_kv_len: usize,
    is_causal: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::SDPA,
        &[q.meta(), k_cache.meta(), v_cache.meta()],
        &[("emit_lse", AttrValueSpec::Bool(true))],
    )?;
    let head_dim = q.dims()[3] as f32;
    let scale = 1.0f32 / head_dim.sqrt();
    let mut o = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), q.dtype())?;
    let mut lse = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_flash_sdpa_f32_strided(
            ctx.cpu_device().unwrap(),
            q,
            k_cache,
            v_cache,
            valid_kv_len,
            is_causal,
            scale,
            &mut o,
            Some(&mut lse),
        )?,
        DeviceKind::CUDA => cuda::cuda_flash_sdpa_f32_strided(
            ctx,
            q,
            k_cache,
            v_cache,
            valid_kv_len,
            is_causal,
            scale,
            &mut o,
            Some(&mut lse),
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for sdpa")),
    }
    Ok((o, lse))
}


/// 4D axis 1<->2 transpose (`[B, D1, D2, D3] -> [B, D2, D1, D3]`) validated against `core::permute` (`0x0501`).
pub fn transpose_12(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(
        ctx,
        synop_opschema::ops::view::opcodes::PERMUTE,
        &[x.meta()],
        &[("perm", AttrValueSpec::IntList(&[0, 2, 1, 3]))],
    )?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_transpose_12_f32(ctx.cpu_device().unwrap(), x, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_transpose_12_f32(ctx, x, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for transpose_12")),
    }
    Ok(y)
}


/// F32 -> BF16 cast on CPU (AVX2) or CUDA GPU.
pub fn cast_f32_to_bf16(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), ScalarDType::BF16)?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_cast_f32_to_bf16(ctx.cpu_device().unwrap(), x, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_cast_f32_to_bf16(ctx, x, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for cast_f32_to_bf16")),
    }
    Ok(y)
}

/// BF16 -> F32 cast on CPU (AVX2) or CUDA GPU.
pub fn cast_bf16_to_f32(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_cast_bf16_to_f32(ctx.cpu_device().unwrap(), x, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_cast_bf16_to_f32(ctx, x, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for cast_bf16_to_f32")),
    }
    Ok(y)
}

/// General Matrix Multiplication supporting `(transpose_a, transpose_b)`, 2D/3D/4D batches, & `F32`/`BF16`.
pub fn matmul_ex(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::MATMUL,
        &[a.meta(), b.meta()],
        &[
            ("transpose_a", AttrValueSpec::Bool(transpose_a)),
            ("transpose_b", AttrValueSpec::Bool(transpose_b)),
        ],
    )?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_matmul_general(ctx.cpu_device().unwrap(), a, b, transpose_a, transpose_b, &mut y)?
        }
        DeviceKind::CUDA => cuda::cuda_matmul_general(ctx, a, b, transpose_a, transpose_b, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for matmul_ex")),
    }
    Ok(y)
}

/// RMSNorm Backward: `(dy, x, weight, rstd) -> (dx, dweight)`.
pub fn rmsnorm_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    rstd: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &shape_to_i64_vec(&weight.meta()), weight.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_rmsnorm_bwd_f32(ctx.cpu_device().unwrap(), dy, x, weight, rstd, &mut dx, &mut dw)?
        }
        DeviceKind::CUDA => cuda::cuda_rmsnorm_bwd_f32(ctx, dy, x, weight, rstd, &mut dx, &mut dw)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for rmsnorm_bwd")),
    }
    Ok((dx, dw))
}

/// RoPE Backward: `(dy, theta, pos_offset) -> dx`.
pub fn rope_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    theta: f32,
    pos_offset: usize,
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&dy.meta()), dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_rope_bwd_f32(ctx.cpu_device().unwrap(), dy, theta, pos_offset, &mut dx)?,
        DeviceKind::CUDA => cuda::cuda_rope_bwd_f32(ctx, dy, theta, pos_offset, &mut dx)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for rope_bwd")),
    }
    Ok(dx)
}

/// Softmax Backward: `(dy, y) -> dx`.
pub fn softmax_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    y: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&y.meta()), y.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_softmax_bwd_f32(ctx.cpu_device().unwrap(), dy, y, &mut dx)?,
        DeviceKind::CUDA => cuda::cuda_softmax_bwd_f32(ctx, dy, y, &mut dx)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for softmax_bwd")),
    }
    Ok(dx)
}

/// SwiGLU Backward: `(dy, gate, up) -> (dgate, dup)`.
pub fn swiglu_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let mut dgate = DenseTensor::allocate(ctx, &shape_to_i64_vec(&gate.meta()), gate.dtype())?;
    let mut dup = DenseTensor::allocate(ctx, &shape_to_i64_vec(&up.meta()), up.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_swiglu_bwd_f32(ctx.cpu_device().unwrap(), dy, gate, up, &mut dgate, &mut dup)?
        }
        DeviceKind::CUDA => cuda::cuda_swiglu_bwd_f32(ctx, dy, gate, up, &mut dgate, &mut dup)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for swiglu_bwd")),
    }
    Ok((dgate, dup))
}

/// FlashAttention-2 GQA Causal SDPA Backward: `(dO, Q, K, V, O, LSE, is_causal) -> (dQ, dK, dV)`.
pub fn sdpa_bwd(
    ctx: &ComputeContext,
    do_t: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    lse: &DenseTensor,
    is_causal: bool,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let scale = 1.0f32 / (q.dims()[3] as f32).sqrt();
    let mut dq = DenseTensor::allocate(ctx, &shape_to_i64_vec(&q.meta()), q.dtype())?;
    let mut dk = DenseTensor::allocate(ctx, &shape_to_i64_vec(&k.meta()), k.dtype())?;
    let mut dv = DenseTensor::allocate(ctx, &shape_to_i64_vec(&v.meta()), v.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_flash_sdpa_bwd_f32(
            ctx.cpu_device().unwrap(),
            do_t,
            q,
            k,
            v,
            o,
            lse,
            is_causal,
            scale,
            &mut dq,
            &mut dk,
            &mut dv,
        )?,
        DeviceKind::CUDA => cuda::cuda_flash_sdpa_bwd_f32(
            ctx,
            do_t,
            q,
            k,
            v,
            o,
            lse,
            is_causal,
            scale,
            &mut dq,
            &mut dk,
            &mut dv,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for sdpa_bwd")),
    }
    Ok((dq, dk, dv))
}

/// Fused Cross-Entropy Forward + Backward: `(logits[N, V], targets[N]) -> (mean_loss, dlogits[N, V])`.
pub fn cross_entropy_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    if logits.rank() != 2 || targets.rank() != 1 || logits.dims()[0] != targets.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "cross_entropy expects logits[N, V] and targets[N]",
        ));
    }
    let mut dlogits = DenseTensor::allocate(ctx, &shape_to_i64_vec(&logits.meta()), logits.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_cross_entropy_fwd_bwd_f32(ctx.cpu_device().unwrap(), logits, targets, &mut dlogits)?
        }
        DeviceKind::CUDA => cuda::cuda_cross_entropy_fwd_bwd_f32(ctx, logits, targets, &mut dlogits)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for cross_entropy")),
    };
    Ok((loss, dlogits))
}

/// Fused Decoupled Weight-Decay AdamW Parameter Update (in-place on CPU or GPU).
#[allow(clippy::too_many_arguments)]
pub fn adamw_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_adamw_step_f32(
            ctx.cpu_device().unwrap(),
            param,
            grad,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
        ),
        DeviceKind::CUDA => cuda::cuda_adamw_step_f32(
            ctx,
            param,
            grad,
            m,
            v,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
        ),
        _ => Err(ComputeError::InvalidArgument("unsupported device for adamw_step")),
    }
}


/// Token Embedding lookup validated against `core::embedding_lookup` (`0x0D00`).
pub fn embedding(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let outs = infer_and_validate(
        ctx,
        synop_opschema::ops::ragged_embed::opcodes::EMBEDDING_LOOKUP,
        &[table.meta(), ids.meta()],
        &[],
    )?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), table.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_embedding_f32(ctx.cpu_device().unwrap(), table, ids, &mut y)?,
        DeviceKind::CUDA => cuda::cuda_embedding_f32(ctx, table, ids, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for embedding")),
    }
    Ok(y)
}

/// Embedding Backward scatter-add into `[vocab, d]` using async device-side `zero_f32` (zero H2D sync!).
pub fn embedding_bwd(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    ids: &DenseTensor,
    vocab: usize,
) -> ComputeResult<DenseTensor> {
    let d = dout.dims()[dout.rank() - 1];
    let mut dtable = DenseTensor::allocate(ctx, &[vocab as i64, d as i64], ScalarDType::F32)?;
    zero_f32(ctx, &mut dtable)?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_embedding_bwd_f32(ctx.cpu_device().unwrap(), dout, ids, &mut dtable)?
        }
        DeviceKind::CUDA => cuda::cuda_embedding_bwd_f32(ctx, dout, ids, &mut dtable)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for embedding_bwd")),
    }
    Ok(dtable)
}

/// In-place KV-Cache append: `cache[:, :, pos_offset..pos_offset+s_new, :] = new_kv`.
pub fn kv_cache_update(
    ctx: &ComputeContext,
    cache: &mut DenseTensor,
    new_kv: &DenseTensor,
    pos_offset: usize,
) -> ComputeResult<()> {
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_kv_cache_update_f32(ctx.cpu_device().unwrap(), cache, new_kv, pos_offset)
        }
        DeviceKind::CUDA => cuda::cuda_kv_cache_update_f32(ctx, cache, new_kv, pos_offset),
        _ => Err(ComputeError::InvalidArgument("unsupported device for kv_cache_update")),
    }
}

/// Extracts contiguous prefix `[B, H_kv, valid_len, D]` from `cache[B, H_kv, MaxSeq, D]`.
pub fn kv_cache_slice(
    ctx: &ComputeContext,
    cache: &DenseTensor,
    valid_len: usize,
) -> ComputeResult<DenseTensor> {
    let cd = cache.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[cd[0] as i64, cd[1] as i64, valid_len as i64, cd[3] as i64],
        cache.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_kv_cache_slice_f32(ctx.cpu_device().unwrap(), cache, valid_len, &mut out)?
        }
        DeviceKind::CUDA => cuda::cuda_kv_cache_slice_f32(ctx, cache, valid_len, &mut out)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for kv_cache_slice")),
    }
    Ok(out)
}

/// Async device-side zero fill (`dst = 0.0`) on CPU or CUDA GPU (zero H2D copy / stream sync).
pub fn zero_f32(ctx: &ComputeContext, dst: &mut DenseTensor) -> ComputeResult<()> {
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_zero_f32(ctx.cpu_device().unwrap(), dst),
        DeviceKind::CUDA => cuda::cuda_zero_f32(ctx, dst),
        _ => Err(ComputeError::InvalidArgument("unsupported device for zero_f32")),
    }
}

/// In-place scalar multiply (`dst *= scale`) on CPU or CUDA GPU.
pub fn scale_inplace_f32(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_scale_inplace_f32(ctx.cpu_device().unwrap(), dst, scale),
        DeviceKind::CUDA => cuda::cuda_scale_inplace_f32(ctx, dst, scale),
        _ => Err(ComputeError::InvalidArgument("unsupported device for scale_inplace_f32")),
    }
}

/// Device-resident sum-of-squares (`sum(x^2)`) returning FP64 scalar for `clip_grad_norm_`.
pub fn l2_norm_sq_f32(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<f64> {
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_l2_norm_sq_f32(ctx.cpu_device().unwrap(), x),
        DeviceKind::CUDA => cuda::cuda_l2_norm_sq_f32(ctx, x),
        _ => Err(ComputeError::InvalidArgument("unsupported device for l2_norm_sq_f32")),
    }
}

/// Weight-Only GGUF `Q4_0` Quantized Linear (`x[..., K] @ W_q4[N, K]^T -> y[..., N]`),
/// dispatching to AVX2+FMA multi-core CPU GEMV or fused CUDA warp-shuffle `Q4_0` kernel!
pub fn quantized_linear_q4_0(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &QuantizedTensorQ4_0,
) -> ComputeResult<DenseTensor> {
    let rank = x.rank();
    if rank < 2 {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_q4_0 expects 2D or 3D input",
        ));
    }
    let xd = x.dims();
    if xd[rank - 1] != w.in_features() {
        return Err(ComputeError::InvalidArgument(
            "quantized_linear_q4_0 in_features mismatch",
        ));
    }
    let mut out_dims: Vec<i64> = (0..rank).map(|i| xd[i] as i64).collect();
    out_dims[rank - 1] = w.out_features() as i64;
    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            cpu::cpu_quantized_linear_q4_0(ctx.cpu_device().unwrap(), x, w, &mut out)?
        }
        DeviceKind::CUDA => cuda::cuda_quantized_linear_q4_0(ctx, x, w, &mut out)?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for quantized_linear_q4_0",
            ))
        }
    }
    Ok(out)
}
