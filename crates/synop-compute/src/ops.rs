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
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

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
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::SDPA,
        &[q.meta(), k.meta(), v.meta()],
        &[("emit_lse", AttrValueSpec::Bool(true))],
    )?;
    let head_dim = q.dims()[3] as f32;
    let scale = 1.0f32 / head_dim.sqrt();
    let mut o = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), q.dtype())?;
    let mut lse = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => cpu::cpu_flash_sdpa_f32(
            ctx.cpu_device().unwrap(),
            q,
            k,
            v,
            is_causal,
            scale,
            &mut o,
            Some(&mut lse),
        )?,
        DeviceKind::CUDA => {
            cuda::cuda_flash_sdpa_f32(ctx, q, k, v, is_causal, scale, &mut o, Some(&mut lse))?
        }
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
