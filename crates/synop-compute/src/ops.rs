//! Pluggable Backend-Dispatched `synop-opschema`-validated L1 compute operators (`rmsnorm`, `rope`,
//! `softmax`, `swiglu`, `add`, `matmul`, `sdpa`, `adamw_step`, `embedding`, `cross_entropy`, etc.).
//! Zero hardcoded `DeviceKind::CUDA` branches — routed via [`crate::backend::BackendRegistry`]
//! with full 33-DType support on `matmul`/`add` and automatic Host-Bridge fallback for external OOT plugins.

use synop_dtype::{ScalarDType, StorageFormat};
use synop_opschema::ops::{eltwise, linalg, reduce};
use synop_opschema::{
    infer_core_op_meta, AttrValueSpec, ConcreteSymDimResolver, MetaInferenceContext, OpCode,
    TensorMetaSpec,
};

use crate::backend::{
    copy_back_inplace, resolve_dispatch_mode, shared_cpu_bridge_ctx, BackendRegistry,
    DomainDispatchMode,
};
use crate::kernels::tensor_core_cpu::BinaryBroadcastOp;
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
    let x = x.as_contiguous(ctx)?;
    let weight = weight.as_contiguous(ctx)?;
    let (x, weight) = (x.as_ref(), weight.as_ref());
    let outs = infer_and_validate(
        ctx,
        reduce::opcodes::RMS_NORM,
        &[x.meta(), weight.meta()],
        &[("emit_rstd", AttrValueSpec::Bool(true))],
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
            let mut rstd = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
            cpu::cpu_rmsnorm_f32(ctx.require_cpu_device()?, x, weight, eps, &mut y, Some(&mut rstd))?;
            Ok((y, rstd))
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
            let mut rstd = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
            cuda::cuda_rmsnorm_f32(ctx, x, weight, eps, &mut y, Some(&mut rstd))?;
            Ok((y, rstd))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (xh, wh) = (x.to_device(ctx, &cpu)?, weight.to_device(ctx, &cpu)?);
            let (yh, rh) = rmsnorm(&cpu, &xh, &wh, eps)?;
            Ok((yh.to_device(&cpu, ctx)?, rh.to_device(&cpu, ctx)?))
        }
    }
}

/// NeoX half-split Rotary Positional Embedding on `[B, H, S, D]`.
pub fn rope(
    ctx: &ComputeContext,
    x: &DenseTensor,
    theta: f32,
    pos_offset: usize,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("RoPE expects 4D [B, H, S, D]"));
    }
    let dims = shape_to_i64_vec(&x.meta());
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &dims, x.dtype())?;
            cpu::cpu_rope_f32(ctx.require_cpu_device()?, x, theta, pos_offset, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &dims, x.dtype())?;
            cuda::cuda_rope_f32(ctx, x, theta, pos_offset, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            rope(&cpu, &x.to_device(ctx, &cpu)?, theta, pos_offset)?.to_device(&cpu, ctx)
        }
    }
}

/// Numerically stable Softmax over the last dimension validated against `core::softmax` (`0x0106`).
pub fn softmax(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let outs = infer_and_validate(
        ctx,
        reduce::opcodes::SOFTMAX,
        &[x.meta()],
        &[("axis", AttrValueSpec::I64(-1))],
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
            cpu::cpu_softmax_f32(ctx.require_cpu_device()?, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
            cuda::cuda_softmax_f32(ctx, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            softmax(&cpu, &x.to_device(ctx, &cpu)?)?.to_device(&cpu, ctx)
        }
    }
}

/// Fused SwiGLU (`silu(gate) * up`) validated against `core::binary` (`0x0002`).
pub fn swiglu(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let gate = gate.as_contiguous(ctx)?;
    let up = up.as_contiguous(ctx)?;
    let (gate, up) = (gate.as_ref(), up.as_ref());
    let outs = infer_and_validate(ctx, eltwise::opcodes::BINARY, &[gate.meta(), up.meta()], &[])?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), gate.dtype())?;
            cpu::cpu_swiglu_f32(ctx.require_cpu_device()?, gate, up, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), gate.dtype())?;
            cuda::cuda_swiglu_f32(ctx, gate, up, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            swiglu(&cpu, &gate.to_device(ctx, &cpu)?, &up.to_device(ctx, &cpu)?)?.to_device(&cpu, ctx)
        }
    }
}

/// Elementwise Residual Add (`a + b`) supporting ALL 33 `ScalarDType`s & external OOT backends via [`BackendRegistry`].
pub fn add(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    if (!a.is_contiguous() || !b.is_contiguous())
        && a.rank() == b.rank()
        && a.dims()[..a.rank()] == b.dims()[..b.rank()]
        && a.dtype() == b.dtype()
    {
        return crate::tensor::strided_binary_op(ctx, a, b, 0);
    }
    if a.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        || b.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        || a.dims()[..a.rank()] != b.dims()[..b.rank()]
        || resolve_dispatch_mode(ctx)? == DomainDispatchMode::HostBridged
    {
        return BackendRegistry::global()
            .get(ctx.device_kind())?
            .binary_broadcast_typed(ctx, a, b, BinaryBroadcastOp::Add);
    }
    let outs = infer_and_validate(ctx, eltwise::opcodes::BINARY, &[a.meta(), b.meta()], &[])?;
    let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => cpu::cpu_add_f32(ctx.require_cpu_device()?, a, b, &mut y)?,
        DomainDispatchMode::NativeCuda => cuda::cuda_add_f32(ctx, a, b, &mut y)?,
        DomainDispatchMode::HostBridged => unreachable!(),
    }
    Ok(y)
}

/// Polymorphic Matrix Multiplication (`core::matmul` `0x0200`) across ALL 33 `ScalarDType`s & external OOT backends via [`BackendRegistry`].
pub fn matmul(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
) -> ComputeResult<DenseTensor> {
    if !b.is_contiguous() {
        if let Some(b_base) = b.as_contiguous_last2_transposed() {
            return matmul(ctx, a, &b_base, !transpose_b);
        }
        let bc = b.contiguous(ctx)?;
        return matmul(ctx, a, &bc, transpose_b);
    }
    if !a.is_contiguous() {
        let ac = a.contiguous(ctx)?;
        return matmul(ctx, &ac, b, transpose_b);
    }
    if a.rank() == 2 && b.rank() == 2 {
        return BackendRegistry::global()
            .get(ctx.device_kind())?
            .matmul_typed(ctx, a, b, transpose_b);
    }
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::MATMUL,
        &[a.meta(), b.meta()],
        &[("transpose_b", AttrValueSpec::Bool(transpose_b))],
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
            cpu::cpu_matmul_f32(ctx.require_cpu_device()?, a, b, transpose_b, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
            cuda::cuda_matmul_f32(ctx, a, b, transpose_b, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            matmul(&cpu, &a.to_device(ctx, &cpu)?, &b.to_device(ctx, &cpu)?, transpose_b)?
                .to_device(&cpu, ctx)
        }
    }
}

/// Fused 1-launch QKV split + head transpose: `qkv[B*S, 3*H*D]` -> `(Q, K, V)` each `[B, H, S, D]`.
pub fn qkv_split_transpose(
    ctx: &ComputeContext,
    qkv: &DenseTensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, qkv);
    let expected = b * s * 3 * h * d;
    if qkv.numel() != expected {
        return Err(ComputeError::InvalidArgument(
            "qkv_split_transpose numel mismatch with B*S*3*H*D",
        ));
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => cuda::cuda_qkv_split_transpose(ctx, qkv, b, s, h, d),
        _ => {
            let r = qkv.reshape(&[b as i64, s as i64, 3, h as i64, d as i64])?;
            let q = crate::permute_nd(
                ctx,
                &crate::slice_dim(ctx, &r, 2, 0, 1)?.reshape(&[b as i64, s as i64, h as i64, d as i64])?,
                &[0, 2, 1, 3],
            )?;
            let k = crate::permute_nd(
                ctx,
                &crate::slice_dim(ctx, &r, 2, 1, 2)?.reshape(&[b as i64, s as i64, h as i64, d as i64])?,
                &[0, 2, 1, 3],
            )?;
            let v = crate::permute_nd(
                ctx,
                &crate::slice_dim(ctx, &r, 2, 2, 3)?.reshape(&[b as i64, s as i64, h as i64, d as i64])?,
                &[0, 2, 1, 3],
            )?;
            Ok((q, k, v))
        }
    }
}

/// Zero-copy GQA Causal Flash SDPA validated against `core::sdpa` (`0x0203`).
pub fn sdpa(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    is_causal: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v);
    sdpa_cached(ctx, q, k, v, k.dims()[2], is_causal)
}

/// Zero-copy KV-Cache Strided Flash SDPA.
pub fn sdpa_cached(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    valid_kv_len: usize,
    is_causal: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_cache, v_cache);
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::SDPA,
        &[q.meta(), k_cache.meta(), v_cache.meta()],
        &[("emit_lse", AttrValueSpec::Bool(true))],
    )?;
    let head_dim = q.dims()[3] as f32;
    let scale = 1.0f32 / head_dim.sqrt();
    // Optional external FA3/FA4/cuDNN/CK/MPSGraph plugin hook (zero-cost when empty)
    let qd = q.dims();
    let kd = k_cache.dims();
    let query = crate::sdpa_plugin::SdpaDispatchQuery {
        device_kind: ctx.device_kind(),
        dtype: q.dtype(),
        batch: qd[0],
        heads_q: qd[1],
        heads_kv: kd[1],
        seq_q: qd[2],
        valid_kv_len,
        kv_stride: kd[2],
        head_dim: qd[3],
        is_causal,
    };
    if let Some(res) = crate::sdpa_plugin::SdpaPluginRegistry::global().try_forward(
        ctx,
        &query,
        q,
        k_cache,
        v_cache,
        valid_kv_len,
        is_causal,
        scale,
    )? {
        return Ok(res);
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let orig_dtype = q.dtype();
            if matches!(orig_dtype, ScalarDType::BF16 | ScalarDType::F16)
                && k_cache.dtype() == orig_dtype
                && v_cache.dtype() == orig_dtype
            {
                // Zero-full-tensor-cast streaming BF16/F16 CPU FlashAttention (saves 10 MB+ RSS!)
                if let (Ok(qb), Ok(kb), Ok(vb)) = (q.as_host_bytes(), k_cache.as_host_bytes(), v_cache.as_host_bytes()) {
                    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
                    let (h_kv, kv_stride) = (kd[1], kd[2]);
                    let gqa = h_q / h_kv;
                    let causal_off = valid_kv_len.saturating_sub(s_q);
                    let mut o = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), orig_dtype)?;
                    let mut lse = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
                    let ob = o.as_host_bytes_mut()?;
                    let is_bf16 = orig_dtype == ScalarDType::BF16;
                    let row_b = d * 2;
                    static F16_TO_F32_LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
                    let f16_lut: Option<&[f32; 65536]> = if !is_bf16 {
                        Some(F16_TO_F32_LUT.get_or_init(|| {
                            let mut tbl = Box::new([0.0f32; 65536]);
                            for u in 0u32..65536 {
                                tbl[u as usize] = synop_dtype::f16_bits_to_f32_fast(u as u16);
                            }
                            tbl
                        }))
                    } else {
                        None
                    };
                    #[inline(always)]
                    fn dec_bf16(b: &[u8], off: usize) -> f32 {
                        synop_dtype::bf16_bits_to_f32_fast(u16::from_ne_bytes([b[off], b[off + 1]]))
                    }
                    #[inline(always)]
                    fn dec_f16(b: &[u8], off: usize, lut: &[f32; 65536]) -> f32 {
                        let u = u16::from_ne_bytes([b[off], b[off + 1]]);
                        lut[u as usize]
                    }
                    #[inline]
                    fn enc_half(x: f32, is_bf16: bool) -> u16 {
                        if is_bf16 {
                            synop_dtype::f32_to_bf16_rne_fast(x)
                        } else {
                            synop_dtype::f32_to_f16_rne_fast(x)
                        }
                    }
                    // BQ=16, BK=64 L1-tiled AVX2+FMA BLIS GEMM FlashAttention-2 for BF16/F16:
                    // Zero full-tensor F32 cast (<= 44 KB per worker) + 16-wide AVX2+FMA GEMM!
                    let cpu_dev = ctx.require_cpu_device()?;
                    const BQ: usize = 16;
                    const BK: usize = 64;
                    let bh_total = b * h_q;
                    let q_blocks = s_q.div_ceil(BQ);
                    let total_tasks = bh_total * q_blocks;
                    let min_rows_per_worker = (total_tasks / 8).max(1) * BQ;
                    let _ = min_rows_per_worker;
                    // Parallelize over (bh, q_block) tiles using contiguous row chunks of size BQ*row_b (when s_q % BQ == 0)
                    // or per-head chunks otherwise so every task stays within a single (b, h_q) head.
                    let tile_rows = if s_q % BQ == 0 { BQ } else { s_q };
                    let min_chunks = ((bh_total * (s_q / tile_rows)) / 32).max(1);
                    crate::kernels::cpu_pool::cpu_parallel_rows_mut(ob, tile_rows * row_b, min_chunks, |blk0, out_c| {
                        let n_blks = out_c.len() / (tile_rows * row_b);
                        let mut q_blk = vec![0.0f32; BQ * d];
                        let mut k_t = vec![0.0f32; d * BK];
                        let mut v_tile = vec![0.0f32; BK * d];
                        let mut scores = vec![0.0f32; BQ * BK];
                        let mut o_blk = vec![0.0f32; BQ * d];
                        let mut row_m = [f32::NEG_INFINITY; BQ];
                        let mut row_l = [0.0f32; BQ];
                        for local_blk in 0..n_blks {
                            let g_blk = blk0 + local_blk;
                            let rg0 = g_blk * tile_rows;
                            let bh = rg0 / s_q;
                            let qi0 = rg0 - bh * s_q;
                            let bi = bh / h_q;
                            let hq = bh - bi * h_q;
                            let bh_kv = bi * h_kv + (hq / gqa);
                            let kv_base = bh_kv * kv_stride * row_b;
                            let mut sub_q = 0usize;
                            while sub_q < tile_rows {
                                let bq = (tile_rows - sub_q).min(BQ);
                                let q_start = qi0 + sub_q;
                                // Unpack Q[q_start..q_start+bq, d] -> q_blk
                                if let Some(lut) = f16_lut {
                                    for r in 0..bq {
                                        let q_off = (rg0 + sub_q + r) * row_b;
                                        for i in 0..d {
                                            q_blk[r * d + i] = dec_f16(qb, q_off + i * 2, lut);
                                        }
                                    }
                                } else {
                                    for r in 0..bq {
                                        let q_off = (rg0 + sub_q + r) * row_b;
                                        for i in 0..d {
                                            q_blk[r * d + i] = dec_bf16(qb, q_off + i * 2);
                                        }
                                    }
                                }
                                let k_end = if is_causal {
                                    (causal_off + q_start + bq).min(valid_kv_len)
                                } else {
                                    valid_kv_len
                                };
                                o_blk[..bq * d].fill(0.0);
                                for r in 0..bq {
                                    row_m[r] = f32::NEG_INFINITY;
                                    row_l[r] = 0.0;
                                }
                                let mut k0 = 0usize;
                                while k0 < k_end {
                                    let bk = (k_end - k0).min(BK);
                                    // Unpack K^T[d, bk] directly into L1-resident k_t
                                    if let Some(lut) = f16_lut {
                                        for j in 0..bk {
                                            let k_off = kv_base + (k0 + j) * row_b;
                                            for i in 0..d {
                                                k_t[i * bk + j] = dec_f16(kb, k_off + i * 2, lut);
                                            }
                                        }
                                    } else {
                                        for j in 0..bk {
                                            let k_off = kv_base + (k0 + j) * row_b;
                                            for i in 0..d {
                                                k_t[i * bk + j] = dec_bf16(kb, k_off + i * 2);
                                            }
                                        }
                                    }
                                    cpu_dev.gemm_f32(bq, bk, d, scale, &q_blk[..bq * d], &k_t[..d * bk], 0.0, &mut scores[..bq * bk]);
                                    for r in 0..bq {
                                        let rs = &mut scores[r * bk..(r + 1) * bk];
                                        let mut tmax = f32::NEG_INFINITY;
                                        if is_causal {
                                            let q_pos = causal_off + q_start + r;
                                            for (c, s_val) in rs.iter_mut().enumerate() {
                                                if k0 + c > q_pos {
                                                    *s_val = f32::NEG_INFINITY;
                                                } else if *s_val > tmax {
                                                    tmax = *s_val;
                                                }
                                            }
                                        } else {
                                            for &v in rs.iter() {
                                                if v > tmax { tmax = v; }
                                            }
                                        }
                                        let m_old = row_m[r];
                                        let m_new = m_old.max(tmax);
                                        let alpha = if m_old.is_finite() { (m_old - m_new).exp() } else { 0.0 };
                                        if alpha != 1.0 {
                                            for ov in &mut o_blk[r * d..(r + 1) * d] { *ov *= alpha; }
                                        }
                                        let mut p_sum = 0.0f32;
                                        for v in rs.iter_mut() {
                                            let p = if v.is_finite() { (*v - m_new).exp() } else { 0.0 };
                                            *v = p;
                                            p_sum += p;
                                        }
                                        row_l[r] = row_l[r] * alpha + p_sum;
                                        row_m[r] = m_new;
                                    }
                                    // Unpack V[bk, d] -> v_tile
                                    if let Some(lut) = f16_lut {
                                        for j in 0..bk {
                                            let v_off = kv_base + (k0 + j) * row_b;
                                            for i in 0..d {
                                                v_tile[j * d + i] = dec_f16(vb, v_off + i * 2, lut);
                                            }
                                        }
                                    } else {
                                        for j in 0..bk {
                                            let v_off = kv_base + (k0 + j) * row_b;
                                            for i in 0..d {
                                                v_tile[j * d + i] = dec_bf16(vb, v_off + i * 2);
                                            }
                                        }
                                    }
                                    cpu_dev.gemm_f32(bq, d, bk, 1.0, &scores[..bq * bk], &v_tile[..bk * d], 1.0, &mut o_blk[..bq * d]);
                                    k0 += bk;
                                }
                                for r in 0..bq {
                                    let inv_l = if row_l[r] > 0.0 { 1.0 / row_l[r] } else { 0.0 };
                                    let dst = &mut out_c[(local_blk * tile_rows + sub_q + r) * row_b
                                        ..(local_blk * tile_rows + sub_q + r + 1) * row_b];
                                    for i in 0..d {
                                        let enc = enc_half(o_blk[r * d + i] * inv_l, is_bf16);
                                        dst[i * 2..i * 2 + 2].copy_from_slice(&enc.to_ne_bytes());
                                    }
                                }
                                sub_q += bq;
                            }
                        }
                    });
                    let _ = &mut lse;
                    return Ok((o, lse));
                }
            }
            if orig_dtype != ScalarDType::F32 {
                let q32 = q.cast(ctx, ScalarDType::F32)?;
                let k32 = k_cache.cast(ctx, ScalarDType::F32)?;
                let v32 = v_cache.cast(ctx, ScalarDType::F32)?;
                let mut o32 = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), ScalarDType::F32)?;
                let mut lse = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
                cpu::cpu_flash_sdpa_f32_strided(
                    ctx.require_cpu_device()?,
                    &q32,
                    &k32,
                    &v32,
                    valid_kv_len,
                    is_causal,
                    scale,
                    &mut o32,
                    Some(&mut lse),
                )?;
                let o = o32.cast(ctx, orig_dtype)?;
                return Ok((o, lse));
            }
            let mut o = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), q.dtype())?;
            let mut lse = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
            cpu::cpu_flash_sdpa_f32_strided(
                ctx.require_cpu_device()?,
                q,
                k_cache,
                v_cache,
                valid_kv_len,
                is_causal,
                scale,
                &mut o,
                Some(&mut lse),
            )?;
            Ok((o, lse))
        }
        DomainDispatchMode::NativeCuda => {
            let mut o = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), q.dtype())?;
            let mut lse = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[1]), ScalarDType::F32)?;
            cuda::cuda_flash_sdpa_f32_strided(
                ctx,
                q,
                k_cache,
                v_cache,
                valid_kv_len,
                is_causal,
                scale,
                &mut o,
                Some(&mut lse),
            )?;
            Ok((o, lse))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (oh, lh) = sdpa_cached(
                &cpu,
                &q.to_device(ctx, &cpu)?,
                &k_cache.to_device(ctx, &cpu)?,
                &v_cache.to_device(ctx, &cpu)?,
                valid_kv_len,
                is_causal,
            )?;
            Ok((oh.to_device(&cpu, ctx)?, lh.to_device(&cpu, ctx)?))
        }
    }
}

/// 4D axis 1<->2 transpose (`[B, D1, D2, D3] -> [B, D2, D1, D3]`).
pub fn transpose_12(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let outs = infer_and_validate(
        ctx,
        synop_opschema::ops::view::opcodes::PERMUTE,
        &[x.meta()],
        &[("perm", AttrValueSpec::IntList(&[0, 2, 1, 3]))],
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
            cpu::cpu_transpose_12_f32(ctx.require_cpu_device()?, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), x.dtype())?;
            cuda::cuda_transpose_12_f32(ctx, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            transpose_12(&cpu, &x.to_device(ctx, &cpu)?)?.to_device(&cpu, ctx)
        }
    }
}

/// F32 -> BF16 cast via pluggable [`BackendRegistry`].
pub fn cast_f32_to_bf16(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), ScalarDType::BF16)?;
            cpu::cpu_cast_f32_to_bf16(ctx.require_cpu_device()?, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), ScalarDType::BF16)?;
            cuda::cuda_cast_f32_to_bf16(ctx, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => x.cast(ctx, ScalarDType::BF16),
    }
}

/// BF16 -> F32 cast via pluggable [`BackendRegistry`].
pub fn cast_bf16_to_f32(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), ScalarDType::F32)?;
            cpu::cpu_cast_bf16_to_f32(ctx.require_cpu_device()?, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), ScalarDType::F32)?;
            cuda::cuda_cast_bf16_to_f32(ctx, x, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => x.cast(ctx, ScalarDType::F32),
    }
}

/// General Matrix Multiplication supporting `(transpose_a, transpose_b)`, 2D/3D/4D batches, & `F32`/`BF16`.
pub fn matmul_ex(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> ComputeResult<DenseTensor> {
    if !b.is_contiguous() {
        if let Some(b_base) = b.as_contiguous_last2_transposed() {
            return matmul_ex(ctx, a, &b_base, transpose_a, !transpose_b);
        }
        let bc = b.contiguous(ctx)?;
        return matmul_ex(ctx, a, &bc, transpose_a, transpose_b);
    }
    if !a.is_contiguous() {
        if let Some(a_base) = a.as_contiguous_last2_transposed() {
            return matmul_ex(ctx, &a_base, b, !transpose_a, transpose_b);
        }
        let ac = a.contiguous(ctx)?;
        return matmul_ex(ctx, &ac, b, transpose_a, transpose_b);
    }
    if !transpose_a && a.rank() == 2 && b.rank() == 2 && resolve_dispatch_mode(ctx)? == DomainDispatchMode::HostBridged {
        return BackendRegistry::global()
            .get(ctx.device_kind())?
            .matmul_typed(ctx, a, b, transpose_b);
    }
    let outs = infer_and_validate(
        ctx,
        linalg::opcodes::MATMUL,
        &[a.meta(), b.meta()],
        &[
            ("transpose_a", AttrValueSpec::Bool(transpose_a)),
            ("transpose_b", AttrValueSpec::Bool(transpose_b)),
        ],
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
            cpu::cpu_matmul_general(ctx.require_cpu_device()?, a, b, transpose_a, transpose_b, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            if a.rank() == 2
                && b.rank() == 2
                && !transpose_a
                && matches!(a.dtype(), ScalarDType::F8E4M3FN | ScalarDType::F8E5M2)
                && matches!(b.dtype(), ScalarDType::F8E4M3FN | ScalarDType::F8E5M2)
            {
                let b_nk = if transpose_b {
                    b.contiguous(ctx)?
                } else {
                    b.transpose_view(0, 1)?.contiguous(ctx)?
                };
                return crate::kernels::dtype_cuda::cuda_fp8_tensorcore_gemm_raw(
                    ctx,
                    a,
                    &b_nk,
                    a.dtype(),
                    b.dtype(),
                    ScalarDType::BF16,
                    None,
                    None,
                    true,
                );
            }
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), a.dtype())?;
            cuda::cuda_matmul_general(ctx, a, b, transpose_a, transpose_b, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            matmul_ex(&cpu, &a.to_device(ctx, &cpu)?, &b.to_device(ctx, &cpu)?, transpose_a, transpose_b)?
                .to_device(&cpu, ctx)
        }
    }
}

/// RMSNorm Backward: `(dy, x, weight, rstd) -> (dx, dweight)`.
pub fn rmsnorm_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    rstd: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let weight = weight.as_contiguous(ctx)?;
    let rstd = rstd.as_contiguous(ctx)?;
    let (dy, x, weight, rstd) = (dy.as_ref(), x.as_ref(), weight.as_ref(), rstd.as_ref());
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), x.dtype())?;
            let mut dw = DenseTensor::allocate(ctx, &shape_to_i64_vec(&weight.meta()), weight.dtype())?;
            cpu::cpu_rmsnorm_bwd_f32(ctx.require_cpu_device()?, dy, x, weight, rstd, &mut dx, &mut dw)?;
            Ok((dx, dw))
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&x.meta()), x.dtype())?;
            let mut dw = DenseTensor::allocate(ctx, &shape_to_i64_vec(&weight.meta()), weight.dtype())?;
            cuda::cuda_rmsnorm_bwd_f32(ctx, dy, x, weight, rstd, &mut dx, &mut dw)?;
            Ok((dx, dw))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (dxh, dwh) = rmsnorm_bwd(
                &cpu,
                &dy.to_device(ctx, &cpu)?,
                &x.to_device(ctx, &cpu)?,
                &weight.to_device(ctx, &cpu)?,
                &rstd.to_device(ctx, &cpu)?,
            )?;
            Ok((dxh.to_device(&cpu, ctx)?, dwh.to_device(&cpu, ctx)?))
        }
    }
}

/// RoPE Backward: `(dy, theta, pos_offset) -> dx`.
pub fn rope_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    theta: f32,
    pos_offset: usize,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let dy = dy.as_ref();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&dy.meta()), dy.dtype())?;
            cpu::cpu_rope_bwd_f32(ctx.require_cpu_device()?, dy, theta, pos_offset, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&dy.meta()), dy.dtype())?;
            cuda::cuda_rope_bwd_f32(ctx, dy, theta, pos_offset, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            rope_bwd(&cpu, &dy.to_device(ctx, &cpu)?, theta, pos_offset)?.to_device(&cpu, ctx)
        }
    }
}

/// Softmax Backward: `(dy, y) -> dx`.
pub fn softmax_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    y: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let y = y.as_contiguous(ctx)?;
    let (dy, y) = (dy.as_ref(), y.as_ref());
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&y.meta()), y.dtype())?;
            cpu::cpu_softmax_bwd_f32(ctx.require_cpu_device()?, dy, y, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, &shape_to_i64_vec(&y.meta()), y.dtype())?;
            cuda::cuda_softmax_bwd_f32(ctx, dy, y, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            softmax_bwd(&cpu, &dy.to_device(ctx, &cpu)?, &y.to_device(ctx, &cpu)?)?.to_device(&cpu, ctx)
        }
    }
}

/// SwiGLU Backward: `(dy, gate, up) -> (dgate, dup)`.
pub fn swiglu_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let dy = dy.as_contiguous(ctx)?;
    let gate = gate.as_contiguous(ctx)?;
    let up = up.as_contiguous(ctx)?;
    let (dy, gate, up) = (dy.as_ref(), gate.as_ref(), up.as_ref());
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dgate = DenseTensor::allocate(ctx, &shape_to_i64_vec(&gate.meta()), gate.dtype())?;
            let mut dup = DenseTensor::allocate(ctx, &shape_to_i64_vec(&up.meta()), up.dtype())?;
            cpu::cpu_swiglu_bwd_f32(ctx.require_cpu_device()?, dy, gate, up, &mut dgate, &mut dup)?;
            Ok((dgate, dup))
        }
        DomainDispatchMode::NativeCuda => {
            let mut dgate = DenseTensor::allocate(ctx, &shape_to_i64_vec(&gate.meta()), gate.dtype())?;
            let mut dup = DenseTensor::allocate(ctx, &shape_to_i64_vec(&up.meta()), up.dtype())?;
            cuda::cuda_swiglu_bwd_f32(ctx, dy, gate, up, &mut dgate, &mut dup)?;
            Ok((dgate, dup))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (dgh, duh) = swiglu_bwd(
                &cpu,
                &dy.to_device(ctx, &cpu)?,
                &gate.to_device(ctx, &cpu)?,
                &up.to_device(ctx, &cpu)?,
            )?;
            Ok((dgh.to_device(&cpu, ctx)?, duh.to_device(&cpu, ctx)?))
        }
    }
}

/// FlashAttention-2 GQA Causal SDPA Backward: `(dO, Q, K, V, O, LSE, is_causal) -> (dQ, dK, dV)`.
/// Supports F32, BF16, and F16 inputs (promotes BF16/F16 to F32/TF32 BLAS backward and casts grads back).
#[allow(clippy::too_many_arguments)]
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
    ensure_contiguous!(ctx, do_t, q, k, v, o, lse);
    let io_dtype = q.dtype();
    let scale = 1.0f32 / (q.dims()[3] as f32).sqrt();
    // Native single-kernel FlashAttention-2 BF16 Warp-MMA Backward:
    // 0 B O(N^2) scratch, supports all d <= 256 (d % 8 == 0) + native GQA (h_q % h_kv == 0), SM >= 80
    if io_dtype == ScalarDType::BF16
        && matches!(resolve_dispatch_mode(ctx)?, DomainDispatchMode::NativeCuda)
        && k.dims()[1] > 0
        && q.dims()[1] % k.dims()[1] == 0
        && q.dims()[3] > 0
        && q.dims()[3] <= 256
        && q.dims()[3] % 8 == 0
        && ctx.device().capabilities().summary.compute_major >= 8
    {
        let mut dq = DenseTensor::allocate(ctx, &shape_to_i64_vec(&q.meta()), ScalarDType::BF16)?;
        let mut dk = DenseTensor::allocate(ctx, &shape_to_i64_vec(&k.meta()), ScalarDType::BF16)?;
        let mut dv = DenseTensor::allocate(ctx, &shape_to_i64_vec(&v.meta()), ScalarDType::BF16)?;
        cuda::cuda_flash_sdpa_bwd_bf16(
            ctx, do_t, q, k, v, o, lse, is_causal, scale, &mut dq, &mut dk, &mut dv,
        )?;
        return Ok((dq, dk, dv));
    }
    if io_dtype != ScalarDType::F32 {
        let do32 = do_t.cast(ctx, ScalarDType::F32)?;
        let q32 = q.cast(ctx, ScalarDType::F32)?;
        let k32 = k.cast(ctx, ScalarDType::F32)?;
        let v32 = v.cast(ctx, ScalarDType::F32)?;
        let o32 = o.cast(ctx, ScalarDType::F32)?;
        let lse32 = if lse.dtype() == ScalarDType::F32 {
            lse.clone()
        } else {
            lse.cast(ctx, ScalarDType::F32)?
        };
        let (dq32, dk32, dv32) = sdpa_bwd(ctx, &do32, &q32, &k32, &v32, &o32, &lse32, is_causal)?;
        return Ok((
            dq32.cast(ctx, io_dtype)?,
            dk32.cast(ctx, io_dtype)?,
            dv32.cast(ctx, io_dtype)?,
        ));
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dq = DenseTensor::allocate(ctx, &shape_to_i64_vec(&q.meta()), q.dtype())?;
            let mut dk = DenseTensor::allocate(ctx, &shape_to_i64_vec(&k.meta()), k.dtype())?;
            let mut dv = DenseTensor::allocate(ctx, &shape_to_i64_vec(&v.meta()), v.dtype())?;
            cpu::cpu_flash_sdpa_bwd_f32(
                ctx.require_cpu_device()?,
                do_t, q, k, v, o, lse, is_causal, scale, &mut dq, &mut dk, &mut dv,
            )?;
            Ok((dq, dk, dv))
        }
        DomainDispatchMode::NativeCuda => {
            let mut dq = DenseTensor::allocate(ctx, &shape_to_i64_vec(&q.meta()), q.dtype())?;
            let mut dk = DenseTensor::allocate(ctx, &shape_to_i64_vec(&k.meta()), k.dtype())?;
            let mut dv = DenseTensor::allocate(ctx, &shape_to_i64_vec(&v.meta()), v.dtype())?;
            cuda::cuda_flash_sdpa_bwd_f32(
                ctx, do_t, q, k, v, o, lse, is_causal, scale, &mut dq, &mut dk, &mut dv,
            )?;
            Ok((dq, dk, dv))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (dqh, dkh, dvh) = sdpa_bwd(
                &cpu,
                &do_t.to_device(ctx, &cpu)?,
                &q.to_device(ctx, &cpu)?,
                &k.to_device(ctx, &cpu)?,
                &v.to_device(ctx, &cpu)?,
                &o.to_device(ctx, &cpu)?,
                &lse.to_device(ctx, &cpu)?,
                is_causal,
            )?;
            Ok((dqh.to_device(&cpu, ctx)?, dkh.to_device(&cpu, ctx)?, dvh.to_device(&cpu, ctx)?))
        }
    }
}

/// Fused Cross-Entropy Forward + Backward: `(logits[N, V], targets[N]) -> (mean_loss, dlogits[N, V])`.
pub fn cross_entropy_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    ensure_contiguous!(ctx, logits, targets);
    if logits.rank() != 2 || targets.rank() != 1 || logits.dims()[0] != targets.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "cross_entropy expects logits[N, V] and targets[N]",
        ));
    }
    let (loss, dlogits) = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dlogits = DenseTensor::allocate(ctx, &shape_to_i64_vec(&logits.meta()), logits.dtype())?;
            let loss = cpu::cpu_cross_entropy_fwd_bwd_f32(ctx.require_cpu_device()?, logits, targets, &mut dlogits)?;
            (loss, dlogits)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dlogits = DenseTensor::allocate(ctx, &shape_to_i64_vec(&logits.meta()), logits.dtype())?;
            let loss = cuda::cuda_cross_entropy_fwd_bwd_f32(ctx, logits, targets, &mut dlogits)?;
            (loss, dlogits)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (loss, dlh) = cross_entropy_fwd_bwd(
                &cpu,
                &logits.to_device(ctx, &cpu)?,
                &targets.to_device(ctx, &cpu)?,
            )?;
            (loss, dlh.to_device(&cpu, ctx)?)
        }
    };
    ctx.assert_finite_f32_if_strict(loss, "cross_entropy_fwd_bwd")?;
    dlogits.assert_finite_if_strict(ctx, "cross_entropy_fwd_bwd")?;
    Ok((loss, dlogits))
}

/// Fused Decoupled Weight-Decay AdamW Parameter Update (in-place on CPU, GPU, or Host-Bridged OOT device).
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, m, v);
    grad.assert_finite_if_strict(ctx, "adamw_step")?;
    param.ensure_mutable(ctx)?;
    m.ensure_mutable(ctx)?;
    v.ensure_mutable(ctx)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => cpu::cpu_adamw_step_f32(
            ctx.require_cpu_device()?, param, grad, m, v, lr, beta1, beta2, eps, weight_decay, step,
        ),
        DomainDispatchMode::NativeCuda => cuda::cuda_adamw_step_f32(
            ctx, param, grad, m, v, lr, beta1, beta2, eps, weight_decay, step,
        ),
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let mut ph = param.to_device(ctx, &cpu)?;
            let gh = grad.to_device(ctx, &cpu)?;
            let mut mh = m.to_device(ctx, &cpu)?;
            let mut vh = v.to_device(ctx, &cpu)?;
            adamw_step(&cpu, &mut ph, &gh, &mut mh, &mut vh, lr, beta1, beta2, eps, weight_decay, step)?;
            copy_back_inplace(&cpu, &ph, ctx, param)?;
            copy_back_inplace(&cpu, &mh, ctx, m)?;
            copy_back_inplace(&cpu, &vh, ctx, v)?;
            Ok(())
        }
    }
}

/// Token Embedding lookup validated against `core::embedding_lookup` (`0x0D00`).
pub fn embedding(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, table, ids);
    let outs = infer_and_validate(
        ctx,
        synop_opschema::ops::ragged_embed::opcodes::EMBEDDING_LOOKUP,
        &[table.meta(), ids.meta()],
        &[],
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), table.dtype())?;
            cpu::cpu_embedding_f32(ctx.require_cpu_device()?, table, ids, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &shape_to_i64_vec(&outs[0]), table.dtype())?;
            cuda::cuda_embedding_f32(ctx, table, ids, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            embedding(&cpu, &table.to_device(ctx, &cpu)?, &ids.to_device(ctx, &cpu)?)?
                .to_device(&cpu, ctx)
        }
    }
}

/// Embedding Backward scatter-add into `[vocab, d]`.
pub fn embedding_bwd(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    ids: &DenseTensor,
    vocab: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dout, ids);
    let d = dout.dims()[dout.rank() - 1];
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dtable = DenseTensor::allocate(ctx, &[vocab as i64, d as i64], ScalarDType::F32)?;
            zero_f32(ctx, &mut dtable)?;
            cpu::cpu_embedding_bwd_f32(ctx.require_cpu_device()?, dout, ids, &mut dtable)?;
            Ok(dtable)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dtable = DenseTensor::allocate(ctx, &[vocab as i64, d as i64], ScalarDType::F32)?;
            zero_f32(ctx, &mut dtable)?;
            cuda::cuda_embedding_bwd_f32(ctx, dout, ids, &mut dtable)?;
            Ok(dtable)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            embedding_bwd(&cpu, &dout.to_device(ctx, &cpu)?, &ids.to_device(ctx, &cpu)?, vocab)?
                .to_device(&cpu, ctx)
        }
    }
}

/// In-place KV-Cache append.
pub fn kv_cache_update(
    ctx: &ComputeContext,
    cache: &mut DenseTensor,
    new_kv: &DenseTensor,
    pos_offset: usize,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, new_kv);
    ensure_contiguous_mut!(cache);
    cache.ensure_mutable(ctx)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            cpu::cpu_kv_cache_update_f32(ctx.require_cpu_device()?, cache, new_kv, pos_offset)
        }
        DomainDispatchMode::NativeCuda => cuda::cuda_kv_cache_update_f32(ctx, cache, new_kv, pos_offset),
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let mut ch = cache.to_device(ctx, &cpu)?;
            kv_cache_update(&cpu, &mut ch, &new_kv.to_device(ctx, &cpu)?, pos_offset)?;
            copy_back_inplace(&cpu, &ch, ctx, cache)
        }
    }
}

/// Extracts contiguous prefix `[B, H_kv, valid_len, D]` from `cache[B, H_kv, MaxSeq, D]`.
pub fn kv_cache_slice(
    ctx: &ComputeContext,
    cache: &DenseTensor,
    valid_len: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, cache);
    let cd = cache.dims();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[cd[0] as i64, cd[1] as i64, valid_len as i64, cd[3] as i64],
                cache.dtype(),
            )?;
            cpu::cpu_kv_cache_slice_f32(ctx.require_cpu_device()?, cache, valid_len, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[cd[0] as i64, cd[1] as i64, valid_len as i64, cd[3] as i64],
                cache.dtype(),
            )?;
            cuda::cuda_kv_cache_slice_f32(ctx, cache, valid_len, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            kv_cache_slice(&cpu, &cache.to_device(ctx, &cpu)?, valid_len)?.to_device(&cpu, ctx)
        }
    }
}

/// Crate-internal dtype-agnostic zero fill (`dst = 0`); exposed publicly only via `TensorMutAssign::zero_assign`.
pub(crate) fn zero_inplace(ctx: &ComputeContext, dst: &mut DenseTensor) -> ComputeResult<()> {
    dst.ensure_mutable(ctx)?;
    if dst.dtype() == ScalarDType::F32 {
        return match resolve_dispatch_mode(ctx)? {
            DomainDispatchMode::NativeCpu => cpu::cpu_zero_f32(ctx.require_cpu_device()?, dst),
            DomainDispatchMode::NativeCuda => cuda::cuda_zero_f32(ctx, dst),
            DomainDispatchMode::HostBridged => {
                let cpu = shared_cpu_bridge_ctx()?;
                let mut dh = dst.to_device(ctx, &cpu)?;
                zero_inplace(&cpu, &mut dh)?;
                copy_back_inplace(&cpu, &dh, ctx, dst)
            }
        };
    }
    let dims: Vec<i64> = dst.dims()[..dst.rank()].iter().map(|&d| d as i64).collect();
    let zeros = DenseTensor::zeros(ctx, &dims, dst.dtype())?;
    copy_back_inplace(ctx, &zeros, ctx, dst)
}

/// Async device-side zero fill (`dst = 0.0`), detaching via CoW if storage is shared.
pub fn zero_f32(ctx: &ComputeContext, dst: &mut DenseTensor) -> ComputeResult<()> {
    ensure_contiguous_mut!(dst);
    zero_inplace(ctx, dst)
}

/// Crate-internal dtype-agnostic scalar multiply (`dst *= scale`); exposed publicly via `TensorMutAssign::mul_scalar_assign`.
pub(crate) fn scale_inplace(ctx: &ComputeContext, dst: &mut DenseTensor, scale: f64) -> ComputeResult<()> {
    dst.ensure_mutable(ctx)?;
    match dst.dtype() {
        ScalarDType::F32 => {
            let s = scale as f32;
            match resolve_dispatch_mode(ctx)? {
                DomainDispatchMode::NativeCpu => {
                    cpu::cpu_scale_inplace_f32(ctx.require_cpu_device()?, dst, s)
                }
                DomainDispatchMode::NativeCuda => cuda::cuda_scale_inplace_f32(ctx, dst, s),
                DomainDispatchMode::HostBridged => {
                    let cpu = shared_cpu_bridge_ctx()?;
                    let mut dh = dst.to_device(ctx, &cpu)?;
                    scale_inplace(&cpu, &mut dh, scale)?;
                    copy_back_inplace(&cpu, &dh, ctx, dst)
                }
            }
        }
        ScalarDType::F64 => {
            let mut vals = dst.to_vec::<f64>(ctx)?;
            for v in &mut vals {
                *v *= scale;
            }
            let dims: Vec<i64> = dst.dims()[..dst.rank()].iter().map(|&d| d as i64).collect();
            let updated = DenseTensor::from_slice(ctx, &dims, &vals)?;
            copy_back_inplace(ctx, &updated, ctx, dst)
        }
        other => {
            let mut f32_t = dst.cast(ctx, ScalarDType::F32)?;
            scale_inplace(ctx, &mut f32_t, scale)?;
            let back = f32_t.cast(ctx, other)?;
            copy_back_inplace(ctx, &back, ctx, dst)
        }
    }
}

/// In-place scalar multiply (`dst *= scale`), detaching via CoW if storage is shared.
pub fn scale_inplace_f32(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    ensure_contiguous_mut!(dst);
    scale_inplace(ctx, dst, scale as f64)
}

/// Hardware-fused GEMM epilogue activation mode (`D = epilogue(A @ op(B) + bias)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatmulEpilogue {
    None,
    Relu,
    Gelu,
}

/// Fused Linear + Bias + Activation in a single hardware BLAS epilogue kernel (`F32`/`BF16`/`F16`)
/// when the active device registers a [`synop_hal::BlasEpilogueService`] (e.g., cuBLASLt /
/// rocBLASLt / MPSGraph), with portable device-agnostic fallback on all other targets.
pub fn matmul_epilogue(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    bias: Option<&DenseTensor>,
    epilogue: MatmulEpilogue,
) -> ComputeResult<DenseTensor> {
    let a = a.as_contiguous(ctx)?;
    let b = b.as_contiguous(ctx)?;
    let bias_owned = match bias {
        Some(bv) => Some(bv.as_contiguous(ctx)?),
        None => None,
    };
    let (a, b) = (a.as_ref(), b.as_ref());
    let bias = bias_owned.as_deref();
    let dt = a.dtype();
    let is_hw_epi_dtype = matches!(dt, ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16);
    if b.rank() == 2 && a.rank() >= 2 && is_hw_epi_dtype && b.dtype() == dt {
        if let Some(blas) = ctx.blas_epilogue_service() {
            let k = a.dims()[a.rank() - 1];
            let (bk, n) = if transpose_b {
                (b.dims()[1], b.dims()[0])
            } else {
                (b.dims()[0], b.dims()[1])
            };
            if k != bk {
                return Err(ComputeError::InvalidArgument("matmul_epilogue: K mismatch"));
            }
            if let Some(bv) = bias {
                if bv.numel() != n || bv.dtype() != dt {
                    return Err(ComputeError::InvalidArgument(
                        "matmul_epilogue: bias must match input dtype with numel == N",
                    ));
                }
            }
            let m_total = a.numel() / k;
            let mut out_dims: Vec<i64> = (0..a.rank() - 1).map(|i| a.dims()[i] as i64).collect();
            out_dims.push(n as i64);
            let out = DenseTensor::allocate(ctx, &out_dims, dt)?;
            let hw_epi = match (epilogue, bias.is_some()) {
                (MatmulEpilogue::None, false) => synop_hal::GemmEpilogue::Default,
                (MatmulEpilogue::None, true) => synop_hal::GemmEpilogue::Bias,
                (MatmulEpilogue::Relu, false) => synop_hal::GemmEpilogue::Relu,
                (MatmulEpilogue::Relu, true) => synop_hal::GemmEpilogue::ReluBias,
                (MatmulEpilogue::Gelu, false) => synop_hal::GemmEpilogue::Gelu,
                (MatmulEpilogue::Gelu, true) => synop_hal::GemmEpilogue::GeluBias,
            };
            blas.gemm_row_major_epilogue(
                ctx.stream().as_ref(),
                m_total,
                n,
                k,
                a.dtype(),
                b.dtype(),
                out.dtype(),
                false,
                transpose_b,
                ctx.exec_ctx().allow_tf32(),
                1.0,
                a.buffer(),
                b.buffer(),
                0.0,
                out.buffer(),
                hw_epi,
                bias.map(|t| t.buffer()),
            )?;
            return Ok(out);
        }
    }
    // Portable fallback for CPU or backends without BlasEpilogueService (supports F32 and BF16).
    if dt == ScalarDType::BF16 && b.dtype() == ScalarDType::BF16 {
        let a_f32 = crate::cast_bf16_to_f32(ctx, a)?;
        let b_f32 = crate::cast_bf16_to_f32(ctx, b)?;
        let bias_f32 = match bias {
            Some(bv) => Some(crate::cast_bf16_to_f32(ctx, bv)?),
            None => None,
        };
        let y_f32 = matmul_epilogue(ctx, &a_f32, &b_f32, transpose_b, bias_f32.as_ref(), epilogue)?;
        return crate::cast_f32_to_bf16(ctx, &y_f32);
    }
    let mut y = matmul(ctx, a, b, transpose_b)?;
    if let Some(bv) = bias {
        let axis = y.rank() - 1;
        y = crate::add_bias(ctx, &y, bv, axis)?;
    }
    match epilogue {
        MatmulEpilogue::None => Ok(y),
        MatmulEpilogue::Relu => crate::activation(ctx, &y, crate::ActivationOp::Relu),
        MatmulEpilogue::Gelu => crate::activation(ctx, &y, crate::ActivationOp::Gelu),
    }
}

/// Functional single-pass out-of-place scaling (`out = x * scale`) with zero redundant D2D CoW copies.
pub fn scale_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    if x.dtype() == ScalarDType::F32 {
        match resolve_dispatch_mode(ctx)? {
            DomainDispatchMode::NativeCpu => {
                let src = x.as_host_f32()?;
                let dims: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
                let mut out = DenseTensor::allocate(ctx, &dims, ScalarDType::F32)?;
                let dst = out.as_host_f32_mut()?;
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s * scale;
                }
                return Ok(out);
            }
            DomainDispatchMode::NativeCuda => {
                let dims: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
                let mut out = DenseTensor::allocate(ctx, &dims, ScalarDType::F32)?;
                cuda::cuda_scale_f32(ctx, x, scale, &mut out)?;
                return Ok(out);
            }
            DomainDispatchMode::HostBridged => {}
        }
    }
    let mut out = x.clone();
    scale_inplace(ctx, &mut out, scale as f64)?;
    Ok(out)
}

/// Fused out-of-place AXPY (`out = y + alpha * x`) for F32 tensors on CPU and CUDA.
pub fn axpy_f32(
    ctx: &ComputeContext,
    y: &DenseTensor,
    x: &DenseTensor,
    alpha: f32,
) -> ComputeResult<DenseTensor> {
    let y = y.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let (y, x) = (y.as_ref(), x.as_ref());
    if y.numel() != x.numel() {
        return Err(ComputeError::InvalidArgument("axpy_f32: numel mismatch"));
    }
    if y.dtype() == ScalarDType::F32 && x.dtype() == ScalarDType::F32 {
        let dims: Vec<i64> = (0..y.rank()).map(|i| y.dims()[i] as i64).collect();
        match resolve_dispatch_mode(ctx)? {
            DomainDispatchMode::NativeCpu => {
                let ys = y.as_host_f32()?;
                let xs = x.as_host_f32()?;
                let mut out = DenseTensor::allocate(ctx, &dims, ScalarDType::F32)?;
                let dst = out.as_host_f32_mut()?;
                for ((d, &yv), &xv) in dst.iter_mut().zip(ys.iter()).zip(xs.iter()) {
                    *d = alpha.mul_add(xv, yv);
                }
                return Ok(out);
            }
            DomainDispatchMode::NativeCuda => {
                let mut out = DenseTensor::allocate(ctx, &dims, ScalarDType::F32)?;
                cuda::cuda_axpy_out_f32(ctx, y, x, alpha, &mut out)?;
                return Ok(out);
            }
            DomainDispatchMode::HostBridged => {}
        }
    }
    let scaled = scale_f32(ctx, x, alpha)?;
    add(ctx, y, &scaled)
}

/// Fused in-place RK4 step update (`y += sixth_h * (k1 + 2*(k2 + k3) + k4)`).
pub fn rk4_combine_inplace_f32(
    ctx: &ComputeContext,
    y: &mut DenseTensor,
    k1: &DenseTensor,
    k2: &DenseTensor,
    k3: &DenseTensor,
    k4: &DenseTensor,
    sixth_h: f32,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, k1, k2, k3, k4);
    ensure_contiguous_mut!(y);
    y.ensure_mutable(ctx)?;
    if y.dtype() == ScalarDType::F32
        && k1.dtype() == ScalarDType::F32
        && k2.dtype() == ScalarDType::F32
        && k3.dtype() == ScalarDType::F32
        && k4.dtype() == ScalarDType::F32
    {
        match resolve_dispatch_mode(ctx)? {
            DomainDispatchMode::NativeCpu => {
                let n = y.numel();
                if k1.numel() != n || k2.numel() != n || k3.numel() != n || k4.numel() != n {
                    return Err(ComputeError::InvalidArgument(
                        "rk4_combine_inplace_f32: numel mismatch",
                    ));
                }
                let s1 = k1.as_host_f32()?;
                let s2 = k2.as_host_f32()?;
                let s3 = k3.as_host_f32()?;
                let s4 = k4.as_host_f32()?;
                let dst = y.as_host_f32_mut()?;
                for i in 0..n {
                    dst[i] += sixth_h * (s1[i] + 2.0 * (s2[i] + s3[i]) + s4[i]);
                }
                return Ok(());
            }
            DomainDispatchMode::NativeCuda => {
                return cuda::cuda_rk4_combine_inplace_f32(ctx, y, k1, k2, k3, k4, sixth_h);
            }
            DomainDispatchMode::HostBridged => {}
        }
    }
    let k23 = add(ctx, k2, k3)?;
    let two_k23 = scale_f32(ctx, &k23, 2.0)?;
    let k14 = add(ctx, k1, k4)?;
    let sum_k = add(ctx, &k14, &two_k23)?;
    let dy = scale_f32(ctx, &sum_k, sixth_h)?;
    add_inplace(ctx, y, &dy)
}

/// Crate-internal dtype-agnostic addition (`dst += src`); exposed publicly only via `TensorMutAssign::add_assign`.
pub(crate) fn add_inplace(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<()> {
    if dst.numel() != src.numel() {
        return Err(ComputeError::InvalidArgument("add_inplace: numel mismatch"));
    }
    if dst.dtype() != src.dtype() {
        return Err(ComputeError::InvalidArgument("add_inplace: dtype mismatch"));
    }
    dst.ensure_mutable(ctx)?;
    match dst.dtype() {
        ScalarDType::F32 => match resolve_dispatch_mode(ctx)? {
            DomainDispatchMode::NativeCpu => {
                cpu::cpu_add_inplace_f32(ctx.require_cpu_device()?, dst, src)
            }
            DomainDispatchMode::NativeCuda => cuda::cuda_add_inplace_f32(ctx, dst, src),
            DomainDispatchMode::HostBridged => {
                let cpu = shared_cpu_bridge_ctx()?;
                let mut dh = dst.to_device(ctx, &cpu)?;
                let sh = src.to_device(ctx, &cpu)?;
                add_inplace(&cpu, &mut dh, &sh)?;
                copy_back_inplace(&cpu, &dh, ctx, dst)
            }
        },
        ScalarDType::F64 => {
            let mut dvals = dst.to_vec::<f64>(ctx)?;
            let svals = src.to_vec::<f64>(ctx)?;
            for (d, s) in dvals.iter_mut().zip(svals.iter()) {
                *d += *s;
            }
            let dims: Vec<i64> = dst.dims()[..dst.rank()].iter().map(|&d| d as i64).collect();
            let updated = DenseTensor::from_slice(ctx, &dims, &dvals)?;
            copy_back_inplace(ctx, &updated, ctx, dst)
        }
        other => {
            let mut df32 = dst.cast(ctx, ScalarDType::F32)?;
            let sf32 = src.cast(ctx, ScalarDType::F32)?;
            add_inplace(ctx, &mut df32, &sf32)?;
            let back = df32.cast(ctx, other)?;
            copy_back_inplace(ctx, &back, ctx, dst)
        }
    }
}

/// Dtype-agnostic sum-of-squares (`sum(x^2)`) returning FP64 scalar across `F32`, `F64`, `BF16`,
/// `F16`, and other floating-point dtypes.
pub fn l2_norm_sq(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<f64> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    match x.dtype() {
        ScalarDType::F32 => match resolve_dispatch_mode(ctx)? {
            DomainDispatchMode::NativeCpu => cpu::cpu_l2_norm_sq_f32(ctx.require_cpu_device()?, x),
            DomainDispatchMode::NativeCuda => cuda::cuda_l2_norm_sq_f32(ctx, x),
            DomainDispatchMode::HostBridged => {
                let cpu = shared_cpu_bridge_ctx()?;
                l2_norm_sq(&cpu, &x.to_device(ctx, &cpu)?)
            }
        },
        ScalarDType::F64 => {
            let vals = x.to_vec::<f64>(ctx)?;
            Ok(vals.iter().map(|&v| v * v).sum())
        }
        _ => {
            let f32_t = x.cast(ctx, ScalarDType::F32)?;
            l2_norm_sq(ctx, &f32_t)
        }
    }
}

/// Device-resident sum-of-squares (`sum(x^2)`) returning FP64 scalar for `clip_grad_norm_`.
pub fn l2_norm_sq_f32(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<f64> {
    ensure_contiguous!(ctx, x);
    l2_norm_sq(ctx, x)
}

/// Crate-internal dtype-agnostic subtraction (`dst -= src`); exposed publicly only via `TensorMutAssign::sub_assign`.
pub(crate) fn sub_inplace(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<()> {
    if dst.numel() != src.numel() {
        return Err(ComputeError::InvalidArgument("sub_inplace: numel mismatch"));
    }
    if dst.dtype() != src.dtype() {
        return Err(ComputeError::InvalidArgument("sub_inplace: dtype mismatch"));
    }
    dst.ensure_mutable(ctx)?;
    match dst.dtype() {
        ScalarDType::F64 => {
            let mut dvals = dst.to_vec::<f64>(ctx)?;
            let svals = src.to_vec::<f64>(ctx)?;
            for (d, s) in dvals.iter_mut().zip(svals.iter()) {
                *d -= *s;
            }
            let dims: Vec<i64> = dst.dims()[..dst.rank()].iter().map(|&d| d as i64).collect();
            let updated = DenseTensor::from_slice(ctx, &dims, &dvals)?;
            copy_back_inplace(ctx, &updated, ctx, dst)
        }
        other => {
            let df32 = if other == ScalarDType::F32 {
                dst.clone()
            } else {
                dst.cast(ctx, ScalarDType::F32)?
            };
            let sf32 = if other == ScalarDType::F32 {
                src.clone()
            } else {
                src.cast(ctx, ScalarDType::F32)?
            };
            let res = crate::sub(ctx, &df32, &sf32)?;
            let back = if other == ScalarDType::F32 {
                res
            } else {
                res.cast(ctx, other)?
            };
            copy_back_inplace(ctx, &back, ctx, dst)
        }
    }
}

/// Crate-internal dtype-agnostic multiplication (`dst *= src`); exposed publicly only via `TensorMutAssign::mul_assign`.
pub(crate) fn mul_inplace(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<()> {
    if dst.numel() != src.numel() {
        return Err(ComputeError::InvalidArgument("mul_inplace: numel mismatch"));
    }
    if dst.dtype() != src.dtype() {
        return Err(ComputeError::InvalidArgument("mul_inplace: dtype mismatch"));
    }
    dst.ensure_mutable(ctx)?;
    match dst.dtype() {
        ScalarDType::F64 => {
            let mut dvals = dst.to_vec::<f64>(ctx)?;
            let svals = src.to_vec::<f64>(ctx)?;
            for (d, s) in dvals.iter_mut().zip(svals.iter()) {
                *d *= *s;
            }
            let dims: Vec<i64> = dst.dims()[..dst.rank()].iter().map(|&d| d as i64).collect();
            let updated = DenseTensor::from_slice(ctx, &dims, &dvals)?;
            copy_back_inplace(ctx, &updated, ctx, dst)
        }
        other => {
            let df32 = if other == ScalarDType::F32 {
                dst.clone()
            } else {
                dst.cast(ctx, ScalarDType::F32)?
            };
            let sf32 = if other == ScalarDType::F32 {
                src.clone()
            } else {
                src.cast(ctx, ScalarDType::F32)?
            };
            let res = crate::mul(ctx, &df32, &sf32)?;
            let back = if other == ScalarDType::F32 {
                res
            } else {
                res.cast(ctx, other)?
            };
            copy_back_inplace(ctx, &back, ctx, dst)
        }
    }
}

/// Crate-internal dtype-agnostic division (`dst /= src`); exposed publicly only via `TensorMutAssign::div_assign`.
pub(crate) fn div_inplace(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<()> {
    if dst.numel() != src.numel() {
        return Err(ComputeError::InvalidArgument("div_inplace: numel mismatch"));
    }
    if dst.dtype() != src.dtype() {
        return Err(ComputeError::InvalidArgument("div_inplace: dtype mismatch"));
    }
    dst.ensure_mutable(ctx)?;
    let dims: Vec<i64> = dst.dims()[..dst.rank()].iter().map(|&d| d as i64).collect();
    match dst.dtype() {
        ScalarDType::F64 => {
            let mut dvals = dst.to_vec::<f64>(ctx)?;
            let svals = src.to_vec::<f64>(ctx)?;
            for (d, &s) in dvals.iter_mut().zip(svals.iter()) {
                if !s.is_finite() || s == 0.0 {
                    return Err(ComputeError::InvalidArgument("div_inplace: zero or non-finite divisor"));
                }
                *d /= s;
            }
            let updated = DenseTensor::from_slice(ctx, &dims, &dvals)?;
            copy_back_inplace(ctx, &updated, ctx, dst)
        }
        other => {
            let mut dvals = if other == ScalarDType::F32 {
                dst.to_f32_vec(ctx)?
            } else {
                dst.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?
            };
            let svals = if other == ScalarDType::F32 {
                src.to_f32_vec(ctx)?
            } else {
                src.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?
            };
            for (d, &s) in dvals.iter_mut().zip(svals.iter()) {
                if !s.is_finite() || s == 0.0 {
                    return Err(ComputeError::InvalidArgument("div_inplace: zero or non-finite divisor"));
                }
                *d /= s;
            }
            let res_f32 = DenseTensor::from_f32_slice(ctx, &dims, &dvals)?;
            let back = if other == ScalarDType::F32 {
                res_f32
            } else {
                res_f32.cast(ctx, other)?
            };
            copy_back_inplace(ctx, &back, ctx, dst)
        }
    }
}

/// Crate-internal dtype-agnostic scalar division (`dst /= scalar`); exposed publicly only via `TensorMutAssign::div_scalar_assign`.
pub(crate) fn div_scalar_inplace(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    scalar: f64,
) -> ComputeResult<()> {
    if !scalar.is_finite() || scalar == 0.0 {
        return Err(ComputeError::InvalidArgument(
            "div_scalar_inplace: zero or non-finite divisor",
        ));
    }
    scale_inplace(ctx, dst, 1.0 / scalar)
}

/// 1:1 Rust↔Python scoped mutable assignment trait implemented ONLY for
/// `synop_dtype::Access<DenseTensor, synop_dtype::Mutable>`.
///
/// Outside `in_mut_scope(key, ...)`, `Access<DenseTensor, Immutable>` does NOT implement this
/// trait, enforcing at compile time that `add_assign` / `sub_assign` / `mul_assign` / `div_assign`
/// can only run inside an authorized mutable region.
pub trait TensorMutAssign {
    fn zero_assign(&mut self, ctx: &ComputeContext) -> ComputeResult<()>;
    fn add_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()>;
    fn sub_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()>;
    fn mul_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()>;
    fn mul_scalar_assign(&mut self, ctx: &ComputeContext, scalar: f64) -> ComputeResult<()>;
    fn div_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()>;
    fn div_scalar_assign(&mut self, ctx: &ComputeContext, scalar: f64) -> ComputeResult<()>;
}

impl TensorMutAssign for synop_dtype::Access<DenseTensor, synop_dtype::Mutable> {
    fn zero_assign(&mut self, ctx: &ComputeContext) -> ComputeResult<()> {
        zero_inplace(ctx, self.as_mut())
    }

    fn add_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()> {
        add_inplace(ctx, self.as_mut(), rhs)
    }

    fn sub_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()> {
        sub_inplace(ctx, self.as_mut(), rhs)
    }

    fn mul_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()> {
        mul_inplace(ctx, self.as_mut(), rhs)
    }

    fn mul_scalar_assign(&mut self, ctx: &ComputeContext, scalar: f64) -> ComputeResult<()> {
        scale_inplace(ctx, self.as_mut(), scalar)
    }

    fn div_assign(&mut self, ctx: &ComputeContext, rhs: &DenseTensor) -> ComputeResult<()> {
        div_inplace(ctx, self.as_mut(), rhs)
    }

    fn div_scalar_assign(&mut self, ctx: &ComputeContext, scalar: f64) -> ComputeResult<()> {
        div_scalar_inplace(ctx, self.as_mut(), scalar)
    }
}

/// Weight-Only GGUF `Q4_0` Quantized Linear (`x[..., K] @ W_q4[N, K]^T -> y[..., N]`).
pub fn quantized_linear_q4_0(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &QuantizedTensorQ4_0,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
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
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            cpu::cpu_quantized_linear_q4_0(ctx.require_cpu_device()?, x, w, &mut out)?
        }
        DomainDispatchMode::NativeCuda => cuda::cuda_quantized_linear_q4_0(ctx, x, w, &mut out)?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "for OOT devices use unified DenseTensor::quantize + quant_matmul",
            ));
        }
    }
    Ok(out)
}

/// Unified Next-Gen Gated Delta Sequence forward (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`,
/// `SolarDelta` / FlashSDA, `Muir`). Returns `(output [B,H,T,DV], final_state [B,H,DK,DV] F32)`.
#[allow(clippy::too_many_arguments)]
pub fn delta_seq_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta_erase: Option<&DenseTensor>,
    beta_write: Option<&DenseTensor>,
    readout: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
    mode: crate::kernels::seq_arch_cuda::DeltaSeqMode,
    group_size: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v, alpha);
    ensure_contiguous_opt!(ctx, beta_erase, beta_write, readout, init_state);
    let qd = q.dims();
    let vd = v.dims();
    if q.rank() != 4 || v.rank() != 4 {
        return Err(ComputeError::InvalidArgument("delta_seq_fwd expects 4D [B, H, T, D] tensors"));
    }
    let (b, h, t, dk, dv) = (qd[0], qd[1], qd[2], qd[3], vd[3]);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && dk <= 256
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64, dv as i64], q.dtype())?;
        let final_state = DenseTensor::allocate(ctx, &[b as i64, h as i64, dk as i64, dv as i64], ScalarDType::F32)?;
        crate::kernels::seq_arch_cuda::cuda_delta_seq_fwd(
            ctx,
            q,
            k,
            v,
            alpha,
            beta_erase,
            beta_write,
            readout,
            init_state,
            &out,
            &final_state,
            mode,
            group_size,
        )?;
        return Ok((out, final_state));
    }
    crate::kernels::seq_arch_cpu::cpu_delta_seq_fwd(
        ctx,
        q,
        k,
        v,
        alpha,
        beta_erase,
        beta_write,
        readout,
        init_state,
        mode,
        group_size,
    )
}

/// Mamba-2 Structured State-Space Duality (SSD) forward.
/// Returns `(output [B,H,T,P], final_state [B,H,N,P] F32)`.
#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssd_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_vec: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x, dt_in, a_vec, b_in, c_in);
    ensure_contiguous_opt!(ctx, d_vec, init_state);
    let xd = x.dims();
    let bd = b_in.dims();
    if x.rank() != 4 || b_in.rank() != 4 {
        return Err(ComputeError::InvalidArgument("mamba2_ssd_fwd expects 4D X and B/C"));
    }
    let (b, h, t, p, n) = (xd[0], xd[1], xd[2], xd[3], bd[3]);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && n <= 256
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64, p as i64], x.dtype())?;
        let final_state = DenseTensor::allocate(ctx, &[b as i64, h as i64, n as i64, p as i64], ScalarDType::F32)?;
        crate::kernels::seq_arch_cuda::cuda_mamba2_ssd_fwd(
            ctx,
            x,
            dt_in,
            a_vec,
            b_in,
            c_in,
            d_vec,
            init_state,
            &out,
            &final_state,
        )?;
        return Ok((out, final_state));
    }
    crate::kernels::seq_arch_cpu::cpu_mamba2_ssd_fwd(ctx, x, dt_in, a_vec, b_in, c_in, d_vec, init_state)
}

/// DeepSeek Multi-Head Latent Attention (MLA) Dense Absorbed forward.
/// Attends directly over compressed latent `c_kv [B, S_kv, D_c]` + decoupled RoPE `k_pe [B, S_kv, D_r]`.
#[allow(clippy::too_many_arguments)]
pub fn mla_dense_fwd(
    ctx: &ComputeContext,
    q_nope: &DenseTensor,
    q_pe: &DenseTensor,
    c_kv: &DenseTensor,
    k_pe: &DenseTensor,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q_nope, q_pe, c_kv, k_pe);
    let qnd = q_nope.dims();
    let qpd = q_pe.dims();
    if q_nope.rank() != 4 || q_pe.rank() != 4 {
        return Err(ComputeError::InvalidArgument("mla_dense_fwd expects 4D q_nope/q_pe"));
    }
    let d_c = qnd[3];
    let d_r = qpd[3];
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && d_c <= 512
        && d_r <= 128
        && matches!(q_nope.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::seq_arch_cuda::cuda_mla_dense_fwd(
            ctx, q_nope, q_pe, c_kv, k_pe, is_causal, scale,
        );
    }
    crate::kernels::seq_arch_cpu::cpu_mla_dense_fwd(ctx, q_nope, q_pe, c_kv, k_pe, is_causal, scale)
}

/// Canonical HiPPO / LMU state-space matrix generator (`"legs"` or `"legt"` / `"lmu"`).
pub fn hippo_matrix(ctx: &ComputeContext, n: usize, mode: &str, theta: f32) -> ComputeResult<(DenseTensor, DenseTensor)> {
    crate::kernels::ssm_flex_cpu::hippo_matrix(ctx, n, mode, theta)
}

/// Mamba-1 (S6) Selective Scan forward (`u [B,T,D]`, `dt [B,T,D]`, `A [D,N]`, `B [B,T,N]`, `C [B,T,N]`).
#[allow(clippy::too_many_arguments)]
pub fn mamba1_s6_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    dt_in: &DenseTensor,
    a_mat: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_skip: Option<&DenseTensor>,
    z_gate: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, u, dt_in, a_mat, b_in, c_in);
    ensure_contiguous_opt!(ctx, d_skip, z_gate);
    if u.rank() != 3 || a_mat.rank() != 2 {
        return Err(ComputeError::InvalidArgument("mamba1_s6_fwd expects u [B,T,D] and A [D,N]"));
    }
    let ud = u.dims();
    let ad = a_mat.dims();
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && ad[1] <= 64
        && matches!(u.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        let out = DenseTensor::allocate(ctx, &[ud[0] as i64, ud[1] as i64, ud[2] as i64], u.dtype())?;
        crate::kernels::ssm_flex_cuda::cuda_mamba1_s6_fwd(ctx, u, dt_in, a_mat, b_in, c_in, d_skip, z_gate, &out)?;
        return Ok(out);
    }
    crate::kernels::ssm_flex_cpu::cpu_mamba1_s6_fwd(ctx, u, dt_in, a_mat, b_in, c_in, d_skip, z_gate)
}

/// Mamba-3 (ICLR 2026: Exponential-Trapezoidal + Complex RoPE State + MIMO) forward.
#[allow(clippy::too_many_arguments)]
pub fn mamba3_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    theta: &DenseTensor,
    beta_trap: &DenseTensor,
    gamma_trap: &DenseTensor,
    d_vec: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x, dt_in, a_vec, b_in, c_in, theta, beta_trap, gamma_trap);
    ensure_contiguous_opt!(ctx, d_vec, init_state);
    if x.rank() != 5 || b_in.rank() != 5 {
        return Err(ComputeError::InvalidArgument("mamba3_fwd expects 5D X [B,H,T,P,R] and B/C [B,G,T,N,R]"));
    }
    let xd = x.dims();
    let bd = b_in.dims();
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && bd[3] <= 128
        && bd[3] % 2 == 0
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        let out = DenseTensor::allocate(
            ctx,
            &[xd[0] as i64, xd[1] as i64, xd[2] as i64, xd[3] as i64, xd[4] as i64],
            x.dtype(),
        )?;
        let st = DenseTensor::allocate(
            ctx,
            &[xd[0] as i64, xd[1] as i64, bd[3] as i64, xd[3] as i64],
            ScalarDType::F32,
        )?;
        crate::kernels::ssm_flex_cuda::cuda_mamba3_fwd(
            ctx, x, dt_in, a_vec, b_in, c_in, theta, beta_trap, gamma_trap, d_vec, init_state, &out, &st,
        )?;
        return Ok((out, st));
    }
    crate::kernels::ssm_flex_cpu::cpu_mamba3_fwd(
        ctx, x, dt_in, a_vec, b_in, c_in, theta, beta_trap, gamma_trap, d_vec, init_state,
    )
}

/// S4 Diagonal Complex SSM Global Convolution (`cuFFT O(T log T)` on CUDA, direct reference on CPU).
#[allow(clippy::too_many_arguments)]
pub fn s4_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    a_re: &DenseTensor,
    a_im: &DenseTensor,
    c_re: &DenseTensor,
    c_im: &DenseTensor,
    dt_vec: &DenseTensor,
    d_skip: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, u, a_re, a_im, c_re, c_im, dt_vec);
    ensure_contiguous_opt!(ctx, d_skip);
    if u.rank() != 3 || a_re.rank() != 2 {
        return Err(ComputeError::InvalidArgument("s4_fwd expects u [B,H,T] and A [H,N]"));
    }
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(u.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::ssm_flex_cuda::cuda_s4_fft_fwd(ctx, u, a_re, a_im, c_re, c_im, dt_vec, d_skip);
    }
    crate::kernels::ssm_flex_cpu::cpu_s4_fwd(ctx, u, a_re, a_im, c_re, c_im, dt_vec, d_skip)
}

/// LMU (Legendre Memory Unit) forward (`u [B,T,D]`, `A_bar [N,N]`, `B_bar [N]` -> `m [B,T,D,N]`).
pub fn lmu_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    a_bar: &DenseTensor,
    b_bar: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, u, a_bar, b_bar);
    if u.rank() != 3 || a_bar.rank() != 2 {
        return Err(ComputeError::InvalidArgument("lmu_fwd expects u [B,T,D] and A_bar [N,N]"));
    }
    let ud = u.dims();
    let ad = a_bar.dims();
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && ad[0] <= 128
        && u.dtype() == ScalarDType::F32
    {
        let out = DenseTensor::allocate(ctx, &[ud[0] as i64, ud[1] as i64, ud[2] as i64, ad[0] as i64], ScalarDType::F32)?;
        crate::kernels::ssm_flex_cuda::cuda_lmu_fwd(ctx, u, a_bar, b_bar, &out)?;
        return Ok(out);
    }
    crate::kernels::ssm_flex_cpu::cpu_lmu_fwd(ctx, u, a_bar, b_bar)
}

/// SynOP `FlexAttention`: Tensor Core attention with programmable `score_mod`
/// (`none`, `causal`, `sliding_window`, `alibi`, `softcap`, `causal_softcap`,
/// `sliding_window_softcap`, `document_mask`) + optional `block_mask`.
#[allow(clippy::too_many_arguments)]
pub fn flex_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    score_mod: crate::kernels::ssm_flex_cuda::FlexScoreMod,
    window_size: usize,
    scale: f32,
    softcap: f32,
    alibi_slopes: Option<&DenseTensor>,
    doc_ids: Option<&DenseTensor>,
    block_mask: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    ensure_contiguous_opt!(ctx, alibi_slopes, doc_ids, block_mask);
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(ComputeError::InvalidArgument("flex_attention_fwd expects 4D Q, K, V [B,H,S,D]"));
    }
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::ssm_flex_cuda::cuda_flex_attention_fwd(
            ctx, q, k, v, score_mod, window_size, scale, softcap, alibi_slopes, doc_ids, block_mask,
        );
    }
    crate::kernels::ssm_flex_cpu::cpu_flex_attention_fwd(
        ctx, q, k, v, score_mod, window_size, scale, softcap, alibi_slopes, doc_ids, block_mask,
    )
}

/// Gated Delta Product (GDP Linear-Attention: rank-n_h Householder product per token).
#[allow(clippy::too_many_arguments)]
pub fn gdp_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v, alpha, beta);
    ensure_contiguous_opt!(ctx, init_state);
    if q.rank() != 4 || k.rank() != 5 || v.rank() != 5 {
        return Err(ComputeError::InvalidArgument("gdp_fwd expects Q [B,H,T,DK] and K/V [B,H,T,NH,D]"));
    }
    let qd = q.dims();
    let vd = v.dims();
    let (b, h, t, dk, dv) = (qd[0], qd[1], qd[2], qd[3], vd[4]);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && dk <= 128
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64, dv as i64], q.dtype())?;
        let st = DenseTensor::allocate(ctx, &[b as i64, h as i64, dk as i64, dv as i64], ScalarDType::F32)?;
        crate::kernels::seq_arch_cuda::cuda_gdp_fwd(ctx, q, k, v, alpha, beta, init_state, &out, &st)?;
        return Ok((out, st));
    }
    crate::kernels::seq_arch_cpu::cpu_gdp_fwd(ctx, q, k, v, alpha, beta, init_state)
}

/// Fused MoE Top-K Router (Softmax or DeepSeek-V3 Sigmoid + optional aux-loss-free router bias).
pub fn moe_topk_router(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    k: usize,
    norm_weights: bool,
    use_sigmoid: bool,
    router_bias: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, logits);
    ensure_contiguous_opt!(ctx, router_bias);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(logits.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_moe_topk_router(
            ctx, logits, k, norm_weights, use_sigmoid, router_bias,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_moe_topk_router(
        ctx, logits, k, norm_weights, use_sigmoid, router_bias,
    )
}

/// Fused Grouped MoE SwiGLU FFN (`x [N,D]`, `w_gate/w_up [E,I,D]`, `w_down [E,D,I]`).
#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_ffn(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_gate: &DenseTensor,
    w_up: &DenseTensor,
    w_down: &DenseTensor,
    topk_weights: &DenseTensor,
    topk_ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, w_gate, w_up, w_down, topk_weights, topk_ids);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_moe_swiglu_ffn(
            ctx, x, w_gate, w_up, w_down, topk_weights, topk_ids,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_moe_swiglu_ffn(
        ctx, x, w_gate, w_up, w_down, topk_weights, topk_ids,
    )
}

/// DeepSeek Native Sparse Attention (NSA): 3-branch (Compressed + Selected Top-N + Sliding Window).
#[allow(clippy::too_many_arguments)]
pub fn nsa_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    k_cmp: &DenseTensor,
    v_cmp: &DenseTensor,
    branch_gates: &DenseTensor,
    block_size: usize,
    top_n: usize,
    window_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v, k_cmp, v_cmp, branch_gates);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_nsa_attention_fwd(
            ctx, q, k, v, k_cmp, v_cmp, branch_gates, block_size, top_n, window_size, scale,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_nsa_attention_fwd(
        ctx, q, k, v, k_cmp, v_cmp, branch_gates, block_size, top_n, window_size, scale,
    )
}

/// Dilated / Strided Sparse Attention (LongNet-style).
pub fn dilated_sparse_attn_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    dilation: usize,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_dilated_sparse_attn_fwd(
            ctx, q, k, v, dilation, is_causal, scale,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_dilated_sparse_attn_fwd(ctx, q, k, v, dilation, is_causal, scale)
}

/// DeepSeek-V4 HCA (Heavily Compressed Attention).
#[allow(clippy::too_many_arguments)]
pub fn hca_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    compress_ratio: usize,
    window_size: usize,
    local_gate: f32,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_hca_attention_fwd(
            ctx, q, k, v, compress_ratio, window_size, local_gate, scale,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_hca_csa_attention_fwd(
        ctx, q, k, v, compress_ratio, None, window_size, local_gate, scale,
    )
}

/// DeepSeek-V4 CSA (Compressed Sparse Attention).
#[allow(clippy::too_many_arguments)]
pub fn csa_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    compress_ratio: usize,
    top_k: usize,
    window_size: usize,
    local_gate: f32,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_csa_attention_fwd(
            ctx, q, k, v, compress_ratio, top_k, window_size, local_gate, scale,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_hca_csa_attention_fwd(
        ctx, q, k, v, compress_ratio, Some(top_k), window_size, local_gate, scale,
    )
}

/// Motif 3 GDLA (Grouped Differential Latent Attention).
#[allow(clippy::too_many_arguments)]
pub fn gdla_attention_fwd(
    ctx: &ComputeContext,
    q1: &DenseTensor,
    q2: &DenseTensor,
    c_kv: &DenseTensor,
    lambda_val: f32,
    out_gate: Option<&DenseTensor>,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q1, q2, c_kv);
    ensure_contiguous_opt!(ctx, out_gate);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q1.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_gdla_attention_fwd(
            ctx, q1, q2, c_kv, lambda_val, out_gate, is_causal, scale,
        );
    }
    crate::kernels::moe_sparse_cpu::cpu_gdla_attention_fwd(
        ctx, q1, q2, c_kv, lambda_val, out_gate, is_causal, scale,
    )
}

/// NVIDIA Nemotron-3 / Kimi K3 LatentMoE FFN (with optional Stable LatentMoE RMSNorm).
#[allow(clippy::too_many_arguments)]
pub fn latent_moe_ffn(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_lat_down: &DenseTensor,
    w_lat_up: &DenseTensor,
    w_gate: &DenseTensor,
    w_up: &DenseTensor,
    w_down: &DenseTensor,
    topk_weights: &DenseTensor,
    topk_ids: &DenseTensor,
    norm_weight: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, w_lat_down, w_lat_up, w_gate, w_up, w_down, topk_weights, topk_ids);
    ensure_contiguous_opt!(ctx, norm_weight);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_latent_moe_ffn(
            ctx, x, w_lat_down, w_lat_up, w_gate, w_up, w_down, topk_weights, topk_ids, norm_weight,
        );
    }
    let orig_dt = x.dtype();
    if orig_dt != ScalarDType::F32 {
        let x32 = x.cast(ctx, ScalarDType::F32)?;
        let wld = w_lat_down.cast(ctx, ScalarDType::F32)?;
        let wlu = w_lat_up.cast(ctx, ScalarDType::F32)?;
        let wg = w_gate.cast(ctx, ScalarDType::F32)?;
        let wu = w_up.cast(ctx, ScalarDType::F32)?;
        let wd = w_down.cast(ctx, ScalarDType::F32)?;
        let nw32 = match norm_weight {
            Some(nw) => Some(nw.cast(ctx, ScalarDType::F32)?),
            None => None,
        };
        let y32 = latent_moe_ffn(ctx, &x32, &wld, &wlu, &wg, &wu, &wd, topk_weights, topk_ids, nw32.as_ref())?;
        return y32.cast(ctx, orig_dt);
    }
    let z = matmul_ex(ctx, x, w_lat_down, false, true)?;
    let mut z_out = crate::kernels::moe_sparse_cpu::cpu_moe_swiglu_ffn(
        ctx, &z, w_gate, w_up, w_down, topk_weights, topk_ids,
    )?;
    if let Some(nw) = norm_weight {
        z_out = rmsnorm(ctx, &z_out, nw, 1e-5)?.0;
    }
    matmul_ex(ctx, &z_out, w_lat_up, false, true)
}

/// Switch Transformer Auxiliary Load-Balancing Loss (`alpha * E * sum_e f_e * P_e`).
pub fn moe_load_balance_loss(
    ctx: &ComputeContext,
    router_probs: &DenseTensor,
    topk_ids: &DenseTensor,
    num_experts: usize,
    alpha: f32,
) -> ComputeResult<(f32, DenseTensor)> {
    ensure_contiguous!(ctx, router_probs, topk_ids);
    crate::kernels::moe_sparse_cpu::moe_load_balance_loss(ctx, router_probs, topk_ids, num_experts, alpha)
}

/// DeepSeek-V3 Aux-Loss-Free Dynamic Router Bias Update (`bias[e] += gamma * sign(mean - count[e])`).
/// Returns `(updated_bias [E] F32, counts [E] I32)`.
pub fn moe_update_router_bias(
    ctx: &ComputeContext,
    router_bias: &DenseTensor,
    topk_ids: &DenseTensor,
    num_experts: usize,
    gamma: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, router_bias, topk_ids);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        let counts = crate::kernels::moe_sparse_cuda::cuda_moe_update_router_bias(
            ctx, router_bias, topk_ids, num_experts, gamma,
        )?;
        return Ok((router_bias.clone(), counts));
    }
    crate::kernels::moe_sparse_cpu::cpu_moe_update_router_bias(ctx, router_bias, topk_ids, num_experts, gamma)
}

/// DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections: Sinkhorn-Knopp Doubly Stochastic Stream Mixing).
pub fn mhc_sinkhorn_residual(
    ctx: &ComputeContext,
    streams: &DenseTensor,
    h_raw: &DenseTensor,
    sinkhorn_iters: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, streams, h_raw);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(streams.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::moe_sparse_cuda::cuda_mhc_sinkhorn_residual(ctx, streams, h_raw, sinkhorn_iters);
    }
    crate::kernels::moe_sparse_cpu::cpu_mhc_sinkhorn_residual(ctx, streams, h_raw, sinkhorn_iters)
}

/// DiT / Flux / SD3 AdaLN-Zero (`LayerNorm(x) * (1 + scale) + shift`, optional `residual + gate * y`).
#[allow(clippy::too_many_arguments)]
pub fn adaln_zero(
    ctx: &ComputeContext,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    residual: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, shift, scale);
    ensure_contiguous_opt!(ctx, gate, residual);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::vision_arch_cuda::cuda_adaln_zero(ctx, x, shift, scale, gate, residual, eps);
    }
    crate::kernels::vision_arch_cpu::cpu_adaln_zero(ctx, x, shift, scale, gate, residual, eps)
}

/// Qwen2.5-VL / Flux / Wan2.1 3D Axial Multi-Modal RoPE (`pos_t, pos_h, pos_w`).
pub fn mrope_3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, pos_t, pos_h, pos_w);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::vision_arch_cuda::cuda_mrope_3d(ctx, x, pos_t, pos_h, pos_w, theta_base);
    }
    crate::kernels::vision_arch_cpu::cpu_mrope_3d(ctx, x, pos_t, pos_h, pos_w, theta_base)
}

/// 2D Neighborhood Attention (NATTEN / Swin Local Window).
pub fn natten_2d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::vision_arch_cuda::cuda_natten_2d(ctx, q, k, v, kernel_size, scale);
    }
    crate::kernels::vision_arch_cpu::cpu_natten_2d(ctx, q, k, v, kernel_size, scale)
}

/// GPU STFT + Log-Mel Spectrogram via cuFFT + cuBLASLt.
pub fn stft_log_mel(
    ctx: &ComputeContext,
    wav: &DenseTensor,
    mel_fb: &DenseTensor,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, wav, mel_fb);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::audio_arch_cuda::cuda_stft_log_mel(ctx, wav, mel_fb, n_fft, hop_length, win_length);
    }
    crate::kernels::audio_arch_cpu::cpu_stft_log_mel(ctx, wav, mel_fb, n_fft, hop_length, win_length)
}

/// Residual Vector Quantization (RVQ — EnCodec / Mimi / DAC).
pub fn rvq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    codebooks: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x, codebooks);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::audio_arch_cuda::cuda_rvq_quantize(ctx, x, codebooks);
    }
    crate::kernels::audio_arch_cpu::cpu_rvq_quantize(ctx, x, codebooks)
}

/// Finite Scalar Quantization (FSQ — MagViT-2 / Cosmos).
pub fn fsq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    levels: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x, levels);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::audio_arch_cuda::cuda_fsq_quantize(ctx, x, levels);
    }
    crate::kernels::audio_arch_cpu::cpu_fsq_quantize(ctx, x, levels)
}

/// 3D/N-D PointCloud K-Nearest Neighbors (kNN — PointNet++ / PointTransformer).
pub fn knn_3d(
    ctx: &ComputeContext,
    query: &DenseTensor,
    support: &DenseTensor,
    k: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, query, support);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_knn_3d(ctx, query, support, k);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_knn_3d(ctx, query, support, k)
}

/// GNN Message-Passing Scatter-Add (`out[index[e], d] += src[e, d]`).
pub fn scatter_add(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &DenseTensor,
    dim_size: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, src, index);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_scatter_add(ctx, src, index, dim_size);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_scatter_add(ctx, src, index, dim_size)
}

/// 2D RoIAlign (Faster R-CNN / Mask R-CNN / SAM 2-3 Mask Decoder).
#[allow(clippy::too_many_arguments)]
pub fn roi_align_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    rois: &DenseTensor,
    output_h: usize,
    output_w: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, input, rois);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::vision_arch_cuda::cuda_roi_align_2d(ctx, input, rois, output_h, output_w, spatial_scale, sampling_ratio);
    }
    crate::kernels::vision_arch_cpu::cpu_roi_align_2d(ctx, input, rois, output_h, output_w, spatial_scale, sampling_ratio)
}

/// 2D Non-Maximum Suppression (NMS) returning kept box indices (`[K]`, I32).
pub fn nms_2d(
    ctx: &ComputeContext,
    boxes: &DenseTensor,
    scores: &DenseTensor,
    iou_threshold: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, boxes, scores);
    crate::kernels::vision_arch_cpu::nms_2d(ctx, boxes, scores, iou_threshold)
}

/// SAM 2 / SAM 3 Memory Bank Cross-Attention (`q_curr: [B,H,S_q,D]`, `k_mem/v_mem: [B,H_kv,S_mem,D]`).
pub fn sam_memory_attention(
    ctx: &ComputeContext,
    q_curr: &DenseTensor,
    k_mem: &DenseTensor,
    v_mem: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q_curr, k_mem, v_mem);
    Ok(sdpa_cached(ctx, q_curr, k_mem, v_mem, k_mem.dims()[2], false)?.0)
}

/// SAM 2 / SAM 3 Two-Way Transformer Cross-Attention (Prompt->Image and Image->Prompt).
pub fn sam_two_way_attention(
    ctx: &ComputeContext,
    queries: &DenseTensor,
    keys: &DenseTensor,
    vals: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, queries, keys, vals);
    let q_out = sdpa_cached(ctx, queries, keys, vals, keys.dims()[2], false)?.0;
    let k_out = sdpa_cached(ctx, keys, &q_out, &q_out, q_out.dims()[2], false)?.0;
    Ok((q_out, k_out))
}

/// DINOv2 / DINOv3 KoLeo Regularization Loss (nearest-neighbor uniform hypersphere spread).
pub fn dino_koleo_loss(ctx: &ComputeContext, x: &DenseTensor, eps: f32) -> ComputeResult<f32> {
    ensure_contiguous!(ctx, x);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::vision_arch_cuda::cuda_dino_koleo_loss(ctx, x, eps);
    }
    crate::kernels::vision_arch_cpu::cpu_dino_koleo_loss(ctx, x, eps)
}

/// DINOv2 / DINOv3 Sinkhorn-Knopp Balanced Prototype Assignment.
pub fn dino_sinkhorn_knopp(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    temp: f32,
    iters: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, logits);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::vision_arch_cuda::cuda_dino_sinkhorn_knopp(ctx, logits, temp, iters);
    }
    crate::kernels::vision_arch_cpu::cpu_dino_sinkhorn_knopp(ctx, logits, temp, iters)
}

/// Causal 3D Convolution (left temporal pad `kt - 1` + symmetric spatial pad) for Video VAEs.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    spatial_pad: [usize; 2],
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, weight);
    ensure_contiguous_opt!(ctx, bias);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::video_arch_cuda::cuda_causal_conv3d(ctx, x, weight, bias, stride, spatial_pad);
    }
    crate::kernels::video_arch_cpu::cpu_causal_conv3d(ctx, x, weight, bias, stride, spatial_pad)
}

/// 3D Video Patchify (`[N, C, T, H, W]` -> `[N, (T/pt)*(H/ph)*(W/pw), C*pt*ph*pw]`).
pub fn patchify_3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pt: usize,
    ph: usize,
    pw: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::video_arch_cuda::cuda_patchify_3d(ctx, x, pt, ph, pw);
    }
    crate::kernels::video_arch_cpu::cpu_patchify_3d(ctx, x, pt, ph, pw)
}

/// 3D Video Unpatchify (`[N, N_tok, C*pt*ph*pw]` -> `[N, C, T, H, W]`).
#[allow(clippy::too_many_arguments)]
pub fn unpatchify_3d(
    ctx: &ComputeContext,
    tokens: &DenseTensor,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, tokens);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(tokens.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::video_arch_cuda::cuda_unpatchify_3d(ctx, tokens, t, h, w, pt, ph, pw);
    }
    crate::kernels::video_arch_cpu::cpu_unpatchify_3d(ctx, tokens, t, h, w, pt, ph, pw)
}

/// 3D Video Sliding Tile Attention (STA — Sora / Wan2.1 / CogVideoX).
#[allow(clippy::too_many_arguments)]
pub fn video_sta_3d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::video_arch_cuda::cuda_video_sta_3d(ctx, q, k, v, wt, wh, ww, scale);
    }
    crate::kernels::video_arch_cpu::cpu_video_sta_3d(ctx, q, k, v, wt, wh, ww, scale)
}

/// Conformer Convolution Module (`PW1 -> GLU -> DWConv1d -> SiLU -> PW2`).
pub fn conformer_conv_module(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, pw1_w, dw_w, pw2_w);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::audio_arch_cuda::cuda_conformer_conv_module(ctx, x, pw1_w, dw_w, pw2_w);
    }
    crate::kernels::audio_arch_cpu::cpu_conformer_conv_module(ctx, x, pw1_w, dw_w, pw2_w)
}

/// GPU/CPU CTC Loss (log-domain forward DP, per-sample NLL `[B]`).
pub fn ctc_loss_gpu(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    input_lengths: &DenseTensor,
    target_lengths: &DenseTensor,
    blank: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, log_probs, targets, input_lengths, target_lengths);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::audio_arch_cuda::cuda_ctc_loss_gpu(ctx, log_probs, targets, input_lengths, target_lengths, blank);
    }
    crate::kernels::audio_arch_cpu::cpu_ctc_loss(ctx, log_probs, targets, input_lengths, target_lengths, blank)
}

/// 3D Farthest Point Sampling (FPS — PointNet++ / PointTransformer).
pub fn fps_3d(ctx: &ComputeContext, points: &DenseTensor, n_samples: usize) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, points);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_fps_3d(ctx, points, n_samples);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_fps_3d(ctx, points, n_samples)
}

/// 3D Ball-Query (`[B, N, 3]` vs `[B, M, 3]` -> neighbor indices `[B, N, max_k]`).
pub fn ball_query_3d(
    ctx: &ComputeContext,
    query: &DenseTensor,
    support: &DenseTensor,
    radius: f32,
    max_neighbors: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, query, support);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_ball_query_3d(ctx, query, support, radius, max_neighbors);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_ball_query_3d(ctx, query, support, radius, max_neighbors)
}

/// GNN Segment Softmax (`softmax` grouped by `index[e]` in `0..num_segments`).
pub fn gnn_segment_softmax(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &DenseTensor,
    num_segments: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, src, index);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_gnn_segment_softmax(ctx, src, index, num_segments);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_gnn_segment_softmax(ctx, src, index, num_segments)
}

/// 2D Fourier Neural Operator (FNO2D) Spectral Convolution via cuFFT 2D.
pub fn fno2d_spectral_conv(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, w_re, w_im);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_fno2d_spectral_conv(ctx, x, w_re, w_im);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_fno2d_spectral_conv(ctx, x, w_re, w_im)
}

// ============================================================================
// Extended Architecture Backward Ops (Vision / Video / Audio / GNN / FNO2D)
// ============================================================================

/// AdaLN-Zero Backward (`dx, dshift, dscale, dgate`).
#[allow(clippy::too_many_arguments)]
pub fn adaln_zero_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, Option<DenseTensor>)> {
    ensure_contiguous!(ctx, grad_out, x, shift, scale);
    ensure_contiguous_opt!(ctx, gate);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::vision_arch_cuda::cuda_adaln_zero_bwd(ctx, grad_out, x, shift, scale, gate, eps);
    }
    crate::kernels::vision_arch_cpu::cpu_adaln_zero_bwd(ctx, grad_out, x, shift, scale, gate, eps)
}

/// 3D Axial mRoPE Backward (inverse rotation).
pub fn mrope_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, grad_out, pos_t, pos_h, pos_w);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(grad_out.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::vision_arch_cuda::cuda_mrope_3d_bwd(ctx, grad_out, pos_t, pos_h, pos_w, theta_base);
    }
    crate::kernels::vision_arch_cpu::cpu_mrope_3d_bwd(ctx, grad_out, pos_t, pos_h, pos_w, theta_base)
}

/// RoIAlign 2D Backward (`grad_input [N, C, H, W]`).
#[allow(clippy::too_many_arguments)]
pub fn roi_align_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    rois: &DenseTensor,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, grad_out, rois);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::vision_arch_cuda::cuda_roi_align_2d_bwd(ctx, grad_out, rois, n, c, h, w, spatial_scale, sampling_ratio);
    }
    crate::kernels::vision_arch_cpu::cpu_roi_align_2d_bwd(ctx, grad_out, rois, n, c, h, w, spatial_scale, sampling_ratio)
}

/// Causal 3D Conv Backward (`dx, dw, db`).
#[allow(clippy::too_many_arguments)]
pub fn causal_conv3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    has_bias: bool,
    stride: [usize; 3],
    spatial_pad: [usize; 2],
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    ensure_contiguous!(ctx, grad_out, x, weight);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::video_arch_cuda::cuda_causal_conv3d_bwd(ctx, grad_out, x, weight, has_bias, stride, spatial_pad);
    }
    crate::kernels::video_arch_cpu::cpu_causal_conv3d_bwd(ctx, grad_out, x, weight, has_bias, stride, spatial_pad)
}

/// 3D Patchify Backward (exact adjoint = `unpatchify_3d`).
#[allow(clippy::too_many_arguments)]
pub fn patchify_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, grad_out);
    unpatchify_3d(ctx, grad_out, t, h, w, pt, ph, pw)
}

/// Conformer Conv Module Backward (`dx, d_pw1_w, d_dw_w, d_pw2_w`).
pub fn conformer_conv_module_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, grad_out, x, pw1_w, dw_w, pw2_w);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::audio_arch_cuda::cuda_conformer_conv_module_bwd(ctx, grad_out, x, pw1_w, dw_w, pw2_w);
    }
    crate::kernels::audio_arch_cpu::cpu_conformer_conv_module_bwd(ctx, grad_out, x, pw1_w, dw_w, pw2_w)
}

/// GPU/CPU CTC Loss Forward-Backward (`loss [B], d_log_probs [T, B, V]`).
pub fn ctc_loss_bwd(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    input_lengths: &DenseTensor,
    target_lengths: &DenseTensor,
    blank: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, log_probs, targets, input_lengths, target_lengths);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::audio_arch_cuda::cuda_ctc_loss_bwd(ctx, log_probs, targets, input_lengths, target_lengths, blank);
    }
    crate::kernels::audio_arch_cpu::cpu_ctc_loss_bwd(ctx, log_probs, targets, input_lengths, target_lengths, blank)
}

/// GNN Segment Softmax Backward (`d_src [E]`).
pub fn gnn_segment_softmax_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    softmax_out: &DenseTensor,
    index: &DenseTensor,
    num_segments: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, grad_out, softmax_out, index);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_gnn_segment_softmax_bwd(ctx, grad_out, softmax_out, index, num_segments);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_gnn_segment_softmax_bwd(ctx, grad_out, softmax_out, index, num_segments)
}

/// FNO2D Spectral Convolution Backward (`dx, dw_re, dw_im`).
pub fn fno2d_spectral_conv_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, grad_out, x, w_re, w_im);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        return crate::kernels::geo_graph_arch_cuda::cuda_fno2d_spectral_conv_bwd(ctx, grad_out, x, w_re, w_im);
    }
    crate::kernels::geo_graph_arch_cpu::cpu_fno2d_spectral_conv_bwd(ctx, grad_out, x, w_re, w_im)
}

/// GLA Backward (`dq, dk, dv, dg`).
pub fn gla_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    g: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, grad_out, q, k, v, g);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::seq_arch_cuda::cuda_gla_bwd(ctx, grad_out, q, k, v, g);
    }
    crate::kernels::seq_arch_cpu::cpu_gla_bwd(ctx, grad_out, q, k, v, g)
}

/// Gated DeltaNet Backward (`dq, dk, dv, dalpha, dbeta`).
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, grad_out, q, k, v, alpha, beta);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::seq_arch_cuda::cuda_gated_deltanet_bwd(ctx, grad_out, q, k, v, alpha, beta);
    }
    crate::kernels::seq_arch_cpu::cpu_gated_deltanet_bwd(ctx, grad_out, q, k, v, alpha, beta)
}

/// Mamba-2 SSD Backward (`dx, ddt, dA, dB, dC, dD`).
#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssd_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_vec: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor, Option<DenseTensor>)> {
    ensure_contiguous!(ctx, grad_out, x, dt_in, a_vec, b_in, c_in);
    ensure_contiguous_opt!(ctx, d_vec);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::seq_arch_cuda::cuda_mamba2_ssd_bwd(ctx, grad_out, x, dt_in, a_vec, b_in, c_in, d_vec);
    }
    crate::kernels::seq_arch_cpu::cpu_mamba2_ssd_bwd(ctx, grad_out, x, dt_in, a_vec, b_in, c_in, d_vec)
}

/// 2D Neighborhood Attention (NATTEN) Backward (`dq, dk, dv`).
#[allow(clippy::too_many_arguments)]
pub fn natten_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, grad_out, q, k, v, out);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::vision_arch_cuda::cuda_natten_2d_bwd(ctx, grad_out, q, k, v, out, kernel_size, scale);
    }
    crate::kernels::vision_arch_cpu::cpu_natten_2d_bwd(ctx, grad_out, q, k, v, out, kernel_size, scale)
}

/// 3D Video Sliding Tile Attention (STA) Backward (`dq, dk, dv`).
#[allow(clippy::too_many_arguments)]
pub fn video_sta_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, grad_out, q, k, v, out);
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(q.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        return crate::kernels::video_arch_cuda::cuda_video_sta_3d_bwd(ctx, grad_out, q, k, v, out, wt, wh, ww, scale);
    }
    crate::kernels::video_arch_cpu::cpu_video_sta_3d_bwd(ctx, grad_out, q, k, v, out, wt, wh, ww, scale)
}
