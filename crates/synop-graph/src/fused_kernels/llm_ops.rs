use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, DomainDispatchMode,
};
use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::backend_compiler::resolve_graph_dispatch_mode;

use super::{compile_g_fn, cpu_f32_ref, write_cpu_f32, write_cpu_u32};

// ============================================================================
// Priority 3C: Full LLM + In-Graph AdamW Static-Buffer Dispatch
// ============================================================================

pub fn embedding_into(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
    seq: usize,
    dim: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let ts = table.as_host_f32()?;
            let is = ids.as_host_u32()?;
            let mut os = vec![0.0f32; seq * dim];
            for s in 0..seq {
                let tok = is[s] as usize;
                os[s * dim..(s + 1) * dim].copy_from_slice(&ts[tok * dim..(tok + 1) * dim]);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_embedding")?;
            let bufs: [&dyn DeviceBuffer; 3] = [table.buffer(), ids.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((seq * dim).div_ceil(256) as u32, 256), &bufs, &[seq as u64, dim as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn embedding_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    ids: &DenseTensor,
    seq: usize,
    vocab: usize,
    dim: usize,
    dtable: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, seq * dim)?;
            let is = ids.as_host_u32()?;
            let mut dt = vec![0.0f32; vocab * dim];
            for s in 0..seq {
                let tok = is[s] as usize;
                for d in 0..dim {
                    dt[tok * dim + d] += dys[s * dim + d];
                }
            }
            write_cpu_f32(ctx, dtable, &dt)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kz = compile_g_fn(ctx, "synop_g_zero")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                kz.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((vocab * dim).div_ceil(256) as u32, 256), &[dtable.buffer()], &[(vocab * dim) as u64]),
                &ctx.exec_ctx(),
            )?;
            let k = compile_g_fn(ctx, "synop_g_embedding_bwd")?;
            let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), ids.buffer(), dtable.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((seq * dim).div_ceil(256) as u32, 256), &bufs, &[seq as u64, dim as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rope_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    theta_bits: u32,
    inverse: bool,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let half = head_dim / 2;
    let theta = f32::from_bits(theta_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, seq * n_heads * head_dim)?;
            let mut os = vec![0.0f32; seq * n_heads * head_dim];
            for s in 0..seq {
                for h in 0..n_heads {
                    let base = (s * n_heads + h) * head_dim;
                    for p in 0..half {
                        let freq = 1.0f32 / theta.powf((2 * p) as f32 / head_dim as f32);
                        let ang = (s as f32) * freq;
                        let c = ang.cos();
                        let sn = if inverse { -ang.sin() } else { ang.sin() };
                        let x0 = xs[base + p];
                        let x1 = xs[base + p + half];
                        os[base + p] = x0 * c - x1 * sn;
                        os[base + p + half] = x0 * sn + x1 * c;
                    }
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_rope")?;
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            let total = seq * n_heads * half;
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                    &bufs,
                    &[seq as u64, n_heads as u64, head_dim as u64, theta_bits as u64, inverse as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_into(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_t: &DenseTensor,
    v: &DenseTensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let stride = n_heads * head_dim;
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let qs = cpu_f32_ref(q, seq * stride)?;
            let ks = cpu_f32_ref(k_t, seq * stride)?;
            let vs = cpu_f32_ref(v, seq * stride)?;
            let mut os = vec![0.0f32; seq * stride];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for h in 0..n_heads {
                for i in 0..seq {
                    let mut mx = f32::NEG_INFINITY;
                    let mut scores = vec![0.0f32; i + 1];
                    for j in 0..=i {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qs[i * stride + h * head_dim + d] * ks[j * stride + h * head_dim + d];
                        }
                        let sc = dot * scale;
                        scores[j] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut se = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        se += *sc;
                    }
                    let inv_se = 1.0 / se;
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for j in 0..=i {
                            acc += (scores[j] * inv_se) * vs[j * stride + h * head_dim + d];
                        }
                        os[i * stride + h * head_dim + d] = acc;
                    }
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kern = compile_g_fn(ctx, "synop_g_causal_sdpa_fwd")?;
            let bufs: [&dyn DeviceBuffer; 4] = [q.buffer(), k_t.buffer(), v.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d((n_heads * seq).div_ceil(128) as u32, 128),
                    &bufs,
                    &[seq as u64, n_heads as u64, head_dim as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    q: &DenseTensor,
    k_t: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    dq: &DenseTensor,
    dk: &DenseTensor,
    dv: &DenseTensor,
) -> ComputeResult<()> {
    let stride = n_heads * head_dim;
    let total = seq * stride;
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, total)?;
            let qs = cpu_f32_ref(q, total)?;
            let ks = cpu_f32_ref(k_t, total)?;
            let vs = cpu_f32_ref(v, total)?;
            let os = cpu_f32_ref(o, total)?;
            let mut dqs = vec![0.0f32; total];
            let mut dks = vec![0.0f32; total];
            let mut dvs = vec![0.0f32; total];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for h in 0..n_heads {
                for i in 0..seq {
                    let mut d_i = 0.0f32;
                    for d in 0..head_dim {
                        d_i += dys[i * stride + h * head_dim + d] * os[i * stride + h * head_dim + d];
                    }
                    let mut mx = f32::NEG_INFINITY;
                    let mut scores = vec![0.0f32; i + 1];
                    for j in 0..=i {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qs[i * stride + h * head_dim + d] * ks[j * stride + h * head_dim + d];
                        }
                        let sc = dot * scale;
                        scores[j] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut se = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        se += *sc;
                    }
                    let inv_se = 1.0 / se;
                    for j in 0..=i {
                        let p = scores[j] * inv_se;
                        let mut dp = 0.0f32;
                        for d in 0..head_dim {
                            dp += dys[i * stride + h * head_dim + d] * vs[j * stride + h * head_dim + d];
                        }
                        let ds = p * (dp - d_i) * scale;
                        for d in 0..head_dim {
                            let iq = i * stride + h * head_dim + d;
                            let ik = j * stride + h * head_dim + d;
                            dqs[iq] += ds * ks[ik];
                            dks[ik] += ds * qs[iq];
                            dvs[ik] += p * dys[iq];
                        }
                    }
                }
            }
            write_cpu_f32(ctx, dq, &dqs)?;
            write_cpu_f32(ctx, dk, &dks)?;
            write_cpu_f32(ctx, dv, &dvs)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kz = compile_g_fn(ctx, "synop_g_zero")?;
            for buf in [dk.buffer(), dv.buffer()] {
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    kz.as_ref(),
                    &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &[buf], &[total as u64]),
                    &ctx.exec_ctx(),
                )?;
            }
            let kern = compile_g_fn(ctx, "synop_g_causal_sdpa_bwd")?;
            let bufs: [&dyn DeviceBuffer; 8] = [
                dy.buffer(), q.buffer(), k_t.buffer(), v.buffer(), o.buffer(),
                dq.buffer(), dk.buffer(), dv.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d((n_heads * seq).div_ceil(128) as u32, 128),
                    &bufs,
                    &[seq as u64, n_heads as u64, head_dim as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn ce_loss_grad_into(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
    rows: usize,
    vocab: usize,
    out_loss: &DenseTensor,
    dlogits: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let ls = cpu_f32_ref(logits, rows * vocab)?;
            let ts = targets.as_host_u32()?;
            let mut dl = vec![0.0f32; rows * vocab];
            let inv_r = 1.0f64 / rows as f64;
            let mut sum_l = 0.0f64;
            for (r, &tgt_u32) in ts.iter().take(rows).enumerate() {
                let base = r * vocab;
                let tgt = tgt_u32 as usize;
                let mut mx = f64::NEG_INFINITY;
                for c in 0..vocab { mx = mx.max(ls[base + c] as f64); }
                let mut se = 0.0f64;
                for c in 0..vocab { se += (ls[base + c] as f64 - mx).exp(); }
                let lse = mx + se.ln();
                sum_l += -(ls[base + tgt] as f64 - lse);
                for c in 0..vocab {
                    let p = (ls[base + c] as f64 - lse).exp();
                    dl[base + c] = ((p - if c == tgt { 1.0 } else { 0.0 }) * inv_r) as f32;
                }
            }
            let loss = (sum_l * inv_r) as f32;
            write_cpu_f32(ctx, out_loss, &[loss])?;
            write_cpu_f32(ctx, dlogits, &dl)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_ce_loss_grad")?;
            let bufs: [&dyn DeviceBuffer; 4] = [logits.buffer(), targets.buffer(), out_loss.buffer(), dlogits.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(1, 256), &bufs, &[rows as u64, vocab as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn inc_u32_into(ctx: &ComputeContext, counter: &DenseTensor) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let next = counter.as_host_u32()?[0] + 1;
            write_cpu_u32(ctx, counter, &[next])?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_inc_u32")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(1, 1), &[counter.buffer()], &[]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn adamw_in_graph_into(
    ctx: &ComputeContext,
    param: &DenseTensor,
    grad: &DenseTensor,
    m: &DenseTensor,
    v: &DenseTensor,
    step_buf: &DenseTensor,
    numel: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let step = step_buf.as_host_u32()?[0] as i32;
            let bc1 = 1.0 - beta1.powi(step);
            let bc2 = 1.0 - beta2.powi(step);
            let mut ps = cpu_f32_ref(param, numel)?.to_vec();
            let mut ms = cpu_f32_ref(m, numel)?.to_vec();
            let mut vs = cpu_f32_ref(v, numel)?.to_vec();
            {
                let gs = cpu_f32_ref(grad, numel)?;
                for i in 0..numel {
                    let pv = ps[i] * (1.0 - lr * weight_decay);
                    let gv = gs[i];
                    let mi = beta1 * ms[i] + (1.0 - beta1) * gv;
                    let vi = beta2 * vs[i] + (1.0 - beta2) * gv * gv;
                    ms[i] = mi;
                    vs[i] = vi;
                    ps[i] = pv - lr * (mi / bc1) / ((vi / bc2).sqrt() + eps);
                }
            }
            write_cpu_f32(ctx, m, &ms)?;
            write_cpu_f32(ctx, v, &vs)?;
            write_cpu_f32(ctx, param, &ps)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_adamw_in_graph")?;
            let bufs: [&dyn DeviceBuffer; 5] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer(), step_buf.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[
                        numel as u64,
                        lr.to_bits() as u64,
                        beta1.to_bits() as u64,
                        beta2.to_bits() as u64,
                        eps.to_bits() as u64,
                        weight_decay.to_bits() as u64,
                    ],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}
