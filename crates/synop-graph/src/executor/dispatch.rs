use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, copy_back_inplace,
};
use synop_hal::CopyEndpoint;

use crate::fused_kernels::{
    activation_bwd_into, activation_into, adamw_in_graph_into, add_bias_into, add_into,
    bias_bwd_into, causal_sdpa_bwd_into, causal_sdpa_into, ce_loss_grad_into, embedding_bwd_into,
    embedding_into, fused_add_rmsnorm_into, fused_bias_act_into, inc_u32_into, matmul_into,
    mse_loss_grad_into, mul_into, rmsnorm_bwd_into, rmsnorm_into, rope_into, scale_into, sub_into,
    swiglu_bwd_into, swiglu_into,
};
use crate::ir::IrOp;

use super::GraphExecutor;

impl GraphExecutor {
    pub(super) fn execute_inner(&self, run_optimizer: bool) -> ComputeResult<()> {
        if let Some(ref br) = self.host_bridge {
            // Graph-level Host-Bridge: 1x sync inputs & params -> execute cached CPU graph -> 1x sync outputs & updated params back.
            for (dev_in, cpu_in) in self.input_buffers.iter().zip(br.input_buffers.iter()) {
                let raw = dev_in.to_raw_bytes(&self.ctx)?;
                br.ctx.device().copy_async(
                    br.ctx.stream().as_ref(),
                    CopyEndpoint::host_slice(&raw, false),
                    CopyEndpoint::device_buf(cpu_in.buffer(), 0),
                    raw.len(),
                )?;
            }
            for (dev_p, cpu_p) in self.graph.params.iter().zip(br.graph.params.iter()) {
                let raw = dev_p.to_raw_bytes(&self.ctx)?;
                br.ctx.device().copy_async(
                    br.ctx.stream().as_ref(),
                    CopyEndpoint::host_slice(&raw, false),
                    CopyEndpoint::device_buf(cpu_p.buffer(), 0),
                    raw.len(),
                )?;
            }
            br.execute_inner(run_optimizer)?;
            for (cpu_out, dev_out) in br.output_buffers.iter().zip(self.output_buffers.iter()) {
                let mut dev_clone = dev_out.clone();
                copy_back_inplace(&br.ctx, cpu_out, &self.ctx, &mut dev_clone)?;
            }
            if run_optimizer && self.in_graph_adamw.is_some() {
                for (cpu_p, dev_p) in br.graph.params.iter().zip(self.graph.params.iter()) {
                    let mut dev_clone = dev_p.clone();
                    copy_back_inplace(&br.ctx, cpu_p, &self.ctx, &mut dev_clone)?;
                }
            }
            return Ok(());
        }
        for &nidx in &self.live_nodes {
            let node = &self.graph.nodes[nidx];
            match &node.op {
                IrOp::Input { .. } | IrOp::Param { .. } => {}
                IrOp::Add { a, b } => {
                    let (a, b) = (*a, *b);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    add_into(
                        &self.ctx,
                        self.resolve_tensor(a)?,
                        self.resolve_tensor(b)?,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::Sub { a, b } => {
                    let (a, b) = (*a, *b);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    sub_into(
                        &self.ctx,
                        self.resolve_tensor(a)?,
                        self.resolve_tensor(b)?,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::Mul { a, b } => {
                    let (a, b) = (*a, *b);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    mul_into(
                        &self.ctx,
                        self.resolve_tensor(a)?,
                        self.resolve_tensor(b)?,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::Scale { x, factor_bits } => {
                    let (x, factor_bits) = (*x, *factor_bits);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    scale_into(
                        &self.ctx,
                        self.resolve_tensor(x)?,
                        factor_bits,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::Activation { x, op } => {
                    let (x, op) = (*x, *op);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    activation_into(
                        &self.ctx,
                        self.resolve_tensor(x)?,
                        op,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::ActivationBwd { dy, x, op } => {
                    let (dy, x, op) = (*dy, *x, *op);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    activation_bwd_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        self.resolve_tensor(x)?,
                        op,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::AddBias { x, bias, axis } => {
                    let (x, bias, axis) = (*x, *bias, *axis);
                    let out_v = node.outputs[0];
                    let dims = &self.graph.values[out_v.0 as usize].dims;
                    add_bias_into(
                        &self.ctx,
                        self.resolve_tensor(x)?,
                        self.resolve_tensor(bias)?,
                        dims,
                        axis,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::BiasBwd { dy, axis, dim } => {
                    let (dy, axis, dim) = (*dy, *axis, *dim);
                    let out_v = node.outputs[0];
                    let dy_dims = &self.graph.values[dy.0 as usize].dims;
                    bias_bwd_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        dy_dims,
                        axis,
                        dim,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::RmsNorm { x, w, eps_bits } => {
                    let (x, w, eps_bits) = (*x, *w, *eps_bits);
                    let out_v = node.outputs[0];
                    let meta = &self.graph.values[out_v.0 as usize];
                    let cols = meta
                        .dims
                        .last()
                        .copied()
                        .ok_or(ComputeError::InvalidArgument("RmsNorm requires rank >= 1"))?
                        as usize;
                    let rows = meta.numel / cols;
                    rmsnorm_into(
                        &self.ctx,
                        self.resolve_tensor(x)?,
                        self.resolve_tensor(w)?,
                        rows,
                        cols,
                        eps_bits,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::RmsNormBwd { dy, x, w, eps_bits } => {
                    let (dy, x, w, eps_bits) = (*dy, *x, *w, *eps_bits);
                    let dx_v = node.outputs[0];
                    let dw_v = node.outputs[1];
                    let meta = &self.graph.values[dx_v.0 as usize];
                    let cols = meta
                        .dims
                        .last()
                        .copied()
                        .ok_or(ComputeError::InvalidArgument("RmsNormBwd requires rank >= 1"))?
                        as usize;
                    let rows = meta.numel / cols;
                    rmsnorm_bwd_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        self.resolve_tensor(x)?,
                        self.resolve_tensor(w)?,
                        rows,
                        cols,
                        eps_bits,
                        self.resolve_tensor(dx_v)?,
                        self.resolve_tensor(dw_v)?,
                    )?;
                }
                IrOp::SwiGlu { gate, up } => {
                    let (gate, up) = (*gate, *up);
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    swiglu_into(
                        &self.ctx,
                        self.resolve_tensor(gate)?,
                        self.resolve_tensor(up)?,
                        self.resolve_tensor(out_v)?,
                        numel,
                    )?;
                }
                IrOp::SwiGluBwd { dy, gate, up } => {
                    let (dy, gate, up) = (*dy, *gate, *up);
                    let dg_v = node.outputs[0];
                    let du_v = node.outputs[1];
                    let numel = self.graph.values[dg_v.0 as usize].numel;
                    swiglu_bwd_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        self.resolve_tensor(gate)?,
                        self.resolve_tensor(up)?,
                        self.resolve_tensor(dg_v)?,
                        self.resolve_tensor(du_v)?,
                        numel,
                    )?;
                }
                IrOp::MseLossGrad { pred, target } => {
                    let (pred, target) = (*pred, *target);
                    let loss_v = node.outputs[0];
                    let dpred_v = node.outputs[1];
                    let numel = self.graph.values[pred.0 as usize].numel;
                    mse_loss_grad_into(
                        &self.ctx,
                        self.resolve_tensor(pred)?,
                        self.resolve_tensor(target)?,
                        self.resolve_tensor(loss_v)?,
                        self.resolve_tensor(dpred_v)?,
                        numel,
                    )?;
                }
                IrOp::CrossEntropyLossGrad { logits, targets } => {
                    let (logits, targets) = (*logits, *targets);
                    let loss_v = node.outputs[0];
                    let dlogits_v = node.outputs[1];
                    let ml = &self.graph.values[logits.0 as usize];
                    let rows = ml.dims[0] as usize;
                    let vocab = ml.dims[1] as usize;
                    ce_loss_grad_into(
                        &self.ctx,
                        self.resolve_tensor(logits)?,
                        self.resolve_tensor(targets)?,
                        rows,
                        vocab,
                        self.resolve_tensor(loss_v)?,
                        self.resolve_tensor(dlogits_v)?,
                    )?;
                }
                IrOp::Embedding { table, ids } => {
                    let (table, ids) = (*table, *ids);
                    let out_v = node.outputs[0];
                    let mo = &self.graph.values[out_v.0 as usize];
                    embedding_into(
                        &self.ctx,
                        self.resolve_tensor(table)?,
                        self.resolve_tensor(ids)?,
                        mo.dims[0] as usize,
                        mo.dims[1] as usize,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::EmbeddingBwd { dy, ids, vocab } => {
                    let (dy, ids, vocab) = (*dy, *ids, *vocab);
                    let out_v = node.outputs[0];
                    let mdy = &self.graph.values[dy.0 as usize];
                    embedding_bwd_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        self.resolve_tensor(ids)?,
                        mdy.dims[0] as usize,
                        vocab,
                        mdy.dims[1] as usize,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::Rope { x, num_heads, head_dim, theta_bits } => {
                    let (x, num_heads, head_dim, theta_bits) =
                        (*x, *num_heads, *head_dim, *theta_bits);
                    let out_v = node.outputs[0];
                    let seq = self.graph.values[x.0 as usize].dims[0] as usize;
                    rope_into(
                        &self.ctx,
                        self.resolve_tensor(x)?,
                        seq,
                        num_heads,
                        head_dim,
                        theta_bits,
                        false,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::RopeBwd { dy, num_heads, head_dim, theta_bits } => {
                    let (dy, num_heads, head_dim, theta_bits) =
                        (*dy, *num_heads, *head_dim, *theta_bits);
                    let out_v = node.outputs[0];
                    let seq = self.graph.values[dy.0 as usize].dims[0] as usize;
                    rope_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        seq,
                        num_heads,
                        head_dim,
                        theta_bits,
                        true,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::CausalSdpa { q, k, v, num_heads, head_dim } => {
                    let (q, k, v, num_heads, head_dim) = (*q, *k, *v, *num_heads, *head_dim);
                    let out_v = node.outputs[0];
                    let seq = self.graph.values[q.0 as usize].dims[0] as usize;
                    causal_sdpa_into(
                        &self.ctx,
                        self.resolve_tensor(q)?,
                        self.resolve_tensor(k)?,
                        self.resolve_tensor(v)?,
                        seq,
                        num_heads,
                        head_dim,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::CausalSdpaBwd { dy, q, k, v, o, num_heads, head_dim } => {
                    let (dy, q, k, v, o, num_heads, head_dim) =
                        (*dy, *q, *k, *v, *o, *num_heads, *head_dim);
                    let seq = self.graph.values[q.0 as usize].dims[0] as usize;
                    causal_sdpa_bwd_into(
                        &self.ctx,
                        self.resolve_tensor(dy)?,
                        self.resolve_tensor(q)?,
                        self.resolve_tensor(k)?,
                        self.resolve_tensor(v)?,
                        self.resolve_tensor(o)?,
                        seq,
                        num_heads,
                        head_dim,
                        self.resolve_tensor(node.outputs[0])?,
                        self.resolve_tensor(node.outputs[1])?,
                        self.resolve_tensor(node.outputs[2])?,
                    )?;
                }
                IrOp::MatMul {
                    a,
                    b,
                    transpose_a,
                    transpose_b,
                } => {
                    let (a, b, transpose_a, transpose_b) = (*a, *b, *transpose_a, *transpose_b);
                    let out_v = node.outputs[0];
                    let ma = &self.graph.values[a.0 as usize];
                    let mo = &self.graph.values[out_v.0 as usize];
                    let m = mo.dims[0] as usize;
                    let n = mo.dims[1] as usize;
                    let k = if transpose_a {
                        ma.dims[0] as usize
                    } else {
                        ma.dims[1] as usize
                    };
                    matmul_into(
                        &self.ctx,
                        self.resolve_tensor(a)?,
                        self.resolve_tensor(b)?,
                        m,
                        n,
                        k,
                        transpose_a,
                        transpose_b,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::FusedAddRmsNorm { a, b, w, eps_bits } => {
                    let (a, b, w, eps_bits) = (*a, *b, *w, *eps_bits);
                    let res_v = node.outputs[0];
                    let norm_v = node.outputs[1];
                    let meta = &self.graph.values[res_v.0 as usize];
                    let cols = meta
                        .dims
                        .last()
                        .copied()
                        .ok_or(ComputeError::InvalidArgument(
                            "FusedAddRmsNorm requires rank >= 1",
                        ))? as usize;
                    let rows = meta.numel / cols;
                    fused_add_rmsnorm_into(
                        &self.ctx,
                        self.resolve_tensor(a)?,
                        self.resolve_tensor(b)?,
                        self.resolve_tensor(w)?,
                        rows,
                        cols,
                        eps_bits,
                        self.resolve_tensor(res_v)?,
                        self.resolve_tensor(norm_v)?,
                    )?;
                }
                IrOp::FusedBiasAct { x, bias, axis, op } => {
                    let (x, bias, axis, op) = (*x, *bias, *axis, *op);
                    let out_v = node.outputs[0];
                    let dims = &self.graph.values[out_v.0 as usize].dims;
                    fused_bias_act_into(
                        &self.ctx,
                        self.resolve_tensor(x)?,
                        self.resolve_tensor(bias)?,
                        dims,
                        axis,
                        op,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::Div { a, b } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*a)?,
                        Some(self.resolve_tensor(*b)?),
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |va, vb, _| va / vb,
                    )?;
                }
                IrOp::AddConst { x, val_bits } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    let c = f32::from_bits(*val_bits);
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| vx + c,
                    )?;
                }
                IrOp::MulAdd { a, b, c } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*a)?,
                        Some(self.resolve_tensor(*b)?),
                        Some(self.resolve_tensor(*c)?),
                        self.resolve_tensor(out_v)?,
                        numel,
                        |va, vb, vc| va.mul_add(vb, vc),
                    )?;
                }
                IrOp::Neg { x } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| -vx,
                    )?;
                }
                IrOp::Abs { x } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| vx.abs(),
                    )?;
                }
                IrOp::Sqrt { x } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| vx.sqrt(),
                    )?;
                }
                IrOp::Rsqrt { x, eps_bits } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    let eps = f32::from_bits(*eps_bits);
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| 1.0 / (vx + eps).sqrt(),
                    )?;
                }
                IrOp::Exp { x } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| vx.exp(),
                    )?;
                }
                IrOp::Softcap { x, cap_bits } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    let cap = f32::from_bits(*cap_bits);
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| cap * (vx / cap).tanh(),
                    )?;
                }
                IrOp::Clamp {
                    x,
                    min_bits,
                    max_bits,
                } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    let lo = f32::from_bits(*min_bits);
                    let hi = f32::from_bits(*max_bits);
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*x)?,
                        None,
                        None,
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vx, _, _| vx.clamp(lo, hi),
                    )?;
                }
                IrOp::GatedResidualMix { h, f_x, gate_raw } => {
                    let out_v = node.outputs[0];
                    let numel = self.graph.values[out_v.0 as usize].numel;
                    exec_cpu_unary_or_binary_f32(
                        &self.ctx,
                        self.resolve_tensor(*h)?,
                        Some(self.resolve_tensor(*f_x)?),
                        Some(self.resolve_tensor(*gate_raw)?),
                        self.resolve_tensor(out_v)?,
                        numel,
                        |vh, vf, vg| vh + crate::fusion::eval::stable_sigmoid_f32(vg) * vf,
                    )?;
                }
                IrOp::FusedRegion { region } => {
                    self.execute_fused_region(region, &node.outputs)?;
                }
            }
        }
        if run_optimizer {
            if let Some(opt) = &self.in_graph_adamw {
                inc_u32_into(&self.ctx, &opt.step_counter)?;
                for (i, &(p_idx, grad_out_idx)) in opt.param_grad_pairs.iter().enumerate() {
                    let p = &self.graph.params[p_idx];
                    let g_vid = self.graph.outputs[grad_out_idx];
                    let g = self.resolve_tensor(g_vid)?;
                    adamw_in_graph_into(
                        &self.ctx,
                        p,
                        g,
                        &opt.m_bufs[i],
                        &opt.v_bufs[i],
                        &opt.step_counter,
                        p.numel(),
                        opt.lr,
                        opt.beta1,
                        opt.beta2,
                        opt.eps,
                        opt.weight_decay,
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn exec_cpu_unary_or_binary_f32<F>(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: Option<&DenseTensor>,
    c: Option<&DenseTensor>,
    out: &DenseTensor,
    numel: usize,
    f: F,
) -> ComputeResult<()>
where
    F: Fn(f32, f32, f32) -> f32,
{
    let a_sl = &a.as_host_f32()?[..numel];
    let b_sl = match b {
        Some(tb) => Some(&tb.as_host_f32()?[..numel]),
        None => None,
    };
    let c_sl = match c {
        Some(tc) => Some(&tc.as_host_f32()?[..numel]),
        None => None,
    };
    if out.buffer().as_host_slice().is_none() {
        return Err(ComputeError::InvalidArgument(
            "CPU elementwise op expects host-accessible output",
        ));
    }
    let mut bytes = Vec::with_capacity(numel * 4);
    for i in 0..numel {
        let vb = b_sl.map(|s| s[i]).unwrap_or(0.0);
        let vc = c_sl.map(|s| s[i]).unwrap_or(0.0);
        let v = f(a_sl[i], vb, vc);
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    if !bytes.is_empty() {
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::host_slice(&bytes, false),
            CopyEndpoint::device_buf(out.buffer(), 0),
            bytes.len(),
        )?;
    }
    Ok(())
}
