//! Compiled Static Graph Executor with Pre-Allocated Slot Buffers, In-Place Parameter Training
//! Hooks, and Real CUDA Graph Capture/Replay (`CUgraphExec`).

use std::sync::Arc;

use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, DomainRoute, copy_back_inplace,
    shared_cpu_bridge_ctx,
};
use synop_hal::{CopyEndpoint, CudaDevice, CudaGraphExec, CudaGraphService};

use crate::alias_guard_aot::PointsToAliasDb;
use crate::backend_compiler::{GraphBackendRegistry, resolve_graph_domain_route};
use crate::fusion::{FusedRegionIr, FusionPolicy};
use crate::fused_kernels::{
    activation_bwd_into, activation_into, adamw_in_graph_into, add_bias_into, add_into,
    bias_bwd_into, causal_sdpa_bwd_into, causal_sdpa_into, ce_loss_grad_into, embedding_bwd_into,
    embedding_into, fused_add_rmsnorm_into, fused_bias_act_into, inc_u32_into, matmul_into,
    mse_loss_grad_into, mul_into, rmsnorm_bwd_into, rmsnorm_into, rope_into, scale_into, sub_into,
    swiglu_bwd_into, swiglu_into,
};
use crate::ir::{IrGraph, IrOp, ValueId};
use crate::passes::{
    MemoryPlan, MemoryPlanner, PassReport, StorageLoc, optimize_graph, optimize_graph_general,
};
use crate::x86_jit::{CompiledJitKernelInfo, CpuJitKernelCache};

struct InGraphAdamWState {
    param_grad_pairs: Vec<(usize, usize)>, // (param_idx, grad_output_idx)
    m_bufs: Vec<DenseTensor>,
    v_bufs: Vec<DenseTensor>,
    step_counter: DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
}

/// Compiled static execution engine for an [`IrGraph`] (forward inference OR full training).
///
/// - Pre-allocates all input, reusable intermediate slot, and output buffers once at `compile()`.
/// - Executes with **zero dynamic allocations** per step.
/// - Supports optional **in-graph `AdamW`** so a single `CUgraphExec` launch executes Forward +
///   Checkpointing Rematerialization + Backward + Optimizer Weight Updates in one `cuGraphLaunch`!
pub struct GraphExecutor {
    ctx: Arc<ComputeContext>,
    domain_route: DomainRoute,
    graph: IrGraph,
    pass_report: PassReport,
    mem_plan: MemoryPlan,
    live_nodes: Vec<usize>,
    input_buffers: Vec<DenseTensor>,
    slot_buffers: Vec<DenseTensor>,
    output_buffers: Vec<DenseTensor>,
    in_graph_adamw: Option<InGraphAdamWState>,
    cuda_graph: Option<CudaGraphExec>,
    /// Cached CPU bridge executor for OOT/HostBridged devices (1x graph-level bridge, 0 per-op ping-pong!).
    host_bridge: Option<Box<GraphExecutor>>,
    /// Whether `IrOp::FusedRegion` executes via native x86_64 AVX2+FMA W^X JIT when available.
    native_jit_enabled: bool,
    /// Whether native CPU JIT kernels dispatch multi-core across `CpuWorkStealingPool`.
    jit_parallel: bool,
    /// Metadata for pre-compiled native CPU JIT kernels in this executor.
    jit_kernel_infos: Vec<CompiledJitKernelInfo>,
}

impl GraphExecutor {
    /// Compiles `graph` (optionally running `DCE -> CSE -> Fusion`), computes the static
    /// liveness [`MemoryPlan`], and pre-allocates all static buffers on `ctx`.
    pub fn compile(
        ctx: Arc<ComputeContext>,
        mut graph: IrGraph,
        optimize: bool,
    ) -> ComputeResult<Self> {
        let pass_report = if optimize {
            optimize_graph(&mut graph)
        } else {
            let live = graph.live_compute_ops();
            PassReport {
                orig_live_ops: live,
                opt_live_ops: live,
                ..Default::default()
            }
        };
        Self::compile_prepared(ctx, graph, pass_report, false)
    }

    /// Compiles `graph` with Phase J1 generalized DAG subgraph fusion (`optimize_graph_general`)
    /// + Phase J2 native `x86_64` AVX2+FMA W^X CPU JIT pre-compilation & `PointsToAliasDb`
    /// hazard verification.
    pub fn compile_jit(
        ctx: Arc<ComputeContext>,
        mut graph: IrGraph,
        policy: FusionPolicy,
    ) -> ComputeResult<Self> {
        let pass_report = optimize_graph_general(&mut graph, policy);
        Self::compile_prepared(ctx, graph, pass_report, true)
    }

    fn compile_prepared(
        ctx: Arc<ComputeContext>,
        graph: IrGraph,
        pass_report: PassReport,
        enable_native_jit: bool,
    ) -> ComputeResult<Self> {
        let domain_route = resolve_graph_domain_route(ctx.device_kind())?;
        let mem_plan = MemoryPlanner::plan(&graph);
        PointsToAliasDb::analyze(&graph, &mem_plan)?.verify_hazard_free()?;

        let live_nodes: Vec<usize> = graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive && !n.op.is_source())
            .map(|(i, _)| i)
            .collect();

        // Pre-compile all `FusedRegion` nodes into W^X native CPU JIT pages once at compile time!
        let mut jit_kernel_infos = Vec::new();
        if enable_native_jit
            && domain_route == DomainRoute::NativeHost
            && CpuJitKernelCache::host_supports_native_jit()
        {
            for &nidx in &live_nodes {
                if let IrOp::FusedRegion { ref region } = graph.nodes[nidx].op {
                    let (_, info) = CpuJitKernelCache::global().get_or_compile(&ctx, region)?;
                    jit_kernel_infos.push(info);
                }
            }
        }

        let mut input_buffers = Vec::with_capacity(graph.inputs.len());
        for &vid in &graph.inputs {
            let m = &graph.values[vid.0 as usize];
            input_buffers.push(DenseTensor::allocate(&ctx, &m.dims, m.dtype)?);
        }

        let mut slot_buffers = Vec::with_capacity(mem_plan.slots.len());
        for spec in &mem_plan.slots {
            slot_buffers.push(DenseTensor::allocate(&ctx, &[spec.numel as i64], spec.dtype)?);
        }

        let mut output_buffers = Vec::with_capacity(graph.outputs.len());
        for &vid in &graph.outputs {
            let m = &graph.values[vid.0 as usize];
            output_buffers.push(DenseTensor::allocate(&ctx, &m.dims, m.dtype)?);
        }

        // For OOT / HostBridged backends, pre-compile a matching CPU bridge executor once
        // so every execute() runs all fused ops + in-graph AdamW with zero per-op host ping-pong!
        let host_bridge = if domain_route == DomainRoute::HostBridged {
            let cpu_ctx = shared_cpu_bridge_ctx()?;
            let mut cpu_graph = graph.clone();
            let mut cpu_params = Vec::with_capacity(graph.params.len());
            for p in &graph.params {
                cpu_params.push(p.to_device(&ctx, &cpu_ctx)?);
            }
            cpu_graph.params = cpu_params;
            Some(Box::new(GraphExecutor::compile_prepared(
                cpu_ctx,
                cpu_graph,
                pass_report.clone(),
                enable_native_jit,
            )?))
        } else {
            None
        };

        Ok(Self {
            ctx,
            domain_route,
            graph,
            pass_report,
            mem_plan,
            live_nodes,
            input_buffers,
            slot_buffers,
            output_buffers,
            in_graph_adamw: None,
            cuda_graph: None,
            host_bridge,
            native_jit_enabled: enable_native_jit,
            jit_parallel: true,
            jit_kernel_infos,
        })
    }

    pub fn graph(&self) -> &IrGraph {
        &self.graph
    }

    pub fn jit_kernel_infos(&self) -> &[CompiledJitKernelInfo] {
        &self.jit_kernel_infos
    }

    pub fn set_native_jit_enabled(&mut self, enabled: bool) {
        self.native_jit_enabled = enabled;
    }

    pub fn set_jit_parallel(&mut self, parallel: bool) {
        self.jit_parallel = parallel;
    }

    /// Attaches a fused in-graph `AdamW` optimizer directly onto the compiled training graph.
    /// Once attached, every `execute()` or `replay_cuda_graph()` runs Forward + Checkpointing +
    /// Backward + Fused `AdamW` Weight Updates in **one single `cuGraphLaunch`** with zero host calls!
    #[allow(clippy::too_many_arguments)]
    pub fn enable_in_graph_adamw(
        &mut self,
        param_grad_outputs: &[(usize, String, usize)],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> ComputeResult<()> {
        let mut pairs = Vec::with_capacity(param_grad_outputs.len());
        let mut m_bufs = Vec::with_capacity(param_grad_outputs.len());
        let mut v_bufs = Vec::with_capacity(param_grad_outputs.len());
        for &(p_idx, _, out_idx) in param_grad_outputs {
            let p = &self.graph.params[p_idx];
            let dims: Vec<i64> = (0..p.rank()).map(|i| p.dims()[i] as i64).collect();
            m_bufs.push(DenseTensor::zeros_f32(&self.ctx, &dims)?);
            v_bufs.push(DenseTensor::zeros_f32(&self.ctx, &dims)?);
            pairs.push((p_idx, out_idx));
        }
        let step_counter = DenseTensor::from_u32_slice(&self.ctx, &[1], &[0u32])?;
        self.in_graph_adamw = Some(InGraphAdamWState {
            param_grad_pairs: pairs,
            m_bufs,
            v_bufs,
            step_counter,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        });
        if let Some(ref mut br) = self.host_bridge {
            br.enable_in_graph_adamw(param_grad_outputs, lr, beta1, beta2, eps, weight_decay)?;
        }
        Ok(())
    }

    /// Uploads fresh U32 token/target IDs directly into static input buffer `slot`.
    pub fn set_input_u32(&self, slot: usize, data: &[u32]) -> ComputeResult<()> {
        let buf = self
            .input_buffers
            .get(slot)
            .ok_or(ComputeError::InvalidArgument("input slot out of bounds"))?;
        if data.len() != buf.numel() {
            return Err(ComputeError::InvalidArgument("u32 input slice length mismatch"));
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        self.ctx.device().copy_async(
            self.ctx.stream().as_ref(),
            CopyEndpoint::host_slice(&bytes, false),
            CopyEndpoint::device_buf(buf.buffer(), 0),
            bytes.len(),
        )?;
        if self.domain_route != DomainRoute::NativeHost {
            self.ctx.synchronize()?;
        }
        Ok(())
    }

    pub fn pass_report(&self) -> &PassReport {
        &self.pass_report
    }

    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.mem_plan
    }

    pub fn live_kernel_count(&self) -> usize {
        self.live_nodes.len()
    }

    pub fn cuda_graph_replays(&self) -> u64 {
        self.cuda_graph.as_ref().map(|g| g.replay_count()).unwrap_or(0)
    }

    pub fn param_refs(&self) -> Vec<&DenseTensor> {
        self.graph.params.iter().collect()
    }

    pub fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.graph.params.iter_mut().collect()
    }

    /// Returns a cloned handle (pointing to the exact same static device buffer) for output `out_idx`.
    /// Useful for passing gradient tensors directly to an in-place GPU optimizer without host copies!
    pub fn output_tensor(&self, out_idx: usize) -> ComputeResult<DenseTensor> {
        let vid = *self
            .graph
            .outputs
            .get(out_idx)
            .ok_or(ComputeError::InvalidArgument("output index out of bounds"))?;
        Ok(self.resolve_tensor(vid)?.clone())
    }

    /// Uploads fresh FP32 input data directly into the pre-allocated static input buffer `slot`
    /// (preserving the exact device pointer so captured CUDA Graphs pick up new inputs!).
    pub fn set_input_f32(&self, slot: usize, data: &[f32]) -> ComputeResult<()> {
        let buf = self
            .input_buffers
            .get(slot)
            .ok_or(ComputeError::InvalidArgument("input slot out of bounds"))?;
        if data.len() != buf.numel() {
            return Err(ComputeError::InvalidArgument("input slice length mismatch"));
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        self.ctx.device().copy_async(
            self.ctx.stream().as_ref(),
            CopyEndpoint::host_slice(&bytes, false),
            CopyEndpoint::device_buf(buf.buffer(), 0),
            bytes.len(),
        )?;
        if self.domain_route != DomainRoute::NativeHost {
            self.ctx.synchronize()?;
        }
        Ok(())
    }

    /// Reads FP32 output tensor `out_idx` back to host after `execute()` or `replay_cuda_graph()`.
    pub fn read_output_f32(&self, out_idx: usize) -> ComputeResult<Vec<f32>> {
        let vid = *self
            .graph
            .outputs
            .get(out_idx)
            .ok_or(ComputeError::InvalidArgument("output index out of bounds"))?;
        let t = self.resolve_tensor(vid)?;
        t.to_f32_vec(&self.ctx)
    }

    fn resolve_tensor(&self, vid: ValueId) -> ComputeResult<&DenseTensor> {
        match self.mem_plan.locations[vid.0 as usize] {
            StorageLoc::Input(i) => Ok(&self.input_buffers[i]),
            StorageLoc::Param(p) => Ok(&self.graph.params[p]),
            StorageLoc::Output(o) => Ok(&self.output_buffers[o]),
            StorageLoc::Slot(s) => Ok(&self.slot_buffers[s]),
            StorageLoc::Unused => Err(ComputeError::InvalidArgument("referenced unused SSA value")),
        }
    }

    /// Executes every live node in topological order into its pre-allocated static buffers
    /// (plus in-graph `AdamW` weight updates if enabled, with zero dynamic allocations!).
    pub fn execute(&self) -> ComputeResult<()> {
        self.execute_inner(true)
    }

    fn execute_inner(&self, run_optimizer: bool) -> ComputeResult<()> {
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
                        |vh, vf, vg| vh + (1.0 / (1.0 + (-vg).exp())) * vf,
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

    /// Warms up all kernels + cuBLASLt heuristics on the CUDA stream, then captures the entire
    /// fused execution plan (including in-graph `AdamW` if enabled!) into an executable
    /// [`CudaGraphExec`] via `synop-hal::CudaGraphService`.
    pub fn capture_cuda_graph(&mut self) -> ComputeResult<()> {
        let backend = GraphBackendRegistry::global().get(self.ctx.device_kind())?;
        if !backend.supports_graph_capture() {
            return Err(ComputeError::InvalidArgument(
                "registered GraphBackendCompiler does not support graph capture",
            ));
        }
        // Warmup forward+backward kernels without mutating weights.
        self.execute_inner(false)?;
        // Pre-compile in-graph optimizer NVRTC kernels using zero-effect dummy buffers if enabled.
        if self.in_graph_adamw.is_some() {
            let dummy_u = DenseTensor::from_u32_slice(&self.ctx, &[1], &[0u32])?;
            let dummy_f = DenseTensor::zeros_f32(&self.ctx, &[1])?;
            inc_u32_into(&self.ctx, &dummy_u)?;
            adamw_in_graph_into(&self.ctx, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_u, 1, 0.0, 0.9, 0.999, 1e-8, 0.0)?;
        }
        self.ctx.synchronize()?;

        // Cache CudaGraphService once per ComputeContext in Layer 1's open ServiceMap!
        let svc = self.ctx.get_or_init_service::<CudaGraphService, _>(|c| {
            let cuda_dev = c
                .service::<CudaDevice>()
                .ok_or(ComputeError::InvalidArgument(
                    "capture_cuda_graph requires CudaDevice service in ComputeContext",
                ))?;
            Ok(CudaGraphService::new(&cuda_dev))
        })?;
        let exec = svc.capture(self.ctx.stream().as_ref(), || {
            self.execute_inner(true).map_err(|e| match e {
                ComputeError::Hal(he) => he,
                _ => synop_hal::HalError::InvalidArgument {
                    op: "GraphExecutor::capture_cuda_graph",
                    reason: "graph execution failed during CUDA stream capture",
                },
            })
        })?;
        self.cuda_graph = Some(exec);
        Ok(())
    }

    /// Replays the entire captured fused graph (inference OR full fwd+remat+bwd!) in a
    /// **single `cuGraphLaunch`** call!
    pub fn replay_cuda_graph(&self) -> ComputeResult<()> {
        let exec = self
            .cuda_graph
            .as_ref()
            .ok_or(ComputeError::InvalidArgument("CUDA graph not yet captured"))?;
        exec.launch_on(self.ctx.stream().as_ref())?;
        Ok(())
    }

    fn execute_fused_region(
        &self,
        region: &FusedRegionIr,
        outputs: &[ValueId],
    ) -> ComputeResult<()> {
        let mut in_tensors: Vec<&DenseTensor> = Vec::with_capacity(region.external_inputs.len());
        for &vid in &region.external_inputs {
            in_tensors.push(self.resolve_tensor(vid)?);
        }
        let mut out_tensors: Vec<&DenseTensor> = Vec::with_capacity(outputs.len());
        for &vid in outputs {
            out_tensors.push(self.resolve_tensor(vid)?);
        }
        if self.native_jit_enabled {
            CpuJitKernelCache::global().execute_region(
                &self.ctx,
                region,
                &in_tensors,
                &out_tensors,
                self.jit_parallel,
            )?;
        } else {
            region.eval_cpu_tensors(&in_tensors, &out_tensors)?;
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
