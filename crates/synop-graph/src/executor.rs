//! Compiled Static Graph Executor with Pre-Allocated Slot Buffers & Real CUDA Graph Capture/Replay.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::{CopyEndpoint, CudaGraphExec, CudaGraphService, DeviceKind};

use crate::fused_kernels::{
    activation_into, add_bias_into, add_into, fused_add_rmsnorm_into, fused_bias_act_into,
    matmul_into, mul_into, rmsnorm_into, swiglu_into,
};
use crate::ir::{IrGraph, IrOp, ValueId};
use crate::passes::{MemoryPlan, MemoryPlanner, PassReport, StorageLoc, optimize_graph};

/// Compiled static execution engine for an [`IrGraph`].
///
/// - Pre-allocates all input, reusable intermediate slot, and output buffers once at `compile()`.
/// - Executes with **zero dynamic allocations** per step.
/// - On CUDA devices, supports capturing the entire fused plan into a single [`CudaGraphExec`]
///   (`cuStreamBeginCapture_v2` -> `cuGraphInstantiate` -> `cuGraphLaunch`)!
pub struct GraphExecutor {
    ctx: Arc<ComputeContext>,
    graph: IrGraph,
    pass_report: PassReport,
    mem_plan: MemoryPlan,
    live_nodes: Vec<usize>,
    input_buffers: Vec<DenseTensor>,
    slot_buffers: Vec<DenseTensor>,
    output_buffers: Vec<DenseTensor>,
    cuda_graph: Option<CudaGraphExec>,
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
        let mem_plan = MemoryPlanner::plan(&graph);

        let live_nodes: Vec<usize> = graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive && !n.op.is_source())
            .map(|(i, _)| i)
            .collect();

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

        Ok(Self {
            ctx,
            graph,
            pass_report,
            mem_plan,
            live_nodes,
            input_buffers,
            slot_buffers,
            output_buffers,
            cuda_graph: None,
        })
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
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.ctx.device().copy_async(
            self.ctx.stream().as_ref(),
            CopyEndpoint::host_slice(bytes, false),
            CopyEndpoint::device_buf(buf.buffer(), 0),
            bytes.len(),
        )?;
        if self.ctx.device_kind() != DeviceKind::CPU {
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
    /// (zero dynamic allocations!).
    pub fn execute(&self) -> ComputeResult<()> {
        for &nidx in &self.live_nodes {
            let node = &self.graph.nodes[nidx];
            match node.op {
                IrOp::Input { .. } | IrOp::Param { .. } => {}
                IrOp::Add { a, b } => {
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
                IrOp::Mul { a, b } => {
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
                IrOp::Activation { x, op } => {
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
                IrOp::AddBias { x, bias, axis } => {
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
                IrOp::RmsNorm { x, w, eps_bits } => {
                    let out_v = node.outputs[0];
                    let meta = &self.graph.values[out_v.0 as usize];
                    let cols = *meta.dims.last().unwrap() as usize;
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
                IrOp::SwiGlu { gate, up } => {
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
                IrOp::MatMul { a, b, transpose_b } => {
                    let out_v = node.outputs[0];
                    let ma = &self.graph.values[a.0 as usize];
                    let mo = &self.graph.values[out_v.0 as usize];
                    let k = *ma.dims.last().unwrap() as usize;
                    let m = ma.numel / k;
                    let n = *mo.dims.last().unwrap() as usize;
                    matmul_into(
                        &self.ctx,
                        self.resolve_tensor(a)?,
                        self.resolve_tensor(b)?,
                        m,
                        n,
                        k,
                        transpose_b,
                        self.resolve_tensor(out_v)?,
                    )?;
                }
                IrOp::FusedAddRmsNorm { a, b, w, eps_bits } => {
                    let res_v = node.outputs[0];
                    let norm_v = node.outputs[1];
                    let meta = &self.graph.values[res_v.0 as usize];
                    let cols = *meta.dims.last().unwrap() as usize;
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
            }
        }
        Ok(())
    }

    /// Warms up all kernels + cuBLASLt heuristics on the CUDA stream, then captures the entire
    /// fused execution plan into an executable [`CudaGraphExec`] via `synop-hal::CudaGraphService`.
    pub fn capture_cuda_graph(&mut self) -> ComputeResult<()> {
        let cuda_dev = self
            .ctx
            .cuda_device()
            .ok_or(ComputeError::InvalidArgument("capture_cuda_graph requires a CUDA ComputeContext"))?;
        // 1. Warmup once outside capture so NVRTC compilation & cuBLASLt heuristic LRU are populated.
        self.execute()?;
        self.ctx.synchronize()?;

        // 2. Capture the entire fused graph into CUgraphExec!
        let svc = CudaGraphService::new(cuda_dev);
        let exec = svc.capture(self.ctx.stream().as_ref(), || {
            self.execute().map_err(|e| match e {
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

    /// Replays the entire captured fused multi-layer graph in a **single `cuGraphLaunch`** call!
    pub fn replay_cuda_graph(&self) -> ComputeResult<()> {
        let exec = self
            .cuda_graph
            .as_ref()
            .ok_or(ComputeError::InvalidArgument("CUDA graph not yet captured"))?;
        exec.launch_on(self.ctx.stream().as_ref())?;
        Ok(())
    }
}
